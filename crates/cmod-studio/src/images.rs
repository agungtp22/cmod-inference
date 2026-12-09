//! `/studio/v1/images/*`: local FLUX 3 Image Klein generation via a headless ComfyUI sidecar
//! (`CMOD_FLUX3_URL`, e.g. `http://127.0.0.1:8188`). Generated PNGs are stored under
//! `<data_dir>/images/` and served back to authenticated Studio sessions at `/studio/v1/images/<file>`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::api::{ApiError, ApiResult};
use crate::Studio;

const DEFAULT_UNET: &str = "flux3-image-klein-int8-convrot.safetensors";
const DEFAULT_CLIP: &str = "qwen3vl_4b_int8_convrot.safetensors";
const DEFAULT_VAE: &str = "flux2-vae.safetensors";
const DEFAULT_ALPHA_SHIFT: f64 = 2.772588722239781; // ln(16.0), BFL default for FLUX 3 Klein
const POLL_INTERVAL: Duration = Duration::from_millis(400);
const GEN_TIMEOUT: Duration = Duration::from_secs(240);

#[derive(Debug, Clone)]
pub struct ImageConfig {
    pub comfy_url: Option<String>,
    pub unet: String,
    pub clip: String,
    pub vae: String,
    pub images_dir: PathBuf,
    pub gate: Arc<Semaphore>,
}

impl Default for ImageConfig {
    fn default() -> Self {
        Self {
            comfy_url: None,
            unet: DEFAULT_UNET.to_string(),
            clip: DEFAULT_CLIP.to_string(),
            vae: DEFAULT_VAE.to_string(),
            images_dir: PathBuf::from("/tmp/cmod-studio-images"),
            gate: Arc::new(Semaphore::new(1)),
        }
    }
}

impl ImageConfig {
    pub fn from_env(data_dir: Option<&Path>) -> Self {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let comfy_url = var("CMOD_FLUX3_URL").map(|u| u.trim_end_matches('/').to_string());
        let unet = var("CMOD_FLUX3_MODEL").unwrap_or_else(|| DEFAULT_UNET.to_string());
        let clip = var("CMOD_FLUX3_CLIP").unwrap_or_else(|| DEFAULT_CLIP.to_string());
        let vae = var("CMOD_FLUX3_VAE").unwrap_or_else(|| DEFAULT_VAE.to_string());
        let images_dir = var("CMOD_IMAGES_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                data_dir
                    .map(|d| d.join("images"))
                    .unwrap_or_else(|| PathBuf::from("/tmp/cmod-studio-images"))
            });
        match &comfy_url {
            Some(url) => tracing::info!(url = %url, model = %unet, "cmod-studio: FLUX 3 image generation aktif"),
            None => tracing::info!("cmod-studio: FLUX 3 image generation nonaktif (set CMOD_FLUX3_URL)"),
        }
        Self { comfy_url, unet, clip, vae, images_dir, gate: Arc::new(Semaphore::new(1)) }
    }

    pub fn enabled(&self) -> bool {
        self.comfy_url.is_some()
    }
}

pub fn parse_size(size: Option<&str>) -> (u32, u32) {
    let raw = size.unwrap_or("1024x1024").trim().to_ascii_lowercase();
    let (w, h) = match raw.as_str() {
        "square" | "1:1" => (1024, 1024),
        "landscape" | "16:9" => (1344, 768),
        "portrait" | "9:16" => (768, 1344),
        "4:3" => (1152, 896),
        "3:4" => (896, 1152),
        other => other
            .split_once('x')
            .and_then(|(a, b)| Some((a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?)))
            .unwrap_or((1024, 1024)),
    };
    let snap = |v: u32| (v.clamp(256, 1536) / 16) * 16;
    (snap(w).max(256), snap(h).max(256))
}

fn rand_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let mut x = nanos ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x & 0x001F_FFFF_FFFF_FFFF
}

fn new_image_filename() -> String {
    let s1 = rand_seed();
    let s2 = rand_seed().wrapping_add(0xA5A5_5A5A);
    format!("img-{s1:014x}-{s2:08x}.png")
}

pub fn build_flux3_workflow(cfg: &ImageConfig, prompt: &str, width: u32, height: u32, steps: u32, seed: u64) -> Value {
    json!({
        "101": {
            "class_type": "UNETLoader",
            "inputs": { "unet_name": cfg.unet, "weight_dtype": "default" }
        },
        "102": {
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": cfg.clip, "type": "flux3", "device": "default" }
        },
        "103": {
            "class_type": "VAELoader",
            "inputs": { "vae_name": cfg.vae }
        },
        "132": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["101", 0],
                "max_shift": DEFAULT_ALPHA_SHIFT,
                "base_shift": DEFAULT_ALPHA_SHIFT,
                "width": width,
                "height": height
            }
        },
        "104": {
            "class_type": "CLIPTextEncode",
            "inputs": { "clip": ["102", 0], "text": prompt }
        },
        "105": {
            "class_type": "CLIPTextEncode",
            "inputs": { "clip": ["102", 0], "text": "" }
        },
        "106": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": { "width": width, "height": height, "batch_size": 1 }
        },
        "107": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["132", 0],
                "positive": ["104", 0],
                "negative": ["105", 0],
                "latent_image": ["106", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0
            }
        },
        "108": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["107", 0], "vae": ["103", 0] }
        },
        "109": {
            "class_type": "SaveImage",
            "inputs": { "images": ["108", 0], "filename_prefix": "cmod_flux3" }
        }
    })
}

pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    Ok(Json(json!({
        "enabled": s.images.enabled(),
        "model": if s.images.enabled() { Some("flux-3-image-klein-int8") } else { None },
    })))
}

#[derive(Deserialize)]
pub struct GenerateReq {
    pub prompt: String,
    pub size: Option<String>,
    pub steps: Option<u32>,
    pub seed: Option<u64>,
}

pub async fn generate(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<GenerateReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let Some(base) = s.images.comfy_url.as_deref() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "image generation is not configured on the server (set CMOD_FLUX3_URL)",
        ));
    };
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request("prompt must be 1-4000 characters"));
    }
    let (width, height) = parse_size(req.size.as_deref());
    let steps = req.steps.unwrap_or(16).clamp(4, 50);
    let seed = req.seed.unwrap_or_else(rand_seed);

    let _permit = s
        .images
        .gate
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let t0 = Instant::now();
    let png = run_comfy_flux3(base, &s.images, prompt, width, height, steps, seed).await?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;

    tokio::fs::create_dir_all(&s.images.images_dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir images: {e}")))?;
    let filename = new_image_filename();
    let path = s.images.images_dir.join(&filename);
    tokio::fs::write(&path, &png)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write image: {e}")))?;

    Ok(Json(json!({
        "url": format!("/studio/v1/images/{filename}"),
        "filename": filename,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "elapsed_ms": elapsed_ms,
        "model": "flux-3-image-klein-int8",
    })))
}

async fn run_comfy_flux3(
    base: &str,
    cfg: &ImageConfig,
    prompt: &str,
    width: u32,
    height: u32,
    steps: u32,
    seed: u64,
) -> ApiResult<Vec<u8>> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let workflow = build_flux3_workflow(cfg, prompt, width, height, steps, seed);
    let submit_res = client
        .post(format!("{base}/prompt"))
        .json(&json!({ "prompt": workflow }))
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("FLUX 3 sidecar unreachable: {e}")))?;
    if !submit_res.status().is_success() {
        let txt = submit_res.text().await.unwrap_or_default();
        return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("FLUX 3 submit error: {txt}")));
    }
    let submit_json: Value = submit_res
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit response: {e}")))?;
    let prompt_id = submit_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id from FLUX 3"))?;

    let deadline = Instant::now() + GEN_TIMEOUT;
    let img_meta = loop {
        if Instant::now() > deadline {
            return Err(ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "FLUX 3 generation timed out"));
        }
        tokio::time::sleep(POLL_INTERVAL).await;
        let hist: Value = client
            .get(format!("{base}/history/{prompt_id}"))
            .send()
            .await
            .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("history poll error: {e}")))?
            .json()
            .await
            .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("history json error: {e}")))?;
        let Some(entry) = hist.get(prompt_id) else {
            continue;
        };
        if entry.pointer("/status/status_str").and_then(Value::as_str) == Some("error") {
            let msg = entry
                .pointer("/status/messages")
                .map(|v| v.to_string())
                .unwrap_or_else(|| "ComfyUI execution error".to_string());
            return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("FLUX 3 failed: {msg}")));
        }
        if let Some(img) = entry.pointer("/outputs/109/images/0") {
            break img.clone();
        }
    };

    let filename = img_meta
        .get("filename")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing image filename"))?;
    let subfolder = img_meta.get("subfolder").and_then(Value::as_str).unwrap_or("");
    let img_type = img_meta.get("type").and_then(Value::as_str).unwrap_or("output");

    let bytes = client
        .get(format!("{base}/view"))
        .query(&[("filename", filename), ("subfolder", subfolder), ("type", img_type)])
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("view fetch error: {e}")))?
        .error_for_status()
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("view status error: {e}")))?
        .bytes()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("view body error: {e}")))?;

    Ok(bytes.to_vec())
}

fn is_valid_image_name(name: &str) -> bool {
    name.ends_with(".png")
        && name.len() >= 8
        && name.len() <= 80
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        && !name.contains("..")
}

pub async fn serve_image(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> ApiResult<Response> {
    s.tenant(&headers)?;
    if !is_valid_image_name(&name) {
        return Err(ApiError::bad_request("invalid image filename"));
    }
    let path = s.images.images_dir.join(&name);
    let data = tokio::fs::read(&path)
        .await
        .map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "image not found"))?;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("image/png")),
            (header::CACHE_CONTROL, HeaderValue::from_static("private, max-age=31536000, immutable")),
            (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
        ],
        data,
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_parsing_and_clamping() {
        assert_eq!(parse_size(None), (1024, 1024));
        assert_eq!(parse_size(Some("16:9")), (1344, 768));
        assert_eq!(parse_size(Some("768x1024")), (768, 1024));
        assert_eq!(parse_size(Some("100x5000")), (256, 1536));
        assert_eq!(parse_size(Some("1030x1030")), (1024, 1024));
    }

    #[test]
    fn filename_validation_blocks_traversal() {
        assert!(is_valid_image_name("img-1234abcd-5678.png"));
        assert!(!is_valid_image_name("../secret.png"));
        assert!(!is_valid_image_name("a/b.png"));
        assert!(!is_valid_image_name("foo.jpg"));
    }
}
