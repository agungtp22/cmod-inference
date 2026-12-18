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
use base64::Engine as _;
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

#[derive(Debug, Clone, Deserialize)]
pub struct LoraSpec {
    pub name: String,
    #[serde(default = "default_lora_strength")]
    pub strength: f64,
}

fn default_lora_strength() -> f64 {
    0.85
}

#[derive(Debug, Clone, Default)]
pub struct Flux3Params<'a> {
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
    pub cfg: f64,
    pub denoise: f64,
    pub loras: Vec<LoraSpec>,
    pub init_image: Option<&'a str>,
}

pub fn build_flux3_workflow(cfg: &ImageConfig, prompt: &str, width: u32, height: u32, steps: u32, seed: u64) -> Value {
    build_flux3_workflow_ext(
        cfg,
        &Flux3Params {
            prompt,
            negative_prompt: "",
            width,
            height,
            steps,
            seed,
            cfg: 1.0,
            denoise: 1.0,
            loras: Vec::new(),
            init_image: None,
        },
    )
}

pub fn build_flux3_workflow_ext(cfg: &ImageConfig, p: &Flux3Params<'_>) -> Value {
    let is_gguf_clip = cfg.clip.to_ascii_lowercase().ends_with(".gguf");
    let clip_node = if is_gguf_clip {
        json!({
            "class_type": "CLIPLoaderGGUF",
            "inputs": { "clip_name": cfg.clip, "type": "flux3" }
        })
    } else {
        json!({
            "class_type": "CLIPLoader",
            "inputs": { "clip_name": cfg.clip, "type": "flux3", "device": "default" }
        })
    };

    let mut wf = serde_json::Map::new();
    wf.insert(
        "101".into(),
        json!({
            "class_type": "UNETLoader",
            "inputs": { "unet_name": cfg.unet, "weight_dtype": "default" }
        }),
    );
    wf.insert("102".into(), clip_node);
    wf.insert(
        "103".into(),
        json!({
            "class_type": "VAELoader",
            "inputs": { "vae_name": cfg.vae }
        }),
    );

    // Chain optional LoRAs between UNETLoader ("101") and ModelSamplingFlux ("132").
    let mut model_src = "101".to_string();
    for (idx, lora) in p.loras.iter().take(4).enumerate() {
        let name = lora.name.trim();
        if name.is_empty() || name.contains("..") {
            continue;
        }
        let nid = (200 + idx).to_string();
        let strength = lora.strength.clamp(-2.0, 2.0);
        wf.insert(
            nid.clone(),
            json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [model_src, 0],
                    "lora_name": name,
                    "strength_model": strength
                }
            }),
        );
        model_src = nid;
    }

    wf.insert(
        "132".into(),
        json!({
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": [model_src, 0],
                "max_shift": DEFAULT_ALPHA_SHIFT,
                "base_shift": DEFAULT_ALPHA_SHIFT,
                "width": p.width,
                "height": p.height
            }
        }),
    );
    wf.insert(
        "104".into(),
        json!({
            "class_type": "CLIPTextEncode",
            "inputs": { "clip": ["102", 0], "text": p.prompt }
        }),
    );
    wf.insert(
        "105".into(),
        json!({
            "class_type": "CLIPTextEncode",
            "inputs": { "clip": ["102", 0], "text": p.negative_prompt }
        }),
    );

    if let Some(img_name) = p.init_image {
        wf.insert(
            "140".into(),
            json!({
                "class_type": "LoadImage",
                "inputs": { "image": img_name }
            }),
        );
        wf.insert(
            "141".into(),
            json!({
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["140", 0],
                    "upscale_method": "lanczos",
                    "width": p.width,
                    "height": p.height,
                    "crop": "center"
                }
            }),
        );
        wf.insert(
            "106".into(),
            json!({
                "class_type": "VAEEncode",
                "inputs": { "pixels": ["141", 0], "vae": ["103", 0] }
            }),
        );
    } else {
        wf.insert(
            "106".into(),
            json!({
                "class_type": "EmptyFlux2LatentImage",
                "inputs": { "width": p.width, "height": p.height, "batch_size": 1 }
            }),
        );
    }

    wf.insert(
        "107".into(),
        json!({
            "class_type": "KSampler",
            "inputs": {
                "model": ["132", 0],
                "positive": ["104", 0],
                "negative": ["105", 0],
                "latent_image": ["106", 0],
                "seed": p.seed,
                "steps": p.steps,
                "cfg": p.cfg.clamp(0.5, 12.0),
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": p.denoise.clamp(0.05, 1.0)
            }
        }),
    );
    wf.insert(
        "108".into(),
        json!({
            "class_type": "VAEDecode",
            "inputs": { "samples": ["107", 0], "vae": ["103", 0] }
        }),
    );
    wf.insert(
        "109".into(),
        json!({
            "class_type": "SaveImage",
            "inputs": { "images": ["108", 0], "filename_prefix": "cmod_img" }
        }),
    );
    Value::Object(wf)
}

pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    Ok(Json(json!({
        "enabled": s.images.enabled(),
        "model": s.images.unet,
        "clip": s.images.clip,
    })))
}

/// `GET /studio/v1/images/loras`: lists available LoRA files from ComfyUI's `models/loras/` folder.
pub async fn list_loras(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let Some(base) = s.images.comfy_url.as_deref() else {
        return Ok(Json(json!({ "loras": [] })));
    };
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let mut loras: Vec<String> = Vec::new();
    if let Ok(resp) = client.get(format!("{base}/object_info/LoraLoaderModelOnly")).send().await {
        if let Ok(j) = resp.json::<Value>().await {
            if let Some(arr) = j
                .pointer("/LoraLoaderModelOnly/input/required/lora_name/0")
                .and_then(Value::as_array)
            {
                for item in arr {
                    if let Some(name) = item.as_str() {
                        loras.push(name.to_string());
                    }
                }
            }
        }
    }
    Ok(Json(json!({ "loras": loras })))
}

#[derive(Deserialize)]
pub struct GenerateReq {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub size: Option<String>,
    pub steps: Option<u32>,
    pub seed: Option<u64>,
    pub cfg: Option<f64>,
    pub denoise: Option<f64>,
    pub lora: Option<String>,
    pub lora_strength: Option<f64>,
    #[serde(default)]
    pub loras: Vec<LoraSpec>,
    pub image_url: Option<String>,
    pub image_data_url: Option<String>,
}

async fn upload_reference_image(
    client: &reqwest::Client,
    base: &str,
    images_dir: &Path,
    image_url: Option<&str>,
    image_data_url: Option<&str>,
) -> ApiResult<Option<String>> {
    let (fname, content_type, bytes): (String, &'static str, Vec<u8>) = if let Some(url) =
        image_url.map(str::trim).filter(|u| !u.is_empty())
    {
        let fname = url
            .strip_prefix("/studio/v1/images/")
            .ok_or_else(|| ApiError::bad_request("image_url must be a /studio/v1/images/<file>.png URL"))?;
        if !is_valid_image_name(fname) {
            return Err(ApiError::bad_request("invalid image_url filename"));
        }
        let data = tokio::fs::read(images_dir.join(fname))
            .await
            .map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "reference image not found"))?;
        (fname.to_string(), "image/png", data)
    } else if let Some(data_url) = image_data_url.map(str::trim).filter(|u| !u.is_empty()) {
        let Some((meta, b64)) = data_url.split_once(',') else {
            return Err(ApiError::bad_request("invalid image_data_url"));
        };
        let (ext, ct) = if meta.contains("image/jpeg") || meta.contains("image/jpg") {
            ("jpg", "image/jpeg")
        } else if meta.contains("image/webp") {
            ("webp", "image/webp")
        } else {
            ("png", "image/png")
        };
        let data = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|_| ApiError::bad_request("invalid base64 in image_data_url"))?;
        if data.len() > 20 << 20 {
            return Err(ApiError::bad_request("reference image exceeds 20 MiB"));
        }
        (format!("ref-{:012x}.{ext}", rand_seed()), ct, data)
    } else {
        return Ok(None);
    };

    let boundary = "----cmodImgUploadBoundary7e6d5c4b";
    let mut mp_body: Vec<u8> = Vec::with_capacity(bytes.len() + 256);
    mp_body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n").as_bytes(),
    );
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{fname}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&bytes);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let resp = client
        .post(format!("{base}/upload/image"))
        .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
        .body(mp_body)
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("image upload error: {e}")))?;
    let j: Value = resp
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("upload response error: {e}")))?;
    let name = j
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing uploaded image name"))?;
    Ok(Some(name.to_string()))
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
            "image generation is not configured on the server",
        ));
    };
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request("prompt must be 1-4000 characters"));
    }
    let negative_prompt = req.negative_prompt.as_deref().unwrap_or("").trim();
    let (width, height) = parse_size(req.size.as_deref());
    let steps = req.steps.unwrap_or(16).clamp(4, 50);
    let seed = req.seed.unwrap_or_else(rand_seed);
    let cfg_val = req.cfg.unwrap_or(1.0).clamp(0.5, 12.0);
    let mut loras = req.loras;
    if let Some(name) = req.lora.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
        loras.insert(
            0,
            LoraSpec {
                name: name.to_string(),
                strength: req.lora_strength.unwrap_or(0.85),
            },
        );
    }

    let _permit = s
        .sidecar_gate
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    s.audio.free_gpu_if_enabled().await;

    let t0 = Instant::now();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let init_image = upload_reference_image(
        &client,
        base,
        &s.images.images_dir,
        req.image_url.as_deref(),
        req.image_data_url.as_deref(),
    )
    .await?;
    let denoise = if init_image.is_some() {
        req.denoise.unwrap_or(0.72).clamp(0.05, 1.0)
    } else {
        1.0
    };

    let params = Flux3Params {
        prompt,
        negative_prompt,
        width,
        height,
        steps,
        seed,
        cfg: cfg_val,
        denoise,
        loras,
        init_image: init_image.as_deref(),
    };
    let res = run_comfy_flux3(&client, base, &s.images, &params).await;
    crate::video::free_comfy_gpu(base).await;
    let png = res?;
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
        "img2img": init_image.is_some(),
    })))
}

async fn run_comfy_flux3(
    client: &reqwest::Client,
    base: &str,
    cfg: &ImageConfig,
    params: &Flux3Params<'_>,
) -> ApiResult<Vec<u8>> {
    let workflow = build_flux3_workflow_ext(cfg, params);
    let submit_res = client
        .post(format!("{base}/prompt"))
        .json(&json!({ "prompt": workflow }))
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generator unreachable: {e}")))?;
    if !submit_res.status().is_success() {
        let txt = submit_res.text().await.unwrap_or_default();
        return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generator submit error: {txt}")));
    }
    let submit_json: Value = submit_res
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit response: {e}")))?;
    let prompt_id = submit_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id from image generator"))?;

    let deadline = Instant::now() + GEN_TIMEOUT;
    let img_meta = loop {
        if Instant::now() > deadline {
            return Err(ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "image generation timed out"));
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
            return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generation failed: {msg}")));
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

    #[test]
    fn workflow_supports_lora_gguf_negative_and_img2img() {
        let mut cfg = ImageConfig::default();
        cfg.clip = "flux3-te-uncensored-q8_0.gguf".into();
        let wf = build_flux3_workflow_ext(
            &cfg,
            &Flux3Params {
                prompt: "cinematic portrait",
                negative_prompt: "blurry, watermark",
                width: 1024,
                height: 1024,
                steps: 12,
                seed: 7,
                cfg: 1.5,
                denoise: 0.65,
                loras: vec![
                    LoraSpec { name: "detail.safetensors".into(), strength: 0.8 },
                    LoraSpec { name: "film.safetensors".into(), strength: 0.6 },
                ],
                init_image: Some("ref-123.png"),
            },
        );
        assert_eq!(wf["102"]["class_type"], "CLIPLoaderGGUF");
        assert_eq!(wf["200"]["class_type"], "LoraLoaderModelOnly");
        assert_eq!(wf["200"]["inputs"]["model"], json!(["101", 0]));
        assert_eq!(wf["201"]["inputs"]["model"], json!(["200", 0]));
        assert_eq!(wf["132"]["inputs"]["model"], json!(["201", 0]));
        assert_eq!(wf["105"]["inputs"]["text"], "blurry, watermark");
        assert_eq!(wf["140"]["class_type"], "LoadImage");
        assert_eq!(wf["141"]["class_type"], "ImageScale");
        assert_eq!(wf["106"]["class_type"], "VAEEncode");
        assert_eq!(wf["107"]["inputs"]["denoise"], 0.65);
        assert_eq!(wf["107"]["inputs"]["cfg"], 1.5);
    }
}
