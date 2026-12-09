//! OpenAI-compatible `POST /v1/images/generations` backed by a local FLUX 3 Image Klein
//! headless ComfyUI sidecar (`CMOD_FLUX3_URL`, e.g. `http://127.0.0.1:8188`).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::auth::authorize;
use crate::AppState;

const DEFAULT_UNET: &str = "flux3-image-klein-int8-convrot.safetensors";
const DEFAULT_CLIP: &str = "qwen3vl_4b_int8_convrot.safetensors";
const DEFAULT_VAE: &str = "flux2-vae.safetensors";
const DEFAULT_ALPHA_SHIFT: f64 = 2.772588722239781; // ln(16.0)
const POLL_INTERVAL: Duration = Duration::from_millis(400);
const GEN_TIMEOUT: Duration = Duration::from_secs(240);

fn gen_gate() -> &'static Semaphore {
    static GATE: OnceLock<Semaphore> = OnceLock::new();
    GATE.get_or_init(|| Semaphore::new(1))
}

#[derive(Deserialize)]
pub struct OpenAiImageGenRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn parse_size(size: Option<&str>) -> (u32, u32) {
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
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
    let mut x = nanos ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x & 0x001F_FFFF_FFFF_FFFF
}

fn images_dir() -> PathBuf {
    if let Ok(d) = std::env::var("CMOD_IMAGES_DIR") {
        if !d.trim().is_empty() {
            return PathBuf::from(d.trim());
        }
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cmod").join("studio").join("images"))
        .unwrap_or_else(|| PathBuf::from("/tmp/cmod-studio-images"))
}

fn err_resp(status: StatusCode, typ: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": { "message": msg.into(), "type": typ } }))).into_response()
}

pub async fn generations(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiImageGenRequest>,
) -> Response {
    if !authorize(&headers, &state.config.server.api_keys) {
        return err_resp(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let Some(base) = var("CMOD_FLUX3_URL").map(|u| u.trim_end_matches('/').to_string()) else {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "image generation is not configured on the server",
        );
    };
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", "prompt must be 1-4000 characters");
    }
    let unet = var("CMOD_FLUX3_MODEL").unwrap_or_else(|| DEFAULT_UNET.to_string());
    let clip = var("CMOD_FLUX3_CLIP").unwrap_or_else(|| DEFAULT_CLIP.to_string());
    let vae = var("CMOD_FLUX3_VAE").unwrap_or_else(|| DEFAULT_VAE.to_string());
    let (width, height) = parse_size(req.size.as_deref());
    let steps = req.steps.unwrap_or(16).clamp(4, 50);
    let n = req.n.unwrap_or(1).clamp(1, 4);
    let want_url = req.response_format.as_deref() == Some("url");
    let _model = req.model.as_deref().unwrap_or("flux-3-image-klein-int8");

    let client = match reqwest::Client::builder().timeout(Duration::from_secs(30)).build() {
        Ok(c) => c,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };

    let Ok(_permit) = gen_gate().acquire().await else {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "image semaphore closed");
    };
    crate::audio::free_tts_gpu_if_configured().await;

    let mut data_out = Vec::with_capacity(n as usize);
    let base_seed = req.seed.unwrap_or_else(rand_seed);

    for i in 0..n {
        let seed = base_seed.wrapping_add(i as u64) & 0x001F_FFFF_FFFF_FFFF;
        let workflow = json!({
            "101": { "class_type": "UNETLoader", "inputs": { "unet_name": unet, "weight_dtype": "default" } },
            "102": { "class_type": "CLIPLoader", "inputs": { "clip_name": clip, "type": "flux3", "device": "default" } },
            "103": { "class_type": "VAELoader", "inputs": { "vae_name": vae } },
            "132": { "class_type": "ModelSamplingFlux", "inputs": {
                "model": ["101", 0], "max_shift": DEFAULT_ALPHA_SHIFT, "base_shift": DEFAULT_ALPHA_SHIFT,
                "width": width, "height": height
            }},
            "104": { "class_type": "CLIPTextEncode", "inputs": { "clip": ["102", 0], "text": prompt } },
            "105": { "class_type": "CLIPTextEncode", "inputs": { "clip": ["102", 0], "text": "" } },
            "106": { "class_type": "EmptyFlux2LatentImage", "inputs": { "width": width, "height": height, "batch_size": 1 } },
            "107": { "class_type": "KSampler", "inputs": {
                "model": ["132", 0], "positive": ["104", 0], "negative": ["105", 0], "latent_image": ["106", 0],
                "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
            }},
            "108": { "class_type": "VAEDecode", "inputs": { "samples": ["107", 0], "vae": ["103", 0] } },
            "109": { "class_type": "SaveImage", "inputs": { "images": ["108", 0], "filename_prefix": "cmod_img_api" } }
        });

        let submit_res = match client.post(format!("{base}/prompt")).json(&json!({ "prompt": workflow })).send().await {
            Ok(r) => r,
            Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generator unreachable: {e}")),
        };
        if !submit_res.status().is_success() {
            let txt = submit_res.text().await.unwrap_or_default();
            return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generator submit error: {txt}"));
        }
        let submit_json: Value = match submit_res.json().await {
            Ok(v) => v,
            Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit json: {e}")),
        };
        let Some(prompt_id) = submit_json.get("prompt_id").and_then(Value::as_str) else {
            return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id");
        };

        let deadline = Instant::now() + GEN_TIMEOUT;
        let img_meta = loop {
            if Instant::now() > deadline {
                return err_resp(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "image generation timed out");
            }
            tokio::time::sleep(POLL_INTERVAL).await;
            let hist: Value = match client.get(format!("{base}/history/{prompt_id}")).send().await {
                Ok(r) => match r.json().await {
                    Ok(v) => v,
                    Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("history json: {e}")),
                },
                Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("history poll: {e}")),
            };
            let Some(entry) = hist.get(prompt_id) else { continue };
            if entry.pointer("/status/status_str").and_then(Value::as_str) == Some("error") {
                let msg = entry.pointer("/status/messages").map(|v| v.to_string()).unwrap_or_default();
                return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("image generation failed: {msg}"));
            }
            if let Some(img) = entry.pointer("/outputs/109/images/0") {
                break img.clone();
            }
        };

        let fname = img_meta.get("filename").and_then(Value::as_str).unwrap_or("");
        let sub = img_meta.get("subfolder").and_then(Value::as_str).unwrap_or("");
        let typ = img_meta.get("type").and_then(Value::as_str).unwrap_or("output");
        let bytes = match client.get(format!("{base}/view")).query(&[("filename", fname), ("subfolder", sub), ("type", typ)]).send().await {
            Ok(r) => match r.error_for_status() {
                Ok(ok) => match ok.bytes().await {
                    Ok(b) => b,
                    Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("view read: {e}")),
                },
                Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("view status: {e}")),
            },
            Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("view fetch: {e}")),
        };

        if want_url {
            let dir = images_dir();
            let _ = tokio::fs::create_dir_all(&dir).await;
            let out_name = format!("img-{}.png", uuid::Uuid::new_v4().simple());
            if let Err(e) = tokio::fs::write(dir.join(&out_name), &bytes).await {
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("save image: {e}"));
            }
            data_out.push(json!({
                "url": format!("/studio/v1/images/{out_name}"),
                "revised_prompt": prompt,
                "seed": seed
            }));
        } else {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            data_out.push(json!({
                "b64_json": b64,
                "revised_prompt": prompt,
                "seed": seed
            }));
        }
    }

    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Json(json!({ "created": created, "data": data_out })).into_response()
}
