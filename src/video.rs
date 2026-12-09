//! `POST /v1/videos/generations` backed by the local ComfyUI sidecar
//! (`CMOD_VIDEO_URL`, e.g. `http://127.0.0.1:8188`).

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

use crate::AppState;

const DEFAULT_UNET: &str = "wan2.2_ti2v_5B_fp16.safetensors";
const DEFAULT_CLIP: &str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors";
const DEFAULT_VAE: &str = "wan2.2_vae.safetensors";
const DEFAULT_NEG: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";
const GEN_TIMEOUT: Duration = Duration::from_secs(600);
const POLL_INTERVAL: Duration = Duration::from_millis(500);
const FPS: f64 = 24.0;

static VID_GATE: OnceLock<Semaphore> = OnceLock::new();

fn vid_gate() -> &'static Semaphore {
    VID_GATE.get_or_init(|| Semaphore::new(1))
}

fn var(k: &str) -> Option<String> {
    std::env::var(k)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn rand_seed() -> u64 {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    (ns ^ (ns >> 17) ^ 0x9E37_79B9_7F4A_7C15) & 0x001F_FFFF_FFFF_FFFF
}

fn parse_size(size: Option<&str>) -> (u32, u32) {
    let s = size.unwrap_or("832x480").trim().to_ascii_lowercase();
    let (w, h) = match s.as_str() {
        "16:9" | "landscape" | "480p" => (832, 480),
        "720p" | "hd" => (1280, 704),
        "9:16" | "portrait" => (480, 832),
        "1:1" | "square" => (640, 640),
        _ => {
            if let Some((a, b)) = s.split_once('x') {
                (a.parse().unwrap_or(832), b.parse().unwrap_or(480))
            } else {
                (832, 480)
            }
        }
    };
    // Wan22ImageToVideoLatent requires dimensions to be multiples of 32.
    let clamp32 = |v: u32| ((v.clamp(256, 1280) + 16) / 32) * 32;
    (clamp32(w), clamp32(h))
}

fn duration_to_frames(duration: Option<f32>) -> u32 {
    let sec = duration.unwrap_or(3.0).clamp(1.5, 5.0);
    let raw = (sec * FPS as f32).round() as u32;
    // Wan22 length must be 4*k + 1 (e.g. 49, 73, 97, 121).
    let k = (raw.saturating_sub(1) + 2) / 4;
    (k.max(4) * 4 + 1).min(121)
}

fn default_videos_dir() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cmod").join("studio").join("videos"))
        .unwrap_or_else(|| PathBuf::from(".cmod-studio/videos"))
}

fn new_video_filename() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("vid-{ns:016x}{seq:08x}.mp4")
}

#[derive(Deserialize)]
pub struct VideoRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub response_format: Option<String>,
}

fn err_resp(status: StatusCode, ty: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "error": { "message": msg.into(), "type": ty } })),
    )
        .into_response()
}

pub async fn generations(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<VideoRequest>,
) -> Response {
    if !crate::auth::authorize(&headers, &state.config.server.api_keys) {
        return err_resp(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let Some(base) = var("CMOD_VIDEO_URL").map(|u| u.trim_end_matches('/').to_string()) else {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "video generation is not configured on the server",
        );
    };
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return err_resp(StatusCode::BAD_REQUEST, "invalid_request_error", "prompt must be 1-4000 characters");
    }

    let unet = var("CMOD_VIDEO_MODEL").unwrap_or_else(|| DEFAULT_UNET.to_string());
    let clip = var("CMOD_VIDEO_CLIP").unwrap_or_else(|| DEFAULT_CLIP.to_string());
    let vae = var("CMOD_VIDEO_VAE").unwrap_or_else(|| DEFAULT_VAE.to_string());
    let (width, height) = parse_size(req.size.as_deref());
    let length = duration_to_frames(req.duration);
    let steps = req.steps.unwrap_or(20).clamp(6, 40);
    let seed = req.seed.unwrap_or_else(rand_seed);
    let want_b64 = req.response_format.as_deref() == Some("b64_json");
    let _model = req.model.as_deref();

    let client = match reqwest::Client::builder().timeout(Duration::from_secs(60)).build() {
        Ok(c) => c,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };

    let Ok(_permit) = vid_gate().acquire().await else {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "video semaphore closed");
    };
    crate::audio::free_tts_gpu_if_configured().await;

    let workflow = json!({
        "101": { "class_type": "UNETLoader", "inputs": { "unet_name": unet, "weight_dtype": "fp8_e4m3fn" } },
        "102": { "class_type": "CLIPLoader", "inputs": { "clip_name": clip, "type": "wan", "device": "cpu" } },
        "103": { "class_type": "VAELoader", "inputs": { "vae_name": vae } },
        "104": { "class_type": "ModelSamplingSD3", "inputs": { "model": ["101", 0], "shift": 8.0 } },
        "105": { "class_type": "CLIPTextEncode", "inputs": { "text": prompt, "clip": ["102", 0] } },
        "106": { "class_type": "CLIPTextEncode", "inputs": { "text": DEFAULT_NEG, "clip": ["102", 0] } },
        "107": { "class_type": "Wan22ImageToVideoLatent", "inputs": { "vae": ["103", 0], "width": width, "height": height, "length": length, "batch_size": 1 } },
        "108": { "class_type": "KSampler", "inputs": {
            "model": ["104", 0], "positive": ["105", 0], "negative": ["106", 0], "latent_image": ["107", 0],
            "seed": seed, "steps": steps, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0
        }},
        "109": { "class_type": "VAEDecode", "inputs": { "samples": ["108", 0], "vae": ["103", 0] } },
        "110": { "class_type": "CreateVideo", "inputs": { "images": ["109", 0], "fps": FPS, "codec": "h264" } },
        "111": { "class_type": "SaveVideo", "inputs": { "video": ["110", 0], "filename_prefix": "cmod_vid_api", "format": "mp4", "codec": "h264" } }
    });

    let submit_res = match client.post(format!("{base}/prompt")).json(&json!({ "prompt": workflow })).send().await {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generator unreachable: {e}")),
    };
    if !submit_res.status().is_success() {
        let txt = submit_res.text().await.unwrap_or_default();
        return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generator submit error: {txt}"));
    }
    let submit_json: Value = match submit_res.json().await {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit json: {e}")),
    };
    let Some(prompt_id) = submit_json.get("prompt_id").and_then(Value::as_str) else {
        return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id");
    };

    let deadline = Instant::now() + GEN_TIMEOUT;
    let out_meta = loop {
        if Instant::now() > deadline {
            return err_resp(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "video generation timed out");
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
            return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generation failed: {msg}"));
        }
        if let Some(vid) = entry
            .pointer("/outputs/111/images/0")
            .or_else(|| entry.pointer("/outputs/111/videos/0"))
            .or_else(|| entry.pointer("/outputs/111/gifs/0"))
        {
            break vid.clone();
        }
    };

    let fname = out_meta.get("filename").and_then(Value::as_str).unwrap_or("");
    let sub = out_meta.get("subfolder").and_then(Value::as_str).unwrap_or("");
    let ftype = out_meta.get("type").and_then(Value::as_str).unwrap_or("output");
    let mp4_bytes = match client
        .get(format!("{base}/view"))
        .query(&[("filename", fname), ("subfolder", sub), ("type", ftype)])
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => match r.bytes().await {
            Ok(b) => b.to_vec(),
            Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("read video: {e}")),
        },
        Ok(r) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("video view status {}", r.status())),
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, "upstream_error", format!("video view: {e}")),
    };

    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if want_b64 {
        let b64 = base64::engine::general_purpose::STANDARD.encode(&mp4_bytes);
        return (
            StatusCode::OK,
            Json(json!({ "created": created, "data": [{ "b64_json": b64, "width": width, "height": height, "frames": length, "fps": FPS }] })),
        )
            .into_response();
    }

    let dir = default_videos_dir();
    if let Err(e) = tokio::fs::create_dir_all(&dir).await {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir videos: {e}"));
    }
    let filename = new_video_filename();
    if let Err(e) = tokio::fs::write(dir.join(&filename), &mp4_bytes).await {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write video: {e}"));
    }

    (
        StatusCode::OK,
        Json(json!({
            "created": created,
            "data": [{
                "url": format!("/studio/v1/video/{filename}"),
                "width": width,
                "height": height,
                "frames": length,
                "fps": FPS,
            }]
        })),
    )
        .into_response()
}
