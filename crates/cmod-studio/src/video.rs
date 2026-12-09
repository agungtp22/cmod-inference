//! `/studio/v1/video/*`: local text-to-video and image-to-video generation via
//! the headless ComfyUI sidecar (`CMOD_VIDEO_URL`, e.g. `http://127.0.0.1:8188`).
//! Generated MP4s are stored under `<data_dir>/videos/` and served at
//! `/studio/v1/video/<file>`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::api::{ApiError, ApiResult};
use crate::Studio;

const DEFAULT_UNET: &str = "wan2.2_ti2v_5B_fp16.safetensors";
const DEFAULT_CLIP: &str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors";
const DEFAULT_VAE: &str = "wan2.2_vae.safetensors";
const DEFAULT_NEG: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";
const GEN_TIMEOUT: Duration = Duration::from_secs(600);
const POLL_INTERVAL: Duration = Duration::from_millis(500);
const FPS: f64 = 24.0;

pub struct VideoConfig {
    pub comfy_url: Option<String>,
    pub unet: String,
    pub clip: String,
    pub vae: String,
    pub videos_dir: PathBuf,
    pub gate: Semaphore,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            comfy_url: None,
            unet: DEFAULT_UNET.to_string(),
            clip: DEFAULT_CLIP.to_string(),
            vae: DEFAULT_VAE.to_string(),
            videos_dir: PathBuf::new(),
            gate: Semaphore::new(1),
        }
    }
}

impl VideoConfig {
    pub fn from_env(data_dir: &std::path::Path) -> Self {
        let comfy_url = var("CMOD_VIDEO_URL").map(|u| u.trim_end_matches('/').to_string());
        let unet = var("CMOD_VIDEO_MODEL").unwrap_or_else(|| DEFAULT_UNET.to_string());
        let clip = var("CMOD_VIDEO_CLIP").unwrap_or_else(|| DEFAULT_CLIP.to_string());
        let vae = var("CMOD_VIDEO_VAE").unwrap_or_else(|| DEFAULT_VAE.to_string());
        match &comfy_url {
            Some(url) => tracing::info!(url = %url, "cmod-studio: video generation aktif"),
            None => tracing::info!("cmod-studio: video generation nonaktif (set CMOD_VIDEO_URL)"),
        }
        Self {
            comfy_url,
            unet,
            clip,
            vae,
            videos_dir: data_dir.join("videos"),
            gate: Semaphore::new(1),
        }
    }

    pub fn enabled(&self) -> bool {
        self.comfy_url.is_some()
    }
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
    let clamp32 = |v: u32| ((v.clamp(256, 1280) + 16) / 32) * 32;
    (clamp32(w), clamp32(h))
}

fn duration_to_frames(duration: Option<f32>) -> u32 {
    let sec = duration.unwrap_or(3.0).clamp(1.5, 5.0);
    let raw = (sec * FPS as f32).round() as u32;
    let k = (raw.saturating_sub(1) + 2) / 4;
    (k.max(4) * 4 + 1).min(121)
}

fn is_valid_video_filename(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("vid-") else {
        return false;
    };
    let Some(stem) = rest.strip_suffix(".mp4") else {
        return false;
    };
    !stem.is_empty()
        && stem.len() <= 64
        && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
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

pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    Ok(Json(json!({
        "enabled": s.video.enabled(),
    })))
}

#[derive(Deserialize)]
pub struct GenerateReq {
    pub prompt: String,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub image_url: Option<String>,
}

pub async fn generate(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<GenerateReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let Some(base) = s.video.comfy_url.as_deref() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "video generation is not configured on the server",
        ));
    };
    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        return Err(ApiError::bad_request("prompt must be 1-4000 characters"));
    }

    let (width, height) = parse_size(req.size.as_deref());
    let length = duration_to_frames(req.duration);
    let steps = req.steps.unwrap_or(20).clamp(6, 40);
    let seed = req.seed.unwrap_or_else(rand_seed);

    let _permit = s
        .video
        .gate
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    s.audio.free_gpu_if_enabled().await;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    // Optional Image-to-Video: if image_url points to a Studio generated image, upload it to ComfyUI.
    let mut uploaded_start_image: Option<String> = None;
    if let Some(url) = req.image_url.as_deref().map(str::trim).filter(|u| !u.is_empty()) {
        if let Some(fname) = url.strip_prefix("/studio/v1/images/") {
            if fname.starts_with("img-") && fname.ends_with(".png") && !fname.contains('/') && !fname.contains("..") {
                let img_path = s.images.images_dir.join(fname);
                if let Ok(bytes) = tokio::fs::read(&img_path).await {
                    let boundary = "----cmodVideoUploadBoundary9f8a7b6c";
                    let mut mp_body: Vec<u8> = Vec::with_capacity(bytes.len() + 256);
                    mp_body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n").as_bytes());
                    mp_body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{fname}\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
                    mp_body.extend_from_slice(&bytes);
                    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                    if let Ok(resp) = client
                        .post(format!("{base}/upload/image"))
                        .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
                        .body(mp_body)
                        .send()
                        .await
                    {
                        if let Ok(j) = resp.json::<Value>().await {
                            if let Some(name) = j.get("name").and_then(Value::as_str) {
                                uploaded_start_image = Some(name.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    let mut latent_inputs = json!({
        "vae": ["103", 0],
        "width": width,
        "height": height,
        "length": length,
        "batch_size": 1,
    });
    let mut workflow = json!({
        "101": { "class_type": "UNETLoader", "inputs": { "unet_name": s.video.unet, "weight_dtype": "fp8_e4m3fn" } },
        "102": { "class_type": "CLIPLoader", "inputs": { "clip_name": s.video.clip, "type": "wan", "device": "cpu" } },
        "103": { "class_type": "VAELoader", "inputs": { "vae_name": s.video.vae } },
        "104": { "class_type": "ModelSamplingSD3", "inputs": { "model": ["101", 0], "shift": 8.0 } },
        "105": { "class_type": "CLIPTextEncode", "inputs": { "text": prompt, "clip": ["102", 0] } },
        "106": { "class_type": "CLIPTextEncode", "inputs": { "text": DEFAULT_NEG, "clip": ["102", 0] } },
        "108": { "class_type": "KSampler", "inputs": {
            "model": ["104", 0], "positive": ["105", 0], "negative": ["106", 0], "latent_image": ["107", 0],
            "seed": seed, "steps": steps, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0
        }},
        "109": { "class_type": "VAEDecode", "inputs": { "samples": ["108", 0], "vae": ["103", 0] } },
        "110": { "class_type": "CreateVideo", "inputs": { "images": ["109", 0], "fps": FPS, "codec": "h264" } },
        "111": { "class_type": "SaveVideo", "inputs": { "video": ["110", 0], "filename_prefix": "cmod_vid", "format": "mp4", "codec": "h264" } }
    });
    if let Some(ref img_name) = uploaded_start_image {
        workflow["100"] = json!({ "class_type": "LoadImage", "inputs": { "image": img_name } });
        latent_inputs["start_image"] = json!(["100", 0]);
    }
    workflow["107"] = json!({ "class_type": "Wan22ImageToVideoLatent", "inputs": latent_inputs });

    let t0 = Instant::now();
    let submit_res = client
        .post(format!("{base}/prompt"))
        .json(&json!({ "prompt": workflow }))
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generator unreachable: {e}")))?;
    if !submit_res.status().is_success() {
        let txt = submit_res.text().await.unwrap_or_default();
        return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generator submit error: {txt}")));
    }
    let submit_json: Value = submit_res
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit response: {e}")))?;
    let prompt_id = submit_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id"))?;

    let deadline = Instant::now() + GEN_TIMEOUT;
    let out_meta = loop {
        if Instant::now() > deadline {
            return Err(ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "video generation timed out"));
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
                .unwrap_or_else(|| "video execution error".to_string());
            return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("video generation failed: {msg}")));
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
    let mp4_bytes = client
        .get(format!("{base}/view"))
        .query(&[("filename", fname), ("subfolder", sub), ("type", ftype)])
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("video view error: {e}")))?
        .bytes()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("video read error: {e}")))?;

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    tokio::fs::create_dir_all(&s.video.videos_dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir videos: {e}")))?;
    let filename = new_video_filename();
    tokio::fs::write(s.video.videos_dir.join(&filename), &mp4_bytes)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write video: {e}")))?;

    let duration_s = ((length as f64) / FPS * 10.0).round() / 10.0;
    Ok(Json(json!({
        "url": format!("/studio/v1/video/{filename}"),
        "filename": filename,
        "width": width,
        "height": height,
        "frames": length,
        "fps": FPS,
        "duration_s": duration_s,
        "seed": seed,
        "elapsed_ms": elapsed_ms,
    })))
}

pub async fn serve(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(file): Path<String>,
) -> ApiResult<Response> {
    s.tenant(&headers)?;
    if !is_valid_video_filename(&file) {
        return Err(ApiError::bad_request("invalid video filename"));
    }
    let data = tokio::fs::read(s.video.videos_dir.join(&file))
        .await
        .map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "video not found"))?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CACHE_CONTROL, "private, max-age=86400")
        .body(Body::from(data))
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_filename_validation_blocks_traversal() {
        assert!(is_valid_video_filename("vid-0123456789abcdef.mp4"));
        assert!(!is_valid_video_filename("../etc/passwd"));
        assert!(!is_valid_video_filename("vid-../a.mp4"));
        assert!(!is_valid_video_filename("foo.mp4"));
        assert!(!is_valid_video_filename("vid-123.webm"));
    }

    #[test]
    fn video_size_and_frame_rounding() {
        assert_eq!(parse_size(Some("16:9")), (832, 480));
        assert_eq!(parse_size(Some("9:16")), (480, 832));
        assert_eq!(parse_size(Some("720p")), (1280, 704));
        assert_eq!(duration_to_frames(Some(3.0)), 73);
        assert_eq!(duration_to_frames(Some(4.0)), 97);
        assert_eq!(duration_to_frames(Some(5.0)), 121);
    }
}
