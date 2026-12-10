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

pub async fn free_comfy_gpu(base: &str) {
    if let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
    {
        let _ = client
            .post(format!("{base}/free"))
            .json(&json!({ "unload_models": true, "free_memory": true }))
            .send()
            .await;
    }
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
    let steps = req.steps.unwrap_or(28).clamp(8, 40);
    let seed = req.seed.unwrap_or_else(rand_seed);

    let _permit = s
        .sidecar_gate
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

    free_comfy_gpu(base).await;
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

#[derive(Deserialize)]
pub struct ComposeReq {
    pub scenes: Vec<String>,
    #[serde(default)]
    pub narration: Option<String>,
    #[serde(default)]
    pub voice_style: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
}

fn find_ffmpeg() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        let local = PathBuf::from(home).join(".local/bin/ffmpeg");
        if local.exists() {
            return local;
        }
    }
    PathBuf::from("ffmpeg")
}

async fn run_comfy_prompt_and_fetch(
    client: &reqwest::Client,
    base: &str,
    workflow: Value,
    output_node: &str,
) -> ApiResult<Vec<u8>> {
    let submit_res = client
        .post(format!("{base}/prompt"))
        .json(&json!({ "prompt": workflow }))
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("generator unreachable: {e}")))?;
    if !submit_res.status().is_success() {
        let txt = submit_res.text().await.unwrap_or_default();
        return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("generator submit error: {txt}")));
    }
    let submit_json: Value = submit_res
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("invalid submit json: {e}")))?;
    let prompt_id = submit_json
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "missing prompt_id"))?;

    let deadline = Instant::now() + GEN_TIMEOUT;
    let p_img = format!("/outputs/{output_node}/images/0");
    let p_vid = format!("/outputs/{output_node}/videos/0");
    let p_gif = format!("/outputs/{output_node}/gifs/0");
    let out_meta = loop {
        if Instant::now() > deadline {
            return Err(ApiError::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", "generation timed out"));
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
                .unwrap_or_else(|| "execution error".to_string());
            return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("generation failed: {msg}")));
        }
        if let Some(m) = entry
            .pointer(&p_img)
            .or_else(|| entry.pointer(&p_vid))
            .or_else(|| entry.pointer(&p_gif))
        {
            break m.clone();
        }
    };
    let fname = out_meta.get("filename").and_then(Value::as_str).unwrap_or("");
    let sub = out_meta.get("subfolder").and_then(Value::as_str).unwrap_or("");
    let ftype = out_meta.get("type").and_then(Value::as_str).unwrap_or("output");
    let bytes = client
        .get(format!("{base}/view"))
        .query(&[("filename", fname), ("subfolder", sub), ("type", ftype)])
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("view error: {e}")))?
        .bytes()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("read output error: {e}")))?;
    Ok(bytes.to_vec())
}

/// `POST /studio/v1/video/compose` — generates a multi-scene story video with
/// optional cohesive voiceover narration, muxed into a single H.264+AAC MP4.
/// Supports `mode: "storyboard"` (fast illustrated Ken Burns scenes + VO) and
/// `mode: "video"` (full AI video multi-scene clips + VO).
pub async fn compose(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<ComposeReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let mode = req
        .mode
        .as_deref()
        .unwrap_or("video")
        .trim()
        .to_ascii_lowercase();
    let is_ai_video = mode != "storyboard";

    let comfy_base = if is_ai_video {
        s.video.comfy_url.as_deref()
    } else {
        s.images.comfy_url.as_deref().or(s.video.comfy_url.as_deref())
    }
    .ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "video composition is not configured on the server",
        )
    })?;

    let max_scenes = if is_ai_video { 6 } else { 8 };
    let scenes: Vec<String> = req
        .scenes
        .into_iter()
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .take(max_scenes)
        .collect();
    if scenes.is_empty() {
        return Err(ApiError::bad_request("scenes must contain at least 1 scene prompt"));
    }

    let narration = req
        .narration
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string);

    let _permit = s
        .sidecar_gate
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    free_comfy_gpu(comfy_base).await;

    let t0 = Instant::now();
    let tmp_dir = std::env::temp_dir().join(format!("cmod-compose-{}", rand_seed()));
    tokio::fs::create_dir_all(&tmp_dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir tmp: {e}")))?;

    let result: ApiResult<Json<Value>> = async {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

        // 1) Synthesize cohesive voiceover narration first (if requested and TTS is enabled).
        let mut audio_path: Option<PathBuf> = None;
        let mut audio_dur_s: f64 = 0.0;
        if let Some(ref text) = narration {
            if let Some(tts_base) = s.audio.tts_url.as_deref() {
                let mut payload = json!({
                    "text": text,
                    "response_format": "wav",
                });
                if let Some(st) = req.voice_style.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
                    payload["voice_style"] = json!(st);
                }
                if let Some(v) = req.voice.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
                    payload["voice"] = json!(v);
                }
                let resp = client
                    .post(format!("{tts_base}/synthesize"))
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("speech service unreachable: {e}")))?;
                if !resp.status().is_success() {
                    let txt = resp.text().await.unwrap_or_default();
                    return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("speech synthesis error: {txt}")));
                }
                let dur_ms: u64 = resp
                    .headers()
                    .get("x-audio-duration-ms")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|x| x.parse().ok())
                    .unwrap_or(0);
                let wav_bytes = resp
                    .bytes()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("read audio: {e}")))?;
                let p = tmp_dir.join("vo.wav");
                tokio::fs::write(&p, &wav_bytes)
                    .await
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write vo: {e}")))?;
                audio_dur_s = (dur_ms as f64) / 1000.0;
                audio_path = Some(p);
                // Immediately release TTS VRAM before ComfyUI renders scenes on GPU 1.
                s.audio.free_gpu_if_enabled().await;
            }
        }
        // Always ensure TTS VRAM is freed before ComfyUI starts (even when narration is absent).
        s.audio.free_gpu_if_enabled().await;

        let target_total_s = if audio_dur_s > 0.5 {
            (audio_dur_s + 0.4).max(scenes.len() as f64 * 2.5)
        } else {
            scenes.len() as f64 * 4.0
        };
        let per_scene_s = (target_total_s / scenes.len() as f64).clamp(2.5, 12.0);
        let ffmpeg = find_ffmpeg();

        let (out_w, out_h) = match req.size.as_deref().unwrap_or("16:9").trim().to_ascii_lowercase().as_str() {
            "9:16" | "portrait" => if is_ai_video { (480u32, 832u32) } else { (720u32, 1280u32) },
            "1:1" | "square" => if is_ai_video { (640, 640) } else { (768, 768) },
            _ => if is_ai_video { (832, 480) } else { (1280, 720) },
        };

        let mut clip_paths: Vec<PathBuf> = Vec::with_capacity(scenes.len());
        let base_seed = rand_seed();

        if is_ai_video {
            let clip_sec = per_scene_s.clamp(2.5, 5.0) as f32;
            let length = duration_to_frames(Some(clip_sec));
            for (idx, prompt) in scenes.iter().enumerate() {
                let seed = base_seed.wrapping_add(idx as u64) & 0x001F_FFFF_FFFF_FFFF;
                let wf = json!({
                    "101": { "class_type": "UNETLoader", "inputs": { "unet_name": s.video.unet, "weight_dtype": "fp8_e4m3fn" } },
                    "102": { "class_type": "CLIPLoader", "inputs": { "clip_name": s.video.clip, "type": "wan", "device": "cpu" } },
                    "103": { "class_type": "VAELoader", "inputs": { "vae_name": s.video.vae } },
                    "104": { "class_type": "ModelSamplingSD3", "inputs": { "model": ["101", 0], "shift": 8.0 } },
                    "105": { "class_type": "CLIPTextEncode", "inputs": { "text": prompt, "clip": ["102", 0] } },
                    "106": { "class_type": "CLIPTextEncode", "inputs": { "text": DEFAULT_NEG, "clip": ["102", 0] } },
                    "107": { "class_type": "Wan22ImageToVideoLatent", "inputs": { "vae": ["103", 0], "width": out_w, "height": out_h, "length": length, "batch_size": 1 } },
                    "108": { "class_type": "KSampler", "inputs": {
                        "model": ["104", 0], "positive": ["105", 0], "negative": ["106", 0], "latent_image": ["107", 0],
                        "seed": seed, "steps": 24, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0
                    }},
                    "109": { "class_type": "VAEDecode", "inputs": { "samples": ["108", 0], "vae": ["103", 0] } },
                    "110": { "class_type": "CreateVideo", "inputs": { "images": ["109", 0], "fps": FPS, "codec": "h264" } },
                    "111": { "class_type": "SaveVideo", "inputs": { "video": ["110", 0], "filename_prefix": "cmod_cmp_vid", "format": "mp4", "codec": "h264" } }
                });
                let mp4 = run_comfy_prompt_and_fetch(&client, comfy_base, wf, "111").await?;
                let cp = tmp_dir.join(format!("scene_{idx:02}.mp4"));
                tokio::fs::write(&cp, &mp4)
                    .await
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write scene clip: {e}")))?;
                clip_paths.push(cp);
            }
        } else {
            // Storyboard mode: generate crisp illustrations and animate each with smooth Ken Burns zoom/pan.
            let (img_w, img_h) = match (out_w, out_h) {
                (720, 1280) => (576u32, 1024u32),
                (768, 768) => (768, 768),
                _ => (1024, 576),
            };
            let frames = (per_scene_s * FPS).round() as u32;
            let fade_out_st = (per_scene_s - 0.35).max(0.5);
            for (idx, prompt) in scenes.iter().enumerate() {
                let seed = base_seed.wrapping_add(idx as u64) & 0x001F_FFFF_FFFF_FFFF;
                let wf = crate::images::build_flux3_workflow(&s.images, prompt, img_w, img_h, 16, seed);
                let png = run_comfy_prompt_and_fetch(&client, comfy_base, wf, "109").await?;
                let img_p = tmp_dir.join(format!("scene_{idx:02}.png"));
                let clip_p = tmp_dir.join(format!("scene_{idx:02}.mp4"));
                tokio::fs::write(&img_p, &png)
                    .await
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write scene img: {e}")))?;

                // Alternate Ken Burns motion per scene for lively, cinematic pacing.
                let zp = match idx % 4 {
                    0 => format!("zoompan=z='min(zoom+0.0012,1.16)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps=24"),
                    1 => format!("zoompan=z='if(lte(on,1),1.16,max(1.0,zoom-0.0012))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps=24"),
                    2 => format!("zoompan=z='1.12':x='(iw-iw/zoom)*on/{frames}':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps=24"),
                    _ => format!("zoompan=z='1.12':x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps=24"),
                };
                let vf = format!(
                    "scale=2560:-1,{zp},fade=t=in:st=0:d=0.35,fade=t=out:st={fade_out_st:.2}:d=0.35,format=yuv420p"
                );
                let out = tokio::process::Command::new(&ffmpeg)
                    .args([
                        "-y", "-hide_banner", "-loglevel", "error",
                        "-i", img_p.to_str().unwrap_or(""),
                        "-vf", &vf,
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-r", "24",
                        clip_p.to_str().unwrap_or(""),
                    ])
                    .output()
                    .await
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("ffmpeg scene failed: {e}")))?;
                if !out.status.success() {
                    let err = String::from_utf8_lossy(&out.stderr);
                    return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("ffmpeg scene error: {err}")));
                }
                clip_paths.push(clip_p);
            }
        }

        // 2) Concatenate all scene clips and mux with VO audio track into final MP4.
        let concat_list = tmp_dir.join("concat.txt");
        let list_txt: String = clip_paths
            .iter()
            .map(|p| format!("file '{}'\n", p.display()))
            .collect();
        tokio::fs::write(&concat_list, list_txt)
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write concat list: {e}")))?;

        let final_tmp = tmp_dir.join("final.mp4");
        let mut cmd = tokio::process::Command::new(&ffmpeg);
        cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i"])
            .arg(&concat_list);
        if let Some(ref ap) = audio_path {
            cmd.arg("-i").arg(ap);
            cmd.args([
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
            ]);
        } else {
            cmd.args([
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
            ]);
        }
        cmd.arg(&final_tmp);
        let out = cmd
            .output()
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("ffmpeg mux failed: {e}")))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("ffmpeg mux error: {err}")));
        }

        let mp4_bytes = tokio::fs::read(&final_tmp)
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("read final mp4: {e}")))?;
        tokio::fs::create_dir_all(&s.video.videos_dir)
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir videos: {e}")))?;
        let filename = new_video_filename();
        tokio::fs::write(s.video.videos_dir.join(&filename), &mp4_bytes)
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write final video: {e}")))?;

        let final_dur = if audio_dur_s > 0.5 { audio_dur_s } else { per_scene_s * scenes.len() as f64 };
        let duration_s = (final_dur * 10.0).round() / 10.0;
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        Ok(Json(json!({
            "url": format!("/studio/v1/video/{filename}"),
            "filename": filename,
            "mode": if is_ai_video { "video" } else { "storyboard" },
            "scenes": scenes.len(),
            "width": out_w,
            "height": out_h,
            "duration_s": duration_s,
            "has_audio": audio_path.is_some(),
            "elapsed_ms": elapsed_ms,
        })))
    }
    .await;

    free_comfy_gpu(comfy_base).await;
    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
    result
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
