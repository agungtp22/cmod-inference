//! `/studio/v1/audio/*`: local speech generation via a headless TTS sidecar
//! (`CMOD_TTS_URL`, e.g. `http://127.0.0.1:8189`). Generated audio files are
//! stored under `<data_dir>/audio/` and served at `/studio/v1/audio/<file>`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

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

const SYNTH_TIMEOUT: Duration = Duration::from_secs(300);

pub struct AudioConfig {
    pub tts_url: Option<String>,
    pub audio_dir: PathBuf,
    pub gate: Semaphore,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            tts_url: None,
            audio_dir: PathBuf::new(),
            gate: Semaphore::new(1),
        }
    }
}

impl AudioConfig {
    pub fn from_env(data_dir: &std::path::Path) -> Self {
        let tts_url = var("CMOD_TTS_URL").map(|u| u.trim_end_matches('/').to_string());
        match &tts_url {
            Some(url) => tracing::info!(url = %url, "cmod-studio: audio generation aktif"),
            None => tracing::info!("cmod-studio: audio generation nonaktif (set CMOD_TTS_URL)"),
        }
        Self {
            tts_url,
            audio_dir: data_dir.join("audio"),
            gate: Semaphore::new(1),
        }
    }

    pub fn enabled(&self) -> bool {
        self.tts_url.is_some()
    }

    pub async fn free_gpu_if_enabled(&self) {
        let Some(base) = self.tts_url.as_deref() else {
            return;
        };
        if let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
        {
            let _ = client.post(format!("{base}/free")).send().await;
        }
    }
}

fn var(k: &str) -> Option<String> {
    std::env::var(k)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn is_valid_audio_filename(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("aud-") else {
        return false;
    };
    let Some((stem, ext)) = rest.rsplit_once('.') else {
        return false;
    };
    matches!(ext, "wav" | "mp3" | "ogg" | "flac")
        && !stem.is_empty()
        && stem.len() <= 64
        && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn content_type_for_ext(ext: &str) -> &'static str {
    match ext {
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        _ => "audio/wav",
    }
}

fn new_audio_filename(ext: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("aud-{ns:016x}{seq:08x}.{ext}")
}

pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    Ok(Json(json!({
        "enabled": s.audio.enabled(),
    })))
}

#[derive(Deserialize)]
pub struct SpeechReq {
    pub text: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub voice_style: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
}

pub async fn generate(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<SpeechReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let Some(base) = s.audio.tts_url.as_deref() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "speech generation is not configured on the server",
        ));
    };

    let text = req.text.trim();
    if text.is_empty() || text.chars().count() > 12000 {
        return Err(ApiError::bad_request("text must be 1-12000 characters"));
    }

    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    let ext = match fmt.as_str() {
        "mp3" => "mp3",
        "opus" | "ogg" => "ogg",
        "flac" => "flac",
        _ => "wav",
    };

    let _permit = s
        .sidecar_gate
        .acquire()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    if let Some(comfy) = s.video.comfy_url.as_deref().or(s.images.comfy_url.as_deref()) {
        crate::video::free_comfy_gpu(comfy).await;
    }

    let client = reqwest::Client::builder()
        .timeout(SYNTH_TIMEOUT)
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let mut payload = json!({
        "text": text,
        "response_format": if ext == "ogg" { "opus" } else { ext },
    });
    if let Some(v) = req.voice.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        payload["voice"] = json!(v);
    }
    if let Some(st) = req.voice_style.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        payload["voice_style"] = json!(st);
    }

    let t0 = Instant::now();
    let resp = client
        .post(format!("{base}/synthesize"))
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("speech service unreachable: {e}"),
            )
        })?;
    if !resp.status().is_success() {
        let txt = resp.text().await.unwrap_or_default();
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("speech synthesis error: {txt}"),
        ));
    }

    let duration_ms: u64 = resp
        .headers()
        .get("x-audio-duration-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let sample_rate: u32 = resp
        .headers()
        .get("x-sample-rate")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(44100);
    let audio_bytes = resp.bytes().await.map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("failed to read synthesized audio: {e}"),
        )
    })?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;

    tokio::fs::create_dir_all(&s.audio.audio_dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("mkdir audio: {e}")))?;
    let filename = new_audio_filename(ext);
    let path = s.audio.audio_dir.join(&filename);
    tokio::fs::write(&path, &audio_bytes)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("write audio: {e}")))?;

    Ok(Json(json!({
        "url": format!("/studio/v1/audio/{filename}"),
        "filename": filename,
        "duration_ms": duration_ms,
        "sample_rate": sample_rate,
        "elapsed_ms": elapsed_ms,
    })))
}

pub async fn serve(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(file): Path<String>,
) -> ApiResult<Response> {
    s.tenant(&headers)?;
    if !is_valid_audio_filename(&file) {
        return Err(ApiError::bad_request("invalid audio filename"));
    }
    let path = s.audio.audio_dir.join(&file);
    let data = tokio::fs::read(&path)
        .await
        .map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "audio not found"))?;
    let ext = file.rsplit_once('.').map(|(_, e)| e).unwrap_or("wav");
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type_for_ext(ext))
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CACHE_CONTROL, "private, max-age=86400")
        .body(Body::from(data))
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_filename_validation_blocks_traversal() {
        assert!(is_valid_audio_filename("aud-0123456789abcdef.wav"));
        assert!(is_valid_audio_filename("aud-abc123.mp3"));
        assert!(!is_valid_audio_filename("../etc/passwd"));
        assert!(!is_valid_audio_filename("aud-../x.wav"));
        assert!(!is_valid_audio_filename("foo.wav"));
        assert!(!is_valid_audio_filename("aud-123.exe"));
    }
}
