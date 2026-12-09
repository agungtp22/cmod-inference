//! OpenAI-compatible `POST /v1/audio/speech` backed by a local TTS sidecar
//! (`CMOD_TTS_URL`, e.g. `http://127.0.0.1:8189`).

use std::sync::OnceLock;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Semaphore;

use crate::AppState;

const SYNTH_TIMEOUT: Duration = Duration::from_secs(300);

static TTS_GATE: OnceLock<Semaphore> = OnceLock::new();

fn tts_gate() -> &'static Semaphore {
    TTS_GATE.get_or_init(|| Semaphore::new(1))
}

fn var(k: &str) -> Option<String> {
    std::env::var(k)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Best-effort hook called by the image generator before running on GPU 1 so the
/// TTS sidecar releases GPU memory immediately without waiting for idle timeout.
pub async fn free_tts_gpu_if_configured() {
    let Some(base) = var("CMOD_TTS_URL").map(|u| u.trim_end_matches('/').to_string()) else {
        return;
    };
    if let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
    {
        let _ = client.post(format!("{base}/free")).send().await;
    }
}

#[derive(Deserialize)]
pub struct SpeechRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub voice_style: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub cfg_value: Option<f32>,
    #[serde(default)]
    pub inference_timesteps: Option<u32>,
}

fn err_resp(status: StatusCode, ty: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "error": { "message": msg.into(), "type": ty } })),
    )
        .into_response()
}

/// `POST /v1/audio/speech` — OpenAI Audio Speech API compatible endpoint.
pub async fn speech(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if !crate::auth::authorize(&headers, &state.config.server.api_keys) {
        return err_resp(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let Some(base) = var("CMOD_TTS_URL").map(|u| u.trim_end_matches('/').to_string()) else {
        return err_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "speech generation is not configured on the server",
        );
    };

    let text = req.input.trim();
    if text.is_empty() || text.chars().count() > 12000 {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "input must be 1-12000 characters",
        );
    }

    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac" | "opus" | "aac" | "pcm") {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "response_format must be wav, mp3, flac, opus, aac, or pcm",
        );
    }

    let _model = req.model.as_deref();
    let voice_style = req
        .voice_style
        .as_deref()
        .or(req.instructions.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let _permit = match tts_gate().acquire().await {
        Ok(p) => p,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };

    let client = match reqwest::Client::builder().timeout(SYNTH_TIMEOUT).build() {
        Ok(c) => c,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };

    let mut payload = json!({
        "text": text,
        "response_format": fmt,
    });
    if let Some(v) = req.voice.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        payload["voice"] = json!(v);
    }
    if let Some(s) = voice_style {
        payload["voice_style"] = json!(s);
    }
    if let Some(cfg) = req.cfg_value {
        payload["cfg_value"] = json!(cfg.clamp(1.0, 5.0));
    }
    if let Some(steps) = req.inference_timesteps {
        payload["inference_timesteps"] = json!(steps.clamp(4, 30));
    }

    let resp = match client
        .post(format!("{base}/synthesize"))
        .json(&payload)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return err_resp(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("speech service unreachable: {e}"),
            );
        }
    };

    if !resp.status().is_success() {
        let txt = resp.text().await.unwrap_or_default();
        return err_resp(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("speech synthesis error: {txt}"),
        );
    }

    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("audio/wav")
        .to_string();
    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return err_resp(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("failed to read synthesized audio: {e}"),
            );
        }
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
