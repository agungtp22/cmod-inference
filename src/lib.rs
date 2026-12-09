pub mod audio;
pub mod auth;
pub mod backend;
pub mod cache;
pub mod config;
pub mod control;
pub mod hardware;
pub mod images;
pub mod ir;
pub mod models;
pub mod presets;
pub mod protocol;
pub mod scanner;
pub mod scheduler;
pub mod telemetry;
pub mod tui;
pub mod video;

use std::sync::Arc;

use axum::http::{HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tower_http::trace::TraceLayer;

use crate::backend::InferenceBackend;
use crate::cache::TieredKvCache;
use crate::config::{is_loopback_bind, InferenceConfig, ServerConfig};
use crate::hardware::HardwareReport;
use crate::models::DownloadManager;
use crate::scheduler::PriorityScheduler;
use crate::telemetry::TelemetryStore;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<InferenceConfig>,
    pub backend: Arc<dyn InferenceBackend>,
    pub scheduler: Arc<PriorityScheduler>,
    pub hardware: Arc<HardwareReport>,
    pub kv_cache: Arc<TieredKvCache>,
    pub downloads: Arc<DownloadManager>,
    pub telemetry: Arc<TelemetryStore>,
}

fn build_cors_layer(cfg: &ServerConfig) -> CorsLayer {
    if cfg.cors_origins.iter().any(|o| o.trim() == "*") {
        return CorsLayer::permissive();
    }
    if !cfg.cors_origins.is_empty() {
        let allowed: Vec<HeaderValue> = cfg
            .cors_origins
            .iter()
            .filter_map(|o| HeaderValue::from_str(o.trim()).ok())
            .collect();
        return CorsLayer::new()
            .allow_origin(AllowOrigin::list(allowed))
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            .allow_headers(Any);
    }
    if is_loopback_bind(&cfg.bind) {
        CorsLayer::permissive()
    } else {
        // Non-loopback (0.0.0.0 or specific LAN/VPC IP) without --cors-origin:
        // restrict to same-origin only (no Access-Control-Allow-Origin wildcard).
        CorsLayer::new()
    }
}

/// The engine's own routes. The web UI is not part of the engine: with the `studio` feature,
/// `main` merges `cmod_studio::router` (which owns `/`) into this router.
pub fn build_router(state: AppState) -> Router {
    let cors = build_cors_layer(&state.config.server);
    let router = Router::new();
    #[cfg(not(feature = "studio"))]
    let router = router.route("/", get(engine_only_index));
    router
        // OpenAI-compatible API
        .route("/v1/chat/completions", post(protocol::openai::chat_completions))
        .route("/v1/embeddings", post(protocol::openai::embeddings))
        .route("/v1/images/generations", post(images::generations))
        .route("/v1/videos/generations", post(video::generations))
        .route("/v1/audio/speech", post(audio::speech))
        .route("/v1/models", get(protocol::openai::list_models))
        .route("/v1/models/{id}", get(protocol::openai::get_model))
        // Anthropic Messages API
        .route("/v1/messages", post(protocol::anthropic::messages))
        .route("/v1/messages/count_tokens", post(protocol::anthropic::count_tokens))
        // cmod Control, Telemetry, Prometheus & Model Recommender/Downloader Plane
        .route("/healthz", get(control::healthz))
        .route("/readyz", get(control::readyz))
        .route("/metrics", get(control::metrics))
        .route("/cmod/v1/hardware", get(control::hardware))
        .route("/cmod/v1/status", get(control::status))
        .route("/cmod/v1/presets", get(control::presets))
        .route("/cmod/v1/models/recommend", get(control::recommend_models))
        .route("/cmod/v1/models/local", get(control::local_models))
        .route("/cmod/v1/models/scan", post(control::scan_model))
        .route("/cmod/v1/models/pull", post(control::start_model_pull))
        .route("/cmod/v1/models/pull/{id}", get(control::model_pull_status))
        // Agent clients (Zed, Claude Code) resend the whole thread with every image as base64:
        // the 2 MB axum default rejected such requests (413) long before the context was full.
        .layer(axum::extract::DefaultBodyLimit::max(max_body_bytes()))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Largest accepted request body (`CMOD_MAX_BODY_MB`, default 64 MB).
fn max_body_bytes() -> usize {
    let mb = std::env::var("CMOD_MAX_BODY_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
    mb.max(1) * 1024 * 1024
}

#[cfg(not(feature = "studio"))]
async fn engine_only_index() -> &'static str {
    "cmod-inference engine. The web UI is not built in (cargo feature `studio`); \
     run `cmod-studio --engine <this URL>` or use the API at /v1.\n"
}
