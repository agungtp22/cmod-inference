//! Reverse proxy to the engine for the standalone `cmod-studio` process, so the browser talks to
//! one origin (no CORS) and the engine key can stay on the server instead of in the browser.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde_json::json;

/// Engine paths the UI uses. Anything else is not forwarded.
const FORWARDED: &[&str] = &["/v1/", "/cmod/v1/", "/metrics"];
/// Health checks stay open even when studio requires a key.
const OPEN: &[&str] = &["/healthz", "/readyz"];

pub struct ProxyConfig {
    /// Engine base URL, e.g. `http://127.0.0.1:8790`.
    pub engine: String,
    /// Key the engine expects. Sent on every forwarded request that doesn't carry its own.
    pub engine_key: Option<String>,
    /// Keys clients must present to studio. When set, the client's key is checked here and then
    /// replaced by `engine_key`, so studio keys and engine keys can differ.
    pub client_keys: Vec<String>,
}

struct Proxy {
    cfg: ProxyConfig,
    http: reqwest::Client,
}

pub fn router(cfg: ProxyConfig) -> anyhow::Result<Router> {
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()?;
    let mut cfg = cfg;
    cfg.engine = cfg.engine.trim_end_matches('/').to_string();
    Ok(Router::new().fallback(forward).with_state(Arc::new(Proxy { cfg, http })))
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection" | "keep-alive" | "proxy-authenticate" | "proxy-authorization" | "te" | "trailer"
            | "transfer-encoding" | "upgrade" | "host" | "content-length"
    )
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, axum::Json(json!({ "error": { "message": message, "type": "proxy_error" } }))).into_response()
}

async fn forward(State(p): State<Arc<Proxy>>, req: Request) -> Response {
    let path = req.uri().path();
    let open = OPEN.contains(&path);
    if !open && !FORWARDED.iter().any(|f| path.starts_with(f) || path == f.trim_end_matches('/')) {
        return error(StatusCode::NOT_FOUND, "not found");
    }
    let has_client_keys = !p.cfg.client_keys.is_empty();
    if has_client_keys && !open && !cmod_auth::authorize(req.headers(), &p.cfg.client_keys) {
        return error(StatusCode::UNAUTHORIZED, "invalid or missing API key");
    }

    let url = format!("{}{}", p.cfg.engine, req.uri().path_and_query().map_or(path, |pq| pq.as_str()));
    let mut headers = HeaderMap::new();
    for (k, v) in req.headers() {
        if !is_hop_by_hop(k) {
            headers.append(k.clone(), v.clone());
        }
    }
    let client_sent_key = cmod_auth::extract_api_key(&headers).is_some();
    if has_client_keys || !client_sent_key {
        headers.remove(header::AUTHORIZATION);
        headers.remove("x-api-key");
        if let Some(k) = &p.cfg.engine_key {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {k}")) {
                headers.insert(header::AUTHORIZATION, v);
            }
        }
    }

    let method = req.method().clone();
    let body = reqwest::Body::wrap_stream(req.into_body().into_data_stream());
    let upstream = match p.http.request(method, &url).headers(headers).body(body).send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(%url, "cmod-studio proxy: {e}");
            return error(StatusCode::BAD_GATEWAY, "inference engine is unreachable");
        }
    };

    let mut res = Response::builder().status(upstream.status());
    if let Some(h) = res.headers_mut() {
        for (k, v) in upstream.headers() {
            if !is_hop_by_hop(k) || k == header::CONTENT_LENGTH {
                h.append(k.clone(), v.clone());
            }
        }
    }
    // Streamed through chunk by chunk, so SSE token streams arrive as they are generated.
    res.body(Body::from_stream(upstream.bytes_stream()))
        .unwrap_or_else(|_| error(StatusCode::BAD_GATEWAY, "invalid upstream response"))
}
