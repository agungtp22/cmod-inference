//! `/studio/v1/*`: chat history and preferences for the web UI.
//!
//! Every route except `info` takes the same API keys as the engine (`Authorization: Bearer` or
//! `x-api-key`), and data is partitioned by the tenant id derived from that key.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::db::{self, Db};
use crate::{vendor, Studio};

const MAX_IMPORT_THREADS: usize = 5_000;
const MAX_PREFS_BYTES: usize = 1 << 20;
const MAX_TITLE_CHARS: usize = 300;

pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into() }
    }
    pub(crate) fn message(&self) -> &str {
        &self.message
    }
    pub(crate) fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    fn not_found() -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found_error", "thread not found")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if self.status.is_server_error() {
            tracing::warn!(status = %self.status, "studio: {}", self.message);
        }
        (self.status, Json(json!({ "error": { "message": self.message, "type": self.kind } }))).into_response()
    }
}

pub(crate) type ApiResult<T> = Result<T, ApiError>;

impl Studio {
    pub(crate) fn tenant(&self, headers: &HeaderMap) -> ApiResult<String> {
        if !cmod_auth::authorize(headers, &self.api_keys) {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key",
            ));
        }
        Ok(cmod_auth::resolve_tenant_id(headers, &self.api_keys))
    }

    fn db(&self) -> ApiResult<Arc<Db>> {
        self.db.clone().ok_or_else(|| {
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
        })
    }

    /// Authenticate, then run a database call on the blocking pool.
    async fn run<T, F>(&self, headers: &HeaderMap, f: F) -> ApiResult<T>
    where
        T: Send + 'static,
        F: FnOnce(&Db, &str) -> anyhow::Result<T> + Send + 'static,
    {
        let tenant = self.tenant(headers)?;
        let db = self.db()?;
        tokio::task::spawn_blocking(move || f(&db, &tenant))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))
    }
}

fn parse_json(body: &[u8]) -> ApiResult<Value> {
    serde_json::from_slice(body).map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))
}

fn raw_json(text: String) -> Response {
    ([(header::CONTENT_TYPE, "application/json")], text).into_response()
}

fn check_id(id: &str) -> ApiResult<()> {
    if db::valid_id(id) {
        Ok(())
    } else {
        Err(ApiError::bad_request("invalid thread id"))
    }
}

/// Unauthenticated: lets the UI discover whether server storage exists before it has a key.
/// Carries nothing private (no paths, no counts).
pub async fn info(State(s): State<Arc<Studio>>) -> Json<Value> {
    Json(json!({
        "name": "cmod-studio",
        "version": env!("CARGO_PKG_VERSION"),
        "db": s.db.is_some(),
        "db_error": s.db_error,
        "auth": !s.api_keys.is_empty(),
        "login": s.login.is_some(),
        "vendor_base": "/studio/vendor/",
        "vendor": vendor::manifest(),
    }))
}

pub async fn list_threads(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let threads = s.run(&headers, |db, t| db.list(t)).await?;
    Ok(Json(json!({ "threads": threads })))
}

pub async fn get_thread(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    check_id(&id)?;
    match s.run(&headers, move |db, t| db.get(t, &id)).await? {
        Some(text) => Ok(raw_json(text)),
        None => Err(ApiError::not_found()),
    }
}

pub async fn put_thread(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let thread = parse_json(&body)?;
    let body_id = db::validate_thread(&thread).map_err(|e| ApiError::bad_request(e.to_string()))?;
    if body_id != id {
        return Err(ApiError::bad_request("thread id in the body does not match the URL"));
    }
    s.run(&headers, move |db, t| db.put(t, &thread)).await?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
pub struct ThreadPatch {
    title: Option<String>,
    pinned: Option<bool>,
}

pub async fn patch_thread(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    check_id(&id)?;
    let p: ThreadPatch = serde_json::from_slice(&body).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let title = p.title.map(|t| t.trim().chars().take(MAX_TITLE_CHARS).collect::<String>());
    if title.as_deref() == Some("") {
        return Err(ApiError::bad_request("title must not be empty"));
    }
    let found = s
        .run(&headers, move |db, t| db.patch(t, &id, title.as_deref(), p.pinned))
        .await?;
    if !found {
        return Err(ApiError::not_found());
    }
    Ok(Json(json!({ "ok": true })))
}

pub async fn delete_thread(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    check_id(&id)?;
    let tenant = s.tenant(&headers)?;
    let id_for_db = id.clone();
    let deleted = s.run(&headers, move |db, t| db.delete(t, &id_for_db)).await?;
    s.workspaces.remove_workspace(&tenant, &id).await;
    Ok(Json(json!({ "ok": true, "deleted": deleted })))
}

pub async fn delete_all(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let n = s.run(&headers, |db, t| db.delete_all(t)).await?;
    Ok(Json(json!({ "ok": true, "deleted": n })))
}

/// Bulk upload, used once to move chats from browser storage. Body: `{"threads": [...]}`.
/// Existing threads are only overwritten by newer copies.
pub async fn import_threads(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let mut v = parse_json(&body)?;
    let Some(threads) = v.get_mut("threads").and_then(Value::as_array_mut).map(std::mem::take) else {
        return Err(ApiError::bad_request("body must be {\"threads\": [...]}"));
    };
    if threads.len() > MAX_IMPORT_THREADS {
        return Err(ApiError::bad_request(format!("at most {MAX_IMPORT_THREADS} threads per import")));
    }
    for (i, t) in threads.iter().enumerate() {
        db::validate_thread(t).map_err(|e| ApiError::bad_request(format!("threads[{i}]: {e}")))?;
    }
    let total = threads.len();
    let n = s.run(&headers, move |db, t| db.import(t, &threads)).await?;
    Ok(Json(json!({ "ok": true, "imported": n, "skipped": total - n })))
}

#[derive(Deserialize)]
pub struct SearchQuery {
    q: String,
    limit: Option<usize>,
}

pub async fn search(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Query(q): Query<SearchQuery>,
) -> ApiResult<Json<Value>> {
    let limit = q.limit.unwrap_or(30).clamp(1, 100);
    let hits = s.run(&headers, move |db, t| db.search(t, &q.q, limit)).await?;
    Ok(Json(json!({
        "hits": hits,
        "mark": [db::MARK_START.to_string(), db::MARK_END.to_string()],
    })))
}

pub async fn get_prefs(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Response> {
    let prefs = s.run(&headers, |db, t| db.get_prefs(t)).await?;
    Ok(raw_json(prefs.unwrap_or_else(|| "{}".into())))
}

pub async fn put_prefs(State(s): State<Arc<Studio>>, headers: HeaderMap, body: Bytes) -> ApiResult<Json<Value>> {
    if body.len() > MAX_PREFS_BYTES {
        return Err(ApiError::bad_request("preferences are too large"));
    }
    let prefs = parse_json(&body)?;
    if !prefs.is_object() {
        return Err(ApiError::bad_request("preferences must be a JSON object"));
    }
    s.run(&headers, move |db, t| db.put_prefs(t, &prefs)).await?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
pub struct UsageQuery {
    range: Option<String>,
    /// Minutes east of UTC (e.g. 420 for WIB) for chart bucket grouping.
    tz: Option<i64>,
    limit: Option<usize>,
    offset: Option<usize>,
}

/// GET /studio/v1/usage?range=24h|7d|30d|all&tz=420&limit=50&offset=0
/// Returns token & latency analytics strictly scoped to the caller's own account/tenant.
pub async fn get_usage(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Query(q): Query<UsageQuery>,
) -> ApiResult<Json<Value>> {
    let range = q.range.as_deref().unwrap_or("30d").to_ascii_lowercase();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (since_ts, hourly, norm_range) = match range.as_str() {
        "24h" | "1d" => (now - 86_400, true, "24h"),
        "7d" => (now - 7 * 86_400, false, "7d"),
        "all" => (0, false, "all"),
        _ => (now - 30 * 86_400, false, "30d"),
    };
    let tz = q.tz.unwrap_or(0).clamp(-720, 840);
    let limit = q.limit.unwrap_or(50).clamp(1, 200);
    let offset = q.offset.unwrap_or(0).min(1_000_000);
    let user = headers
        .get(crate::login::USER_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let analytics = s
        .run(&headers, move |db, t| db.usage_analytics(t, since_ts, tz, hourly, limit, offset))
        .await?;
    Ok(Json(json!({
        "range": norm_range,
        "hourly": hourly,
        "user": user,
        "limit": limit,
        "offset": offset,
        "totals": analytics.totals,
        "series": analytics.series,
        "by_source": analytics.by_source,
        "by_model": analytics.by_model,
        "recent": analytics.recent,
    })))
}
