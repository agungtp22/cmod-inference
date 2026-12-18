//! `/studio/v1/mcp/*`: Model Context Protocol (MCP) client for cmod Studio,
//! supporting both **Streamable HTTP / SSE** (`transport: "http"`) and local
//! **stdio** (`transport: "stdio"`, admin-only) MCP servers.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

use crate::api::{ApiError, ApiResult};
use crate::db::Db;
use crate::Studio;

const MCP_TIMEOUT: Duration = Duration::from_secs(60);
const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
pub const TARGET_CUSTOM_HTTP: &str = "__custom_http__";
pub const TARGET_CUSTOM_STDIO: &str = "__custom_stdio__";

fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn default_policy_for(role: &str, target: &str) -> bool {
    if role == "admin" {
        return true;
    }
    match target {
        TARGET_CUSTOM_STDIO => false,
        TARGET_CUSTOM_HTTP => matches!(role, "sysadmin" | "manager"),
        // Default MCP servers default to allowed so existing deployments keep working until restricted.
        _ => true,
    }
}

pub fn resolve_role_policy(db: Option<&Db>, role: &str, target: &str) -> bool {
    if role == "admin" {
        return true;
    }
    if let Some(db) = db {
        if let Ok(Some(allowed)) = db.mcp_role_policy_get(role, target) {
            return allowed;
        }
    }
    default_policy_for(role, target)
}

pub fn check_mcp_access(s: &Studio, headers: &HeaderMap, target: &str) -> bool {
    let Some(username) = headers.get(crate::login::USER_HEADER).and_then(|v| v.to_str().ok()) else {
        // Direct engine API key (no Studio user session).
        return true;
    };
    let role = headers
        .get(crate::login::ROLE_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("user");
    if role == "admin" {
        return true;
    }
    if let Some(db) = s.db.as_deref() {
        if let Ok(Some(allowed)) = db.mcp_user_override_get(username, target) {
            return allowed;
        }
    }
    resolve_role_policy(s.db.as_deref(), role, target)
}

fn require_mcp_access(s: &Studio, headers: &HeaderMap, target: &str, label: &str) -> ApiResult<()> {
    if check_mcp_access(s, headers, target) {
        Ok(())
    } else {
        Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_error",
            format!("your account does not have MCP privilege for {label}"),
        ))
    }
}

fn is_known_target(db: Option<&Db>, target: &str) -> bool {
    target == TARGET_CUSTOM_HTTP
        || target == TARGET_CUSTOM_STDIO
        || all_managed_servers(db).iter().any(|(s, _, _)| s.id == target)
}

fn is_valid_server_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.starts_with("__")
        && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'))
}

#[derive(Clone, Deserialize)]
pub struct DefaultMcpServer {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub transport: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
}

fn default_servers_from_env() -> Vec<DefaultMcpServer> {
    let Ok(raw) = std::env::var("CMOD_DEFAULT_MCP_SERVERS") else {
        return Vec::new();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    match serde_json::from_str::<Vec<DefaultMcpServer>>(trimmed) {
        Ok(list) => list,
        Err(e) => {
            tracing::warn!(error = %e, "cmod-studio: invalid CMOD_DEFAULT_MCP_SERVERS JSON");
            Vec::new()
        }
    }
}

fn server_from_row(r: crate::db::McpServerRow) -> (DefaultMcpServer, bool) {
    let headers: HashMap<String, String> = serde_json::from_str(&r.headers_json).unwrap_or_default();
    let args: Vec<String> = serde_json::from_str(&r.args_json).unwrap_or_default();
    let env: HashMap<String, String> = serde_json::from_str(&r.env_json).unwrap_or_default();
    let srv = DefaultMcpServer {
        id: r.id,
        name: r.name,
        transport: Some(r.transport),
        url: if r.url.trim().is_empty() { None } else { Some(r.url) },
        headers,
        command: if r.command.trim().is_empty() { None } else { Some(r.command) },
        args,
        env,
    };
    (srv, r.enabled)
}

/// Merges env-configured default servers with DB-managed servers (DB wins on matching `id`).
fn all_managed_servers(db: Option<&Db>) -> Vec<(DefaultMcpServer, bool, &'static str)> {
    let mut out: Vec<(DefaultMcpServer, bool, &'static str)> = default_servers_from_env()
        .into_iter()
        .map(|s| (s, true, "env"))
        .collect();
    if let Some(db) = db {
        if let Ok(rows) = db.mcp_servers() {
            for r in rows {
                let (srv, enabled) = server_from_row(r);
                if let Some(existing) = out.iter_mut().find(|(s, _, _)| s.id == srv.id) {
                    *existing = (srv, enabled, "db");
                } else {
                    out.push((srv, enabled, "db"));
                }
            }
        }
    }
    out
}

fn find_default_server(db: Option<&Db>, id: &str) -> Option<DefaultMcpServer> {
    all_managed_servers(db)
        .into_iter()
        .find(|(s, enabled, _)| *enabled && s.id == id)
        .map(|(s, _, _)| s)
}

/// `GET /studio/v1/mcp/defaults` — returns enabled server-configured MCP servers
/// permitted for the current user, plus their custom MCP privileges.
pub async fn list_defaults(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let servers: Vec<Value> = all_managed_servers(s.db.as_deref())
        .into_iter()
        .filter(|(srv, enabled, _)| *enabled && check_mcp_access(&s, &headers, &srv.id))
        .map(|(srv, _, _)| {
            let tr = if is_stdio(srv.transport.as_deref(), srv.command.as_deref(), srv.url.as_deref()) {
                "stdio"
            } else {
                "http"
            };
            json!({
                "id": srv.id,
                "name": srv.name,
                "transport": tr,
                "default": true,
            })
        })
        .collect();
    let custom_http = check_mcp_access(&s, &headers, TARGET_CUSTOM_HTTP);
    let custom_stdio = check_mcp_access(&s, &headers, TARGET_CUSTOM_STDIO);
    Ok(Json(json!({
        "servers": servers,
        "privileges": {
            "custom_http": custom_http,
            "custom_stdio": custom_stdio,
        }
    })))
}

/// `GET /studio/v1/mcp/servers` (admin) — lists all managed MCP servers (env + DB) with full config.
pub async fn list_managed_servers(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let env_ids: std::collections::HashSet<String> =
        default_servers_from_env().into_iter().map(|s| s.id).collect();
    let servers: Vec<Value> = all_managed_servers(s.db.as_deref())
        .into_iter()
        .map(|(srv, enabled, source)| {
            let tr = if is_stdio(srv.transport.as_deref(), srv.command.as_deref(), srv.url.as_deref()) {
                "stdio"
            } else {
                "http"
            };
            json!({
                "id": srv.id,
                "name": srv.name,
                "transport": tr,
                "url": srv.url.unwrap_or_default(),
                "headers": srv.headers,
                "command": srv.command.unwrap_or_default(),
                "args": srv.args,
                "env": srv.env,
                "enabled": enabled,
                "source": source,
                "in_env": env_ids.contains(&srv.id),
            })
        })
        .collect();
    Ok(Json(json!({ "servers": servers })))
}

#[derive(Deserialize)]
pub struct UpsertMcpServerReq {
    pub name: String,
    #[serde(default)]
    pub transport: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

/// `PUT /studio/v1/mcp/servers/{id}` (admin) — creates or updates a DB-managed MCP server.
pub async fn upsert_managed_server(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<UpsertMcpServerReq>,
) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let db = s.db.as_deref().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id = id.trim().to_ascii_lowercase();
    if !is_valid_server_id(&id) {
        return Err(ApiError::bad_request(
            "server id must be 1-64 lowercase chars (a-z, 0-9, '-', '_') and cannot start with '__'",
        ));
    }
    let name = req.name.trim();
    if name.is_empty() || name.len() > 80 {
        return Err(ApiError::bad_request("server name must be 1-80 characters"));
    }
    let transport = match req.transport.trim().to_ascii_lowercase().as_str() {
        "stdio" => "stdio",
        "http" | "sse" => "http",
        "" => {
            if !req.command.trim().is_empty() && req.url.trim().is_empty() {
                "stdio"
            } else {
                "http"
            }
        }
        _ => return Err(ApiError::bad_request("transport must be 'http' or 'stdio'")),
    };
    if transport == "http" {
        validate_mcp_url(&req.url)?;
    } else if req.command.trim().is_empty() {
        return Err(ApiError::bad_request("stdio MCP server requires a command"));
    }
    let row = crate::db::McpServerRow {
        id: id.clone(),
        name: name.to_string(),
        transport: transport.to_string(),
        url: req.url.trim().to_string(),
        headers_json: serde_json::to_string(&req.headers).unwrap_or_else(|_| "{}".into()),
        command: req.command.trim().to_string(),
        args_json: serde_json::to_string(&req.args).unwrap_or_else(|_| "[]".into()),
        env_json: serde_json::to_string(&req.env).unwrap_or_else(|_| "{}".into()),
        enabled: req.enabled,
        updated: now_secs(),
    };
    db.mcp_server_upsert(&row)
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    let by = headers.get(crate::login::USER_HEADER).and_then(|v| v.to_str().ok());
    tracing::info!(%id, transport, enabled = req.enabled, by = ?by, "studio: managed MCP server saved");
    Ok(Json(json!({ "ok": true, "id": id })))
}

/// `DELETE /studio/v1/mcp/servers/{id}` (admin) — deletes a DB-managed MCP server.
pub async fn delete_managed_server(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let db = s.db.as_deref().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id = id.trim().to_ascii_lowercase();
    let deleted = db
        .mcp_server_delete(&id)
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    if !deleted {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "MCP server is not stored in database (env-only servers are configured in web.env)",
        ));
    }
    let by = headers.get(crate::login::USER_HEADER).and_then(|v| v.to_str().ok());
    tracing::info!(%id, by = ?by, "studio: managed MCP server deleted");
    Ok(Json(json!({ "ok": true })))
}

/// `GET /studio/v1/mcp/privileges` (admin) — returns the full role matrix, targets, and user overrides.
pub async fn get_privileges(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let db = s.db.as_deref().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let mut targets: Vec<Value> = all_managed_servers(Some(db))
        .into_iter()
        .map(|(srv, enabled, _)| {
            let tr = if is_stdio(srv.transport.as_deref(), srv.command.as_deref(), srv.url.as_deref()) {
                "stdio"
            } else {
                "http"
            };
            json!({
                "id": srv.id,
                "name": srv.name,
                "kind": "default",
                "transport": tr,
                "enabled": enabled,
            })
        })
        .collect();
    targets.push(json!({
        "id": TARGET_CUSTOM_HTTP,
        "name": "Custom HTTP MCP",
        "kind": "custom_http",
        "transport": "http",
    }));
    targets.push(json!({
        "id": TARGET_CUSTOM_STDIO,
        "name": "Custom Stdio MCP",
        "kind": "custom_stdio",
        "transport": "stdio",
    }));

    let saved_roles = db
        .mcp_role_policies()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    let saved_map: HashMap<(&str, &str), bool> = saved_roles
        .iter()
        .map(|r| ((r.role.as_str(), r.target.as_str()), r.allowed))
        .collect();

    let roles_order = ["admin", "sysadmin", "manager", "user"];
    let mut role_matrix = serde_json::Map::new();
    for role in roles_order {
        let mut row = serde_json::Map::new();
        for t in &targets {
            let tid = t["id"].as_str().unwrap_or("");
            let allowed = if role == "admin" {
                true
            } else {
                saved_map
                    .get(&(role, tid))
                    .copied()
                    .unwrap_or_else(|| default_policy_for(role, tid))
            };
            row.insert(tid.to_string(), Value::Bool(allowed));
        }
        role_matrix.insert(role.to_string(), Value::Object(row));
    }

    let overrides = db
        .mcp_user_overrides()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;

    Ok(Json(json!({
        "roles": roles_order,
        "targets": targets,
        "role_matrix": role_matrix,
        "user_overrides": overrides,
    })))
}

#[derive(Deserialize)]
pub struct RolePrivilegeReq {
    pub role: String,
    pub target: String,
    pub allowed: bool,
}

/// `PUT /studio/v1/mcp/privileges/role` (admin) — updates one cell in the role × target matrix.
pub async fn set_role_privilege(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<RolePrivilegeReq>,
) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let db = s.db.as_deref().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let role = req.role.trim();
    if !crate::login::is_valid_role(role) {
        return Err(ApiError::bad_request("invalid role"));
    }
    if role == "admin" {
        return Err(ApiError::bad_request("admin always has full MCP privileges"));
    }
    let target = req.target.trim();
    if !is_known_target(Some(db), target) {
        return Err(ApiError::bad_request("unknown MCP privilege target"));
    }
    db.mcp_role_policy_set(role, target, req.allowed, now_secs())
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    let by = headers.get(crate::login::USER_HEADER).and_then(|v| v.to_str().ok());
    tracing::info!(role, target, allowed = req.allowed, by = ?by, "studio: MCP role privilege updated");
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
pub struct UserOverrideReq {
    pub username: String,
    pub target: String,
    /// `Some(true)` = allow, `Some(false)` = deny, `None` = inherit from role.
    pub allowed: Option<bool>,
}

/// `PUT /studio/v1/mcp/privileges/user` (admin) — sets or clears a per-user MCP privilege override.
pub async fn set_user_override(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<UserOverrideReq>,
) -> ApiResult<Json<Value>> {
    crate::login::require_admin(&s, &headers)?;
    let db = s.db.as_deref().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let username = crate::login::normalize_username(&req.username)
        .ok_or_else(|| ApiError::bad_request("invalid username"))?;
    let target = req.target.trim();
    if target.is_empty() || (req.allowed.is_some() && !is_known_target(Some(db), target)) {
        return Err(ApiError::bad_request("unknown MCP privilege target"));
    }
    db.mcp_user_override_set(&username, target, req.allowed, now_secs())
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    let by = headers.get(crate::login::USER_HEADER).and_then(|v| v.to_str().ok());
    tracing::info!(%username, target, allowed = ?req.allowed, by = ?by, "studio: MCP user override updated");
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
pub struct McpToolsReq {
    #[serde(default)]
    pub default_id: Option<String>,
    #[serde(default)]
    pub transport: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
}

#[derive(Deserialize)]
pub struct McpCallReq {
    #[serde(default)]
    pub default_id: Option<String>,
    #[serde(default)]
    pub transport: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

fn is_stdio(transport: Option<&str>, command: Option<&str>, url: Option<&str>) -> bool {
    match transport.map(|t| t.trim().to_ascii_lowercase()).as_deref() {
        Some("stdio") => true,
        Some("http") | Some("sse") => false,
        _ => command.is_some_and(|c| !c.trim().is_empty()) && url.map_or(true, |u| u.trim().is_empty()),
    }
}

fn validate_mcp_url(raw: &str) -> ApiResult<String> {
    let url = raw.trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(ApiError::bad_request("MCP URL must start with http:// or https://"));
    }
    if url.len() > 2048 {
        return Err(ApiError::bad_request("MCP URL is too long"));
    }
    Ok(url.to_string())
}

fn build_headers(extra: &HashMap<String, String>, session_id: Option<&str>) -> ApiResult<HeaderMap> {
    let mut map = HeaderMap::new();
    map.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    map.insert(
        header::ACCEPT,
        HeaderValue::from_static("application/json, text/event-stream"),
    );
    if let Some(sid) = session_id {
        if let Ok(v) = HeaderValue::from_str(sid) {
            map.insert(HeaderName::from_static("mcp-session-id"), v);
        }
    }
    for (k, v) in extra {
        let name = k.trim();
        if name.is_empty() {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if matches!(lower.as_str(), "host" | "content-length" | "transfer-encoding") {
            continue;
        }
        let hn = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| ApiError::bad_request(format!("invalid header name: {name}")))?;
        let hv = HeaderValue::from_str(v.trim())
            .map_err(|_| ApiError::bad_request(format!("invalid header value for {name}")))?;
        map.insert(hn, hv);
    }
    Ok(map)
}

/// Parse a JSON-RPC response that may arrive either as plain `application/json`
/// or as `text/event-stream` (`data: {...}\n\n`).
fn parse_mcp_payload(content_type: &str, body: &str, expected_id: Option<u64>) -> ApiResult<Value> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(Value::Null);
    }
    if content_type.to_ascii_lowercase().contains("text/event-stream")
        || trimmed.starts_with("event:")
        || trimmed.starts_with("data:")
    {
        let mut last_json: Option<Value> = None;
        let mut data_buf = String::new();
        for line in trimmed.lines().chain(std::iter::once("")) {
            if let Some(rest) = line.strip_prefix("data:") {
                if !data_buf.is_empty() {
                    data_buf.push('\n');
                }
                data_buf.push_str(rest.trim());
            } else if line.trim().is_empty() && !data_buf.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(&data_buf) {
                    if let Some(eid) = expected_id {
                        if v.get("id").and_then(Value::as_u64) == Some(eid) {
                            return Ok(v);
                        }
                    }
                    last_json = Some(v);
                }
                data_buf.clear();
            }
        }
        return last_json.ok_or_else(|| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                "MCP SSE stream contained no JSON-RPC message",
            )
        });
    }
    serde_json::from_str(trimmed).map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("invalid MCP JSON response: {e}"),
        )
    })
}

async fn rpc_post(
    client: &reqwest::Client,
    url: &str,
    extra_headers: &HashMap<String, String>,
    session_id: Option<&str>,
    body: Value,
    expected_id: Option<u64>,
) -> ApiResult<(Value, Option<String>)> {
    let headers = build_headers(extra_headers, session_id)?;
    let resp = client
        .post(url)
        .headers(headers)
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!("MCP server unreachable: {e}"),
            )
        })?;
    let status = resp.status();
    let new_sid = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let preview: String = text.chars().take(400).collect();
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("MCP HTTP {status}: {preview}"),
        ));
    }
    let val = parse_mcp_payload(&ct, &text, expected_id)?;
    if let Some(err) = val.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("MCP error: {msg}"),
        ));
    }
    Ok((val, new_sid))
}

async fn init_http_session(
    client: &reqwest::Client,
    url: &str,
    extra_headers: &HashMap<String, String>,
) -> ApiResult<(Value, Option<String>)> {
    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "cmod-studio", "version": "0.1.1" }
        }
    });
    let (init_val, sid) = rpc_post(client, url, extra_headers, None, init_req, Some(1)).await?;
    let notif = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
    let _ = rpc_post(client, url, extra_headers, sid.as_deref(), notif, None).await;
    Ok((init_val.get("result").cloned().unwrap_or(Value::Null), sid))
}

async fn stdio_send(stdin: &mut tokio::process::ChildStdin, val: &Value) -> ApiResult<()> {
    let mut s = serde_json::to_string(val).unwrap_or_default();
    s.push('\n');
    stdin.write_all(s.as_bytes()).await.map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("stdio MCP write error: {e}"),
        )
    })?;
    stdin.flush().await.map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("stdio MCP flush error: {e}"),
        )
    })
}

async fn stdio_read_id(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    target_id: u64,
) -> ApiResult<Value> {
    loop {
        let line = lines
            .next_line()
            .await
            .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("stdio MCP read error: {e}")))?
            .ok_or_else(|| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", "stdio MCP process closed stdout unexpectedly"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if v.get("id").and_then(Value::as_u64) == Some(target_id) {
                if let Some(err) = v.get("error") {
                    let msg = err
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| err.to_string());
                    return Err(ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", format!("MCP error: {msg}")));
                }
                return Ok(v);
            }
        }
    }
}

/// Run an MCP stdio request (`initialize` + `notifications/initialized` + `action_req`)
/// against a local command with a hard timeout and clean teardown.
async fn run_stdio_session(
    command: &str,
    args: &[String],
    env: &HashMap<String, String>,
    action_req: Value,
    action_id: u64,
) -> ApiResult<(Value, Value)> {
    let cmd_str = command.trim();
    if cmd_str.is_empty() {
        return Err(ApiError::bad_request("stdio MCP command must not be empty"));
    }
    let mut cmd = Command::new(cmd_str);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    for (k, v) in env {
        let key = k.trim();
        if !key.is_empty() {
            cmd.env(key, v);
        }
    }
    let mut child = cmd.spawn().map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            format!("failed to spawn stdio MCP '{cmd_str}': {e}"),
        )
    })?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "missing child stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "missing child stdout"))?;
    let mut lines = BufReader::new(stdout).lines();

    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "cmod-studio", "version": "0.1.1" }
        }
    });
    let notif = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });

    let fut = async {
        stdio_send(&mut stdin, &init_req).await?;
        let init_val = stdio_read_id(&mut lines, 1).await?;
        stdio_send(&mut stdin, &notif).await?;
        stdio_send(&mut stdin, &action_req).await?;
        let action_val = stdio_read_id(&mut lines, action_id).await?;
        Ok::<(Value, Value), ApiError>((
            init_val.get("result").cloned().unwrap_or(Value::Null),
            action_val.get("result").cloned().unwrap_or(Value::Null),
        ))
    };

    let res = tokio::time::timeout(MCP_TIMEOUT, fut).await.map_err(|_| {
        ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout_error",
            "stdio MCP request timed out",
        )
    })?;
    drop(stdin);
    let _ = child.kill().await;
    res
}

/// `POST /studio/v1/mcp/tools` — connects to an HTTP or stdio MCP server and returns its tool list.
pub async fn list_tools(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<McpToolsReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    });

    let (transport, url, extra_headers, command, args, env, is_default) =
        if let Some(did) = req.default_id.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
            require_mcp_access(&s, &headers, did, &format!("server '{did}'"))?;
            let def = find_default_server(s.db.as_deref(), did).ok_or_else(|| {
                ApiError::new(StatusCode::NOT_FOUND, "not_found_error", format!("unknown default MCP server: {did}"))
            })?;
            (def.transport, def.url, def.headers, def.command, def.args, def.env, true)
        } else {
            (req.transport, req.url, req.headers, req.command, req.args, req.env, false)
        };

    if is_stdio(transport.as_deref(), command.as_deref(), url.as_deref()) {
        if !is_default {
            require_mcp_access(&s, &headers, TARGET_CUSTOM_STDIO, "custom stdio MCP")?;
        }
        let cmd = command.as_deref().unwrap_or("");
        let (init_result, list_result) = run_stdio_session(cmd, &args, &env, list_req, 2).await?;
        let tools = list_result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        return Ok(Json(json!({
            "ok": true,
            "transport": "stdio",
            "serverInfo": init_result.get("serverInfo").cloned().unwrap_or(Value::Null),
            "tools": tools,
        })));
    }

    if !is_default {
        require_mcp_access(&s, &headers, TARGET_CUSTOM_HTTP, "custom HTTP MCP")?;
    }
    let url = validate_mcp_url(url.as_deref().unwrap_or(""))?;
    let client = reqwest::Client::builder()
        .timeout(MCP_TIMEOUT)
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let (init_result, sid) = init_http_session(&client, &url, &extra_headers).await?;
    let (list_val, _) = rpc_post(&client, &url, &extra_headers, sid.as_deref(), list_req, Some(2)).await?;
    let tools = list_val
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    Ok(Json(json!({
        "ok": true,
        "transport": "http",
        "serverInfo": init_result.get("serverInfo").cloned().unwrap_or(Value::Null),
        "tools": tools,
    })))
}

/// Re-serializes pretty-printed JSON tool output compactly: it goes straight into the model's
/// prompt, and indentation alone is ~30% of the tokens (e.g. 804 payors: 68K -> 47K chars).
/// Only whitespace outside strings is dropped, so numbers and strings stay byte-exact.
/// Non-JSON text is returned unchanged.
fn compact_json_text(t: &str) -> String {
    let trimmed = t.trim_start();
    let looks_json = trimmed.starts_with('{') || trimmed.starts_with('[');
    if !looks_json || serde_json::from_str::<serde::de::IgnoredAny>(t).is_err() {
        return t.to_string();
    }
    let mut out = String::with_capacity(t.len());
    let (mut in_str, mut escaped) = (false, false);
    for c in t.chars() {
        if in_str {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
            out.push(c);
        } else if !c.is_whitespace() {
            out.push(c);
        }
    }
    out
}

fn format_mcp_result(result: &Value) -> (String, bool) {
    let is_error = result.get("isError").and_then(Value::as_bool).unwrap_or(false);
    if let Some(arr) = result.get("content").and_then(Value::as_array) {
        let mut parts: Vec<String> = Vec::new();
        for item in arr {
            let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "text" => {
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        parts.push(compact_json_text(t));
                    }
                }
                "resource" => {
                    if let Some(t) = item.pointer("/resource/text").and_then(Value::as_str) {
                        parts.push(t.to_string());
                    } else if let Some(u) = item.pointer("/resource/uri").and_then(Value::as_str) {
                        parts.push(format!("[resource: {u}]"));
                    }
                }
                "image" => {
                    let mime = item.get("mimeType").and_then(Value::as_str).unwrap_or("image");
                    parts.push(format!("[{mime} attachment]"));
                }
                _ => parts.push(item.to_string()),
            }
        }
        if !parts.is_empty() {
            return (parts.join("\n\n"), is_error);
        }
    }
    if let Some(sc) = result.get("structuredContent") {
        return (sc.to_string(), is_error);
    }
    (result.to_string(), is_error)
}

/// `POST /studio/v1/mcp/call` — executes a single MCP tool call over HTTP or stdio.
pub async fn call_tool(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<McpCallReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let name = req.name.trim();
    if name.is_empty() {
        return Err(ApiError::bad_request("tool name must not be empty"));
    }
    let args = if req.arguments.is_object() {
        req.arguments
    } else {
        json!({})
    };
    let call_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": args,
        }
    });

    let (transport, url, extra_headers, command, args, env, is_default) =
        if let Some(did) = req.default_id.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
            require_mcp_access(&s, &headers, did, &format!("server '{did}'"))?;
            let def = find_default_server(s.db.as_deref(), did).ok_or_else(|| {
                ApiError::new(StatusCode::NOT_FOUND, "not_found_error", format!("unknown default MCP server: {did}"))
            })?;
            (def.transport, def.url, def.headers, def.command, def.args, def.env, true)
        } else {
            (req.transport, req.url, req.headers, req.command, req.args, req.env, false)
        };

    if is_stdio(transport.as_deref(), command.as_deref(), url.as_deref()) {
        if !is_default {
            require_mcp_access(&s, &headers, TARGET_CUSTOM_STDIO, "custom stdio MCP")?;
        }
        let cmd = command.as_deref().unwrap_or("");
        let (_, result) = run_stdio_session(cmd, &args, &env, call_req, 3).await?;
        let (content, is_error) = format_mcp_result(&result);
        return Ok(Json(json!({
            "content": content,
            "isError": is_error,
        })));
    }

    if !is_default {
        require_mcp_access(&s, &headers, TARGET_CUSTOM_HTTP, "custom HTTP MCP")?;
    }
    let url = validate_mcp_url(url.as_deref().unwrap_or(""))?;
    let client = reqwest::Client::builder()
        .timeout(MCP_TIMEOUT)
        .build()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let (_, sid) = init_http_session(&client, &url, &extra_headers).await?;
    let (call_val, _) = rpc_post(&client, &url, &extra_headers, sid.as_deref(), call_req, Some(3)).await?;
    let result = call_val.get("result").cloned().unwrap_or(Value::Null);
    let (content, is_error) = format_mcp_result(&result);

    Ok(Json(json!({
        "content": content,
        "isError": is_error,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_and_sse_mcp_responses() {
        let j = parse_mcp_payload("application/json", r#"{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}"#, Some(2)).ok().unwrap();
        assert_eq!(j["id"], 2);

        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"ping\"}]}}\n\n";
        let s = parse_mcp_payload("text/event-stream", sse, Some(2)).ok().unwrap();
        assert_eq!(s["result"]["tools"][0]["name"], "ping");
    }

    #[test]
    fn formats_mcp_text_content() {
        let res = json!({
            "content": [
                { "type": "text", "text": "hello" },
                { "type": "text", "text": "world" }
            ],
            "isError": false
        });
        let (txt, is_err) = format_mcp_result(&res);
        assert_eq!(txt, "hello\n\nworld");
        assert!(!is_err);
    }

    #[test]
    fn compacts_pretty_json_text_content() {
        let res = json!({
            "content": [{ "type": "text", "text": "{\n  \"code\": 200,\n  \"data\": [\n    { \"payor_code\": \"AIAF\" }\n  ]\n}" }]
        });
        let (txt, _) = format_mcp_result(&res);
        assert_eq!(txt, r#"{"code":200,"data":[{"payor_code":"AIAF"}]}"#);
        assert_eq!(
            compact_json_text("{ \"n\": 123456789012345678901234567890, \"s\": \"a \\\" b  c\" }"),
            r#"{"n":123456789012345678901234567890,"s":"a \" b  c"}"#
        );
        assert_eq!(compact_json_text("{not json"), "{not json");
        assert_eq!(compact_json_text("plain text"), "plain text");
    }

    #[test]
    fn mcp_privilege_resolution() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let studio = Studio {
            db: Some(db.clone()),
            db_error: None,
            api_keys: vec!["k".into()],
            web: crate::web::WebConfig::default(),
            images: crate::images::ImageConfig::default(),
            audio: crate::audio::AudioConfig::default(),
            video: crate::video::VideoConfig::default(),
            ocr: Arc::new(crate::ocr::OcrEngine::default()),
            embed: Arc::new(crate::embed::EmbedEngine::default()),
            workspaces: Arc::new(crate::workspace::WorkspaceManager::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        };
        let hdrs = |user: &str, role: &str| {
            let mut h = HeaderMap::new();
            h.insert(crate::login::USER_HEADER, HeaderValue::from_str(user).unwrap());
            h.insert(crate::login::ROLE_HEADER, HeaderValue::from_str(role).unwrap());
            h
        };

        // Defaults: user gets default servers, not custom HTTP/stdio; manager/sysadmin get custom HTTP; admin gets all.
        assert!(check_mcp_access(&studio, &hdrs("u1", "user"), "admedika-core"));
        assert!(!check_mcp_access(&studio, &hdrs("u1", "user"), TARGET_CUSTOM_HTTP));
        assert!(!check_mcp_access(&studio, &hdrs("u1", "user"), TARGET_CUSTOM_STDIO));
        assert!(check_mcp_access(&studio, &hdrs("m1", "manager"), TARGET_CUSTOM_HTTP));
        assert!(!check_mcp_access(&studio, &hdrs("m1", "manager"), TARGET_CUSTOM_STDIO));
        assert!(check_mcp_access(&studio, &hdrs("s1", "sysadmin"), TARGET_CUSTOM_HTTP));
        assert!(!check_mcp_access(&studio, &hdrs("s1", "sysadmin"), TARGET_CUSTOM_STDIO));
        assert!(check_mcp_access(&studio, &hdrs("a1", "admin"), TARGET_CUSTOM_STDIO));

        // Role matrix update: deny admedika-core for user, allow custom stdio for sysadmin
        db.mcp_role_policy_set("user", "admedika-core", false, 1).unwrap();
        db.mcp_role_policy_set("sysadmin", TARGET_CUSTOM_STDIO, true, 1).unwrap();
        assert!(!check_mcp_access(&studio, &hdrs("u1", "user"), "admedika-core"));
        assert!(check_mcp_access(&studio, &hdrs("s1", "sysadmin"), TARGET_CUSTOM_STDIO));

        // Per-user override takes precedence over role policy
        db.mcp_user_override_set("u1", "admedika-core", Some(true), 2).unwrap();
        assert!(check_mcp_access(&studio, &hdrs("u1", "user"), "admedika-core"));
        db.mcp_user_override_set("s1", TARGET_CUSTOM_STDIO, Some(false), 2).unwrap();
        assert!(!check_mcp_access(&studio, &hdrs("s1", "sysadmin"), TARGET_CUSTOM_STDIO));

        // Removing override reverts to role policy
        db.mcp_user_override_set("u1", "admedika-core", None, 3).unwrap();
        assert!(!check_mcp_access(&studio, &hdrs("u1", "user"), "admedika-core"));
    }
}
