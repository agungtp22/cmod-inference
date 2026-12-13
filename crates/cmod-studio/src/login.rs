//! Studio sign-in against Active Directory (LDAP), with server-side sessions.
//!
//! With LDAP configured, people sign in to the web UI with their directory account and never see
//! the engine's API key. A successful login sets an HttpOnly session cookie. [`inject`] runs in
//! front of every route (engine and studio): for a request that carries a valid session and no
//! key of its own, it adds the engine key and the user's tenant, so the engine's existing
//! per-handler key checks and the per-tenant chat history work unchanged.
//!
//! Roles: everyone who signs in is recorded in the `users` table. Role `user` may chat (the
//! OpenAI/Anthropic routes and studio's own); the engine's control API (`/cmod/v1/*`, which backs
//! the Monitor and Models pages) and `/metrics` are for role `admin`, except a trimmed
//! `/cmod/v1/status` that the chat page needs. The admin is a local account, not a directory one:
//! its name and password are set on the server (`--studio-admin-user`,
//! `CMOD_STUDIO_ADMIN_PASSWORD`) and checked here without asking the directory. An admin can also
//! promote directory users. Blocked users can't sign in, and blocking ends their sessions.
//!
//! Personal API keys: a signed-in user can create keys (`cmod_…`) for IDEs and other clients.
//! A request with such a key is treated like one from that user's session: same tenant, same role
//! rules, and it stops working when the user is blocked or the key is revoked.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ldap3::{LdapConnAsync, LdapConnSettings, Scope, SearchEntry};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::api::{ApiError, ApiResult};
use crate::db::Db;
use crate::Studio;

pub const COOKIE: &str = "cmod_session";
/// Set by [`inject`] on authenticated requests; any client-sent copy is removed first.
pub const USER_HEADER: &str = "x-cmod-studio-user";
/// `admin`, `sysadmin`, `manager`, or `user`, set alongside [`USER_HEADER`].
pub const ROLE_HEADER: &str = "x-cmod-studio-role";
/// All valid studio user roles (lowest to highest).
pub const ROLES: &[&str] = &["user", "manager", "sysadmin", "admin"];

pub fn is_valid_role(role: &str) -> bool {
    ROLES.contains(&role)
}

pub fn normalize_role(role: &str) -> &'static str {
    match role.trim().to_ascii_lowercase().as_str() {
        "admin" => "admin",
        "sysadmin" => "sysadmin",
        "manager" => "manager",
        _ => "user",
    }
}
/// `session` or `key`: how the user authenticated (set alongside [`USER_HEADER`]).
const VIA_HEADER: &str = "x-cmod-studio-via";
/// Personal API keys start with this, so they are never confused with the engine's keys.
pub const KEY_PREFIX: &str = "cmod_";
const MAX_KEYS_PER_USER: i64 = 10;
const TENANT_HEADER: &str = "x-cmod-tenant";
const SESSION_TTL: Duration = Duration::from_secs(7 * 24 * 3600);
/// Failed logins allowed per username in [`LOCK_WINDOW`] before studio stops asking the directory,
/// so a guessing attempt here can't run into the domain's own account-lockout policy.
const MAX_FAILURES: usize = 5;
const LOCK_WINDOW: Duration = Duration::from_secs(15 * 60);

#[derive(Debug, Clone)]
pub struct LdapConfig {
    /// Tried in order; the next is used only when one can't be reached.
    pub urls: Vec<String>,
    /// Search base, e.g. `DC=admedika,DC=co,DC=id`.
    pub base_dn: String,
    /// Bind as `<user>@<upn_suffix>` (Active Directory UPN). Default: derived from `base_dn`.
    pub upn_suffix: String,
    /// Only members of this group may sign in: a full DN (nested membership counts) or a group
    /// CN (direct membership only).
    pub group: Option<String>,
    /// Accept any server certificate (LDAPS / StartTLS). Encrypted but not authenticated.
    pub no_tls_verify: bool,
}

impl LdapConfig {
    pub fn new(urls: Vec<String>, base_dn: String) -> Self {
        let upn_suffix = upn_from_base_dn(&base_dn);
        Self { urls, base_dn, upn_suffix, group: None, no_tls_verify: false }
    }
}

/// `DC=admedika,DC=co,DC=id` → `admedika.co.id`.
pub fn upn_from_base_dn(base_dn: &str) -> String {
    base_dn
        .split(',')
        .filter_map(|rdn| {
            let (k, v) = rdn.split_once('=')?;
            k.trim().eq_ignore_ascii_case("dc").then(|| v.trim().to_ascii_lowercase())
        })
        .collect::<Vec<_>>()
        .join(".")
}

#[derive(Debug, Clone, PartialEq)]
pub struct User {
    /// Lower-case sAMAccountName.
    pub name: String,
    pub display: String,
    /// One of [`ROLES`] (`"user"`, `"manager"`, `"sysadmin"`, `"admin"`).
    pub role: String,
}

impl User {
    pub fn is_admin(&self) -> bool {
        self.role == "admin"
    }
}

/// Sessions by token hash: in studio.db when there is one (so a restart doesn't sign everybody
/// out, and role or block changes apply at once), otherwise in memory.
pub struct Sessions {
    mem: Mutex<HashMap<String, (User, i64)>>,
    db: Option<Arc<Db>>,
    failures: Mutex<HashMap<String, Vec<Instant>>>,
}

fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn hash_token(token: &str) -> String {
    Sha256::digest(token.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let d = Sha256::digest(key);
        k[..32].copy_from_slice(&d);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out = outer.finalize();
    let mut res = [0u8; 32];
    res.copy_from_slice(&out);
    res
}

fn pbkdf2_hmac_sha256(password: &[u8], salt: &[u8], iters: u32) -> [u8; 32] {
    let mut msg = Vec::with_capacity(salt.len() + 4);
    msg.extend_from_slice(salt);
    msg.extend_from_slice(&1u32.to_be_bytes());
    let mut u = hmac_sha256(password, &msg);
    let mut dk = u;
    for _ in 1..iters {
        u = hmac_sha256(password, &u);
        for i in 0..32 {
            dk[i] ^= u[i];
        }
    }
    dk
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        out.push(u8::from_str_radix(&s[i..i + 2], 16).ok()?);
    }
    Some(out)
}

const PBKDF2_ITERS: u32 = 100_000;

/// Hash a local user password with PBKDF2-HMAC-SHA256 and a random 16-byte salt.
pub(crate) fn hash_password(password: &str) -> String {
    let mut salt = [0u8; 16];
    getrandom::getrandom(&mut salt).expect("OS random number generator");
    let dk = pbkdf2_hmac_sha256(password.as_bytes(), &salt, PBKDF2_ITERS);
    format!("pbkdf2${PBKDF2_ITERS}${}${}", hex_encode(&salt), hex_encode(&dk))
}

/// Constant-time verification of a local user password against its stored PBKDF2 hash.
pub(crate) fn verify_password(password: &str, stored: &str) -> bool {
    let mut parts = stored.split('$');
    let (Some("pbkdf2"), Some(it_s), Some(salt_hex), Some(dk_hex), None) =
        (parts.next(), parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let Ok(iters) = it_s.parse::<u32>() else { return false };
    if !(1_000..=1_000_000).contains(&iters) {
        return false;
    }
    let (Some(salt), Some(expected)) = (hex_decode(salt_hex), hex_decode(dk_hex)) else {
        return false;
    };
    if expected.len() != 32 {
        return false;
    }
    let got = pbkdf2_hmac_sha256(password.as_bytes(), &salt, iters);
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= got[i] ^ expected[i];
    }
    diff == 0
}

fn new_token() -> String {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).expect("OS random number generator");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl Sessions {
    pub fn new(db: Option<Arc<Db>>) -> Self {
        Self { mem: Mutex::new(HashMap::new()), db, failures: Mutex::new(HashMap::new()) }
    }

    fn create(&self, user: User) -> String {
        let token = new_token();
        let h = hash_token(&token);
        let expires = now_secs() + SESSION_TTL.as_secs() as i64;
        match &self.db {
            Some(db) => {
                if let Err(e) = db.session_put(&h, &user.name, &user.display, expires) {
                    tracing::error!("studio: session not stored: {e:#}");
                }
            }
            None => {
                self.mem.lock().unwrap_or_else(|e| e.into_inner()).insert(h, (user, expires));
            }
        }
        token
    }

    fn lookup(&self, token: &str) -> Option<User> {
        let h = hash_token(token);
        let now = now_secs();
        if let Some(db) = &self.db {
            let (name, display, exp, role) = db.session_get(&h).ok().flatten()?;
            return (exp > now).then(|| User { name, display, role: normalize_role(&role).to_string() });
        }
        let mut mem = self.mem.lock().unwrap_or_else(|e| e.into_inner());
        match mem.get(&h) {
            Some((u, exp)) if *exp > now => Some(u.clone()),
            Some(_) => {
                mem.remove(&h);
                None
            }
            None => None,
        }
    }

    fn remove(&self, token: &str) {
        let h = hash_token(token);
        self.mem.lock().unwrap_or_else(|e| e.into_inner()).remove(&h);
        if let Some(db) = &self.db {
            let _ = db.session_delete(&h);
        }
    }

    fn locked(&self, user: &str) -> bool {
        let mut f = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        let Some(v) = f.get_mut(user) else { return false };
        v.retain(|t| t.elapsed() < LOCK_WINDOW);
        v.len() >= MAX_FAILURES
    }

    fn record_failure(&self, user: &str) {
        let mut f = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        f.entry(user.to_string()).or_default().push(Instant::now());
    }

    fn clear_failures(&self, user: &str) {
        self.failures.lock().unwrap_or_else(|e| e.into_inner()).remove(user);
    }
}

/// `ADMEDIKA\budi`, `budi@admedika.co.id` and `Budi` all become `budi`. `None` if what is left is
/// not a plain account name.
pub fn normalize_username(raw: &str) -> Option<String> {
    let s = raw.trim();
    let s = s.rsplit('\\').next().unwrap_or(s);
    let s = s.split('@').next().unwrap_or(s);
    let ok = !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    ok.then(|| s.to_ascii_lowercase())
}

pub enum AuthError {
    /// Wrong user name or password (or not in the required group).
    Denied(&'static str),
    /// No directory server could be reached or it misbehaved.
    Unavailable(String),
}

/// Bind as the user, then read their display name and groups.
pub async fn ldap_authenticate(cfg: &LdapConfig, user: &str, password: &str) -> Result<User, AuthError> {
    // An AD bind with an empty password is an "unauthenticated bind" and succeeds: never send one.
    if password.is_empty() {
        return Err(AuthError::Denied("password required"));
    }
    let mut last_err = String::from("no LDAP server configured");
    for url in &cfg.urls {
        let settings = LdapConnSettings::new()
            .set_conn_timeout(Duration::from_secs(5))
            .set_no_tls_verify(cfg.no_tls_verify);
        let (conn, mut ldap) = match LdapConnAsync::with_settings(settings, url).await {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(%url, "studio login: LDAP server unreachable: {e}");
                last_err = format!("{url}: {e}");
                continue;
            }
        };
        ldap3::drive!(conn);
        ldap.with_timeout(Duration::from_secs(10));
        let bind = match ldap.simple_bind(&format!("{user}@{}", cfg.upn_suffix), password).await {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("{url}: {e}");
                continue;
            }
        };
        if bind.rc == 49 {
            let _ = ldap.unbind().await;
            return Err(AuthError::Denied("wrong user name or password"));
        }
        if bind.rc != 0 {
            let _ = ldap.unbind().await;
            last_err = format!("{url}: bind result {} {}", bind.rc, bind.text);
            continue;
        }
        let account = ldap3::ldap_escape(user);
        let filter = match &cfg.group {
            Some(g) if g.contains('=') => format!(
                "(&(objectClass=user)(sAMAccountName={account})(memberOf:1.2.840.113556.1.4.1941:={}))",
                ldap3::ldap_escape(g.as_str())
            ),
            _ => format!("(&(objectClass=user)(sAMAccountName={account}))"),
        };
        let res = ldap
            .with_timeout(Duration::from_secs(10))
            .search(&cfg.base_dn, Scope::Subtree, &filter, vec!["sAMAccountName", "displayName", "memberOf"])
            .await
            .and_then(|r| r.success());
        let _ = ldap.unbind().await;
        let entries = match res {
            Ok((entries, _)) => entries,
            Err(e) => {
                last_err = format!("{url}: search: {e}");
                continue;
            }
        };
        let Some(entry) = entries.into_iter().next().map(SearchEntry::construct) else {
            return Err(AuthError::Denied(if cfg.group.is_some() {
                "this account is not allowed to use studio"
            } else {
                "account not found"
            }));
        };
        if let Some(g) = cfg.group.as_deref().filter(|g| !g.contains('=')) {
            let member = entry.attrs.get("memberOf").into_iter().flatten().any(|dn| {
                dn.split(',').next().and_then(|rdn| rdn.split_once('=')).is_some_and(|(k, v)| {
                    k.trim().eq_ignore_ascii_case("cn") && v.trim().eq_ignore_ascii_case(g)
                })
            });
            if !member {
                return Err(AuthError::Denied("this account is not allowed to use studio"));
            }
        }
        let first = |k: &str| entry.attrs.get(k).and_then(|v| v.first()).cloned();
        let name = first("sAMAccountName").map(|s| s.to_ascii_lowercase()).unwrap_or_else(|| user.to_string());
        let display = first("displayName").filter(|s| !s.trim().is_empty()).unwrap_or_else(|| name.clone());
        return Ok(User { name, display, role: "user".into() });
    }
    Err(AuthError::Unavailable(last_err))
}

fn cookie_token(headers: &HeaderMap) -> Option<String> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|kv| kv.trim().split_once('='))
        .find(|(k, _)| *k == COOKIE)
        .map(|(_, v)| v.trim().to_string())
        .filter(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// A state-changing request must come from this origin (on top of the SameSite=Strict cookie).
fn same_origin(headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else { return true };
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    origin.split_once("://").is_some_and(|(_, rest)| rest.eq_ignore_ascii_case(host))
}

/// The tenant a signed-in user's requests get: their account name under the engine key.
pub fn user_tenant(name: &str) -> String {
    format!("u_{name}").chars().take(32).collect()
}

/// Engine routes a signed-in non-admin may not use (the Monitor and Models pages' API).
fn admin_only(path: &str) -> bool {
    path.starts_with("/cmod/") || path == "/metrics"
}

fn forbidden() -> Response {
    ApiError::new(StatusCode::FORBIDDEN, "permission_error", "this needs a studio admin").into_response()
}

/// The parts of `/cmod/v1/status` the chat page uses, for non-admins.
async fn trimmed_status(res: Response) -> Response {
    let (mut parts, body) = res.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, 8 << 20).await else { return StatusCode::BAD_GATEWAY.into_response() };
    if !parts.status.is_success() {
        return Response::from_parts(parts, Body::from(bytes));
    }
    let Ok(v) = serde_json::from_slice::<Value>(&bytes) else { return StatusCode::BAD_GATEWAY.into_response() };
    let b = &v["backend"];
    let multimodal = b["detail"].as_str().is_some_and(|d| d.contains("multimodal=true"));
    let out = json!({
        "version": v["version"],
        "maxModelLen": v["maxModelLen"],
        "backend": {
            "ready": b["ready"],
            "kind": b["kind"],
            "model": b["model"],
            "detail": if multimodal { "multimodal=true" } else { "" },
        },
        "telemetry": { "modelState": v["telemetry"]["modelState"] },
        "limited": true,
    });
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, Body::from(out.to_string()))
}

/// The user a request authenticates as, via a personal API key or a session cookie, plus the
/// auth mechanism (`"session"` or `"key"`) and personal key name (empty for sessions).
/// `None` leaves the request as it is (an engine key, or nothing usable).
fn request_user(s: &Studio, login: &Login, req: &Request) -> Option<(User, &'static str, String)> {
    if let Some(key) = cmod_auth::extract_api_key(req.headers()) {
        if !key.starts_with(KEY_PREFIX) || cmod_auth::authorize(req.headers(), &s.api_keys) {
            return None;
        }
        let (name, display, role, key_name) = s.db.as_ref()?.key_owner(&hash_token(key), now_secs()).ok().flatten()?;
        return Some((User { name, display, role: normalize_role(&role).to_string() }, "key", key_name));
    }
    let token = cookie_token(req.headers())?;
    let safe = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    if !safe && !same_origin(req.headers()) {
        return None;
    }
    Some((login.sessions.lookup(&token)?, "session", String::new()))
}

/// Middleware for the whole app (engine + studio routes). See the module docs.
pub async fn inject(State(s): State<Arc<Studio>>, mut req: Request, next: Next) -> Response {
    for h in [USER_HEADER, ROLE_HEADER, VIA_HEADER] {
        req.headers_mut().remove(h);
    }
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let track_usage = crate::usage::is_inference_request(&method, &path) && s.db.is_some();

    let mut trim_status = false;
    let mut usage_meta: Option<(String, String, &'static str, String)> = None;

    if let Some(login) = &s.login {
        if let Some((user, via, key_name)) = request_user(&s, login, &req) {
            trim_status = !user.is_admin() && admin_only(&path);
            if trim_status && !(path == "/cmod/v1/status" && method == Method::GET) {
                return forbidden();
            }
            let tenant = user_tenant(&user.name);
            let h = req.headers_mut();
            // The personal key (if any) is swapped for the engine key; x-api-key would take precedence.
            h.remove("x-api-key");
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", login.engine_key)) {
                h.insert(header::AUTHORIZATION, v);
            }
            // Replaces any tenant the client asked for: a user only ever reaches their own data.
            if let Ok(v) = HeaderValue::from_str(&tenant) {
                h.insert(TENANT_HEADER, v);
            }
            if let Ok(v) = HeaderValue::from_str(&user.name) {
                h.insert(USER_HEADER, v);
            }
            h.insert(ROLE_HEADER, HeaderValue::from_static(normalize_role(&user.role)));
            h.insert(VIA_HEADER, HeaderValue::from_static(via));
            if track_usage {
                let resolved_tenant = cmod_auth::resolve_tenant_id(req.headers(), &s.api_keys);
                let via_label = if via == "key" { "api_key" } else { "studio" };
                usage_meta = Some((resolved_tenant, user.name, via_label, key_name));
            }
        } else if track_usage && cmod_auth::authorize(req.headers(), &s.api_keys) {
            let tenant = cmod_auth::resolve_tenant_id(req.headers(), &s.api_keys);
            usage_meta = Some((tenant, String::new(), "direct", String::new()));
        }
    } else if track_usage && cmod_auth::authorize(req.headers(), &s.api_keys) {
        let tenant = cmod_auth::resolve_tenant_id(req.headers(), &s.api_keys);
        usage_meta = Some((tenant, String::new(), "studio", String::new()));
    }

    let started = Instant::now();
    let res = next.run(req).await;
    if trim_status {
        return trimmed_status(res).await;
    }
    if let (Some(db), Some((tenant, username, via, key_name))) = (s.db.clone(), usage_meta) {
        let ctx = crate::usage::UsageCtx {
            db,
            tenant,
            username,
            via: via.to_string(),
            key_name,
            endpoint: path,
            started,
            status: res.status().as_u16() as i64,
        };
        return crate::usage::observe_response(ctx, res).await;
    }
    res
}

pub struct Login {
    pub ldap: LdapConfig,
    pub engine_key: String,
    pub sessions: Sessions,
    pub local_admin: Option<LocalAdmin>,
}

/// The studio's own admin account. Only a SHA-256 of the password is kept in memory; it is never
/// written anywhere.
pub struct LocalAdmin {
    pub name: String,
    pw_sha: [u8; 32],
}

impl LocalAdmin {
    pub fn new(name: &str, password: &str) -> Option<Self> {
        let name = normalize_username(name)?;
        (!password.is_empty()).then(|| Self { name, pw_sha: Sha256::digest(password.as_bytes()).into() })
    }

    fn verify(&self, password: &str) -> bool {
        let got: [u8; 32] = Sha256::digest(password.as_bytes()).into();
        got.iter().zip(self.pw_sha.iter()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0
    }
}

#[derive(Deserialize)]
pub struct LoginBody {
    username: String,
    password: String,
}

fn session_cookie(token: &str, max_age: u64) -> HeaderValue {
    HeaderValue::from_str(&format!("{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}"))
        .expect("cookie is ASCII")
}

fn login_cfg(s: &Studio) -> ApiResult<&Login> {
    s.login
        .as_ref()
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "sign-in is not enabled on this server"))
}

/// POST /studio/v1/login {username, password}
pub async fn login(State(s): State<Arc<Studio>>, headers: HeaderMap, Json(body): Json<LoginBody>) -> ApiResult<Response> {
    let l = login_cfg(&s)?;
    if !same_origin(&headers) {
        return Err(ApiError::new(StatusCode::FORBIDDEN, "permission_error", "cross-origin sign-in refused"));
    }
    let Some(user) = normalize_username(&body.username) else {
        return Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "wrong user name or password"));
    };
    if body.password.len() > 512 {
        return Err(ApiError::bad_request("password too long"));
    }
    if l.sessions.locked(&user) {
        return Err(ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "too many failed sign-ins for this account; try again in 15 minutes",
        ));
    }
    let local = l.local_admin.as_ref().filter(|a| a.name == user);
    let outcome = match local {
        Some(a) if a.verify(&body.password) => {
            Ok(User { name: a.name.clone(), display: "Administrator".into(), role: "admin".into() })
        }
        Some(_) => Err(AuthError::Denied("wrong user name or password")),
        None => {
            // Check local (non-LDAP) DB accounts first; if present, verify locally and never fall through to LDAP.
            let local_db_user = match &s.db {
                Some(db) => db
                    .user_local_auth(&user)
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?,
                None => None,
            };
            if let Some((display, role, stored_hash, blocked)) = local_db_user {
                let pw = body.password.clone();
                let ok = tokio::task::spawn_blocking(move || verify_password(&pw, &stored_hash))
                    .await
                    .unwrap_or(false);
                if !ok {
                    Err(AuthError::Denied("wrong user name or password"))
                } else if blocked {
                    return Err(ApiError::new(
                        StatusCode::FORBIDDEN,
                        "permission_error",
                        "this account is blocked in studio",
                    ));
                } else {
                    Ok(User { name: user.clone(), display, role: normalize_role(&role).to_string() })
                }
            } else {
                ldap_authenticate(&l.ldap, &user, &body.password).await
            }
        }
    };
    match outcome {
        Ok(mut u) => {
            l.sessions.clear_failures(&user);
            let configured_admin = local.is_some();
            if configured_admin {
                u.role = "admin".into();
            }
            if let Some(db) = &s.db {
                let (role, blocked) = db
                    .user_login(&u.name, &u.display, configured_admin, now_secs())
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
                if blocked {
                    tracing::info!(user = %u.name, "studio: sign-in refused: blocked");
                    return Err(ApiError::new(StatusCode::FORBIDDEN, "permission_error", "this account is blocked in studio"));
                }
                u.role = normalize_role(&role).to_string();
            }
            tracing::info!(user = %u.name, role = %u.role, "studio: signed in");
            let out = json!({ "user": u.name, "display": u.display, "role": u.role });
            let token = l.sessions.create(u);
            let mut res = Json(out).into_response();
            res.headers_mut().insert(header::SET_COOKIE, session_cookie(&token, SESSION_TTL.as_secs()));
            Ok(res)
        }
        Err(AuthError::Denied(msg)) => {
            l.sessions.record_failure(&user);
            tracing::info!(%user, "studio: sign-in refused: {msg}");
            // Slow down guessing a little.
            tokio::time::sleep(Duration::from_millis(800)).await;
            Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", msg))
        }
        Err(AuthError::Unavailable(e)) => {
            tracing::error!("studio: directory unavailable: {e}");
            Err(ApiError::new(StatusCode::BAD_GATEWAY, "api_error", "the directory server is unreachable"))
        }
    }
}

/// POST /studio/v1/logout
pub async fn logout(State(s): State<Arc<Studio>>, headers: HeaderMap) -> Response {
    if let (Some(l), Some(t)) = (&s.login, cookie_token(&headers)) {
        l.sessions.remove(&t);
    }
    let mut res = Json(json!({ "ok": true })).into_response();
    res.headers_mut().insert(header::SET_COOKIE, session_cookie("", 0));
    res
}

/// GET /studio/v1/me: who the session belongs to (401 when not signed in).
pub async fn me(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<serde_json::Value>> {
    let l = login_cfg(&s)?;
    let user = cookie_token(&headers).and_then(|t| l.sessions.lookup(&t));
    match user {
        Some(u) => Ok(Json(json!({ "user": u.name, "display": u.display, "role": u.role }))),
        None => Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "not signed in")),
    }
}

/// Admin routes accept a signed-in admin, or a caller holding an API key directly.
pub(crate) fn require_admin(s: &Studio, headers: &HeaderMap) -> ApiResult<()> {
    let ok = match headers.get(USER_HEADER) {
        Some(_) => headers.get(ROLE_HEADER).is_some_and(|r| r == "admin"),
        None => !s.api_keys.is_empty() && cmod_auth::authorize(headers, &s.api_keys),
    };
    if ok {
        Ok(())
    } else {
        Err(ApiError::new(StatusCode::FORBIDDEN, "permission_error", "this needs a studio admin"))
    }
}

fn users_db(s: &Studio) -> ApiResult<Arc<Db>> {
    s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })
}

#[derive(Deserialize, Default)]
pub struct UsersQuery {
    range: Option<String>,
}

/// GET /studio/v1/users?range=24h|7d|30d|all (admin)
pub async fn list_users(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<UsersQuery>,
) -> ApiResult<Json<Value>> {
    require_admin(&s, &headers)?;
    let db = users_db(&s)?;
    let now = now_secs();
    let range = q.range.as_deref().unwrap_or("all").to_ascii_lowercase();
    let (since_ts, norm_range) = match range.as_str() {
        "24h" | "1d" => (now - 86_400, "24h"),
        "7d" => (now - 7 * 86_400, "7d"),
        "30d" => (now - 30 * 86_400, "30d"),
        _ => (0, "all"),
    };
    let users = db
        .users(since_ts)
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    let mut sum_reqs = 0i64;
    let mut sum_in = 0i64;
    let mut sum_cac = 0i64;
    let mut sum_out = 0i64;
    for u in &users {
        sum_reqs += u.requests;
        sum_in += u.input_tokens;
        sum_cac += u.cached_tokens;
        sum_out += u.output_tokens;
    }
    let fixed: Vec<&String> = s.login.iter().filter_map(|l| l.local_admin.as_ref()).map(|a| &a.name).collect();
    Ok(Json(json!({
        "range": norm_range,
        "users": users,
        "configured_admins": fixed,
        "totals": {
            "requests": sum_reqs,
            "input_tokens": sum_in,
            "cached_tokens": sum_cac,
            "output_tokens": sum_out,
            "total_tokens": sum_in + sum_out,
        }
    })))
}

#[derive(Deserialize)]
pub struct NewLocalUser {
    username: String,
    #[serde(default)]
    display: String,
    password: String,
    #[serde(default)]
    role: Option<String>,
}

/// POST /studio/v1/users {username, display?, password, role?} (admin)
/// Create a non-LDAP local account stored in studio.db.
pub async fn create_user(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(body): Json<NewLocalUser>,
) -> ApiResult<Json<Value>> {
    require_admin(&s, &headers)?;
    let db = users_db(&s)?;
    let username = normalize_username(&body.username)
        .ok_or_else(|| ApiError::bad_request("username must be 1-64 characters of a-z, 0-9, '.', '_' or '-'"))?;
    if s.login.iter().filter_map(|l| l.local_admin.as_ref()).any(|a| a.name == username) {
        return Err(ApiError::bad_request("that username is reserved for the server admin account"));
    }
    if body.password.len() < 6 || body.password.len() > 512 {
        return Err(ApiError::bad_request("password must be between 6 and 512 characters"));
    }
    let role = body.role.as_deref().unwrap_or("user");
    if !is_valid_role(role) {
        return Err(ApiError::bad_request("role must be one of: admin, sysadmin, manager, user"));
    }
    let display: String = body.display.trim().chars().filter(|c| !c.is_control()).take(80).collect();
    let display = if display.is_empty() { username.clone() } else { display };
    let pw = body.password.clone();
    let pw_hash = tokio::task::spawn_blocking(move || hash_password(&pw))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e}")))?;
    let created = db
        .user_create_local(&username, &display, role, &pw_hash, now_secs())
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    if !created {
        return Err(ApiError::new(StatusCode::CONFLICT, "conflict_error", "a user with that username already exists"));
    }
    let by = headers.get(USER_HEADER).and_then(|v| v.to_str().ok());
    tracing::info!(user = %username, role, by = ?by, "studio: local user created");
    Ok(Json(json!({ "ok": true, "username": username, "display": display, "role": role, "auth_source": "local" })))
}

#[derive(Deserialize)]
pub struct UserPatch {
    role: Option<String>,
    blocked: Option<bool>,
    password: Option<String>,
}

/// PATCH /studio/v1/users/{name} {role?: "admin"|"sysadmin"|"manager"|"user", blocked?: bool, password?: string} (admin)
pub async fn patch_user(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(body): Json<UserPatch>,
) -> ApiResult<Json<Value>> {
    require_admin(&s, &headers)?;
    let db = users_db(&s)?;
    let name = normalize_username(&name).ok_or_else(|| ApiError::bad_request("invalid user name"))?;
    if let Some(r) = &body.role {
        if !is_valid_role(r) {
            return Err(ApiError::bad_request("role must be one of: admin, sysadmin, manager, user"));
        }
    }
    let me = headers.get(USER_HEADER).and_then(|v| v.to_str().ok());
    let demote = body.role.as_deref().is_some_and(|r| r != "admin") || body.blocked == Some(true);
    if demote && me == Some(name.as_str()) {
        return Err(ApiError::bad_request("you can't remove your own admin role or block yourself"));
    }
    if (demote || body.password.is_some())
        && s.login.iter().filter_map(|l| l.local_admin.as_ref()).any(|a| a.name == name)
    {
        return Err(ApiError::bad_request("the server's own admin account can't be changed here"));
    }
    if let Some(pw) = body.password.clone() {
        if pw.len() < 6 || pw.len() > 512 {
            return Err(ApiError::bad_request("password must be between 6 and 512 characters"));
        }
        let pw_hash = tokio::task::spawn_blocking(move || hash_password(&pw))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e}")))?;
        let updated = db
            .user_set_password(&name, &pw_hash)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
        if !updated {
            return Err(ApiError::bad_request("password can only be reset for local (non-LDAP) accounts"));
        }
    }
    if body.role.is_some() || body.blocked.is_some() || body.password.is_none() {
        let found = db
            .user_update(&name, body.role.as_deref(), body.blocked)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
        if !found {
            return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "no such user (users appear after their first sign-in)"));
        }
    }
    tracing::info!(user = %name, role = ?body.role, blocked = ?body.blocked, pw_reset = body.password.is_some(), by = ?me, "studio: user changed");
    Ok(Json(json!({ "ok": true })))
}

/// DELETE /studio/v1/users/{name} (admin) — deletes a local (non-LDAP) user.
pub async fn delete_user(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> ApiResult<Json<Value>> {
    require_admin(&s, &headers)?;
    let db = users_db(&s)?;
    let name = normalize_username(&name).ok_or_else(|| ApiError::bad_request("invalid user name"))?;
    let me = headers.get(USER_HEADER).and_then(|v| v.to_str().ok());
    if me == Some(name.as_str()) {
        return Err(ApiError::bad_request("you can't delete your own account"));
    }
    if s.login.iter().filter_map(|l| l.local_admin.as_ref()).any(|a| a.name == name) {
        return Err(ApiError::bad_request("the server's own admin account can't be deleted"));
    }
    let deleted = db
        .user_delete_local(&name)
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")))?;
    if !deleted {
        return Err(ApiError::bad_request("only local (non-LDAP) accounts can be deleted here"));
    }
    tracing::info!(user = %name, by = ?me, "studio: local user deleted");
    Ok(Json(json!({ "deleted": true })))
}

/// The signed-in user of a browser session (not a personal key: keys can't mint keys).
fn session_user(headers: &HeaderMap) -> ApiResult<String> {
    let via_session = headers.get(VIA_HEADER).is_some_and(|v| v == "session");
    match headers.get(USER_HEADER).and_then(|v| v.to_str().ok()) {
        Some(u) if via_session => Ok(u.to_string()),
        _ => Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "sign in to studio to manage API keys")),
    }
}

fn internal(e: anyhow::Error) -> ApiError {
    ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}"))
}

/// GET /studio/v1/keys: the signed-in user's personal API keys (never the keys themselves).
pub async fn list_keys(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let user = session_user(&headers)?;
    let keys = users_db(&s)?.keys(&user).map_err(internal)?;
    Ok(Json(json!({ "keys": keys })))
}

#[derive(Deserialize)]
pub struct NewKey {
    #[serde(default)]
    name: String,
}

/// POST /studio/v1/keys {name}: create a key. The response is the only time it is shown.
pub async fn create_key(State(s): State<Arc<Studio>>, headers: HeaderMap, Json(body): Json<NewKey>) -> ApiResult<Json<Value>> {
    let user = session_user(&headers)?;
    let db = users_db(&s)?;
    let name: String = body.name.trim().chars().filter(|c| !c.is_control()).take(60).collect();
    let name = if name.is_empty() { "API key".to_string() } else { name };
    let key = format!("{KEY_PREFIX}{}", new_token());
    let prefix: String = key.chars().take(KEY_PREFIX.len() + 8).collect();
    let id = db
        .key_create(&user, &name, &hash_token(&key), &prefix, now_secs(), MAX_KEYS_PER_USER)
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    tracing::info!(%user, id, "studio: API key created");
    Ok(Json(json!({ "id": id, "name": name, "prefix": prefix, "key": key })))
}

/// DELETE /studio/v1/keys/{id}
pub async fn delete_key(State(s): State<Arc<Studio>>, headers: HeaderMap, Path(id): Path<i64>) -> ApiResult<Json<Value>> {
    let user = session_user(&headers)?;
    let deleted = users_db(&s)?.key_delete(&user, id).map_err(internal)?;
    if !deleted {
        return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "no such API key"));
    }
    tracing::info!(%user, id, "studio: API key revoked");
    Ok(Json(json!({ "deleted": true })))
}

#[cfg(test)]
impl Login {
    pub(crate) fn sessions_create_for_test(&self, name: &str) -> String {
        self.sessions.create(User { name: name.into(), display: name.into(), role: "user".into() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usernames() {
        assert_eq!(normalize_username("ADMEDIKA\\Budi.S").as_deref(), Some("budi.s"));
        assert_eq!(normalize_username(" budi@admedika.co.id ").as_deref(), Some("budi"));
        assert_eq!(normalize_username("budi*)(uid=*"), None);
        assert_eq!(normalize_username(""), None);
        assert_eq!(upn_from_base_dn("DC=admedika, dc=co,DC=id"), "admedika.co.id");
        assert_eq!(user_tenant("budi"), "u_budi");
    }

    #[test]
    fn local_admin_password() {
        let a = LocalAdmin::new("Admin", "s3cret").unwrap();
        assert_eq!(a.name, "admin");
        assert!(a.verify("s3cret"));
        assert!(!a.verify("s3cret "));
        assert!(!a.verify(""));
        assert!(LocalAdmin::new("admin", "").is_none());
    }

    #[test]
    fn origin_check() {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, "gpu:8797".parse().unwrap());
        assert!(same_origin(&h));
        h.insert(header::ORIGIN, "http://gpu:8797".parse().unwrap());
        assert!(same_origin(&h));
        h.insert(header::ORIGIN, "http://evil.example".parse().unwrap());
        assert!(!same_origin(&h));
    }

    #[test]
    fn sessions_and_lockout() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let s = Sessions::new(Some(db.clone()));
        let t = s.create(User { name: "budi".into(), display: "Budi".into(), role: "user".into() });
        assert_eq!(s.lookup(&t).unwrap().name, "budi");
        assert!(!s.lookup(&t).unwrap().is_admin());
        // role changes apply to live sessions; blocking ends them
        db.user_login("budi", "Budi", false, 1).unwrap();
        db.user_update("budi", Some("manager"), None).unwrap();
        assert_eq!(s.lookup(&t).unwrap().role, "manager");
        assert!(!s.lookup(&t).unwrap().is_admin());
        db.user_update("budi", Some("admin"), None).unwrap();
        assert!(s.lookup(&t).unwrap().is_admin());
        db.user_update("budi", None, Some(true)).unwrap();
        assert!(s.lookup(&t).is_none());
        let t = s.create(User { name: "ani".into(), display: "Ani".into(), role: "user".into() });
        s.remove(&t);
        assert!(s.lookup(&t).is_none());
        // a configured admin is admin from the first sign-in
        assert_eq!(db.user_login("root", "Root", true, 2).unwrap(), ("admin".to_string(), false));
        for _ in 0..MAX_FAILURES {
            assert!(!s.locked("x"));
            s.record_failure("x");
        }
        assert!(s.locked("x"));
    }
}
