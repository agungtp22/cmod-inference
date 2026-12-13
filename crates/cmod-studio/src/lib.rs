//! cmod Studio: the web chat UI, its SQLite chat history, and offline libraries for artifact
//! previews.
//!
//! Studio is a client of the inference engine, not part of it: the UI talks to the engine only
//! through the public OpenAI / `/cmod/v1` APIs. It runs either
//! - inside `cmod-inference serve` (cargo feature `studio`, on by default): [`router`] is merged
//!   into the engine's router on the same port; or
//! - as its own process (`cmod-studio`, feature `standalone`), which proxies the engine API so the
//!   browser still sees a single origin.

pub mod api;
pub mod audio;
pub mod db;
pub mod docs;
pub mod images;
pub mod login;
pub mod mcp;
pub mod ocr;
#[cfg(feature = "standalone")]
pub mod proxy;
pub mod usage;
pub mod vendor;
pub mod video;
pub mod web;

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;

use crate::db::Db;

pub const INDEX_HTML: &str = include_str!("../ui/index.html");

/// Threads carry pasted files and images (as data URLs), so allow large bodies on studio routes.
const MAX_BODY_BYTES: usize = 64 << 20;

#[derive(Debug, Clone, Default)]
pub struct StudioConfig {
    /// Directory holding `studio.db`. `None` turns server-side history off; the UI then keeps
    /// chats in browser storage.
    pub data_dir: Option<PathBuf>,
    /// Accepted API keys (same semantics as the engine: empty = open, for localhost).
    pub api_keys: Vec<String>,
    /// Sign in with directory accounts instead of API keys. Needs at least one API key: the
    /// first one is what signed-in users' requests are made with.
    pub ldap: Option<login::LdapConfig>,
    /// The studio's own admin account `(name, password)`, checked locally (not in the directory).
    pub local_admin: Option<(String, String)>,
}

/// Shared state of the studio routes.
pub struct Studio {
    db: Option<Arc<Db>>,
    db_error: Option<String>,
    api_keys: Vec<String>,
    web: web::WebConfig,
    images: images::ImageConfig,
    audio: audio::AudioConfig,
    video: video::VideoConfig,
    /// Shared single-permit gate for GPU 1 sidecars (images, audio, video) to prevent VRAM OOM.
    sidecar_gate: Arc<tokio::sync::Semaphore>,
    ocr: Arc<ocr::OcrEngine>,
    login: Option<login::Login>,
}

/// `~/.cmod/studio`, next to the engine's `~/.cmod/models`.
pub fn default_data_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cmod").join("studio"))
        .unwrap_or_else(|| PathBuf::from(".cmod-studio"))
}

/// Build the studio routes. Never fails: if the database can't be opened, the UI still loads
/// and falls back to browser storage, and inference is unaffected.
pub fn router(cfg: StudioConfig) -> Router {
    routes(Arc::new(build(cfg)))
}

/// Merge the studio routes into `app` (the engine's router) and put studio sign-in in front of
/// all of it, so signed-in browsers reach the engine API without holding its key.
pub fn mount(app: Router, cfg: StudioConfig) -> Router {
    let studio = Arc::new(build(cfg));
    app.merge(routes(studio.clone()))
        .layer(axum::middleware::from_fn_with_state(studio, login::inject))
}

fn build(cfg: StudioConfig) -> Studio {
    let (db, db_error) = match &cfg.data_dir {
        None => (None, None),
        Some(dir) => {
            let path = dir.join("studio.db");
            match Db::open(&path) {
                Ok(db) => {
                    tracing::info!(path = %path.display(), "cmod-studio: chat history in SQLite");
                    (Some(Arc::new(db)), None)
                }
                Err(e) => {
                    tracing::error!(path = %path.display(), "cmod-studio: database unavailable, using browser storage: {e:#}");
                    (None, Some(format!("{e:#}")))
                }
            }
        }
    };
    let login = match (cfg.ldap, cfg.api_keys.first()) {
        (Some(ldap), Some(key)) => {
            tracing::info!(servers = ?ldap.urls, base = %ldap.base_dn, group = ?ldap.group, "cmod-studio: sign-in with LDAP");
            if ldap.no_tls_verify {
                tracing::warn!("cmod-studio: LDAP server certificates are NOT verified");
            }
            let local_admin = cfg.local_admin.as_ref().and_then(|(n, p)| login::LocalAdmin::new(n, p));
            match &local_admin {
                Some(a) => tracing::info!(user = %a.name, "cmod-studio: local admin account enabled"),
                None => tracing::warn!("cmod-studio: no admin account (set CMOD_STUDIO_ADMIN_PASSWORD); nobody can open Monitor or Models from the web UI"),
            }
            Some(login::Login { ldap, engine_key: key.clone(), sessions: login::Sessions::new(db.clone()), local_admin })
        }
        (Some(_), None) => {
            tracing::error!("cmod-studio: LDAP sign-in needs --api-key on the server; sign-in disabled");
            None
        }
        (None, _) => None,
    };
    let data_dir = cfg.data_dir.clone().unwrap_or_else(default_data_dir);
    let images = images::ImageConfig::from_env(cfg.data_dir.as_deref());
    let audio = audio::AudioConfig::from_env(&data_dir);
    let video = video::VideoConfig::from_env(&data_dir);
    let ocr = Arc::new(ocr::OcrEngine::new(ocr::OcrConfig::from_env(&data_dir)));
    let sidecar_gate = Arc::new(tokio::sync::Semaphore::new(1));
    Studio { db, db_error, api_keys: cfg.api_keys, web: web::WebConfig::from_env(), images, audio, video, sidecar_gate, ocr, login }
}

#[cfg(test)]
fn router_with(studio: Studio) -> Router {
    routes(Arc::new(studio))
}

fn routes(studio: Arc<Studio>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/studio/v1/info", get(api::info))
        .route("/studio/v1/login", post(login::login))
        .route("/studio/v1/logout", post(login::logout))
        .route("/studio/v1/me", get(login::me))
        .route("/studio/v1/keys", get(login::list_keys).post(login::create_key))
        .route("/studio/v1/keys/{id}", axum::routing::delete(login::delete_key))
        .route("/studio/v1/users", get(login::list_users).post(login::create_user))
        .route("/studio/v1/users/{name}", axum::routing::patch(login::patch_user).delete(login::delete_user))
        .route(
            "/studio/v1/threads",
            get(api::list_threads).post(api::import_threads).delete(api::delete_all),
        )
        .route(
            "/studio/v1/threads/{id}",
            get(api::get_thread).put(api::put_thread).patch(api::patch_thread).delete(api::delete_thread),
        )
        .route("/studio/v1/search", get(api::search))
        .route("/studio/v1/prefs", get(api::get_prefs).put(api::put_prefs))
        .route("/studio/v1/usage", get(api::get_usage))
        .route("/studio/v1/web/status", get(web::status))
        .route("/studio/v1/web/search", post(web::search))
        .route("/studio/v1/web/fetch", post(web::fetch))
        .route("/studio/v1/images/status", get(images::status))
        .route("/studio/v1/images/generate", post(images::generate))
        .route("/studio/v1/images/{file}", get(images::serve_image))
        .route("/studio/v1/audio/status", get(audio::status))
        .route("/studio/v1/audio/speech", post(audio::generate))
        .route("/studio/v1/audio/{file}", get(audio::serve))
        .route("/studio/v1/video/status", get(video::status))
        .route("/studio/v1/video/generate", post(video::generate))
        .route("/studio/v1/video/compose", post(video::compose))
        .route("/studio/v1/video/{file}", get(video::serve))
        .route("/studio/v1/mcp/defaults", get(mcp::list_defaults))
        .route("/studio/v1/mcp/tools", post(mcp::list_tools))
        .route("/studio/v1/mcp/call", post(mcp::call_tool))
        .route("/studio/v1/mcp/servers", get(mcp::list_managed_servers))
        .route(
            "/studio/v1/mcp/servers/{id}",
            axum::routing::put(mcp::upsert_managed_server).delete(mcp::delete_managed_server),
        )
        .route("/studio/v1/mcp/privileges", get(mcp::get_privileges))
        .route("/studio/v1/mcp/privileges/role", axum::routing::put(mcp::set_role_privilege))
        .route("/studio/v1/mcp/privileges/user", axum::routing::put(mcp::set_user_override))
        .route("/studio/v1/extract", post(docs::extract))
        .route("/studio/v1/docs/fetch", post(docs::fetch))
        .route("/studio/v1/docs/raw", post(docs::raw))
        .route("/studio/v1/ocr/status", get(ocr::status))
        .route("/studio/vendor/{*path}", get(vendor::serve))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(studio)
}

async fn index() -> Response {
    (
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
            (header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
            (header::REFERRER_POLICY, HeaderValue::from_static("same-origin")),
        ],
        INDEX_HTML,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use serde_json::{json, Value};
    use tower::ServiceExt;

    fn app(keys: &[&str]) -> Router {
        router_with(Studio {
            db: Some(Arc::new(Db::open_in_memory().unwrap())),
            db_error: None,
            api_keys: keys.iter().map(|k| k.to_string()).collect(),
            web: web::WebConfig::default(),
            images: images::ImageConfig::default(),
            audio: audio::AudioConfig::default(),
            video: video::VideoConfig::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        })
    }

    async fn call(app: &Router, method: &str, uri: &str, key: Option<&str>, body: Option<Value>) -> (StatusCode, Value) {
        let mut req = Request::builder().method(method).uri(uri);
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        if body.is_some() {
            req = req.header("content-type", "application/json");
        }
        let body = body.map_or_else(Body::empty, |b| Body::from(b.to_string()));
        let res = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
        let status = res.status();
        let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn threads_api_is_authenticated_and_tenant_scoped() {
        let app = app(&["key-a", "key-b"]);
        let (s, info) = call(&app, "GET", "/studio/v1/info", None, None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!((info["db"].as_bool(), info["auth"].as_bool()), (Some(true), Some(true)));

        let (s, _) = call(&app, "GET", "/studio/v1/threads", None, None).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);

        let t = json!({"id": "t_1", "title": "Bumi", "updated": 5, "messages": [{"role": "user", "text": "animasi bumi"}]});
        let (s, _) = call(&app, "PUT", "/studio/v1/threads/t_1", Some("key-a"), Some(t.clone())).await;
        assert_eq!(s, StatusCode::OK);
        let (s, _) = call(&app, "PUT", "/studio/v1/threads/t_2", Some("key-a"), Some(t.clone())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "id mismatch");

        let (_, list) = call(&app, "GET", "/studio/v1/threads", Some("key-a"), None).await;
        assert_eq!(list["threads"][0]["title"], "Bumi");
        let (_, list_b) = call(&app, "GET", "/studio/v1/threads", Some("key-b"), None).await;
        assert_eq!(list_b["threads"], json!([]));
        let (s, _) = call(&app, "GET", "/studio/v1/threads/t_1", Some("key-b"), None).await;
        assert_eq!(s, StatusCode::NOT_FOUND);

        let (s, got) = call(&app, "GET", "/studio/v1/threads/t_1", Some("key-a"), None).await;
        assert_eq!((s, &got), (StatusCode::OK, &t));

        let (_, hits) = call(&app, "GET", "/studio/v1/search?q=anim", Some("key-a"), None).await;
        assert_eq!(hits["hits"][0]["id"], "t_1");

        let (s, _) = call(&app, "PATCH", "/studio/v1/threads/t_1", Some("key-a"), Some(json!({"pinned": true}))).await;
        assert_eq!(s, StatusCode::OK);
        let (_, r) = call(&app, "POST", "/studio/v1/threads", Some("key-a"), Some(json!({"threads": [t]}))).await;
        assert_eq!((r["imported"].as_u64(), r["skipped"].as_u64()), (Some(0), Some(1)));

        let (_, r) = call(&app, "DELETE", "/studio/v1/threads/t_1", Some("key-a"), None).await;
        assert_eq!(r["deleted"], true);

        let (s, _) = call(&app, "PUT", "/studio/v1/prefs", Some("key-a"), Some(json!([1]))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        call(&app, "PUT", "/studio/v1/prefs", Some("key-a"), Some(json!({"temp": 0.3}))).await;
        let (_, p) = call(&app, "GET", "/studio/v1/prefs", Some("key-a"), None).await;
        assert_eq!(p, json!({"temp": 0.3}));
    }

    #[tokio::test]
    async fn signed_in_browser_reaches_engine_without_key() {
        use axum::http::HeaderMap;
        // stand-in for an engine route: checks the key like the real handlers do
        async fn engine_route(h: HeaderMap) -> (StatusCode, String) {
            let keys = vec!["engine-key".to_string()];
            if !cmod_auth::authorize(&h, &keys) {
                return (StatusCode::UNAUTHORIZED, String::new());
            }
            (StatusCode::OK, cmod_auth::resolve_tenant_id(&h, &keys))
        }
        async fn status_route(h: HeaderMap) -> (StatusCode, axum::Json<Value>) {
            if !cmod_auth::authorize(&h, &["engine-key".to_string()]) {
                return (StatusCode::UNAUTHORIZED, axum::Json(Value::Null));
            }
            (StatusCode::OK, axum::Json(json!({
                "version": "9", "maxModelLen": 4096,
                "backend": { "ready": true, "kind": "nvme-moe", "model": "qwen4", "detail": "path=/secret multimodal=true" },
                "hardware": { "usableVramMb": 1 }, "telemetry": { "modelState": "idle", "system": {} }
            })))
        }
        let engine = Router::new()
            .route("/v1/models", get(engine_route).post(engine_route))
            .route("/cmod/v1/status", get(status_route))
            .route("/cmod/v1/hardware", get(engine_route))
            .route("/metrics", get(engine_route));
        let db = Arc::new(Db::open_in_memory().unwrap());
        let db2 = db.clone();
        let sessions = login::Sessions::new(Some(db.clone()));
        let studio = Arc::new(Studio {
            db: Some(db),
            db_error: None,
            api_keys: vec!["engine-key".into()],
            web: web::WebConfig::default(),
            images: images::ImageConfig::default(),
            audio: audio::AudioConfig::default(),
            video: video::VideoConfig::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: Some(login::Login {
                ldap: login::LdapConfig::new(vec![], "DC=x".into()),
                engine_key: "engine-key".into(),
                sessions,
                local_admin: login::LocalAdmin::new("admin", "pw"),
            }),
        });
        let token = studio.login.as_ref().unwrap().sessions_create_for_test("budi");
        let app_state = studio.clone();
        let app = engine
            .merge(routes(studio.clone()))
            .layer(axum::middleware::from_fn_with_state(studio, login::inject));
        let send = |method: &str, uri: &str, extra: &[(&str, &str)]| {
            let mut b = Request::builder().method(method).uri(uri).header("host", "gpu:8797");
            for (k, v) in extra {
                b = b.header(*k, *v);
            }
            let app = app.clone();
            let req = b.body(Body::empty()).unwrap();
            async move {
                let res = app.oneshot(req).await.unwrap();
                let st = res.status();
                (st, String::from_utf8(to_bytes(res.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap())
            }
        };
        let cookie = format!("{}={token}", login::COOKIE);
        assert_eq!(send("GET", "/v1/models", &[]).await.0, StatusCode::UNAUTHORIZED);
        let (st, tenant) = send("GET", "/v1/models", &[("cookie", &cookie)]).await;
        assert_eq!(st, StatusCode::OK);
        assert!(tenant.ends_with("_u_budi"), "{tenant}");
        // a client can't pick another user's tenant
        let (_, tenant) = send("GET", "/v1/models", &[("cookie", &cookie), ("x-cmod-tenant", "u_ani")]).await;
        assert!(tenant.ends_with("_u_budi"), "{tenant}");
        // cross-site POST gets no key
        let (st, _) = send("POST", "/v1/models", &[("cookie", &cookie), ("origin", "http://evil.example")]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        let (st, _) = send("POST", "/v1/models", &[("cookie", &cookie), ("origin", "http://gpu:8797")]).await;
        assert_eq!(st, StatusCode::OK);
        let (st, me) = send("GET", "/studio/v1/me", &[("cookie", &cookie)]).await;
        assert_eq!(st, StatusCode::OK);
        assert!(me.contains("budi"));
        let (st, _) = send("GET", "/studio/v1/me", &[("cookie", &format!("{}={}", login::COOKIE, "0".repeat(64)))]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        // threads of a signed-in user are theirs
        let (st, _) = send("GET", "/studio/v1/threads", &[("cookie", &cookie)]).await;
        assert_eq!(st, StatusCode::OK);

        // role user: no control API, a trimmed status, no user admin
        for path in ["/cmod/v1/hardware", "/metrics"] {
            assert_eq!(send("GET", path, &[("cookie", &cookie)]).await.0, StatusCode::FORBIDDEN, "{path}");
        }
        let (st, body) = send("GET", "/cmod/v1/status", &[("cookie", &cookie)]).await;
        assert_eq!(st, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((v["backend"]["model"].as_str(), v["backend"]["detail"].as_str()), (Some("qwen4"), Some("multimodal=true")));
        assert!(v.get("hardware").is_none() && !body.contains("secret"), "{body}");
        assert_eq!(send("GET", "/studio/v1/users", &[("cookie", &cookie)]).await.0, StatusCode::FORBIDDEN);
        assert_eq!(send("GET", "/studio/v1/users", &[("authorization", "Bearer engine-key")]).await.0, StatusCode::OK);

        // promoted to admin: everything, at once
        db2.user_login("budi", "Budi", false, 1).unwrap();
        db2.user_update("budi", Some("admin"), None).unwrap();
        assert_eq!(send("GET", "/cmod/v1/hardware", &[("cookie", &cookie)]).await.0, StatusCode::OK);
        let (_, body) = send("GET", "/cmod/v1/status", &[("cookie", &cookie)]).await;
        assert!(body.contains("usableVramMb"));
        let (st, users) = send("GET", "/studio/v1/users", &[("cookie", &cookie)]).await;
        assert_eq!(st, StatusCode::OK);
        assert!(users.contains("\"budi\""));
        // an admin can't lock themselves out
        let req = Request::builder().method("PATCH").uri("/studio/v1/users/budi").header("host", "gpu:8797")
            .header("cookie", &cookie).header("content-type", "application/json")
            .body(Body::from(r#"{"role":"user"}"#)).unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::BAD_REQUEST);
        // blocking ends the session
        db2.user_update("budi", None, Some(true)).unwrap();
        assert_eq!(send("GET", "/v1/models", &[("cookie", &cookie)]).await.0, StatusCode::UNAUTHORIZED);

        // the local admin signs in without the directory (none is configured here)
        let login = |pw: &str| {
            let req = Request::builder().method("POST").uri("/studio/v1/login").header("host", "gpu:8797")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "username": "Admin", "password": pw }).to_string())).unwrap();
            app.clone().oneshot(req)
        };
        assert_eq!(login("nope").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        let res = login("pw").await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let set = res.headers()["set-cookie"].to_str().unwrap().to_string();
        assert!(set.contains("HttpOnly") && set.contains("SameSite=Strict"), "{set}");
        let admin_cookie = set.split(';').next().unwrap().to_string();
        assert_eq!(send("GET", "/cmod/v1/hardware", &[("cookie", &admin_cookie)]).await.0, StatusCode::OK);
        let (_, me) = send("GET", "/studio/v1/me", &[("cookie", &admin_cookie)]).await;
        assert!(me.contains("\"role\":\"admin\""), "{me}");
        // its role can't be taken away from the web
        let req = Request::builder().method("PATCH").uri("/studio/v1/users/admin").header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key").header("content-type", "application/json")
            .body(Body::from(r#"{"blocked":true}"#)).unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::BAD_REQUEST);

        // personal API keys: made from a session, used like the user, revoked at will
        db2.user_login("ani", "Ani", false, 3).unwrap();
        let ani = studio_login_token(&app_state, "ani");
        let ani_cookie = format!("{}={ani}", login::COOKIE);
        let req = Request::builder().method("POST").uri("/studio/v1/keys").header("host", "gpu:8797")
            .header("cookie", &ani_cookie).header("content-type", "application/json")
            .body(Body::from(r#"{"name":"zed"}"#)).unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let made: Value = serde_json::from_slice(&to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        let key = made["key"].as_str().unwrap().to_string();
        assert!(key.starts_with("cmod_"));
        let bearer = format!("Bearer {key}");
        let (st, tenant) = send("GET", "/v1/models", &[("authorization", &bearer)]).await;
        assert_eq!(st, StatusCode::OK);
        assert!(tenant.ends_with("_u_ani"), "{tenant}");
        // Anthropic-style header works too, and role rules apply
        let (st, tenant) = send("GET", "/v1/models", &[("x-api-key", &key)]).await;
        assert!(st == StatusCode::OK && tenant.ends_with("_u_ani"), "{st} {tenant}");
        assert_eq!(send("GET", "/cmod/v1/hardware", &[("authorization", &bearer)]).await.0, StatusCode::FORBIDDEN);
        // a key can't mint keys, and its owner sees it listed without the secret
        let (st, _) = send("GET", "/studio/v1/keys", &[("authorization", &bearer)]).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        let (_, list) = send("GET", "/studio/v1/keys", &[("cookie", &ani_cookie)]).await;
        assert!(list.contains("zed") && !list.contains(&key), "{list}");
        // blocked owner: key dead; unblocked: alive; revoked: dead
        db2.user_update("ani", None, Some(true)).unwrap();
        assert_eq!(send("GET", "/v1/models", &[("authorization", &bearer)]).await.0, StatusCode::UNAUTHORIZED);
        db2.user_update("ani", None, Some(false)).unwrap();
        assert_eq!(send("GET", "/v1/models", &[("authorization", &bearer)]).await.0, StatusCode::OK);
        let ani = studio_login_token(&app_state, "ani");
        let req = Request::builder().method("DELETE").uri(format!("/studio/v1/keys/{}", made["id"])).header("host", "gpu:8797")
            .header("cookie", format!("{}={ani}", login::COOKIE)).body(Body::empty()).unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);
        assert_eq!(send("GET", "/v1/models", &[("authorization", &bearer)]).await.0, StatusCode::UNAUTHORIZED);
        // a made-up cmod_ key is just rejected
        assert_eq!(send("GET", "/v1/models", &[("authorization", "Bearer cmod_00")]).await.0, StatusCode::UNAUTHORIZED);
    }

    fn studio_login_token(studio: &Arc<Studio>, name: &str) -> String {
        studio.login.as_ref().unwrap().sessions_create_for_test(name)
    }

    #[tokio::test]
    async fn disabled_db_and_vendor_routes() {
        let app = router(StudioConfig { data_dir: None, api_keys: vec![], ldap: None, local_admin: None });
        let (_, info) = call(&app, "GET", "/studio/v1/info", None, None).await;
        assert_eq!(info["db"], false);
        let (s, _) = call(&app, "GET", "/studio/v1/threads", None, None).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);

        let res = app
            .clone()
            .oneshot(Request::get("/studio/vendor/three/three.module.min.js").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()["access-control-allow-origin"], "*");
        assert!(res.headers()["content-type"].to_str().unwrap().starts_with("text/javascript"));

        let res = app
            .clone()
            .oneshot(Request::get("/studio/vendor/three/addons/loaders/OBJLoader.js").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::FOUND);
        assert!(res.headers()["location"].to_str().unwrap().starts_with("https://cdn.jsdelivr.net/npm/three@0.170.0/"));

        let res = app
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn web_tools_are_authenticated_and_guarded() {
        let app = app(&["key-a"]);
        let (s, _) = call(&app, "GET", "/studio/v1/web/status", None, None).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let (s, st) = call(&app, "GET", "/studio/v1/web/status", Some("key-a"), None).await;
        assert_eq!((s, st["enabled"].as_bool()), (StatusCode::OK, Some(false)));
        let (s, _) = call(&app, "POST", "/studio/v1/web/search", Some("key-a"), Some(json!({"query": "x"}))).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
        // Pages on this machine or the LAN are never fetched.
        for url in ["http://127.0.0.1:8797/v1/models", "http://localhost/", "http://192.168.1.1/", "http://[::1]/"] {
            let (s, _) = call(&app, "POST", "/studio/v1/web/fetch", Some("key-a"), Some(json!({ "url": url }))).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{url}");
        }
        let (s, _) = call(&app, "POST", "/studio/v1/web/fetch", Some("key-a"), Some(json!({"url": "file:///etc/passwd"}))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn web_search_uses_searxng() {
        let mock = Router::new().route(
            "/search",
            get(|q: axum::extract::Query<std::collections::HashMap<String, String>>| async move {
                assert_eq!(q.get("format").map(String::as_str), Some("json"));
                axum::Json(json!({ "results": [
                    { "title": format!("About {}", q["q"]), "url": "https://one.example/", "content": "first <b>hit</b>" },
                    { "title": "Two", "url": "https://two.example/", "content": "second" },
                ] }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });
        let app = router_with(Studio {
            db: None,
            db_error: None,
            api_keys: vec![],
            web: web::WebConfig {
                // the unreachable second provider is never asked: the first one has results
                providers: vec![web::Provider::Searxng(format!("http://{addr}")), web::Provider::Searxng("http://127.0.0.1:9".into())],
            },
            images: images::ImageConfig::default(),
            audio: audio::AudioConfig::default(),
            video: video::VideoConfig::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        });
        let (s, r) = call(&app, "POST", "/studio/v1/web/search", None, Some(json!({"query": "rust", "max_results": 1}))).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert_eq!(r["provider"], "searxng");
        assert_eq!(r["results"], json!([{ "title": "About rust", "url": "https://one.example/", "snippet": "first hit" }]));

        // A provider that is down is skipped for the next one; all down is an error.
        let app = router_with(Studio {
            db: None,
            db_error: None,
            api_keys: vec![],
            web: web::WebConfig {
                providers: vec![web::Provider::Searxng("http://127.0.0.1:9".into()), web::Provider::Searxng(format!("http://{addr}"))],
            },
            images: images::ImageConfig::default(),
            audio: audio::AudioConfig::default(),
            video: video::VideoConfig::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        });
        let (s, r) = call(&app, "POST", "/studio/v1/web/search", None, Some(json!({"query": "rust"}))).await;
        assert_eq!((s, r["results"].as_array().map(Vec::len)), (StatusCode::OK, Some(2)));
        let app = router_with(Studio {
            db: None,
            db_error: None,
            api_keys: vec![],
            web: web::WebConfig { providers: vec![web::Provider::Searxng("http://127.0.0.1:9".into())] },
            images: images::ImageConfig::default(),
            audio: audio::AudioConfig::default(),
            video: video::VideoConfig::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        });
        let (s, _) = call(&app, "POST", "/studio/v1/web/search", None, Some(json!({"query": "rust"}))).await;
        assert_eq!(s, StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn usage_middleware_records_openai_and_anthropic_per_account() {
        let db = Arc::new(db::Db::open_in_memory().unwrap());
        db.user_login("alice", "Alice", false, 1).unwrap();
        db.user_login("bob", "Bob", false, 1).unwrap();
        let sessions = login::Sessions::new(Some(db.clone()));
        let studio = Arc::new(Studio {
            db: Some(db.clone()),
            db_error: None,
            api_keys: vec!["engine-key".into()],
            web: Default::default(),
            images: Default::default(),
            audio: Default::default(),
            video: Default::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: Some(login::Login {
                ldap: login::LdapConfig::new(vec![], "DC=x".into()),
                engine_key: "engine-key".into(),
                sessions,
                local_admin: login::LocalAdmin::new("admin", "pw"),
            }),
        });

        let engine = Router::new()
            .route(
                "/v1/chat/completions",
                post(|headers: axum::http::HeaderMap| async move {
                    if headers.get("x-test-mode").and_then(|v| v.to_str().ok()) == Some("json") {
                        axum::response::Response::builder()
                            .header("content-type", "application/json")
                            .body(Body::from(
                                json!({
                                    "id": "chatcmpl-1",
                                    "model": "qwen4-q6k",
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
                                    "usage": {
                                        "prompt_tokens": 500,
                                        "completion_tokens": 40,
                                        "prompt_tokens_details": {"cached_tokens": 350}
                                    }
                                })
                                .to_string(),
                            ))
                            .unwrap()
                    } else {
                        let sse = concat!(
                            "data: {\"id\":\"1\",\"model\":\"qwen4-q6k\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
                            "data: {\"id\":\"1\",\"model\":\"qwen4-q6k\",\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
                            "data: {\"id\":\"1\",\"model\":\"qwen4-q6k\",\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":800}}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        axum::response::Response::builder()
                            .header("content-type", "text/event-stream")
                            .body(Body::from(sse))
                            .unwrap()
                    }
                }),
            )
            .route(
                "/v1/messages",
                post(|| async {
                    let sse = concat!(
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"qwen4-q6k\",\"usage\":{\"input_tokens\":600,\"cache_read_input_tokens\":500,\"output_tokens\":0}}}\n\n",
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
                        "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":15}}\n\n",
                        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                    );
                    axum::response::Response::builder()
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }),
            );

        let app = engine
            .merge(routes(studio.clone()))
            .layer(axum::middleware::from_fn_with_state(studio.clone(), login::inject));

        let alice_tok = studio_login_token(&studio, "alice");
        let alice_cookie = format!("{}={alice_tok}", login::COOKIE);
        let bob_tok = studio_login_token(&studio, "bob");
        let bob_cookie = format!("{}={bob_tok}", login::COOKIE);

        // Mint a personal API key for Alice ("zed")
        let req = Request::builder()
            .method("POST")
            .uri("/studio/v1/keys")
            .header("host", "gpu:8797")
            .header("cookie", &alice_cookie)
            .header("content-type", "application/json")
            .body(Body::from(r#"{"name":"zed"}"#))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let made: Value = serde_json::from_slice(&to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        let alice_key = made["key"].as_str().unwrap().to_string();

        // 1. Alice via Studio (OpenAI SSE)
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "gpu:8797")
            .header("cookie", &alice_cookie)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = to_bytes(res.into_body(), usize::MAX).await.unwrap();

        // 2. Alice via personal API key "zed" (Anthropic SSE)
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("host", "gpu:8797")
            .header("x-api-key", &alice_key)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = to_bytes(res.into_body(), usize::MAX).await.unwrap();

        // 3. Bob via Studio (OpenAI JSON)
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "gpu:8797")
            .header("cookie", &bob_cookie)
            .header("x-test-mode", "json")
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = to_bytes(res.into_body(), usize::MAX).await.unwrap();

        // Wait briefly for spawn_blocking DB writes to commit
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;

        // Verify Alice's analytics (sees Studio + zed key, NOT Bob)
        let req = Request::builder()
            .method("GET")
            .uri("/studio/v1/usage?range=24h&tz=420")
            .header("host", "gpu:8797")
            .header("cookie", &alice_cookie)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let alice_usage: Value = serde_json::from_slice(&to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(alice_usage["user"], "alice");
        assert_eq!(alice_usage["totals"]["requests"], 2);
        assert_eq!(alice_usage["totals"]["input_tokens"], 1600);
        assert_eq!(alice_usage["totals"]["cached_tokens"], 1300);
        assert_eq!(alice_usage["totals"]["uncached_input_tokens"], 300);
        assert_eq!(alice_usage["totals"]["output_tokens"], 40);
        assert_eq!(alice_usage["by_source"].as_array().unwrap().len(), 2);

        // Verify Bob's analytics (sees only his own JSON request)
        let req = Request::builder()
            .method("GET")
            .uri("/studio/v1/usage?range=30d")
            .header("host", "gpu:8797")
            .header("cookie", &bob_cookie)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bob_usage: Value = serde_json::from_slice(&to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(bob_usage["user"], "bob");
        assert_eq!(bob_usage["totals"]["requests"], 1);
        assert_eq!(bob_usage["totals"]["input_tokens"], 500);
        assert_eq!(bob_usage["totals"]["cached_tokens"], 350);
        assert_eq!(bob_usage["totals"]["output_tokens"], 40);

        // Verify admin GET /studio/v1/users includes per-user token totals
        let req = Request::builder()
            .method("GET")
            .uri("/studio/v1/users?range=24h")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let users_resp: Value = serde_json::from_slice(&to_bytes(res.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(users_resp["totals"]["requests"], 3);
        assert_eq!(users_resp["totals"]["input_tokens"], 2100);
        assert_eq!(users_resp["totals"]["cached_tokens"], 1650);
        assert_eq!(users_resp["totals"]["output_tokens"], 80);
        let users_arr = users_resp["users"].as_array().unwrap();
        let u_alice = users_arr.iter().find(|u| u["username"] == "alice").unwrap();
        assert_eq!((u_alice["requests"].as_i64(), u_alice["input_tokens"].as_i64(), u_alice["cached_tokens"].as_i64(), u_alice["output_tokens"].as_i64()), (Some(2), Some(1600), Some(1300), Some(40)));
        let u_bob = users_arr.iter().find(|u| u["username"] == "bob").unwrap();
        assert_eq!((u_bob["requests"].as_i64(), u_bob["total_tokens"].as_i64()), (Some(1), Some(540)));
    }

    #[tokio::test]
    async fn local_non_ldap_user_lifecycle_and_login() {
        let db = Arc::new(db::Db::open_in_memory().unwrap());
        db.user_login("ldap.user", "LDAP User", false, 1).unwrap();
        let sessions = login::Sessions::new(Some(db.clone()));
        let studio = Arc::new(Studio {
            db: Some(db.clone()),
            db_error: None,
            api_keys: vec!["engine-key".into()],
            web: Default::default(),
            images: Default::default(),
            audio: Default::default(),
            video: Default::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: Some(login::Login {
                ldap: login::LdapConfig::new(vec![], "DC=x".into()),
                engine_key: "engine-key".into(),
                sessions,
                local_admin: login::LocalAdmin::new("admin", "adminpass"),
            }),
        });
        let app = routes(studio.clone()).layer(axum::middleware::from_fn_with_state(studio.clone(), login::inject));

        // 1. Admin creates a local (non-LDAP) user
        let req = Request::builder()
            .method("POST")
            .uri("/studio/v1/users")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"username":"guest.dev","display":"Guest Dev","password":"secret123","role":"user"}"#))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // Duplicate username rejected with 409
        let req = Request::builder()
            .method("POST")
            .uri("/studio/v1/users")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"username":"guest.dev","password":"secret123"}"#))
            .unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::CONFLICT);

        // 2. Local user signs in without any LDAP server
        let do_login = |u: &str, p: &str| {
            let req = Request::builder()
                .method("POST")
                .uri("/studio/v1/login")
                .header("host", "gpu:8797")
                .header("content-type", "application/json")
                .body(Body::from(json!({"username": u, "password": p}).to_string()))
                .unwrap();
            app.clone().oneshot(req)
        };
        assert_eq!(do_login("guest.dev", "wrongpass").await.unwrap().status(), StatusCode::UNAUTHORIZED);
        let res = do_login("guest.dev", "secret123").await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let cookie = res.headers()["set-cookie"].to_str().unwrap().split(';').next().unwrap().to_string();

        let me_req = Request::builder()
            .method("GET")
            .uri("/studio/v1/me")
            .header("host", "gpu:8797")
            .header("cookie", &cookie)
            .body(Body::empty())
            .unwrap();
        let me_res = app.clone().oneshot(me_req).await.unwrap();
        assert_eq!(me_res.status(), StatusCode::OK);
        let me_v: Value = serde_json::from_slice(&to_bytes(me_res.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!((me_v["user"].as_str(), me_v["display"].as_str()), (Some("guest.dev"), Some("Guest Dev")));

        // 3. Admin resets password -> old session revoked, new password works
        let req = Request::builder()
            .method("PATCH")
            .uri("/studio/v1/users/guest.dev")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"password":"newsecret456"}"#))
            .unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);

        let me_req2 = Request::builder()
            .method("GET")
            .uri("/studio/v1/me")
            .header("host", "gpu:8797")
            .header("cookie", &cookie)
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(me_req2).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(do_login("guest.dev", "newsecret456").await.unwrap().status(), StatusCode::OK);

        // 4. Cannot delete LDAP user, CAN delete local user
        let del_ldap = Request::builder()
            .method("DELETE")
            .uri("/studio/v1/users/ldap.user")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(del_ldap).await.unwrap().status(), StatusCode::BAD_REQUEST);

        let del_local = Request::builder()
            .method("DELETE")
            .uri("/studio/v1/users/guest.dev")
            .header("host", "gpu:8797")
            .header("authorization", "Bearer engine-key")
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(del_local).await.unwrap().status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn flux3_images_generate_and_serve_roundtrip() {
        let png_bytes: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4];
        let png_clone = png_bytes.clone();
        let mock = Router::new()
            .route("/prompt", post(|| async { axum::Json(json!({ "prompt_id": "job-42" })) }))
            .route(
                "/history/{id}",
                get(|| async {
                    axum::Json(json!({
                        "job-42": {
                            "status": { "status_str": "success" },
                            "outputs": { "109": { "images": [{ "filename": "out.png", "subfolder": "", "type": "output" }] } }
                        }
                    }))
                }),
            )
            .route(
                "/view",
                get(move || {
                    let b = png_clone.clone();
                    async move { ([(header::CONTENT_TYPE, "image/png")], b) }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });
        let tmp_dir = std::env::temp_dir().join(format!("cmod-studio-img-test-{}", std::process::id()));
        let app = router_with(Studio {
            db: None,
            db_error: None,
            api_keys: vec![],
            web: Default::default(),
            images: images::ImageConfig {
                comfy_url: Some(format!("http://{addr}")),
                images_dir: tmp_dir.clone(),
                ..Default::default()
            },
            audio: Default::default(),
            video: Default::default(),
            ocr: Arc::new(ocr::OcrEngine::default()),
            sidecar_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            login: None,
        });
        let (st, info) = call(&app, "GET", "/studio/v1/images/status", None, None).await;
        assert_eq!((st, info["enabled"].as_bool()), (StatusCode::OK, Some(true)));
        let (st, gen) = call(
            &app,
            "POST",
            "/studio/v1/images/generate",
            None,
            Some(json!({ "prompt": "a red fox in snow", "size": "16:9", "steps": 16, "seed": 7 })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{gen}");
        assert_eq!((&gen["width"], &gen["height"], &gen["seed"]), (&json!(1344), &json!(768), &json!(7)));
        let url = gen["url"].as_str().unwrap();
        let res = app.clone().oneshot(Request::builder().uri(url).body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let got = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        assert_eq!(got.as_ref(), png_bytes.as_slice());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
