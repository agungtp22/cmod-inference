//! `/studio/v1/workspaces/*`: per-thread virtual workspaces, ZIP export, and optional
//! Docker/Podman sandbox runner with reverse-proxy live preview.
//!
//! Each workspace lives under `<data_dir>/workspaces/<tenant_hash>/<workspace_id>/`.
//! File operations (`list`, `read`, `write`, `edit`, `delete`, `zip`) always work without any
//! external runtime. Command execution (`exec`) and dev-server previews (`server/start`,
//! `server/stop`, `server/logs`, `preview/*`) run inside an isolated Docker or Podman container
//! when available (`CMOD_STUDIO_SANDBOX_RUNTIME=auto|docker|podman|off`).

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Write};
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::api::{ApiError, ApiResult};
use crate::db;
use crate::Studio;

const MAX_FILE_BYTES: usize = 4 << 20;
const MAX_WORKSPACE_FILES: usize = 1_000;
const MAX_ZIP_BYTES: usize = 64 << 20;
const MAX_EXEC_OUTPUT_BYTES: usize = 32 * 1024;
const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 300;
const DEFAULT_IDLE_SECS: u64 = 900;
const DEFAULT_MAX_SERVERS: usize = 4;
const DEFAULT_TTL_HOURS: u64 = 24;
const DEFAULT_MAX_DISK_MB: u64 = 5_120;
const ATIME_MARKER: &str = ".cmod_ws_atime";

/// Directories skipped during recursive listing and ZIP packaging so `node_modules` or build
/// artifacts don't bloat the file tree or archive.
const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    ".next",
    ".nuxt",
    ".svelte-kit",
    "target",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    ".cache",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxRuntime {
    Docker,
    Podman,
    Disabled,
}

impl SandboxRuntime {
    pub fn as_str(self) -> &'static str {
        match self {
            SandboxRuntime::Docker => "docker",
            SandboxRuntime::Podman => "podman",
            SandboxRuntime::Disabled => "disabled",
        }
    }

    pub fn bin(self) -> Option<&'static str> {
        match self {
            SandboxRuntime::Docker => Some("docker"),
            SandboxRuntime::Podman => Some("podman"),
            SandboxRuntime::Disabled => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceConfig {
    pub root: PathBuf,
    pub runtime: SandboxRuntime,
    pub network: String,
    pub cpus: String,
    pub memory: String,
    pub pids_limit: u32,
    pub timeout_secs: u64,
    pub idle_secs: u64,
    pub max_servers: usize,
    pub ttl_secs: u64,
    pub max_disk_bytes: u64,
    pub default_image: Option<String>,
}

impl Default for WorkspaceConfig {
    fn default() -> Self {
        Self {
            root: std::env::temp_dir().join("cmod-studio-workspaces"),
            runtime: SandboxRuntime::Disabled,
            network: "bridge".into(),
            cpus: "2".into(),
            memory: "2g".into(),
            pids_limit: 256,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            idle_secs: DEFAULT_IDLE_SECS,
            max_servers: DEFAULT_MAX_SERVERS,
            ttl_secs: DEFAULT_TTL_HOURS * 3600,
            max_disk_bytes: DEFAULT_MAX_DISK_MB << 20,
            default_image: None,
        }
    }
}

fn command_available(bin: &str) -> bool {
    std::process::Command::new(bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

impl WorkspaceConfig {
    pub fn from_env(data_dir: &Path) -> Self {
        let var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let root = var("CMOD_STUDIO_WORKSPACES_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("workspaces"));

        let runtime = match var("CMOD_STUDIO_SANDBOX_RUNTIME")
            .unwrap_or_else(|| "auto".into())
            .to_ascii_lowercase()
            .as_str()
        {
            "off" | "disabled" | "none" | "false" | "0" => SandboxRuntime::Disabled,
            "docker" => SandboxRuntime::Docker,
            "podman" => SandboxRuntime::Podman,
            _ => {
                if command_available("docker") {
                    SandboxRuntime::Docker
                } else if command_available("podman") {
                    SandboxRuntime::Podman
                } else {
                    SandboxRuntime::Disabled
                }
            }
        };

        let network = var("CMOD_STUDIO_SANDBOX_NETWORK").unwrap_or_else(|| "bridge".into());
        let cpus = var("CMOD_STUDIO_SANDBOX_CPUS").unwrap_or_else(|| "2".into());
        let memory = var("CMOD_STUDIO_SANDBOX_MEMORY").unwrap_or_else(|| "2g".into());
        let pids_limit = var("CMOD_STUDIO_SANDBOX_PIDS")
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let timeout_secs = var("CMOD_STUDIO_SANDBOX_TIMEOUT")
            .and_then(|v| v.parse::<u64>().ok())
            .map(|v| v.clamp(5, MAX_TIMEOUT_SECS))
            .unwrap_or(DEFAULT_TIMEOUT_SECS);
        let idle_secs = var("CMOD_STUDIO_SANDBOX_IDLE_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .map(|v| v.clamp(60, 86_400))
            .unwrap_or(DEFAULT_IDLE_SECS);
        let max_servers = var("CMOD_STUDIO_SANDBOX_MAX_SERVERS")
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, 32))
            .unwrap_or(DEFAULT_MAX_SERVERS);
        let ttl_hours = var("CMOD_STUDIO_WORKSPACES_TTL_HOURS")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_TTL_HOURS);
        let max_disk_mb = var("CMOD_STUDIO_WORKSPACES_MAX_MB")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_MAX_DISK_MB);
        let default_image = var("CMOD_STUDIO_SANDBOX_IMAGE");

        tracing::info!(
            root = %root.display(),
            sandbox = runtime.as_str(),
            network = %network,
            ttl_hours = ttl_hours,
            max_disk_mb = max_disk_mb,
            "cmod-studio: virtual workspace aktif"
        );

        Self {
            root,
            runtime,
            network,
            cpus,
            memory,
            pids_limit,
            timeout_secs,
            idle_secs,
            max_servers,
            ttl_secs: ttl_hours.saturating_mul(3600),
            max_disk_bytes: max_disk_mb.saturating_mul(1 << 20),
            default_image,
        }
    }
}

#[derive(Clone)]
struct RunningServer {
    container_name: String,
    host_port: u16,
    container_port: u16,
    image: String,
    command: String,
    preview_token: String,
    started_at: u64,
    last_access: Arc<AtomicU64>,
}

pub struct WorkspaceManager {
    pub cfg: WorkspaceConfig,
    servers: Mutex<HashMap<String, RunningServer>>,
    http: reqwest::Client,
}

impl Default for WorkspaceManager {
    fn default() -> Self {
        Self::new(WorkspaceConfig::default())
    }
}

impl WorkspaceManager {
    pub fn new(cfg: WorkspaceConfig) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            cfg,
            servers: Mutex::new(HashMap::new()),
            http,
        }
    }

    fn key(tenant: &str, workspace_id: &str) -> String {
        format!("{}/{}", tenant_hash(tenant), workspace_id)
    }

    fn workspace_dir(&self, tenant: &str, workspace_id: &str) -> PathBuf {
        self.cfg
            .root
            .join(tenant_hash(tenant))
            .join(workspace_id)
    }

    fn get_server(&self, key: &str) -> Option<RunningServer> {
        self.servers.lock().ok()?.get(key).cloned()
    }

    fn find_server_by_workspace_and_token(&self, workspace_id: &str, token: &str) -> Option<RunningServer> {
        let suffix = format!("/{workspace_id}");
        let guard = self.servers.lock().ok()?;
        guard.iter().find_map(|(k, srv)| {
            if k.ends_with(&suffix) && constant_time_eq(srv.preview_token.as_bytes(), token.as_bytes()) {
                Some(srv.clone())
            } else {
                None
            }
        })
    }

    /// Reaps idle containers whose `last_access` exceeded `idle_secs`.
    async fn reap_idle(&self) {
        let Some(bin) = self.cfg.runtime.bin() else {
            return;
        };
        let now = now_secs();
        let expired: Vec<(String, String)> = {
            let Ok(mut map) = self.servers.lock() else {
                return;
            };
            let keys: Vec<String> = map
                .iter()
                .filter(|(_, s)| now.saturating_sub(s.last_access.load(Ordering::Relaxed)) > self.cfg.idle_secs)
                .map(|(k, _)| k.clone())
                .collect();
            keys.into_iter()
                .filter_map(|k| map.remove(&k).map(|s| (k, s.container_name)))
                .collect()
        };
        for (_, cname) in expired {
            tracing::info!(container = %cname, "cmod-studio: stopping idle sandbox container");
            let _ = stop_container_by_name(bin, &cname).await;
        }
    }

    /// Removes any leftover `cmod-ws-*` containers from previous restarts.
    pub async fn cleanup_orphans(&self) {
        let Some(bin) = self.cfg.runtime.bin() else {
            return;
        };
        let out = Command::new(bin)
            .args(["ps", "-aq", "--filter", "name=cmod-ws-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .await;
        let Ok(o) = out else { return };
        let ids: Vec<String> = String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !ids.is_empty() {
            tracing::info!(count = ids.len(), "cmod-studio: cleaning up orphan sandbox containers");
            let mut cmd = Command::new(bin);
            cmd.args(["rm", "-f"]).args(&ids);
            let _ = cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().await;
        }
    }

    /// Stops any running server and removes the workspace directory for a thread.
    pub async fn remove_workspace(&self, tenant: &str, workspace_id: &str) {
        let key = Self::key(tenant, workspace_id);
        let removed = self.servers.lock().ok().and_then(|mut m| m.remove(&key));
        if let (Some(bin), Some(srv)) = (self.cfg.runtime.bin(), removed) {
            let _ = stop_container_by_name(bin, &srv.container_name).await;
        }
        let dir = self.workspace_dir(tenant, workspace_id);
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    /// Enforces workspace TTL (`ttl_secs`) and global disk cap (`max_disk_bytes`) by pruning
    /// expired or least-recently-used non-running workspace directories.
    pub fn reap_workspaces(&self) -> (usize, u64) {
        let root = &self.cfg.root;
        if !root.exists() || (self.cfg.ttl_secs == 0 && self.cfg.max_disk_bytes == 0) {
            return (0, 0);
        }
        let active_keys: HashSet<String> = self
            .servers
            .lock()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        let now = now_secs();
        let mut entries: Vec<(String, PathBuf, u64, u64)> = Vec::new(); // (key, path, last_touch, bytes)

        let Ok(tenants) = std::fs::read_dir(root) else {
            return (0, 0);
        };
        for t_entry in tenants.flatten() {
            let t_path = t_entry.path();
            if !t_path.is_dir() {
                continue;
            }
            let t_name = t_entry.file_name().to_string_lossy().into_owned();
            let Ok(ws_dirs) = std::fs::read_dir(&t_path) else {
                continue;
            };
            for w_entry in ws_dirs.flatten() {
                let w_path = w_entry.path();
                if !w_path.is_dir() {
                    continue;
                }
                let w_name = w_entry.file_name().to_string_lossy().into_owned();
                let key = format!("{t_name}/{w_name}");
                let last_touch = workspace_last_touch(&w_path);
                let bytes = dir_size_bytes(&w_path);
                entries.push((key, w_path, last_touch, bytes));
            }
        }

        let mut removed_count = 0usize;
        let mut freed_bytes = 0u64;
        let mut kept: Vec<(String, PathBuf, u64, u64)> = Vec::new();
        let mut total_bytes: u64 = 0;

        // Pass 1: remove expired workspaces (unless a server is actively running for them).
        for item in entries {
            let expired = self.cfg.ttl_secs > 0 && now.saturating_sub(item.2) > self.cfg.ttl_secs;
            if expired && !active_keys.contains(&item.0) {
                if std::fs::remove_dir_all(&item.1).is_ok() {
                    removed_count += 1;
                    freed_bytes = freed_bytes.saturating_add(item.3);
                    continue;
                }
            }
            total_bytes = total_bytes.saturating_add(item.3);
            kept.push(item);
        }

        // Pass 2: LRU eviction if total disk usage still exceeds max_disk_bytes.
        if self.cfg.max_disk_bytes > 0 && total_bytes > self.cfg.max_disk_bytes {
            kept.sort_by_key(|item| item.2); // oldest first
            for item in kept {
                if total_bytes <= self.cfg.max_disk_bytes {
                    break;
                }
                if active_keys.contains(&item.0) {
                    continue;
                }
                if std::fs::remove_dir_all(&item.1).is_ok() {
                    removed_count += 1;
                    freed_bytes = freed_bytes.saturating_add(item.3);
                    total_bytes = total_bytes.saturating_sub(item.3);
                }
            }
        }

        // Prune empty tenant directories.
        if let Ok(tenants) = std::fs::read_dir(root) {
            for t_entry in tenants.flatten() {
                let t_path = t_entry.path();
                if t_path.is_dir() && std::fs::read_dir(&t_path).map(|mut r| r.next().is_none()).unwrap_or(false) {
                    let _ = std::fs::remove_dir(&t_path);
                }
            }
        }

        if removed_count > 0 {
            tracing::info!(
                removed = removed_count,
                freed_mb = freed_bytes / (1 << 20),
                "cmod-studio: reaped expired/over-quota workspaces"
            );
        }
        (removed_count, freed_bytes)
    }

    /// Spawns a background reaper task for idle containers and expired/over-quota workspaces.
    pub fn spawn_reaper(self: &Arc<Self>) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            mgr.cleanup_orphans().await;
            let mgr_init = Arc::clone(&mgr);
            let _ = tokio::task::spawn_blocking(move || mgr_init.reap_workspaces()).await;

            let mut tick_count: u64 = 0;
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                tick_count = tick_count.wrapping_add(1);
                mgr.reap_idle().await;
                if tick_count % 10 == 0 {
                    let mgr_disk = Arc::clone(&mgr);
                    let _ = tokio::task::spawn_blocking(move || mgr_disk.reap_workspaces()).await;
                }
            }
        });
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn tenant_hash(tenant: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"cmod-studio-ws:");
    h.update(tenant.as_bytes());
    let digest = h.finalize();
    let mut out = String::with_capacity(24);
    for b in &digest[..12] {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn random_hex(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    let _ = getrandom::getrandom(&mut buf);
    let mut out = String::with_capacity(bytes_len * 2);
    for b in buf {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_ws_id(id: &str) -> ApiResult<()> {
    if db::valid_id(id) {
        Ok(())
    } else {
        Err(ApiError::bad_request("invalid workspace id"))
    }
}

/// Normalizes a relative workspace path and blocks traversal, absolute paths, and control chars.
pub fn normalize_rel_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim().replace('\\', "/");
    let trimmed = trimmed.trim_start_matches("./");
    if trimmed.is_empty() {
        return Err("file path cannot be empty".into());
    }
    if trimmed.len() > 260 {
        return Err("file path is too long".into());
    }
    if trimmed.contains('\0') || trimmed.bytes().any(|b| b < 0x20) {
        return Err("file path contains control characters".into());
    }
    let p = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s == ".git" {
                    return Err("access to .git is not allowed".into());
                }
                clean.push(seg);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("invalid path (traversal or absolute): {raw}"));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("file path cannot be empty".into());
    }
    Ok(clean)
}

fn rel_to_unix(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn ensure_within_root(root: &Path, target: &Path) -> Result<(), String> {
    let canon_root = root
        .canonicalize()
        .map_err(|e| format!("workspace root error: {e}"))?;
    let mut probe = target.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            return Err("invalid path".into());
        }
    }
    let canon_probe = probe
        .canonicalize()
        .map_err(|e| format!("path error: {e}"))?;
    if !canon_probe.starts_with(&canon_root) {
        return Err("path escapes workspace root".into());
    }
    Ok(())
}

fn touch_workspace(dir: &Path) {
    let marker = dir.join(ATIME_MARKER);
    let _ = std::fs::write(marker, now_secs().to_string());
}

fn workspace_last_touch(dir: &Path) -> u64 {
    let marker = dir.join(ATIME_MARKER);
    if let Ok(text) = std::fs::read_to_string(&marker) {
        if let Ok(ts) = text.trim().parse::<u64>() {
            return ts;
        }
    }
    dir.metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn dir_size_bytes(root: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                total = total.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
            }
        }
    }
    total
}

#[derive(Debug, Serialize)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
}

fn collect_files(root: &Path) -> std::io::Result<Vec<FileEntry>> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let ft = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if ft.is_dir() {
                if SKIP_DIRS.contains(&name_s.as_ref()) {
                    continue;
                }
                stack.push(path);
            } else if ft.is_file() {
                if name_s == ATIME_MARKER {
                    continue;
                }
                if let Ok(rel) = path.strip_prefix(root) {
                    let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    out.push(FileEntry {
                        path: rel_to_unix(rel),
                        size,
                    });
                    if out.len() >= MAX_WORKSPACE_FILES {
                        break;
                    }
                }
            }
        }
        if out.len() >= MAX_WORKSPACE_FILES {
            break;
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

/// Detects a sensible default container image based on files in the workspace.
pub fn detect_image(ws_dir: &Path, override_image: Option<&str>) -> String {
    if let Some(img) = override_image {
        let trimmed = img.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if ws_dir.join("package.json").exists() {
        return "docker.io/library/node:22-alpine".into();
    }
    if ws_dir.join("go.mod").exists() {
        return "docker.io/library/golang:1.23-alpine".into();
    }
    if ws_dir.join("Cargo.toml").exists() {
        return "docker.io/library/rust:1.85-alpine".into();
    }
    if ws_dir.join("requirements.txt").exists() || ws_dir.join("pyproject.toml").exists() {
        return "docker.io/library/python:3.12-slim".into();
    }
    // Check if there are any .go or .py files at top level
    if let Ok(rd) = std::fs::read_dir(ws_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".go") {
                return "docker.io/library/golang:1.23-alpine".into();
            }
            if name.ends_with(".py") {
                return "docker.io/library/python:3.12-slim".into();
            }
        }
    }
    "docker.io/library/node:22-alpine".into()
}

fn validate_image_name(img: &str) -> Result<String, String> {
    let s = img.trim();
    if s.is_empty() || s.len() > 128 {
        return Err("invalid image name".into());
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b':' | b'.' | b'_' | b'-'))
    {
        return Err("image name contains disallowed characters".into());
    }
    if s.starts_with('-') {
        return Err("image name cannot start with '-'".into());
    }
    Ok(s.to_string())
}

fn pick_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("failed to allocate port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to read port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

async fn stop_container_by_name(bin: &str, name: &str) -> std::io::Result<()> {
    let _ = Command::new(bin)
        .args(["rm", "-f", name])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await?;
    Ok(())
}

async fn is_container_running(bin: &str, name: &str) -> bool {
    let out = Command::new(bin)
        .args(["inspect", "-f", "{{.State.Running}}", name])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await;
    matches!(out, Ok(o) if o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == "true")
}

async fn container_logs(bin: &str, name: &str, tail: usize) -> String {
    let out = Command::new(bin)
        .args(["logs", "--tail", &tail.to_string(), name])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await;
    match out {
        Ok(o) => {
            let mut s = String::new();
            if !o.stdout.is_empty() {
                s.push_str(&String::from_utf8_lossy(&o.stdout));
            }
            if !o.stderr.is_empty() {
                if !s.is_empty() && !s.ends_with('\n') {
                    s.push('\n');
                }
                s.push_str(&String::from_utf8_lossy(&o.stderr));
            }
            truncate_utf8(&s, MAX_EXEC_OUTPUT_BYTES)
        }
        Err(e) => format!("failed to read logs: {e}"),
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n…[truncated {} bytes]", &s[..end], s.len() - end)
}

/// Builds a ZIP archive in memory from `(relative_path, bytes)` entries.
pub fn build_zip_bytes(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let mut total = 0usize;
    let mut seen = HashSet::new();
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (raw_path, data) in entries {
            let norm = normalize_rel_path(raw_path)?;
            let name = rel_to_unix(&norm);
            if !seen.insert(name.clone()) {
                continue;
            }
            total = total.saturating_add(data.len());
            if total > MAX_ZIP_BYTES {
                return Err("archive exceeds maximum size limit".into());
            }
            zip.start_file(name, opts)
                .map_err(|e| format!("zip error: {e}"))?;
            zip.write_all(data)
                .map_err(|e| format!("zip write error: {e}"))?;
        }
        zip.finish().map_err(|e| format!("zip finish error: {e}"))?;
    }
    Ok(cursor.into_inner())
}

// ═════════════════════════════ HTTP Handlers ═════════════════════════════

/// `GET /studio/v1/workspaces/status`
pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let cfg = &s.workspaces.cfg;
    Ok(Json(json!({
        "enabled": true,
        "sandbox_enabled": cfg.runtime != SandboxRuntime::Disabled,
        "sandbox_runtime": cfg.runtime.as_str(),
        "sandbox_network": cfg.network,
        "default_image": cfg.default_image,
        "idle_secs": cfg.idle_secs,
        "ttl_hours": cfg.ttl_secs / 3600,
        "max_disk_mb": cfg.max_disk_bytes >> 20,
    })))
}

/// `GET /studio/v1/workspaces/{id}/files`
pub async fn list_files(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let key = WorkspaceManager::key(&tenant, &id);
    let srv = s.workspaces.get_server(&key);
    let files = tokio::task::spawn_blocking(move || collect_files(&dir))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let server_json = match srv {
        Some(ref r) => json!({
            "running": true,
            "port": r.container_port,
            "image": r.image,
            "command": r.command,
            "preview_url": format!("/studio/v1/workspaces/{id}/preview/?_cmod_pt={}", r.preview_token),
        }),
        None => json!({ "running": false }),
    };

    Ok(Json(json!({
        "workspace_id": id,
        "files": files,
        "server": server_json,
    })))
}

#[derive(Deserialize)]
pub struct FileQuery {
    path: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default)]
    numbered: Option<bool>,
}

/// Slice a text file to an optional 1-based inclusive `[start_line, end_line]` range and
/// optionally prefix each line with `N: `. Returns `(rendered_text, total_lines, actual_start, actual_end)`.
fn slice_file_lines(
    text: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    numbered: bool,
) -> (String, usize, usize, usize) {
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return (String::new(), 0, 1, 0);
    }
    let s = start_line.unwrap_or(1).max(1).min(total);
    let e = end_line.unwrap_or(total).max(s).min(total);
    if !numbered && start_line.is_none() && end_line.is_none() {
        return (text.to_string(), total, 1, total);
    }
    let slice = &lines[(s - 1)..e];
    let rendered = if numbered {
        slice
            .iter()
            .enumerate()
            .map(|(i, line)| format!("{}: {}", s + i, line))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        slice.join("\n")
    };
    (rendered, total, s, e)
}

/// `GET /studio/v1/workspaces/{id}/file?path=...&start_line=...&end_line=...&numbered=true`
pub async fn read_file(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<FileQuery>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let rel = normalize_rel_path(&q.path).map_err(ApiError::bad_request)?;
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let rel_str = rel_to_unix(&rel);
    let start_line = q.start_line;
    let end_line = q.end_line;
    let numbered = q.numbered.unwrap_or(false);
    let res = tokio::task::spawn_blocking(move || -> Result<(String, usize, usize, usize, usize), ApiError> {
        let target = dir.join(&rel);
        if !target.is_file() {
            return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", format!("file not found: {rel_str}")));
        }
        ensure_within_root(&dir, &target).map_err(ApiError::bad_request)?;
        let meta = std::fs::metadata(&target)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        if meta.len() as usize > MAX_FILE_BYTES {
            return Err(ApiError::bad_request("file exceeds maximum readable size (4 MiB)"));
        }
        let bytes = std::fs::read(&target)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        let is_binary = bytes[..bytes.len().min(8192)].contains(&0);
        if is_binary {
            return Ok((
                format!("[Binary file: {} bytes — use Download to save this file]", bytes.len()),
                bytes.len(),
                0,
                1,
                0,
            ));
        }
        let full_text = String::from_utf8_lossy(&bytes);
        let (rendered, total, s_ln, e_ln) = slice_file_lines(&full_text, start_line, end_line, numbered);
        Ok((rendered, bytes.len(), total, s_ln, e_ln))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    Ok(Json(json!({
        "path": rel_to_unix(&normalize_rel_path(&q.path).unwrap_or_default()),
        "content": res.0,
        "size": res.1,
        "total_lines": res.2,
        "start_line": res.3,
        "end_line": res.4,
    })))
}

#[derive(Deserialize)]
pub struct WriteFileReq {
    path: String,
    content: String,
}

/// `POST /studio/v1/workspaces/{id}/write`
pub async fn write_file(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<WriteFileReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let rel = normalize_rel_path(&req.path).map_err(ApiError::bad_request)?;
    if req.content.len() > MAX_FILE_BYTES {
        return Err(ApiError::bad_request("file content exceeds 4 MiB limit"));
    }
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let rel_str = rel_to_unix(&rel);
    let content = req.content;
    let bytes_written = content.len();
    tokio::task::spawn_blocking(move || -> Result<(), ApiError> {
        std::fs::create_dir_all(&dir)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        let target = dir.join(&rel);
        ensure_within_root(&dir, &target).map_err(ApiError::bad_request)?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
            ensure_within_root(&dir, parent).map_err(ApiError::bad_request)?;
        }
        std::fs::write(&target, content.as_bytes())
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        touch_workspace(&dir);
        Ok(())
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    Ok(Json(json!({
        "ok": true,
        "path": rel_str,
        "size": bytes_written,
    })))
}

#[derive(Deserialize)]
pub struct WriteBatchItem {
    path: String,
    content: String,
}

#[derive(Deserialize)]
pub struct WriteBatchReq {
    files: Vec<WriteBatchItem>,
}

/// `POST /studio/v1/workspaces/{id}/write_batch` — saves multiple files at once (e.g. from a
/// Markdown project card into the workspace).
pub async fn write_batch(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<WriteBatchReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    if req.files.is_empty() {
        return Err(ApiError::bad_request("no files provided"));
    }
    if req.files.len() > MAX_WORKSPACE_FILES {
        return Err(ApiError::bad_request("too many files in batch"));
    }
    let mut normalized = Vec::with_capacity(req.files.len());
    for item in req.files {
        let rel = normalize_rel_path(&item.path).map_err(ApiError::bad_request)?;
        if item.content.len() > MAX_FILE_BYTES {
            return Err(ApiError::bad_request(format!("file {} exceeds 4 MiB limit", item.path)));
        }
        normalized.push((rel, item.content));
    }
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let written = tokio::task::spawn_blocking(move || -> Result<Vec<String>, ApiError> {
        std::fs::create_dir_all(&dir)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        let mut paths = Vec::with_capacity(normalized.len());
        for (rel, content) in normalized {
            let target = dir.join(&rel);
            ensure_within_root(&dir, &target).map_err(ApiError::bad_request)?;
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
                ensure_within_root(&dir, parent).map_err(ApiError::bad_request)?;
            }
            std::fs::write(&target, content.as_bytes())
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
            paths.push(rel_to_unix(&rel));
        }
        touch_workspace(&dir);
        Ok(paths)
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    Ok(Json(json!({
        "ok": true,
        "count": written.len(),
        "files": written,
    })))
}

#[derive(Deserialize, Clone)]
pub struct EditOp {
    #[serde(default)]
    old_text: Option<String>,
    #[serde(default)]
    new_text: String,
    #[serde(default)]
    replace_all: bool,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
}

#[derive(Deserialize)]
pub struct EditFileReq {
    path: String,
    #[serde(default)]
    old_text: Option<String>,
    #[serde(default)]
    new_text: Option<String>,
    #[serde(default)]
    replace_all: bool,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default)]
    edits: Vec<EditOp>,
}

/// Apply one or more surgical edit operations (snippet search/replace or 1-based line range)
/// atomically to `current`. Returns `(updated_text, replacements, lines_added, lines_removed)`.
fn apply_workspace_edits(current: &str, ops: &[EditOp]) -> Result<(String, usize, usize, usize), String> {
    if ops.is_empty() {
        return Err("provide old_text/new_text, start_line/end_line, or edits[]".to_string());
    }
    let mut text = current.to_string();
    let mut total_replacements = 0usize;
    let mut total_added = 0usize;
    let mut total_removed = 0usize;

    for (idx, op) in ops.iter().enumerate() {
        let label = if ops.len() > 1 { format!("edit[{}]: ", idx) } else { String::new() };
        if let Some(start_ln) = op.start_line {
            let end_ln = op.end_line.unwrap_or(start_ln);
            if start_ln == 0 || end_ln < start_ln {
                return Err(format!("{label}invalid line range {start_ln}..{end_ln} (1-based inclusive)"));
            }
            let had_trailing_nl = text.ends_with('\n');
            let mut lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
            let total_lines = lines.len();
            if start_ln > total_lines + 1 || end_ln > total_lines {
                return Err(format!(
                    "{label}line range {start_ln}..{end_ln} out of bounds (file has {total_lines} lines)"
                ));
            }
            let removed_count = end_ln - start_ln + 1;
            let replacement_lines: Vec<String> = if op.new_text.is_empty() {
                Vec::new()
            } else {
                op.new_text.replace("\r\n", "\n").split('\n').map(|l| l.to_string()).collect()
            };
            let added_count = replacement_lines.len();
            lines.splice((start_ln - 1)..end_ln, replacement_lines);
            text = lines.join("\n");
            if had_trailing_nl && !text.is_empty() {
                text.push('\n');
            }
            total_replacements += 1;
            total_added += added_count;
            total_removed += removed_count;
        } else if let Some(ref old_raw) = op.old_text {
            if old_raw.is_empty() {
                return Err(format!("{label}old_text cannot be empty"));
            }
            let (needle, repl) = if text.contains(old_raw.as_str()) {
                (old_raw.clone(), op.new_text.clone())
            } else {
                // Fallback: normalize CRLF to LF for matching.
                let norm_text = text.replace("\r\n", "\n");
                let norm_old = old_raw.replace("\r\n", "\n");
                if norm_text.contains(norm_old.as_str()) {
                    text = norm_text;
                    (norm_old, op.new_text.replace("\r\n", "\n"))
                } else {
                    return Err(format!(
                        "{label}old_text not found in file — call ws_read_file to verify exact lines"
                    ));
                }
            };
            let count = text.matches(&needle).count();
            let applied = if op.replace_all { count } else { 1 };
            let old_lines = needle.lines().count().max(1);
            let new_lines = if repl.is_empty() { 0 } else { repl.lines().count().max(1) };
            text = if op.replace_all {
                text.replace(&needle, &repl)
            } else {
                text.replacen(&needle, &repl, 1)
            };
            total_replacements += applied;
            total_added += new_lines * applied;
            total_removed += old_lines * applied;
        } else {
            return Err(format!("{label}each edit must specify old_text or start_line"));
        }
    }

    Ok((text, total_replacements, total_added, total_removed))
}

/// `POST /studio/v1/workspaces/{id}/edit`
pub async fn edit_file(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<EditFileReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let rel = normalize_rel_path(&req.path).map_err(ApiError::bad_request)?;
    let ops: Vec<EditOp> = if !req.edits.is_empty() {
        req.edits
    } else {
        vec![EditOp {
            old_text: req.old_text,
            new_text: req.new_text.unwrap_or_default(),
            replace_all: req.replace_all,
            start_line: req.start_line,
            end_line: req.end_line,
        }]
    };
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let rel_str = rel_to_unix(&rel);
    let (replacements, added, removed, total_lines, size) =
        tokio::task::spawn_blocking(move || -> Result<(usize, usize, usize, usize, usize), ApiError> {
            let target = dir.join(&rel);
            if !target.is_file() {
                return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", format!("file not found: {rel_str}")));
            }
            ensure_within_root(&dir, &target).map_err(ApiError::bad_request)?;
            let current = std::fs::read_to_string(&target)
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
            let (updated, replacements, added, removed) =
                apply_workspace_edits(&current, &ops).map_err(ApiError::bad_request)?;
            if updated.len() > MAX_FILE_BYTES {
                return Err(ApiError::bad_request("edited file exceeds 4 MiB limit"));
            }
            let total_lines = updated.lines().count();
            std::fs::write(&target, updated.as_bytes())
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
            touch_workspace(&dir);
            Ok((replacements, added, removed, total_lines, updated.len()))
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    Ok(Json(json!({
        "ok": true,
        "path": rel_to_unix(&normalize_rel_path(&req.path).unwrap_or_default()),
        "replacements": replacements,
        "lines_added": added,
        "lines_removed": removed,
        "total_lines": total_lines,
        "size": size,
    })))
}

#[derive(Deserialize)]
pub struct DeleteFileReq {
    path: String,
}

/// `POST /studio/v1/workspaces/{id}/delete`
pub async fn delete_file(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<DeleteFileReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let rel = normalize_rel_path(&req.path).map_err(ApiError::bad_request)?;
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let rel_str = rel_to_unix(&rel);
    tokio::task::spawn_blocking(move || -> Result<(), ApiError> {
        let target = dir.join(&rel);
        if !target.exists() {
            return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", format!("path not found: {rel_str}")));
        }
        ensure_within_root(&dir, &target).map_err(ApiError::bad_request)?;
        if target.is_dir() {
            std::fs::remove_dir_all(&target)
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        } else {
            std::fs::remove_file(&target)
                .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        }
        Ok(())
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    Ok(Json(json!({ "ok": true, "path": rel_to_unix(&normalize_rel_path(&req.path).unwrap_or_default()) })))
}

/// `GET /studio/v1/workspaces/{id}/zip` — downloads the entire workspace as a `.zip` archive.
pub async fn download_zip(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Response> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let dir = s.workspaces.workspace_dir(&tenant, &id);
    let zip_bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ApiError> {
        let files = collect_files(&dir)
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
        if files.is_empty() {
            return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "workspace is empty"));
        }
        let mut entries = Vec::with_capacity(files.len());
        let mut total = 0usize;
        for f in files {
            let target = dir.join(&f.path);
            let Ok(data) = std::fs::read(&target) else {
                continue;
            };
            total = total.saturating_add(data.len());
            if total > MAX_ZIP_BYTES {
                return Err(ApiError::bad_request("workspace exceeds maximum ZIP size (64 MiB)"));
            }
            entries.push((f.path, data));
        }
        build_zip_bytes(&entries).map_err(ApiError::bad_request)
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))??;

    let fname = format!("workspace-{id}.zip");
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/zip")),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("attachment; filename=\"{fname}\""))
                    .unwrap_or_else(|_| HeaderValue::from_static("attachment; filename=\"workspace.zip\"")),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        zip_bytes,
    )
        .into_response())
}

#[derive(Deserialize)]
pub struct BundleZipReq {
    #[serde(default)]
    name: Option<String>,
    files: Vec<WriteBatchItem>,
}

/// `POST /studio/v1/workspaces/bundle-zip` — stateless ZIP packer for Markdown multi-file projects.
pub async fn bundle_zip(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<BundleZipReq>,
) -> ApiResult<Response> {
    s.tenant(&headers)?;
    if req.files.is_empty() {
        return Err(ApiError::bad_request("no files provided"));
    }
    if req.files.len() > MAX_WORKSPACE_FILES {
        return Err(ApiError::bad_request("too many files"));
    }
    let name = req
        .name
        .as_deref()
        .unwrap_or("project")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    let fname = format!("{}.zip", if name.is_empty() { "project" } else { &name });
    let entries: Vec<(String, Vec<u8>)> = req
        .files
        .into_iter()
        .map(|f| (f.path, f.content.into_bytes()))
        .collect();
    let zip_bytes = tokio::task::spawn_blocking(move || build_zip_bytes(&entries))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(ApiError::bad_request)?;

    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/zip")),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("attachment; filename=\"{fname}\""))
                    .unwrap_or_else(|_| HeaderValue::from_static("attachment; filename=\"project.zip\"")),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        zip_bytes,
    )
        .into_response())
}

// ═════════════════════════════ Sandbox Execution ═════════════════════════════

#[derive(Deserialize)]
pub struct ExecReq {
    command: String,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// `POST /studio/v1/workspaces/{id}/exec` — runs a one-shot command in an isolated container.
pub async fn exec_command(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ExecReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let cmd_str = req.command.trim();
    if cmd_str.is_empty() {
        return Err(ApiError::bad_request("command cannot be empty"));
    }
    let Some(bin) = s.workspaces.cfg.runtime.bin() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "sandbox_unavailable",
            "Sandbox runner is not available on this server (install Docker or Podman, or set CMOD_STUDIO_SANDBOX_RUNTIME).",
        ));
    };

    let dir = s.workspaces.workspace_dir(&tenant, &id);
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let abs_dir = dir
        .canonicalize()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let image = match req.image.as_deref() {
        Some(custom) if !custom.trim().is_empty() => validate_image_name(custom).map_err(ApiError::bad_request)?,
        _ => detect_image(&abs_dir, s.workspaces.cfg.default_image.as_deref()),
    };
    let timeout = Duration::from_secs(
        req.timeout_secs
            .unwrap_or(s.workspaces.cfg.timeout_secs)
            .clamp(5, MAX_TIMEOUT_SECS),
    );
    let cname = format!("cmod-ws-exec-{}", random_hex(6));
    let mount = format!("{}:/workspace", abs_dir.display());
    let cfg = &s.workspaces.cfg;

    let mut cmd_args: Vec<String> = vec![
        "run".into(),
        "--rm".into(),
        "--init".into(),
        "--name".into(),
        cname.clone(),
        "--cpus".into(),
        cfg.cpus.clone(),
        "--memory".into(),
        cfg.memory.clone(),
        "--pids-limit".into(),
        cfg.pids_limit.to_string(),
    ];
    // Rootless Podman uses `pasta` by default; passing `--network bridge` fails without root.
    if !(cfg.runtime == SandboxRuntime::Podman && cfg.network == "bridge") {
        cmd_args.push("--network".into());
        cmd_args.push(cfg.network.clone());
    }
    cmd_args.extend([
        "-v".into(),
        mount,
        "-w".into(),
        "/workspace".into(),
        image.clone(),
        "sh".into(),
        "-c".into(),
        cmd_str.to_string(),
    ]);

    let mut child = Command::new(bin)
        .args(&cmd_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "sandbox_error", format!("failed to start {bin}: {e}")))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let read_out = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            let _ = p.read_to_end(&mut buf).await;
        }
        buf
    });
    let read_err = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take() {
            let _ = p.read_to_end(&mut buf).await;
        }
        buf
    });

    let timed_out;
    let exit_code;
    match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            timed_out = false;
            exit_code = status.code().unwrap_or(-1);
        }
        Ok(Err(e)) => {
            return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "sandbox_error", e.to_string()));
        }
        Err(_) => {
            timed_out = true;
            exit_code = -1;
            let _ = child.kill().await;
            let _ = stop_container_by_name(bin, &cname).await;
        }
    }

    let stdout_bytes = read_out.await.unwrap_or_default();
    let stderr_bytes = read_err.await.unwrap_or_default();
    let stdout = truncate_utf8(&String::from_utf8_lossy(&stdout_bytes), MAX_EXEC_OUTPUT_BYTES);
    let stderr = truncate_utf8(&String::from_utf8_lossy(&stderr_bytes), MAX_EXEC_OUTPUT_BYTES);

    Ok(Json(json!({
        "ok": !timed_out && exit_code == 0,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "image": image,
        "stdout": stdout,
        "stderr": stderr,
    })))
}

#[derive(Deserialize)]
pub struct StartServerReq {
    command: String,
    #[serde(default = "default_server_port")]
    port: u16,
    #[serde(default)]
    image: Option<String>,
}

fn default_server_port() -> u16 {
    3000
}

/// `POST /studio/v1/workspaces/{id}/server/start` — starts a dev server in a container and maps
/// its port for live preview proxying.
pub async fn start_server(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<StartServerReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let cmd_str = req.command.trim();
    if cmd_str.is_empty() {
        return Err(ApiError::bad_request("command cannot be empty"));
    }
    if req.port == 0 {
        return Err(ApiError::bad_request("port must be between 1 and 65535"));
    }
    let Some(bin) = s.workspaces.cfg.runtime.bin() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "sandbox_unavailable",
            "Sandbox runner is not available on this server (install Docker or Podman, or set CMOD_STUDIO_SANDBOX_RUNTIME).",
        ));
    };

    s.workspaces.reap_idle().await;

    let key = WorkspaceManager::key(&tenant, &id);
    // Stop existing server for this workspace if any.
    let existing = s.workspaces.servers.lock().ok().and_then(|mut m| m.remove(&key));
    if let Some(old) = existing {
        let _ = stop_container_by_name(bin, &old.container_name).await;
    }

    // Enforce global server limit by evicting the oldest-accessed server if needed.
    let evicted = {
        let Ok(mut map) = s.workspaces.servers.lock() else {
            return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "lock poisoned"));
        };
        if map.len() >= s.workspaces.cfg.max_servers {
            let oldest_key = map
                .iter()
                .min_by_key(|(_, v)| v.last_access.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            oldest_key.and_then(|k| map.remove(&k))
        } else {
            None
        }
    };
    if let Some(ev) = evicted {
        let _ = stop_container_by_name(bin, &ev.container_name).await;
    }

    let dir = s.workspaces.workspace_dir(&tenant, &id);
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let abs_dir = dir
        .canonicalize()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let image = match req.image.as_deref() {
        Some(custom) if !custom.trim().is_empty() => validate_image_name(custom).map_err(ApiError::bad_request)?,
        _ => detect_image(&abs_dir, s.workspaces.cfg.default_image.as_deref()),
    };

    let host_port = pick_free_port()
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "sandbox_error", e))?;
    let cname = format!("cmod-ws-srv-{}", random_hex(6));
    let mount = format!("{}:/workspace", abs_dir.display());
    let port_map = format!("127.0.0.1:{host_port}:{}", req.port);
    let port_env = format!("PORT={}", req.port);
    let cfg = &s.workspaces.cfg;

    let mut srv_args: Vec<String> = vec![
        "run".into(),
        "-d".into(),
        "--rm".into(),
        "--init".into(),
        "--name".into(),
        cname.clone(),
        "--cpus".into(),
        cfg.cpus.clone(),
        "--memory".into(),
        cfg.memory.clone(),
        "--pids-limit".into(),
        cfg.pids_limit.to_string(),
    ];
    if !(cfg.runtime == SandboxRuntime::Podman && cfg.network == "bridge") {
        srv_args.push("--network".into());
        srv_args.push(cfg.network.clone());
    }
    srv_args.extend([
        "-p".into(),
        port_map,
        "-v".into(),
        mount,
        "-w".into(),
        "/workspace".into(),
        "-e".into(),
        port_env,
        "-e".into(),
        "HOST=0.0.0.0".into(),
        "-e".into(),
        "HOSTNAME=0.0.0.0".into(),
        image.clone(),
        "sh".into(),
        "-c".into(),
        cmd_str.to_string(),
    ]);

    let out = Command::new(bin)
        .args(&srv_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "sandbox_error", format!("failed to launch container: {e}")))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "sandbox_error",
            if err.is_empty() { "container failed to start".into() } else { err },
        ));
    }

    // Wait until the server answers HTTP (up to 12s) or exits early.
    let probe_url = format!("http://127.0.0.1:{host_port}/");
    let mut still_running = true;
    let mut ready = false;
    for attempt in 0..40 {
        tokio::time::sleep(Duration::from_millis(300)).await;
        if s.workspaces
            .http
            .get(&probe_url)
            .timeout(Duration::from_millis(350))
            .send()
            .await
            .is_ok()
        {
            ready = true;
            break;
        }
        if attempt % 3 == 1 && !is_container_running(bin, &cname).await {
            still_running = false;
            break;
        }
    }
    if !ready && still_running {
        still_running = is_container_running(bin, &cname).await;
    }
    let logs = container_logs(bin, &cname, 80).await;

    if !still_running {
        return Ok(Json(json!({
            "running": false,
            "image": image,
            "port": req.port,
            "logs": logs,
            "error": "Server process exited immediately. Check logs.",
        })));
    }

    let token = random_hex(16);
    let now = now_secs();
    let srv = RunningServer {
        container_name: cname,
        host_port,
        container_port: req.port,
        image: image.clone(),
        command: cmd_str.to_string(),
        preview_token: token.clone(),
        started_at: now,
        last_access: Arc::new(AtomicU64::new(now)),
    };
    if let Ok(mut map) = s.workspaces.servers.lock() {
        map.insert(key, srv);
    }

    Ok(Json(json!({
        "running": true,
        "image": image,
        "port": req.port,
        "preview_url": format!("/studio/v1/workspaces/{id}/preview/?_cmod_pt={token}"),
        "logs": logs,
    })))
}

/// `POST /studio/v1/workspaces/{id}/server/stop`
pub async fn stop_server(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let key = WorkspaceManager::key(&tenant, &id);
    let removed = s.workspaces.servers.lock().ok().and_then(|mut m| m.remove(&key));
    if let (Some(bin), Some(srv)) = (s.workspaces.cfg.runtime.bin(), removed) {
        let _ = stop_container_by_name(bin, &srv.container_name).await;
        return Ok(Json(json!({ "ok": true, "stopped": true })));
    }
    Ok(Json(json!({ "ok": true, "stopped": false })))
}

/// `GET /studio/v1/workspaces/{id}/server/logs`
pub async fn server_logs(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    check_ws_id(&id)?;
    let key = WorkspaceManager::key(&tenant, &id);
    let Some(srv) = s.workspaces.get_server(&key) else {
        return Ok(Json(json!({ "running": false, "logs": "" })));
    };
    let Some(bin) = s.workspaces.cfg.runtime.bin() else {
        return Ok(Json(json!({ "running": false, "logs": "" })));
    };
    let running = is_container_running(bin, &srv.container_name).await;
    let logs = container_logs(bin, &srv.container_name, 200).await;
    if !running {
        if let Ok(mut map) = s.workspaces.servers.lock() {
            map.remove(&key);
        }
    }
    Ok(Json(json!({
        "running": running,
        "port": srv.container_port,
        "image": srv.image,
        "command": srv.command,
        "started_at": srv.started_at,
        "preview_url": if running { Some(format!("/studio/v1/workspaces/{id}/preview/?_cmod_pt={}", srv.preview_token)) } else { None },
        "logs": logs,
    })))
}

// ═════════════════════════════ Live Preview Reverse Proxy ═════════════════════════════

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
            | "x-frame-options"
    )
}

fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn extract_cookie_param<'a>(headers: &'a HeaderMap, cookie_name: &str) -> Option<&'a str> {
    let raw = headers.get(header::COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            if k.trim() == cookie_name {
                return Some(v.trim());
            }
        }
    }
    None
}

fn strip_preview_token_from_query(query: &str) -> String {
    query
        .split('&')
        .filter(|pair| !pair.starts_with("_cmod_pt="))
        .filter(|pair| !pair.is_empty())
        .collect::<Vec<_>>()
        .join("&")
}

/// `ANY /studio/v1/workspaces/{id}/preview` and `/studio/v1/workspaces/{id}/preview/{*rest}`
pub async fn preview_root(
    State(s): State<Arc<Studio>>,
    AxumPath(id): AxumPath<String>,
    req: Request,
) -> Response {
    proxy_preview(s, id, String::new(), req).await
}

pub async fn preview_path(
    State(s): State<Arc<Studio>>,
    AxumPath((id, rest)): AxumPath<(String, String)>,
    req: Request,
) -> Response {
    proxy_preview(s, id, rest, req).await
}

async fn proxy_preview(s: Arc<Studio>, id: String, rest: String, req: Request) -> Response {
    if let Err(e) = check_ws_id(&id) {
        return e.into_response();
    }
    let query = req.uri().query().unwrap_or("");
    let query_token = extract_query_param(query, "_cmod_pt").map(str::to_string);
    let cookie_name = format!("cmod_ws_pt_{id}");
    let cookie_token = extract_cookie_param(req.headers(), &cookie_name).map(str::to_string);

    // Resolve the running server via authenticated tenant OR via the per-server preview token.
    let (srv, set_cookie) = if let Ok(tenant) = s.tenant(req.headers()) {
        let key = WorkspaceManager::key(&tenant, &id);
        match s.workspaces.get_server(&key) {
            Some(srv) => {
                let matched = query_token.as_deref() == Some(srv.preview_token.as_str());
                (srv, matched)
            }
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    "No dev server is currently running for this workspace.",
                )
                    .into_response();
            }
        }
    } else if let Some(tok) = query_token.as_deref().or(cookie_token.as_deref()) {
        match s.workspaces.find_server_by_workspace_and_token(&id, tok) {
            Some(srv) => (srv, query_token.is_some()),
            None => return (StatusCode::UNAUTHORIZED, "Invalid or expired preview token.").into_response(),
        }
    } else {
        return (StatusCode::UNAUTHORIZED, "Unauthorized preview request.").into_response();
    };

    srv.last_access.store(now_secs(), Ordering::Relaxed);

    let clean_query = strip_preview_token_from_query(query);
    let target_url = if clean_query.is_empty() {
        format!("http://127.0.0.1:{}/{}", srv.host_port, rest.trim_start_matches('/'))
    } else {
        format!(
            "http://127.0.0.1:{}/{}?{}",
            srv.host_port,
            rest.trim_start_matches('/'),
            clean_query
        )
    };

    let mut fwd_headers = HeaderMap::new();
    for (k, v) in req.headers() {
        if !is_hop_by_hop(k) && k != header::AUTHORIZATION && k != header::COOKIE && k.as_str() != "x-api-key" {
            fwd_headers.append(k.clone(), v.clone());
        }
    }

    let method = req.method().clone();
    let body = reqwest::Body::wrap_stream(req.into_body().into_data_stream());
    let upstream = match s
        .workspaces
        .http
        .request(method, &target_url)
        .headers(fwd_headers)
        .body(body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("Dev server on port {} is not reachable yet: {e}", srv.container_port),
            )
                .into_response();
        }
    };

    let mut resp = Response::builder().status(upstream.status());
    if let Some(hdrs) = resp.headers_mut() {
        for (k, v) in upstream.headers() {
            if !is_hop_by_hop(k) {
                hdrs.append(k.clone(), v.clone());
            }
        }
        if set_cookie {
            if let Ok(val) = HeaderValue::from_str(&format!(
                "{cookie_name}={}; Path=/studio/v1/workspaces/{id}/preview; HttpOnly; SameSite=Strict",
                srv.preview_token
            )) {
                hdrs.append(header::SET_COOKIE, val);
            }
        }
    }
    resp.body(Body::from_stream(upstream.bytes_stream()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_blocks_traversal_and_absolute() {
        assert_eq!(normalize_rel_path("src/app/page.tsx").unwrap(), PathBuf::from("src/app/page.tsx"));
        assert_eq!(normalize_rel_path("./cmd/server/main.go").unwrap(), PathBuf::from("cmd/server/main.go"));
        assert!(normalize_rel_path("../secret.txt").is_err());
        assert!(normalize_rel_path("a/../../b").is_err());
        assert!(normalize_rel_path("/etc/passwd").is_err());
        assert!(normalize_rel_path(".git/config").is_err());
        assert!(normalize_rel_path("").is_err());
    }

    #[test]
    fn build_zip_produces_valid_archive() {
        let bytes = build_zip_bytes(&[
            ("go.mod".into(), b"module demo\n\ngo 1.23\n".to_vec()),
            ("cmd/api/main.go".into(), b"package main\nfunc main() {}\n".to_vec()),
        ])
        .unwrap();
        assert!(bytes.starts_with(b"PK\x03\x04"));
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), 2);
        let mut names = Vec::new();
        for i in 0..archive.len() {
            names.push(archive.by_index(i).unwrap().name().to_string());
        }
        names.sort();
        assert_eq!(names, vec!["cmd/api/main.go", "go.mod"]);
    }

    #[test]
    fn detect_image_by_project_files() {
        let tmp = std::env::temp_dir().join(format!("cmod-ws-img-{}", random_hex(6)));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("go.mod"), "module demo\n").unwrap();
        assert_eq!(detect_image(&tmp, None), "docker.io/library/golang:1.23-alpine");
        std::fs::write(tmp.join("package.json"), "{}").unwrap();
        assert_eq!(detect_image(&tmp, None), "docker.io/library/node:22-alpine");
        assert_eq!(detect_image(&tmp, Some("custom:1")), "custom:1");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reap_workspaces_enforces_ttl_and_lru_disk_cap() {
        let root = std::env::temp_dir().join(format!("cmod-ws-reap-{}", random_hex(6)));
        let _ = std::fs::remove_dir_all(&root);
        let t_dir = root.join("tenant1");
        let expired_dir = t_dir.join("old_ws");
        let lru_dir = t_dir.join("mid_ws");
        let fresh_dir = t_dir.join("new_ws");
        for d in [&expired_dir, &lru_dir, &fresh_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        let now = now_secs();
        // old_ws: expired (older than 3600s)
        std::fs::write(expired_dir.join("a.txt"), vec![b'x'; 500]).unwrap();
        std::fs::write(expired_dir.join(ATIME_MARKER), (now.saturating_sub(7200)).to_string()).unwrap();
        // mid_ws: not expired, older than new_ws (600 bytes)
        std::fs::write(lru_dir.join("b.txt"), vec![b'y'; 600]).unwrap();
        std::fs::write(lru_dir.join(ATIME_MARKER), (now.saturating_sub(300)).to_string()).unwrap();
        // new_ws: newest (600 bytes)
        std::fs::write(fresh_dir.join("c.txt"), vec![b'z'; 600]).unwrap();
        std::fs::write(fresh_dir.join(ATIME_MARKER), (now.saturating_sub(10)).to_string()).unwrap();

        let mgr = WorkspaceManager::new(WorkspaceConfig {
            root: root.clone(),
            ttl_secs: 3600,
            max_disk_bytes: 900, // forces mid_ws eviction while keeping new_ws
            ..Default::default()
        });
        let (removed, freed) = mgr.reap_workspaces();
        assert_eq!(removed, 2);
        assert!(freed >= 1100);
        assert!(!expired_dir.exists());
        assert!(!lru_dir.exists());
        assert!(fresh_dir.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn surgical_edits_support_multi_hunk_and_line_ranges() {
        let src = "line 1\nline 2\nline 3\nline 4\nline 5\n";
        // Multi-hunk snippet edit
        let (out, reps, added, removed) = apply_workspace_edits(
            src,
            &[
                EditOp {
                    old_text: Some("line 2".into()),
                    new_text: "line TWO".into(),
                    replace_all: false,
                    start_line: None,
                    end_line: None,
                },
                EditOp {
                    old_text: Some("line 4".into()),
                    new_text: "line 4a\nline 4b".into(),
                    replace_all: false,
                    start_line: None,
                    end_line: None,
                },
            ],
        )
        .unwrap();
        assert_eq!(reps, 2);
        assert_eq!(added, 3);
        assert_eq!(removed, 2);
        assert_eq!(out, "line 1\nline TWO\nline 3\nline 4a\nline 4b\nline 5\n");

        // Line-range edit (1-based inclusive)
        let (out2, reps2, added2, removed2) = apply_workspace_edits(
            src,
            &[EditOp {
                old_text: None,
                new_text: "REPLACED 2..4".into(),
                replace_all: false,
                start_line: Some(2),
                end_line: Some(4),
            }],
        )
        .unwrap();
        assert_eq!(reps2, 1);
        assert_eq!(added2, 1);
        assert_eq!(removed2, 3);
        assert_eq!(out2, "line 1\nREPLACED 2..4\nline 5\n");

        // Numbered slice read
        let (sliced, total, s_ln, e_ln) = slice_file_lines(src, Some(2), Some(4), true);
        assert_eq!((total, s_ln, e_ln), (5, 2, 4));
        assert_eq!(sliced, "2: line 2\n3: line 3\n4: line 4");
    }
}
