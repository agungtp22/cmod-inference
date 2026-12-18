//! SQLite store for chat threads and UI preferences.
//!
//! A thread is stored as the UI's own JSON document (`data`), plus a few columns pulled out of it
//! for listing and full-text search. Every row carries a tenant id (see `cmod_auth::resolve_tenant_id`),
//! so each API key only ever sees its own chats.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use serde_json::Value;

const SCHEMA_VERSION: i64 = 12;
/// Upper bound on the text indexed per thread, so one huge paste can't bloat the FTS index.
const MAX_INDEXED_CHARS: usize = 200_000;
/// Markers around matched terms in search snippets; the UI turns them into <mark>.
pub const MARK_START: char = '\u{1}';
pub const MARK_END: char = '\u{2}';

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ThreadMeta {
    pub id: String,
    pub title: String,
    pub pinned: bool,
    pub updated: i64,
    pub messages: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct UserRow {
    pub username: String,
    pub display: String,
    pub role: String,
    pub blocked: bool,
    pub auth_source: String,
    pub created: i64,
    pub last_login: i64,
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct KeyRow {
    pub id: i64,
    pub name: String,
    /// The first characters of the key, to tell keys apart.
    pub prefix: String,
    pub created: i64,
    pub last_used: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct McpServerRow {
    pub id: String,
    pub name: String,
    pub transport: String,
    pub url: String,
    pub headers_json: String,
    pub command: String,
    pub args_json: String,
    pub env_json: String,
    pub enabled: bool,
    pub updated: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct McpRolePolicyRow {
    pub role: String,
    pub target: String,
    pub allowed: bool,
    pub updated: i64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct McpUserOverrideRow {
    pub username: String,
    pub target: String,
    pub allowed: bool,
    pub updated: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct KbDocRow {
    pub id: String,
    pub tenant: String,
    pub owner: String,
    pub name: String,
    pub kind: String,
    pub shared: bool,
    pub units: i64,
    pub chars: i64,
    pub chunk_count: i64,
    pub ocr_pages: i64,
    pub created: i64,
    pub summary: String,
    pub table_info: String,
    pub category: String,
}

#[derive(Debug, Clone)]
pub struct KbChunkInput {
    pub page_label: String,
    pub content: String,
    pub embedding: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct KbTariffInput {
    pub hospital: String,
    pub section: String,
    pub code: String,
    pub item_name: String,
    pub class_name: String,
    pub price: i64,
    pub page_label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct KbSearchHit {
    pub doc_id: String,
    pub doc_name: String,
    pub page_label: String,
    pub chunk_idx: i64,
    pub content: String,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct UsageEventInput {
    pub ts: i64,
    pub tenant: String,
    pub username: String,
    pub via: String,
    pub key_name: String,
    pub endpoint: String,
    pub model: String,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub duration_ms: i64,
    pub ttft_ms: i64,
    pub status: i64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct UsageTotals {
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub uncached_input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_hit_rate: f64,
    pub avg_tps: f64,
    pub avg_ttft_ms: f64,
    pub avg_duration_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageBucket {
    pub label: String,
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub uncached_input_tokens: i64,
    pub output_tokens: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageSourceRow {
    pub via: String,
    pub key_name: String,
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_rate: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageModelRow {
    pub model: String,
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_hit_rate: f64,
    pub avg_tps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageEventRow {
    pub id: i64,
    pub ts: i64,
    pub via: String,
    pub key_name: String,
    pub endpoint: String,
    pub model: String,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub duration_ms: i64,
    pub ttft_ms: i64,
    pub status: i64,
    pub tps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageAnalytics {
    pub totals: UsageTotals,
    pub series: Vec<UsageBucket>,
    pub by_source: Vec<UsageSourceRow>,
    pub by_model: Vec<UsageModelRow>,
    pub recent: Vec<UsageEventRow>,
}

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            create_private_dir(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        Self::init(conn)
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version > SCHEMA_VERSION {
            bail!("studio.db schema v{version} is newer than this build supports (v{SCHEMA_VERSION})");
        }
        if version < 1 {
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE threads(
                     pk        INTEGER PRIMARY KEY,
                     tenant    TEXT    NOT NULL,
                     id        TEXT    NOT NULL,
                     title     TEXT    NOT NULL,
                     pinned    INTEGER NOT NULL DEFAULT 0,
                     updated   INTEGER NOT NULL,
                     msg_count INTEGER NOT NULL DEFAULT 0,
                     data      TEXT    NOT NULL,
                     UNIQUE(tenant, id)
                 );
                 CREATE INDEX threads_by_tenant ON threads(tenant, updated DESC);
                 CREATE VIRTUAL TABLE threads_fts USING fts5(
                     title, body, tokenize = 'unicode61 remove_diacritics 2'
                 );
                 CREATE TABLE prefs(
                     tenant  TEXT PRIMARY KEY,
                     data    TEXT    NOT NULL,
                     updated INTEGER NOT NULL
                 );
                 PRAGMA user_version = 1;
                 COMMIT;",
            )?;
        }
        if version < 2 {
            // Studio sign-in sessions (src/login.rs); only a hash of each token is stored.
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS sessions(
                     token_hash TEXT PRIMARY KEY,
                     username   TEXT    NOT NULL,
                     display    TEXT    NOT NULL,
                     expires    INTEGER NOT NULL
                 );
                 PRAGMA user_version = 2;
                 COMMIT;",
            )?;
        }
        if version < 3 {
            // Directory accounts that have signed in to studio, with their studio role.
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS users(
                     username   TEXT PRIMARY KEY,
                     display    TEXT    NOT NULL,
                     role       TEXT    NOT NULL DEFAULT 'user',
                     blocked    INTEGER NOT NULL DEFAULT 0,
                     created    INTEGER NOT NULL,
                     last_login INTEGER NOT NULL
                 );
                 PRAGMA user_version = 3;
                 COMMIT;",
            )?;
        }
        if version < 4 {
            // Personal API keys for IDEs and other clients (src/login.rs); only a hash is kept.
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS api_keys(
                     id        INTEGER PRIMARY KEY,
                     username  TEXT    NOT NULL,
                     name      TEXT    NOT NULL,
                     key_hash  TEXT    NOT NULL UNIQUE,
                     prefix    TEXT    NOT NULL,
                     created   INTEGER NOT NULL,
                     last_used INTEGER NOT NULL DEFAULT 0
                 );
                 CREATE INDEX IF NOT EXISTS api_keys_by_user ON api_keys(username);
                 PRAGMA user_version = 4;
                 COMMIT;",
            )?;
        }
        if version < 5 {
            // Per-account inference token & latency usage events (Studio web + personal API keys).
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS usage_events(
                     id            INTEGER PRIMARY KEY,
                     ts            INTEGER NOT NULL,
                     tenant        TEXT    NOT NULL,
                     username      TEXT    NOT NULL DEFAULT '',
                     via           TEXT    NOT NULL DEFAULT 'studio',
                     key_name      TEXT    NOT NULL DEFAULT '',
                     endpoint      TEXT    NOT NULL DEFAULT '',
                     model         TEXT    NOT NULL DEFAULT '',
                     input_tokens  INTEGER NOT NULL DEFAULT 0,
                     cached_tokens INTEGER NOT NULL DEFAULT 0,
                     output_tokens INTEGER NOT NULL DEFAULT 0,
                     duration_ms   INTEGER NOT NULL DEFAULT 0,
                     ttft_ms       INTEGER NOT NULL DEFAULT 0,
                     status        INTEGER NOT NULL DEFAULT 200
                 );
                 CREATE INDEX IF NOT EXISTS usage_by_tenant_ts ON usage_events(tenant, ts DESC);
                 PRAGMA user_version = 5;
                 COMMIT;",
            )?;
        }
        if version < 6 {
            // Local (non-LDAP) accounts managed by Studio admins.
            conn.execute_batch(
                "BEGIN;
                 ALTER TABLE users ADD COLUMN auth_source TEXT NOT NULL DEFAULT 'ldap';
                 ALTER TABLE users ADD COLUMN password_hash TEXT NOT NULL DEFAULT '';
                 PRAGMA user_version = 6;
                 COMMIT;",
            )?;
        }
        if version < 7 {
            // MCP access privileges: per-role matrix + per-user overrides.
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS mcp_role_policies(
                     role    TEXT    NOT NULL,
                     target  TEXT    NOT NULL,
                     allowed INTEGER NOT NULL DEFAULT 1,
                     updated INTEGER NOT NULL,
                     PRIMARY KEY (role, target)
                 );
                 CREATE TABLE IF NOT EXISTS mcp_user_overrides(
                     username TEXT    NOT NULL,
                     target   TEXT    NOT NULL,
                     allowed  INTEGER NOT NULL,
                     updated  INTEGER NOT NULL,
                     PRIMARY KEY (username, target)
                 );
                 PRAGMA user_version = 7;
                 COMMIT;",
            )?;
        }
        if version < 8 {
            // Admin-managed MCP servers stored in SQLite (can add/edit/configure credentials from Studio UI).
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS mcp_servers(
                     id           TEXT    PRIMARY KEY,
                     name         TEXT    NOT NULL,
                     transport    TEXT    NOT NULL DEFAULT 'http',
                     url          TEXT    NOT NULL DEFAULT '',
                     headers_json TEXT    NOT NULL DEFAULT '{}',
                     command      TEXT    NOT NULL DEFAULT '',
                     args_json    TEXT    NOT NULL DEFAULT '[]',
                     env_json     TEXT    NOT NULL DEFAULT '{}',
                     enabled      INTEGER NOT NULL DEFAULT 1,
                     updated      INTEGER NOT NULL
                 );
                 PRAGMA user_version = 8;
                 COMMIT;",
            )?;
        }
        if version < 9 {
            // Per-user & shared Knowledge Base documents, chunks (with optional embedding BLOB for Phase 2), and FTS5 index.
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS kb_docs(
                     id          TEXT    PRIMARY KEY,
                     tenant      TEXT    NOT NULL,
                     owner       TEXT    NOT NULL DEFAULT '',
                     name        TEXT    NOT NULL,
                     kind        TEXT    NOT NULL DEFAULT 'text',
                     shared      INTEGER NOT NULL DEFAULT 0,
                     units       INTEGER NOT NULL DEFAULT 0,
                     chars       INTEGER NOT NULL DEFAULT 0,
                     chunk_count INTEGER NOT NULL DEFAULT 0,
                     ocr_pages   INTEGER NOT NULL DEFAULT 0,
                     created     INTEGER NOT NULL
                 );
                 CREATE INDEX IF NOT EXISTS kb_docs_by_tenant ON kb_docs(tenant, created DESC);
                 CREATE INDEX IF NOT EXISTS kb_docs_shared ON kb_docs(shared, created DESC);
                 CREATE TABLE IF NOT EXISTS kb_chunks(
                     pk         INTEGER PRIMARY KEY,
                     doc_id     TEXT    NOT NULL REFERENCES kb_docs(id) ON DELETE CASCADE,
                     chunk_idx  INTEGER NOT NULL,
                     page_label TEXT    NOT NULL DEFAULT '',
                     content    TEXT    NOT NULL,
                     embedding  BLOB
                 );
                 CREATE INDEX IF NOT EXISTS kb_chunks_by_doc ON kb_chunks(doc_id, chunk_idx);
                 CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
                     doc_name, page_label, content, tokenize = 'unicode61 remove_diacritics 2'
                 );
                 PRAGMA user_version = 9;
                 COMMIT;",
            )?;
        }
        if version < 10 {
            conn.execute_batch(
                "BEGIN;
                 ALTER TABLE kb_docs ADD COLUMN summary TEXT NOT NULL DEFAULT '';
                 ALTER TABLE kb_docs ADD COLUMN table_info TEXT NOT NULL DEFAULT '';
                 PRAGMA user_version = 10;
                 COMMIT;",
            )?;
        }
        if version < 11 {
            conn.execute_batch(
                "BEGIN;
                 ALTER TABLE kb_docs ADD COLUMN category TEXT NOT NULL DEFAULT '';
                 PRAGMA user_version = 11;
                 COMMIT;",
            )?;
        }
        if version < 12 {
            conn.execute_batch(
                "BEGIN;
                 CREATE TABLE IF NOT EXISTS kb_tariffs(
                     id         INTEGER PRIMARY KEY,
                     doc_id     TEXT    NOT NULL REFERENCES kb_docs(id) ON DELETE CASCADE,
                     tenant     TEXT    NOT NULL,
                     shared     INTEGER NOT NULL DEFAULT 0,
                     hospital   TEXT    NOT NULL,
                     section    TEXT    NOT NULL DEFAULT '',
                     code       TEXT    NOT NULL DEFAULT '',
                     item_name  TEXT    NOT NULL,
                     class_name TEXT    NOT NULL DEFAULT '',
                     price      INTEGER NOT NULL,
                     page_label TEXT    NOT NULL DEFAULT ''
                 );
                 CREATE INDEX IF NOT EXISTS kb_tariffs_doc ON kb_tariffs(doc_id);
                 CREATE INDEX IF NOT EXISTS kb_tariffs_item ON kb_tariffs(item_name COLLATE NOCASE);
                 CREATE INDEX IF NOT EXISTS kb_tariffs_hosp ON kb_tariffs(hospital COLLATE NOCASE);
                 CREATE INDEX IF NOT EXISTS kb_tariffs_price ON kb_tariffs(price);
                 PRAGMA user_version = 12;
                 COMMIT;",
            )?;
        }
        Ok(Self { conn: Mutex::new(conn) })
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        // A panic while holding the lock leaves SQLite itself consistent; keep serving.
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Record a sign-in. Creates the user on first sign-in; `force_admin` (configured admins)
    /// always ends up as role admin. Returns `(role, blocked)`.
    pub fn user_login(&self, username: &str, display: &str, force_admin: bool, now: i64) -> Result<(String, bool)> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO users(username, display, role, blocked, created, last_login) VALUES (?1, ?2, 'user', 0, ?3, ?3)
             ON CONFLICT(username) DO UPDATE SET display = excluded.display, last_login = excluded.last_login",
            params![username, display, now],
        )?;
        if force_admin {
            conn.execute("UPDATE users SET role = 'admin' WHERE username = ?1", [username])?;
        }
        Ok(conn.query_row("SELECT role, blocked FROM users WHERE username = ?1", [username], |r| {
            Ok((r.get(0)?, r.get::<_, i64>(1)? != 0))
        })?)
    }

    pub fn users(&self, since_ts: i64) -> Result<Vec<UserRow>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT
                u.username, u.display, u.role, u.blocked, u.auth_source, u.created, u.last_login,
                COALESCE(e.reqs, 0), COALESCE(e.inp, 0), COALESCE(e.cac, 0), COALESCE(e.outp, 0)
             FROM users u
             LEFT JOIN (
                SELECT username,
                       COUNT(*) AS reqs,
                       COALESCE(SUM(input_tokens), 0) AS inp,
                       COALESCE(SUM(cached_tokens), 0) AS cac,
                       COALESCE(SUM(output_tokens), 0) AS outp
                FROM usage_events
                WHERE username != '' AND ts >= ?1
                GROUP BY username
             ) e ON e.username = u.username
             ORDER BY u.last_login DESC, u.created DESC",
        )?;
        let rows = st.query_map([since_ts], |r| {
            let inp: i64 = r.get(8)?;
            let outp: i64 = r.get(10)?;
            Ok(UserRow {
                username: r.get(0)?,
                display: r.get(1)?,
                role: r.get(2)?,
                blocked: r.get::<_, i64>(3)? != 0,
                auth_source: r.get(4)?,
                created: r.get(5)?,
                last_login: r.get(6)?,
                requests: r.get(7)?,
                input_tokens: inp,
                cached_tokens: r.get(9)?,
                output_tokens: outp,
                total_tokens: inp + outp,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Create a local (non-LDAP) account with a PBKDF2 password hash.
    /// Returns Ok(false) if `username` already exists.
    pub fn user_create_local(
        &self,
        username: &str,
        display: &str,
        role: &str,
        password_hash: &str,
        now: i64,
    ) -> Result<bool> {
        let conn = self.conn();
        let exists: Option<i64> = conn
            .query_row("SELECT 1 FROM users WHERE username = ?1", [username], |r| r.get(0))
            .optional()?;
        if exists.is_some() {
            return Ok(false);
        }
        conn.execute(
            "INSERT INTO users(username, display, role, blocked, auth_source, password_hash, created, last_login)
             VALUES (?1, ?2, ?3, 0, 'local', ?4, ?5, 0)",
            params![username, display, role, password_hash, now],
        )?;
        Ok(true)
    }

    /// Look up a local (non-LDAP) account's credentials: `(display, role, password_hash, blocked)`.
    pub fn user_local_auth(&self, username: &str) -> Result<Option<(String, String, String, bool)>> {
        let conn = self.conn();
        Ok(conn
            .query_row(
                "SELECT display, role, password_hash, blocked FROM users
                 WHERE username = ?1 AND auth_source = 'local' AND password_hash != ''",
                [username],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, i64>(3)? != 0)),
            )
            .optional()?)
    }

    /// Reset password for a local (non-LDAP) user and revoke existing sessions.
    /// Returns Ok(false) if user does not exist or is not a local user.
    pub fn user_set_password(&self, username: &str, password_hash: &str) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let n = tx.execute(
            "UPDATE users SET password_hash = ?2 WHERE username = ?1 AND auth_source = 'local'",
            params![username, password_hash],
        )?;
        if n > 0 {
            tx.execute("DELETE FROM sessions WHERE username = ?1", [username])?;
        }
        tx.commit()?;
        Ok(n > 0)
    }

    /// Delete a local (non-LDAP) user along with their sessions and personal API keys.
    /// Returns Ok(false) if user does not exist or is not a local user.
    pub fn user_delete_local(&self, username: &str) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let n = tx.execute(
            "DELETE FROM users WHERE username = ?1 AND auth_source = 'local'",
            [username],
        )?;
        if n > 0 {
            tx.execute("DELETE FROM sessions WHERE username = ?1", [username])?;
            tx.execute("DELETE FROM api_keys WHERE username = ?1", [username])?;
            tx.execute("DELETE FROM mcp_user_overrides WHERE username = ?1", [username])?;
        }
        tx.commit()?;
        Ok(n > 0)
    }

    /// Change role and/or blocked; blocking also ends the user's sessions. False if no such user.
    pub fn user_update(&self, username: &str, role: Option<&str>, blocked: Option<bool>) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let mut n = 0;
        if let Some(r) = role {
            n += tx.execute("UPDATE users SET role = ?2 WHERE username = ?1", params![username, r])?;
        }
        if let Some(b) = blocked {
            n += tx.execute("UPDATE users SET blocked = ?2 WHERE username = ?1", params![username, b as i64])?;
            if b {
                tx.execute("DELETE FROM sessions WHERE username = ?1", [username])?;
            }
        }
        if role.is_none() && blocked.is_none() {
            n = tx.query_row("SELECT COUNT(*) FROM users WHERE username = ?1", [username], |r| r.get::<_, i64>(0))? as usize;
        }
        tx.commit()?;
        Ok(n > 0)
    }

    pub fn mcp_role_policies(&self) -> Result<Vec<McpRolePolicyRow>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT role, target, allowed, updated FROM mcp_role_policies ORDER BY role, target",
        )?;
        let rows = st.query_map([], |r| {
            Ok(McpRolePolicyRow {
                role: r.get(0)?,
                target: r.get(1)?,
                allowed: r.get::<_, i64>(2)? != 0,
                updated: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn mcp_role_policy_get(&self, role: &str, target: &str) -> Result<Option<bool>> {
        let conn = self.conn();
        Ok(conn
            .query_row(
                "SELECT allowed FROM mcp_role_policies WHERE role = ?1 AND target = ?2",
                params![role, target],
                |r| Ok(r.get::<_, i64>(0)? != 0),
            )
            .optional()?)
    }

    pub fn mcp_role_policy_set(&self, role: &str, target: &str, allowed: bool, now: i64) -> Result<()> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO mcp_role_policies(role, target, allowed, updated) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(role, target) DO UPDATE SET allowed = excluded.allowed, updated = excluded.updated",
            params![role, target, allowed as i64, now],
        )?;
        Ok(())
    }

    pub fn mcp_user_overrides(&self) -> Result<Vec<McpUserOverrideRow>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT username, target, allowed, updated FROM mcp_user_overrides ORDER BY username, target",
        )?;
        let rows = st.query_map([], |r| {
            Ok(McpUserOverrideRow {
                username: r.get(0)?,
                target: r.get(1)?,
                allowed: r.get::<_, i64>(2)? != 0,
                updated: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn mcp_user_override_get(&self, username: &str, target: &str) -> Result<Option<bool>> {
        let conn = self.conn();
        Ok(conn
            .query_row(
                "SELECT allowed FROM mcp_user_overrides WHERE username = ?1 AND target = ?2",
                params![username, target],
                |r| Ok(r.get::<_, i64>(0)? != 0),
            )
            .optional()?)
    }

    pub fn mcp_user_override_set(&self, username: &str, target: &str, allowed: Option<bool>, now: i64) -> Result<()> {
        let conn = self.conn();
        match allowed {
            Some(a) => {
                conn.execute(
                    "INSERT INTO mcp_user_overrides(username, target, allowed, updated) VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(username, target) DO UPDATE SET allowed = excluded.allowed, updated = excluded.updated",
                    params![username, target, a as i64, now],
                )?;
            }
            None => {
                conn.execute(
                    "DELETE FROM mcp_user_overrides WHERE username = ?1 AND target = ?2",
                    params![username, target],
                )?;
            }
        }
        Ok(())
    }

    pub fn mcp_servers(&self) -> Result<Vec<McpServerRow>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT id, name, transport, url, headers_json, command, args_json, env_json, enabled, updated
             FROM mcp_servers ORDER BY name ASC, id ASC",
        )?;
        let rows = st.query_map([], |r| {
            Ok(McpServerRow {
                id: r.get(0)?,
                name: r.get(1)?,
                transport: r.get(2)?,
                url: r.get(3)?,
                headers_json: r.get(4)?,
                command: r.get(5)?,
                args_json: r.get(6)?,
                env_json: r.get(7)?,
                enabled: r.get::<_, i64>(8)? != 0,
                updated: r.get(9)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn mcp_server_upsert(&self, row: &McpServerRow) -> Result<()> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO mcp_servers(id, name, transport, url, headers_json, command, args_json, env_json, enabled, updated)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
                 name = excluded.name,
                 transport = excluded.transport,
                 url = excluded.url,
                 headers_json = excluded.headers_json,
                 command = excluded.command,
                 args_json = excluded.args_json,
                 env_json = excluded.env_json,
                 enabled = excluded.enabled,
                 updated = excluded.updated",
            params![
                row.id,
                row.name,
                row.transport,
                row.url,
                row.headers_json,
                row.command,
                row.args_json,
                row.env_json,
                row.enabled as i64,
                row.updated,
            ],
        )?;
        Ok(())
    }

    pub fn mcp_server_delete(&self, id: &str) -> Result<bool> {
        let conn = self.conn();
        let n = conn.execute("DELETE FROM mcp_servers WHERE id = ?1", [id])?;
        Ok(n > 0)
    }

    /// Store a new personal key. Fails when the user already has `max` keys.
    pub fn key_create(&self, username: &str, name: &str, key_hash: &str, prefix: &str, now: i64, max: i64) -> Result<i64> {
        let conn = self.conn();
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM api_keys WHERE username = ?1", [username], |r| r.get(0))?;
        if n >= max {
            bail!("you already have {max} API keys; revoke one first");
        }
        conn.execute(
            "INSERT INTO api_keys(username, name, key_hash, prefix, created) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![username, name, key_hash, prefix, now],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn keys(&self, username: &str) -> Result<Vec<KeyRow>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT id, name, prefix, created, last_used FROM api_keys WHERE username = ?1 ORDER BY created DESC",
        )?;
        let rows = st.query_map([username], |r| {
            Ok(KeyRow { id: r.get(0)?, name: r.get(1)?, prefix: r.get(2)?, created: r.get(3)?, last_used: r.get(4)? })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn key_delete(&self, username: &str, id: i64) -> Result<bool> {
        Ok(self.conn().execute("DELETE FROM api_keys WHERE username = ?1 AND id = ?2", params![username, id])? > 0)
    }

    /// The owner `(username, display, role, key_name)` of a personal key, unless they are blocked.
    /// Marks the key used (at most once a minute).
    pub fn key_owner(&self, key_hash: &str, now: i64) -> Result<Option<(String, String, String, String)>> {
        let conn = self.conn();
        let row: Option<(i64, String, String, String, String)> = conn
            .query_row(
                "SELECT k.id, k.username, COALESCE(u.display, k.username), COALESCE(u.role, 'user'), k.name FROM api_keys k
                 LEFT JOIN users u ON u.username = k.username
                 WHERE k.key_hash = ?1 AND COALESCE(u.blocked, 0) = 0",
                [key_hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((id, name, display, role, key_name)) = row else { return Ok(None) };
        conn.execute("UPDATE api_keys SET last_used = ?2 WHERE id = ?1 AND last_used < ?2 - 60", params![id, now])?;
        Ok(Some((name, display, role, key_name)))
    }

    pub fn session_put(&self, token_hash: &str, username: &str, display: &str, expires: i64) -> Result<()> {
        let conn = self.conn();
        // Drop expired sessions on the way: there are few, and sign-ins are rare.
        conn.execute("DELETE FROM sessions WHERE expires <= strftime('%s','now')", [])?;
        conn.execute(
            "INSERT OR REPLACE INTO sessions(token_hash, username, display, expires) VALUES (?1, ?2, ?3, ?4)",
            params![token_hash, username, display, expires],
        )?;
        Ok(())
    }

    /// `(username, display, expires, role)` of a session whose user is not blocked. A session
    /// without a users row (made before roles existed) counts as role user.
    pub fn session_get(&self, token_hash: &str) -> Result<Option<(String, String, i64, String)>> {
        Ok(self
            .conn()
            .query_row(
                "SELECT s.username, s.display, s.expires, COALESCE(u.role, 'user') FROM sessions s
                 LEFT JOIN users u ON u.username = s.username
                 WHERE s.token_hash = ?1 AND COALESCE(u.blocked, 0) = 0",
                [token_hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?)
    }

    pub fn session_delete(&self, token_hash: &str) -> Result<()> {
        self.conn().execute("DELETE FROM sessions WHERE token_hash = ?1", [token_hash])?;
        Ok(())
    }

    pub fn list(&self, tenant: &str) -> Result<Vec<ThreadMeta>> {
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT id, title, pinned, updated, msg_count FROM threads
             WHERE tenant = ?1 ORDER BY pinned DESC, updated DESC",
        )?;
        let rows = st.query_map([tenant], |r| {
            Ok(ThreadMeta {
                id: r.get(0)?,
                title: r.get(1)?,
                pinned: r.get::<_, i64>(2)? != 0,
                updated: r.get(3)?,
                messages: r.get(4)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The stored thread document, as the raw JSON text the UI sent.
    pub fn get(&self, tenant: &str, id: &str) -> Result<Option<String>> {
        Ok(self
            .conn()
            .query_row("SELECT data FROM threads WHERE tenant = ?1 AND id = ?2", [tenant, id], |r| r.get(0))
            .optional()?)
    }

    /// Insert or replace one thread. `thread` must already have passed [`validate_thread`].
    pub fn put(&self, tenant: &str, thread: &Value) -> Result<()> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        upsert(&tx, tenant, thread, false)?;
        tx.commit()?;
        Ok(())
    }

    /// Bulk insert for migrating browser-stored chats. A thread that already exists is only
    /// replaced when the incoming copy is newer. Returns how many rows were written.
    pub fn import(&self, tenant: &str, threads: &[Value]) -> Result<usize> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let mut n = 0;
        for t in threads {
            if upsert(&tx, tenant, t, true)? {
                n += 1;
            }
        }
        tx.commit()?;
        Ok(n)
    }

    /// Change title and/or pinned without resending the messages. Returns false if not found.
    pub fn patch(&self, tenant: &str, id: &str, title: Option<&str>, pinned: Option<bool>) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let found: Option<(i64, String)> = tx
            .query_row("SELECT pk, data FROM threads WHERE tenant = ?1 AND id = ?2", [tenant, id], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        let Some((pk, data)) = found else { return Ok(false) };
        let mut doc: Value = serde_json::from_str(&data).context("stored thread is not valid JSON")?;
        if let Some(t) = title {
            doc["title"] = Value::from(t);
        }
        if let Some(p) = pinned {
            doc["pinned"] = Value::from(p);
        }
        tx.execute(
            "UPDATE threads SET title = ?2, pinned = ?3, data = ?4 WHERE pk = ?1",
            params![pk, str_field(&doc, "title"), doc["pinned"].as_bool().unwrap_or(false) as i64, doc.to_string()],
        )?;
        index(&tx, pk, &doc)?;
        tx.commit()?;
        Ok(true)
    }

    pub fn delete(&self, tenant: &str, id: &str) -> Result<bool> {
        let conn = self.conn();
        conn.execute(
            "DELETE FROM threads_fts WHERE rowid IN (SELECT pk FROM threads WHERE tenant = ?1 AND id = ?2)",
            [tenant, id],
        )?;
        Ok(conn.execute("DELETE FROM threads WHERE tenant = ?1 AND id = ?2", [tenant, id])? > 0)
    }

    pub fn delete_all(&self, tenant: &str) -> Result<usize> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM threads_fts WHERE rowid IN (SELECT pk FROM threads WHERE tenant = ?1)", [tenant])?;
        let n = tx.execute("DELETE FROM threads WHERE tenant = ?1", [tenant])?;
        tx.commit()?;
        Ok(n)
    }

    /// Full-text search over titles and message text. Each word is matched as a prefix.
    pub fn search(&self, tenant: &str, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let Some(q) = fts_query(query) else { return Ok(Vec::new()) };
        let conn = self.conn();
        let mut st = conn.prepare_cached(
            "SELECT t.id, t.title, snippet(threads_fts, 1, ?3, ?4, '…', 12)
             FROM threads_fts JOIN threads t ON t.pk = threads_fts.rowid
             WHERE threads_fts MATCH ?2 AND t.tenant = ?1
             ORDER BY bm25(threads_fts, 4.0, 1.0) LIMIT ?5",
        )?;
        let rows = st.query_map(
            params![tenant, q, MARK_START.to_string(), MARK_END.to_string(), limit as i64],
            |r| Ok(SearchHit { id: r.get(0)?, title: r.get(1)?, snippet: r.get(2)? }),
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn get_prefs(&self, tenant: &str) -> Result<Option<String>> {
        Ok(self
            .conn()
            .query_row("SELECT data FROM prefs WHERE tenant = ?1", [tenant], |r| r.get(0))
            .optional()?)
    }

    pub fn put_prefs(&self, tenant: &str, prefs: &Value) -> Result<()> {
        self.conn().execute(
            "INSERT INTO prefs(tenant, data, updated) VALUES(?1, ?2, ?3)
             ON CONFLICT(tenant) DO UPDATE SET data = excluded.data, updated = excluded.updated",
            params![tenant, prefs.to_string(), now_ms()],
        )?;
        Ok(())
    }

    pub fn usage_record(&self, ev: &UsageEventInput) -> Result<()> {
        let cached = ev.cached_tokens.max(0).min(ev.input_tokens.max(0));
        self.conn().execute(
            "INSERT INTO usage_events(
                ts, tenant, username, via, key_name, endpoint, model,
                input_tokens, cached_tokens, output_tokens, duration_ms, ttft_ms, status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                ev.ts,
                ev.tenant,
                ev.username,
                ev.via,
                ev.key_name,
                ev.endpoint,
                ev.model,
                ev.input_tokens.max(0),
                cached,
                ev.output_tokens.max(0),
                ev.duration_ms.max(0),
                ev.ttft_ms.max(0),
                ev.status,
            ],
        )?;
        Ok(())
    }

    /// Per-account usage analytics for `tenant` starting at `since_ts` (0 = all time).
    /// `tz_offset_min` is minutes east of UTC (e.g. +420 for WIB) for grouping hourly/daily buckets;
    /// `hourly = true` groups by hour (`YYYY-MM-DD HH:00`), else by day (`YYYY-MM-DD`).
    pub fn usage_analytics(
        &self,
        tenant: &str,
        since_ts: i64,
        tz_offset_min: i64,
        hourly: bool,
        recent_limit: usize,
        recent_offset: usize,
    ) -> Result<UsageAnalytics> {
        let conn = self.conn();
        let tz_sec = tz_offset_min.clamp(-720, 840) * 60;

        let (requests, input_tokens, cached_tokens, output_tokens, sum_ttft, n_ttft, sum_dur, sum_dec_ms, sum_dec_tok): (
            i64, i64, i64, i64, i64, i64, i64, i64, i64,
        ) = conn.query_row(
            "SELECT
                COUNT(*),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(cached_tokens), 0),
                COALESCE(SUM(output_tokens), 0),
                COALESCE(SUM(CASE WHEN ttft_ms > 0 THEN ttft_ms ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN ttft_ms > 0 THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(duration_ms), 0),
                COALESCE(SUM(CASE WHEN output_tokens > 0 AND duration_ms > ttft_ms THEN duration_ms - ttft_ms
                                  WHEN output_tokens > 0 AND duration_ms > 0 THEN duration_ms ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN output_tokens > 0 AND duration_ms > 0 THEN output_tokens ELSE 0 END), 0)
             FROM usage_events
             WHERE tenant = ?1 AND ts >= ?2",
            params![tenant, since_ts],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?, r.get(8)?)),
        )?;

        let uncached = (input_tokens - cached_tokens).max(0);
        let cache_hit_rate = if input_tokens > 0 { cached_tokens as f64 / input_tokens as f64 } else { 0.0 };
        let avg_tps = if sum_dec_ms > 0 { (sum_dec_tok as f64) * 1000.0 / (sum_dec_ms as f64) } else { 0.0 };
        let avg_ttft_ms = if n_ttft > 0 { sum_ttft as f64 / n_ttft as f64 } else { 0.0 };
        let avg_duration_ms = if requests > 0 { sum_dur as f64 / requests as f64 } else { 0.0 };

        let totals = UsageTotals {
            requests,
            input_tokens,
            cached_tokens,
            uncached_input_tokens: uncached,
            output_tokens,
            total_tokens: input_tokens + output_tokens,
            cache_hit_rate,
            avg_tps,
            avg_ttft_ms,
            avg_duration_ms,
        };

        let fmt = if hourly { "%Y-%m-%d %H:00" } else { "%Y-%m-%d" };
        let mut st_series = conn.prepare_cached(
            "SELECT
                strftime(?3, ts + ?4, 'unixepoch') AS bucket,
                COUNT(*),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(cached_tokens), 0),
                COALESCE(SUM(output_tokens), 0)
             FROM usage_events
             WHERE tenant = ?1 AND ts >= ?2
             GROUP BY bucket
             ORDER BY bucket ASC",
        )?;
        let series = st_series
            .query_map(params![tenant, since_ts, fmt, tz_sec], |r| {
                let inp: i64 = r.get(2)?;
                let cac: i64 = r.get(3)?;
                Ok(UsageBucket {
                    label: r.get(0)?,
                    requests: r.get(1)?,
                    input_tokens: inp,
                    cached_tokens: cac,
                    uncached_input_tokens: (inp - cac).max(0),
                    output_tokens: r.get(4)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut st_src = conn.prepare_cached(
            "SELECT
                via, key_name, COUNT(*),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(cached_tokens), 0),
                COALESCE(SUM(output_tokens), 0)
             FROM usage_events
             WHERE tenant = ?1 AND ts >= ?2
             GROUP BY via, key_name
             ORDER BY (COALESCE(SUM(input_tokens), 0) + COALESCE(SUM(output_tokens), 0)) DESC",
        )?;
        let by_source = st_src
            .query_map(params![tenant, since_ts], |r| {
                let inp: i64 = r.get(3)?;
                let cac: i64 = r.get(4)?;
                Ok(UsageSourceRow {
                    via: r.get(0)?,
                    key_name: r.get(1)?,
                    requests: r.get(2)?,
                    input_tokens: inp,
                    cached_tokens: cac,
                    output_tokens: r.get(5)?,
                    cache_hit_rate: if inp > 0 { cac as f64 / inp as f64 } else { 0.0 },
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut st_mod = conn.prepare_cached(
            "SELECT
                CASE WHEN model = '' THEN 'unknown' ELSE model END AS m,
                COUNT(*),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(cached_tokens), 0),
                COALESCE(SUM(output_tokens), 0),
                COALESCE(SUM(CASE WHEN output_tokens > 0 AND duration_ms > ttft_ms THEN duration_ms - ttft_ms
                                  WHEN output_tokens > 0 AND duration_ms > 0 THEN duration_ms ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN output_tokens > 0 AND duration_ms > 0 THEN output_tokens ELSE 0 END), 0)
             FROM usage_events
             WHERE tenant = ?1 AND ts >= ?2
             GROUP BY m
             ORDER BY (COALESCE(SUM(input_tokens), 0) + COALESCE(SUM(output_tokens), 0)) DESC",
        )?;
        let by_model = st_mod
            .query_map(params![tenant, since_ts], |r| {
                let inp: i64 = r.get(2)?;
                let cac: i64 = r.get(3)?;
                let dec_ms: i64 = r.get(5)?;
                let dec_tok: i64 = r.get(6)?;
                Ok(UsageModelRow {
                    model: r.get(0)?,
                    requests: r.get(1)?,
                    input_tokens: inp,
                    cached_tokens: cac,
                    output_tokens: r.get(4)?,
                    cache_hit_rate: if inp > 0 { cac as f64 / inp as f64 } else { 0.0 },
                    avg_tps: if dec_ms > 0 { (dec_tok as f64) * 1000.0 / (dec_ms as f64) } else { 0.0 },
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut st_rec = conn.prepare_cached(
            "SELECT id, ts, via, key_name, endpoint, model, input_tokens, cached_tokens, output_tokens, duration_ms, ttft_ms, status
             FROM usage_events
             WHERE tenant = ?1 AND ts >= ?2
             ORDER BY ts DESC, id DESC
             LIMIT ?3 OFFSET ?4",
        )?;
        let recent = st_rec
            .query_map(params![tenant, since_ts, recent_limit as i64, recent_offset as i64], |r| {
                let out_tok: i64 = r.get(8)?;
                let dur: i64 = r.get(9)?;
                let ttft: i64 = r.get(10)?;
                let dec_ms = if dur > ttft && ttft > 0 { dur - ttft } else { dur };
                let tps = if out_tok > 0 && dec_ms > 0 { (out_tok as f64) * 1000.0 / (dec_ms as f64) } else { 0.0 };
                Ok(UsageEventRow {
                    id: r.get(0)?,
                    ts: r.get(1)?,
                    via: r.get(2)?,
                    key_name: r.get(3)?,
                    endpoint: r.get(4)?,
                    model: r.get(5)?,
                    input_tokens: r.get(6)?,
                    cached_tokens: r.get(7)?,
                    output_tokens: out_tok,
                    duration_ms: dur,
                    ttft_ms: ttft,
                    status: r.get(11)?,
                    tps,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        Ok(UsageAnalytics { totals, series, by_source, by_model, recent })
    }

    // ───────────────────────────── Knowledge Base (RAG) ─────────────────────────────

    pub fn kb_insert_doc(&self, doc: &KbDocRow, chunks: &[KbChunkInput]) -> Result<Vec<i64>> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO kb_docs(id, tenant, owner, name, kind, shared, units, chars, chunk_count, ocr_pages, created, summary, table_info, category)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                doc.id,
                doc.tenant,
                doc.owner,
                doc.name,
                doc.kind,
                doc.shared as i64,
                doc.units,
                doc.chars,
                chunks.len() as i64,
                doc.ocr_pages,
                doc.created,
                doc.summary,
                doc.table_info,
                doc.category,
            ],
        )?;
        let fts_doc_name = if doc.summary.is_empty() {
            doc.name.clone()
        } else {
            format!("{} — {}", doc.name, doc.summary)
        };
        let mut pks = Vec::with_capacity(chunks.len());
        for (i, ch) in chunks.iter().enumerate() {
            tx.execute(
                "INSERT INTO kb_chunks(doc_id, chunk_idx, page_label, content, embedding)
                 VALUES(?1, ?2, ?3, ?4, ?5)",
                params![doc.id, i as i64, ch.page_label, ch.content, ch.embedding.as_deref()],
            )?;
            let pk = tx.last_insert_rowid();
            pks.push(pk);
            tx.execute(
                "INSERT INTO kb_chunks_fts(rowid, doc_name, page_label, content)
                 VALUES(?1, ?2, ?3, ?4)",
                params![pk, fts_doc_name, ch.page_label, ch.content],
            )?;
        }
        tx.commit()?;
        Ok(pks)
    }

    pub fn kb_get_doc(&self, tenant: &str, id: &str) -> Result<Option<KbDocRow>> {
        let conn = self.conn();
        let row = conn
            .query_row(
                "SELECT id, tenant, owner, name, kind, shared, units, chars, chunk_count, ocr_pages, created, summary, table_info, category
                 FROM kb_docs
                 WHERE id = ?1 AND (tenant = ?2 OR shared = 1)",
                params![id, tenant],
                |r| {
                    Ok(KbDocRow {
                        id: r.get(0)?,
                        tenant: r.get(1)?,
                        owner: r.get(2)?,
                        name: r.get(3)?,
                        kind: r.get(4)?,
                        shared: r.get::<_, i64>(5)? != 0,
                        units: r.get(6)?,
                        chars: r.get(7)?,
                        chunk_count: r.get(8)?,
                        ocr_pages: r.get(9)?,
                        created: r.get(10)?,
                        summary: r.get(11)?,
                        table_info: r.get(12)?,
                        category: r.get(13)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn kb_read_pages(&self, tenant: &str, doc_id: &str, page_labels: &[String]) -> Result<Vec<KbSearchHit>> {
        if page_labels.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let mut out = Vec::new();
        let mut st = conn.prepare(
            "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE d.id = ?1 AND (d.tenant = ?2 OR d.shared = 1) AND c.page_label = ?3
             ORDER BY c.chunk_idx ASC
             LIMIT 40",
        )?;
        for pl in page_labels {
            let rows = st
                .query_map(params![doc_id, tenant, pl], |r| {
                    Ok(KbSearchHit {
                        doc_id: r.get(0)?,
                        doc_name: r.get(1)?,
                        page_label: r.get(2)?,
                        chunk_idx: r.get(3)?,
                        content: r.get(4)?,
                        score: 1.0,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            out.extend(rows);
        }
        Ok(out)
    }

    pub fn kb_set_meta(&self, id: &str, summary: Option<&str>, table_info: Option<&str>) -> Result<()> {
        let conn = self.conn();
        if let Some(s) = summary {
            conn.execute("UPDATE kb_docs SET summary = ?1 WHERE id = ?2", params![s, id])?;
        }
        if let Some(t) = table_info {
            conn.execute("UPDATE kb_docs SET table_info = ?1 WHERE id = ?2", params![t, id])?;
        }
        Ok(())
    }

    pub fn kb_doc_chunks(&self, tenant: &str, doc_id: &str, page_label: Option<&str>) -> Result<Vec<KbSearchHit>> {
        let conn = self.conn();
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<KbSearchHit> {
            Ok(KbSearchHit {
                doc_id: r.get(0)?,
                doc_name: r.get(1)?,
                page_label: r.get(2)?,
                chunk_idx: r.get(3)?,
                content: r.get(4)?,
                score: 1.0,
            })
        };
        let rows = if let Some(pl) = page_label {
            let mut st = conn.prepare(
                "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content
                 FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
                 WHERE d.id = ?1 AND (d.tenant = ?2 OR d.shared = 1) AND c.page_label = ?3
                 ORDER BY c.chunk_idx ASC
                 LIMIT 20",
            )?;
            let r = st.query_map(params![doc_id, tenant, pl], map_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
            r
        } else {
            let mut st = conn.prepare(
                "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content
                 FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
                 WHERE d.id = ?1 AND (d.tenant = ?2 OR d.shared = 1)
                 ORDER BY c.chunk_idx ASC
                 LIMIT 20",
            )?;
            let r = st.query_map(params![doc_id, tenant], map_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
            r
        };
        Ok(rows)
    }

    pub fn kb_list_docs(&self, tenant: &str) -> Result<Vec<KbDocRow>> {
        let conn = self.conn();
        let mut st = conn.prepare(
            "SELECT id, tenant, owner, name, kind, shared, units, chars, chunk_count, ocr_pages, created, summary, table_info, category
             FROM kb_docs
             WHERE tenant = ?1 OR shared = 1
             ORDER BY shared DESC, created DESC",
        )?;
        let rows = st
            .query_map([tenant], |r| {
                Ok(KbDocRow {
                    id: r.get(0)?,
                    tenant: r.get(1)?,
                    owner: r.get(2)?,
                    name: r.get(3)?,
                    kind: r.get(4)?,
                    shared: r.get::<_, i64>(5)? != 0,
                    units: r.get(6)?,
                    chars: r.get(7)?,
                    chunk_count: r.get(8)?,
                    ocr_pages: r.get(9)?,
                    created: r.get(10)?,
                    summary: r.get(11)?,
                    table_info: r.get(12)?,
                    category: r.get(13)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Loads all stored embeddings matching `expected_blob_bytes` from SQLite so the in-memory
    /// `f16` vector cache can preload on startup.
    #[allow(clippy::type_complexity)]
    pub fn kb_load_all_vectors(
        &self,
        expected_blob_bytes: usize,
    ) -> Result<Vec<(i64, String, String, bool, String, Vec<u8>)>> {
        let conn = self.conn();
        let mut st = conn.prepare(
            "SELECT c.pk, d.id, d.tenant, d.shared, d.category, c.embedding
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE c.embedding IS NOT NULL AND (?1 = 0 OR length(c.embedding) = ?1)",
        )?;
        let rows = st
            .query_map([expected_blob_bytes as i64], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get::<_, i64>(3)? != 0,
                    r.get(4)?,
                    r.get(5)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Hydrates full chunk content for a small list of `(pk, score)` winners returned by the
    /// in-memory `f16` vector index.
    pub fn kb_fetch_chunks_by_pks(&self, scored_pks: &[(i64, f32)]) -> Result<Vec<KbSearchHit>> {
        if scored_pks.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn();
        let mut st = conn.prepare(
            "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE c.pk = ?1",
        )?;
        let mut out = Vec::with_capacity(scored_pks.len());
        for &(pk, sim) in scored_pks {
            if let Some(hit) = st
                .query_row([pk], |r| {
                    Ok(KbSearchHit {
                        doc_id: r.get(0)?,
                        doc_name: r.get(1)?,
                        page_label: r.get(2)?,
                        chunk_idx: r.get(3)?,
                        content: r.get(4)?,
                        score: sim as f64,
                    })
                })
                .optional()?
            {
                out.push(hit);
            }
        }
        Ok(out)
    }

    pub fn kb_counts(&self, tenant: &str, expected_blob_bytes: usize) -> Result<(i64, i64, i64)> {
        let conn = self.conn();
        let (docs, chunks): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0)
             FROM kb_docs WHERE tenant = ?1 OR shared = 1",
            [tenant],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let embedded: i64 = conn.query_row(
            "SELECT COUNT(*)
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE (d.tenant = ?1 OR d.shared = 1)
               AND c.embedding IS NOT NULL
               AND (?2 = 0 OR length(c.embedding) = ?2)",
            params![tenant, expected_blob_bytes as i64],
            |r| r.get(0),
        )?;
        Ok((docs, chunks, embedded))
    }

    /// Vector similarity search over all embedded chunks accessible to `tenant`.
    pub fn kb_search_vector(
        &self,
        tenant: &str,
        query_vec: &[f32],
        doc_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<KbSearchHit>> {
        let conn = self.conn();
        let limit = limit.clamp(1, 30);
        let mut scored: Vec<(f32, KbSearchHit)> = Vec::new();
        let sql = if doc_id.is_some() {
            "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content, c.embedding
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE (d.tenant = ?1 OR d.shared = 1) AND d.id = ?2 AND c.embedding IS NOT NULL"
        } else {
            "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content, c.embedding
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE (d.tenant = ?1 OR d.shared = 1) AND c.embedding IS NOT NULL"
        };
        let mut st = conn.prepare(sql)?;
        let mut handle_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<()> {
            let blob: Vec<u8> = r.get(5)?;
            let sim = crate::embed::cosine_blob(query_vec, &blob);
            if sim > 0.15 {
                scored.push((
                    sim,
                    KbSearchHit {
                        doc_id: r.get(0)?,
                        doc_name: r.get(1)?,
                        page_label: r.get(2)?,
                        chunk_idx: r.get(3)?,
                        content: r.get(4)?,
                        score: sim as f64,
                    },
                ));
            }
            Ok(())
        };
        if let Some(did) = doc_id {
            let mut rows = st.query(params![tenant, did])?;
            while let Some(r) = rows.next()? {
                handle_row(r)?;
            }
        } else {
            let mut rows = st.query([tenant])?;
            while let Some(r) = rows.next()? {
                handle_row(r)?;
            }
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        Ok(scored.into_iter().take(limit).map(|(_, h)| h).collect())
    }

    /// Returns `(pk, doc_id, tenant, shared, category, doc_name, summary, page_label, content)`
    /// for chunks belonging to `tenant` (or shared) whose embedding is missing or mismatched.
    #[allow(clippy::type_complexity)]
    pub fn kb_missing_embeddings(
        &self,
        tenant: &str,
        expected_blob_bytes: usize,
        limit: usize,
    ) -> Result<Vec<(i64, String, String, bool, String, String, String, String, String)>> {
        let conn = self.conn();
        let mut st = conn.prepare(
            "SELECT c.pk, d.id, d.tenant, d.shared, d.category, d.name, d.summary, c.page_label, c.content
             FROM kb_chunks c JOIN kb_docs d ON d.id = c.doc_id
             WHERE (d.tenant = ?1 OR d.shared = 1)
               AND (c.embedding IS NULL OR (?2 > 0 AND length(c.embedding) != ?2))
             LIMIT ?3",
        )?;
        let rows = st
            .query_map(params![tenant, expected_blob_bytes as i64, limit as i64], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get::<_, i64>(3)? != 0,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn kb_update_embeddings(&self, updates: &[(i64, Vec<u8>)]) -> Result<usize> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let mut n = 0usize;
        for (pk, blob) in updates {
            n += tx.execute("UPDATE kb_chunks SET embedding = ?1 WHERE pk = ?2", params![blob, pk])?;
        }
        tx.commit()?;
        Ok(n)
    }

    pub fn kb_set_shared(&self, tenant: &str, is_admin: bool, id: &str, shared: bool) -> Result<bool> {
        let conn = self.conn();
        let n = if is_admin {
            conn.execute("UPDATE kb_docs SET shared = ?1 WHERE id = ?2", params![shared as i64, id])?
        } else {
            conn.execute(
                "UPDATE kb_docs SET shared = ?1 WHERE id = ?2 AND tenant = ?3",
                params![shared as i64, id, tenant],
            )?
        };
        if n > 0 {
            let _ = conn.execute("UPDATE kb_tariffs SET shared = ?1 WHERE doc_id = ?2", params![shared as i64, id]);
        }
        Ok(n > 0)
    }

    pub fn kb_replace_tariffs(
        &self,
        doc_id: &str,
        tenant: &str,
        shared: bool,
        rows: &[KbTariffInput],
    ) -> Result<usize> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM kb_tariffs WHERE doc_id = ?1", [doc_id])?;
        {
            let mut st = tx.prepare(
                "INSERT INTO kb_tariffs(doc_id, tenant, shared, hospital, section, code, item_name, class_name, price, page_label)
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for r in rows {
                st.execute(params![
                    doc_id,
                    tenant,
                    shared as i64,
                    r.hospital,
                    r.section,
                    r.code,
                    r.item_name,
                    r.class_name,
                    r.price,
                    r.page_label,
                ])?;
            }
        }
        tx.commit()?;
        Ok(rows.len())
    }

    pub fn kb_tariff_count(&self, tenant: &str) -> Result<i64> {
        let conn = self.conn();
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM kb_tariffs WHERE tenant = ?1 OR shared = 1",
            [tenant],
            |r| r.get(0),
        )?;
        Ok(n)
    }

    /// Replaces chunks + FTS5 + metadata for an existing document (used by 1-click Re-OCR Vision).
    pub fn kb_replace_doc_chunks(
        &self,
        doc_id: &str,
        doc_name: &str,
        summary: &str,
        units: i64,
        chars: i64,
        ocr_pages: i64,
        chunks: &[KbChunkInput],
    ) -> Result<Vec<i64>> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM kb_chunks_fts WHERE rowid IN (SELECT pk FROM kb_chunks WHERE doc_id = ?1)",
            [doc_id],
        )?;
        tx.execute("DELETE FROM kb_chunks WHERE doc_id = ?1", [doc_id])?;
        tx.execute(
            "UPDATE kb_docs SET units = ?1, chars = ?2, chunk_count = ?3, ocr_pages = ?4, summary = ?5 WHERE id = ?6",
            params![units, chars, chunks.len() as i64, ocr_pages, summary, doc_id],
        )?;
        let fts_doc_name = if summary.is_empty() {
            doc_name.to_string()
        } else {
            format!("{doc_name} — {summary}")
        };
        let mut pks = Vec::with_capacity(chunks.len());
        for (i, ch) in chunks.iter().enumerate() {
            tx.execute(
                "INSERT INTO kb_chunks(doc_id, chunk_idx, page_label, content, embedding)
                 VALUES(?1, ?2, ?3, ?4, ?5)",
                params![doc_id, i as i64, ch.page_label, ch.content, ch.embedding.as_deref()],
            )?;
            let pk = tx.last_insert_rowid();
            pks.push(pk);
            tx.execute(
                "INSERT INTO kb_chunks_fts(rowid, doc_name, page_label, content)
                 VALUES(?1, ?2, ?3, ?4)",
                params![pk, fts_doc_name, ch.page_label, ch.content],
            )?;
        }
        tx.commit()?;
        Ok(pks)
    }

    /// Runs a validated read-only SQL SELECT against the tenant-scoped `tariffs` view over `kb_tariffs`.
    pub fn kb_query_tariffs_sql(
        &self,
        tenant: &str,
        sql: &str,
        max_rows: usize,
    ) -> Result<(Vec<String>, Vec<Vec<String>>, bool)> {
        let conn = self.conn();
        let esc_tenant = tenant.replace('\'', "''");
        conn.execute_batch(&format!(
            "DROP VIEW IF EXISTS temp.tariffs;
             CREATE TEMP VIEW temp.tariffs AS
             SELECT doc_id, hospital, section, code, item_name, class_name, price, page_label
             FROM main.kb_tariffs
             WHERE tenant = '{esc_tenant}' OR shared = 1;"
        ))?;
        let mut stmt = conn.prepare(sql)?;
        let cols: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let mut out_rows: Vec<Vec<String>> = Vec::new();
        let mut truncated = false;
        let mut qrows = stmt.query([])?;
        while let Some(r) = qrows.next()? {
            if out_rows.len() >= max_rows {
                truncated = true;
                break;
            }
            let mut row_vals = Vec::with_capacity(cols.len());
            for i in 0..cols.len() {
                let v = match r.get_ref(i) {
                    Ok(rusqlite::types::ValueRef::Null) => String::new(),
                    Ok(rusqlite::types::ValueRef::Integer(n)) => n.to_string(),
                    Ok(rusqlite::types::ValueRef::Real(f)) => f.to_string(),
                    Ok(rusqlite::types::ValueRef::Text(b)) => String::from_utf8_lossy(b).into_owned(),
                    Ok(rusqlite::types::ValueRef::Blob(b)) => format!("<{} bytes>", b.len()),
                    Err(_) => String::new(),
                };
                row_vals.push(v);
            }
            out_rows.push(row_vals);
        }
        Ok((cols, out_rows, truncated))
    }

    /// Returns admin dashboard overview: active sessions, per-user usage today, and low-text PDF alerts.
    pub fn admin_overview(&self, now_s: i64, today_start_s: i64) -> Result<Value> {
        let conn = self.conn();
        let mut st_sess = conn.prepare(
            "SELECT username, display, COUNT(*), MAX(expires)
             FROM sessions WHERE expires > ?1
             GROUP BY username ORDER BY MAX(expires) DESC LIMIT 30",
        )?;
        let sessions: Vec<Value> = st_sess
            .query_map([now_s], |r| {
                Ok(serde_json::json!({
                    "username": r.get::<_, String>(0)?,
                    "display": r.get::<_, String>(1)?,
                    "sessions": r.get::<_, i64>(2)?,
                    "expires": r.get::<_, i64>(3)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut st_use = conn.prepare(
            "SELECT tenant, via, COUNT(*), COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), MAX(ts)
             FROM usage_events WHERE ts >= ?1
             GROUP BY tenant, via ORDER BY MAX(ts) DESC LIMIT 30",
        )?;
        let usage_today: Vec<Value> = st_use
            .query_map([today_start_s], |r| {
                Ok(serde_json::json!({
                    "tenant": r.get::<_, String>(0)?,
                    "via": r.get::<_, String>(1)?,
                    "requests": r.get::<_, i64>(2)?,
                    "input_tokens": r.get::<_, i64>(3)?,
                    "output_tokens": r.get::<_, i64>(4)?,
                    "last_ts": r.get::<_, i64>(5)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let mut st_low = conn.prepare(
            "SELECT id, name, units, chars, ocr_pages
             FROM kb_docs
             WHERE kind = 'PDF' AND units >= 10 AND (chars * 1.0 / units) < 400
             ORDER BY (chars * 1.0 / units) ASC LIMIT 20",
        )?;
        let low_text_docs: Vec<Value> = st_low
            .query_map([], |r| {
                Ok(serde_json::json!({
                    "id": r.get::<_, String>(0)?,
                    "name": r.get::<_, String>(1)?,
                    "units": r.get::<_, i64>(2)?,
                    "chars": r.get::<_, i64>(3)?,
                    "ocr_pages": r.get::<_, i64>(4)?,
                }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        let total_docs: i64 = conn.query_row("SELECT COUNT(*) FROM kb_docs", [], |r| r.get(0))?;
        let total_chunks: i64 = conn.query_row("SELECT COUNT(*) FROM kb_chunks", [], |r| r.get(0))?;
        let total_tariffs: i64 = conn.query_row("SELECT COUNT(*) FROM kb_tariffs", [], |r| r.get(0))?;

        Ok(serde_json::json!({
            "active_sessions": sessions,
            "usage_today": usage_today,
            "low_text_docs": low_text_docs,
            "kb_totals": {
                "docs": total_docs,
                "chunks": total_chunks,
                "tariffs": total_tariffs,
            }
        }))
    }

    pub fn kb_set_category(&self, tenant: &str, is_admin: bool, id: &str, category: &str) -> Result<bool> {
        let conn = self.conn();
        let n = if is_admin {
            conn.execute("UPDATE kb_docs SET category = ?1 WHERE id = ?2", params![category, id])?
        } else {
            conn.execute(
                "UPDATE kb_docs SET category = ?1 WHERE id = ?2 AND tenant = ?3",
                params![category, id, tenant],
            )?
        };
        Ok(n > 0)
    }

    pub fn kb_delete_doc(&self, tenant: &str, is_admin: bool, id: &str) -> Result<bool> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let allowed: Option<String> = if is_admin {
            tx.query_row("SELECT id FROM kb_docs WHERE id = ?1", [id], |r| r.get(0)).optional()?
        } else {
            tx.query_row(
                "SELECT id FROM kb_docs WHERE id = ?1 AND tenant = ?2",
                params![id, tenant],
                |r| r.get(0),
            )
            .optional()?
        };
        if allowed.is_none() {
            return Ok(false);
        }
        tx.execute(
            "DELETE FROM kb_chunks_fts WHERE rowid IN (SELECT pk FROM kb_chunks WHERE doc_id = ?1)",
            [id],
        )?;
        tx.execute("DELETE FROM kb_docs WHERE id = ?1", [id])?;
        tx.commit()?;
        Ok(true)
    }

    pub fn kb_search(
        &self,
        tenant: &str,
        query: &str,
        doc_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<KbSearchHit>> {
        self.kb_search_filtered(tenant, query, doc_id, None, limit)
    }

    pub fn kb_search_filtered(
        &self,
        tenant: &str,
        query: &str,
        doc_id: Option<&str>,
        category: Option<&str>,
        limit: usize,
    ) -> Result<Vec<KbSearchHit>> {
        let limit = limit.clamp(1, 60) as i64;
        // 1. Try medical/tariff synonym-expanded AND query first for high precision + bilingual recall.
        if let Some(exp_q) = fts_medical_query(query) {
            let hits = self.kb_search_fts_raw(tenant, &exp_q, doc_id, category, limit)?;
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
        // 2. Fallback to standard AND query, then relaxed OR query.
        let Some(and_q) = fts_query(query) else {
            return Ok(Vec::new());
        };
        let mut hits = self.kb_search_fts_raw(tenant, &and_q, doc_id, category, limit)?;
        if hits.is_empty() {
            if let Some(or_q) = fts_or_query(query) {
                if or_q != and_q {
                    hits = self.kb_search_fts_raw(tenant, &or_q, doc_id, category, limit)?;
                }
            }
        }
        Ok(hits)
    }

    fn kb_search_fts_raw(
        &self,
        tenant: &str,
        fts_expr: &str,
        doc_id: Option<&str>,
        category: Option<&str>,
        limit: i64,
    ) -> Result<Vec<KbSearchHit>> {
        let conn = self.conn();
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<KbSearchHit> {
            Ok(KbSearchHit {
                doc_id: r.get(0)?,
                doc_name: r.get(1)?,
                page_label: r.get(2)?,
                chunk_idx: r.get(3)?,
                content: r.get(4)?,
                score: r.get(5)?,
            })
        };
        let rows = if let Some(did) = doc_id {
            let mut st = conn.prepare(
                "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content, -bm25(kb_chunks_fts) AS score
                 FROM kb_chunks_fts f
                 JOIN kb_chunks c ON c.pk = f.rowid
                 JOIN kb_docs d ON d.id = c.doc_id
                 WHERE kb_chunks_fts MATCH ?1 AND (d.tenant = ?2 OR d.shared = 1) AND d.id = ?3
                 ORDER BY bm25(kb_chunks_fts)
                 LIMIT ?4",
            )?;
            let r = st
                .query_map(params![fts_expr, tenant, did, limit], map_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            r
        } else if let Some(cat) = category {
            let mut st = conn.prepare(
                "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content, -bm25(kb_chunks_fts) AS score
                 FROM kb_chunks_fts f
                 JOIN kb_chunks c ON c.pk = f.rowid
                 JOIN kb_docs d ON d.id = c.doc_id
                 WHERE kb_chunks_fts MATCH ?1 AND (d.tenant = ?2 OR d.shared = 1) AND lower(d.category) = lower(?3)
                 ORDER BY bm25(kb_chunks_fts)
                 LIMIT ?4",
            )?;
            let r = st
                .query_map(params![fts_expr, tenant, cat, limit], map_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            r
        } else {
            let mut st = conn.prepare(
                "SELECT d.id, d.name, c.page_label, c.chunk_idx, c.content, -bm25(kb_chunks_fts) AS score
                 FROM kb_chunks_fts f
                 JOIN kb_chunks c ON c.pk = f.rowid
                 JOIN kb_docs d ON d.id = c.doc_id
                 WHERE kb_chunks_fts MATCH ?1 AND (d.tenant = ?2 OR d.shared = 1)
                 ORDER BY bm25(kb_chunks_fts)
                 LIMIT ?3",
            )?;
            let r = st
                .query_map(params![fts_expr, tenant, limit], map_row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            r
        };
        Ok(rows)
    }
}

/// Check the shape the UI relies on. Returns the thread id.
pub fn validate_thread(v: &Value) -> Result<&str> {
    let Some(obj) = v.as_object() else { bail!("thread must be a JSON object") };
    let id = obj.get("id").and_then(Value::as_str).unwrap_or_default();
    if !valid_id(id) {
        bail!("thread id must be 1-128 characters of A-Z a-z 0-9 _ - .");
    }
    if !obj.get("messages").is_some_and(Value::is_array) {
        bail!("thread.messages must be an array");
    }
    if obj.get("title").is_some_and(|t| !t.is_string()) {
        bail!("thread.title must be a string");
    }
    Ok(id)
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn upsert(tx: &rusqlite::Transaction<'_>, tenant: &str, t: &Value, only_if_newer: bool) -> Result<bool> {
    let id = validate_thread(t)?;
    let updated = t["updated"].as_i64().or_else(|| t["updated"].as_f64().map(|f| f as i64)).unwrap_or_else(now_ms);
    if only_if_newer {
        let existing: Option<i64> = tx
            .query_row("SELECT updated FROM threads WHERE tenant = ?1 AND id = ?2", [tenant, id], |r| r.get(0))
            .optional()?;
        if existing.is_some_and(|e| e >= updated) {
            return Ok(false);
        }
    }
    let title = str_field(t, "title");
    let title = if title.is_empty() { "New Chat" } else { title };
    let pk: i64 = tx.query_row(
        "INSERT INTO threads(tenant, id, title, pinned, updated, msg_count, data)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(tenant, id) DO UPDATE SET
             title = excluded.title, pinned = excluded.pinned, updated = excluded.updated,
             msg_count = excluded.msg_count, data = excluded.data
         RETURNING pk",
        params![
            tenant,
            id,
            title,
            t["pinned"].as_bool().unwrap_or(false) as i64,
            updated,
            t["messages"].as_array().map_or(0, |m| m.len()) as i64,
            t.to_string(),
        ],
        |r| r.get(0),
    )?;
    index(tx, pk, t)?;
    Ok(true)
}

fn index(tx: &rusqlite::Transaction<'_>, pk: i64, t: &Value) -> Result<()> {
    tx.execute("DELETE FROM threads_fts WHERE rowid = ?1", [pk])?;
    tx.execute(
        "INSERT INTO threads_fts(rowid, title, body) VALUES(?1, ?2, ?3)",
        params![pk, str_field(t, "title"), searchable_text(t)],
    )?;
    Ok(())
}

/// Text worth searching: user prompts, attached file names, and the shown variant of each answer.
fn searchable_text(t: &Value) -> String {
    let mut out = String::new();
    let mut push = |s: &str| {
        if !s.is_empty() && out.len() < MAX_INDEXED_CHARS {
            out.push_str(s);
            out.push('\n');
        }
    };
    for m in t["messages"].as_array().into_iter().flatten() {
        match m["role"].as_str() {
            Some("user") => {
                push(str_field(m, "text"));
                for f in m["files"].as_array().into_iter().flatten() {
                    push(str_field(f, "name"));
                }
            }
            Some("assistant") => {
                let vi = m["vi"].as_u64().unwrap_or(0) as usize;
                if let Some(v) = m["variants"].get(vi).or_else(|| m["variants"].get(0)) {
                    push(str_field(v, "text"));
                }
            }
            _ => {}
        }
    }
    if out.len() > MAX_INDEXED_CHARS {
        let mut cut = MAX_INDEXED_CHARS;
        while !out.is_char_boundary(cut) {
            cut -= 1;
        }
        out.truncate(cut);
    }
    out
}

/// Turn free text into an FTS5 query: every word becomes a quoted prefix term, ANDed together,
/// so user input can never be parsed as FTS syntax.
fn medical_synonyms(word: &str) -> &'static [&'static str] {
    match word {
        "kamar" | "ruang" | "bangsal" => &["kamar", "rawat inap", "ruang perawatan", "akomodasi"],
        "inap" => &["inap", "kamar", "ruang perawatan"],
        "cabut" | "ekstraksi" => &["cabut", "ekstraksi", "pencabutan"],
        "gigi" | "dental" => &["gigi", "dental", "odontologi"],
        "sesar" | "caesar" | "caesarea" => &["sesar", "sectio caesarea", "sc"],
        "usg" | "ultrasonografi" => &["usg", "ultrasonografi", "ultrasound"],
        "rontgen" | "xray" => &["rontgen", "x-ray", "foto thorax", "radiologi"],
        "visite" | "visit" => &["visite", "visit", "kunjungan dokter"],
        "igd" | "ugd" => &["igd", "ugd", "gawat darurat"],
        "lab" | "laboratorium" => &["lab", "laboratorium", "patologi"],
        "persalinan" | "melahirkan" | "partus" => &["persalinan", "partus", "melahirkan", "kebidanan"],
        "bius" | "anestesi" => &["bius", "anestesi", "anastesi"],
        "bedah" | "operasi" => &["bedah", "operasi", "ok", "tindakan bedah"],
        "konsultasi" | "konsul" => &["konsultasi", "konsul", "poliklinik"],
        "hemodialisa" | "hemodialisis" => &["hemodialisa", "hemodialisis", "cuci darah", "hd"],
        "fisioterapi" | "rehab" => &["fisioterapi", "rehabilitasi medik", "rehab"],
        "kandungan" | "obgyn" | "kebidanan" => &["kandungan", "obgyn", "kebidanan", "obstetri"],
        "anak" | "pediatri" => &["anak", "pediatri", "pediatrik"],
        "jantung" | "kardiologi" => &["jantung", "kardiologi", "ekg", "echocardiografi"],
        "mata" | "oftalmologi" => &["mata", "oftalmologi"],
        "farmasi" | "obat" => &["farmasi", "obat", "alkes"],
        _ => &[],
    }
}

fn fts_medical_query(input: &str) -> Option<String> {
    let mut groups: Vec<String> = Vec::new();
    let mut expanded = false;
    for raw in input.split_whitespace().take(12) {
        let w = raw.trim_matches(|c: char| !c.is_alphanumeric());
        if w.is_empty() {
            continue;
        }
        let low = w.to_ascii_lowercase();
        let syns = medical_synonyms(&low);
        if !syns.is_empty() {
            expanded = true;
            let alts: Vec<String> = syns
                .iter()
                .map(|s| format!("\"{}\"", s.replace('"', "\"\"")))
                .collect();
            groups.push(format!("({})", alts.join(" OR ")));
        } else {
            groups.push(format!("\"{}\"*", w.replace('"', "\"\"")));
        }
    }
    if expanded && !groups.is_empty() {
        Some(groups.join(" AND "))
    } else {
        None
    }
}

fn fts_query(input: &str) -> Option<String> {
    let terms: Vec<String> = input
        .split_whitespace()
        .take(12)
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
        .collect();
    (!terms.is_empty()).then(|| terms.join(" "))
}

fn fts_or_query(input: &str) -> Option<String> {
    let terms: Vec<String> = input
        .split_whitespace()
        .take(12)
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| w.chars().count() >= 2)
        .map(|w| format!("\"{}\"*", w.replace('"', "\"\"")))
        .collect();
    (terms.len() >= 2).then(|| terms.join(" OR "))
}

fn str_field<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or_default()
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// The database holds chat content, so keep its directory private to the user.
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.exists() {
        return Ok(());
    }
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn thread(id: &str, title: &str, updated: i64, text: &str) -> Value {
        json!({
            "id": id, "title": title, "updated": updated,
            "messages": [
                {"role": "user", "text": text, "images": [], "files": [{"name": "notes.txt", "size": 3, "content": "abc"}]},
                {"role": "assistant", "vi": 1, "variants": [{"text": "first draft"}, {"text": "Bumi berputar pada porosnya"}]}
            ]
        })
    }

    #[test]
    fn put_list_get_roundtrip_is_tenant_scoped() {
        let db = Db::open_in_memory().unwrap();
        db.put("a", &thread("t_1", "Earth", 10, "buat animasi bumi")).unwrap();
        db.put("b", &thread("t_1", "Other tenant", 20, "x")).unwrap();

        let list = db.list("a").unwrap();
        assert_eq!(list, vec![ThreadMeta { id: "t_1".into(), title: "Earth".into(), pinned: false, updated: 10, messages: 2 }]);
        let doc: Value = serde_json::from_str(&db.get("a", "t_1").unwrap().unwrap()).unwrap();
        assert_eq!(doc["messages"][0]["text"], "buat animasi bumi");
        assert!(db.get("c", "t_1").unwrap().is_none());

        // Replacing keeps one row and updates the derived columns.
        db.put("a", &thread("t_1", "Earth v2", 11, "y")).unwrap();
        assert_eq!(db.list("a").unwrap()[0].title, "Earth v2");
        assert_eq!(db.list("a").unwrap().len(), 1);
    }

    #[test]
    fn search_matches_prefix_and_shown_variant_only() {
        let db = Db::open_in_memory().unwrap();
        db.put("a", &thread("t_1", "Earth", 10, "buat animasi bumi")).unwrap();
        db.put("b", &thread("t_2", "Hidden", 10, "animasi")).unwrap();

        let hits = db.search("a", "anim", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "t_1");
        assert!(db.search("a", "poros", 10).unwrap().len() == 1, "shown variant is indexed");
        assert!(db.search("a", "draft", 10).unwrap().is_empty(), "hidden variant is not indexed");
        assert!(db.search("a", "notes", 10).unwrap().len() == 1, "file names are indexed");
        // FTS syntax in user input is treated as plain words.
        assert!(db.search("a", "\" OR * NEAR(", 10).unwrap().is_empty());
        assert!(db.search("a", "   ", 10).unwrap().is_empty());
    }

    #[test]
    fn patch_delete_and_import() {
        let db = Db::open_in_memory().unwrap();
        db.put("a", &thread("t_1", "Earth", 10, "bumi")).unwrap();
        assert!(db.patch("a", "t_1", Some("Renamed"), Some(true)).unwrap());
        assert!(!db.patch("a", "missing", Some("x"), None).unwrap());
        let meta = &db.list("a").unwrap()[0];
        assert_eq!((meta.title.as_str(), meta.pinned), ("Renamed", true));
        let doc: Value = serde_json::from_str(&db.get("a", "t_1").unwrap().unwrap()).unwrap();
        assert_eq!((doc["title"].as_str(), doc["pinned"].as_bool()), (Some("Renamed"), Some(true)));
        assert_eq!(db.search("a", "renamed", 5).unwrap().len(), 1);

        // Import skips older copies, takes newer ones and new ids.
        let n = db
            .import("a", &[thread("t_1", "Stale", 5, "old"), thread("t_2", "New", 7, "baru")])
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(db.list("a").unwrap().len(), 2);
        assert_eq!(db.import("a", &[thread("t_1", "Newer", 99, "x")]).unwrap(), 1);

        assert!(db.delete("a", "t_1").unwrap());
        assert!(!db.delete("a", "t_1").unwrap());
        assert!(db.search("a", "newer", 5).unwrap().is_empty(), "FTS row removed with the thread");
        assert_eq!(db.delete_all("a").unwrap(), 1);
        assert!(db.list("a").unwrap().is_empty());
    }

    #[test]
    fn usage_analytics_is_tenant_scoped_and_aggregates() {
        let db = Db::open_in_memory().unwrap();
        // Tenant A: 2 events (Studio + personal API key) across two days
        db.usage_record(&UsageEventInput {
            ts: 1_700_000_000,
            tenant: "u_alice".into(),
            username: "alice".into(),
            via: "studio".into(),
            key_name: "".into(),
            endpoint: "/v1/chat/completions".into(),
            model: "qwen4".into(),
            input_tokens: 1000,
            cached_tokens: 200,
            output_tokens: 100,
            duration_ms: 1000,
            ttft_ms: 200,
            status: 200,
        })
        .unwrap();
        db.usage_record(&UsageEventInput {
            ts: 1_700_090_000,
            tenant: "u_alice".into(),
            username: "alice".into(),
            via: "api_key".into(),
            key_name: "zed".into(),
            endpoint: "/v1/messages".into(),
            model: "qwen4".into(),
            input_tokens: 2000,
            cached_tokens: 1800,
            output_tokens: 200,
            duration_ms: 1100,
            ttft_ms: 100,
            status: 200,
        })
        .unwrap();
        // Tenant B: should never leak into Tenant A's analytics
        db.usage_record(&UsageEventInput {
            ts: 1_700_090_100,
            tenant: "u_bob".into(),
            username: "bob".into(),
            via: "studio".into(),
            key_name: "".into(),
            endpoint: "/v1/chat/completions".into(),
            model: "other-model".into(),
            input_tokens: 99_999,
            cached_tokens: 0,
            output_tokens: 55_555,
            duration_ms: 500,
            ttft_ms: 50,
            status: 200,
        })
        .unwrap();

        let a = db.usage_analytics("u_alice", 0, 0, false, 10, 0).unwrap();
        assert_eq!(a.totals.requests, 2);
        assert_eq!(a.totals.input_tokens, 3000);
        assert_eq!(a.totals.cached_tokens, 2000);
        assert_eq!(a.totals.uncached_input_tokens, 1000);
        assert_eq!(a.totals.output_tokens, 300);
        assert_eq!(a.totals.total_tokens, 3300);
        assert!((a.totals.cache_hit_rate - (2000.0 / 3000.0)).abs() < 1e-6);
        assert!((a.totals.avg_ttft_ms - 150.0).abs() < 1e-6);
        assert_eq!(a.series.len(), 2);
        assert_eq!(a.by_source.len(), 2);
        assert_eq!(a.by_source[0].via, "api_key");
        assert_eq!(a.by_source[0].key_name, "zed");
        assert_eq!(a.by_model.len(), 1);
        assert_eq!(a.by_model[0].model, "qwen4");
        assert_eq!(a.recent.len(), 2);
        assert_eq!(a.recent[0].via, "api_key"); // newest first

        let b = db.usage_analytics("u_bob", 0, 0, true, 10, 0).unwrap();
        assert_eq!(b.totals.requests, 1);
        assert_eq!(b.totals.input_tokens, 99_999);
        assert_eq!(b.by_model[0].model, "other-model");
    }

    #[test]
    fn rejects_bad_threads_and_keeps_prefs() {
        assert!(validate_thread(&json!({"id": "../x", "messages": []})).is_err());
        assert!(validate_thread(&json!({"id": "t_1"})).is_err());
        assert!(validate_thread(&json!({"id": "t_1", "messages": [], "title": 3})).is_err());
        assert_eq!(validate_thread(&json!({"id": "t_1", "messages": []})).unwrap(), "t_1");

        let db = Db::open_in_memory().unwrap();
        assert!(db.get_prefs("a").unwrap().is_none());
        db.put_prefs("a", &json!({"temp": 0.7})).unwrap();
        db.put_prefs("a", &json!({"temp": 0.2})).unwrap();
        assert_eq!(db.get_prefs("a").unwrap().unwrap(), r#"{"temp":0.2}"#);
    }

    #[test]
    fn file_database_survives_reopen() {
        let dir = std::env::temp_dir().join(format!("cmod-studio-test-{}", std::process::id()));
        let path = dir.join("nested").join("studio.db");
        {
            let db = Db::open(&path).unwrap();
            db.put("a", &thread("t_1", "Persisted", 1, "x")).unwrap();
        }
        let db = Db::open(&path).unwrap();
        assert_eq!(db.list("a").unwrap()[0].title, "Persisted");
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
