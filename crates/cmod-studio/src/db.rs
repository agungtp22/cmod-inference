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

const SCHEMA_VERSION: i64 = 1;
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

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub title: String,
    pub snippet: String,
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
        Ok(Self { conn: Mutex::new(conn) })
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        // A panic while holding the lock leaves SQLite itself consistent; keep serving.
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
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
