//! `/studio/v1/knowledge/*`: persistent per-user and shared Knowledge Base (RAG) stored in
//! SQLite `studio.db` with FTS5 full-text search (and an `embedding BLOB` column ready for
//! Phase 2 local ONNX vector embeddings).
//!
//! Documents (PDF, Word, Excel, PowerPoint, OpenDocument, images, or plain text/CSV/Markdown)
//! are extracted & OCR'd ONCE on upload, split into page-aware overlapping chunks, and indexed
//! so subsequent chats can search across many large documents in milliseconds without re-running
//! OCR or prefilling 100k+ tokens.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::api::{ApiError, ApiResult};
use crate::db::{KbChunkInput, KbDocRow, KbSearchHit, KbTariffInput};
use crate::docs::{self, MAX_DOC_BYTES};
use crate::embed;
use crate::Studio;

const KB_MAX_CHARS: usize = 20_000_000;
const KB_AUTO_VISION_MIN_PAGES: usize = 10;
const CHUNK_TARGET_CHARS: usize = 1_800;
const CHUNK_OVERLAP_CHARS: usize = 200;
const MAX_CHUNKS_PER_DOC: usize = 20_000;

fn kb_max_vision_pages() -> usize {
    std::env::var("CMOD_KB_MAX_VISION_PAGES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(10, 200))
        .unwrap_or(200)
}

#[derive(Debug, Clone, Serialize)]
pub struct KbJob {
    pub id: String,
    #[serde(skip_serializing)]
    pub tenant: String,
    pub name: String,
    pub stage: String,
    pub done_pages: usize,
    pub total_pages: usize,
    pub finished: bool,
    pub error: Option<String>,
    pub doc_id: Option<String>,
    pub updated_ms: i64,
}

fn jobs_store() -> &'static Mutex<HashMap<String, KbJob>> {
    static STORE: OnceLock<Mutex<HashMap<String, KbJob>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn ingest_semaphore() -> &'static tokio::sync::Semaphore {
    static SEM: OnceLock<tokio::sync::Semaphore> = OnceLock::new();
    SEM.get_or_init(|| tokio::sync::Semaphore::new(2))
}

fn update_job(id: &str, f: impl FnOnce(&mut KbJob)) {
    if let Ok(mut map) = jobs_store().lock() {
        if let Some(j) = map.get_mut(id) {
            f(j);
            j.updated_ms = now_ms();
        }
    }
}

/// `GET /studio/v1/knowledge/jobs` — returns active and recently completed upload/OCR jobs.
pub async fn list_jobs(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let now = now_ms();
    let jobs: Vec<KbJob> = if let Ok(mut map) = jobs_store().lock() {
        // Prune finished jobs older than 5 minutes.
        map.retain(|_, j| !j.finished || now.saturating_sub(j.updated_ms) < 300_000);
        let mut list: Vec<KbJob> = map
            .values()
            .filter(|j| j.tenant == tenant)
            .cloned()
            .collect();
        list.sort_by(|a, b| b.updated_ms.cmp(&a.updated_ms));
        list
    } else {
        Vec::new()
    };
    Ok(Json(json!({ "jobs": jobs })))
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn new_doc_id() -> String {
    let mut rnd = [0u8; 6];
    let _ = getrandom::getrandom(&mut rnd);
    let mut hex = String::with_capacity(12);
    for b in rnd {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    format!("kb_{hex}")
}

fn valid_doc_id(id: &str) -> bool {
    id.starts_with("kb_")
        && id.len() <= 32
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn kb_files_dir(s: &Studio) -> PathBuf {
    s.workspaces
        .cfg
        .root
        .parent()
        .map(|p| p.join("knowledge_files"))
        .unwrap_or_else(|| PathBuf::from("/tmp/cmod-studio-kb-files"))
}

fn kb_tables_dir(s: &Studio) -> PathBuf {
    s.workspaces
        .cfg
        .root
        .parent()
        .map(|p| p.join("knowledge_tables"))
        .unwrap_or_else(|| PathBuf::from("/tmp/cmod-studio-kb-tables"))
}

fn sanitize_sql_ident(raw: &str, idx: usize) -> String {
    let clean: String = raw
        .trim()
        .trim_start_matches('\u{feff}')
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        format!("col_{}", idx + 1)
    } else if trimmed.as_bytes()[0].is_ascii_digit() {
        format!("c_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn parse_delimited_rows(raw: &str, delim: u8) -> Vec<Vec<String>> {
    let bytes = raw.as_bytes();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
                i += 1;
                continue;
            }
            let Some(ch) = raw[i..].chars().next() else { break };
            field.push(ch);
            i += ch.len_utf8();
        } else if b == b'"' && field.is_empty() {
            in_quotes = true;
            i += 1;
        } else if b == delim {
            row.push(std::mem::take(&mut field));
            i += 1;
        } else if b == b'\r' {
            i += 1;
        } else if b == b'\n' {
            row.push(std::mem::take(&mut field));
            if row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
            i += 1;
        } else {
            let Some(ch) = raw[i..].chars().next() else { break };
            field.push(ch);
            i += ch.len_utf8();
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }
    rows
}

fn extract_all_excel_sheets(bytes: &[u8]) -> Vec<(String, Vec<Vec<String>>)> {
    use calamine::{open_workbook_auto_from_rs, Reader};
    let cursor = std::io::Cursor::new(bytes);
    let Ok(mut wb) = open_workbook_auto_from_rs(cursor) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for name in wb.sheet_names() {
        if let Ok(range) = wb.worksheet_range(&name) {
            let mut rows = Vec::new();
            for r in range.rows() {
                let vals: Vec<String> = r.iter().map(|c| c.to_string().trim().to_string()).collect();
                if vals.iter().any(|v| !v.is_empty()) {
                    rows.push(vals);
                }
            }
            if rows.len() >= 2 && rows[0].len() >= 2 {
                out.push((name, rows));
            }
        }
    }
    out
}

/// Builds a dedicated per-document SQLite database with one table per worksheet (plus a `data`
/// table/view for the first sheet) so `kb_query_table` can run exact SQL queries & cross-sheet
/// JOINs across every sheet of an Excel workbook or CSV/TSV file.
pub fn build_sqlite_tables_from_sheets(
    db_path: &Path,
    sheets: &[(String, Vec<Vec<String>>)],
) -> Result<String, String> {
    if sheets.is_empty() {
        return Err("no valid sheets with >= 2 rows and >= 2 columns".into());
    }
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir tables dir: {e}"))?;
    }
    let _ = std::fs::remove_file(db_path);
    let mut conn = rusqlite::Connection::open(db_path).map_err(|e| format!("open table db: {e}"))?;
    let _ = conn.execute_batch("PRAGMA synchronous = OFF; PRAGMA journal_mode = OFF;");
    let tx = conn.transaction().map_err(|e| format!("begin tx: {e}"))?;

    let mut used_tables: HashMap<String, usize> = HashMap::new();
    let mut summaries: Vec<String> = Vec::new();
    let mut first_table: Option<String> = None;

    for (s_idx, (sheet_name, rows)) in sheets.iter().enumerate() {
        if rows.len() < 2 || rows[0].len() < 2 {
            continue;
        }
        let base_tbl = if sheets.len() == 1 && sheet_name == "data" {
            "data".to_string()
        } else {
            let s = sanitize_sql_ident(sheet_name, s_idx).to_ascii_lowercase();
            if s == "data" { "sheet_data".to_string() } else { s }
        };
        let n_tbl = used_tables.entry(base_tbl.clone()).and_modify(|c| *c += 1).or_insert(1);
        let tbl = if *n_tbl == 1 { base_tbl } else { format!("{base_tbl}_{n_tbl}") };

        // Deduplicate sanitized column names.
        let mut cols: Vec<String> = Vec::with_capacity(rows[0].len());
        let mut seen: HashMap<String, usize> = HashMap::new();
        for (idx, h) in rows[0].iter().enumerate() {
            let base = sanitize_sql_ident(h, idx);
            let key = base.to_ascii_lowercase();
            let n = seen.entry(key).and_modify(|c| *c += 1).or_insert(1);
            let col = if *n == 1 { base } else { format!("{base}_{n}") };
            cols.push(col);
        }

        let col_defs = cols.iter().map(|c| format!("\"{c}\" TEXT")).collect::<Vec<_>>().join(", ");
        let placeholders = vec!["?"; cols.len()].join(", ");
        let insert_sql = format!(
            "INSERT INTO \"{tbl}\"({}) VALUES ({placeholders})",
            cols.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(", ")
        );
        tx.execute(&format!("CREATE TABLE \"{tbl}\"({col_defs})"), [])
            .map_err(|e| format!("create table {tbl}: {e}"))?;
        {
            let mut stmt = tx.prepare(&insert_sql).map_err(|e| format!("prepare insert {tbl}: {e}"))?;
            for r in rows.iter().skip(1) {
                let vals: Vec<String> = (0..cols.len())
                    .map(|i| {
                        r.get(i)
                            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                            .unwrap_or_default()
                    })
                    .collect();
                stmt.execute(rusqlite::params_from_iter(vals.iter()))
                    .map_err(|e| format!("insert row {tbl}: {e}"))?;
            }
        }
        // Index up to 4 likely lookup columns per sheet.
        let mut idx_count = 0usize;
        for col in &cols {
            if idx_count >= 4 {
                break;
            }
            let low = col.to_ascii_lowercase();
            if low.contains("code")
                || low.contains("kode")
                || low.contains("name")
                || low.contains("nama")
                || low.contains("city")
                || low.contains("kota")
                || low.contains("tarif")
                || low.contains("kelas")
                || low.contains("icd")
            {
                let _ = tx.execute(
                    &format!("CREATE INDEX \"idx_{tbl}_{idx_count}\" ON \"{tbl}\"(\"{col}\" COLLATE NOCASE)"),
                    [],
                );
                idx_count += 1;
            }
        }
        if first_table.is_none() {
            first_table = Some(tbl.clone());
        }
        let row_count = rows.len() - 1;
        let preview_cols = if cols.len() <= 10 {
            cols.join(", ")
        } else {
            format!("{}, … (+{} cols)", cols[..8].join(", "), cols.len() - 8)
        };
        summaries.push(format!("{tbl}({preview_cols}) [{row_count} rows]"));
    }

    if let Some(ref ft) = first_table {
        if ft != "data" {
            let _ = tx.execute(&format!("CREATE VIEW data AS SELECT * FROM \"{ft}\""), []);
        }
    }
    tx.commit().map_err(|e| format!("commit tables: {e}"))?;
    if summaries.is_empty() {
        return Err("no valid tables created".into());
    }
    Ok(summaries.join("; "))
}

fn validate_readonly_sql(sql: &str) -> Result<String, String> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err("SQL query cannot be empty".into());
    }
    if trimmed.contains(';') {
        return Err("only a single SELECT statement is allowed".into());
    }
    let up = trimmed.to_ascii_uppercase();
    if !(up.starts_with("SELECT ") || up.starts_with("WITH ")) {
        return Err("only read-only SELECT / WITH queries are allowed".into());
    }
    for kw in [
        "INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE ", "ATTACH ", "DETACH ", "PRAGMA ", "VACUUM",
        "REPLACE ", "REINDEX",
    ] {
        if up.contains(kw) {
            return Err(format!("forbidden SQL keyword: {}", kw.trim()));
        }
    }
    Ok(trimmed.to_string())
}

/// Generates `(auto_category, summary)` via Qwen4 so any general document is automatically
/// classified (e.g. Tarif RS, Polis, Master Provider, SOP, Kontrak, Keuangan, Teknis, Umum)
/// without requiring the user to pick a category manually.
async fn generate_doc_profile(
    name: &str,
    text: &str,
    chat_url: Option<&str>,
    api_key: Option<&str>,
) -> (Option<String>, String) {
    let snippet: String = text.chars().take(2400).collect();
    if let Some(url) = chat_url {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()
            .unwrap_or_default();
        let mut req = client
            .post(url)
            .header("X-Cmod-Priority", "batch")
            .json(&json!({
                "model": "default",
                "stream": false,
                "temperature": 0.0,
                "max_tokens": 110,
                "enable_thinking": false,
                "messages": [
                    {
                        "role": "user",
                        "content": format!(
                            "Klasifikasikan dokumen ini dan buat ringkasan 1 kalimat singkat (maks 25 kata, Bahasa Indonesia) yang menyebut nama resmi instansi/klien/RS (termasuk kepanjangan singkatan jika ada), tahun, dan isinya.\nFormat WAJIB persis 1 baris: KATEGORI | RINGKASAN\nPilihan KATEGORI: Tarif RS, Polis, Master Provider, SOP, Kontrak, Keuangan, Teknis, Umum.\n\nNama file: {name}\nCuplikan awal:\n{snippet}"
                        )
                    }
                ]
            }));
        if let Some(k) = api_key {
            req = req.header(header::AUTHORIZATION, format!("Bearer {k}"));
        }
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(j) = resp.json::<Value>().await {
                    if let Some(s) = j.pointer("/choices/0/message/content").and_then(Value::as_str) {
                        let clean = s.split_whitespace().collect::<Vec<_>>().join(" ");
                        if let Some((cat_raw, sum_raw)) = clean.split_once('|') {
                            let cat = cat_raw.trim().trim_matches('*').chars().take(32).collect::<String>();
                            let sum = sum_raw.trim().chars().take(260).collect::<String>();
                            if !sum.is_empty() {
                                let cat_opt = if !cat.is_empty() { Some(cat) } else { None };
                                return (cat_opt, sum);
                            }
                        } else if !clean.is_empty() && clean.len() <= 260 {
                            return (None, clean);
                        }
                    }
                }
            }
        }
    }
    let fallback = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("--- ") && l.len() >= 8)
        .map(|l| l.chars().take(160).collect())
        .unwrap_or_default();
    (None, fallback)
}

fn safe_ext(name: &str) -> String {
    let ext = name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_else(|| "bin".into());
    if ext.len() <= 10 && ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        ext
    } else {
        "bin".into()
    }
}

fn content_type_for(name: &str) -> &'static str {
    match safe_ext(name).as_str() {
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "txt" | "md" | "csv" | "tsv" | "log" | "sql" | "yaml" | "yml" => "text/plain; charset=utf-8",
        "json" | "jsonl" => "application/json; charset=utf-8",
        "html" | "htm" => "text/html; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn find_stored_file(dir: &Path, id: &str) -> Option<PathBuf> {
    let prefix = format!("{id}.");
    let rd = std::fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let fname = entry.file_name().to_string_lossy().into_owned();
        if fname.starts_with(&prefix) && entry.path().is_file() {
            return Some(entry.path());
        }
    }
    None
}

fn caller_info(headers: &HeaderMap) -> (String, String, bool) {
    let username = headers
        .get(crate::login::USER_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let role = headers
        .get(crate::login::ROLE_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let can_share = username.is_empty() || matches!(role.as_str(), "admin" | "sysadmin" | "manager");
    (username, role, can_share)
}

fn is_plain_text_ext(name: &str) -> bool {
    let ext = name
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "txt" | "md" | "markdown" | "csv" | "tsv" | "json" | "jsonl" | "yaml" | "yml" | "xml" | "html" | "htm" | "sql" | "log"
    )
}

fn delimited_sep(name: &str) -> Option<u8> {
    match name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref() {
        Some("csv") => Some(b','),
        Some("tsv") => Some(b'\t'),
        _ => None,
    }
}

/// Parses RFC-4180 CSV/TSV (handling quoted multi-line fields and escaped quotes) into compact,
/// column-labeled single-line records (`COL=VAL | COL2=VAL2`) grouped by row ranges so FTS5,
/// BGE-M3, and BGE-Reranker never lose column context or split rows mid-field.
fn format_delimited_records(raw: &str, delim: u8) -> Option<String> {
    let rows = parse_delimited_rows(raw, delim);
    if rows.len() < 2 {
        return None;
    }
    let headers: Vec<String> = rows[0]
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            let t = h.trim().trim_start_matches('\u{feff}');
            if t.is_empty() {
                format!("COL_{}", idx + 1)
            } else {
                t.to_string()
            }
        })
        .collect();
    if headers.len() < 2 {
        return None;
    }

    let mut out = String::with_capacity(raw.len().min(4 * 1024 * 1024));
    const ROWS_PER_SECTION: usize = 50;
    for (r_idx, r) in rows.iter().skip(1).enumerate() {
        if r_idx % ROWS_PER_SECTION == 0 {
            let start = r_idx + 1;
            let end = (r_idx + ROWS_PER_SECTION).min(rows.len() - 1);
            out.push_str(&format!("\n--- Rows {start}-{end} ---\n"));
        }
        let mut parts: Vec<String> = Vec::new();
        for (c_idx, val) in r.iter().enumerate() {
            let clean = val.split_whitespace().collect::<Vec<_>>().join(" ");
            if clean.is_empty() {
                continue;
            }
            let h = headers.get(c_idx).map(String::as_str).unwrap_or("COL");
            parts.push(format!("{h}={clean}"));
        }
        if !parts.is_empty() {
            out.push_str(&parts.join(" | "));
            out.push('\n');
        }
    }
    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

fn prepare_plain_text(name: &str, raw: String) -> (String, String, i64) {
    if let Some(delim) = delimited_sep(name) {
        if let Some(formatted) = format_delimited_records(&raw, delim) {
            let sections = formatted.matches("\n--- Rows ").count().max(1) as i64;
            let kind = if delim == b'\t' { "TSV" } else { "CSV" };
            return (kind.to_string(), formatted, sections);
        }
    }
    ("text".to_string(), raw, 1)
}

fn is_table_header(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 8 || t.len() > 240 {
        return false;
    }
    let low = t.to_ascii_lowercase();
    // Reject price rows (e.g., "Rp 450.000", "833.000", "465,000") and separator lines.
    if low.contains("rp ") || low.contains("rp.") || t.contains(".000") || t.contains(",000") {
        return false;
    }
    if t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ' | '=')) {
        return false;
    }
    if t.contains('|') {
        return low.contains("tarif")
            || low.contains("kelas")
            || low.contains("kls")
            || low.contains("tindakan")
            || low.contains("harga")
            || low.contains("kamar")
            || low.contains("uraian")
            || low.contains("layanan")
            || low.contains("biaya")
            || low.contains("vip");
    }
    // Space-aligned PDF table header (e.g. "No. Kode Deskripsi KELAS VVIP KELAS VIP KELAS I KELAS II KELAS III")
    // Keep keywords mutually non-overlapping so a single word like "pelayanan" or "vvip" only counts once.
    let keywords = [
        "kelas", "kls", "vip", "suite", "president", "utama", "standar",
        "tarif", "harga", "biaya", "jasa rs", "jasa dokter", "uraian", "tindakan",
        "layanan", "deskripsi", "kode", "rawat jalan", "rawat inap", "icu",
    ];
    let hits = keywords.iter().filter(|&&kw| low.contains(kw)).count();
    let digit_count = t.chars().filter(|c| c.is_ascii_digit()).count();
    hits >= 2 && digit_count <= 4
}

fn is_section_heading(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 5 || t.len() > 110 {
        return false;
    }
    if t.starts_with('#') {
        return true;
    }
    // Never treat a table column header as a section heading.
    if is_table_header(t) {
        return false;
    }
    // Reject numbered table item rows like "99  PELAYANAN PEMAKAIAN VENTILATOR" or "161 GIGI030003 ...".
    // Only allow Roman numerals ("I.", "II.") or Letter-dot ("A.", "F.5.") or unnumbered headings.
    if t.as_bytes()[0].is_ascii_digit() {
        let first_tok = t.split_whitespace().next().unwrap_or("");
        let is_dotted_section = first_tok.contains('.') && first_tok.len() <= 6 && !first_tok.ends_with(".000");
        if !is_dotted_section {
            return false;
        }
    }
    // Reject lines with price values or wide multi-column gaps.
    if t.contains('|') || t.contains("Rp") || t.contains(".000") || t.contains(",000") || t.contains("   ") {
        return false;
    }
    // Uppercase heading line (e.g., "TARIF RAWAT INAP", "POLI KLINIK GIGI", "F.5. CT-SCAN NON-CONTRAST")
    let letters: Vec<char> = t.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.len() >= 6 {
        let upper = letters.iter().filter(|c| c.is_uppercase()).count();
        let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
        if upper * 100 / letters.len() >= 85 && digits <= 4 {
            return true;
        }
    }
    false
}

/// Splits extracted document text into page-aware & header-aware overlapping chunks (~1,800 chars each),
/// preserving `--- Page N ---` / `--- Sheet ... ---` headers as `page_label` metadata and propagating
/// the latest section/table heading into continuation chunks for accurate tariff lookup.
pub fn chunk_text(text: &str) -> Vec<KbChunkInput> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut cur_label = String::from("Section 1");
    let mut cur_buf = String::new();

    for line in text.replace('\r', "").lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("--- ") && trimmed.ends_with(" ---") && trimmed.len() <= 120 {
            if !cur_buf.trim().is_empty() {
                sections.push((cur_label.clone(), std::mem::take(&mut cur_buf)));
            }
            cur_label = trimmed
                .trim_start_matches("---")
                .trim_end_matches("---")
                .trim()
                .to_string();
        } else {
            cur_buf.push_str(line);
            cur_buf.push('\n');
        }
    }
    if !cur_buf.trim().is_empty() {
        sections.push((cur_label, cur_buf));
    }

    let mut chunks = Vec::new();
    let mut last_heading: Option<String> = None;
    let mut last_table_header: Option<String> = None;

    for (label, body) in sections {
        let body = body.trim();
        if body.is_empty() {
            continue;
        }
        let lines: Vec<&str> = body.lines().collect();
        // Check if this page starts with a heading or its own table header.
        let page_has_leading_heading = lines.iter().take(4).any(|l| is_section_heading(l));
        let page_has_leading_tbl_hdr = lines.iter().take(6).any(|l| is_table_header(l));
        let mut cur_heading = last_heading.clone();
        let mut cur_table_hdr = if page_has_leading_heading || page_has_leading_tbl_hdr {
            None
        } else {
            last_table_header.clone()
        };

        if body.chars().count() <= CHUNK_TARGET_CHARS {
            let mut prefix = String::new();
            if !page_has_leading_heading {
                if let Some(ref h) = cur_heading {
                    if !body.contains(h.as_str()) {
                        prefix.push_str("[Bagian: ");
                        prefix.push_str(h);
                        prefix.push_str("]\n");
                    }
                }
            }
            if !page_has_leading_tbl_hdr {
                if let Some(ref th) = cur_table_hdr {
                    if !body.contains(th.as_str()) {
                        prefix.push_str("[Kolom: ");
                        prefix.push_str(th);
                        prefix.push_str("]\n");
                    }
                }
            }
            // Update running heading / table header from this page's lines.
            for l in &lines {
                if is_table_header(l) {
                    cur_table_hdr = Some(l.split_whitespace().collect::<Vec<_>>().join(" "));
                } else if is_section_heading(l) {
                    cur_heading = Some(l.trim().trim_start_matches('#').trim().to_string());
                    cur_table_hdr = None;
                }
            }
            last_heading = cur_heading;
            last_table_header = cur_table_hdr;

            let content = if prefix.is_empty() {
                body.to_string()
            } else {
                format!("{prefix}{body}")
            };
            chunks.push(KbChunkInput {
                page_label: label,
                content,
                embedding: None,
            });
            if chunks.len() >= MAX_CHUNKS_PER_DOC {
                break;
            }
            continue;
        }

        // Split long sections by line boundaries with overlap so table rows stay intact,
        // prepending active section + table column header to continuation chunks.
        let mut start = 0usize;
        while start < lines.len() && chunks.len() < MAX_CHUNKS_PER_DOC {
            let mut end = start;
            let mut acc_chars = 0usize;
            let chunk_heading = cur_heading.clone();
            let chunk_tbl_hdr = cur_table_hdr.clone();
            while end < lines.len() {
                let line_len = lines[end].chars().count() + 1;
                if acc_chars > 0 && acc_chars + line_len > CHUNK_TARGET_CHARS {
                    break;
                }
                if is_table_header(lines[end]) {
                    cur_table_hdr = Some(lines[end].split_whitespace().collect::<Vec<_>>().join(" "));
                } else if is_section_heading(lines[end]) {
                    cur_heading = Some(lines[end].trim().trim_start_matches('#').trim().to_string());
                    cur_table_hdr = None;
                }
                acc_chars += line_len;
                end += 1;
            }
            if end == start {
                let slice: String = lines[start].chars().take(CHUNK_TARGET_CHARS).collect();
                chunks.push(KbChunkInput {
                    page_label: label.clone(),
                    content: slice,
                    embedding: None,
                });
                start += 1;
                continue;
            }
            let body_slice = lines[start..end].join("\n");
            if !body_slice.trim().is_empty() {
                let mut prefix = String::new();
                if start > 0 || !page_has_leading_heading {
                    if let Some(ref h) = chunk_heading {
                        if !body_slice.contains(h.as_str()) {
                            prefix.push_str("[Bagian: ");
                            prefix.push_str(h);
                            prefix.push_str("]\n");
                        }
                    }
                    if let Some(ref th) = chunk_tbl_hdr {
                        if !body_slice.contains(th.as_str()) {
                            prefix.push_str("[Kolom: ");
                            prefix.push_str(th);
                            prefix.push_str("]\n");
                        }
                    }
                }
                chunks.push(KbChunkInput {
                    page_label: label.clone(),
                    content: if prefix.is_empty() {
                        body_slice
                    } else {
                        format!("{prefix}{body_slice}")
                    },
                    embedding: None,
                });
            }
            if end >= lines.len() {
                break;
            }
            // Step back a few lines for overlap.
            let mut ov_chars = 0usize;
            let mut next_start = end;
            while next_start > start + 1 && ov_chars < CHUNK_OVERLAP_CHARS {
                next_start -= 1;
                ov_chars += lines[next_start].chars().count() + 1;
            }
            start = if next_start > start { next_start } else { end };
        }
        last_heading = cur_heading;
        last_table_header = cur_table_hdr;
    }
    chunks
}

// ═════════════════════════════ HTTP Handlers ═════════════════════════════

/// Parses IDR price token (e.g. "833.000", "1.463.000", "465,000", "Rp850.000") into integer rupiah.
fn parse_idr_price(tok: &str) -> Option<i64> {
    let t = tok
        .trim()
        .trim_start_matches("Rp.")
        .trim_start_matches("Rp")
        .trim_start_matches("rp.")
        .trim_start_matches("rp")
        .trim_end_matches(",-")
        .trim_end_matches(".-")
        .trim_end_matches(",00")
        .trim_end_matches(".00")
        .trim();
    if t.len() < 5 || t.len() > 14 {
        return None;
    }
    if !t.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',') {
        return None;
    }
    let has_sep = t.contains('.') || t.contains(',');
    if !has_sep {
        return None;
    }
    // Must end with 3 digits after last separator (e.g. ".000" or ".500" or ",000").
    let last_sep = t.rfind(|c| c == '.' || c == ',')?;
    if t.len() - last_sep - 1 != 3 {
        return None;
    }
    let digits: String = t.chars().filter(|c| c.is_ascii_digit()).collect();
    let val = digits.parse::<i64>().ok()?;
    if (5_000..=500_000_000).contains(&val) {
        Some(val)
    } else {
        None
    }
}

fn parse_class_columns(header: &str) -> Vec<String> {
    let low = header.to_ascii_lowercase();
    let mut cols = Vec::new();
    let candidates = [
        ("president suite", "President Suite"),
        ("junior suite", "Junior Suite"),
        ("s vip", "SVIP"),
        ("svip", "SVIP"),
        ("vvip", "VVIP"),
        ("vip", "VIP"),
        ("kelas utama", "Kelas Utama"),
        ("utama", "Utama"),
        ("kelas i", "Kelas 1"),
        ("kelas 1", "Kelas 1"),
        ("kls i", "Kelas 1"),
        ("kls 1", "Kelas 1"),
        ("kelas ii", "Kelas 2"),
        ("kelas 2", "Kelas 2"),
        ("kls ii", "Kelas 2"),
        ("kls 2", "Kelas 2"),
        ("kelas iii", "Kelas 3"),
        ("kelas 3", "Kelas 3"),
        ("kls iii", "Kelas 3"),
        ("kls 3", "Kelas 3"),
        ("jasa rs", "Jasa RS"),
        ("jasa dokter", "Jasa Dokter"),
        ("rawat jalan", "Rawat Jalan"),
        ("icu", "ICU"),
    ];
    let mut found: Vec<(usize, String)> = Vec::new();
    for (pat, label) in candidates {
        if let Some(pos) = low.find(pat) {
            if !found.iter().any(|(_, l)| l == label) {
                found.push((pos, label.to_string()));
            }
        }
    }
    found.sort_by_key(|(pos, _)| *pos);
    for (_, l) in found {
        cols.push(l);
    }
    cols
}

fn clean_hospital_label(doc_name: &str, summary: &str) -> String {
    if !summary.is_empty() {
        // Look for "RS ..." or "Siloam ..." or "PHPC" inside the 1-line summary.
        for marker in ["Rumah Sakit ", "RSAB ", "RSU ", "RSIJ ", "RSI ", "RS ", "Siloam Hospitals ", "Siloam Hospital "] {
            if let Some(pos) = summary.find(marker) {
                let tail = &summary[pos..];
                let end = tail
                    .find(|c| matches!(c, ',' | '.' | '(' | ';'))
                    .or_else(|| tail.find(" tahun"))
                    .or_else(|| tail.find(" Tahun"))
                    .or_else(|| tail.find(" Nomor"))
                    .or_else(|| tail.find(" berisi"))
                    .or_else(|| tail.find(" yang"))
                    .unwrap_or(tail.len());
                let name = tail[..end].trim();
                if name.len() >= 5 && name.len() <= 65 {
                    return name.to_string();
                }
            }
        }
    }
    doc_name
        .trim_end_matches(".pdf")
        .trim_end_matches(".PDF")
        .chars()
        .take(65)
        .collect()
}

/// Deterministically extracts structured tariff rows `(hospital, section, code, item_name, class_name, price, page_label)`
/// from `Tarif RS` document chunks so `kb_query_tariffs` can run exact SQL analytics across all hospitals.
pub fn extract_tariff_rows_from_chunks(
    doc_name: &str,
    summary: &str,
    chunks: &[KbChunkInput],
) -> Vec<KbTariffInput> {
    let hospital = clean_hospital_label(doc_name, summary);
    let mut out = Vec::new();
    let mut cur_section = String::new();
    let mut cur_classes: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<(String, String, i64)> = std::collections::HashSet::new();

    for ch in chunks {
        for raw_line in ch.content.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("[Bagian: ").and_then(|s| s.strip_suffix(']')) {
                cur_section = rest.trim().to_string();
                continue;
            }
            if let Some(rest) = line.strip_prefix("[Kolom: ").and_then(|s| s.strip_suffix(']')) {
                let cls = parse_class_columns(rest);
                if !cls.is_empty() {
                    cur_classes = cls;
                }
                continue;
            }
            if is_table_header(line) {
                let cls = parse_class_columns(line);
                if !cls.is_empty() {
                    cur_classes = cls;
                }
                continue;
            }
            if is_section_heading(line) {
                cur_section = line.trim_start_matches('#').trim().to_string();
                continue;
            }

            // Parse tokens: split on whitespace / '|' and extract trailing/inline IDR prices.
            let tokens: Vec<&str> = line
                .split(|c: char| c.is_whitespace() || c == '|')
                .filter(|t| !t.is_empty())
                .collect();
            if tokens.len() < 2 {
                continue;
            }
            let mut prices: Vec<(usize, i64)> = Vec::new();
            for (idx, tok) in tokens.iter().enumerate() {
                if let Some(p) = parse_idr_price(tok) {
                    prices.push((idx, p));
                }
            }
            if prices.is_empty() {
                continue;
            }
            let first_price_idx = prices[0].0;
            if first_price_idx == 0 {
                continue;
            }
            let mut name_start = 0usize;
            let mut code = String::new();
            // Skip leading row number like "161" or "18."
            if tokens[0].trim_end_matches('.').bytes().all(|b| b.is_ascii_digit()) && first_price_idx >= 2 {
                name_start = 1;
            }
            // Detect alphanumeric procedure code like "GIGI030003" or "RAD183" or "GB1.000001"
            if name_start < first_price_idx
                && tokens[name_start].len() >= 4
                && tokens[name_start].len() <= 16
                && tokens[name_start].bytes().any(|b| b.is_ascii_digit())
                && tokens[name_start].bytes().any(|b| b.is_ascii_alphabetic())
                && first_price_idx > name_start + 1
            {
                code = tokens[name_start].to_string();
                name_start += 1;
            }
            let item_name = tokens[name_start..first_price_idx]
                .join(" ")
                .trim_matches(|c: char| matches!(c, '-' | ':' | '|' | ' '))
                .to_string();
            if item_name.len() < 3 || item_name.len() > 140 {
                continue;
            }

            for (p_idx, (_, price)) in prices.iter().enumerate() {
                let class_name = if !cur_classes.is_empty() && p_idx < cur_classes.len() {
                    cur_classes[p_idx].clone()
                } else if prices.len() == 1 {
                    "Standar".to_string()
                } else {
                    format!("Kolom {}", p_idx + 1)
                };
                let dedup_key = (item_name.to_ascii_lowercase(), class_name.clone(), *price);
                if seen.insert(dedup_key) {
                    out.push(KbTariffInput {
                        hospital: hospital.clone(),
                        section: cur_section.clone(),
                        code: code.clone(),
                        item_name: item_name.clone(),
                        class_name,
                        price: *price,
                        page_label: ch.page_label.clone(),
                    });
                }
                if out.len() >= 50_000 {
                    return out;
                }
            }
        }
    }
    out
}

/// Auto-classifies a document into a concise category for filtered Knowledge Base retrieval.
pub fn infer_category(name: &str, summary: &str, table_info: &str) -> String {
    let hay = format!("{} {}", name, summary).to_ascii_lowercase();
    if hay.contains("provider") || (!table_info.is_empty() && hay.contains("master")) {
        "Master Provider".to_string()
    } else if hay.contains("tarif") || hay.contains("schedule of fees") || hay.contains("harga") || hay.contains("biaya") {
        "Tarif RS".to_string()
    } else if hay.contains("polis") || hay.contains("pengecualian") || hay.contains("exclusion") || hay.contains("policy") || hay.contains("klaim") {
        "Polis".to_string()
    } else if hay.contains("sop") || hay.contains("prosedur") || hay.contains("panduan") || hay.contains("pedoman") {
        "SOP".to_string()
    } else {
        "Umum".to_string()
    }
}

fn build_embed_passage(name: &str, summary: &str, page_label: &str, content: &str) -> String {
    if summary.is_empty() {
        format!("{name} ({page_label}): {content}")
    } else {
        format!("{name} ({page_label}) — {summary}: {content}")
    }
}

/// `GET /studio/v1/knowledge/status`
pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let (_, _, can_share) = caller_info(&headers);
    let expected_bytes = s.embed.config.expected_blob_bytes();
    let (ram_vectors, ram_bytes, ram_loaded) = s.embed.vec_cache.stats();
    let ram_mb = (ram_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0;
    let Some(db) = s.db.clone() else {
        return Ok(Json(json!({
            "enabled": false,
            "docs_count": 0,
            "chunks_count": 0,
            "embedded_chunks": 0,
            "vector_enabled": s.embed.config.enabled,
            "vector_ready": s.embed.config.is_ready(),
            "embed_model": s.embed.config.model_name,
            "embed_device": s.embed.device_label(),
            "reranker_enabled": s.embed.rerank.config.enabled,
            "reranker_ready": s.embed.rerank.config.is_ready(),
            "reranker_model": s.embed.rerank.config.model_name,
            "ram_vectors": ram_vectors,
            "ram_mb": ram_mb,
            "ram_loaded": ram_loaded,
            "can_share": can_share,
        })));
    };
    let db_t = db.clone();
    let t_t = tenant.clone();
    let ((docs_count, chunks_count, embedded_chunks), tariffs_count) = tokio::task::spawn_blocking(move || {
        let counts = db.kb_counts(&tenant, expected_bytes)?;
        let tariffs = db_t.kb_tariff_count(&t_t).unwrap_or(0);
        Ok::<_, anyhow::Error>((counts, tariffs))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    Ok(Json(json!({
        "enabled": true,
        "docs_count": docs_count,
        "chunks_count": chunks_count,
        "embedded_chunks": embedded_chunks,
        "tariffs_count": tariffs_count,
        "vector_enabled": s.embed.config.enabled,
        "vector_ready": s.embed.config.is_ready(),
        "embed_model": s.embed.config.model_name,
        "embed_device": s.embed.device_label(),
        "reranker_enabled": s.embed.rerank.config.enabled,
        "reranker_ready": s.embed.rerank.config.is_ready(),
        "reranker_model": s.embed.rerank.config.model_name,
        "ram_vectors": ram_vectors,
        "ram_mb": ram_mb,
        "ram_loaded": ram_loaded,
        "can_share": can_share,
    })))
}

/// `GET /studio/v1/knowledge/docs`
pub async fn list_docs(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let (_, _, can_share) = caller_info(&headers);
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let docs = tokio::task::spawn_blocking(move || db.kb_list_docs(&tenant))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    Ok(Json(json!({ "docs": docs, "can_share": can_share })))
}

#[derive(Deserialize)]
pub struct UploadQuery {
    name: String,
    #[serde(default)]
    shared: Option<bool>,
    #[serde(default)]
    vision_ocr: Option<bool>,
    #[serde(default)]
    category: Option<String>,
}

fn local_engine_chat_url(headers: &HeaderMap) -> String {
    if let Ok(u) = std::env::var("CMOD_VISION_OCR_URL") {
        let t = u.trim().trim_end_matches('/');
        if !t.is_empty() {
            return if t.ends_with("/v1/chat/completions") {
                t.to_string()
            } else {
                format!("{t}/v1/chat/completions")
            };
        }
    }
    let port = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.rsplit_once(':'))
        .and_then(|(_, p)| p.parse::<u16>().ok())
        .unwrap_or(8797);
    format!("http://127.0.0.1:{port}/v1/chat/completions")
}

async fn vision_ocr_page(
    client: &reqwest::Client,
    chat_url: &str,
    api_key: Option<&str>,
    data_url: &str,
    page: u64,
) -> Result<String, String> {
    let mut req = client
        .post(chat_url)
        .header("X-Cmod-Priority", "batch")
        .json(&json!({
            "model": "default",
            "stream": false,
            "temperature": 0.0,
            "max_tokens": 4096,
            "enable_thinking": false,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Transcribe ALL text, numbers, codes, and tables from this document page verbatim as clean Markdown. Preserve every table row, column, and price accurately. Output only the transcribed content with no commentary."
                        },
                        {
                            "type": "image_url",
                            "image_url": { "url": data_url }
                        }
                    ]
                }
            ]
        }));
    if let Some(k) = api_key {
        req = req.header(header::AUTHORIZATION, format!("Bearer {k}"));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("vision OCR page {page} request failed: {e}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("vision OCR page {page} HTTP {st}: {body}"));
    }
    let j: Value = resp.json().await.map_err(|e| format!("vision OCR json: {e}"))?;
    let content = j
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    Ok(content)
}

/// `POST /studio/v1/knowledge/upload?name=...&shared=false&vision_ocr=false`
/// Runs extraction, OCR (auto Qwen4 Vision for PDFs > 10 pages or when `vision_ocr=true`),
/// chunking, and ONNX embedding in a background job so large scanned PDFs never time out.
pub async fn upload(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Query(q): Query<UploadQuery>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let (username, _, can_share) = caller_info(&headers);
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    if body.is_empty() {
        return Err(ApiError::bad_request("empty file"));
    }
    if body.len() > MAX_DOC_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("document is larger than {} MB", MAX_DOC_BYTES >> 20),
        ));
    }
    let name = q.name.trim().to_string();
    if name.is_empty() || name.len() > 360 {
        return Err(ApiError::bad_request("invalid document name"));
    }
    let shared = q.shared.unwrap_or(false) && can_share;
    let force_vision = q.vision_ocr.unwrap_or(false);
    let cat_override = q
        .category
        .map(|c| c.trim().chars().take(40).collect::<String>())
        .filter(|c| !c.is_empty() && !c.eq_ignore_ascii_case("auto"));
    let chat_url = local_engine_chat_url(&headers);

    // Fast path for tiny plain text files (<= 16 KB): process synchronously in milliseconds.
    if is_plain_text_ext(&name) && body.len() <= 16 * 1024 {
        let raw = String::from_utf8_lossy(&body).into_owned();
        if raw.trim().is_empty() {
            return Err(ApiError::bad_request("document has no text"));
        }
        let (kind, text, units) = prepare_plain_text(&name, raw);
        let doc = finish_ingest(
            &s,
            db,
            tenant,
            username,
            name,
            kind,
            text,
            units,
            0,
            shared,
            &body,
            None,
            Some(&chat_url),
            cat_override,
        )
        .await?;
        return Ok(Json(json!({ "ok": true, "doc": doc.0, "embedded_chunks": doc.1 })));
    }

    // Spawn background job for large CSV/text, PDF, Office, and scanned image ingestion with live progress.
    let job_id = format!("job_{}", &new_doc_id()[3..]);
    let job = KbJob {
        id: job_id.clone(),
        tenant: tenant.clone(),
        name: name.clone(),
        stage: "Menunggu antrean…".into(),
        done_pages: 0,
        total_pages: 0,
        finished: false,
        error: None,
        doc_id: None,
        updated_ms: now_ms(),
    };
    if let Ok(mut map) = jobs_store().lock() {
        map.insert(job_id.clone(), job);
    }

    let s_bg = Arc::clone(&s);
    let job_id_bg = job_id.clone();
    let name_bg = name.clone();
    tokio::spawn(async move {
        let _permit = ingest_semaphore().acquire().await;
        update_job(&job_id_bg, |j| j.stage = "Mengekstrak dokumen…".into());
        let res = if is_plain_text_ext(&name_bg) {
            let raw = String::from_utf8_lossy(&body).into_owned();
            if raw.trim().is_empty() {
                Err("document has no text".to_string())
            } else {
                let (kind, text, units) = prepare_plain_text(&name_bg, raw);
                finish_ingest(
                    &s_bg,
                    db,
                    tenant,
                    username,
                    name_bg,
                    kind,
                    text,
                    units,
                    0,
                    shared,
                    &body,
                    Some(&job_id_bg),
                    Some(&chat_url),
                    cat_override,
                )
                .await
                .map_err(|e| e.message().to_string())
            }
        } else {
            run_rich_ingest(
                &s_bg,
                db,
                tenant,
                username,
                name_bg,
                shared,
                force_vision,
                chat_url,
                body,
                &job_id_bg,
                cat_override,
            )
            .await
        };
        match res {
            Ok((doc, embedded)) => {
                update_job(&job_id_bg, |j| {
                    j.stage = format!("Selesai ({} chunks, {} vector)", doc.chunk_count, embedded);
                    j.doc_id = Some(doc.id);
                    j.finished = true;
                });
            }
            Err(e) => {
                update_job(&job_id_bg, |j| {
                    j.stage = "Gagal".into();
                    j.error = Some(e);
                    j.finished = true;
                });
            }
        }
    });

    Ok(Json(json!({ "ok": true, "queued": true, "job_id": job_id, "name": name })))
}

#[allow(clippy::too_many_arguments)]
async fn run_rich_ingest(
    s: &Studio,
    db: Arc<crate::db::Db>,
    tenant: String,
    username: String,
    name: String,
    shared: bool,
    force_vision: bool,
    chat_url: String,
    body: Bytes,
    job_id: &str,
    category_override: Option<String>,
) -> Result<(KbDocRow, usize), String> {
    let is_pdf = name.to_ascii_lowercase().ends_with(".pdf");
    let pdf_pages = if is_pdf {
        let b = body.clone();
        tokio::task::spawn_blocking(move || docs::pdf_page_count(&b))
            .await
            .unwrap_or(0)
    } else {
        0
    };
    // Auto-use Qwen4 Vision OCR for long PDFs (> 10 pages) or when explicitly requested.
    let use_vision = force_vision || (is_pdf && pdf_pages > KB_AUTO_VISION_MIN_PAGES);
    let max_vis = kb_max_vision_pages();
    if pdf_pages > 0 {
        update_job(job_id, |j| {
            j.total_pages = pdf_pages;
            j.stage = if use_vision {
                format!("Menyiapkan Vision OCR (Qwen4) untuk {pdf_pages} halaman…")
            } else {
                format!("Mengekstrak {pdf_pages} halaman…")
            };
        });
    }

    let disabled_ocr = crate::ocr::OcrEngine::new(crate::ocr::OcrConfig {
        enabled: false,
        ..Default::default()
    });
    let ocr_ref = if use_vision { &disabled_ocr } else { s.ocr.as_ref() };
    let extracted = docs::extract_json(ocr_ref, name.clone(), body.to_vec(), KB_MAX_CHARS, max_vis)
        .await
        .map_err(|e| e.message().to_string())?;

    let mut text = extracted["text"].as_str().unwrap_or("").to_string();
    let kind = extracted["kind"].as_str().unwrap_or("document").to_string();
    let units = extracted["units"].as_i64().unwrap_or(1);
    let mut ocr_pages = extracted["ocr_pages"].as_i64().unwrap_or(0);

    if let Some(imgs) = extracted.get("images").and_then(Value::as_array) {
        if !imgs.is_empty() {
            let total = imgs.len().min(max_vis);
            update_job(job_id, |j| {
                j.total_pages = total;
                j.done_pages = 0;
                j.stage = format!("Vision OCR (Qwen4): 0/{total} halaman…");
            });
            let api_key = s.api_keys.first().map(String::as_str);
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .map_err(|e| e.to_string())?;
            let mut vision_sections = Vec::new();
            for (idx, im) in imgs.iter().take(max_vis).enumerate() {
                let page = im.get("page").and_then(Value::as_u64).unwrap_or((idx + 1) as u64);
                let Some(data_url) = im.get("data_url").and_then(Value::as_str) else {
                    continue;
                };
                match vision_ocr_page(&client, &chat_url, api_key, data_url, page).await {
                    Ok(md) if !md.is_empty() => {
                        vision_sections.push(format!("--- Page {page} (Vision OCR) ---\n{md}"));
                        ocr_pages += 1;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::warn!(doc = %name, page = page, error = %e, "cmod-studio: Qwen4 Vision OCR failed");
                        break;
                    }
                }
                update_job(job_id, |j| {
                    j.done_pages = idx + 1;
                    j.stage = format!("Vision OCR (Qwen4): {}/{total} halaman…", idx + 1);
                });
            }
            if !vision_sections.is_empty() {
                let cleaned: Vec<&str> = text
                    .lines()
                    .filter(|l| !l.contains("attached as image (page "))
                    .collect();
                text = cleaned.join("\n");
                for sec in vision_sections {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&sec);
                }
            }
        }
    }

    if text.trim().is_empty() {
        return Err("could not extract searchable text from this document".into());
    }
    finish_ingest(
        s,
        db,
        tenant,
        username,
        name,
        kind,
        text,
        units,
        ocr_pages,
        shared,
        &body,
        Some(job_id),
        Some(&chat_url),
        category_override,
    )
    .await
    .map_err(|e| e.message().to_string())
}

#[allow(clippy::too_many_arguments)]
async fn finish_ingest(
    s: &Studio,
    db: Arc<crate::db::Db>,
    tenant: String,
    username: String,
    name: String,
    kind: String,
    text: String,
    units: i64,
    ocr_pages: i64,
    shared: bool,
    body: &Bytes,
    job_id: Option<&str>,
    chat_url: Option<&str>,
    category_override: Option<String>,
) -> ApiResult<(KbDocRow, usize)> {
    let chars = text.chars().count() as i64;
    let mut chunks = chunk_text(&text);
    if chunks.is_empty() {
        return Err(ApiError::bad_request("no searchable chunks extracted"));
    }
    // Generate concise 1-line document identity profile & auto-category FIRST so both contextual
    // embeddings and FTS5 include the official entity name & abbreviations.
    let (ai_cat, summary) = generate_doc_profile(&name, &text, chat_url, s.api_keys.first().map(String::as_str)).await;

    let mut embedded_count = 0usize;
    let mut embedded_vecs: Vec<Option<Vec<f32>>> = vec![None; chunks.len()];
    if s.embed.config.enabled {
        let total_chunks = chunks.len();
        let dev = s.embed.device_label();
        let mname = s.embed.config.model_name.clone();
        if let Some(jid) = job_id {
            update_job(jid, |j| {
                j.done_pages = 0;
                j.total_pages = total_chunks;
                j.stage = format!("Embedding {mname} ({dev}): 0/{total_chunks} chunks…");
            });
        }
        const EMBED_UI_STEP: usize = 32;
        for (batch_idx, chunk_slice) in chunks.chunks_mut(EMBED_UI_STEP).enumerate() {
            let base_i = batch_idx * EMBED_UI_STEP;
            let passages: Vec<String> = chunk_slice
                .iter()
                .map(|c| build_embed_passage(&name, &summary, &c.page_label, &c.content))
                .collect();
            match s.embed.embed_passages(&passages).await {
                Ok(vecs) => {
                    for (j, (ch, v)) in chunk_slice.iter_mut().zip(vecs.into_iter()).enumerate() {
                        ch.embedding = Some(embed::vec_to_blob(&v));
                        embedded_vecs[base_i + j] = Some(v);
                        embedded_count += 1;
                    }
                }
                Err(e) => {
                    tracing::warn!(doc = %name, error = %e, "cmod-studio: embedding failed on upload, saved FTS5-only");
                    break;
                }
            }
            if let Some(jid) = job_id {
                let dev_now = s.embed.device_label();
                update_job(jid, |j| {
                    j.done_pages = embedded_count;
                    j.total_pages = total_chunks;
                    j.stage = format!("Embedding {mname} ({dev_now}): {embedded_count}/{total_chunks} chunks…");
                });
            }
        }
    }
    let doc_id = new_doc_id();
    let files_dir = kb_files_dir(s);
    let stored_path = files_dir.join(format!("{doc_id}.{}", safe_ext(&name)));
    if tokio::fs::create_dir_all(&files_dir).await.is_ok() {
        if let Err(e) = tokio::fs::write(&stored_path, body).await {
            tracing::warn!(path = %stored_path.display(), error = %e, "cmod-studio: failed to store original KB file");
        }
    }

    // Build dedicated read-only SQLite table for CSV, TSV, and Excel files so kb_query_table
    // can run exact SQL queries (COUNT, WHERE, JOIN-like lookups, ORDER BY) in <5ms.
    let ext = safe_ext(&name);
    let table_info = if matches!(ext.as_str(), "csv" | "tsv" | "xlsx" | "xls" | "ods") {
        let tpath = kb_tables_dir(s).join(format!("{doc_id}.sqlite"));
        let b_clone = body.clone();
        let ext_clone = ext.clone();
        tokio::task::spawn_blocking(move || {
            let sheets = match ext_clone.as_str() {
                "csv" => vec![("data".to_string(), parse_delimited_rows(&String::from_utf8_lossy(&b_clone), b','))],
                "tsv" => vec![("data".to_string(), parse_delimited_rows(&String::from_utf8_lossy(&b_clone), b'\t'))],
                _ => extract_all_excel_sheets(&b_clone),
            };
            build_sqlite_tables_from_sheets(&tpath, &sheets).unwrap_or_default()
        })
        .await
        .unwrap_or_default()
    } else {
        String::new()
    };

    let category = category_override
        .or(ai_cat)
        .unwrap_or_else(|| infer_category(&name, &summary, &table_info));

    let tariff_rows = if category == "Tarif RS" {
        extract_tariff_rows_from_chunks(&name, &summary, &chunks)
    } else {
        Vec::new()
    };

    let doc = KbDocRow {
        id: doc_id.clone(),
        tenant: tenant.clone(),
        owner: if username.is_empty() { "api".into() } else { username },
        name,
        kind,
        shared,
        units,
        chars,
        chunk_count: chunks.len() as i64,
        ocr_pages,
        created: now_ms(),
        summary,
        table_info,
        category: category.clone(),
    };
    let doc_ret = doc.clone();
    let db_tar = db.clone();
    let did_tar = doc_id.clone();
    let ten_tar = tenant.clone();
    let inserted_pks = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<i64>> {
        let pks = db.kb_insert_doc(&doc, &chunks)?;
        if !tariff_rows.is_empty() {
            let _ = db_tar.kb_replace_tariffs(&did_tar, &ten_tar, shared, &tariff_rows);
        }
        Ok(pks)
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    // Write-through: immediately mirror newly embedded vectors into the in-memory f16 RAM cache.
    for (pk, vec_opt) in inserted_pks.into_iter().zip(embedded_vecs.into_iter()) {
        if let Some(v) = vec_opt {
            s.embed
                .vec_cache
                .upsert_f32(pk, doc_id.clone(), tenant.clone(), shared, category.clone(), &v);
        }
    }
    Ok((doc_ret, embedded_count))
}

#[derive(Deserialize)]
pub struct SearchReq {
    query: String,
    #[serde(default)]
    doc_id: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

/// Merges FTS5 BM25 hits and Vector cosine-similarity hits using Reciprocal Rank Fusion (RRF).
fn merge_rrf(fts_hits: Vec<KbSearchHit>, vec_hits: Vec<KbSearchHit>, limit: usize) -> Vec<KbSearchHit> {
    if vec_hits.is_empty() {
        return fts_hits.into_iter().take(limit).collect();
    }
    if fts_hits.is_empty() {
        return vec_hits.into_iter().take(limit).collect();
    }
    const K: f64 = 60.0;
    let mut map: HashMap<(String, i64), (f64, KbSearchHit)> = HashMap::new();
    for (rank, h) in fts_hits.into_iter().enumerate() {
        let key = (h.doc_id.clone(), h.chunk_idx);
        let rrf = 1.0 / (K + (rank + 1) as f64);
        map.entry(key)
            .and_modify(|(s, _)| *s += rrf)
            .or_insert((rrf, h));
    }
    for (rank, h) in vec_hits.into_iter().enumerate() {
        let key = (h.doc_id.clone(), h.chunk_idx);
        let rrf = 1.0 / (K + (rank + 1) as f64);
        map.entry(key)
            .and_modify(|(s, _)| *s += rrf)
            .or_insert((rrf, h));
    }
    let mut merged: Vec<(f64, KbSearchHit)> = map.into_values().collect();
    merged.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    merged
        .into_iter()
        .take(limit)
        .map(|(score, mut h)| {
            h.score = score;
            h
        })
        .collect()
}

fn diversify_by_doc(ranked: Vec<KbSearchHit>, limit: usize) -> Vec<KbSearchHit> {
    if ranked.len() <= 1 || limit == 0 {
        return ranked.into_iter().take(limit).collect();
    }
    // Group hits by doc_id while preserving doc ordering by each doc's highest-scoring hit.
    let mut doc_order: Vec<String> = Vec::new();
    let mut buckets: HashMap<String, std::collections::VecDeque<KbSearchHit>> = HashMap::new();
    for h in ranked {
        if !buckets.contains_key(&h.doc_id) {
            doc_order.push(h.doc_id.clone());
        }
        buckets.entry(h.doc_id.clone()).or_default().push_back(h);
    }
    if doc_order.len() <= 1 {
        return buckets
            .into_values()
            .next()
            .map(|q| q.into_iter().take(limit).collect())
            .unwrap_or_default();
    }
    // Round-robin across documents so every matching hospital/document gets representation
    // in a single kb_search call instead of one document hogging all slots.
    let mut out = Vec::with_capacity(limit);
    while out.len() < limit {
        let mut progressed = false;
        for doc_id in &doc_order {
            if out.len() >= limit {
                break;
            }
            if let Some(q) = buckets.get_mut(doc_id) {
                if let Some(hit) = q.pop_front() {
                    out.push(hit);
                    progressed = true;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    out
}

/// `POST /studio/v1/knowledge/search` — Hybrid Search (FTS5 BM25 + Local ONNX Vector RRF).
pub async fn search(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<SearchReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let query = req.query.trim().to_string();
    if query.is_empty() {
        return Err(ApiError::bad_request("query cannot be empty"));
    }
    let doc_id = req.doc_id.map(|d| d.trim().to_string()).filter(|d| !d.is_empty());
    let category = req.category.map(|c| c.trim().to_string()).filter(|c| !c.is_empty());
    let limit = req.limit.unwrap_or(8).clamp(1, 20);
    let cand_limit = if doc_id.is_none() {
        (limit * 6).clamp(36, 60)
    } else {
        (limit * 3).clamp(16, 32)
    };

    let q_vec = if s.embed.config.enabled {
        match s.embed.embed_query(&query).await {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::debug!(error = %e, "cmod-studio: vector query embed skipped, using FTS5 only");
                None
            }
        }
    } else {
        None
    };

    let has_vec = q_vec.is_some();
    let rerank_on = s.embed.rerank.config.enabled;
    let pool_limit = if rerank_on {
        (limit * 4).clamp(32, 48)
    } else if doc_id.is_none() {
        cand_limit
    } else {
        limit
    };
    let doc_filter = doc_id.clone();
    let cat_filter = category.clone();
    let q_for_db = query.clone();
    let embed_for_ram = Arc::clone(&s.embed);
    let (candidates, ram_hit) = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<KbSearchHit>, bool)> {
        let fts_hits = db.kb_search_filtered(&tenant, &q_for_db, doc_filter.as_deref(), cat_filter.as_deref(), cand_limit)?;
        let (vec_hits, from_ram) = if let Some(ref v) = q_vec {
            if let Some(pks) = embed_for_ram
                .vec_cache
                .search(&tenant, v, doc_filter.as_deref(), cat_filter.as_deref(), cand_limit)
            {
                (db.kb_fetch_chunks_by_pks(&pks)?, true)
            } else {
                (db.kb_search_vector(&tenant, v, doc_filter.as_deref(), cand_limit)?, false)
            }
        } else {
            (Vec::new(), false)
        };
        Ok((merge_rrf(fts_hits, vec_hits, pool_limit), from_ram))
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let mut reranked = false;
    let ranked = if rerank_on && candidates.len() > 1 {
        let passages: Vec<String> = candidates
            .iter()
            .map(|h| format!("{} ({}): {}", h.doc_name, h.page_label, h.content))
            .collect();
        match s.embed.rerank.score_pairs(&query, &passages).await {
            Ok(scores) if scores.len() == candidates.len() => {
                reranked = true;
                let mut pairs: Vec<(f32, KbSearchHit)> = scores
                    .into_iter()
                    .zip(candidates.into_iter())
                    .map(|(sc, mut h)| {
                        h.score = sc as f64;
                        (sc, h)
                    })
                    .collect();
                pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                // Drop low-relevance noise (< 0.08), while keeping at least top 2 hits as safety net.
                let filtered: Vec<KbSearchHit> = pairs
                    .iter()
                    .filter(|(sc, _)| *sc >= 0.08)
                    .map(|(_, h)| h.clone())
                    .collect();
                if filtered.len() >= 2 {
                    filtered
                } else {
                    pairs.into_iter().take(2).map(|(_, h)| h).collect()
                }
            }
            Ok(_) => candidates,
            Err(e) => {
                tracing::debug!(error = %e, "cmod-studio: reranker skipped, falling back to RRF");
                candidates
            }
        }
    } else {
        candidates
    };

    let hits = if doc_id.is_none() {
        diversify_by_doc(ranked, limit)
    } else {
        ranked.into_iter().take(limit).collect()
    };

    let mode = match (has_vec, reranked, ram_hit) {
        (true, true, true) => "hybrid+rerank(ram)",
        (true, true, false) => "hybrid+rerank",
        (true, false, true) => "hybrid(ram)",
        (true, false, false) => "hybrid",
        (false, true, _) => "fts5+rerank",
        (false, false, _) => "fts5",
    };

    Ok(Json(json!({
        "mode": mode,
        "hits": hits,
    })))
}

/// `POST /studio/v1/knowledge/reindex` — embeds any existing chunks missing a matching vector BLOB
/// in a background job with live progress tracking.
pub async fn reindex(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    if !s.embed.config.enabled {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable_error",
            "local embedding engine is disabled",
        ));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let expected_bytes = s.embed.config.expected_blob_bytes();
    let db_c = db.clone();
    let t_c = tenant.clone();
    let (_, total_chunks, already_emb) = tokio::task::spawn_blocking(move || db_c.kb_counts(&t_c, expected_bytes))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let missing_est = (total_chunks - already_emb).max(0) as usize;
    if missing_est == 0 {
        return Ok(Json(json!({ "ok": true, "queued": false, "embedded": 0 })));
    }

    let job_id = format!("job_{}", &new_doc_id()[3..]);
    let mname = s.embed.config.model_name.clone();
    let dev = s.embed.device_label();
    let job = KbJob {
        id: job_id.clone(),
        tenant: tenant.clone(),
        name: format!("Reindex {mname}"),
        stage: format!("Embedding {mname} ({dev}): 0/{missing_est} chunks…"),
        done_pages: 0,
        total_pages: missing_est,
        finished: false,
        error: None,
        doc_id: None,
        updated_ms: now_ms(),
    };
    if let Ok(mut map) = jobs_store().lock() {
        map.insert(job_id.clone(), job);
    }

    let s_bg = Arc::clone(&s);
    let job_id_bg = job_id.clone();
    tokio::spawn(async move {
        let mut total_embedded = 0usize;
        let result: Result<usize, String> = async {
            loop {
                let db_q = db.clone();
                let t_q = tenant.clone();
                let batch = tokio::task::spawn_blocking(move || db_q.kb_missing_embeddings(&t_q, expected_bytes, 32))
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?;
                if batch.is_empty() {
                    break;
                }
                let passages: Vec<String> = batch
                    .iter()
                    .map(|(_, _, _, _, _, name, summary, page, content)| build_embed_passage(name, summary, page, content))
                    .collect();
                let vecs = s_bg.embed.embed_passages(&passages).await?;
                let mut updates: Vec<(i64, Vec<u8>)> = Vec::with_capacity(batch.len());
                let mut ram_items: Vec<(i64, String, String, bool, String, Vec<f32>)> = Vec::with_capacity(batch.len());
                for ((pk, doc_id, doc_tenant, doc_shared, doc_cat, _, _, _, _), v) in
                    batch.into_iter().zip(vecs.into_iter())
                {
                    updates.push((pk, embed::vec_to_blob(&v)));
                    ram_items.push((pk, doc_id, doc_tenant, doc_shared, doc_cat, v));
                }
                let db_u = db.clone();
                let n = tokio::task::spawn_blocking(move || db_u.kb_update_embeddings(&updates))
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?;
                // Write-through into RAM cache right after SQLite commit.
                for (pk, doc_id, doc_tenant, doc_shared, doc_cat, v) in ram_items {
                    s_bg.embed
                        .vec_cache
                        .upsert_f32(pk, doc_id, doc_tenant, doc_shared, doc_cat, &v);
                }
                total_embedded += n;
                let dev_now = s_bg.embed.device_label();
                update_job(&job_id_bg, |j| {
                    j.done_pages = total_embedded;
                    j.total_pages = missing_est.max(total_embedded);
                    j.stage = format!("Embedding {mname} ({dev_now}): {total_embedded}/{} chunks…", missing_est.max(total_embedded));
                });
            }
            Ok(total_embedded)
        }
        .await;
        match result {
            Ok(n) => update_job(&job_id_bg, |j| {
                j.done_pages = n;
                j.total_pages = n;
                j.stage = format!("Selesai ({n} chunks di-embed)");
                j.finished = true;
            }),
            Err(e) => update_job(&job_id_bg, |j| {
                j.stage = "Gagal".into();
                j.error = Some(e);
                j.finished = true;
            }),
        }
    });

    Ok(Json(json!({ "ok": true, "queued": true, "job_id": job_id, "missing": missing_est })))
}

#[derive(Deserialize)]
pub struct PatchDocReq {
    #[serde(default)]
    shared: Option<bool>,
    #[serde(default)]
    category: Option<String>,
}

/// `PATCH /studio/v1/knowledge/docs/{id}`
pub async fn patch_doc(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<PatchDocReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let (_, role, can_share) = caller_info(&headers);
    if req.shared.is_some() && !can_share {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "permission_error",
            "only admin, sysadmin, or manager can share documents with all users",
        ));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let is_admin = role == "admin" || role.is_empty();
    let id_q = id.clone();
    let shared_q = req.shared;
    let cat_q = req.category.clone().map(|c| c.trim().chars().take(40).collect::<String>());
    let cat_mem = cat_q.clone();
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
        let mut ok = false;
        if let Some(sh) = shared_q {
            ok |= db.kb_set_shared(&tenant, is_admin, &id_q, sh)?;
        }
        if let Some(ref cat) = cat_q {
            ok |= db.kb_set_category(&tenant, is_admin, &id_q, cat)?;
        }
        Ok(ok)
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    if !updated {
        return Err(ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"));
    }
    s.embed.vec_cache.update_doc_meta(&id, req.shared, cat_mem.as_deref());
    Ok(Json(json!({ "ok": true, "shared": req.shared, "category": cat_mem })))
}

/// `DELETE /studio/v1/knowledge/docs/{id}`
pub async fn delete_doc(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let (_, role, _) = caller_info(&headers);
    let is_admin = role == "admin" || role.is_empty();
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_for_file = id.clone();
    let deleted = tokio::task::spawn_blocking(move || db.kb_delete_doc(&tenant, is_admin, &id))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    if deleted {
        s.embed.vec_cache.remove_doc(&id_for_file);
        let dir = kb_files_dir(&s);
        if let Some(p) = find_stored_file(&dir, &id_for_file) {
            let _ = tokio::fs::remove_file(p).await;
        }
        let tpath = kb_tables_dir(&s).join(format!("{id_for_file}.sqlite"));
        let _ = tokio::fs::remove_file(tpath).await;
    }
    Ok(Json(json!({ "ok": true, "deleted": deleted })))
}

#[derive(Deserialize)]
pub struct QueryTableReq {
    doc_id: String,
    sql: String,
    #[serde(default)]
    limit: Option<usize>,
}

/// `POST /studio/v1/knowledge/query_table` — executes a read-only SQL SELECT against a CSV/Excel
/// document's dedicated SQLite table (`data`) with strict sandboxing & step limits.
pub async fn query_table(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<QueryTableReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    if !valid_doc_id(&req.doc_id) {
        return Err(ApiError::bad_request("invalid document id"));
    }
    let sql = validate_readonly_sql(&req.sql).map_err(ApiError::bad_request)?;
    let max_rows = req.limit.unwrap_or(50).clamp(1, 200);
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_q = req.doc_id.clone();
    let doc = tokio::task::spawn_blocking(move || db.kb_get_doc(&tenant, &id_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"))?;

    let tpath = kb_tables_dir(&s).join(format!("{}.sqlite", req.doc_id));
    if !tpath.is_file() {
        return Err(ApiError::bad_request(
            "this document does not have a structured SQL table (only CSV, TSV, and Excel files support kb_query_table)",
        ));
    }

    let (cols, rows, truncated) = tokio::task::spawn_blocking(move || -> Result<(Vec<String>, Vec<Vec<String>>, bool), String> {
        let conn = rusqlite::Connection::open_with_flags(&tpath, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| format!("open table db: {e}"))?;
        let _ = conn.busy_timeout(std::time::Duration::from_secs(2));
        let mut stmt = conn.prepare(&sql).map_err(|e| format!("SQL error: {e}"))?;
        let cols: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let mut out_rows: Vec<Vec<String>> = Vec::new();
        let mut truncated = false;
        let mut qrows = stmt.query([]).map_err(|e| format!("SQL exec: {e}"))?;
        while let Some(r) = qrows.next().map_err(|e| format!("SQL row: {e}"))? {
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
    })
    .await
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(ApiError::bad_request)?;

    Ok(Json(json!({
        "ok": true,
        "doc_id": doc.id,
        "doc_name": doc.name,
        "table_info": doc.table_info,
        "columns": cols,
        "rows": rows,
        "returned": rows.len(),
        "truncated": truncated,
    })))
}

#[derive(Deserialize)]
pub struct ReadPageReq {
    doc_id: String,
    page: Value,
    #[serde(default)]
    radius: Option<usize>,
}

/// `POST /studio/v1/knowledge/read_page` — returns the full unbroken text of a specific page
/// (and optional ±1 neighbor pages) so the model can read multi-page tariff tables completely.
pub async fn read_page(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<ReadPageReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    if !valid_doc_id(&req.doc_id) {
        return Err(ApiError::bad_request("invalid document id"));
    }
    let radius = req.radius.unwrap_or(0).min(1) as i64;
    let labels: Vec<String> = if let Some(n) = req.page.as_i64() {
        let start = (n - radius).max(1);
        let end = n + radius;
        (start..=end).map(|p| format!("Page {p}")).collect()
    } else if let Some(s_val) = req.page.as_str() {
        let trimmed = s_val.trim();
        if let Some(num) = trimmed.strip_prefix("Page ").and_then(|x| x.trim().parse::<i64>().ok()) {
            let start = (num - radius).max(1);
            let end = num + radius;
            (start..=end).map(|p| format!("Page {p}")).collect()
        } else if let Ok(num) = trimmed.parse::<i64>() {
            let start = (num - radius).max(1);
            let end = num + radius;
            (start..=end).map(|p| format!("Page {p}")).collect()
        } else {
            vec![trimmed.to_string()]
        }
    } else {
        return Err(ApiError::bad_request("page must be a page number or page label"));
    };

    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_q = req.doc_id.clone();
    let t1 = tenant.clone();
    let doc = tokio::task::spawn_blocking(move || db.kb_get_doc(&t1, &id_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"))?;

    let db2 = s.db.clone().unwrap();
    let id_q2 = req.doc_id.clone();
    let labels_q = labels.clone();
    let chunks = tokio::task::spawn_blocking(move || db2.kb_read_pages(&tenant, &id_q2, &labels_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    Ok(Json(json!({
        "ok": true,
        "doc_id": doc.id,
        "doc_name": doc.name,
        "requested_pages": labels,
        "chunks": chunks,
    })))
}

#[derive(Deserialize)]
pub struct QueryTariffsReq {
    sql: String,
    #[serde(default)]
    limit: Option<usize>,
}

/// `POST /studio/v1/knowledge/query_tariffs` — executes a read-only SQL SELECT against the
/// unified structured `tariffs(doc_id, hospital, section, code, item_name, class_name, price, page_label)` view.
pub async fn query_tariffs(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<QueryTariffsReq>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    let sql = validate_readonly_sql(&req.sql).map_err(ApiError::bad_request)?;
    let max_rows = req.limit.unwrap_or(50).clamp(1, 200);
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let (cols, rows, truncated) = tokio::task::spawn_blocking(move || db.kb_query_tariffs_sql(&tenant, &sql, max_rows))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::bad_request(format!("SQL error: {e}")))?;
    Ok(Json(json!({
        "ok": true,
        "columns": cols,
        "rows": rows,
        "returned": rows.len(),
        "truncated": truncated,
    })))
}

/// `POST /studio/v1/knowledge/docs/{id}/reocr` — 1-click Vision OCR (Qwen4) re-indexing of a stored PDF.
pub async fn reocr_doc(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    if !valid_doc_id(&id) {
        return Err(ApiError::bad_request("invalid document id"));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_q = id.clone();
    let t_q = tenant.clone();
    let doc = tokio::task::spawn_blocking(move || db.kb_get_doc(&t_q, &id_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"))?;

    let dir = kb_files_dir(&s);
    let Some(path) = find_stored_file(&dir, &id) else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "file_not_stored",
            "original PDF file is not stored; please re-upload the file",
        ));
    };
    let raw_bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let chat_url = local_engine_chat_url(&headers);
    let job_id = format!("job_{}", &new_doc_id()[3..]);
    let job = KbJob {
        id: job_id.clone(),
        tenant: tenant.clone(),
        name: format!("Re-OCR: {}", doc.name),
        stage: "Merender halaman PDF untuk Vision OCR (Qwen4)…".into(),
        done_pages: 0,
        total_pages: doc.units.max(0) as usize,
        finished: false,
        error: None,
        doc_id: Some(doc.id.clone()),
        updated_ms: now_ms(),
    };
    if let Ok(mut map) = jobs_store().lock() {
        map.insert(job_id.clone(), job);
    }

    let s_bg = Arc::clone(&s);
    let db_bg = s.db.clone().unwrap();
    let job_id_bg = job_id.clone();
    tokio::spawn(async move {
        let res: Result<(usize, usize), String> = async {
            let max_pages = kb_max_vision_pages();
            let raw_for_render = raw_bytes.clone();
            let jid_tmp = job_id_bg.clone();
            let rendered: Vec<(u64, String)> = tokio::task::spawn_blocking(move || -> Result<Vec<(u64, String)>, String> {
                use base64::Engine as _;
                let tmp_dir = std::env::temp_dir().join(format!("cmod_reocr_{jid_tmp}"));
                let _ = std::fs::remove_dir_all(&tmp_dir);
                std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir tmp: {e}"))?;
                let pdf_path = tmp_dir.join("input.pdf");
                std::fs::write(&pdf_path, &raw_for_render).map_err(|e| format!("write tmp pdf: {e}"))?;
                let out_prefix = tmp_dir.join("page");
                let status = std::process::Command::new("pdftoppm")
                    .args([
                        "-jpeg",
                        "-jpegopt",
                        "quality=82",
                        "-r",
                        "140",
                        "-f",
                        "1",
                        "-l",
                        &max_pages.to_string(),
                    ])
                    .arg(&pdf_path)
                    .arg(&out_prefix)
                    .status()
                    .map_err(|e| format!("pdftoppm gagal dijalankan: {e}"))?;
                if !status.success() {
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    return Err(format!("pdftoppm exit status: {status}"));
                }
                let mut files: Vec<(u64, PathBuf)> = Vec::new();
                if let Ok(rd) = std::fs::read_dir(&tmp_dir) {
                    for ent in rd.flatten() {
                        let p = ent.path();
                        if p.extension().and_then(|e| e.to_str()) == Some("jpg") {
                            let num = p
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .and_then(|s| s.rsplit_once('-'))
                                .and_then(|(_, n)| n.parse::<u64>().ok())
                                .unwrap_or(0);
                            if num > 0 {
                                files.push((num, p));
                            }
                        }
                    }
                }
                files.sort_by_key(|(n, _)| *n);
                let mut out = Vec::with_capacity(files.len());
                for (num, p) in files {
                    if let Ok(jb) = std::fs::read(&p) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&jb);
                        out.push((num, format!("data:image/jpeg;base64,{b64}")));
                    }
                }
                let _ = std::fs::remove_dir_all(&tmp_dir);
                Ok(out)
            })
            .await
            .map_err(|e| e.to_string())??;
            if rendered.is_empty() {
                return Err("pdftoppm tidak menghasilkan gambar halaman PDF".into());
            }
            let total_p = rendered.len();
            update_job(&job_id_bg, |j| {
                j.done_pages = 0;
                j.total_pages = total_p;
                j.stage = format!("Vision OCR (Qwen4): 0/{total_p} halaman…");
            });
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .unwrap_or_default();
            let api_key = s_bg.api_keys.first().cloned();
            let mut full_text = String::new();
            let mut ocr_done = 0i64;
            for (idx, (pnum, data_url)) in rendered.into_iter().enumerate() {
                match vision_ocr_page(&client, &chat_url, api_key.as_deref(), &data_url, pnum).await {
                    Ok(txt) if !txt.is_empty() => {
                        full_text.push_str(&format!("\n--- Page {pnum} (OCR) ---\n{txt}\n"));
                        ocr_done += 1;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::warn!(page = pnum, error = %e, "cmod-studio: re-ocr page failed");
                    }
                }
                update_job(&job_id_bg, |j| {
                    j.done_pages = idx + 1;
                    j.total_pages = total_p;
                    j.stage = format!("Vision OCR (Qwen4): {}/{total_p} halaman…", idx + 1);
                });
            }
            if full_text.trim().is_empty() {
                return Err("Vision OCR tidak menghasilkan teks".into());
            }
            let chars = full_text.chars().count() as i64;
            let (_, summary) = generate_doc_profile(&doc.name, &full_text, Some(&chat_url), api_key.as_deref()).await;
            let mut chunks = chunk_text(&full_text);
            let mut embedded_vecs: Vec<Option<Vec<f32>>> = vec![None; chunks.len()];
            let mut emb_n = 0usize;
            if s_bg.embed.config.enabled {
                let total_c = chunks.len();
                update_job(&job_id_bg, |j| {
                    j.done_pages = 0;
                    j.total_pages = total_c;
                    j.stage = format!("Embedding {}: 0/{total_c} chunks…", s_bg.embed.config.model_name);
                });
                for (bi, sl) in chunks.chunks_mut(32).enumerate() {
                    let base_i = bi * 32;
                    let passages: Vec<String> = sl
                        .iter()
                        .map(|c| build_embed_passage(&doc.name, &summary, &c.page_label, &c.content))
                        .collect();
                    if let Ok(vecs) = s_bg.embed.embed_passages(&passages).await {
                        for (j, (ch, v)) in sl.iter_mut().zip(vecs.into_iter()).enumerate() {
                            ch.embedding = Some(embed::vec_to_blob(&v));
                            embedded_vecs[base_i + j] = Some(v);
                            emb_n += 1;
                        }
                    }
                    update_job(&job_id_bg, |j| {
                        j.done_pages = emb_n;
                        j.total_pages = total_c;
                        j.stage = format!("Embedding {}: {emb_n}/{total_c} chunks…", s_bg.embed.config.model_name);
                    });
                }
            }
            let tariff_rows = if doc.category == "Tarif RS" {
                extract_tariff_rows_from_chunks(&doc.name, &summary, &chunks)
            } else {
                Vec::new()
            };
            let n_chunks = chunks.len();
            let doc_id_db = doc.id.clone();
            let doc_name_db = doc.name.clone();
            let sum_db = summary.clone();
            let ten_db = doc.tenant.clone();
            let sh_db = doc.shared;
            let pks = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<i64>> {
                let pks = db_bg.kb_replace_doc_chunks(
                    &doc_id_db,
                    &doc_name_db,
                    &sum_db,
                    total_p as i64,
                    chars,
                    ocr_done,
                    &chunks,
                )?;
                if !tariff_rows.is_empty() {
                    let _ = db_bg.kb_replace_tariffs(&doc_id_db, &ten_db, sh_db, &tariff_rows);
                }
                Ok(pks)
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;

            // Write-through to RAM vector cache
            s_bg.embed.vec_cache.remove_doc(&doc.id);
            for (pk, vo) in pks.into_iter().zip(embedded_vecs.into_iter()) {
                if let Some(v) = vo {
                    s_bg.embed.vec_cache.upsert_f32(
                        pk,
                        doc.id.clone(),
                        doc.tenant.clone(),
                        doc.shared,
                        doc.category.clone(),
                        &v,
                    );
                }
            }
            Ok((n_chunks, emb_n))
        }
        .await;
        match res {
            Ok((c, e)) => update_job(&job_id_bg, |j| {
                j.stage = format!("Re-OCR selesai ({c} chunks, {e} vector)");
                j.finished = true;
            }),
            Err(e) => update_job(&job_id_bg, |j| {
                j.stage = "Gagal".into();
                j.error = Some(e);
                j.finished = true;
            }),
        }
    });

    Ok(Json(json!({ "ok": true, "queued": true, "job_id": job_id, "doc_id": id })))
}

#[derive(Deserialize)]
pub struct AskReq {
    query: String,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    doc_id: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

/// `POST /studio/v1/knowledge/ask` — 1-call Agentic RAG endpoint for external apps/bots.
/// Runs Hybrid+Rerank RAM search, feeds top cited passages to Qwen4, and returns `{ answer, sources, mode }`.
pub async fn ask_knowledge(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<AskReq>,
) -> ApiResult<Json<Value>> {
    let chat_url = local_engine_chat_url(&headers);
    let search_res = search(
        State(Arc::clone(&s)),
        headers,
        Json(SearchReq {
            query: req.query.clone(),
            doc_id: req.doc_id,
            category: req.category,
            limit: Some(req.limit.unwrap_or(8).clamp(1, 16)),
        }),
    )
    .await?;
    let mode = search_res.0.get("mode").and_then(Value::as_str).unwrap_or("hybrid").to_string();
    let hits = search_res.0.get("hits").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut ctx = String::new();
    for (i, h) in hits.iter().enumerate() {
        let dname = h.get("doc_name").and_then(Value::as_str).unwrap_or("");
        let pl = h.get("page_label").and_then(Value::as_str).unwrap_or("");
        let content = h.get("content").and_then(Value::as_str).unwrap_or("");
        ctx.push_str(&format!("[{}] {} ({}):\n{}\n\n", i + 1, dname, pl, &content[..content.len().min(1200)]));
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(90))
        .build()
        .unwrap_or_default();
    let mut http_req = client.post(&chat_url).json(&json!({
        "model": "default",
        "stream": false,
        "temperature": 0.1,
        "max_tokens": req.max_tokens.unwrap_or(1024).clamp(64, 4096),
        "enable_thinking": false,
        "messages": [
            {
                "role": "system",
                "content": "Jawab pertanyaan pengguna secara akurat dalam Bahasa Indonesia HANYA berdasarkan konteks Knowledge Base berikut. Sertakan nama dokumen dan nomor halaman sumbernya. Jika tidak ditemukan di konteks, nyatakan dengan jujur."
            },
            {
                "role": "user",
                "content": format!("Konteks:\n{ctx}\nPertanyaan: {}", req.query)
            }
        ]
    }));
    if let Some(k) = s.api_keys.first() {
        http_req = http_req.header(header::AUTHORIZATION, format!("Bearer {k}"));
    }
    let resp = http_req
        .send()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", e.to_string()))?;
    let j: Value = resp
        .json()
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, "upstream_error", e.to_string()))?;
    let answer = j
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(Json(json!({
        "ok": true,
        "mode": mode,
        "answer": answer,
        "sources": hits,
    })))
}

/// `GET /studio/v1/admin/overview` — Admin Analytics & Knowledge Base Quality Dashboard API.
pub async fn admin_overview(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    let _tenant = s.tenant(&headers)?;
    let (_, role, can_share) = caller_info(&headers);
    if !can_share && role != "admin" && role != "sysadmin" {
        return Err(ApiError::new(StatusCode::FORBIDDEN, "permission_error", "admin access required"));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let now_s = now_ms() / 1000;
    // Start of today in WIB (UTC+7): align to local 00:00
    let wib_offset = 7 * 3600;
    let today_start_s = ((now_s + wib_offset) / 86400) * 86400 - wib_offset;
    let mut overview = tokio::task::spawn_blocking(move || db.admin_overview(now_s, today_start_s))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let (ram_vectors, ram_bytes, ram_loaded) = s.embed.vec_cache.stats();
    if let Some(obj) = overview.as_object_mut() {
        obj.insert(
            "embed".into(),
            json!({
                "model": s.embed.config.model_name,
                "device": s.embed.device_label(),
                "reranker": s.embed.rerank.config.model_name,
                "ram_vectors": ram_vectors,
                "ram_mb": (ram_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
                "ram_loaded": ram_loaded,
            }),
        );
    }
    Ok(Json(overview))
}

#[derive(Deserialize)]
pub struct PreviewQuery {
    #[serde(default)]
    page: Option<String>,
}

/// `GET /studio/v1/knowledge/docs/{id}/file` — serves the original uploaded document (PDF/image/text)
/// for in-panel preview with `#page=N` jump support. Falls back to 404 if uploaded before file storage.
pub async fn serve_file(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Response> {
    let tenant = s.tenant(&headers)?;
    if !valid_doc_id(&id) {
        return Err(ApiError::bad_request("invalid document id"));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_q = id.clone();
    let doc = tokio::task::spawn_blocking(move || db.kb_get_doc(&tenant, &id_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"))?;

    let dir = kb_files_dir(&s);
    let Some(path) = find_stored_file(&dir, &id) else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "file_not_stored",
            "original binary file is not stored for this older document",
        ));
    };
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let ct = content_type_for(&doc.name);
    let safe_name = doc.name.replace('"', "");
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static(ct)),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("inline; filename=\"{safe_name}\""))
                    .unwrap_or_else(|_| HeaderValue::from_static("inline")),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("private, max-age=3600")),
        ],
        bytes,
    )
        .into_response())
}

/// `GET /studio/v1/knowledge/docs/{id}/chunks?page=...` — returns indexed text chunks for a document
/// (or a specific page label) as a clean text fallback when the original PDF file is not stored.
pub async fn get_chunks(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<PreviewQuery>,
) -> ApiResult<Json<Value>> {
    let tenant = s.tenant(&headers)?;
    if !valid_doc_id(&id) {
        return Err(ApiError::bad_request("invalid document id"));
    }
    let db = s.db.clone().ok_or_else(|| {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", "studio database is disabled")
    })?;
    let id_q = id.clone();
    let doc = tokio::task::spawn_blocking(move || db.kb_get_doc(&tenant, &id_q))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "document not found"))?;
    let db2 = s.db.clone().unwrap();
    let tenant2 = s.tenant(&headers)?;
    let page = q.page.filter(|p| !p.trim().is_empty());
    let chunks = tokio::task::spawn_blocking(move || db2.kb_doc_chunks(&tenant2, &id, page.as_deref()))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    Ok(Json(json!({ "doc": doc, "chunks": chunks })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;

    #[test]
    fn chunking_preserves_page_labels_and_db_search_works() {
        let sample = "--- Page 1 ---\nBuku Tarif RS Mitra Keluarga Bekasi 2027\nUSG Abdomen: Rp 450.000\n\n--- Page 2 ---\nCT Scan Kepala Non Kontras: Rp 1.850.000\nMRI Otak: Rp 3.200.000\n";
        let chunks = chunk_text(sample);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].page_label, "Page 1");
        assert_eq!(chunks[1].page_label, "Page 2");

        let db = Db::open_in_memory().unwrap();
        let doc = KbDocRow {
            id: "kb_test1".into(),
            tenant: "tenant_a".into(),
            owner: "alice".into(),
            name: "Buku Tarif Mitra Keluarga 2027.pdf".into(),
            kind: "PDF".into(),
            shared: false,
            units: 2,
            chars: sample.len() as i64,
            chunk_count: chunks.len() as i64,
            ocr_pages: 0,
            created: 1000,
            summary: String::new(),
            table_info: String::new(),
            category: "Tarif RS".into(),
        };
        db.kb_insert_doc(&doc, &chunks).unwrap();

        // Owner finds USG Abdomen
        let hits = db.kb_search("tenant_a", "USG Abdomen", None, 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].page_label, "Page 1");
        assert!(hits[0].content.contains("450.000"));

        // Another tenant cannot see private doc
        assert!(db.kb_search("tenant_b", "USG Abdomen", None, 5).unwrap().is_empty());

        // Once shared, tenant_b can find it
        assert!(db.kb_set_shared("tenant_a", false, "kb_test1", true).unwrap());
        let hits_b = db.kb_search("tenant_b", "CT Scan Kepala", None, 5).unwrap();
        assert_eq!(hits_b.len(), 1);
        assert_eq!(hits_b[0].page_label, "Page 2");

        // Delete cleans up both doc and FTS index
        assert!(db.kb_delete_doc("tenant_a", false, "kb_test1").unwrap());
        assert!(db.kb_search("tenant_a", "USG Abdomen", None, 5).unwrap().is_empty());
    }

    #[test]
    fn space_aligned_tariff_header_propagates_and_numbered_items_are_not_headings() {
        assert!(!is_section_heading("99  PELAYANAN PEMAKAIAN VENTILATOR"));
        assert!(!is_table_header("99  PELAYANAN PEMAKAIAN VENTILATOR"));
        assert!(is_section_heading("POLI KLINIK GIGI"));
        assert!(is_table_header("No. Kode Deskripsi KELAS VVIP KELAS VIP KELAS I KELAS II KELAS III"));
        assert!(!is_table_header("161 GIGI030003 Pencabutan Gigi Permanen 833.000 818.000 802.000"));

        let sample = "--- Page 1 ---\nPOLI KLINIK GIGI\nNo. Kode Deskripsi KELAS VIP KELAS I KELAS II\n1 GIGI01 Scaling 400.000 350.000 300.000\n\n--- Page 2 ---\n2 GIGI02 Cabut Gigi Permanen 800.000 720.000 650.000\n";
        let chunks = chunk_text(sample);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[1].content.contains("[Bagian: POLI KLINIK GIGI]"));
        assert!(chunks[1].content.contains("[Kolom: No. Kode Deskripsi KELAS VIP KELAS I KELAS II]"));
    }

    #[test]
    fn multi_sheet_excel_creates_one_sqlite_table_per_sheet_plus_data_view() {
        let bytes = crate::export::build_xlsx_bytes(&[
            crate::export::ExcelSheetReq {
                name: "Rawat Inap".into(),
                columns: vec!["Kode".into(), "Kelas".into(), "Tarif".into()],
                rows: vec![vec![json!("RI01"), json!("Kelas 1"), json!(850000)]],
            },
            crate::export::ExcelSheetReq {
                name: "Maternity".into(),
                columns: vec!["Kode".into(), "Tindakan".into(), "Tarif".into()],
                rows: vec![vec![json!("MT01"), json!("Sectio Caesarea"), json!(18500000)]],
            },
        ])
        .unwrap();
        let sheets = extract_all_excel_sheets(&bytes);
        assert_eq!(sheets.len(), 2);
        let tmp = std::env::temp_dir().join("cmod_test_multisheet.sqlite");
        let info = build_sqlite_tables_from_sheets(&tmp, &sheets).unwrap();
        assert!(info.contains("rawat_inap("));
        assert!(info.contains("maternity("));
        let conn = rusqlite::Connection::open(&tmp).unwrap();
        let m_tarif: String = conn.query_row("SELECT Tarif FROM maternity WHERE Kode='MT01'", [], |r| r.get(0)).unwrap();
        let d_tarif: String = conn.query_row("SELECT Tarif FROM data WHERE Kode='RI01'", [], |r| r.get(0)).unwrap();
        assert_eq!(m_tarif, "18500000");
        assert_eq!(d_tarif, "850000");
        let _ = std::fs::remove_file(&tmp);
    }
}
