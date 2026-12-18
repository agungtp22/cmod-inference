//! `/studio/v1/extract`: plain text from documents attached in the web UI, so a text-only model
//! can read them. The UI sends the file bytes and inlines the returned text into the prompt like
//! any other attached text file.
//!
//! Supported: PDF, Word (`.docx`), PowerPoint (`.pptx`), Excel
//! (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`) and OpenDocument (`.odt`, `.odp`, `.ods`). Legacy binary
//! Word / PowerPoint (`.doc`, `.ppt`) are refused with a hint to save them in the newer format.
//!
//! PDF pages without a text layer (scans) are returned as JPEG images for the vision model
//! instead: the page's scanned image is taken from the file as is (JPEG) or rebuilt from raw pixels
//! (Flate), scaled to at most [`PAGE_MAX_SIDE`] pixels. Pages stored as JPEG 2000, JBIG2 or CCITT
//! can't be read this way and are reported in `skipped_pages`. There is no OCR here: the model
//! reads the page images itself.
//!
//! Parsing runs on the blocking pool, a few documents at a time, with a deadline. Decompressed
//! XML is capped so a zip bomb can't exhaust memory.

use std::io::{Cursor, Read};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use quick_xml::events::{BytesStart, Event};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::{ApiError, ApiResult};
use crate::Studio;

/// Largest document accepted (the request body).
pub const MAX_DOC_BYTES: usize = 48 << 20;
/// Largest decompressed XML part read from an Office / OpenDocument zip.
const MAX_PART_BYTES: u64 = 64 << 20;
/// Default and largest number of characters returned (~100k tokens at the default).
const DEFAULT_MAX_CHARS: usize = 400_000;
const MAX_CHARS: usize = 2_000_000;
const TIMEOUT: Duration = Duration::from_secs(90);
/// A PDF page with less text than this is treated as scanned (its image is used instead).
const MIN_PAGE_TEXT: usize = 20;
/// Longest side of a page image sent to the vision model; it encodes ~4096 tokens at most anyway.
pub const PAGE_MAX_SIDE: u32 = 2400;
const DEFAULT_MAX_IMAGES: usize = 20;
const MAX_IMAGES: usize = 200;
const MAX_OCR_PAGES: usize = 60;
/// Documents parsed at the same time; more wait for a slot.
static SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Pdf,
    Docx,
    Pptx,
    Sheet,
    Odt,
    Odp,
    Image,
}

impl Kind {
    /// The document type from the file name, checked against the file's magic bytes.
    pub fn detect(name: &str, data: &[u8]) -> Result<Kind, String> {
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        let kind = match ext.as_str() {
            "pdf" => Kind::Pdf,
            "docx" | "docm" | "dotx" | "dotm" => Kind::Docx,
            "pptx" | "pptm" | "ppsx" | "ppsm" | "potx" => Kind::Pptx,
            "xlsx" | "xlsm" | "xlsb" | "xls" | "xla" | "xlam" | "ods" => Kind::Sheet,
            "odt" | "ott" => Kind::Odt,
            "odp" | "otp" => Kind::Odp,
            "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff" => Kind::Image,
            "doc" | "dot" => return Err("legacy .doc files are not supported: save it as .docx or PDF and attach it again".into()),
            "ppt" | "pps" | "pot" => return Err("legacy .ppt files are not supported: save it as .pptx or PDF and attach it again".into()),
            _ => return Err(format!("unsupported document type .{ext} (PDF, Word, Excel, PowerPoint, OpenDocument and images are supported)")),
        };
        let zip = data.starts_with(b"PK\x03\x04");
        let ok = match kind {
            Kind::Pdf => data.len() >= 5 && data[..data.len().min(1024)].windows(5).any(|w| w == b"%PDF-"),
            // .xls is OLE2, the rest of the spreadsheets are zips.
            Kind::Sheet => zip || data.starts_with(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]),
            Kind::Image => is_image_magic(data),
            _ => zip,
        };
        if ok {
            Ok(kind)
        } else {
            Err(format!("{name} is not a valid {} file (it may be damaged or renamed)", kind.label()))
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Pdf => "PDF",
            Kind::Docx => "Word",
            Kind::Pptx => "PowerPoint",
            Kind::Sheet => "spreadsheet",
            Kind::Odt => "OpenDocument text",
            Kind::Odp => "OpenDocument presentation",
            Kind::Image => "image",
        }
    }
}

fn is_image_magic(b: &[u8]) -> bool {
    b.starts_with(b"\x89PNG\r\n\x1a\n")
        || b.starts_with(&[0xFF, 0xD8, 0xFF])
        || (b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP")
        || b.starts_with(b"II*\0")
        || b.starts_with(b"MM\0*")
}

/// Text of a document, plus how many pages / slides / sheets it had, and for PDFs the images of
/// scanned pages.
#[derive(Debug, Default)]
pub struct Extracted {
    pub text: String,
    pub units: usize,
    pub images: Vec<PageImage>,
    /// Scanned pages whose image could not be read.
    pub skipped: Vec<u32>,
    /// Scanned pages left out because of the image limit.
    pub over_limit: Vec<u32>,
    /// Scanned pages queued for local OCR fallback (when `max_images == 0` or beyond `max_images`).
    pub ocr_candidates: Vec<PageImage>,
}

/// A scanned PDF page as a JPEG.
#[derive(Debug)]
pub struct PageImage {
    pub page: u32,
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
}

pub fn extract_doc(kind: Kind, data: &[u8]) -> Result<Extracted, String> {
    extract_doc_with(kind, data, DEFAULT_MAX_IMAGES)
}

pub fn extract_doc_with(kind: Kind, data: &[u8], max_images: usize) -> Result<Extracted, String> {
    let mut out = match kind {
        Kind::Pdf => pdf(data, max_images)?,
        Kind::Docx => docx(data)?,
        Kind::Pptx => pptx(data)?,
        Kind::Sheet => sheet(data)?,
        Kind::Odt => odf(data, false)?,
        Kind::Odp => odf(data, true)?,
        Kind::Image => standalone_image(data, max_images)?,
    };
    out.text = tidy(&out.text);
    Ok(out)
}

#[derive(Deserialize)]
pub struct ExtractQuery {
    name: String,
    max_chars: Option<usize>,
    /// Most scanned-page images to return (PDF); 0 = text only.
    max_images: Option<usize>,
}

pub async fn extract(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Query(q): Query<ExtractQuery>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    if body.len() > MAX_DOC_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("document is larger than {} MB", MAX_DOC_BYTES >> 20),
        ));
    }
    let max_chars = q.max_chars.unwrap_or(DEFAULT_MAX_CHARS).clamp(1_000, MAX_CHARS);
    let max_images = q.max_images.unwrap_or(DEFAULT_MAX_IMAGES).min(MAX_IMAGES);
    extract_json(&s.ocr, q.name, body.to_vec(), max_chars, max_images).await.map(Json)
}

#[derive(Deserialize)]
pub struct FetchDocReq {
    url: String,
    max_chars: Option<usize>,
    max_images: Option<usize>,
}

/// `POST /studio/v1/docs/fetch`: downloads a document by URL (for the UI's `read_document` tool,
/// e.g. a claim document link an MCP tool returned) and extracts it like `/studio/v1/extract`.
/// Public hosts only, plus the internal hosts listed in `CMOD_DOC_FETCH_HOSTS`.
pub async fn fetch(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<FetchDocReq>,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let dl = crate::web::download(&req.url, MAX_DOC_BYTES, &crate::web::private_doc_hosts()).await?;
    let name = doc_name(&dl.url, &dl.content_type);
    let max_chars = req.max_chars.unwrap_or(DEFAULT_MAX_CHARS).clamp(1_000, MAX_CHARS);
    let max_images = req.max_images.unwrap_or(0).min(MAX_IMAGES);
    let mut v = extract_json(&s.ocr, name, dl.bytes, max_chars, max_images).await?;
    v["url"] = json!(dl.url.as_str());
    Ok(Json(v))
}

#[derive(Deserialize)]
pub struct RawDocReq {
    url: String,
}

/// `POST /studio/v1/docs/raw`: the file at `url` itself, for the UI's document preview panel
/// (the browser can't load an internal host or send the API key from an `<iframe src>`). Only
/// PDFs and images are served, with the type sniffed from the bytes (never the upstream header),
/// so the page can't be handed HTML or SVG to run. TIFF (common for faxed documents) becomes PNG.
pub async fn raw(State(s): State<Arc<Studio>>, headers: HeaderMap, Json(req): Json<RawDocReq>) -> ApiResult<axum::response::Response> {
    use axum::response::IntoResponse;
    s.tenant(&headers)?;
    let dl = crate::web::download(&req.url, MAX_DOC_BYTES, &crate::web::private_doc_hosts()).await?;
    let _slot = SLOTS.acquire().await.map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let (mime, bytes) = match tokio::task::spawn_blocking(move || viewable(dl.bytes)).await {
        Ok(Ok(v)) => v,
        Ok(Err(m)) => return Err(ApiError::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_request_error", m)),
        Err(_) => return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", "could not read this file")),
    };
    use axum::http::header;
    Ok((
        [
            (header::CONTENT_TYPE, mime),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::CONTENT_DISPOSITION, "inline"),
            (header::CACHE_CONTROL, "private, no-store"),
        ],
        bytes,
    )
        .into_response())
}

/// `(content type, bytes)` of a file the preview panel can show: PDF, PNG, JPEG, GIF, WebP as
/// they are; TIFF converted to PNG (first page).
fn viewable(b: Vec<u8>) -> Result<(&'static str, Vec<u8>), String> {
    let head = &b[..b.len().min(1024)];
    if head.windows(5).any(|w| w == b"%PDF-") {
        return Ok(("application/pdf", b));
    }
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(("image/png", b));
    }
    if b.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok(("image/jpeg", b));
    }
    if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        return Ok(("image/gif", b));
    }
    if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        return Ok(("image/webp", b));
    }
    if b.starts_with(b"II*\0") || b.starts_with(b"MM\0*") {
        let img = image::load_from_memory_with_format(&b, image::ImageFormat::Tiff).map_err(|e| format!("could not read this TIFF: {e}"))?;
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).map_err(|e| e.to_string())?;
        return Ok(("image/png", out.into_inner()));
    }
    Err("this file can't be previewed (only PDF and images are shown here)".into())
}

/// File name for a downloaded document: the URL's last path segment (percent-decoded), with an
/// extension taken from the content type when the name has no known one.
fn doc_name(url: &reqwest::Url, content_type: &str) -> String {
    let last = url.path_segments().and_then(|mut p| p.next_back()).unwrap_or_default();
    let mut name = percent_decode(last);
    if name.is_empty() {
        name = "document".into();
    }
    let ext_known = Kind::detect(&name, b"").map_or_else(|e| !e.starts_with("unsupported document type"), |_| true);
    if !ext_known {
        let ct = content_type.split(';').next().unwrap_or("").trim();
        let ext = match ct {
            "application/pdf" => "pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation" => "pptx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
            "application/vnd.ms-excel" => "xls",
            "application/vnd.oasis.opendocument.text" => "odt",
            "application/vnd.oasis.opendocument.presentation" => "odp",
            "application/vnd.oasis.opendocument.spreadsheet" => "ods",
            "image/png" => "png",
            "image/jpeg" | "image/jpg" => "jpg",
            "image/webp" => "webp",
            "image/tiff" => "tiff",
            _ => "",
        };
        if !ext.is_empty() {
            name = format!("{name}.{ext}");
        }
    }
    name
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Prefer local ONNX PP-OCRv6 medium for scanned PDF pages before falling back to vision images
/// (`CMOD_OCR_FIRST=0` restores vision-first). Pages whose OCR output is shorter than
/// [`MIN_OCR_CHARS`] (e.g. photos, diagrams, handwriting) automatically fall back to vision images.
fn ocr_first_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_OCR_FIRST").map_or(true, |v| v != "0"))
}

const MIN_OCR_CHARS: usize = 30;

/// Extracts `body` (named `name`) into the JSON the UI gets from `/studio/v1/extract`.
pub(crate) async fn extract_json(
    ocr: &crate::ocr::OcrEngine,
    name: String,
    body: Vec<u8>,
    max_chars: usize,
    max_images: usize,
) -> ApiResult<Value> {
    if body.is_empty() {
        return Err(ApiError::bad_request("empty document"));
    }
    let unreadable = |m: String| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", m);
    let kind = Kind::detect(&name, &body).map_err(unreadable)?;

    let _slot = SLOTS.acquire().await.map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    // For PDFs with local OCR enabled (and CMOD_OCR_FIRST != 0), route scanned pages through
    // PP-OCRv6 medium first (3-5x fewer tokens, CPU-offloaded) and fall back to vision images
    // (up to `max_images`) whenever a page has little/no OCR text (photos, charts, handwriting).
    let pdf_ocr_first = kind == Kind::Pdf && ocr.config.enabled && ocr_first_on();
    let initial_max_images = if pdf_ocr_first { 0 } else { max_images };
    let job = tokio::task::spawn_blocking(move || extract_doc_with(kind, &body, initial_max_images));
    let mut out = match tokio::time::timeout(TIMEOUT, job).await {
        Err(_) => return Err(unreadable(format!("reading this {} took too long", kind.label()))),
        // A parser panic (malformed file) ends up here, not in the server.
        Ok(Err(_)) => return Err(unreadable(format!("could not read this {} (the file may be damaged)", kind.label()))),
        Ok(Ok(Err(e))) => return Err(unreadable(format!("could not read this {}: {e}", kind.label()))),
        Ok(Ok(Ok(out))) => out,
    };

    // Local OCR (ONNX PP-OCRv6 medium) for scanned pages / images, with automatic vision fallback.
    let mut ocr_pages_done = 0usize;
    let mut ocr_error: Option<String> = None;
    if !out.ocr_candidates.is_empty() && ocr.config.enabled {
        let candidates = std::mem::take(&mut out.ocr_candidates);
        let mut ocr_sections = Vec::new();
        let mut handled_pages = Vec::new();
        let mut ocr_failed = false;
        for im in candidates {
            if ocr_failed {
                if out.images.len() < max_images {
                    ocr_sections.push(format!("--- Page {}: scanned, attached as image (page {}) ---", im.page, im.page));
                    handled_pages.push(im.page);
                    out.images.push(im);
                }
                continue;
            }
            match ocr.recognize_bytes(im.jpeg.clone()).await {
                Ok(text) => {
                    let trimmed = text.trim();
                    let char_count = trimmed.chars().count();
                    if char_count >= MIN_OCR_CHARS || (char_count > 0 && out.images.len() >= max_images) {
                        ocr_sections.push(format!("--- Page {} (OCR) ---\n{trimmed}", im.page));
                        handled_pages.push(im.page);
                        ocr_pages_done += 1;
                    } else if out.images.len() < max_images {
                        // Little or no OCR text (photo, chart, stamp, handwriting) -> vision fallback.
                        let note = if trimmed.is_empty() {
                            format!("--- Page {}: visual/non-text page, attached as image (page {}) ---", im.page, im.page)
                        } else {
                            format!("--- Page {}: visual page, attached as image (page {}) ---\n{trimmed}", im.page, im.page)
                        };
                        ocr_sections.push(note);
                        handled_pages.push(im.page);
                        out.images.push(im);
                    }
                }
                Err(e) => {
                    tracing::warn!(page = im.page, error = %e, "cmod-studio: local OCR failed on page");
                    if ocr_error.is_none() {
                        ocr_error = Some(e);
                    }
                    ocr_failed = true;
                    if out.images.len() < max_images {
                        ocr_sections.push(format!("--- Page {}: scanned, attached as image (page {}) ---", im.page, im.page));
                        handled_pages.push(im.page);
                        out.images.push(im);
                    }
                }
            }
        }
        if !handled_pages.is_empty() {
            out.over_limit.retain(|p| !handled_pages.contains(p));
            // Strip any stale "(Scanned pages not included: ...)" footer and rebuild if needed.
            let stripped: Vec<&str> = out
                .text
                .lines()
                .filter(|l| !l.trim_start().starts_with("(Scanned pages not included:"))
                .collect();
            let mut combined = stripped.join("\n");
            for sec in ocr_sections {
                if !combined.is_empty() {
                    combined.push_str("\n\n");
                }
                combined.push_str(&sec);
            }
            let mut missing: Vec<u32> = out.skipped.iter().chain(&out.over_limit).copied().collect();
            missing.sort_unstable();
            if !missing.is_empty() {
                let list: Vec<String> = missing.iter().map(u32::to_string).collect();
                combined.push_str(&format!("\n\n(Scanned pages not included: {})", list.join(", ")));
            }
            out.text = tidy(&combined);
        }
    }

    let only_index = out.images.is_empty() && out.text.lines().all(|l| l.trim().is_empty() || l.starts_with("(Scanned pages"));
    if only_index {
        return Err(unreadable(match kind {
            Kind::Pdf | Kind::Image if !out.over_limit.is_empty() && max_images == 0 => {
                if let Some(err) = ocr_error {
                    format!("this {} is scanned (no text layer) and local OCR failed ({err}); reading it needs a vision model (start cmod serve with --mmproj) or working PP-OCRv6 ONNX models", kind.label())
                } else {
                    format!("this {} is scanned (no text layer): reading it needs a vision model (start cmod serve with --mmproj) or local OCR", kind.label())
                }
            }
            Kind::Pdf if !out.skipped.is_empty() => {
                "this PDF is scanned, but its page images use a format that can't be read here (JPEG 2000, JBIG2 or CCITT); export the pages as JPEG/PNG images and attach those".into()
            }
            Kind::Pdf => "this PDF has no text and no page images".into(),
            Kind::Image => "this image has no readable text".into(),
            _ => format!("this {} has no text", kind.label()),
        }));
    }
    let total = out.text.chars().count();
    let truncated = total > max_chars;
    let text = if truncated {
        let end = out.text.char_indices().nth(max_chars).map_or(out.text.len(), |(i, _)| i);
        out.text[..end].to_string()
    } else {
        out.text
    };
    use base64::Engine as _;
    let images: Vec<Value> = out
        .images
        .iter()
        .map(|im| {
            json!({
                "page": im.page,
                "width": im.width,
                "height": im.height,
                "data_url": format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(&im.jpeg)),
            })
        })
        .collect();
    Ok(json!({
        "name": name,
        "kind": kind.label(),
        "units": out.units,
        "chars": total,
        "truncated": truncated,
        "text": text,
        "images": images,
        "ocr_pages": ocr_pages_done,
        "skipped_pages": out.skipped,
        "over_limit_pages": out.over_limit,
    }))
}

// ───────────────────────────── PDF ─────────────────────────────

pub(crate) fn pdf_page_count(data: &[u8]) -> usize {
    lopdf::Document::load_mem(data)
        .map(|d| d.get_pages().len())
        .unwrap_or(0)
}

fn has_real_text(s: &str) -> bool {
    tidy(s).chars().filter(|c| c.is_alphanumeric()).count() >= 5
}

fn pdf(data: &[u8], max_images: usize) -> Result<Extracted, String> {
    let mut doc = lopdf::Document::load_mem(data).map_err(|e| e.to_string())?;
    let was_encrypted = doc.is_encrypted();
    if was_encrypted {
        let _ = doc.decrypt("");
    }
    let page_ids = doc.get_pages();
    // pdf-extract has its own error cases and occasional upstream panics (e.g. adobe-cmap-parser
    // on malformed CMaps). Catch panics and fall back per-page to `lopdf::Document::extract_text`.
    let texts = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pdf_extract::extract_text_from_mem_by_pages(data)
    })) {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            tracing::debug!("pdf-extract failed, falling back to lopdf text/images: {e}");
            Vec::new()
        }
        Err(_) => {
            tracing::warn!("pdf-extract panicked (malformed CMap/font), falling back to lopdf text/images");
            Vec::new()
        }
    };
    let mut out = Extracted { units: page_ids.len(), ..Default::default() };
    for (&num, &page_id) in &page_ids {
        let mut page_text = texts.get(num as usize - 1).cloned().unwrap_or_default();
        if !has_real_text(&page_text) {
            page_text.clear();
        }
        if page_text.trim().chars().count() < MIN_PAGE_TEXT {
            if let Ok(Ok(fallback)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                doc.extract_text(&[num])
            })) {
                if has_real_text(&fallback) && fallback.trim().chars().count() > page_text.trim().chars().count() {
                    page_text = fallback;
                }
            }
        }
        let push_text = |out: &mut Extracted| {
            if !page_text.trim().is_empty() {
                out.text.push_str(&format!("\n\n--- Page {num} ---\n"));
                out.text.push_str(&page_text);
            }
        };
        // Pages with real text, and pages without any image (short or blank pages), stay text.
        if page_text.trim().chars().count() >= MIN_PAGE_TEXT || !has_image(&doc, page_id) {
            push_text(&mut out);
            continue;
        }
        if out.images.len() >= max_images {
            push_text(&mut out);
            out.over_limit.push(num);
            if out.ocr_candidates.len() < MAX_OCR_PAGES {
                if let Some((width, height, jpeg)) = page_image(&doc, page_id) {
                    out.ocr_candidates.push(PageImage { page: num, width, height, jpeg });
                }
            }
            continue;
        }
        match page_image(&doc, page_id) {
            Some((width, height, jpeg)) => {
                out.text.push_str(&format!("\n\n--- Page {num}: scanned, attached as image (page {num}) ---\n"));
                out.images.push(PageImage { page: num, width, height, jpeg });
            }
            None => {
                push_text(&mut out);
                out.skipped.push(num);
            }
        }
    }
    // If pure-Rust parsers extracted neither real text nor usable images/OCR candidates
    // (e.g. AES-256 empty-password PDF, nested Form XObjects, vector/outlined text, or
    // JPEG2000/JBIG2/CCITT scans where `page_image` returned None), try `pdftotext` and
    // `pdftoppm` (poppler-utils) BEFORE adding the "(Scanned pages not included)" footer.
    if out.images.is_empty() && out.ocr_candidates.is_empty() && !has_real_text(&out.text) {
        out.text.clear();
        out.skipped.clear();
        out.over_limit.clear();
        if let Some(txt) = pdf_fallback_pdftotext(data) {
            out.text = txt;
        } else if let Some(imgs) = pdf_fallback_pdftoppm(data, max_images.max(MAX_OCR_PAGES).min(MAX_IMAGES)) {
            for im in imgs {
                let num = im.page;
                if out.images.len() < max_images {
                    out.text.push_str(&format!("\n\n--- Page {num}: rendered as image (page {num}) ---\n"));
                    out.images.push(im);
                } else {
                    out.over_limit.push(num);
                    if out.ocr_candidates.len() < MAX_OCR_PAGES {
                        out.ocr_candidates.push(im);
                    }
                }
            }
        } else {
            tracing::warn!(
                pages = page_ids.len(),
                encrypted = was_encrypted,
                "pdf extraction yielded no text and no page images (install poppler-utils for pdftotext/pdftoppm fallback)"
            );
        }
    }
    let mut missing: Vec<u32> = out.skipped.iter().chain(&out.over_limit).copied().collect();
    missing.sort_unstable();
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(u32::to_string).collect();
        out.text.push_str(&format!("\n\n(Scanned pages not included: {})\n", list.join(", ")));
    }
    Ok(out)
}

fn pdf_fallback_pdftotext(data: &[u8]) -> Option<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("pdftotext")
        .args(["-layout", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(data);
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = tidy(&String::from_utf8_lossy(&out.stdout));
    has_real_text(&text).then_some(text)
}

fn pdf_fallback_pdftoppm(data: &[u8], limit: usize) -> Option<Vec<PageImage>> {
    use std::process::{Command, Stdio};
    if limit == 0 {
        return None;
    }
    let mut rnd = [0u8; 6];
    let _ = getrandom::getrandom(&mut rnd);
    let tag: String = rnd.iter().map(|b| format!("{b:02x}")).collect();
    let dir = std::env::temp_dir().join(format!("cmod-pdf-{tag}"));
    std::fs::create_dir_all(&dir).ok()?;
    let in_pdf = dir.join("in.pdf");
    let prefix = dir.join("page");
    let res = (|| -> Option<Vec<PageImage>> {
        std::fs::write(&in_pdf, data).ok()?;
        let status = Command::new("pdftoppm")
            .args([
                "-jpeg",
                "-r",
                "150",
                "-f",
                "1",
                "-l",
                &limit.to_string(),
                in_pdf.to_str()?,
                prefix.to_str()?,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jpg"))
            .collect();
        files.sort();
        let mut out = Vec::new();
        for (i, f) in files.into_iter().take(limit).enumerate() {
            let Ok(jpeg) = std::fs::read(&f) else { continue };
            let (w, h) = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)
                .map(|im| (im.width(), im.height()))
                .unwrap_or((0, 0));
            out.push(PageImage { page: (i + 1) as u32, width: w, height: h, jpeg });
        }
        (!out.is_empty()).then_some(out)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    res
}

fn standalone_image(data: &[u8], max_images: usize) -> Result<Extracted, String> {
    let img = image::load_from_memory(data).map_err(|e| format!("could not decode image: {e}"))?;
    let img = if img.width().max(img.height()) > PAGE_MAX_SIDE {
        img.resize(PAGE_MAX_SIDE, PAGE_MAX_SIDE, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };
    let rgb = img.to_rgb8();
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 88)
        .encode_image(&rgb)
        .map_err(|e| format!("could not encode JPEG: {e}"))?;
    let page_img = PageImage { page: 1, width: rgb.width(), height: rgb.height(), jpeg };
    let mut out = Extracted { units: 1, ..Default::default() };
    if max_images > 0 {
        out.text.push_str("--- Page 1: image attached (page 1) ---");
        out.images.push(page_img);
    } else {
        out.over_limit.push(1);
        out.ocr_candidates.push(page_img);
    }
    Ok(out)
}

fn has_image(doc: &lopdf::Document, page_id: lopdf::ObjectId) -> bool {
    doc.get_page_images(page_id).is_ok_and(|v| !v.is_empty())
}

/// The largest image on a page as a JPEG no longer than [`PAGE_MAX_SIDE`], turned upright per
/// the page's `/Rotate`.
fn page_image(doc: &lopdf::Document, page_id: lopdf::ObjectId) -> Option<(u32, u32, Vec<u8>)> {
    let images = doc.get_page_images(page_id).ok()?;
    let im = images.iter().max_by_key(|i| i.width * i.height)?;
    let (w, h) = (u32::try_from(im.width).ok()?, u32::try_from(im.height).ok()?);
    if w < 16 || h < 16 || w as u64 * h as u64 > 100_000_000 {
        return None;
    }
    let filters = im.filters.clone().unwrap_or_default();
    let img: image::DynamicImage = match filters.last().map(String::as_str) {
        Some("DCTDecode") if filters.len() == 1 => image::load_from_memory_with_format(im.content, image::ImageFormat::Jpeg).ok()?,
        None | Some("FlateDecode") | Some("LZWDecode") => {
            let raw = doc.get_object(im.id).ok()?.as_stream().ok()?.decompressed_content().ok()?;
            raw_pixels(&raw, w, h, im.color_space.as_deref(), im.bits_per_component.unwrap_or(8), im.origin_dict)?
        }
        _ => return None, // JPXDecode, JBIG2Decode, CCITTFaxDecode, ...
    };
    let img = match rotation(doc, page_id) {
        90 => img.rotate90(),
        180 => img.rotate180(),
        270 => img.rotate270(),
        _ => img,
    };
    let img = if img.width().max(img.height()) > PAGE_MAX_SIDE {
        img.resize(PAGE_MAX_SIDE, PAGE_MAX_SIDE, image::imageops::FilterType::Lanczos3)
    } else {
        img
    };
    let rgb = img.to_rgb8();
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 88).encode_image(&rgb).ok()?;
    Some((rgb.width(), rgb.height(), jpeg))
}

/// Uncompressed image samples: 8-bit gray / RGB / CMYK, and 1-bit gray (fax-like scans stored
/// as Flate).
fn raw_pixels(raw: &[u8], w: u32, h: u32, cs: Option<&str>, bpc: i64, dict: &lopdf::Dictionary) -> Option<image::DynamicImage> {
    let comps = match cs {
        Some("DeviceGray") | Some("CalGray") => 1,
        Some("DeviceRGB") | Some("CalRGB") => 3,
        Some("DeviceCMYK") => 4,
        // The ICC profile's component count is in another object; infer it from the data size.
        Some("ICCBased") => {
            let px = w as usize * h as usize;
            match raw.len() {
                l if l >= px * 3 => 3,
                l if l >= px => 1,
                _ => return None,
            }
        }
        // 1-bit image masks have no colour space.
        None if bpc == 1 => 1,
        _ => return None,
    };
    let (wu, hu) = (w as usize, h as usize);
    match (bpc, comps) {
        (8, 1) => image::GrayImage::from_raw(w, h, raw.get(..wu * hu)?.to_vec()).map(image::DynamicImage::ImageLuma8),
        (8, 3) => image::RgbImage::from_raw(w, h, raw.get(..wu * hu * 3)?.to_vec()).map(image::DynamicImage::ImageRgb8),
        (8, 4) => {
            let px = raw.get(..wu * hu * 4)?;
            let rgb: Vec<u8> = px
                .chunks_exact(4)
                .flat_map(|p| {
                    let k = 255 - p[3] as u16;
                    [p[0], p[1], p[2]].map(|c| ((255 - c as u16) * k / 255) as u8)
                })
                .collect();
            image::RgbImage::from_raw(w, h, rgb).map(image::DynamicImage::ImageRgb8)
        }
        (1, 1) => {
            // 0 = black, 1 = white (also for image masks: 0 paints); /Decode [1 0] swaps them.
            let inverted = dict
                .get(b"Decode")
                .ok()
                .and_then(|d| d.as_array().ok())
                .and_then(|a| a.first().and_then(|v| v.as_float().ok()))
                .is_some_and(|v| v > 0.5);
            let stride = wu.div_ceil(8);
            let rows = raw.get(..stride * hu)?;
            let mut px = Vec::with_capacity(wu * hu);
            for row in rows.chunks_exact(stride) {
                for x in 0..wu {
                    let bit = (row[x / 8] >> (7 - x % 8)) & 1 == 1;
                    px.push(if bit != inverted { 255 } else { 0 });
                }
            }
            image::GrayImage::from_raw(w, h, px).map(image::DynamicImage::ImageLuma8)
        }
        _ => None,
    }
}

/// The page's `/Rotate` (inherited from parent `Pages` nodes), normalized to 0/90/180/270.
fn rotation(doc: &lopdf::Document, page_id: lopdf::ObjectId) -> i64 {
    let mut node = doc.get_dictionary(page_id).ok();
    for _ in 0..32 {
        let Some(d) = node else { break };
        if let Ok(r) = d.get(b"Rotate").and_then(|r| r.as_i64()) {
            return r.rem_euclid(360);
        }
        node = d.get(b"Parent").and_then(|p| p.as_reference()).and_then(|id| doc.get_dictionary(id)).ok();
    }
    0
}

// ───────────────────────── Office Open XML ─────────────────────────

type Zip<'a> = zip::ZipArchive<Cursor<&'a [u8]>>;

fn open_zip(data: &[u8]) -> Result<Zip<'_>, String> {
    zip::ZipArchive::new(Cursor::new(data)).map_err(|e| format!("not a valid Office file: {e}"))
}

fn read_part(zip: &mut Zip<'_>, name: &str) -> Result<Vec<u8>, String> {
    let f = zip.by_name(name).map_err(|e| format!("{name}: {e}"))?;
    let mut buf = Vec::new();
    f.take(MAX_PART_BYTES + 1).read_to_end(&mut buf).map_err(|e| format!("{name}: {e}"))?;
    if buf.len() as u64 > MAX_PART_BYTES {
        return Err(format!("{name} is too large"));
    }
    Ok(buf)
}

/// XML events reduced to what the walkers need: element local names and text.
enum Ev<'a, 'b> {
    Open(&'b BytesStart<'a>, bool),
    Close(&'b [u8]),
    Text(&'b str),
}

fn walk(xml: &[u8], mut f: impl FnMut(Ev<'_, '_>)) -> Result<(), String> {
    let mut r = quick_xml::Reader::from_reader(xml);
    let mut buf = Vec::new();
    loop {
        match r.read_event_into(&mut buf).map_err(|e| format!("bad XML: {e}"))? {
            Event::Start(e) => f(Ev::Open(&e, false)),
            Event::Empty(e) => {
                f(Ev::Open(&e, true));
                f(Ev::Close(e.local_name().as_ref()));
            }
            Event::End(e) => f(Ev::Close(e.local_name().as_ref())),
            Event::Text(t) => {
                if let Ok(s) = t.xml_content() {
                    f(Ev::Text(&s));
                }
            }
            Event::CData(t) => {
                if let Ok(s) = t.decode() {
                    f(Ev::Text(&s));
                }
            }
            Event::GeneralRef(r) => {
                let s = if r.is_char_ref() {
                    r.resolve_char_ref().ok().flatten().map(String::from)
                } else {
                    r.decode().ok().and_then(|n| quick_xml::escape::resolve_predefined_entity(&n)).map(String::from)
                };
                if let Some(s) = s {
                    f(Ev::Text(&s));
                }
            }
            Event::Eof => return Ok(()),
            _ => {}
        }
        buf.clear();
    }
}

fn attr(e: &BytesStart<'_>, local: &[u8]) -> Option<String> {
    e.attributes()
        .flatten()
        .find(|a| a.key.local_name().as_ref() == local)
        .and_then(|a| {
            // Only ASCII values are read here (style names, numbers), so UTF-8 is enough.
            let raw = std::str::from_utf8(&a.value).ok()?;
            quick_xml::escape::unescape(raw).ok().map(|v| v.into_owned())
        })
}

/// `word/document.xml`: paragraphs, headings (as `#`), list items (as `-`) and tables (as rows of
/// `|`-separated cells).
fn docx(data: &[u8]) -> Result<Extracted, String> {
    let mut zip = open_zip(data)?;
    let xml = read_part(&mut zip, "word/document.xml")?;
    let mut out = String::new();
    let mut in_text = false;
    let mut table = 0usize;
    let mut para_start = 0usize;
    walk(&xml, |ev| match ev {
        Ev::Open(e, empty) => match e.local_name().as_ref() {
            b"p" => para_start = out.len(),
            b"t" if !empty => in_text = true,
            b"tab" => out.push('\t'),
            b"br" | b"cr" => out.push(if table > 0 { ' ' } else { '\n' }),
            b"tbl" => {
                table += 1;
                out.push('\n');
            }
            b"tr" => out.push_str("| "),
            b"pStyle" if table == 0 => {
                let style = attr(e, b"val").unwrap_or_default().to_ascii_lowercase();
                let level = style
                    .strip_prefix("heading")
                    .and_then(|n| n.trim().parse::<usize>().ok())
                    .or((style == "title").then_some(1));
                if let Some(l) = level {
                    out.insert_str(para_start, &format!("{} ", "#".repeat(l.clamp(1, 6))));
                }
            }
            b"numPr" if table == 0 => out.insert_str(para_start, "- "),
            _ => {}
        },
        Ev::Close(name) => match name {
            b"t" => in_text = false,
            b"p" => out.push(if table > 0 { ' ' } else { '\n' }),
            b"tc" => out.push_str("| "),
            b"tr" => out.push('\n'),
            b"tbl" => {
                table = table.saturating_sub(1);
                out.push('\n');
            }
            _ => {}
        },
        Ev::Text(s) => {
            if in_text {
                out.push_str(s);
            }
        }
    })?;
    Ok(Extracted { text: out, units: 1, ..Default::default() })
}

/// Slides in order (`slide2` before `slide10`), each under a `## Slide N` heading.
fn pptx(data: &[u8]) -> Result<Extracted, String> {
    let mut zip = open_zip(data)?;
    let mut slides: Vec<(u32, String)> = zip
        .file_names()
        .filter_map(|n| {
            let num = n.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?.parse().ok()?;
            Some((num, n.to_string()))
        })
        .collect();
    slides.sort();
    let mut out = String::new();
    for (num, name) in &slides {
        let xml = read_part(&mut zip, name)?;
        out.push_str(&format!("\n\n## Slide {num}\n"));
        let mut in_text = false;
        walk(&xml, |ev| match ev {
            Ev::Open(e, empty) => match e.local_name().as_ref() {
                b"t" if !empty => in_text = true,
                b"br" => out.push('\n'),
                _ => {}
            },
            Ev::Close(b"t") => in_text = false,
            Ev::Close(b"p") => out.push('\n'),
            Ev::Close(_) => {}
            Ev::Text(s) => {
                if in_text {
                    out.push_str(s);
                }
            }
        })?;
    }
    Ok(Extracted { text: out, units: slides.len(), ..Default::default() })
}

// ─────────────────────────── OpenDocument ───────────────────────────

/// `content.xml` of an `.odt` / `.odp`: paragraphs and headings; for presentations each page
/// gets a `## Slide N` heading. (Spreadsheets go through calamine.)
fn odf(data: &[u8], slides: bool) -> Result<Extracted, String> {
    let mut zip = open_zip(data)?;
    let xml = read_part(&mut zip, "content.xml")?;
    let mut out = String::new();
    let mut depth = 0usize; // inside text:p / text:h
    let mut pages = 0usize;
    walk(&xml, |ev| match ev {
        Ev::Open(e, empty) => match e.local_name().as_ref() {
            b"p" | b"h" if !empty => {
                if depth == 0 && e.local_name().as_ref() == b"h" {
                    let l = attr(e, b"outline-level").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
                    out.push_str(&format!("{} ", "#".repeat(l.clamp(1, 6))));
                }
                depth += 1;
            }
            b"page" if slides => {
                pages += 1;
                out.push_str(&format!("\n\n## Slide {pages}\n"));
            }
            b"tab" => out.push('\t'),
            b"line-break" => out.push('\n'),
            b"s" => {
                let n = attr(e, b"c").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
                out.push_str(&" ".repeat(n.min(64)));
            }
            b"table-row" => out.push_str("| "),
            _ => {}
        },
        Ev::Close(name) => match name {
            b"p" | b"h" => {
                depth = depth.saturating_sub(1);
                out.push('\n');
            }
            b"table-cell" => out.push_str("| "),
            b"table-row" => out.push('\n'),
            _ => {}
        },
        Ev::Text(s) => {
            if depth > 0 {
                out.push_str(s);
            }
        }
    })?;
    Ok(Extracted { text: out, units: if slides { pages } else { 1 }, ..Default::default() })
}

// ─────────────────────────── Spreadsheets ───────────────────────────

/// Every sheet under `## Sheet: name`, one row per line, cells separated by tabs. Empty rows and
/// trailing empty cells are left out.
fn sheet(data: &[u8]) -> Result<Extracted, String> {
    use calamine::{Data, Reader};
    let mut wb = calamine::open_workbook_auto_from_rs(Cursor::new(data)).map_err(|e| e.to_string())?;
    let names = wb.sheet_names().to_vec();
    let mut out = String::new();
    for name in &names {
        let Ok(range) = wb.worksheet_range(name) else { continue };
        out.push_str(&format!("\n\n## Sheet: {name}\n"));
        for row in range.rows() {
            let last = row.iter().rposition(|c| !matches!(c, Data::Empty));
            let Some(last) = last else { continue };
            let cells: Vec<String> = row[..=last].iter().map(cell).collect();
            out.push_str(&cells.join("\t"));
            out.push('\n');
        }
    }
    Ok(Extracted { text: out, units: names.len(), ..Default::default() })
}

fn cell(c: &calamine::Data) -> String {
    use calamine::{Data, DataType};
    match c {
        Data::Empty => String::new(),
        Data::Float(f) if f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", *f as i64),
        Data::DateTime(_) => match c.as_datetime() {
            Some(dt) if dt.time() == chrono::NaiveTime::MIN => dt.format("%Y-%m-%d").to_string(),
            Some(dt) => dt.format("%Y-%m-%d %H:%M:%S").to_string(),
            None => c.to_string(),
        },
        // Keep each row on one line.
        Data::String(s) => s.replace(['\t', '\r', '\n'], " "),
        other => other.to_string(),
    }
}

// ─────────────────────────────── Output ───────────────────────────────

/// Trim trailing spaces, drop NULs and other control characters, and collapse runs of blank
/// lines (PDF text in particular is full of them).
fn tidy(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank = 0;
    for line in s.lines() {
        let line: String = line.chars().filter(|c| !c.is_control() || *c == '\t').collect();
        let line = line.trim_end();
        if line.trim().is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
            out.push('\n');
        } else {
            blank = 0;
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn viewable_sniffs_bytes_not_names() {
        assert_eq!(viewable(b"%PDF-1.4 x".to_vec()).unwrap().0, "application/pdf");
        assert_eq!(viewable(vec![0xFF, 0xD8, 0xFF, 0xE0]).unwrap().0, "image/jpeg");
        assert!(viewable(b"<html><script>alert(1)</script>".to_vec()).is_err());
        assert!(viewable(b"<svg onload=alert(1)>".to_vec()).is_err());
        let mut tif = Cursor::new(Vec::new());
        image::DynamicImage::new_luma8(3, 2).write_to(&mut tif, image::ImageFormat::Tiff).unwrap();
        let (mime, png) = viewable(tif.into_inner()).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(image::load_from_memory(&png).unwrap().width(), 3);
    }

    #[test]
    fn doc_name_from_url_and_content_type() {
        let u = |s: &str| reqwest::Url::parse(s).unwrap();
        assert_eq!(doc_name(&u("https://h/a/1~X~BILLING%20AKHIR.pdf"), ""), "1~X~BILLING AKHIR.pdf");
        assert_eq!(doc_name(&u("https://h/get?id=7"), "application/pdf"), "get.pdf");
        assert_eq!(doc_name(&u("https://h/"), "application/pdf; charset=binary"), "document.pdf");
        assert_eq!(doc_name(&u("https://h/a.docx"), "application/octet-stream"), "a.docx");
        assert_eq!(doc_name(&u("https://h/scan.jpg"), "image/jpeg"), "scan.jpg");
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("%E2%9C%93ok%zz"), "\u{2713}ok%zz");
    }

    fn zip_of(parts: &[(&str, &str)]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let opt = zip::write::SimpleFileOptions::default();
        for (name, body) in parts {
            w.start_file(*name, opt).unwrap();
            w.write_all(body.as_bytes()).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn detect_checks_extension_and_magic() {
        let z = zip_of(&[("a", "b")]);
        assert_eq!(Kind::detect("Laporan.DOCX", &z), Ok(Kind::Docx));
        assert_eq!(Kind::detect("x.pdf", b"%PDF-1.7\n..."), Ok(Kind::Pdf));
        assert!(Kind::detect("x.pdf", &z).is_err());
        assert!(Kind::detect("x.docx", b"%PDF-1.7").is_err());
        assert!(Kind::detect("old.doc", &z).unwrap_err().contains(".docx"));
        assert!(Kind::detect("x.exe", &z).is_err());
    }

    #[test]
    fn docx_headings_lists_tables_entities() {
        let doc = r#"<?xml version="1.0"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Judul</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">Satu </w:t></w:r><w:r><w:t>&amp; dua</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr><w:r><w:t>butir</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
<w:p><w:r><w:t>akhir</w:t><w:tab/><w:t>x</w:t></w:r></w:p>
</w:body></w:document>"#;
        let z = zip_of(&[("word/document.xml", doc)]);
        let t = extract_doc(Kind::Docx, &z).unwrap().text;
        assert_eq!(t, "# Judul\nSatu & dua\n- butir\n\n| A | B |\n\nakhir\tx");
    }

    #[test]
    fn pptx_slides_in_numeric_order() {
        let slide = |s: &str| format!(r#"<p:sld xmlns:p="p" xmlns:a="a"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{s}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#);
        let (s1, s2, s10) = (slide("satu"), slide("dua"), slide("sepuluh"));
        let z = zip_of(&[("ppt/slides/slide10.xml", &s10), ("ppt/slides/slide2.xml", &s2), ("ppt/slides/slide1.xml", &s1)]);
        let out = extract_doc(Kind::Pptx, &z).unwrap();
        assert_eq!(out.units, 3);
        assert_eq!(out.text, "## Slide 1\nsatu\n\n## Slide 2\ndua\n\n## Slide 10\nsepuluh");
    }

    #[test]
    fn odt_paragraphs_and_headings() {
        let c = r#"<office:document-content xmlns:office="o" xmlns:text="t"><office:body><office:text>
<text:h text:outline-level="2">Bab</text:h><text:p>a<text:s text:c="2"/>b<text:tab/>c</text:p>
</office:text></office:body></office:document-content>"#;
        let z = zip_of(&[("content.xml", c)]);
        assert_eq!(extract_doc(Kind::Odt, &z).unwrap().text, "## Bab\na  b\tc");
    }

    #[test]
    fn pdf_text_by_page() {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" });
        let resources_id = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font_id } });
        let mut kids = vec![];
        for text in ["Halo dunia", "Halaman dua"] {
            let content = Content {
                operations: vec![
                    Operation::new("BT", vec![]),
                    Operation::new("Tf", vec!["F1".into(), 24.into()]),
                    Operation::new("Td", vec![72.into(), 700.into()]),
                    Operation::new("Tj", vec![Object::string_literal(text)]),
                    Operation::new("ET", vec![]),
                ],
            };
            let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
            let page_id = doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => content_id });
            kids.push(page_id.into());
        }
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Kids" => kids, "Count" => 2,
                "Resources" => resources_id, "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();

        let out = extract_doc(Kind::Pdf, &bytes).unwrap();
        assert_eq!(out.units, 2);
        assert!(out.text.contains("--- Page 1 ---") && out.text.contains("Halo dunia"), "{}", out.text);
        assert!(out.text.contains("--- Page 2 ---") && out.text.contains("Halaman dua"), "{}", out.text);
    }

    /// A three-page PDF: a text page, a scan stored as JPEG on a page rotated 90°, and a 1-bit
    /// fax-like scan stored as Flate.
    #[test]
    fn scanned_pdf_pages_become_images() {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" });
        let draw_image = Content {
            operations: vec![
                Operation::new("q", vec![]),
                Operation::new("cm", vec![595.into(), 0.into(), 0.into(), 842.into(), 0.into(), 0.into()]),
                Operation::new("Do", vec!["Im1".into()]),
                Operation::new("Q", vec![]),
            ],
        }
        .encode()
        .unwrap();
        let mut kids: Vec<Object> = vec![];

        // page 1: text
        let text = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 18.into()]),
                Operation::new("Td", vec![72.into(), 700.into()]),
                Operation::new("Tj", vec![Object::string_literal("Surat pengantar klaim rawat jalan")]),
                Operation::new("ET", vec![]),
            ],
        };
        let c = doc.add_object(Stream::new(dictionary! {}, text.encode().unwrap()));
        let res = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font_id } });
        kids.push(doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => c, "Resources" => res }).into());

        // page 2: JPEG scan, 300x200, page rotated 90°
        let mut jpeg = Vec::new();
        let rgb = image::RgbImage::from_fn(300, 200, |x, _| image::Rgb([(x % 256) as u8, 120, 200]));
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90).encode_image(&rgb).unwrap();
        let im = doc.add_object(Stream::new(
            dictionary! { "Type" => "XObject", "Subtype" => "Image", "Width" => 300, "Height" => 200,
                          "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "Filter" => "DCTDecode" },
            jpeg,
        ));
        let c = doc.add_object(Stream::new(dictionary! {}, draw_image.clone()));
        let res = doc.add_object(dictionary! { "XObject" => dictionary! { "Im1" => im } });
        kids.push(doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => c, "Resources" => res, "Rotate" => 90 }).into());

        // page 3: 1-bit scan, 64x32, left half black
        let mut bits = Vec::new();
        for _ in 0..32 {
            bits.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        }
        let mut s = Stream::new(
            dictionary! { "Type" => "XObject", "Subtype" => "Image", "Width" => 64, "Height" => 32,
                          "ColorSpace" => "DeviceGray", "BitsPerComponent" => 1 },
            bits,
        );
        s.compress().unwrap();
        let im = doc.add_object(s);
        let c = doc.add_object(Stream::new(dictionary! {}, draw_image));
        let res = doc.add_object(dictionary! { "XObject" => dictionary! { "Im1" => im } });
        kids.push(doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => c, "Resources" => res }).into());

        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Kids" => kids, "Count" => 3,
                "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();

        let out = extract_doc(Kind::Pdf, &bytes).unwrap();
        assert_eq!(out.units, 3);
        assert!(out.text.contains("--- Page 1 ---") && out.text.contains("klaim rawat jalan"), "{}", out.text);
        assert!(out.text.contains("Page 2: scanned") && out.text.contains("Page 3: scanned"), "{}", out.text);
        assert_eq!(out.images.iter().map(|i| i.page).collect::<Vec<_>>(), vec![2, 3]);
        // rotated: 300x200 becomes 200x300
        assert_eq!((out.images[0].width, out.images[0].height), (200, 300));
        let p3 = image::load_from_memory(&out.images[1].jpeg).unwrap().to_luma8();
        assert_eq!(p3.dimensions(), (64, 32));
        assert!(p3.get_pixel(5, 5).0[0] < 60 && p3.get_pixel(60, 5).0[0] > 200, "left black, right white");
        assert!(out.skipped.is_empty());

        // image limit: the second scan is skipped and reported
        let out = extract_doc_with(Kind::Pdf, &bytes, 1).unwrap();
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.over_limit, vec![3]);
        assert!(out.skipped.is_empty());
        assert!(out.text.contains("(Scanned pages not included: 3)"), "{}", out.text);
    }

    /// Manual check on a real file:
    /// `CMOD_DOC=report.pdf cargo test -p cmod-studio docs::tests::real_file -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_file() {
        let path = std::env::var("CMOD_DOC").expect("set CMOD_DOC to a document path");
        let data = std::fs::read(&path).unwrap();
        let kind = Kind::detect(&path, &data).unwrap();
        let t0 = std::time::Instant::now();
        let out = extract_doc(kind, &data).unwrap();
        let head: String = out.text.chars().take(1500).collect();
        println!("{kind:?} units={} chars={} in {:?}\n{head}", out.units, out.text.chars().count(), t0.elapsed());
    }

    #[test]
    fn tidy_collapses_blank_lines() {
        assert_eq!(tidy("a  \n\n\n\nb\u{0}c\n\n"), "a\n\nbc");
    }
}
