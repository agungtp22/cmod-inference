//! `/studio/v1/extract`: plain text from documents attached in the web UI, so a text-only model
//! can read them. The UI sends the file bytes and inlines the returned text into the prompt like
//! any other attached text file.
//!
//! Supported: PDF (text layer only, no OCR), Word (`.docx`), PowerPoint (`.pptx`), Excel
//! (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`) and OpenDocument (`.odt`, `.odp`, `.ods`). Legacy binary
//! Word / PowerPoint (`.doc`, `.ppt`) are refused with a hint to save them in the newer format.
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
            "doc" | "dot" => return Err("legacy .doc files are not supported: save it as .docx or PDF and attach it again".into()),
            "ppt" | "pps" | "pot" => return Err("legacy .ppt files are not supported: save it as .pptx or PDF and attach it again".into()),
            _ => return Err(format!("unsupported document type .{ext} (PDF, Word, Excel, PowerPoint and OpenDocument are supported)")),
        };
        let zip = data.starts_with(b"PK\x03\x04");
        let ok = match kind {
            Kind::Pdf => data.len() >= 5 && data[..data.len().min(1024)].windows(5).any(|w| w == b"%PDF-"),
            // .xls is OLE2, the rest of the spreadsheets are zips.
            Kind::Sheet => zip || data.starts_with(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]),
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
        }
    }
}

/// Text of a document, plus how many pages / slides / sheets it had.
#[derive(Debug, Default)]
pub struct Extracted {
    pub text: String,
    pub units: usize,
}

pub fn extract_doc(kind: Kind, data: &[u8]) -> Result<Extracted, String> {
    let mut out = match kind {
        Kind::Pdf => pdf(data)?,
        Kind::Docx => docx(data)?,
        Kind::Pptx => pptx(data)?,
        Kind::Sheet => sheet(data)?,
        Kind::Odt => odf(data, false)?,
        Kind::Odp => odf(data, true)?,
    };
    out.text = tidy(&out.text);
    Ok(out)
}

#[derive(Deserialize)]
pub struct ExtractQuery {
    name: String,
    max_chars: Option<usize>,
}

pub async fn extract(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Query(q): Query<ExtractQuery>,
    body: Bytes,
) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    if body.is_empty() {
        return Err(ApiError::bad_request("empty document"));
    }
    if body.len() > MAX_DOC_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("document is larger than {} MB", MAX_DOC_BYTES >> 20),
        ));
    }
    let unreadable = |m: String| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", m);
    let kind = Kind::detect(&q.name, &body).map_err(unreadable)?;
    let max_chars = q.max_chars.unwrap_or(DEFAULT_MAX_CHARS).clamp(1_000, MAX_CHARS);

    let _slot = SLOTS.acquire().await.map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let job = tokio::task::spawn_blocking(move || extract_doc(kind, &body));
    let out = match tokio::time::timeout(TIMEOUT, job).await {
        Err(_) => return Err(unreadable(format!("reading this {} took too long", kind.label()))),
        // A parser panic (malformed file) ends up here, not in the server.
        Ok(Err(_)) => return Err(unreadable(format!("could not read this {} (the file may be damaged)", kind.label()))),
        Ok(Ok(Err(e))) => return Err(unreadable(format!("could not read this {}: {e}", kind.label()))),
        Ok(Ok(Ok(out))) => out,
    };
    if out.text.trim().is_empty() {
        return Err(unreadable(match kind {
            Kind::Pdf => "this PDF has no text layer (probably scanned images); OCR is not supported, attach the pages as images instead".into(),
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
    Ok(Json(json!({
        "name": q.name,
        "kind": kind.label(),
        "units": out.units,
        "chars": total,
        "truncated": truncated,
        "text": text,
    })))
}

// ───────────────────────────── PDF ─────────────────────────────

fn pdf(data: &[u8]) -> Result<Extracted, String> {
    let pages = pdf_extract::extract_text_from_mem_by_pages(data).map_err(|e| e.to_string())?;
    let mut text = String::new();
    for (i, page) in pages.iter().enumerate() {
        if page.trim().is_empty() {
            continue;
        }
        text.push_str(&format!("\n\n--- Page {} ---\n", i + 1));
        text.push_str(page);
    }
    // Pages without text are skipped; a scanned PDF gives an empty result and a clear error upstream.
    Ok(Extracted { text, units: pages.len() })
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
    Ok(Extracted { text: out, units: 1 })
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
    Ok(Extracted { text: out, units: slides.len() })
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
    Ok(Extracted { text: out, units: if slides { pages } else { 1 } })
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
    Ok(Extracted { text: out, units: names.len() })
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
