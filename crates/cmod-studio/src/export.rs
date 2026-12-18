//! Pure-Rust Office Open XML (`.xlsx`) generator + download endpoints for cmod Studio.
//!
//! Produces real multi-sheet Excel workbooks with styled navy headers, frozen header rows,
//! auto-fitted column widths, and proper numeric formatting (`#,##0`) using `zip` (already in
//! `Cargo.toml`, zero extra dependencies).

use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::api::{ApiError, ApiResult};
use crate::Studio;

#[derive(Debug, Deserialize)]
pub struct ExcelSheetReq {
    pub name: String,
    pub columns: Vec<String>,
    #[serde(default)]
    pub rows: Vec<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
pub struct ExportExcelReq {
    #[serde(default)]
    pub filename: Option<String>,
    pub sheets: Vec<ExcelSheetReq>,
}

fn exports_dir(s: &Studio) -> PathBuf {
    s.workspaces
        .cfg
        .root
        .parent()
        .map(|p| p.join("exports"))
        .unwrap_or_else(|| PathBuf::from("/tmp/cmod-studio-exports"))
}

fn new_export_id() -> String {
    let mut rnd = [0u8; 6];
    let _ = getrandom::getrandom(&mut rnd);
    let mut hex = String::with_capacity(12);
    for b in rnd {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    format!("xl_{hex}")
}

fn sanitize_filename(raw: &str) -> String {
    let base: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = base.trim().trim_matches('.');
    let mut name = if trimmed.is_empty() {
        "export.xlsx".to_string()
    } else {
        trimmed.to_string()
    };
    if !name.to_ascii_lowercase().ends_with(".xlsx") {
        name.push_str(".xlsx");
    }
    if name.len() > 120 {
        name.truncate(115);
        if !name.to_ascii_lowercase().ends_with(".xlsx") {
            name.push_str(".xlsx");
        }
    }
    name
}

fn sanitize_sheet_name(raw: &str, idx: usize) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| !matches!(c, '\\' | '/' | '?' | '*' | '[' | ']' | ':'))
        .take(31)
        .collect();
    let t = cleaned.trim();
    if t.is_empty() {
        format!("Sheet{}", idx + 1)
    } else {
        t.to_string()
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            // Strip illegal XML 1.0 control chars except tab/newline/cr.
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
}

fn col_letters(mut idx: usize) -> String {
    let mut s = String::new();
    loop {
        let rem = idx % 26;
        s.insert(0, (b'A' + rem as u8) as char);
        if idx < 26 {
            break;
        }
        idx = idx / 26 - 1;
    }
    s
}

/// Parses clean integer/decimal numbers or Indonesian currency strings like `"Rp 850.000"`.
fn parse_cell_number(v: &Value) -> Option<(f64, bool)> {
    match v {
        Value::Number(n) => n.as_f64().map(|f| (f, f.fract().abs() < 1e-9)),
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return None;
            }
            // Strip leading "Rp" / "IDR" for numeric pricing columns
            let body = t
                .strip_prefix("Rp.")
                .or_else(|| t.strip_prefix("Rp"))
                .or_else(|| t.strip_prefix("IDR"))
                .map(str::trim)
                .unwrap_or(t);
            let is_currency = body.len() < t.len();
            // Pure integer with optional Indonesian thousand dots (e.g. "1.850.000")
            if body.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',' || b == b'-') {
                // Keep leading-zero codes like "0021" as TEXT!
                if !is_currency && body.starts_with('0') && body.len() > 1 && !body.starts_with("0.") {
                    return None;
                }
                let dots = body.matches('.').count();
                let commas = body.matches(',').count();
                let normalized = if dots >= 1 && commas == 0 && body.rsplit_once('.').is_some_and(|(_, r)| r.len() == 3) {
                    body.replace('.', "")
                } else if commas >= 1 && dots == 0 && body.rsplit_once(',').is_some_and(|(_, r)| r.len() == 3) {
                    body.replace(',', "")
                } else if dots == 0 && commas == 0 {
                    body.to_string()
                } else {
                    return None;
                };
                if let Ok(n) = normalized.parse::<f64>() {
                    if n.is_finite() {
                        return Some((n, n.fract().abs() < 1e-9));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn cell_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(b) => if *b { "TRUE".into() } else { "FALSE".into() },
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Builds a valid multi-sheet `.xlsx` archive in memory.
pub fn build_xlsx_bytes(sheets: &[ExcelSheetReq]) -> Result<Vec<u8>, String> {
    if sheets.is_empty() {
        return Err("at least one sheet is required".into());
    }
    let mut buf = Cursor::new(Vec::new());
    let mut zip = ZipWriter::new(&mut buf);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    // Deduplicate sanitized sheet names.
    let mut sheet_names = Vec::with_capacity(sheets.len());
    let mut used_names = std::collections::HashSet::new();
    for (i, sh) in sheets.iter().enumerate() {
        let mut name = sanitize_sheet_name(&sh.name, i);
        let mut suffix = 2usize;
        while !used_names.insert(name.to_ascii_lowercase()) {
            let sfx = format!("_{suffix}");
            let max_base = 31usize.saturating_sub(sfx.len());
            name = format!("{}{}", name.chars().take(max_base).collect::<String>(), sfx);
            suffix += 1;
        }
        sheet_names.push(name);
    }

    // 1. [Content_Types].xml
    let mut ct = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"#,
    );
    for i in 0..sheets.len() {
        ct.push_str(&format!(
            "\n  <Override PartName=\"/xl/worksheets/sheet{}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>",
            i + 1
        ));
    }
    ct.push_str("\n</Types>");
    zip.start_file("[Content_Types].xml", opts).map_err(|e| e.to_string())?;
    zip.write_all(ct.as_bytes()).map_err(|e| e.to_string())?;

    // 2. _rels/.rels
    let root_rels = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;
    zip.start_file("_rels/.rels", opts).map_err(|e| e.to_string())?;
    zip.write_all(root_rels.as_bytes()).map_err(|e| e.to_string())?;

    // 3. xl/workbook.xml & xl/_rels/workbook.xml.rels
    let mut wb = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>"#,
    );
    let mut wb_rels = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdStyle" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>"#,
    );
    for (i, name) in sheet_names.iter().enumerate() {
        wb.push_str(&format!(
            "\n    <sheet name=\"{}\" sheetId=\"{}\" r:id=\"rId{}\"/>",
            xml_escape(name),
            i + 1,
            i + 1
        ));
        wb_rels.push_str(&format!(
            "\n  <Relationship Id=\"rId{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet{}.xml\"/>",
            i + 1,
            i + 1
        ));
    }
    wb.push_str("\n  </sheets>\n</workbook>");
    wb_rels.push_str("\n</Relationships>");
    zip.start_file("xl/workbook.xml", opts).map_err(|e| e.to_string())?;
    zip.write_all(wb.as_bytes()).map_err(|e| e.to_string())?;
    zip.start_file("xl/_rels/workbook.xml.rels", opts).map_err(|e| e.to_string())?;
    zip.write_all(wb_rels.as_bytes()).map_err(|e| e.to_string())?;

    // 4. xl/styles.xml (style 0 = normal, style 1 = navy bold header, style 2 = #,##0 integer, style 3 = #,##0.00 decimal)
    let styles = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFD1D5DB"/></left>
      <right style="thin"><color rgb="FFD1D5DB"/></right>
      <top style="thin"><color rgb="FFD1D5DB"/></top>
      <bottom style="thin"><color rgb="FFD1D5DB"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="4">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1"/>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
    <xf numFmtId="3" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
    <xf numFmtId="4" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>
  </cellXfs>
</styleSheet>"#;
    zip.start_file("xl/styles.xml", opts).map_err(|e| e.to_string())?;
    zip.write_all(styles.as_bytes()).map_err(|e| e.to_string())?;

    // 5. Worksheets
    for (i, sh) in sheets.iter().enumerate() {
        let n_cols = sh
            .columns
            .len()
            .max(sh.rows.iter().map(Vec::len).max().unwrap_or(0))
            .max(1);
        let mut widths = vec![10usize; n_cols];
        for (c, h) in sh.columns.iter().enumerate() {
            widths[c] = widths[c].max(h.chars().count() + 3);
        }
        for row in &sh.rows {
            for (c, v) in row.iter().enumerate().take(n_cols) {
                let len = cell_text(v).chars().count() + 2;
                widths[c] = widths[c].max(len).min(55);
            }
        }

        let mut ws = String::with_capacity(4096);
        ws.push_str(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>
  <cols>"#,
        );
        for (c, w) in widths.iter().enumerate() {
            ws.push_str(&format!(
                "\n    <col min=\"{}\" max=\"{}\" width=\"{}\" customWidth=\"1\"/>",
                c + 1,
                c + 1,
                w
            ));
        }
        ws.push_str("\n  </cols>\n  <sheetData>");

        // Header row (row 1, style 1)
        ws.push_str("\n    <row r=\"1\" ht=\"22\" customHeight=\"1\">");
        for (c, h) in sh.columns.iter().enumerate() {
            let cell_ref = format!("{}1", col_letters(c));
            ws.push_str(&format!(
                "<c r=\"{cell_ref}\" s=\"1\" t=\"inlineStr\"><is><t>{}</t></is></c>",
                xml_escape(h)
            ));
        }
        ws.push_str("</row>");

        // Data rows (row 2..)
        for (r_idx, row) in sh.rows.iter().enumerate() {
            let r_num = r_idx + 2;
            ws.push_str(&format!("\n    <row r=\"{r_num}\">"));
            for (c, v) in row.iter().enumerate().take(n_cols) {
                let cell_ref = format!("{}{}", col_letters(c), r_num);
                if let Some((num, is_int)) = parse_cell_number(v) {
                    let style = if is_int { 2 } else { 3 };
                    ws.push_str(&format!("<c r=\"{cell_ref}\" s=\"{style}\"><v>{num}</v></c>"));
                } else {
                    let txt = cell_text(v);
                    ws.push_str(&format!(
                        "<c r=\"{cell_ref}\" s=\"0\" t=\"inlineStr\"><is><t>{}</t></is></c>",
                        xml_escape(&txt)
                    ));
                }
            }
            ws.push_str("</row>");
        }
        ws.push_str("\n  </sheetData>\n</worksheet>");

        zip.start_file(format!("xl/worksheets/sheet{}.xml", i + 1), opts)
            .map_err(|e| e.to_string())?;
        zip.write_all(ws.as_bytes()).map_err(|e| e.to_string())?;
    }

    zip.finish().map_err(|e| e.to_string())?;
    Ok(buf.into_inner())
}

/// `POST /studio/v1/exports/excel` — generates a real `.xlsx` workbook and returns a download URL.
pub async fn create_excel(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(req): Json<ExportExcelReq>,
) -> ApiResult<Json<Value>> {
    let _tenant = s.tenant(&headers)?;
    if req.sheets.is_empty() || req.sheets.len() > 20 {
        return Err(ApiError::bad_request("sheets must contain between 1 and 20 worksheets"));
    }
    let filename = sanitize_filename(req.filename.as_deref().unwrap_or("export.xlsx"));
    let total_rows: usize = req.sheets.iter().map(|sh| sh.rows.len()).sum();
    let sheet_count = req.sheets.len();
    let bytes = tokio::task::spawn_blocking(move || build_xlsx_bytes(&req.sheets))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
        .map_err(ApiError::bad_request)?;

    let id = new_export_id();
    let dir = exports_dir(&s);
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;
    let path = dir.join(format!("{id}.xlsx"));
    tokio::fs::write(&path, &bytes)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?;

    let url = format!("/studio/v1/exports/{id}/{}", filename.replace(' ', "_"));
    Ok(Json(json!({
        "ok": true,
        "id": id,
        "filename": filename,
        "url": url,
        "sheets": sheet_count,
        "rows": total_rows,
        "size": bytes.len(),
    })))
}

/// `GET /studio/v1/exports/{id}/{filename}` — downloads a previously generated `.xlsx` file.
pub async fn download_export(
    State(s): State<Arc<Studio>>,
    headers: HeaderMap,
    AxumPath((id, filename)): AxumPath<(String, String)>,
) -> ApiResult<Response> {
    let _tenant = s.tenant(&headers)?;
    if !id.starts_with("xl_") || id.len() > 32 || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(ApiError::bad_request("invalid export id"));
    }
    let path = exports_dir(&s).join(format!("{id}.xlsx"));
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|_| ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "export file not found"))?;
    let safe = sanitize_filename(&filename).replace('"', "");
    Ok((
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("attachment; filename=\"{safe}\""))
                    .unwrap_or_else(|_| HeaderValue::from_static("attachment; filename=\"export.xlsx\"")),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("private, max-age=3600")),
        ],
        bytes,
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use calamine::{open_workbook_auto_from_rs, Reader};

    #[test]
    fn generated_xlsx_roundtrips_with_calamine() {
        let bytes = build_xlsx_bytes(&[ExcelSheetReq {
            name: "Perbandingan Tarif".into(),
            columns: vec!["Kode".into(), "Rumah Sakit".into(), "Kelas 1".into()],
            rows: vec![
                vec![json!("0021"), json!("Siloam Lippo Village"), json!("Rp 1.250.000")],
                vec![json!("0060"), json!("RS Harapan Bunda"), json!(850000)],
            ],
        }])
        .unwrap();
        let mut wb = open_workbook_auto_from_rs(Cursor::new(bytes)).unwrap();
        assert_eq!(wb.sheet_names(), vec!["Perbandingan Tarif"]);
        let range = wb.worksheet_range("Perbandingan Tarif").unwrap();
        let rows: Vec<Vec<String>> = range.rows().map(|r| r.iter().map(|c| c.to_string()).collect()).collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], vec!["Kode", "Rumah Sakit", "Kelas 1"]);
        // Leading-zero provider code "0021" stays string; prices become numeric!
        assert_eq!(rows[1][0], "0021");
        assert_eq!(rows[1][2], "1250000");
        assert_eq!(rows[2][2], "850000");
    }
}
