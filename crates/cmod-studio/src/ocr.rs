//! Local OCR engine using PaddleOCR **PP-OCRv6 medium** ONNX models via `ort` (ONNX Runtime).
//!
//! Pipeline:
//! 1. Text detection (`PaddlePaddle/PP-OCRv6_medium_det_onnx`, DBNet) locates text boxes on a page.
//! 2. Text recognition (`PaddlePaddle/PP-OCRv6_medium_rec_onnx`, SVTR/CTC) reads cropped text lines
//!    in mini-batches of up to 8, preserving reading order (top-to-bottom rows, left-to-right columns).
//!
//! Models are lazy-loaded on first OCR request and (unless `CMOD_OCR_AUTO_DOWNLOAD=0`) downloaded
//! automatically from Hugging Face into `<data_dir>/ocr/pp-ocrv6-medium/`.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, RgbImage};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde_json::{json, Value};
use tokio::sync::OnceCell;

use crate::api::ApiResult;
use crate::Studio;

const DEFAULT_HF_BASE: &str = "https://huggingface.co";
const DET_REPO: &str = "PaddlePaddle/PP-OCRv6_medium_det_onnx";
const REC_REPO: &str = "PaddlePaddle/PP-OCRv6_medium_rec_onnx";

// PP-OCRv6_medium_det parameters (from PaddlePaddle/PP-OCRv6_medium_det_onnx/inference.yml).
const DET_LIMIT_SIDE: u32 = 1280;
const DET_THRESH: f32 = 0.2;
const DET_BOX_THRESH: f32 = 0.45;
const DET_UNCLIP_RATIO: f32 = 1.4;
const DET_MAX_CANDIDATES: usize = 3000;
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];

// PP-OCRv6_medium_rec parameters (from PaddlePaddle/PP-OCRv6_medium_rec_onnx/inference.yml).
const REC_IMG_H: u32 = 48;
const REC_MIN_W: u32 = 320;
const REC_MAX_W: u32 = 3200;
const REC_BATCH_SIZE: usize = 8;
const REC_MIN_SCORE: f32 = 0.3;

const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
pub struct OcrConfig {
    pub enabled: bool,
    pub model_dir: PathBuf,
    pub det_path: PathBuf,
    pub rec_path: PathBuf,
    pub dict_path: PathBuf,
    pub auto_download: bool,
    pub hf_base: String,
    pub threads: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        let model_dir = PathBuf::from("/tmp/cmod-studio-ocr/pp-ocrv6-medium");
        Self {
            enabled: true,
            det_path: model_dir.join("det.onnx"),
            rec_path: model_dir.join("rec.onnx"),
            dict_path: model_dir.join("rec_inference.yml"),
            model_dir,
            auto_download: false,
            hf_base: DEFAULT_HF_BASE.to_string(),
            threads: 4,
        }
    }
}

impl OcrConfig {
    pub fn from_env(data_dir: &Path) -> Self {
        let var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let enabled = match var("CMOD_OCR").as_deref() {
            Some("0" | "false" | "off" | "no") => false,
            _ => !matches!(var("CMOD_OCR_DISABLE").as_deref(), Some("1" | "true" | "yes")),
        };
        let model_dir = var("CMOD_OCR_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("ocr").join("pp-ocrv6-medium"));
        let det_path = var("CMOD_OCR_DET_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| model_dir.join("det.onnx"));
        let rec_path = var("CMOD_OCR_REC_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| model_dir.join("rec.onnx"));
        let dict_path = var("CMOD_OCR_DICT")
            .map(PathBuf::from)
            .unwrap_or_else(|| model_dir.join("rec_inference.yml"));
        let auto_download = !matches!(
            var("CMOD_OCR_AUTO_DOWNLOAD").as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        let hf_base = var("CMOD_OCR_HF_BASE")
            .map(|u| u.trim_end_matches('/').to_string())
            .unwrap_or_else(|| DEFAULT_HF_BASE.to_string());
        let threads = var("CMOD_OCR_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 8))
                    .unwrap_or(4)
            });

        if enabled {
            let ready = det_path.is_file() && rec_path.is_file() && dict_path.is_file();
            tracing::info!(
                dir = %model_dir.display(),
                ready,
                auto_download,
                threads,
                "cmod-studio: local OCR (ONNX PP-OCRv6 medium) enabled"
            );
        } else {
            tracing::info!("cmod-studio: local OCR disabled via env");
        }

        Self {
            enabled,
            model_dir,
            det_path,
            rec_path,
            dict_path,
            auto_download,
            hf_base,
            threads,
        }
    }

    pub fn models_present(&self) -> bool {
        self.det_path.is_file() && self.rec_path.is_file() && self.dict_path.is_file()
    }
}

struct OcrSessions {
    det: Session,
    rec: Session,
    dict: Vec<String>,
}

/// Shared lazy-loaded PP-OCRv6 medium ONNX engine.
pub struct OcrEngine {
    pub config: OcrConfig,
    sessions: OnceCell<Arc<Mutex<OcrSessions>>>,
}

impl Default for OcrEngine {
    fn default() -> Self {
        Self::new(OcrConfig::default())
    }
}

impl OcrEngine {
    pub fn new(config: OcrConfig) -> Self {
        Self {
            config,
            sessions: OnceCell::new(),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.sessions.initialized()
    }

    async fn get_sessions(&self) -> Result<Arc<Mutex<OcrSessions>>, String> {
        if !self.config.enabled {
            return Err("local OCR is disabled".into());
        }
        self.sessions
            .get_or_try_init(|| async {
                self.ensure_models().await?;
                let det_path = self.config.det_path.clone();
                let rec_path = self.config.rec_path.clone();
                let dict_path = self.config.dict_path.clone();
                let threads = self.config.threads;
                tokio::task::spawn_blocking(move || {
                    load_sessions(&det_path, &rec_path, &dict_path, threads)
                })
                .await
                .map_err(|e| format!("OCR init task failed: {e}"))?
                .map(|s| Arc::new(Mutex::new(s)))
            })
            .await
            .cloned()
    }

    async fn ensure_models(&self) -> Result<(), String> {
        if self.config.models_present() {
            return Ok(());
        }
        if !self.config.auto_download {
            return Err(format!(
                "PP-OCRv6 medium ONNX models not found in {} (and CMOD_OCR_AUTO_DOWNLOAD=0)",
                self.config.model_dir.display()
            ));
        }
        std::fs::create_dir_all(&self.config.model_dir)
            .map_err(|e| format!("cannot create OCR model dir: {e}"))?;

        let client = reqwest::Client::builder()
            .timeout(DOWNLOAD_TIMEOUT)
            .user_agent("cmod-studio-ocr/0.1")
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;

        let files = [
            (
                &self.config.det_path,
                format!("{}/{DET_REPO}/resolve/main/inference.onnx", self.config.hf_base),
                "PP-OCRv6_medium_det",
            ),
            (
                &self.config.rec_path,
                format!("{}/{REC_REPO}/resolve/main/inference.onnx", self.config.hf_base),
                "PP-OCRv6_medium_rec",
            ),
            (
                &self.config.dict_path,
                format!("{}/{REC_REPO}/raw/main/inference.yml", self.config.hf_base),
                "PP-OCRv6_medium_rec dict",
            ),
        ];

        for (dest, url, label) in files {
            if dest.is_file() {
                continue;
            }
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
            tracing::info!(model = label, url = %url, dest = %dest.display(), "cmod-studio: downloading OCR model");
            download_atomic(&client, &url, dest).await?;
        }
        Ok(())
    }

    /// Runs PP-OCRv6 medium on an encoded image (JPEG/PNG/WebP/TIFF).
    pub async fn recognize_bytes(&self, bytes: Vec<u8>) -> Result<String, String> {
        let sessions = self.get_sessions().await?;
        tokio::task::spawn_blocking(move || {
            let img = image::load_from_memory(&bytes)
                .map_err(|e| format!("OCR could not decode image: {e}"))?;
            let mut guard = sessions
                .lock()
                .map_err(|_| "OCR session lock poisoned".to_string())?;
            run_ocr(&mut guard, &img)
        })
        .await
        .map_err(|e| format!("OCR task failed: {e}"))?
    }

    /// Runs PP-OCRv6 medium on an already-decoded [`DynamicImage`].
    pub async fn recognize_image(&self, img: DynamicImage) -> Result<String, String> {
        let sessions = self.get_sessions().await?;
        tokio::task::spawn_blocking(move || {
            let mut guard = sessions
                .lock()
                .map_err(|_| "OCR session lock poisoned".to_string())?;
            run_ocr(&mut guard, &img)
        })
        .await
        .map_err(|e| format!("OCR task failed: {e}"))?
    }
}

/// `GET /studio/v1/ocr/status`
pub async fn status(State(s): State<Arc<Studio>>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    s.tenant(&headers)?;
    let cfg = &s.ocr.config;
    Ok(Json(json!({
        "enabled": cfg.enabled,
        "engine": "onnx-pp-ocrv6-medium",
        "ready": cfg.models_present(),
        "loaded": s.ocr.is_loaded(),
        "auto_download": cfg.auto_download,
        "model_dir": cfg.model_dir.display().to_string(),
    })))
}

async fn download_atomic(client: &reqwest::Client, url: &str, dest: &Path) -> Result<(), String> {
    use futures::StreamExt;
    use std::io::Write;

    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("failed to download {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download {url} failed with HTTP {}", resp.status()));
    }
    let tmp = dest.with_extension("part");
    let mut file = std::fs::File::create(&tmp)
        .map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("error reading {url}: {e}")
        })?;
        file.write_all(&chunk).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("error writing {}: {e}", tmp.display())
        })?;
    }
    file.flush().map_err(|e| format!("flush failed: {e}"))?;
    drop(file);
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename failed: {e}")
    })?;
    Ok(())
}

fn load_sessions(
    det_path: &Path,
    rec_path: &Path,
    dict_path: &Path,
    threads: usize,
) -> Result<OcrSessions, String> {
    let dict_raw = std::fs::read_to_string(dict_path)
        .map_err(|e| format!("cannot read OCR dictionary {}: {e}", dict_path.display()))?;
    let dict = parse_character_dict(&dict_raw);
    if dict.is_empty() {
        return Err(format!(
            "OCR dictionary {} contained no characters",
            dict_path.display()
        ));
    }
    let det = Session::builder()
        .map_err(|e| format!("ort session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt level error: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ort threads error: {e}"))?
        .commit_from_file(det_path)
        .map_err(|e| format!("failed to load {}: {e}", det_path.display()))?;

    let rec = Session::builder()
        .map_err(|e| format!("ort session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt level error: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ort threads error: {e}"))?
        .commit_from_file(rec_path)
        .map_err(|e| format!("failed to load {}: {e}", rec_path.display()))?;

    tracing::info!(
        dict_len = dict.len(),
        "cmod-studio: loaded PP-OCRv6 medium ONNX det + rec sessions"
    );
    Ok(OcrSessions { det, rec, dict })
}

// ───────────────────────────── Pipeline ─────────────────────────────

#[derive(Debug, Clone, Copy)]
struct TextBox {
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
}

impl TextBox {
    fn width(self) -> u32 {
        self.x2.saturating_sub(self.x1)
    }
    fn height(self) -> u32 {
        self.y2.saturating_sub(self.y1)
    }
    fn center_y(self) -> f32 {
        (self.y1 as f32 + self.y2 as f32) * 0.5
    }
}

fn run_ocr(sessions: &mut OcrSessions, img: &DynamicImage) -> Result<String, String> {
    let rgb = img.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    if orig_w < 4 || orig_h < 4 {
        return Ok(String::new());
    }

    let boxes = detect_boxes(&mut sessions.det, &rgb)?;
    if boxes.is_empty() {
        return Ok(String::new());
    }

    // Group boxes into visual lines (top-to-bottom, left-to-right within each line).
    let lines = group_boxes_into_lines(&boxes);
    let ordered: Vec<(usize, TextBox)> = lines
        .iter()
        .enumerate()
        .flat_map(|(line_idx, row)| row.iter().copied().map(move |b| (line_idx, b)))
        .collect();

    let crops: Vec<RgbImage> = ordered
        .iter()
        .map(|(_, b)| crop_box(&rgb, *b))
        .collect();

    let texts = recognize_batch(&mut sessions.rec, &sessions.dict, &crops)?;

    // Reassemble lines with spacing that preserves table columns.
    let mut line_items: Vec<Vec<(TextBox, String)>> = vec![Vec::new(); lines.len()];
    for ((line_idx, b), (text, score)) in ordered.into_iter().zip(texts.into_iter()) {
        let trimmed = text.trim();
        if !trimmed.is_empty() && score >= REC_MIN_SCORE {
            line_items[line_idx].push((b, trimmed.to_string()));
        }
    }

    let mut out_lines = Vec::new();
    for row in line_items {
        if row.is_empty() {
            continue;
        }
        let mut s = String::new();
        let mut prev_x2: Option<u32> = None;
        for (b, text) in row {
            if let Some(px2) = prev_x2 {
                let gap = b.x1.saturating_sub(px2);
                let h = b.height().max(1);
                if gap > h * 2 {
                    s.push_str("  |  ");
                } else if gap > h / 2 {
                    s.push_str("  ");
                } else {
                    s.push(' ');
                }
            }
            s.push_str(&text);
            prev_x2 = Some(b.x2);
        }
        if !s.trim().is_empty() {
            out_lines.push(s);
        }
    }
    Ok(out_lines.join("\n"))
}

fn detect_boxes(det: &mut Session, rgb: &RgbImage) -> Result<Vec<TextBox>, String> {
    let (orig_w, orig_h) = rgb.dimensions();
    let max_side = orig_w.max(orig_h);
    let ratio = if max_side > DET_LIMIT_SIDE {
        DET_LIMIT_SIDE as f32 / max_side as f32
    } else {
        1.0
    };
    let resize_w = (((orig_w as f32 * ratio) / 32.0).round() as u32 * 32).max(32);
    let resize_h = (((orig_h as f32 * ratio) / 32.0).round() as u32 * 32).max(32);

    let resized = if resize_w == orig_w && resize_h == orig_h {
        rgb.clone()
    } else {
        image::imageops::resize(rgb, resize_w, resize_h, FilterType::Triangle)
    };

    // BGR + ImageNet normalization (mean/std from PP-OCRv6_medium_det inference.yml) -> NCHW.
    let plane = (resize_w * resize_h) as usize;
    let mut input = vec![0.0f32; 3 * plane];
    let (ch0, rest) = input.split_at_mut(plane);
    let (ch1, ch2) = rest.split_at_mut(plane);
    for (idx, px) in resized.pixels().enumerate() {
        let [r, g, b] = px.0;
        ch0[idx] = (b as f32 / 255.0 - DET_MEAN[0]) / DET_STD[0];
        ch1[idx] = (g as f32 / 255.0 - DET_MEAN[1]) / DET_STD[1];
        ch2[idx] = (r as f32 / 255.0 - DET_MEAN[2]) / DET_STD[2];
    }

    let tensor = Tensor::from_array(([1usize, 3, resize_h as usize, resize_w as usize], input))
        .map_err(|e| format!("det input tensor error: {e}"))?;
    let outputs = det
        .run(ort::inputs![tensor])
        .map_err(|e| format!("det inference failed: {e}"))?;
    let (shape, prob_slice) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("det output extract failed: {e}"))?;

    let (map_h, map_w) = match shape.as_ref() {
        [_, _, h, w] => (*h as usize, *w as usize),
        [_, h, w] => (*h as usize, *w as usize),
        other => return Err(format!("unexpected det output shape: {other:?}")),
    };
    if prob_slice.len() < map_h * map_w {
        return Err("det output buffer smaller than shape".into());
    }

    Ok(db_postprocess(
        &prob_slice[..map_h * map_w],
        map_w,
        map_h,
        orig_w,
        orig_h,
    ))
}

/// Connected-component DBNet post-processing with unclipping.
fn db_postprocess(
    prob: &[f32],
    map_w: usize,
    map_h: usize,
    orig_w: u32,
    orig_h: u32,
) -> Vec<TextBox> {
    let mut visited = vec![false; map_w * map_h];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();
    let scale_x = orig_w as f32 / map_w as f32;
    let scale_y = orig_h as f32 / map_h as f32;

    for y in 0..map_h {
        let row_off = y * map_w;
        for x in 0..map_w {
            let idx = row_off + x;
            if visited[idx] || prob[idx] < DET_THRESH {
                continue;
            }
            visited[idx] = true;
            queue.clear();
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut sum_prob = 0.0f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let cidx = cy * map_w + cx;
                sum_prob += prob[cidx];
                count += 1;
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                // 4-connected neighbors
                if cx > 0 {
                    let ni = cidx - 1;
                    if !visited[ni] && prob[ni] >= DET_THRESH {
                        visited[ni] = true;
                        queue.push_back((cx - 1, cy));
                    }
                }
                if cx + 1 < map_w {
                    let ni = cidx + 1;
                    if !visited[ni] && prob[ni] >= DET_THRESH {
                        visited[ni] = true;
                        queue.push_back((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = cidx - map_w;
                    if !visited[ni] && prob[ni] >= DET_THRESH {
                        visited[ni] = true;
                        queue.push_back((cx, cy - 1));
                    }
                }
                if cy + 1 < map_h {
                    let ni = cidx + map_w;
                    if !visited[ni] && prob[ni] >= DET_THRESH {
                        visited[ni] = true;
                        queue.push_back((cx, cy + 1));
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            if bw < 3.0 || bh < 3.0 || count == 0 {
                continue;
            }
            let mean_score = sum_prob / count as f32;
            if mean_score < DET_BOX_THRESH {
                continue;
            }

            // DBNet unclip expansion: distance = area * unclip_ratio / perimeter.
            let dist = (bw * bh) * DET_UNCLIP_RATIO / (2.0 * (bw + bh));
            let ux1 = ((min_x as f32 - dist).max(0.0) * scale_x).floor() as u32;
            let uy1 = ((min_y as f32 - dist).max(0.0) * scale_y).floor() as u32;
            let ux2 = (((max_x + 1) as f32 + dist) * scale_x)
                .ceil()
                .min(orig_w as f32) as u32;
            let uy2 = (((max_y + 1) as f32 + dist) * scale_y)
                .ceil()
                .min(orig_h as f32) as u32;

            if ux2 > ux1 + 2 && uy2 > uy1 + 2 {
                boxes.push(TextBox {
                    x1: ux1,
                    y1: uy1,
                    x2: ux2,
                    y2: uy2,
                });
                if boxes.len() >= DET_MAX_CANDIDATES {
                    return boxes;
                }
            }
        }
    }
    boxes
}

/// Groups text boxes into visual rows (top-to-bottom), sorted left-to-right within each row.
fn group_boxes_into_lines(boxes: &[TextBox]) -> Vec<Vec<TextBox>> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut sorted = boxes.to_vec();
    sorted.sort_by(|a, b| {
        a.center_y()
            .partial_cmp(&b.center_y())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x1.cmp(&b.x1))
    });

    let mut lines: Vec<(f32, f32, Vec<TextBox>)> = Vec::new();
    for b in sorted {
        let cy = b.center_y();
        let h = b.height().max(1) as f32;
        if let Some((line_cy, line_h, row)) = lines.last_mut() {
            let tol = (*line_h).max(h) * 0.55;
            if (cy - *line_cy).abs() <= tol {
                let n = row.len() as f32;
                *line_cy = (*line_cy * n + cy) / (n + 1.0);
                *line_h = (*line_h * n + h) / (n + 1.0);
                row.push(b);
                continue;
            }
        }
        lines.push((cy, h, vec![b]));
    }

    lines
        .into_iter()
        .map(|(_, _, mut row)| {
            row.sort_by_key(|b| b.x1);
            row
        })
        .collect()
}

fn crop_box(rgb: &RgbImage, b: TextBox) -> RgbImage {
    let w = b.width().max(1);
    let h = b.height().max(1);
    let sub = rgb.view(b.x1, b.y1, w, h).to_image();
    if h as f32 > w as f32 * 1.5 {
        image::imageops::rotate270(&sub)
    } else {
        sub
    }
}

fn recognize_batch(
    rec: &mut Session,
    dict: &[String],
    crops: &[RgbImage],
) -> Result<Vec<(String, f32)>, String> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    // Sort by target width so each mini-batch has minimal right-padding.
    let mut indices: Vec<usize> = (0..crops.len()).collect();
    let target_ws: Vec<u32> = crops
        .iter()
        .map(|c| {
            let (w, h) = c.dimensions();
            let ratio = w as f32 / h.max(1) as f32;
            ((REC_IMG_H as f32 * ratio).ceil() as u32).clamp(16, REC_MAX_W)
        })
        .collect();
    indices.sort_by_key(|&i| target_ws[i]);

    let mut results = vec![(String::new(), 0.0f32); crops.len()];

    for chunk in indices.chunks(REC_BATCH_SIZE) {
        let batch_n = chunk.len();
        let batch_w = chunk
            .iter()
            .map(|&i| target_ws[i])
            .max()
            .unwrap_or(REC_MIN_W)
            .clamp(REC_MIN_W, REC_MAX_W);
        let plane = (REC_IMG_H * batch_w) as usize;
        let mut input = vec![0.0f32; batch_n * 3 * plane];

        for (bi, &crop_idx) in chunk.iter().enumerate() {
            let rw = target_ws[crop_idx].min(batch_w);
            let resized = image::imageops::resize(
                &crops[crop_idx],
                rw,
                REC_IMG_H,
                FilterType::Triangle,
            );
            let base = bi * 3 * plane;
            for y in 0..REC_IMG_H as usize {
                let row_off = y * batch_w as usize;
                for x in 0..rw as usize {
                    let [r, g, b] = resized.get_pixel(x as u32, y as u32).0;
                    let p = row_off + x;
                    // BGR normalized to [-1, 1]
                    input[base + p] = (b as f32 / 255.0 - 0.5) / 0.5;
                    input[base + plane + p] = (g as f32 / 255.0 - 0.5) / 0.5;
                    input[base + 2 * plane + p] = (r as f32 / 255.0 - 0.5) / 0.5;
                }
            }
        }

        let tensor = Tensor::from_array((
            [batch_n, 3usize, REC_IMG_H as usize, batch_w as usize],
            input,
        ))
        .map_err(|e| format!("rec input tensor error: {e}"))?;

        let outputs = rec
            .run(ort::inputs![tensor])
            .map_err(|e| format!("rec inference failed: {e}"))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("rec output extract failed: {e}"))?;

        let (out_b, steps, vocab) = match shape.as_ref() {
            [b, t, c] => (*b as usize, *t as usize, *c as usize),
            other => return Err(format!("unexpected rec output shape: {other:?}")),
        };
        if out_b != batch_n {
            return Err(format!("rec batch mismatch: expected {batch_n}, got {out_b}"));
        }

        for (bi, &crop_idx) in chunk.iter().enumerate() {
            let start = bi * steps * vocab;
            let end = start + steps * vocab;
            results[crop_idx] = ctc_decode(&logits[start..end], steps, vocab, dict);
        }
    }

    Ok(results)
}

fn ctc_decode(logits: &[f32], steps: usize, vocab: usize, dict: &[String]) -> (String, f32) {
    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut score_sum = 0.0f32;
    let mut score_cnt = 0usize;

    for t in 0..steps {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            if best_idx <= dict.len() {
                text.push_str(&dict[best_idx - 1]);
            } else if best_idx == dict.len() + 1 {
                text.push(' ');
            }
            score_sum += best_val;
            score_cnt += 1;
        }
        prev_idx = best_idx;
    }

    let avg = if score_cnt > 0 {
        score_sum / score_cnt as f32
    } else {
        0.0
    };
    (text, avg)
}

/// Parses `PostProcess.character_dict` from PaddleOCR's `inference.yml`.
fn parse_character_dict(yaml: &str) -> Vec<String> {
    let mut chars = Vec::new();
    let mut in_dict = false;
    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if !in_dict {
            if trimmed == "character_dict:" {
                in_dict = true;
            }
            continue;
        }
        if let Some(rest) = raw_line.strip_prefix("  - ") {
            chars.push(unquote_yaml_scalar(rest));
        } else if let Some(rest) = raw_line.strip_prefix("- ") {
            chars.push(unquote_yaml_scalar(rest));
        } else if !raw_line.starts_with(' ') && !trimmed.is_empty() {
            break;
        }
    }
    chars
}

fn unquote_yaml_scalar(s: &str) -> String {
    let s = s.trim_end_matches('\r');
    if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        serde_json::from_str::<String>(s).unwrap_or_else(|_| s[1..s.len() - 1].to_string())
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yaml_character_dict() {
        let sample = "\
Global:
  model_name: PP-OCRv6_medium_rec
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - '!'
  - '\"'
  - ''''
  - a
  - b
  - ' '
Other:
  foo: bar
";
        let dict = parse_character_dict(sample);
        assert_eq!(dict, vec!["!", "\"", "'", "a", "b", " "]);
    }

    #[test]
    fn ctc_decode_collapses_repeats_and_blanks() {
        let dict = vec!["H".into(), "i".into()];
        // vocab = 4: 0=blank, 1=H, 2=i, 3=space
        let logits = vec![
            0.1, 0.9, 0.0, 0.0, // H
            0.1, 0.8, 0.0, 0.0, // H (repeat -> skipped)
            0.9, 0.0, 0.0, 0.0, // blank
            0.0, 0.0, 0.9, 0.0, // i
            0.0, 0.0, 0.0, 0.9, // space
            0.0, 0.9, 0.0, 0.0, // H
        ];
        let (text, score) = ctc_decode(&logits, 6, 4, &dict);
        assert_eq!(text, "Hi H");
        assert!(score > 0.85);
    }

    #[test]
    fn groups_boxes_in_reading_order() {
        let boxes = vec![
            TextBox { x1: 200, y1: 12, x2: 300, y2: 32 },
            TextBox { x1: 10, y1: 10, x2: 100, y2: 30 },
            TextBox { x1: 15, y1: 60, x2: 120, y2: 80 },
        ];
        let lines = group_boxes_into_lines(&boxes);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0][0].x1, 10);
        assert_eq!(lines[0][1].x1, 200);
        assert_eq!(lines[1][0].x1, 15);
    }

    /// End-to-end check against real PP-OCRv6 medium ONNX models (downloads to ~/.cmod/studio/ocr/pp-ocrv6-medium):
    /// `CMOD_OCR_TEST_IMG=/tmp/billing.png cargo test -p cmod-studio ocr::tests::real_ppocrv6_medium_e2e -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn real_ppocrv6_medium_e2e() {
        let path = std::env::var("CMOD_OCR_TEST_IMG").expect("set CMOD_OCR_TEST_IMG");
        let bytes = std::fs::read(&path).unwrap();
        let data_dir = crate::default_data_dir();
        let engine = OcrEngine::new(OcrConfig::from_env(&data_dir));
        let t0 = std::time::Instant::now();
        let text = engine.recognize_bytes(bytes).await.unwrap();
        println!("PP-OCRv6 medium output ({:?}):\n{text}", t0.elapsed());
        assert!(!text.trim().is_empty(), "OCR returned empty text");
    }
}
