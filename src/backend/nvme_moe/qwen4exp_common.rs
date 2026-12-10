//! Platform-independent pieces shared by the qwen4exp engines (CUDA and Metal):
//! merged-tensor packing, PLE row decoding, the Qwen4 chat template and the QSA
//! lightning-indexer block selection.

use anyhow::{anyhow, bail, Result};
use half::f16;

use crate::backend::nvme_moe::gguf::{GgmlType, GgufTensorInfo};
use crate::backend::nvme_moe::quant::dequant_row_iq4_nl;
use crate::ir::{CanonicalRequest, ContentPart, Role, ToolChoice};

// ---------------------------------------------------------------------------
// Merged tensors
// ---------------------------------------------------------------------------

/// Where a pair of weights that read the same input comes from: a merged `[a | b]` tensor
/// (newer converters, upstream llama.cpp 2280f0fd1) or two separate tensors.
pub enum PairSrc<'a> {
    Merged(&'a GgufTensorInfo),
    Split(&'a GgufTensorInfo, &'a GgufTensorInfo),
}

/// The resident tensors of one layer to pack (`list`), plus the order the engine reads them
/// in (`want`). A merged tensor is packed once and read as two row slices.
#[derive(Default)]
pub struct LayerPack<'a> {
    pub list: Vec<&'a GgufTensorInfo>,
    /// `(index into list, optional (first_row, n_rows))`
    pub want: Vec<(usize, Option<(u32, u32)>)>,
}

impl<'a> LayerPack<'a> {
    pub fn one(&mut self, info: &'a GgufTensorInfo) {
        self.list.push(info);
        self.want.push((self.list.len() - 1, None));
    }

    pub fn pair(&mut self, src: PairSrc<'a>, n_a: u32, n_b: u32) -> Result<()> {
        match src {
            PairSrc::Merged(m) => {
                let rows = tensor_rows(m);
                if rows != n_a + n_b {
                    bail!("Tensor gabungan {}: {rows} baris, diharapkan {n_a} + {n_b}", m.name);
                }
                self.list.push(m);
                let i = self.list.len() - 1;
                self.want.push((i, Some((0, n_a))));
                self.want.push((i, Some((n_a, n_b))));
            }
            PairSrc::Split(a, b) => {
                self.one(a);
                self.one(b);
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.want.len()
    }

    pub fn is_empty(&self) -> bool {
        self.want.is_empty()
    }

    /// Byte offset of `first_row` inside packed tensor `list_idx` (rows are outputs).
    pub fn row_offset(&self, list_idx: usize, first_row: u32) -> Result<u64> {
        let info = self.list[list_idx];
        let rows = tensor_rows(info) as u64;
        if rows == 0 || info.byte_len % rows != 0 {
            bail!("Tensor {}: {} byte tidak habis dibagi {rows} baris", info.name, info.byte_len);
        }
        Ok(info.byte_len / rows * first_row as u64)
    }
}

/// Output rows of a 2D weight (`dims = [cols, rows]`).
pub fn tensor_rows(info: &GgufTensorInfo) -> u32 {
    info.dims.get(1).copied().unwrap_or(1) as u32
}

/// Picks the merged tensor when present, else both separate ones (both required).
pub fn pick_pair<'a>(
    get: impl Fn(&str) -> Option<&'a GgufTensorInfo>,
    layer: usize,
    merged: &str,
    a: &str,
    b: &str,
) -> Result<PairSrc<'a>> {
    let name = |s: &str| format!("blk.{layer}.{s}");
    if let Some(m) = get(&name(merged)) {
        return Ok(PairSrc::Merged(m));
    }
    let req = |s: &str| get(&name(s)).ok_or_else(|| anyhow!("Tensor layer tidak ditemukan: {}", name(s)));
    Ok(PairSrc::Split(req(a)?, req(b)?))
}

// ---------------------------------------------------------------------------
// PLE n-gram table rows
// ---------------------------------------------------------------------------

/// Decodes one row of the lazily read PLE table into `dst`.
pub fn dequant_ple_row(ty: GgmlType, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    match ty {
        GgmlType::IQ4NL => dequant_row_iq4_nl(raw, dst),
        GgmlType::F32 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            // blocks of 32: f16 scale + 32 x i8
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for (j, &q) in blk[2..].iter().enumerate() {
                    if let Some(o) = dst.get_mut(b * 32 + j) {
                        *o = d * (q as i8) as f32;
                    }
                }
            }
        }
        other => crate::backend::nvme_moe::quant::ggml_dequant(other, raw, dst)
            .map_err(|e| anyhow!("Tipe PLE table {other:?} belum didukung: {e}"))?,
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Qwen4 chat template
// ---------------------------------------------------------------------------

/// True when the GGUF ships the Qwen4 chat template (effort line, `<think>` opened by the prompt).
pub fn is_qwen4_template(tmpl: &str) -> bool {
    tmpl.contains("Reasoning effort is set to")
}

/// JSON as Jinja's `tojson` writes it (Python `json.dumps`: `", "` and `": "` separators).
pub fn py_json(v: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
        other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
    }
}

/// Renders the Qwen4 chat template shipped in the GGUF (`tokenizer.chat_template`) for the
/// parts cmod's request IR carries: effort line + tools, system/user, assistant (content and
/// tool calls; past reasoning is not kept in the IR), tool results, generation prompt.
/// Verified byte-identical to llama.cpp `/apply-template` (b12973).
/// The request ends with an assistant message of text only (a prefill, e.g. "continue this
/// answer"): the prompt then ends inside that message and the model carries on writing it.
pub fn qwen4_continues_assistant(req: &CanonicalRequest) -> bool {
    req.messages.last().is_some_and(|m| {
        m.role == Role::Assistant
            && m.parts.iter().any(|p| matches!(p, ContentPart::Text { text } if !text.is_empty()))
            && !m.parts.iter().any(|p| matches!(p, ContentPart::ToolUse { .. }))
    })
}

pub fn format_qwen4(req: &CanonicalRequest) -> String {
    format_qwen4_media(req, None)
}

/// Images of a request's user messages, in prompt order (one media marker each with
/// [`format_qwen4_media`]): `(mime type, base64 data)`.
pub fn qwen4_request_images(req: &CanonicalRequest) -> Vec<(&str, &str)> {
    req.messages
        .iter()
        .filter(|m| matches!(m.role, Role::User | Role::Tool))
        .flat_map(|m| m.parts.iter())
        .filter_map(|p| match p {
            ContentPart::Image { mime_type, base64 } => Some((mime_type.as_str(), base64.as_str())),
            _ => None,
        })
        .collect()
}

/// [`format_qwen4`] with each user image written as `media_marker` (images are dropped when
/// `None`).
pub fn format_qwen4_media(req: &CanonicalRequest, media_marker: Option<&str>) -> String {
    let effort = if req.sampling.non_thinking {
        "off"
    } else {
        req.sampling.reasoning_effort.unwrap_or_default().as_str()
    };
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !req.tools.is_empty() && !matches!(req.tool_choice, Some(ToolChoice::None)) {
        out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
        out.push_str("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in &req.tools {
            let mut f = serde_json::Map::new();
            f.insert("name".into(), t.name.clone().into());
            if let Some(d) = &t.description {
                f.insert("description".into(), d.clone().into());
            }
            f.insert("parameters".into(), t.input_schema.clone());
            let mut tool = serde_json::Map::new();
            tool.insert("type".into(), "function".into());
            tool.insert("function".into(), serde_json::Value::Object(f));
            py_json(&serde_json::Value::Object(tool), &mut out);
            out.push('\n');
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        out.push_str(
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");
    if !req.system.is_empty() {
        let sys: Vec<&str> = req.system.iter().map(|b| b.text.as_str()).collect();
        out.push_str("<|im_start|>system\n");
        out.push_str(&sys.join("\n\n"));
        out.push_str("<|im_end|>\n");
    }
    let prefill = qwen4_continues_assistant(req);
    for (i, msg) in req.messages.iter().enumerate() {
        if prefill && i + 1 == req.messages.len() {
            // Open the final assistant turn with its text and let the model continue it.
            out.push_str("<|im_start|>assistant\n<think></think>");
            for p in &msg.parts {
                if let ContentPart::Text { text } = p {
                    out.push_str(text);
                }
            }
            return out;
        }
        match msg.role {
            Role::User => {
                out.push_str("<|im_start|>user\n");
                for p in &msg.parts {
                    match p {
                        ContentPart::Text { text } => out.push_str(text),
                        ContentPart::Image { .. } => {
                            if let Some(mk) = media_marker {
                                out.push_str(mk);
                            }
                        }
                        _ => {}
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                let mut content = String::new();
                let mut calls = String::new();
                for p in &msg.parts {
                    match p {
                        ContentPart::Text { text } => content.push_str(text),
                        ContentPart::ToolUse { name, arguments, .. } => {
                            calls.push_str(&format!("<tool_call>\n<function={name}>\n"));
                            if let Some(args) = arguments.as_object() {
                                for (k, v) in args {
                                    calls.push_str(&format!("<parameter={k}>\n"));
                                    match v.as_str() {
                                        Some(sv) => calls.push_str(sv),
                                        None => py_json(v, &mut calls),
                                    }
                                    calls.push_str("\n</parameter>\n");
                                }
                            }
                            calls.push_str("</function>\n</tool_call>");
                        }
                        _ => {}
                    }
                }
                // No stored reasoning: the template writes an empty think block either way.
                out.push_str("<|im_start|>assistant\n<think></think>");
                out.push_str(content.trim());
                out.push_str(&calls);
                out.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                let has_image = msg
                    .parts
                    .iter()
                    .any(|p| matches!(p, ContentPart::Image { .. }));
                if has_image {
                    out.push_str("<|im_start|>tool\n");
                    for p in &msg.parts {
                        match p {
                            ContentPart::ToolResult { content, .. } => out.push_str(content),
                            ContentPart::Text { text } => out.push_str(text),
                            ContentPart::Image { .. } => {
                                if let Some(mk) = media_marker {
                                    out.push_str(mk);
                                }
                            }
                            _ => {}
                        }
                    }
                    out.push_str("\n<|im_end|>\n");
                } else {
                    for p in &msg.parts {
                        let text = match p {
                            ContentPart::ToolResult { content, .. } => content.as_str(),
                            ContentPart::Text { text } => text.as_str(),
                            _ => continue,
                        };
                        out.push_str("<|im_start|>tool\n");
                        out.push_str(text);
                        out.push_str("\n<|im_end|>\n");
                    }
                }
            }
        }
    }
    out.push_str("<|im_start|>assistant\n<think>");
    if req.sampling.non_thinking {
        out.push_str("</think>");
    }
    out
}

// ---------------------------------------------------------------------------
// QSA lightning indexer (host side)
// ---------------------------------------------------------------------------

/// Static indexer shape for one model (all QSA layers share it).
#[derive(Clone, Copy, Debug)]
pub struct IndexerParams {
    pub n_head: usize,
    pub head_dim: usize,
    /// Cells attended besides the tail (`attention.indexer.top_k`).
    pub top_k: usize,
    /// Cells per pooled block (`attention.compress_ratios`, the same for every QSA layer).
    pub kpool: usize,
    pub n_rot: u32,
    pub rope_base: f32,
    pub eps: f32,
}

impl IndexerParams {
    pub fn n_top_pools(&self) -> usize {
        self.top_k / self.kpool
    }
    /// Complete blocks a context of `max_ctx` tokens can hold.
    pub fn max_blocks(&self, max_ctx: u32) -> usize {
        (max_ctx as usize / self.kpool).max(1)
    }
    /// Largest selection: the top blocks plus the incomplete tail.
    pub fn max_selected(&self) -> usize {
        self.n_top_pools() * self.kpool + self.kpool - 1
    }
}

/// Per-layer indexer cache for one sequence, mirroring upstream llama.cpp's k-pool indexer
/// (qwen4exp `build_qsa_sel` + `llama_memory_hybrid_idx`, b12973):
/// * every token stores its raw indexer key `index_k_proj · x` (no norm, no rope);
/// * when a block of `kpool` tokens completes, its pooled key is the mean of the raw keys,
///   RMS-normed with `index_k_norm` and roped to the block's first position;
/// * token `p` sees the `(p+1)/kpool` complete blocks and the `(p+1)%kpool` tail cells; it
///   scores each block `Σ_h relu(q_h·k)/√head_dim` and attends to the members of the
///   `top_k/kpool` best blocks plus the tail. With fewer visible blocks than that, attention is
///   dense. Keys are rounded through f16, as in llama.cpp's default f16 indexer cache.
#[derive(Default)]
pub struct IndexerState {
    raw: Vec<f16>,
    pooled: Vec<f16>,
    n_tokens: usize,
    scores: Vec<(f32, u32)>,
}

impl IndexerState {
    pub fn reset(&mut self) {
        self.raw.clear();
        self.pooled.clear();
        self.n_tokens = 0;
    }

    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    /// Appends the raw key of the token at `pos` (must be the next position) and pools the
    /// block it completes.
    pub fn push(&mut self, p: &IndexerParams, k_norm: &[f32], pos: u32, k_raw: &[f32]) -> Result<()> {
        let hd = p.head_dim;
        if pos as usize != self.n_tokens {
            bail!("indexer: posisi {pos} tidak berurutan (sudah {} token)", self.n_tokens);
        }
        if k_raw.len() < hd || k_norm.len() < hd {
            bail!("indexer: dimensi key {} / norm {} < {hd}", k_raw.len(), k_norm.len());
        }
        self.raw.extend(k_raw[..hd].iter().map(|&v| f16::from_f32(v)));
        self.n_tokens += 1;
        if self.n_tokens % p.kpool == 0 {
            let first = self.n_tokens - p.kpool;
            let mut pooled = vec![0.0f32; hd];
            for t in first..self.n_tokens {
                for (acc, v) in pooled.iter_mut().zip(&self.raw[t * hd..(t + 1) * hd]) {
                    *acc += v.to_f32();
                }
            }
            for v in &mut pooled {
                *v /= p.kpool as f32;
            }
            rms_norm_inplace(&mut pooled, k_norm, p.eps);
            rope_neox_inplace(&mut pooled, first as u32, p.n_rot, p.rope_base);
            self.pooled.extend(pooled.iter().map(|&v| f16::from_f32(v)));
        }
        Ok(())
    }

    /// Whether token `pos` needs a sparse selection (more visible blocks than the budget).
    pub fn needs_selection(p: &IndexerParams, pos: u32) -> bool {
        (pos as usize + 1) / p.kpool > p.n_top_pools()
    }

    /// Fills `out` with the cells token `pos` attends to, ascending. `q` holds the
    /// `n_head × head_dim` indexer query, already RMS-normed and roped to `pos`.
    /// Call after `push` for `pos`.
    pub fn select(&mut self, p: &IndexerParams, q: &[f32], pos: u32, out: &mut Vec<u32>) -> Result<()> {
        let (hd, kp) = (p.head_dim, p.kpool);
        if self.n_tokens != pos as usize + 1 {
            bail!("indexer: select pos {pos} tanpa push (sudah {} token)", self.n_tokens);
        }
        if q.len() < p.n_head * hd {
            bail!("indexer: query {} < {}", q.len(), p.n_head * hd);
        }
        let n_vis = (pos as usize + 1) / kp;
        let n_top = p.n_top_pools();
        out.clear();
        if n_vis <= n_top {
            out.extend(0..=pos);
            return Ok(());
        }
        let scale = 1.0 / (hd as f32).sqrt();
        self.scores.clear();
        let mut k = vec![0.0f32; hd];
        for j in 0..n_vis {
            for (d, s) in k.iter_mut().zip(&self.pooled[j * hd..(j + 1) * hd]) {
                *d = s.to_f32();
            }
            let mut score = 0.0f32;
            for h in 0..p.n_head {
                let qh = &q[h * hd..(h + 1) * hd];
                let dot: f32 = qh.iter().zip(&k).map(|(a, b)| a * b).sum();
                score += dot.max(0.0) * scale;
            }
            self.scores.push((score, j as u32));
        }
        // Highest score first; ties go to the earlier block (upstream's partial_sort leaves
        // ties unspecified).
        self.scores
            .select_nth_unstable_by(n_top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, j) in &self.scores[..n_top] {
            let base = j * kp as u32;
            out.extend(base..base + kp as u32);
        }
        let n_tail = (pos as usize + 1) % kp;
        out.extend((pos + 1 - n_tail as u32)..=pos);
        out.sort_unstable();
        Ok(())
    }
}

/// `x = x / rms(x) * w`
pub fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for (v, &wi) in x.iter_mut().zip(w) {
        *v = *v * inv * wi;
    }
}

/// NeoX rope over the first `n_rot` dims, as the CUDA/Metal `rope_neox_head` kernels do.
pub fn rope_neox_inplace(h: &mut [f32], pos: u32, n_rot: u32, base: f32) {
    let rot = if n_rot > 0 && (n_rot as usize) <= h.len() { n_rot as usize } else { h.len() };
    let half = rot / 2;
    for i in 0..half {
        let inv = base.powf(-2.0 * i as f32 / rot as f32);
        let (s, c) = (pos as f32 * inv).sin_cos();
        let (x0, x1) = (h[i], h[i + half]);
        h[i] = x0 * c - x1 * s;
        h[i + half] = x0 * s + x1 * c;
    }
}

/// Non-Latin script groups the sampler keeps out of answers unless the request itself uses them
/// (the model sometimes slips into Chinese and similar in Indonesian / English answers). Latin
/// (any extension), Greek, digits, punctuation, symbols and emoji are never filtered.
pub mod script {
    use crate::ir::{CanonicalRequest, ContentPart};

    pub const CJK: u8 = 1; // Han, kana, Hangul, Yi, CJK punctuation, fullwidth forms
    pub const CYRILLIC: u8 = 2;
    pub const ARABIC: u8 = 4; // + Syriac, Thaana, N'Ko, Samaritan, Mandaic
    pub const HEBREW: u8 = 8;
    pub const INDIC_SEA: u8 = 16; // Indic, Thai, Lao, Tibetan, Myanmar, Khmer, …
    pub const OTHER: u8 = 32; // Armenian, Georgian, Ethiopic, Cherokee, Mongolian, …
    pub const ALL: u8 = 63;

    pub fn class(cp: u32) -> u8 {
        match cp {
            0x0400..=0x052F | 0x1C80..=0x1C8F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => CYRILLIC,
            0x0530..=0x058F => OTHER,
            0x0590..=0x05FF | 0xFB1D..=0xFB4F => HEBREW,
            0x0600..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF => ARABIC,
            0x0900..=0x109F | 0x1780..=0x17FF | 0x1950..=0x19FF | 0x1A20..=0x1AAF => INDIC_SEA,
            0x10A0..=0x10FF | 0x1200..=0x167F | 0x1800..=0x18AF => OTHER,
            0x1100..=0x11FF | 0x2E80..=0x2FFF | 0x3000..=0xA4CF | 0xA960..=0xA97F | 0xAC00..=0xDFFF
            | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF00..=0xFFEF | 0x20000..=0x3FFFF => CJK,
            _ => 0,
        }
    }

    /// Script groups a vocabulary token can start or continue. A UTF-8 sequence cut off at the
    /// token's end counts when every code point it can still become is in one group (a lone 0xE4
    /// is Han); bytes continuing a character begun in an earlier token are not counted.
    pub fn token_mask(bytes: &[u8]) -> u8 {
        let mut m = 0u8;
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            let (len, init) = match b {
                0x00..=0x7F => (1, b as u32),
                0xC0..=0xDF => (2, (b & 0x1F) as u32),
                0xE0..=0xEF => (3, (b & 0x0F) as u32),
                0xF0..=0xF7 => (4, (b & 0x07) as u32),
                _ => {
                    i += 1; // continuation byte of a character from an earlier token
                    continue;
                }
            };
            let mut cp = init;
            let mut have = 1;
            while have < len && i + have < bytes.len() && bytes[i + have] & 0xC0 == 0x80 {
                cp = (cp << 6) | (bytes[i + have] & 0x3F) as u32;
                have += 1;
            }
            if have == len {
                m |= class(cp);
            } else if i + have == bytes.len() {
                // cut off at the token's end: the range of code points it can still become
                let rest = 6 * (len - have) as u32;
                let (lo, hi) = (cp << rest, (cp << rest) | ((1u32 << rest) - 1));
                let (a, z) = (class(lo), class(hi));
                if a == z || (a != 0 && z != 0) {
                    m |= a | z;
                }
            }
            i += have.max(1);
        }
        m
    }

    pub fn text_mask(s: &str) -> u8 {
        s.chars().fold(0, |m, c| m | class(c as u32))
    }

    /// Names of languages / scripts (Indonesian and English) that ask for a script the text may
    /// not contain yet ("tulis 'terima kasih' dalam aksara Han").
    const KEYWORDS: &[(u8, &[&str])] = &[
        (CJK, &["mandarin", "cina", "china", "chinese", "tionghoa", "hanzi", "kanji", "aksara han", "kantonis",
                "cantonese", "jepang", "japan", "nihongo", "hiragana", "katakana", "korea", "hangul", "hanja"]),
        (CYRILLIC, &["rusia", "russia", "kiril", "cyrillic", "ukraina", "ukrain", "bulgaria", "serbia", "mongol"]),
        (ARABIC, &["arab", "hijaiyah", "quran", "qur'an", "qur’an", "persia", "farsi", "urdu", "pegon", "jawi"]),
        (HEBREW, &["ibrani", "hebrew"]),
        (INDIC_SEA, &["thai", "hindi", "sanskerta", "sanskrit", "devanagari", "tamil", "bengali", "myanmar", "burma",
                      "khmer", "kamboja", "cambodia", "laos", "lao ", "tibet", "aksara jawa", "hanacaraka", "aksara bali"]),
        (OTHER, &["armenia", "georgia", "ethiopia", "amharic", "mongol"]),
    ];

    pub fn keyword_mask(s: &str) -> u8 {
        let l = s.to_lowercase();
        KEYWORDS.iter().filter(|(_, ws)| ws.iter().any(|w| l.contains(w))).fold(0, |m, (g, _)| m | g)
    }

    /// Script groups the request's own text uses (system, messages, tool calls and results) or
    /// names (`keyword_mask`, in system and message text).
    pub fn request_mask(req: &CanonicalRequest) -> u8 {
        let mut m = req.system.iter().fold(0, |m, b| m | text_mask(&b.text) | keyword_mask(&b.text));
        for msg in &req.messages {
            for p in &msg.parts {
                m |= match p {
                    ContentPart::Text { text } => text_mask(text) | keyword_mask(text),
                    ContentPart::ToolUse { arguments, .. } => text_mask(&arguments.to_string()),
                    ContentPart::ToolResult { content, .. } => text_mask(content),
                    ContentPart::Image { .. } => 0,
                };
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_masks() {
        use super::script::*;
        assert_eq!(text_mask("Ibu kota Jepang adalah Tokyo — café, naïve, Việt, α+β, → … 😀"), 0);
        assert_eq!(text_mask("荷兰"), CJK);
        assert_eq!(text_mask("こんにちは 안녕"), CJK);
        assert_eq!(text_mask("Привет"), CYRILLIC);
        assert_eq!(text_mask("مرحبا"), ARABIC);
        assert_eq!(text_mask("สวัสดี नमस्ते"), INDIC_SEA);
        assert_eq!(text_mask("：，"), CJK); // fullwidth punctuation
        // whole tokens
        assert_eq!(token_mask(" Tokyo".as_bytes()), 0);
        assert_eq!(token_mask("国家".as_bytes()), CJK);
        // byte pieces: a lone lead byte of Han / Hangul, Han cut after two bytes
        assert_eq!(token_mask(&[0xE4]), CJK);
        assert_eq!(token_mask(&[0xEA]), CJK);
        assert_eq!(token_mask(&"荷".as_bytes()[..2]), CJK);
        // ambiguous lead (U+1000..1FFF holds Vietnamese letters too) and continuation bytes: allowed
        assert_eq!(token_mask(&[0xE1]), 0);
        assert_eq!(token_mask(&"荷".as_bytes()[1..]), 0);
        // Cyrillic lead byte alone
        assert_eq!(token_mask(&[0xD0]), CYRILLIC);
        // emoji lead / CJK extension B lead
        assert_eq!(token_mask(&[0xF0, 0x9F]), 0);
        assert_eq!(token_mask(&[0xF0, 0xA0]), CJK);
        // asking for a script by name allows it
        assert_eq!(keyword_mask("Tulis 'terima kasih' dalam bahasa Mandarin"), CJK);
        assert_eq!(keyword_mask("Bagaimana menulis ini dengan Hiragana?"), CJK);
        assert_eq!(keyword_mask("Tuliskan ayat Al-Quran ini beserta artinya"), ARABIC);
        assert_eq!(keyword_mask("Jelaskan mengapa langit berwarna biru"), 0);
    }

    fn params() -> IndexerParams {
        IndexerParams { n_head: 2, head_dim: 8, top_k: 8, kpool: 4, n_rot: 4, rope_base: 10_000.0, eps: 1e-6 }
    }

    fn key(t: usize, hd: usize) -> Vec<f32> {
        (0..hd).map(|d| (((t * 7 + d * 3) % 11) as f32 - 5.0) * 0.1).collect()
    }

    #[test]
    fn pools_mean_norm_rope_of_each_complete_block() {
        let p = params();
        let w = vec![1.5f32; p.head_dim];
        let mut st = IndexerState::default();
        for t in 0..9u32 {
            st.push(&p, &w, t, &key(t as usize, p.head_dim)).unwrap();
        }
        assert_eq!(st.pooled.len(), 2 * p.head_dim); // blocks 0..3 and 4..7; token 8 is tail
        let mut want = vec![0.0f32; p.head_dim];
        for t in 4..8 {
            for (a, v) in want.iter_mut().zip(key(t, p.head_dim)) {
                *a += f16::from_f32(v).to_f32() / 4.0;
            }
        }
        rms_norm_inplace(&mut want, &w, p.eps);
        rope_neox_inplace(&mut want, 4, p.n_rot, p.rope_base);
        for (g, w) in st.pooled[p.head_dim..].iter().zip(&want) {
            assert!((g.to_f32() - w).abs() < 2e-3, "{} vs {w}", g.to_f32());
        }
    }

    #[test]
    fn dense_until_budget_then_top_blocks_plus_tail() {
        let p = params(); // budget: 2 blocks of 4
        let w = vec![1.0f32; p.head_dim];
        let mut st = IndexerState::default();
        let mut sel = Vec::new();
        // q aligned with block 2's pooled key direction after we craft keys below.
        for t in 0..14u32 {
            // Blocks 0,1,3: keys pointing at -e0; block 2 (cells 8..11): +e0.
            let mut k = vec![0.0f32; p.head_dim];
            k[5] = if (8..12).contains(&t) { 1.0 } else { -1.0 };
            k[6] = if t < 4 { 0.5 } else { 0.0 };
            st.push(&p, &w, t, &k).unwrap();
            let needs = IndexerState::needs_selection(&p, t);
            assert_eq!(needs, (t as usize + 1) / 4 > 2, "pos {t}");
            let mut q = vec![0.0f32; p.n_head * p.head_dim];
            q[5] = 1.0; // head 0 likes +e5 (dims >= n_rot are not roped)
            q[p.head_dim + 6] = 1.0; // head 1 likes +e6
            st.select(&p, &q, t, &mut sel).unwrap();
            if !needs {
                assert_eq!(sel, (0..=t).collect::<Vec<_>>());
            }
        }
        // pos 13: 3 visible blocks, budget 2. Block 2 scores via head 0, block 0 via head 1,
        // block 1 scores 0. Tail = cells 12, 13.
        assert_eq!(sel, vec![0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);
    }

    #[test]
    fn rejects_out_of_order_positions() {
        let p = params();
        let w = vec![1.0f32; p.head_dim];
        let mut st = IndexerState::default();
        assert!(st.push(&p, &w, 1, &key(0, p.head_dim)).is_err());
    }

    #[test]
    fn ple_q8_0_row() {
        let mut raw = f16::from_f32(0.5).to_le_bytes().to_vec();
        raw.extend((0..32).map(|j| (j as i8 - 16) as u8));
        let mut dst = vec![0.0f32; 32];
        dequant_ple_row(GgmlType::Q8_0, &raw, &mut dst).unwrap();
        assert_eq!(dst[0], -8.0);
        assert_eq!(dst[31], 7.5);
    }

    #[test]
    fn trailing_assistant_text_is_continued() {
        use crate::ir::{CanonicalMessage, PriorityLane, ResponseFormat, SamplingParams};
        let msg = |role, text: &str| CanonicalMessage { role, parts: vec![ContentPart::Text { text: text.into() }] };
        let mut req = CanonicalRequest {
            request_id: "r".into(),
            model: "qwen4".into(),
            system: Vec::new(),
            messages: vec![msg(Role::User, "Write code"), msg(Role::Assistant, "```js\nconst a = 1;\n")],
            tools: Vec::new(),
            tool_choice: None,
            response_format: ResponseFormat::Text,
            sampling: SamplingParams { non_thinking: true, ..Default::default() },
            stream: false,
            priority: PriorityLane::Interactive,
            prefix_hash: String::new(),
            tenant_id: "default".into(),
            assigned_slot: None,
        };
        assert!(qwen4_continues_assistant(&req));
        let p = format_qwen4(&req);
        assert!(p.ends_with("<|im_start|>user\nWrite code<|im_end|>\n<|im_start|>assistant\n<think></think>```js\nconst a = 1;\n"), "{p}");
        // ending with a user turn: the usual generation prompt
        req.messages.pop();
        assert!(!qwen4_continues_assistant(&req));
        assert!(format_qwen4(&req).ends_with("<|im_start|>assistant\n<think></think>"));
    }
    #[test]
    fn effort_line_follows_reasoning_effort() {
        use crate::ir::{CanonicalMessage, PriorityLane, ReasoningEffort, ResponseFormat, SamplingParams};
        let req = |sampling| CanonicalRequest {
            request_id: "r".into(),
            model: "qwen4".into(),
            system: Vec::new(),
            messages: vec![CanonicalMessage { role: Role::User, parts: vec![ContentPart::Text { text: "hi".into() }] }],
            tools: Vec::new(),
            tool_choice: None,
            response_format: ResponseFormat::Text,
            sampling,
            stream: false,
            priority: PriorityLane::Interactive,
            prefix_hash: String::new(),
            tenant_id: "default".into(),
            assigned_slot: None,
        };
        let line = |sampling| format_qwen4(&req(sampling)).lines().nth(1).unwrap_or_default().to_string();
        assert_eq!(line(SamplingParams::default()), "Reasoning effort is set to high.<|im_end|>");
        let low = SamplingParams { reasoning_effort: Some(ReasoningEffort::Low), ..Default::default() };
        assert_eq!(line(low), "Reasoning effort is set to low.<|im_end|>");
        let xhigh = SamplingParams { reasoning_effort: Some(ReasoningEffort::Xhigh), ..Default::default() };
        assert_eq!(line(xhigh), "Reasoning effort is set to xhigh.<|im_end|>");
        // thinking off wins over a level, and the prompt closes the think block
        let off = SamplingParams { non_thinking: true, reasoning_effort: Some(ReasoningEffort::Low), ..Default::default() };
        let p = format_qwen4(&req(off));
        assert!(p.contains("Reasoning effort is set to off.") && p.ends_with("<think></think>"), "{p}");
        let p = format_qwen4(&req(SamplingParams { reasoning_effort: Some(ReasoningEffort::Low), ..Default::default() }));
        assert!(p.ends_with("<|im_start|>assistant\n<think>"), "{p}");
    }
}
