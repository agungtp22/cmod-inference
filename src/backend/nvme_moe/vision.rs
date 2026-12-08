//! Vision input for the Qwen4 NVMe-MoE engine: images are encoded by llama.cpp's `mtmd` (the
//! mmproj ViT + merger, on a GPU through ggml) into one input embedding per image token; the
//! engine then runs those rows like token rows, with M-RoPE positions.
//!
//! A prompt with media markers becomes a [`MmPrompt`]: the token ids (image tokens get the model's
//! image token id, used by PLE), each image token's embedding, the M-RoPE position (t, h, w) of
//! every prompt token, and a prefix-cache key that tells different images apart.

use std::sync::Arc;

#[cfg(feature = "multimodal")]
pub use enc::VisionEncoder;

/// Marker for one image in a prompt (llama.cpp's default media marker).
pub const MEDIA_MARKER: &str = "<__media__>";

/// A prompt with images, ready for the engine.
pub struct MmPrompt {
    /// Prompt token ids; image tokens carry `image_token_id`.
    pub tokens: Vec<u32>,
    /// M-RoPE position (t, h, w) of each prompt token.
    pub rope: Vec<[u32; 3]>,
    /// Rope position of the cell `tokens.len()` (positions go on one per token after it).
    pub next_pos: u32,
    /// Image tokens: `(first cell, count, embedding)`, embeddings `count × n_embd` floats.
    pub images: Vec<(usize, usize, Arc<Vec<f32>>)>,
    /// Prefix-cache key: `tokens` with every image token replaced by a value derived from its
    /// image, so two prompts share a key prefix only when their images are the same too.
    pub key: Vec<u32>,
}

impl MmPrompt {
    /// Rope position (t, h, w) of cell `c` (prompt cells as encoded, then one position per token).
    pub fn rope_at(&self, c: usize) -> [u32; 3] {
        match self.rope.get(c) {
            Some(p) => *p,
            None => {
                let p = self.next_pos + (c - self.rope.len()) as u32;
                [p, p, p]
            }
        }
    }

    /// Embedding of cell `c` if it is an image token.
    pub fn embd_at(&self, c: usize, n_embd: usize) -> Option<&[f32]> {
        self.images.iter().find(|(s, n, _)| c >= *s && c < s + n).map(|(s, _, e)| &e[(c - s) * n_embd..(c - s + 1) * n_embd])
    }
}

#[cfg(feature = "multimodal")]
mod enc {
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use llama_cpp_sys_2 as sys;
use tracing::info;

use super::MmPrompt;

struct Inner {
    ctx: *mut sys::mtmd_context,
    /// Embeddings of recently encoded images, by content hash (history images are re-sent
    /// every turn).
    cache: HashMap<u64, (Arc<Vec<f32>>, u64)>,
    tick: u64,
}

/// The mmproj encoder. `mtmd` encoding is not thread safe: one request encodes at a time.
pub struct VisionEncoder {
    inner: Mutex<Inner>,
    model: *mut sys::llama_model,
    n_embd: usize,
    image_token_id: u32,
}

// SAFETY: the mtmd context is only used under `inner`'s lock; the vocab-only model is read-only.
unsafe impl Send for VisionEncoder {}
unsafe impl Sync for VisionEncoder {}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        // SAFETY: both were created in `load` and are freed once.
        unsafe {
            let ctx = self.inner.get_mut().map(|i| i.ctx).unwrap_or(std::ptr::null_mut());
            if !ctx.is_null() {
                sys::mtmd_free(ctx);
            }
            sys::llama_model_free(self.model);
        }
    }
}

const EMBD_CACHE: usize = 16;

/// Largest image (pixels) decoded here; bigger ones are refused rather than risk running out of memory.
const MAX_DECODE_PIXELS: u64 = 64 << 20;

/// Decodes an image stb_image can't read (WebP, TIFF, ...) to 8-bit RGB.
fn decode_rgb(data: &[u8]) -> Result<image::RgbImage> {
    let reader = || image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format();
    let (w, h) = reader()?.into_dimensions()?;
    if w as u64 * h as u64 > MAX_DECODE_PIXELS {
        bail!("gambar terlalu besar ({w}x{h})");
    }
    Ok(reader()?.decode()?.to_rgb8())
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl VisionEncoder {
    /// Loads `mmproj` on the CUDA device `gpu` (ggml device `CUDA{gpu}`), with a vocab-only copy
    /// of the text model for mtmd's tokenizer and shape checks. Images are encoded into at least
    /// `image_min_tokens` tokens (smaller ones are upscaled); 0 keeps the projector's minimum.
    pub fn load(
        mmproj: &Path,
        text_model: &Path,
        gpu: usize,
        n_embd: usize,
        image_token_id: u32,
        image_min_tokens: u32,
    ) -> Result<Self> {
        let tpath = CString::new(text_model.to_string_lossy().as_bytes())?;
        let mpath = CString::new(mmproj.to_string_lossy().as_bytes())?;
        // SAFETY: plain FFI calls with valid NUL-terminated paths; results checked for null.
        unsafe {
            let mut mp = sys::llama_model_default_params();
            mp.vocab_only = true;
            mp.n_gpu_layers = 0;
            let model = sys::llama_model_load_from_file(tpath.as_ptr(), mp);
            if model.is_null() {
                bail!("mmproj: gagal memuat vocab model {}", text_model.display());
            }
            let want = format!("CUDA{gpu}");
            let mut device: sys::ggml_backend_dev_t = std::ptr::null_mut();
            for i in 0..sys::ggml_backend_dev_count() {
                let d = sys::ggml_backend_dev_get(i);
                let name = CStr::from_ptr(sys::ggml_backend_dev_name(d)).to_string_lossy();
                if name == want {
                    device = d;
                }
            }
            if device.is_null() {
                sys::llama_model_free(model);
                bail!("mmproj: device ggml {want} tidak ditemukan");
            }
            let mut cp = sys::mtmd_context_params_default();
            cp.use_gpu = true;
            cp.device = device;
            cp.print_timings = false;
            cp.warmup = true;
            cp.n_threads = 4;
            if image_min_tokens > 0 {
                cp.image_min_tokens = image_min_tokens.min(i32::MAX as u32) as i32;
            }
            let ctx = sys::mtmd_init_from_file(mpath.as_ptr(), model, cp);
            if ctx.is_null() {
                sys::llama_model_free(model);
                bail!("mmproj: mtmd_init_from_file gagal untuk {}", mmproj.display());
            }
            if !sys::mtmd_support_vision(ctx) {
                sys::mtmd_free(ctx);
                sys::llama_model_free(model);
                bail!("mmproj {} tidak punya vision encoder", mmproj.display());
            }
            if !sys::mtmd_decode_use_mrope(ctx) {
                sys::mtmd_free(ctx);
                sys::llama_model_free(model);
                bail!("mmproj {}: engine Qwen4 hanya mendukung projector M-RoPE", mmproj.display());
            }
            info!(mmproj = %mmproj.display(), device = %want, image_min_tokens, "Vision encoder (mmproj) dimuat");
            Ok(Self {
                inner: Mutex::new(Inner { ctx, cache: HashMap::new(), tick: 0 }),
                model,
                n_embd,
                image_token_id,
            })
        }
    }

    /// Tokenizes `prompt` (one [`super::MEDIA_MARKER`] per image, in order) and encodes the images.
    pub fn prepare(&self, prompt: &str, images: &[Vec<u8>]) -> Result<MmPrompt> {
        let mut g = self.inner.lock().map_err(|_| anyhow!("vision encoder lock poisoned"))?;
        let ctx = g.ctx;
        let hashes: Vec<u64> = images.iter().map(|b| fnv1a(b)).collect();
        // SAFETY: FFI on a live context under the lock; every object created here is freed on
        // every path (guards below) and pointers returned by mtmd are used before that.
        unsafe {
            struct Bitmaps(Vec<*mut sys::mtmd_bitmap>);
            impl Drop for Bitmaps {
                fn drop(&mut self) {
                    for &b in &self.0 {
                        unsafe { sys::mtmd_bitmap_free(b) };
                    }
                }
            }
            struct Chunks(*mut sys::mtmd_input_chunks);
            impl Drop for Chunks {
                fn drop(&mut self) {
                    unsafe { sys::mtmd_input_chunks_free(self.0) };
                }
            }
            let mut bitmaps = Bitmaps(Vec::with_capacity(images.len()));
            for (i, img) in images.iter().enumerate() {
                let w = sys::mtmd_helper_bitmap_init_from_buf(ctx, img.as_ptr(), img.len(), false, sys::mtmd_helper_init_opt_default());
                let bitmap = if !w.bitmap.is_null() {
                    w.bitmap
                } else {
                    // stb_image reads JPEG, PNG, GIF, BMP; decode the rest (WebP, TIFF) here.
                    let rgb = decode_rgb(img).with_context(|| {
                        format!("gambar {} tidak bisa dibaca (format didukung: JPEG, PNG, WebP, GIF, BMP, TIFF)", i + 1)
                    })?;
                    let b = sys::mtmd_bitmap_init(rgb.width(), rgb.height(), rgb.as_raw().as_ptr());
                    if b.is_null() {
                        bail!("gambar {} tidak bisa dibaca", i + 1);
                    }
                    b
                };
                bitmaps.0.push(bitmap);
            }
            let text = CString::new(prompt.as_bytes()).context("prompt mengandung byte NUL")?;
            let input = sys::mtmd_input_text { text: text.as_ptr(), text_len: prompt.len(), add_special: false, parse_special: true };
            let chunks = Chunks(sys::mtmd_input_chunks_init());
            let ptrs: Vec<*const sys::mtmd_bitmap> = bitmaps.0.iter().map(|&b| b as *const _).collect();
            let rc = sys::mtmd_tokenize(ctx, chunks.0, &input, ptrs.as_ptr(), ptrs.len());
            match rc {
                0 => {}
                1 => bail!("jumlah gambar tidak cocok dengan marker di prompt"),
                _ => bail!("praproses gambar gagal (kode {rc})"),
            }
            let mut out = MmPrompt { tokens: Vec::new(), rope: Vec::new(), next_pos: 0, images: Vec::new(), key: Vec::new() };
            let mut pos: u32 = 0;
            let mut img_i = 0usize;
            for ci in 0..sys::mtmd_input_chunks_size(chunks.0) {
                let chunk = sys::mtmd_input_chunks_get(chunks.0, ci);
                let ty = sys::mtmd_input_chunk_get_type(chunk);
                if ty == sys::MTMD_INPUT_CHUNK_TYPE_TEXT {
                    let mut n = 0usize;
                    let toks = sys::mtmd_input_chunk_get_tokens_text(chunk, &mut n);
                    for &t in std::slice::from_raw_parts(toks, n) {
                        out.tokens.push(t as u32);
                        out.key.push(t as u32);
                        out.rope.push([pos, pos, pos]);
                        pos += 1;
                    }
                } else if ty == sys::MTMD_INPUT_CHUNK_TYPE_IMAGE {
                    let n = sys::mtmd_input_chunk_get_n_tokens(chunk);
                    let it = sys::mtmd_input_chunk_get_tokens_image(chunk);
                    let h = *hashes.get(img_i).ok_or_else(|| anyhow!("chunk gambar tanpa gambar"))?;
                    img_i += 1;
                    g.tick += 1;
                    let tick = g.tick;
                    let embd = match g.cache.get_mut(&(h ^ n as u64)) {
                        Some((e, t)) => {
                            *t = tick;
                            e.clone()
                        }
                        None => {
                            if sys::mtmd_encode_chunk(ctx, chunk) != 0 {
                                bail!("encode gambar {} gagal", img_i);
                            }
                            let p = sys::mtmd_get_output_embd(ctx);
                            let e = Arc::new(std::slice::from_raw_parts(p, n * self.n_embd).to_vec());
                            if g.cache.len() >= EMBD_CACHE {
                                if let Some(old) = g.cache.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) {
                                    g.cache.remove(&old);
                                }
                            }
                            g.cache.insert(h ^ n as u64, (e.clone(), tick));
                            e
                        }
                    };
                    let start = out.tokens.len();
                    for i in 0..n {
                        let dp = sys::mtmd_image_tokens_get_decoder_pos(it, pos as i32, i);
                        out.tokens.push(self.image_token_id);
                        // high bit: never a real token id; low bits: image hash and index
                        out.key.push(0x8000_0000 | ((h as u32 ^ (h >> 32) as u32 ^ i as u32) & 0x7FFF_FFFF));
                        out.rope.push([dp.t, dp.y, dp.x]);
                    }
                    out.images.push((start, n, embd));
                    pos += sys::mtmd_input_chunk_get_n_pos(chunk) as u32;
                } else {
                    bail!("input audio belum didukung");
                }
            }
            out.next_pos = pos;
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::decode_rgb;

    fn sample() -> image::RgbImage {
        image::RgbImage::from_fn(5, 3, |x, y| image::Rgb([(x * 50) as u8, (y * 80) as u8, 200]))
    }

    fn encoded(fmt: image::ImageFormat) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        sample().write_to(&mut buf, fmt).unwrap();
        buf.into_inner()
    }

    #[test]
    fn decodes_webp_and_tiff() {
        for fmt in [image::ImageFormat::WebP, image::ImageFormat::Tiff] {
            let rgb = decode_rgb(&encoded(fmt)).unwrap();
            assert_eq!(rgb, sample(), "{fmt:?}");
        }
    }

    #[test]
    fn refuses_garbage() {
        assert!(decode_rgb(b"not an image at all").is_err());
    }
}
}
