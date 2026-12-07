//! DeepSeek-V4.1 (`deepseek41`) shared host-side code: hyper-parameters from GGUF metadata,
//! CPU reference dequantisation (also the ground truth for the CUDA kernel tests), the Engram
//! n-gram hash, and small CPU reference ops (hyper-connection mixes, rope, gating).
//! Reference implementation: llama.cpp b12973 `src/models/deepseek41.cpp` (+ deepseek4.cpp).

use anyhow::{anyhow, bail, Result};

use crate::backend::nvme_moe::deepseek41_tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex, GgufValue};

pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

#[inline]
fn f16(b: &[u8]) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

/// Bytes of one row of `cols` elements of type `t`.
pub fn row_bytes(t: GgmlType, cols: usize) -> Result<usize> {
    let (be, bb) = t.block_geometry().ok_or_else(|| anyhow!("tipe {t:?} tidak dikenal"))?;
    if cols as u64 % be != 0 {
        bail!("cols {cols} bukan kelipatan blok {be} untuk {t:?}");
    }
    Ok((cols as u64 / be * bb) as usize)
}

/// CPU dequantisation of one row (`out.len()` elements). Mirrors ggml-quants.c exactly.
pub fn dequant_row(t: GgmlType, src: &[u8], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match t {
        GgmlType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16(&src[2 * i..]);
            }
        }
        GgmlType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_bits((u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as u32) << 16);
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..n / 32 {
                let blk = &src[b * 34..];
                let d = f16(blk);
                for j in 0..32 {
                    out[b * 32 + j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        GgmlType::IQ4NL => {
            for b in 0..n / 32 {
                let blk = &src[b * 18..];
                let d = f16(blk);
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[b * 32 + j] = d * KVALUES_IQ4NL[(q & 15) as usize] as f32;
                    out[b * 32 + j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::Q5K => {
            for b in 0..n / 256 {
                let blk = &src[b * 176..];
                let d = f16(blk);
                let dmin = f16(&blk[2..]);
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                for s in 0..8usize {
                    let (scv, m) = if s < 4 {
                        ((sc[s] & 63) as f32, (sc[s + 4] & 63) as f32)
                    } else {
                        (
                            ((sc[s + 4] & 0xF) | ((sc[s - 4] >> 6) << 4)) as f32,
                            ((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4)) as f32,
                        )
                    };
                    let ql = &blk[48 + 32 * (s / 2)..];
                    for l in 0..32 {
                        let lo = if s & 1 == 1 { ql[l] >> 4 } else { ql[l] & 0xF } as u32;
                        let q = lo | ((((qh[l] >> s) & 1) as u32) << 4);
                        out[b * 256 + s * 32 + l] = d * scv * q as f32 - dmin * m;
                    }
                }
            }
        }
        GgmlType::IQ2XXS => {
            for b in 0..n / 256 {
                let blk = &src[b * 66..];
                let d = f16(blk);
                for ib in 0..8 {
                    let q = &blk[2 + 8 * ib..];
                    let a1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let g = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let v = g[j] as f32;
                            out[b * 256 + ib * 32 + l * 8 + j] = db * if signs >> j & 1 == 1 { -v } else { v };
                        }
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            for b in 0..n / 256 {
                let blk = &src[b * 74..];
                let d = f16(blk);
                for ib in 0..8 {
                    let sc = blk[66 + ib];
                    let db = [d * (0.5 + (sc & 15) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let o = 2 + 8 * ib + 2 * l;
                        let qv = u16::from_le_bytes([blk[o], blk[o + 1]]) as usize;
                        let g = IQ2XS_GRID[qv & 511].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[qv >> 9];
                        for j in 0..8 {
                            let v = g[j] as f32;
                            out[b * 256 + ib * 32 + l * 8 + j] = db[l / 2] * if signs >> j & 1 == 1 { -v } else { v };
                        }
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            for b in 0..n / 256 {
                let blk = &src[b * 56..];
                let sc: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes([blk[48 + 2 * i], blk[49 + 2 * i]]));
                let su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                let d = half::f16::from_bits(su).to_f32();
                for ib in 0..8 {
                    let w = sc[ib / 2] as u32;
                    let dl1 = d * (2 * ((w >> (6 * (ib % 2))) & 7) + 1) as f32;
                    let dl2 = d * (2 * ((w >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                    let qs = &blk[4 * ib..];
                    let qh = &blk[32 + 2 * ib..];
                    let idx = [
                        qs[0] as usize | ((qh[0] as usize) << 8 & 0x700),
                        qs[1] as usize | ((qh[0] as usize) << 4 & 0x700),
                        qs[2] as usize | ((qh[1] as usize) << 8 & 0x700),
                        qs[3] as usize | ((qh[1] as usize) << 4 & 0x700),
                    ];
                    let delta = [
                        if qh[0] & 0x08 != 0 { -0.125 } else { 0.125 },
                        if qh[0] & 0x80 != 0 { -0.125 } else { 0.125 },
                        if qh[1] & 0x08 != 0 { -0.125 } else { 0.125 },
                        if qh[1] & 0x80 != 0 { -0.125 } else { 0.125 },
                    ];
                    for l in 0..4 {
                        let g = IQ1S_GRID[idx[l]].to_le_bytes();
                        let dl = if l < 2 { dl1 } else { dl2 };
                        for j in 0..8 {
                            out[b * 256 + ib * 32 + l * 8 + j] = dl * ((g[j] as i8) as f32 + delta[l]);
                        }
                    }
                }
            }
        }
        other => bail!("dequant CPU untuk {other:?} belum didukung"),
    }
    Ok(())
}

/// CPU reference matvec: y = W x (W: `rows` rows of `x.len()` columns, type `t`).
pub fn matvec_ref(t: GgmlType, w: &[u8], rows: usize, x: &[f32]) -> Result<Vec<f32>> {
    let cols = x.len();
    let rb = row_bytes(t, cols)?;
    let mut tmp = vec![0f32; cols];
    let mut y = vec![0f32; rows];
    for (r, yr) in y.iter_mut().enumerate() {
        dequant_row(t, &w[r * rb..(r + 1) * rb], &mut tmp)?;
        *yr = tmp.iter().zip(x).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32;
    }
    Ok(y)
}

/// Reads the raw bytes of one fixed-size-element array value from a GGUF header
/// (the shared parser skips large / f32 arrays). Returns (elem_type, bytes).
pub fn read_gguf_array_raw(path: &std::path::Path, want: &str) -> Result<Option<(u32, Vec<u8>)>> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    if &b4 != b"GGUF" {
        bail!("bukan GGUF: {}", path.display());
    }
    r.read_exact(&mut b4)?; // version
    r.read_exact(&mut b8)?; // n_tensors
    r.read_exact(&mut b8)?;
    let n_kv = u64::from_le_bytes(b8);
    fn rd_u32(r: &mut impl Read) -> Result<u32> { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn rd_u64(r: &mut impl Read) -> Result<u64> { let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn rd_str(r: &mut impl Read) -> Result<String> {
        let n = rd_u64(r)? as usize;
        let mut v = vec![0u8; n];
        r.read_exact(&mut v)?;
        Ok(String::from_utf8_lossy(&v).into_owned())
    }
    fn esize(t: u32) -> Option<u64> {
        Some(match t { 0 | 1 | 7 => 1, 2 | 3 => 2, 4..=6 => 4, 10..=12 => 8, _ => return None })
    }
    fn skip(r: &mut (impl Read + Seek), t: u32) -> Result<()> {
        if t == 8 {
            let n = rd_u64(r)?;
            r.seek(SeekFrom::Current(n as i64))?;
        } else if t == 9 {
            let et = rd_u32(r)?;
            let n = rd_u64(r)?;
            if let Some(es) = esize(et) {
                r.seek(SeekFrom::Current((es * n) as i64))?;
            } else {
                for _ in 0..n {
                    skip(r, et)?;
                }
            }
        } else {
            let es = esize(t).ok_or_else(|| anyhow!("tipe GGUF {t} tidak dikenal"))?;
            r.seek(SeekFrom::Current(es as i64))?;
        }
        Ok(())
    }
    for _ in 0..n_kv {
        let k = rd_str(&mut r)?;
        let t = rd_u32(&mut r)?;
        if k == want && t == 9 {
            let et = rd_u32(&mut r)?;
            let n = rd_u64(&mut r)?;
            let es = esize(et).ok_or_else(|| anyhow!("array {want} bukan elemen tetap"))?;
            let mut v = vec![0u8; (es * n) as usize];
            r.read_exact(&mut v)?;
            return Ok(Some((et, v)));
        }
        skip(&mut r, t)?;
    }
    Ok(None)
}

/// Model hyper-parameters (see /home/dev/deepseek-dev/DS41_NOTES.md).
#[derive(Debug, Clone)]
pub struct Ds41Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora: usize,
    pub n_swa: usize,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_expert_shared: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub compress_ratios: Vec<u32>,
    pub compress_rope_base: f32,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub hc: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    /// kv source layer per layer (-1 = none / ratio 0)
    pub kv_src: Vec<i32>,
    /// top-k source layer per layer (-1 = none)
    pub topk_src: Vec<i32>,
    pub cand_src: i32,
    pub cand_topk_blocks: usize,
    pub cand_block_size: usize,
    /// Engram
    pub engram_layers: Vec<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_primes: Vec<u64>,
    pub engram_pad_id: u32,
    pub engram_token_map: Vec<u32>,
    pub n_ctx_train: usize,
    /// deepseek4 (DeepSeek-V4-Flash): own compressor/indexer per layer, overlap ratio-4 compressor,
    /// standard mHC + hc head, hash routing in the first `hash_layers` layers
    pub v4: bool,
    pub hash_layers: usize,
}

impl Ds41Hparams {
    pub fn ple_n_cols(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_heads_per_ngram
    }
    pub fn engram_index(&self, il: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == il)
    }

    pub fn from_gguf(idx: &GgufIndex) -> Result<Self> {
        let kv = &idx.kv;
        let arch = kv.get("general.architecture").and_then(GgufValue::as_str).unwrap_or("deepseek41").to_string();
        let v4 = arch == "deepseek4";
        let key = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| -> Result<usize> {
            kv.get(&key(s)).and_then(GgufValue::as_u64).map(|v| v as usize).ok_or_else(|| anyhow!("metadata {s} tidak ada"))
        };
        let f = |s: &str| -> Result<f32> {
            kv.get(&key(s)).and_then(GgufValue::as_f32).ok_or_else(|| anyhow!("metadata {s} tidak ada"))
        };
        let arr_u64 = |s: &str| -> Result<Vec<u64>> {
            kv.get(&key(s)).and_then(GgufValue::as_u64_vec).ok_or_else(|| anyhow!("metadata array {s} tidak ada"))
        };
        let shard0 = idx.shard_paths.first().ok_or_else(|| anyhow!("GGUF tanpa shard"))?;
        let arr_f32 = |s: &str| -> Result<Vec<f32>> {
            match kv.get(&key(s)) {
                Some(v) if v.as_f32().is_some() => Ok(vec![v.as_f32().unwrap()]),
                Some(_) => match read_gguf_array_raw(shard0, &key(s))? {
                    Some((6, raw)) => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
                    _ => bail!("metadata {s} bukan array f32"),
                },
                None => bail!("metadata {s} tidak ada"),
            }
        };
        let n_layer = u("block_count")?;
        let compress_ratios: Vec<u32> = arr_u64("attention.compress_ratios")?.into_iter().map(|v| v as u32).collect();
        if compress_ratios.len() < n_layer {
            bail!("compress_ratios lebih pendek dari block_count");
        }
        let mut kv_src = vec![-1i32; n_layer];
        let mut topk_src = vec![-1i32; n_layer];
        if v4 {
            // every compressed layer owns its compressor + cache; ratio-4 layers also own an indexer
            for il in 0..n_layer {
                match compress_ratios[il] {
                    0 => {}
                    4 => {
                        kv_src[il] = il as i32;
                        topk_src[il] = il as i32;
                    }
                    128 => kv_src[il] = il as i32,
                    r => bail!("deepseek4 layer {il}: compress ratio {r} belum didukung"),
                }
            }
        }
        let kv_list = if v4 { vec![] } else { arr_u64("attention.kv_source_layers")? };
        let idx_list = if v4 { vec![] } else { arr_u64("attention.indexer.source_layers")? };
        let (mut last_kv, mut last_idx) = (-1i32, -1i32);
        for il in 0..if v4 { 0 } else { n_layer } {
            let r = compress_ratios[il];
            let is_kv = kv_list.contains(&(il as u64));
            let is_idx = idx_list.contains(&(il as u64));
            if (is_kv || is_idx) && r == 0 {
                bail!("source layer {il} punya compress ratio 0");
            }
            if is_kv {
                last_kv = il as i32;
            }
            if is_idx {
                last_idx = il as i32;
            }
            if r == 0 {
                continue;
            }
            if r > 2 || last_kv < 0 || last_idx < last_kv
                || compress_ratios[last_kv as usize] != r || compress_ratios[last_idx as usize] != r
            {
                bail!("layer {il}: ratio {r} tanpa kv/index source yang cocok");
            }
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }
        let cand_src = kv.get(&key("attention.indexer.candidate_source_layer")).and_then(GgufValue::as_u64).map(|v| v as i32).unwrap_or(-1);
        let (cand_topk_blocks, cand_block_size) = if cand_src >= 0 {
            (u("attention.indexer.candidate_top_k_blocks")?, u("attention.indexer.candidate_block_size")?)
        } else {
            (0, 0)
        };
        let engram_layers: Vec<usize> = kv
            .get(&key("ple.layers"))
            .and_then(GgufValue::as_u64_vec)
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let (ple_ngram, ple_heads_per_ngram, ple_head_dim, ple_mult, ple_offsets, ple_primes, engram_pad_id, engram_token_map) =
            if engram_layers.is_empty() {
                (0, 0, 0, vec![], vec![], vec![], 0, vec![])
            } else {
                let tm: Vec<u32> = match read_gguf_array_raw(shard0, &key("engram.token_map"))? {
                    Some((4 | 5, raw)) => raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(),
                    _ => bail!("engram.token_map tidak ada / bukan array int32"),
                };
                (
                    u("ple.ngram_size")?,
                    u("ple.heads_per_ngram")?,
                    u("embedding_length_per_layer_input")?,
                    arr_u64("ple.layer_multipliers")?,
                    arr_u64("ple.head_offsets")?,
                    arr_u64("ple.head_vocab_sizes")?,
                    u("engram.pad_token_id")? as u32,
                    tm,
                )
            };
        let hp = Self {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            rope_dim: u("rope.dimension_count")?,
            q_lora: u("attention.q_lora_rank")?,
            n_swa: u("attention.sliding_window")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            n_expert_shared: u("expert_shared_count")?,
            expert_weights_scale: f("expert_weights_scale")?,
            expert_weights_norm: matches!(kv.get(&key("expert_weights_norm")), Some(GgufValue::Bool(true))),
            swiglu_clamp_exp: arr_f32("swiglu_clamp_exp")?,
            swiglu_clamp_shexp: arr_f32("swiglu_clamp_shexp").or_else(|_| arr_f32("swiglu_clamp_exp"))?,
            idx_n_head: u("attention.indexer.head_count")?,
            idx_head_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            o_groups: u("attention.output_group_count")?,
            o_lora: u("attention.output_lora_rank")?,
            compress_ratios,
            compress_rope_base: f("attention.compress_rope_freq_base")?,
            rope_base: f("rope.freq_base")?,
            rope_freq_scale: 1.0 / f("rope.scaling.factor").unwrap_or(1.0),
            yarn_beta_fast: f("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            yarn_beta_slow: f("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            yarn_orig_ctx: u("rope.scaling.original_context_length").unwrap_or(0) as u32,
            hc: u("hyper_connection.count")?,
            hc_sinkhorn_iters: u("hyper_connection.sinkhorn_iterations")?,
            hc_eps: f("hyper_connection.epsilon")?,
            kv_src,
            topk_src,
            cand_src,
            cand_topk_blocks,
            cand_block_size,
            engram_layers,
            ple_ngram,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_mult,
            ple_offsets,
            ple_primes,
            engram_pad_id,
            engram_token_map,
            n_ctx_train: u("context_length").unwrap_or(4096),
            v4,
            hash_layers: if v4 { u("hash_layer_count").unwrap_or(0) } else { 0 },
        };
        if v4 {
            let gf = u("expert_gating_func").unwrap_or(4);
            if gf != 4 {
                bail!("deepseek4: expert_gating_func {gf} != 4 (sqrt-softplus) belum didukung");
            }
        }
        if hp.hc != 4 {
            bail!("hyper_connection.count {} != 4 belum didukung", hp.hc);
        }
        if !hp.engram_layers.is_empty() {
            let n_e = hp.engram_layers.len();
            let nc = hp.ple_n_cols();
            if hp.ple_mult.len() != n_e * hp.ple_ngram || hp.ple_primes.len() != n_e * nc || hp.ple_offsets.len() != n_e * nc {
                bail!("metadata Engram tidak konsisten");
            }
        }
        Ok(hp)
    }

    /// Engram row ids for one token: `cur` = current token, `prev[s-1]` = token s steps back
    /// (None before the sequence start). Returns n_cols row ids for module `e`.
    pub fn engram_rows(&self, e: usize, cur: u32, prev: &[Option<u32>], out: &mut Vec<u32>) {
        let n_gram = self.ple_ngram;
        let nh = self.ple_heads_per_ngram;
        let nc = self.ple_n_cols();
        let mult = &self.ple_mult[e * n_gram..(e + 1) * n_gram];
        let primes = &self.ple_primes[e * nc..(e + 1) * nc];
        let offs = &self.ple_offsets[e * nc..(e + 1) * nc];
        let map = |t: u32| -> Option<u64> { self.engram_token_map.get(t as usize).map(|&c| c as u64) };
        let pad = self.engram_token_map[self.engram_pad_id as usize] as u64;
        let mut toks = vec![0u64; n_gram];
        let c0 = map(cur);
        let mut blocked = c0.is_none();
        toks[0] = c0.unwrap_or(pad);
        for s in 1..n_gram {
            let c = prev.get(s - 1).copied().flatten().and_then(map);
            blocked = blocked || c.is_none();
            toks[s] = if blocked { pad } else { c.unwrap() };
        }
        out.clear();
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..nh {
                let col = (o - 1) * nh + h;
                out.push((rolling % primes[col] + offs[col]) as u32);
            }
        }
    }

    /// (freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, n_ctx_orig) for layer `il`.
    pub fn rope_params(&self, il: usize) -> RopeParams {
        if self.compress_ratios[il] != 0 {
            let fs = self.rope_freq_scale;
            let ext = if fs < 1.0 { 1.0 } else { 0.0 };
            let attn = if ext == 0.0 { 1.0 } else { 1.0 / (1.0 + 0.1 * (1.0 / fs).ln()) };
            RopeParams { base: self.compress_rope_base, freq_scale: fs, ext_factor: ext, attn_factor: attn,
                beta_fast: self.yarn_beta_fast, beta_slow: self.yarn_beta_slow, n_ctx_orig: self.yarn_orig_ctx }
        } else {
            RopeParams { base: self.rope_base, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0,
                beta_fast: 0.0, beta_slow: 0.0, n_ctx_orig: 0 }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub n_ctx_orig: u32,
}

impl RopeParams {
    /// ggml_rope_yarn_corr_dims
    pub fn corr_dims(&self, n_dims: usize) -> [f32; 2] {
        if self.ext_factor == 0.0 {
            return [0.0, 0.0];
        }
        let cd = |nrot: f32| -> f32 {
            n_dims as f32 * ((self.n_ctx_orig as f32 / (nrot * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * self.base.ln())
        };
        let start = cd(self.beta_fast).floor().max(0.0);
        let end = cd(self.beta_slow).ceil().min(n_dims as f32 - 1.0);
        [start, end]
    }

    /// cos/sin for pair i (dims 2i, 2i+1) of an `n_dims`-dim NORM rope at position `pos`
    /// (ggml rope_yarn; `mscale` folded in).
    pub fn cos_sin(&self, pos: f32, i: usize, n_dims: usize, corr: [f32; 2]) -> (f32, f32) {
        let theta_scale = self.base.powf(-2.0 / n_dims as f32);
        let theta_extrap = pos * theta_scale.powi(i as i32);
        let theta_interp = self.freq_scale * theta_extrap;
        let mut theta = theta_interp;
        let mut mscale = self.attn_factor;
        if self.ext_factor != 0.0 {
            let y = ((2 * i) as f32 / 2.0 - corr[0]) / (corr[1] - corr[0]).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let ramp_mix = ramp * self.ext_factor;
            theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
        }
        (theta.cos() * mscale, theta.sin() * mscale)
    }
}

/// CPU reference: NORM rope on the last `n_rot` dims of each `dim`-wide head (in place).
/// `inverse` = rope_ext_back (rotate by -theta).
pub fn rope_ref(x: &mut [f32], dim: usize, n_rot: usize, pos: f32, rp: &RopeParams, inverse: bool) {
    let corr = rp.corr_dims(n_rot);
    let off = dim - n_rot;
    for h in x.chunks_mut(dim) {
        for i in 0..n_rot / 2 {
            let (c, mut s) = rp.cos_sin(pos, i, n_rot, corr);
            if inverse {
                s = -s;
            }
            let (a, b) = (h[off + 2 * i], h[off + 2 * i + 1]);
            h[off + 2 * i] = a * c - b * s;
            h[off + 2 * i + 1] = a * s + b * c;
        }
    }
}

/// CPU reference of the hyper-connection mixes (pre[4], post[4], comb[16] with comb[dst + 4*src]).
pub fn hc_mixes_ref(mixes: &[f32], scale: &[f32], base: &[f32], hc: usize, eps: f32, iters: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let pre: Vec<f32> = (0..hc).map(|i| sig(mixes[i] * scale[0] + base[i]) + eps).collect();
    let post: Vec<f32> = (0..hc).map(|i| 2.0 * sig(mixes[hc + i] * scale[1] + base[hc + i])).collect();
    let mut c: Vec<f32> = (0..hc * hc).map(|i| mixes[2 * hc + i] * scale[2] + base[2 * hc + i]).collect();
    // softmax over dst (ne0) for each src
    for src in 0..hc {
        let r = &mut c[src * hc..(src + 1) * hc];
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for v in r.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in r.iter_mut() {
            *v = *v / s + eps;
        }
    }
    let norm_cols = |c: &mut Vec<f32>| {
        for dst in 0..hc {
            let s: f32 = (0..hc).map(|src| c[dst + hc * src]).sum::<f32>() + eps;
            for src in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    let norm_rows = |c: &mut Vec<f32>| {
        for src in 0..hc {
            let s: f32 = (0..hc).map(|dst| c[dst + hc * src]).sum::<f32>() + eps;
            for dst in 0..hc {
                c[dst + hc * src] /= s;
            }
        }
    };
    norm_cols(&mut c);
    for _ in 1..iters {
        norm_rows(&mut c);
        norm_cols(&mut c);
    }
    (pre, post, c)
}

/// MoE routing: returns (expert, weight) for the top-k of sqrt(softplus(logits)) + bias.
pub fn route_ref(logits: &[f32], bias: &[f32], k: usize, norm: bool, scale: f32) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let sp = if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
            sp.sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap().then(a.cmp(&b)));
    let sel = &order[..k];
    let sum: f32 = sel.iter().map(|&e| probs[e]).sum();
    sel.iter()
        .map(|&e| {
            let w = if norm && k > 1 { probs[e] / (sum + 1e-20) } else { probs[e] };
            (e, w * scale)
        })
        .collect()
}

/// deepseek4 MoE routing for one token: p = sqrt(softplus(logits)); selection = `hash` ids (hash
/// layers) or top-k of p + bias; weights p[sel] / max(sum, 2^-14) * scale.
pub fn route_v4(logits: &[f32], bias: Option<&[f32]>, hash: Option<&[u32]>, k: usize, scale: f32) -> Vec<(usize, f32)> {
    let p = |l: f32| (if l > 20.0 { l } else { (1.0 + l.exp()).ln() }).sqrt();
    let sel: Vec<usize> = match hash {
        Some(h) => h.iter().take(k).map(|&e| e as usize).collect(),
        None => {
            let probs: Vec<f32> = logits.iter().map(|&l| p(l)).collect();
            let b = |e: usize| bias.map(|b| b[e]).unwrap_or(0.0);
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &c| (probs[c] + b(c)).partial_cmp(&(probs[a] + b(a))).unwrap().then(a.cmp(&c)));
            order.truncate(k);
            order
        }
    };
    let w: Vec<f32> = sel.iter().map(|&e| p(logits[e])).collect();
    let sum = w.iter().sum::<f32>().max(6.103515625e-5);
    sel.into_iter().zip(w).map(|(e, w)| (e, w / sum * scale)).collect()
}

/// Renders a text-only chat for DeepSeek-V4.1, following the GGUF chat template
/// (Unsloth/DASLab DeepSeek-V4.1 template, text path; tools are not rendered yet).
/// Thinking mode is the template default unless `sampling.non_thinking`; effort "high" (75).
pub fn format_ds41(req: &crate::ir::CanonicalRequest) -> String {
    use crate::ir::{ContentPart, Role};
    let thinking = !req.sampling.non_thinking;
    let budget = 75;
    // (role, content, reasoning) — system blocks first, like messages[0] = system
    let mut msgs: Vec<(&'static str, String)> = Vec::new();
    if !req.system.is_empty() {
        msgs.push(("system", req.system.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n\n")));
    }
    for m in &req.messages {
        let text = |parts: &[ContentPart]| -> String {
            parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.clone()),
                    ContentPart::ToolResult { content, .. } => Some(format!("<tool_result>{content}</tool_result>")),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n\n")
        };
        match m.role {
            Role::User | Role::Tool => msgs.push(("user", text(&m.parts))),
            Role::Assistant => msgs.push(("assistant", text(&m.parts))),
        }
    }
    let last_user = msgs.iter().rposition(|m| m.0 == "user").map(|i| i as i64).unwrap_or(-1);
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    for (idx, (role, content)) in msgs.iter().enumerate() {
        if idx == 0 {
            if thinking || *role == "system" {
                out.push_str("<｜System｜>");
            }
            if thinking {
                out.push_str(&format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
            }
        }
        match *role {
            "system" => {
                if idx > 0 {
                    out.push_str("<｜System｜>");
                }
                out.push_str(content);
            }
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(content);
            }
            _ => {
                // drop_thinking: earlier assistant turns carry no reasoning
                if thinking && idx as i64 > last_user {
                    out.push_str("</think>");
                }
                out.push_str(content);
                out.push_str("<｜end▁of▁sentence｜>");
            }
        }
        let is_last = idx + 1 == msgs.len();
        let next_assistant = msgs.get(idx + 1).map(|m| m.0 == "assistant").unwrap_or(false);
        if (is_last || next_assistant) && (*role == "user" || (*role == "system" && idx > 0)) {
            out.push_str("<｜Assistant｜>");
            out.push_str(if thinking && idx as i64 >= last_user { "<think>" } else { "</think>" });
        }
    }
    out
}

/// Renders a text-only chat for DeepSeek-V4-Flash (`deepseek4` GGUF chat template, text path;
/// no tools). The system prompt follows BOS directly; consecutive user/tool turns merge.
/// Thinking unless `sampling.non_thinking`; earlier assistant turns carry no reasoning.
pub fn format_ds4(req: &crate::ir::CanonicalRequest) -> String {
    use crate::ir::{ContentPart, Role};
    let thinking = !req.sampling.non_thinking;
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    if !req.system.is_empty() {
        out.push_str(&req.system.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n\n"));
    }
    let mut in_user = false;
    for m in &req.messages {
        let text: String = m
            .parts
            .iter()
            .filter_map(|p| match p {
                ContentPart::Text { text } => Some(text.clone()),
                ContentPart::ToolResult { content, .. } => Some(format!("<tool_result>{content}</tool_result>")),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        match m.role {
            Role::User | Role::Tool => {
                out.push_str(if in_user { "\n\n" } else { "<｜User｜>" });
                in_user = true;
                out.push_str(&text);
            }
            Role::Assistant => {
                if in_user {
                    out.push_str("<｜Assistant｜></think>");
                }
                in_user = false;
                out.push_str(&text);
                out.push_str("<｜end▁of▁sentence｜>");
            }
        }
    }
    out.push_str("<｜Assistant｜>");
    out.push_str(if thinking { "<think>" } else { "</think>" });
    out
}
