//! GPU-vs-CPU checks for the deepseek41 CUDA kernels, on real tensors of the DeepSeek-V4.1 GGUF
//! (`DS41_MODEL`, default /home/dev/models/deepseek-v4.1-flash/...-00001-of-00006.gguf) and
//! synthetic inputs. GPU: `DS41_TEST_GPU` (default 0). Skipped when the model is absent.

use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use crate::backend::nvme_moe::cuda::at;
use crate::backend::nvme_moe::deepseek41_common::{hc_mixes_ref, matvec_ref, rope_ref, row_bytes, RopeParams};
use crate::backend::nvme_moe::deepseek41_cuda::engine::{topk_indices, DsGpu};
use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex};

fn model_path() -> Option<PathBuf> {
    let p = std::env::var("DS41_MODEL").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from("/home/dev/models/deepseek-v4.1-flash/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf")
    });
    p.exists().then_some(p)
}

fn gpu() -> DsGpu {
    let o = std::env::var("DS41_TEST_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    DsGpu::new(o).expect("GPU / NVRTC deepseek41")
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f()).collect()
    }
}

fn close(a: &[f32], b: &[f32], tol: f32) -> (f32, f32) {
    let mut max_err = 0f32;
    let mut max_ref = 0f32;
    for (x, y) in a.iter().zip(b) {
        max_err = max_err.max((x - y).abs());
        max_ref = max_ref.max(y.abs());
    }
    let rel = max_err / max_ref.max(1e-6);
    assert!(rel < tol, "rel err {rel} (abs {max_err}, ref max {max_ref})");
    (max_err, rel)
}

#[test]
fn ds41_matvec_real_tensors() {
    let Some(p) = model_path() else {
        eprintln!("skip: model deepseek41 tidak ada");
        return;
    };
    let idx = GgufIndex::open(&p).unwrap();
    let files: Vec<std::fs::File> = idx.shard_paths.iter().map(|p| std::fs::File::open(p).unwrap()).collect();
    let g = gpu();
    let want = [GgmlType::IQ1M, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::Q5K, GgmlType::Q8_0, GgmlType::BF16, GgmlType::F32, GgmlType::IQ4NL];
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for t in want {
        let Some(info) = idx.tensors.iter().find(|i| i.ggml_type == t && i.dims.len() >= 2 && i.dims[1] >= 8) else {
            eprintln!("tidak ada tensor {t:?}");
            continue;
        };
        let cols = info.dims[0] as usize;
        let rows_total = info.dims[1..].iter().product::<u64>() as usize;
        let rows = rows_total.min(256);
        let rb = row_bytes(t, cols).unwrap();
        // take rows from the middle of the tensor (real quantized data)
        let r0 = (rows_total / 2).min(rows_total - rows);
        let mut w = vec![0u8; rows * rb];
        files[info.shard_idx as usize].read_exact_at(&mut w, info.abs_offset + (r0 * rb) as u64).unwrap();
        let x = rng.vec(cols);
        let want_y = matvec_ref(t, &w, rows, &x).unwrap();
        let wd = g.upload_u8(&w).unwrap();
        let xd = g.upload_f32(&x).unwrap();
        let yd = g.alloc_f32(rows).unwrap();
        g.matvec(&wd, 0, t, rows, cols, &xd, &yd).unwrap();
        let mut y = vec![0f32; rows];
        g.dtoh_f32(&yd, &mut y).unwrap();
        let (ae, re) = close(&y, &want_y, 1e-4);
        // batched kernel, 3 tokens
        let x3: Vec<f32> = (0..3).flat_map(|i| x.iter().map(move |v| v * (i as f32 + 1.0))).collect();
        let x3d = g.upload_f32(&x3).unwrap();
        let y3d = g.alloc_f32(3 * rows).unwrap();
        g.matvec_b(&wd, 0, t, rows, cols, &x3d, cols, &y3d, rows, 3).unwrap();
        let mut y3 = vec![0f32; 3 * rows];
        g.dtoh_f32(&y3d, &mut y3).unwrap();
        let w3: Vec<f32> = want_y.iter().map(|v| v * 3.0).collect();
        close(&y3[2 * rows..], &w3, 1e-4);
        eprintln!("{t:?} {} {cols}x{rows}: abs {ae:.3e} rel {re:.3e}", info.name);
    }
}

#[test]
fn ds41_rope_matches_ref() {
    let g = gpu();
    let mut rng = Rng(77);
    for rp in [
        RopeParams { base: 10000.0, freq_scale: 1.0, ext_factor: 0.0, attn_factor: 1.0, beta_fast: 0.0, beta_slow: 0.0, n_ctx_orig: 0 },
        RopeParams { base: 160000.0, freq_scale: 1.0 / 16.0, ext_factor: 1.0, attn_factor: 1.0 / (1.0 + 0.1 * 16f32.ln()), beta_fast: 32.0, beta_slow: 1.0, n_ctx_orig: 65536 },
    ] {
        for inverse in [false, true] {
            let (nh, d, nr, pos) = (4usize, 512usize, 64usize, 1234.0f32);
            let x = rng.vec(nh * d);
            let mut want = x.clone();
            rope_ref(&mut want, d, nr, pos, &rp, inverse);
            let xd = g.upload_f32(&x).unwrap();
            g.rope_tail(&xd, nh, d, nr, pos, &rp, inverse).unwrap();
            let mut y = vec![0f32; nh * d];
            g.dtoh_f32(&xd, &mut y).unwrap();
            close(&y, &want, 1e-4);
        }
    }
}

#[test]
fn ds41_hc_mixes_matches_ref() {
    let g = gpu();
    let mut rng = Rng(99);
    let mixes = rng.vec(24);
    let scale = vec![0.7f32, 1.3, 2.1];
    let base = rng.vec(24);
    let (pre, post, comb) = hc_mixes_ref(&mixes, &scale, &base, 4, 1e-6, 20);
    let md = g.upload_f32(&mixes).unwrap();
    let sd = g.upload_f32(&scale).unwrap();
    let bd = g.upload_f32(&base).unwrap();
    let od = g.alloc_f32(32).unwrap();
    g.hc_mixes(&md, &sd, &bd, &od, 1e-6, 20).unwrap();
    let mut o = vec![0f32; 32];
    g.dtoh_f32(&od, &mut o).unwrap();
    close(&o[0..4], &pre, 1e-5);
    close(&o[4..8], &post, 1e-5);
    close(&o[8..24], &comb, 1e-5);
}

#[test]
fn ds41_attn_matches_ref() {
    let g = gpu();
    let mut rng = Rng(5);
    let (nh, d, n_win, n_comp, stride) = (8usize, 512usize, 37usize, 21usize, 640usize);
    let q = rng.vec(nh * d);
    let win = rng.vec(128 * d);
    let comp = rng.vec(64 * stride);
    let sinks = rng.vec(nh);
    let win_ids: Vec<u32> = (0..n_win as u32).map(|i| (i * 3 + 5) % 128).collect();
    let comp_ids: Vec<u32> = (0..n_comp as u32).map(|i| (i * 7) % 64).collect();
    let scale = 1.0 / (d as f32).sqrt();
    let mut want = vec![0f32; nh * d];
    for h in 0..nh {
        let keys: Vec<&[f32]> = win_ids
            .iter()
            .map(|&i| &win[i as usize * d..(i as usize + 1) * d])
            .chain(comp_ids.iter().map(|&i| &comp[i as usize * stride..i as usize * stride + d]))
            .collect();
        let s: Vec<f32> = keys.iter().map(|k| k.iter().zip(&q[h * d..(h + 1) * d]).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
        let m = s.iter().cloned().fold(sinks[h], f32::max);
        let p: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
        let l: f32 = p.iter().sum::<f32>() + (sinks[h] - m).exp();
        for j in 0..d {
            want[h * d + j] = keys.iter().zip(&p).map(|(k, pk)| k[j] * pk).sum::<f32>() / l;
        }
    }
    let qd = g.upload_f32(&q).unwrap();
    let wd = g.upload_f32(&win).unwrap();
    let cd = g.upload_f32(&comp).unwrap();
    let sd = g.upload_f32(&sinks).unwrap();
    let wid = g.upload_u32(&win_ids).unwrap();
    let cid = g.upload_u32(&comp_ids).unwrap();
    let od = g.alloc_f32(nh * d).unwrap();
    g.attn(&qd, &wd, &wid, n_win, &cd, stride, &cid, n_comp, &sd, &od, nh, d, scale).unwrap();
    let mut o = vec![0f32; nh * d];
    g.dtoh_f32(&od, &mut o).unwrap();
    close(&o, &want, 1e-4);
    // offset addressing sanity
    let _ = at(&od, 0);
}

#[test]
fn ds41_topk_indices() {
    let v = [0.5f32, 3.0, 1.0, 3.0, f32::NEG_INFINITY, 2.0];
    assert_eq!(topk_indices(&v, 3), vec![1, 3, 5]);
    assert_eq!(topk_indices(&v, 10).len(), 6);
}

/// End-to-end: `DS41_TOKENS=1,2,3 cargo test ... ds41_e2e -- --ignored --nocapture`.
/// Prints the top-10 next tokens after the prompt and `DS41_GEN` greedy tokens.
/// Env: DS41_GPUS (default "1,0"), DS41_SPLIT, DS41_HOST_CACHE_MB (8000), DS41_VRAM_CACHE_MB.
#[test]
#[ignore]
fn ds41_e2e() {
    use crate::backend::nvme_moe::deepseek41_cuda::engine::{Ds41Engine, EngineOptions};
    let Some(p) = model_path() else { return };
    let env_usize = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let gpus: Vec<usize> = std::env::var("DS41_GPUS").unwrap_or_else(|_| "1,0".into()).split(',').map(|s| s.trim().parse().unwrap()).collect();
    let opt = EngineOptions {
        max_ctx: env_usize("DS41_CTX").unwrap_or(4096),
        gpus,
        split: env_usize("DS41_SPLIT"),
        host_cache_mb: env_usize("DS41_HOST_CACHE_MB").unwrap_or(8000),
        vram_cache_mb: env_usize("DS41_VRAM_CACHE_MB"),
        io_threads: 8,
    };
    let _ = tracing_subscriber::fmt().with_env_filter("info").try_init();
    let mut eng = Ds41Engine::load(&p, &opt).expect("load");
    let toks: Vec<u32> = std::env::var("DS41_TOKENS").expect("DS41_TOKENS").split(',').map(|s| s.trim().parse().unwrap()).collect();
    let t0 = std::time::Instant::now();
    let mut logits = None;
    for (i, &t) in toks.iter().enumerate() {
        logits = eng.forward(t, i + 1 == toks.len()).expect("forward");
    }
    let pf = t0.elapsed().as_secs_f64();
    let l = logits.unwrap();
    let top = topk_indices(&l, 10);
    println!("PROMPT {} tok in {pf:.1}s ({:.2} tok/s)", toks.len(), toks.len() as f64 / pf);
    println!("TOP10 {}", top.iter().map(|&i| format!("{i}:{:.4}", l[i as usize])).collect::<Vec<_>>().join(" "));
    let n_gen = env_usize("DS41_GEN").unwrap_or(16);
    let mut next = top[0];
    let mut gen = vec![next];
    let t1 = std::time::Instant::now();
    for _ in 1..n_gen {
        let l = eng.forward(next, true).expect("forward").unwrap();
        next = topk_indices(&l, 1)[0];
        gen.push(next);
    }
    let gs = t1.elapsed().as_secs_f64();
    let (h, m) = eng.cache_hits();
    println!("GEN {}", gen.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    println!("DECODE {:.3} tok/s ({} tok in {gs:.1}s); vram hit {:.1}% ; times {:?}", (n_gen - 1) as f64 / gs, n_gen - 1, 100.0 * h as f64 / (h + m).max(1) as f64, eng.times);
}
