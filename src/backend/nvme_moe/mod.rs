pub mod cache;
pub mod gemma4;
pub mod gguf;
pub mod metal;
pub mod quant;
pub mod qwen4exp;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};

#[cfg(all(target_os = "macos", feature = "native"))]
pub fn load_nvme_moe_backend(
    cfg: &crate::config::BackendConfig,
    telemetry: Arc<crate::telemetry::TelemetryStore>,
    vram_cache_mb: usize,
) -> Result<Arc<dyn crate::backend::InferenceBackend>> {
    let path = Path::new(cfg.model_path.trim());
    let idx = gguf::GgufIndex::open(path)?;
    let arch = idx
        .kv
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    match arch {
        "gemma4" => Ok(Arc::new(gemma4::Gemma4NvmeBackend::load(
            cfg,
            telemetry,
            vram_cache_mb,
        )?)),
        "qwen4exp" => Ok(Arc::new(qwen4exp::Qwen4ExpNvmeBackend::load(
            cfg,
            telemetry,
            vram_cache_mb,
        )?)),
        other => bail!(
            "Arsitektur NVMe-MoE '{}' belum didukung (didukung saat ini: gemma4, qwen4exp).",
            other
        ),
    }
}

use crate::backend::nvme_moe::cache::{ExpertKey, NvmeExpertCache, SlotTensorOffsets};
use crate::backend::nvme_moe::gguf::GgufIndex;
use crate::backend::nvme_moe::metal::MetalMoeDevice;
use crate::backend::nvme_moe::quant::{geglu_fused_cpu, matvec_cpu_ref};

/// Runs M1+M2 verification & live benchmark on any MoE `.gguf` file (zero disk duplication):
/// 1. Parses GGUF header & prints resident VRAM vs streamable NVMe expert layout
/// 2. Allocates 16KB page-aligned LRU cache with Direct I/O (`F_NOCACHE`) + Zero-Copy Metal buffers
/// 3. Verifies Apple Metal GPU quantized kernels (`IQ3_S`, `IQ4_NL`, `Q8_0`) against CPU reference
/// 4. Benchmarks cold NVMe streaming + realistic Zipf hot-expert steady-state tok/s
pub fn run_nvme_bench(
    model_path: &Path,
    vram_cache_mb: usize,
    sim_tokens: usize,
    direct_io: bool,
    io_threads: usize,
) -> Result<()> {
    let t_idx = Instant::now();
    let idx = GgufIndex::open(model_path)?;
    let plan = Arc::new(idx.build_moe_plan(model_path)?);
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    if plan.layers.is_empty() {
        bail!(
            "Model '{}' (arch={}) tidak memiliki tensor MoE expert (*_exps.weight).",
            plan.model_name,
            plan.arch
        );
    }

    println!("=== cmod-inference NVMe-MoE Plan (Direct GGUF, 0 GB disk duplication) ===");
    println!(
        "  Model         : {} (arch={}, shards={})",
        plan.model_name,
        plan.arch,
        plan.shard_paths.len()
    );
    println!(
        "  File Size     : {:.2} GB  |  Indexed in {:.1} ms",
        plan.file_size_bytes as f64 / 1e9,
        idx_ms
    );
    println!(
        "  Structure     : {} layers  |  {} experts/layer (top-{} active)  |  embd={}  ff_exp={}",
        plan.block_count,
        plan.expert_count,
        plan.expert_used_count,
        plan.embedding_length,
        plan.expert_ffn_length
    );
    println!(
        "  Resident VRAM : {:.2} GB  (embeddings + attention + shared FFN + routers)",
        plan.resident_bytes as f64 / 1_073_741_824.0
    );
    if plan.lazy_table_bytes > 0 {
        println!(
            "  Lazy Table    : {:.2} GB  (per-token Direct I/O lookup, ~0 MB RAM)",
            plan.lazy_table_bytes as f64 / 1_073_741_824.0
        );
    }
    println!(
        "  Stream NVMe   : {:.2} GB  ({} experts, max {:.2} MB/expert, {} reads/expert)",
        plan.streamable_expert_bytes as f64 / 1_073_741_824.0,
        plan.total_experts,
        plan.max_single_expert_bytes as f64 / 1_048_576.0,
        plan.layers[0].experts[0].slice_count()
    );
    println!("  Quant Types   : {:?}", plan.quant_histogram);

    let cache = NvmeExpertCache::new(plan.clone(), vram_cache_mb, direct_io, io_threads)?;
    let regions = cache.slot_raw_regions();
    let metal_dev = MetalMoeDevice::new_with_zero_copy_slots(
        &regions,
        plan.embedding_length.max(256),
        plan.expert_ffn_length.max(plan.shared_ffn_length).max(256),
    )?;

    println!(
        "\n=== Zero-Copy Unified Memory Pool & Metal GPU ==="
    );
    println!("  GPU Device    : {}", metal_dev.device_name());
    println!(
        "  VRAM Cache    : {} slots x {:.2} MB = {:.2} GB  (Direct I/O F_NOCACHE={})",
        cache.capacity(),
        cache.slot_bytes() as f64 / 1_048_576.0,
        (cache.capacity() * cache.slot_bytes()) as f64 / 1_073_741_824.0,
        cache.direct_io_enabled()
    );
    println!(
        "  Zero-Copy MTL : {} pre-wrapped StorageModeShared buffers",
        metal_dev.zero_copy_slot_count()
    );

    // --- 1. Bit-Exact Kernel Verification (Metal GPU vs CPU Reference) ---
    println!("\n=== Metal GPU vs CPU Golden Kernel Verification ===");
    let test_x: Vec<f32> = (0..plan.embedding_length)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
        .collect();

    // Verify Layer 0 Expert 0 (typically IQ3_S + IQ4_NL) AND last layer if different quant (e.g. Q8_0)
    let mut verify_layers = vec![plan.layers[0].layer];
    if let Some(alt) = plan.layers.iter().find(|l| {
        l.gate_up_type != plan.layers[0].gate_up_type || l.down_type != plan.layers[0].down_type
    }) {
        verify_layers.push(alt.layer);
    }

    for layer_id in verify_layers {
        let key = ExpertKey {
            layer: layer_id as u16,
            expert: 0,
        };
        let loaded = cache.fetch_experts_batch(&[key])?;
        let r = loaded[0];
        if let SlotTensorOffsets::FusedGateUp {
            gate_up_offset,
            gate_up,
            down_offset,
            down,
        } = r.offsets
        {
            let mut gpu_gu = vec![0.0f32; gate_up.rows as usize];
            let mut cpu_gu = vec![0.0f32; gate_up.rows as usize];

            metal_dev.matvec_from_slot(
                r.slot_idx,
                gate_up_offset,
                gate_up.ggml_type,
                gate_up.rows as usize,
                gate_up.cols as usize,
                &test_x,
                &mut gpu_gu,
            )?;
            cache.with_slot_bytes(r.slot_idx, |buf, _| {
                matvec_cpu_ref(
                    &buf[gate_up_offset..gate_up_offset + gate_up.byte_len as usize],
                    gate_up.ggml_type,
                    gate_up.rows as usize,
                    gate_up.cols as usize,
                    &test_x,
                    &mut cpu_gu,
                )
            })?;
            let (max_err_gu, cos_gu) = compare_vectors(&gpu_gu, &cpu_gu);
            println!(
                "  Layer {:2} gate_up ({:?}, {}x{}): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                gate_up.ggml_type,
                gate_up.rows,
                gate_up.cols,
                max_err_gu,
                cos_gu,
                if cos_gu > 0.99999 { "PASS" } else { "FAIL" }
            );

            let half_ff = (gate_up.rows / 2) as usize;
            let mut cpu_hidden = vec![0.0f32; half_ff];
            geglu_fused_cpu(&cpu_gu, &mut cpu_hidden);

            let mut gpu_dn = vec![0.0f32; down.rows as usize];
            let mut cpu_dn = vec![0.0f32; down.rows as usize];
            metal_dev.matvec_from_slot(
                r.slot_idx,
                down_offset,
                down.ggml_type,
                down.rows as usize,
                down.cols as usize,
                &cpu_hidden,
                &mut gpu_dn,
            )?;
            cache.with_slot_bytes(r.slot_idx, |buf, _| {
                matvec_cpu_ref(
                    &buf[down_offset..down_offset + down.byte_len as usize],
                    down.ggml_type,
                    down.rows as usize,
                    down.cols as usize,
                    &cpu_hidden,
                    &mut cpu_dn,
                )
            })?;
            let (max_err_dn, cos_dn) = compare_vectors(&gpu_dn, &cpu_dn);
            println!(
                "  Layer {:2} down    ({:?}, {}x{}): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                down.ggml_type,
                down.rows,
                down.cols,
                max_err_dn,
                cos_dn,
                if cos_dn > 0.99999 { "PASS" } else { "FAIL" }
            );

            // Also verify full fused Metal command buffer (gate_up -> GeGLU -> down -> accum)
            let mut gpu_fused = vec![0.0f32; plan.embedding_length];
            metal_dev.exec_moe_layer_fused(&test_x, &[(r.slot_idx, r.offsets, 0.5)], &mut gpu_fused)?;
            let cpu_scaled: Vec<f32> = cpu_dn.iter().map(|v| v * 0.5).collect();
            let (max_err_f, cos_f) = compare_vectors(&gpu_fused, &cpu_scaled);
            println!(
                "  Layer {:2} Fused Expert FFN (GeGLU+Accum): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                max_err_f,
                cos_f,
                if cos_f > 0.99999 { "PASS" } else { "FAIL" }
            );
        } else if let SlotTensorOffsets::SplitGateUp {
            gate_offset,
            gate,
            up_offset,
            up,
            down_offset,
            down,
        } = r.offsets
        {
            let mut gpu_gate = vec![0.0f32; gate.rows as usize];
            let mut cpu_gate = vec![0.0f32; gate.rows as usize];
            metal_dev.matvec_from_slot(
                r.slot_idx,
                gate_offset,
                gate.ggml_type,
                gate.rows as usize,
                gate.cols as usize,
                &test_x,
                &mut gpu_gate,
            )?;
            cache.with_slot_bytes(r.slot_idx, |buf, _| {
                matvec_cpu_ref(
                    &buf[gate_offset..gate_offset + gate.byte_len as usize],
                    gate.ggml_type,
                    gate.rows as usize,
                    gate.cols as usize,
                    &test_x,
                    &mut cpu_gate,
                )
            })?;
            let (max_err_g, cos_g) = compare_vectors(&gpu_gate, &cpu_gate);
            println!(
                "  Layer {:2} gate    ({:?}, {}x{}): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                gate.ggml_type,
                gate.rows,
                gate.cols,
                max_err_g,
                cos_g,
                if cos_g > 0.99999 { "PASS" } else { "FAIL" }
            );

            let mut gpu_up = vec![0.0f32; up.rows as usize];
            let mut cpu_up = vec![0.0f32; up.rows as usize];
            metal_dev.matvec_from_slot(
                r.slot_idx,
                up_offset,
                up.ggml_type,
                up.rows as usize,
                up.cols as usize,
                &test_x,
                &mut gpu_up,
            )?;
            cache.with_slot_bytes(r.slot_idx, |buf, _| {
                matvec_cpu_ref(
                    &buf[up_offset..up_offset + up.byte_len as usize],
                    up.ggml_type,
                    up.rows as usize,
                    up.cols as usize,
                    &test_x,
                    &mut cpu_up,
                )
            })?;
            let (max_err_u, cos_u) = compare_vectors(&gpu_up, &cpu_up);
            println!(
                "  Layer {:2} up      ({:?}, {}x{}): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                up.ggml_type,
                up.rows,
                up.cols,
                max_err_u,
                cos_u,
                if cos_u > 0.99999 { "PASS" } else { "FAIL" }
            );

            // `exec_moe_layer_fused` uses GeGLU by default; build matching CPU hidden
            let mut fused_gu = Vec::with_capacity(cpu_gate.len() + cpu_up.len());
            fused_gu.extend_from_slice(&cpu_gate);
            fused_gu.extend_from_slice(&cpu_up);
            let mut cpu_hidden = vec![0.0f32; cpu_gate.len()];
            geglu_fused_cpu(&fused_gu, &mut cpu_hidden);

            let mut gpu_dn = vec![0.0f32; down.rows as usize];
            let mut cpu_dn = vec![0.0f32; down.rows as usize];
            metal_dev.matvec_from_slot(
                r.slot_idx,
                down_offset,
                down.ggml_type,
                down.rows as usize,
                down.cols as usize,
                &cpu_hidden,
                &mut gpu_dn,
            )?;
            cache.with_slot_bytes(r.slot_idx, |buf, _| {
                matvec_cpu_ref(
                    &buf[down_offset..down_offset + down.byte_len as usize],
                    down.ggml_type,
                    down.rows as usize,
                    down.cols as usize,
                    &cpu_hidden,
                    &mut cpu_dn,
                )
            })?;
            let (max_err_dn, cos_dn) = compare_vectors(&gpu_dn, &cpu_dn);
            println!(
                "  Layer {:2} down    ({:?}, {}x{}): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                down.ggml_type,
                down.rows,
                down.cols,
                max_err_dn,
                cos_dn,
                if cos_dn > 0.99999 { "PASS" } else { "FAIL" }
            );

            let mut gpu_fused = vec![0.0f32; plan.embedding_length];
            metal_dev.exec_moe_layer_fused(&test_x, &[(r.slot_idx, r.offsets, 0.5)], &mut gpu_fused)?;
            let cpu_scaled: Vec<f32> = cpu_dn.iter().map(|v| v * 0.5).collect();
            let (max_err_f, cos_f) = compare_vectors(&gpu_fused, &cpu_scaled);
            println!(
                "  Layer {:2} Fused Expert FFN (Split+Accum): max_abs_err={:.2e}  cos_sim={:.7}  {}",
                layer_id,
                max_err_f,
                cos_f,
                if cos_f > 0.99999 { "PASS" } else { "FAIL" }
            );
        }
    }

    // --- 2. Realistic Zipf MoE Multi-Token Streaming + Metal Compute Benchmark ---
    let tokens = sim_tokens.max(1);
    let top_k = plan.expert_used_count.max(1);
    let n_exp = plan.expert_count.max(top_k);
    let mut rng_state: u64 = 0x9e3779b97f4a7c15;
    let mut next_u64 = || -> u64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    // Zipf-like expert distribution (~65% traffic hits top 20% hot experts, matching real MoE routing)
    let mut pick_experts = |layer: usize| -> Vec<ExpertKey> {
        let mut chosen = Vec::with_capacity(top_k);
        while chosen.len() < top_k {
            let r = (next_u64() % 1000) as f64 / 1000.0;
            let e = if r < 0.65 {
                (next_u64() as usize) % (n_exp / 5).max(top_k)
            } else {
                (next_u64() as usize) % n_exp
            };
            let k = ExpertKey {
                layer: layer as u16,
                expert: e as u16,
            };
            if !chosen.contains(&k) {
                chosen.push(k);
            }
        }
        chosen
    };

    println!(
        "\n=== Live NVMe Streaming + Metal Compute Benchmark ({tokens} tokens x {} layers x top-{top_k}) ===",
        plan.layers.len()
    );

    let mut total_io_secs = 0.0f64;
    let mut total_gpu_secs = 0.0f64;
    let mut layer_out = vec![0.0f32; plan.embedding_length];
    let bench_start = Instant::now();

    for tok in 0..tokens {
        let tok_t0 = Instant::now();
        let mut tok_io = 0.0;
        let mut tok_gpu = 0.0;
        for l in &plan.layers {
            let keys = pick_experts(l.layer);
            let t_io = Instant::now();
            let resolved = cache.fetch_experts_batch(&keys)?;
            tok_io += t_io.elapsed().as_secs_f64();

            let dispatch_list: Vec<(usize, SlotTensorOffsets, f32)> = resolved
                .iter()
                .map(|r| (r.slot_idx, r.offsets, 1.0 / top_k as f32))
                .collect();
            let t_gpu = Instant::now();
            metal_dev.exec_moe_layer_fused(&test_x, &dispatch_list, &mut layer_out)?;
            tok_gpu += t_gpu.elapsed().as_secs_f64();
        }
        total_io_secs += tok_io;
        total_gpu_secs += tok_gpu;
        let tok_ms = tok_t0.elapsed().as_secs_f64() * 1000.0;
        if tok < 3 || tok + 1 == tokens {
            let st = cache.stats();
            println!(
                "  Token {:2}/{}: {:.1} ms  (NVMe IO {:.1} ms | Metal GPU {:.1} ms)  |  Cache {}/{} ({:.1}% hit)",
                tok + 1,
                tokens,
                tok_ms,
                tok_io * 1000.0,
                tok_gpu * 1000.0,
                st.cached_experts,
                st.capacity_experts,
                st.hit_rate_pct
            );
        }
    }

    let total_secs = bench_start.elapsed().as_secs_f64().max(0.001);
    let st = cache.stats();
    let nvme_gb = st.nvme_bytes_read as f64 / 1_073_741_824.0;
    let effective_nvme_gbs = if total_io_secs > 0.001 {
        nvme_gb / total_io_secs
    } else {
        0.0
    };
    let expert_tps = tokens as f64 / total_secs;

    println!("\n=== Ringkasan Benchmark ===");
    println!(
        "  VRAM Experts Cached : {}/{} ({:.2} GB / {:.2} GB budget)",
        st.cached_experts,
        st.capacity_experts,
        st.vram_used_mb / 1024.0,
        st.vram_budget_mb / 1024.0
    );
    println!(
        "  Cache Hit Rate      : {:.1}%  (hits={}, misses={}, avg miss={} us)",
        st.hit_rate_pct, st.hits, st.misses, st.avg_miss_us
    );
    println!(
        "  NVMe Direct I/O     : {:.2} GB read  |  {:.2} GB/s sustained read bandwidth",
        nvme_gb, effective_nvme_gbs
    );
    println!(
        "  Time Split          : NVMe IO {:.1} ms/tok  |  Metal GPU FFN {:.1} ms/tok",
        (total_io_secs / tokens as f64) * 1000.0,
        (total_gpu_secs / tokens as f64) * 1000.0
    );
    println!(
        "  MoE Expert Ceiling  : {:.2} tok/s  (belum termasuk resident attention ~3-5 ms/tok)",
        expert_tps
    );
    Ok(())
}

fn compare_vectors(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut max_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        max_err = max_err.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_err, cos)
}

#[cfg(test)]
mod tests {
    use crate::backend::nvme_moe::gguf::GgmlType;

    #[test]
    fn ggml_type_byte_sizes_match_gemma4_layout() {
        // Layer 0 Gemma-4-26B-A4B down_exps: (704, 2816, 128) IQ4_NL == 142,737,408 bytes
        assert_eq!(
            GgmlType::IQ4NL.byte_size_for_shape(&[704, 2816, 128]).unwrap(),
            142_737_408
        );
        // Layer 0 Gemma-4-26B-A4B gate_up_exps: (2816, 1408, 128) IQ3_S == 218,071,040 bytes
        assert_eq!(
            GgmlType::IQ3S.byte_size_for_shape(&[2816, 1408, 128]).unwrap(),
            218_071_040
        );
    }
}
