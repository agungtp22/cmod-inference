pub mod cache;

/// Set by `serve`: a CUDA module the driver refuses with CUDA_ERROR_INVALID_PTX (a corrupted entry
/// in its JIT cache, ~/.nv/ComputeCache) re-runs the process with `CUDA_CACHE_DISABLE=1` instead
/// of failing (see `cuda::load_ptx`). Tests leave it off, so they fail loudly.
pub static JIT_CACHE_REEXEC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "nvme-cuda")]
pub mod cuda;
#[cfg(all(test, feature = "nvme-cuda"))]
mod cuda_tests;
pub mod deepseek41_common;
#[cfg(feature = "nvme-cuda")]
pub mod deepseek41_cuda;
#[cfg(all(test, feature = "nvme-cuda"))]
mod deepseek41_cuda_tests;
#[cfg(feature = "nvme-cuda")]
pub mod deepseek41_serve;
pub mod deepseek41_tables;
#[cfg(feature = "nvme-cuda")]
pub mod deepseek4_cuda;
pub mod gemma4;
#[cfg(feature = "nvme-cuda")]
pub mod gemma4_cuda;
pub mod gguf;
pub mod metal;
pub mod placement;
pub mod quant;
pub mod qwen4exp;
pub mod qwen4exp_common;
pub mod vision;
#[cfg(feature = "nvme-cuda")]
pub mod qwen4exp_cuda;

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

#[cfg(all(not(target_os = "macos"), feature = "nvme-cuda", feature = "native"))]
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
        "qwen4exp" => Ok(Arc::new(qwen4exp_cuda::Qwen4ExpCudaBackend::load(
            cfg,
            telemetry,
            vram_cache_mb,
        )?)),
        "deepseek41" | "deepseek4" => Ok(Arc::new(deepseek41_serve::Ds41CudaBackend::load(
            cfg,
            telemetry,
            vram_cache_mb,
        )?)),
        "gemma4" => Ok(Arc::new(gemma4_cuda::Gemma4CudaBackend::load(
            cfg,
            telemetry,
            vram_cache_mb,
        )?)),
        other => bail!(
            "Arsitektur NVMe-MoE '{}' belum didukung (CUDA: qwen4exp, gemma4, deepseek41, deepseek4).",
            other
        ),
    }
}

use crate::backend::nvme_moe::cache::{ExpertKey, NvmeExpertCache, ResolvedExpert, SlotTensorOffsets};
use crate::backend::nvme_moe::gguf::GgufIndex;
use crate::backend::nvme_moe::gguf::{GgmlType, MoeModelPlan};
use crate::backend::nvme_moe::quant::{geglu_fused_cpu, matvec_cpu_ref};

/// Compute device abstraction used by `run_nvme_bench` (Metal on macOS, CUDA elsewhere).
trait BenchDevice {
    fn describe(&self) -> String;
    /// Make freshly streamed experts visible to the GPU (no-op for zero-copy Metal; H2D for CUDA).
    fn sync(&self, cache: &NvmeExpertCache, resolved: &[ResolvedExpert]) -> Result<u64>;
    #[allow(clippy::too_many_arguments)]
    fn matvec_from_slot(
        &self,
        slot_idx: usize,
        off: usize,
        t: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;
    fn exec_moe_layer_fused(
        &self,
        x: &[f32],
        experts: &[(usize, SlotTensorOffsets, f32)],
        out: &mut [f32],
    ) -> Result<()>;
}

#[cfg(target_os = "macos")]
impl BenchDevice for crate::backend::nvme_moe::metal::MetalMoeDevice {
    fn describe(&self) -> String {
        format!(
            "{} (Metal, zero-copy, {} pre-wrapped StorageModeShared buffers)",
            self.device_name(),
            self.zero_copy_slot_count()
        )
    }
    fn sync(&self, _c: &NvmeExpertCache, _r: &[ResolvedExpert]) -> Result<u64> {
        Ok(0)
    }
    fn matvec_from_slot(&self, s: usize, o: usize, t: GgmlType, r: usize, c: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        crate::backend::nvme_moe::metal::MetalMoeDevice::matvec_from_slot(self, s, o, t, r, c, x, out)
    }
    fn exec_moe_layer_fused(&self, x: &[f32], e: &[(usize, SlotTensorOffsets, f32)], out: &mut [f32]) -> Result<()> {
        crate::backend::nvme_moe::metal::MetalMoeDevice::exec_moe_layer_fused(self, x, e, out)
    }
}

#[cfg(feature = "nvme-cuda")]
impl BenchDevice for cuda::CudaMoeDevice {
    fn describe(&self) -> String {
        format!(
            "{} (CUDA, {} device slots x {:.2} MB, H2D on miss)",
            self.device_name(),
            self.slot_count(),
            self.slot_bytes() as f64 / 1_048_576.0
        )
    }
    fn sync(&self, c: &NvmeExpertCache, r: &[ResolvedExpert]) -> Result<u64> {
        self.sync_resolved(c, r)
    }
    fn matvec_from_slot(&self, s: usize, o: usize, t: GgmlType, r: usize, c: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        cuda::CudaMoeDevice::matvec_from_slot(self, s, o, t, r, c, x, out)
    }
    fn exec_moe_layer_fused(&self, x: &[f32], e: &[(usize, SlotTensorOffsets, f32)], out: &mut [f32]) -> Result<()> {
        cuda::CudaMoeDevice::exec_moe_layer_fused(self, x, e, out)
    }
}

#[allow(unused_variables)]
fn make_bench_device(cache: &NvmeExpertCache, plan: &MoeModelPlan, ordinal: usize) -> Result<Box<dyn BenchDevice>> {
    let max_embd = plan.embedding_length.max(256);
    let max_ff = plan.expert_ffn_length.max(plan.shared_ffn_length).max(256);
    #[cfg(target_os = "macos")]
    {
        let regions = cache.slot_raw_regions();
        return Ok(Box::new(
            crate::backend::nvme_moe::metal::MetalMoeDevice::new_with_zero_copy_slots(&regions, max_embd, max_ff)?,
        ));
    }
    #[cfg(all(not(target_os = "macos"), feature = "nvme-cuda"))]
    {
        Ok(Box::new(cuda::CudaMoeDevice::from_cache(ordinal, cache, max_embd, max_ff)?))
    }
    #[cfg(all(not(target_os = "macos"), not(feature = "nvme-cuda")))]
    {
        bail!("nvme-bench memerlukan macOS (Metal) atau build dengan --features nvme-cuda")
    }
}

/// VRAM kept free on every GPU for the CUDA context, kernels and scratch buffers.
pub(crate) const GPU_RESERVE_MB: usize = 1536;

/// GPU selection for `run_nvme_bench`.
#[derive(Debug, Clone)]
pub struct BenchGpuOptions {
    /// Raw `--gpus` spec (`all` or `0,1`). `None` = flag not given: use env `CMOD_CUDA_DEVICE`
    /// when set, otherwise every visible GPU.
    pub gpus: Option<String>,
    /// `auto` or first-layer ids of GPU #2.. (e.g. `24,36`).
    pub layer_split: String,
    /// `auto` (fastest card last) or `as-given`.
    pub gpu_order: String,
    /// GPU (ordinal) to run the first pipeline stage (embedding, first layers, MTP block); the
    /// others follow in their given order. Overrides `gpu_order`.
    pub primary: Option<usize>,
}

impl BenchGpuOptions {
    /// `gpu_order` to place with: `as-given` when a primary GPU is chosen.
    pub fn effective_order(&self) -> &str {
        if self.primary.is_some() { "as-given" } else { &self.gpu_order }
    }
}

impl Default for BenchGpuOptions {
    fn default() -> Self {
        Self { gpus: None, layer_split: "auto".into(), gpu_order: "auto".into(), primary: None }
    }
}

/// Parses `--gpus` (`all` or `0,1,2`).
pub fn parse_gpu_list(s: &str) -> Result<Option<Vec<usize>>> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let mut v = Vec::new();
    for p in t.split(',') {
        let n: usize = p.trim().parse().map_err(|_| anyhow::anyhow!("--gpus tidak valid: '{t}' (contoh: all atau 0,1)"))?;
        if !v.contains(&n) {
            v.push(n);
        }
    }
    Ok(Some(v))
}

#[allow(unused_variables)]
pub(crate) fn resolve_candidates(opts: &BenchGpuOptions) -> Result<Vec<placement::GpuCandidate>> {
    #[cfg(target_os = "macos")]
    {
        // Apple Silicon: a single unified-memory GPU.
        return Ok(vec![placement::GpuCandidate {
            ordinal: 0,
            name: "Apple GPU".into(),
            free_bytes: 1usize << 40,
            speed: 1.0,
        }]);
    }
    #[cfg(all(not(target_os = "macos"), feature = "nvme-cuda"))]
    {
        let wanted: Option<Vec<usize>> = match &opts.gpus {
            Some(spec) => parse_gpu_list(spec)?,
            None => match std::env::var("CMOD_CUDA_DEVICE") {
                Ok(v) => parse_gpu_list(&v)
                    .map_err(|_| anyhow::anyhow!("CMOD_CUDA_DEVICE tidak valid: '{v}' (contoh: all atau 0,1)"))?,
                Err(_) => None,
            },
        };
        // Probe only the requested cards, so a broken or busy GPU outside the selection
        // cannot block startup.
        let out = cuda::probe_gpus(wanted.as_deref())?;
        if out.is_empty() {
            bail!("Tidak ada GPU CUDA yang bisa dipakai");
        }
        let mut out: Vec<placement::GpuCandidate> = out
            .into_iter()
            .map(|g| placement::GpuCandidate {
                ordinal: g.ordinal,
                speed: g.speed(),
                name: g.name,
                free_bytes: g.free_bytes,
            })
            .collect();
        if let Some(p) = opts.primary {
            let Some(i) = out.iter().position(|c| c.ordinal == p) else {
                bail!("--primary-gpu {p}: GPU itu tidak termasuk GPU yang dipakai (--gpus / CMOD_CUDA_DEVICE)");
            };
            let first = out.remove(i);
            out.insert(0, first);
        }
        Ok(out)
    }
    #[cfg(all(not(target_os = "macos"), not(feature = "nvme-cuda")))]
    {
        bail!("nvme-bench memerlukan macOS (Metal) atau build dengan --features nvme-cuda")
    }
}

struct Shard {
    a: placement::Assignment,
    cache: NvmeExpertCache,
    dev: Box<dyn BenchDevice>,
}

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
    gpu_opts: &BenchGpuOptions,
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

    let cands = resolve_candidates(gpu_opts)?;
    let layer_ids: Vec<usize> = plan.layers.iter().map(|l| l.layer).collect();
    let assignments = placement::place(
        &cands,
        placement::GpuOrder::parse(gpu_opts.effective_order())?,
        &placement::LayerSplit::parse(&gpu_opts.layer_split)?,
        &layer_ids,
        vram_cache_mb,
        GPU_RESERVE_MB,
        NvmeExpertCache::min_budget_mb(&plan),
    )?;

    println!("\n=== GPU Placement (pipeline layer split, {} GPU) ===", assignments.len());
    let mut shards: Vec<Shard> = Vec::with_capacity(assignments.len());
    for a in assignments {
        let cache = NvmeExpertCache::new(plan.clone(), a.cache_mb, direct_io, io_threads)?;
        let dev = make_bench_device(&cache, &plan, a.ordinal)?;
        let last = if a.end_layer == usize::MAX { "end".to_string() } else { (a.end_layer - 1).to_string() };
        println!(
            "  GPU {}: layers {}..{} ({} layers)  |  {}",
            a.ordinal,
            a.first_layer,
            last,
            a.n_layers,
            dev.describe()
        );
        println!(
            "         expert cache {} slots x {:.2} MB = {:.2} GB  (budget {} MB, Direct I/O={})",
            cache.capacity(),
            cache.slot_bytes() as f64 / 1_048_576.0,
            (cache.capacity() * cache.slot_bytes()) as f64 / 1_073_741_824.0,
            a.cache_mb,
            cache.direct_io_enabled()
        );
        shards.push(Shard { a, cache, dev });
    }

    // --- 1. Bit-Exact Kernel Verification (Metal GPU vs CPU Reference) ---
    println!("\n=== GPU vs CPU Golden Kernel Verification ===");
    let test_x: Vec<f32> = (0..plan.embedding_length)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
        .collect();

    for shard in &shards {
    let cache = &shard.cache;
    let dev = &*shard.dev;
    let mine: Vec<_> = plan.layers.iter().filter(|l| shard.a.owns(l.layer)).collect();
    println!("  -- GPU {} ({} layers) --", shard.a.ordinal, mine.len());
    // Verify the first owned layer AND the first layer with a different quant (e.g. Q8_0)
    let mut verify_layers = vec![mine[0].layer];
    if let Some(alt) = mine.iter().find(|l| {
        l.gate_up_type != mine[0].gate_up_type || l.down_type != mine[0].down_type
    }) {
        verify_layers.push(alt.layer);
    }

    for layer_id in verify_layers {
        let key = ExpertKey {
            layer: layer_id as u16,
            expert: 0,
        };
        let loaded = cache.fetch_experts_batch(&[key])?;
        dev.sync(cache, &loaded)?;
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

            dev.matvec_from_slot(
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
            dev.matvec_from_slot(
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
            dev.exec_moe_layer_fused(&test_x, &[(r.slot_idx, r.offsets, 0.5)], &mut gpu_fused)?;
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
            dev.matvec_from_slot(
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
            dev.matvec_from_slot(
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
            dev.matvec_from_slot(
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
            dev.exec_moe_layer_fused(&test_x, &[(r.slot_idx, r.offsets, 0.5)], &mut gpu_fused)?;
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
        "\n=== Live NVMe Streaming + GPU Compute Benchmark ({tokens} tokens x {} layers x top-{top_k}) ===",
        plan.layers.len()
    );

    let n_sh = shards.len();
    let mut io_secs = vec![0.0f64; n_sh];
    let mut gpu_secs = vec![0.0f64; n_sh];
    let mut hops = 0u64;
    let mut layer_out = vec![0.0f32; plan.embedding_length];
    let bench_start = Instant::now();

    for tok in 0..tokens {
        let tok_t0 = Instant::now();
        let mut tok_io = 0.0;
        let mut tok_gpu = 0.0;
        let mut prev: Option<usize> = None;
        for l in &plan.layers {
            let si = shards.iter().position(|s| s.a.owns(l.layer)).unwrap_or(n_sh - 1);
            if prev.is_some() && prev != Some(si) {
                hops += 1; // activation crosses GPUs here (embd floats, via host in this bench)
            }
            prev = Some(si);
            let sh = &shards[si];
            let keys = pick_experts(l.layer);
            let t_io = Instant::now();
            let resolved = sh.cache.fetch_experts_batch(&keys)?;
            sh.dev.sync(&sh.cache, &resolved)?; // H2D upload is counted as I/O time
            let io = t_io.elapsed().as_secs_f64();
            io_secs[si] += io;
            tok_io += io;

            let dispatch_list: Vec<(usize, SlotTensorOffsets, f32)> = resolved
                .iter()
                .map(|r| (r.slot_idx, r.offsets, 1.0 / top_k as f32))
                .collect();
            let t_gpu = Instant::now();
            sh.dev.exec_moe_layer_fused(&test_x, &dispatch_list, &mut layer_out)?;
            let g = t_gpu.elapsed().as_secs_f64();
            gpu_secs[si] += g;
            tok_gpu += g;
        }
        let tok_ms = tok_t0.elapsed().as_secs_f64() * 1000.0;
        if tok < 3 || tok + 1 == tokens {
            let (mut cached, mut cap, mut hits, mut misses) = (0usize, 0usize, 0u64, 0u64);
            for s in &shards {
                let st = s.cache.stats();
                cached += st.cached_experts;
                cap += st.capacity_experts;
                hits += st.hits;
                misses += st.misses;
            }
            let hit_pct = if hits + misses > 0 { hits as f64 * 100.0 / (hits + misses) as f64 } else { 0.0 };
            println!(
                "  Token {:2}/{}: {:.1} ms  (NVMe IO {:.1} ms | GPU {:.1} ms)  |  Cache {}/{} ({:.1}% hit)",
                tok + 1,
                tokens,
                tok_ms,
                tok_io * 1000.0,
                tok_gpu * 1000.0,
                cached,
                cap,
                hit_pct
            );
        }
    }

    let total_secs = bench_start.elapsed().as_secs_f64().max(0.001);
    let total_io: f64 = io_secs.iter().sum();
    let total_gpu: f64 = gpu_secs.iter().sum();
    let expert_tps = tokens as f64 / total_secs;

    println!("\n=== Ringkasan Benchmark ===");
    let (mut all_hits, mut all_misses, mut all_bytes) = (0u64, 0u64, 0u64);
    for (i, s) in shards.iter().enumerate() {
        let st = s.cache.stats();
        all_hits += st.hits;
        all_misses += st.misses;
        all_bytes += st.nvme_bytes_read;
        let gb = st.nvme_bytes_read as f64 / 1_073_741_824.0;
        println!(
            "  GPU {} (layers {}, cache {}/{} experts, {:.2}/{:.2} GB)",
            s.a.ordinal,
            s.a.n_layers,
            st.cached_experts,
            st.capacity_experts,
            st.vram_used_mb / 1024.0,
            st.vram_budget_mb / 1024.0
        );
        println!(
            "      hit {:.1}% (hits={}, misses={}, avg miss={} us)  |  NVMe {:.2} GB @ {:.2} GB/s  |  IO {:.1} ms/tok  GPU {:.1} ms/tok",
            st.hit_rate_pct,
            st.hits,
            st.misses,
            st.avg_miss_us,
            gb,
            if io_secs[i] > 0.001 { gb / io_secs[i] } else { 0.0 },
            io_secs[i] / tokens as f64 * 1000.0,
            gpu_secs[i] / tokens as f64 * 1000.0
        );
    }
    let hit_pct = if all_hits + all_misses > 0 {
        all_hits as f64 * 100.0 / (all_hits + all_misses) as f64
    } else {
        0.0
    };
    let nvme_gb = all_bytes as f64 / 1_073_741_824.0;
    println!(
        "  Total Cache Hit Rate: {:.1}%  |  NVMe Direct I/O {:.2} GB read ({:.2} GB/s over IO time)",
        hit_pct,
        nvme_gb,
        if total_io > 0.001 { nvme_gb / total_io } else { 0.0 }
    );
    println!(
        "  Time Split          : NVMe IO {:.1} ms/tok  |  GPU FFN {:.1} ms/tok  |  GPU hops {:.0}/tok",
        total_io / tokens as f64 * 1000.0,
        total_gpu / tokens as f64 * 1000.0,
        hops as f64 / tokens as f64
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
    // An all-zero output on either side verifies nothing, so it must not count as a PASS.
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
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
