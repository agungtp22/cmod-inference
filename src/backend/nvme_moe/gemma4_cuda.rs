//! Gemma-4 MoE (`gemma4`, e.g. Gemma 4 26B-A4B-IT) NVMe-MoE engine for NVIDIA GPUs (CUDA).
//!
//! Features:
//! * **Multi-GPU pipeline split** via `placement::place` (works on 1 GPU or 2+ GPUs).
//! * **100% GPU-side MoE routing** (`RoutedExperts` + fused `geglu_fused_multi` + `router_topk_softmax_scale`)
//!   with zero host round-trips per layer when experts fit in VRAM.
//! * **Hybrid SWA (1024-token ring buffer) + Global Attention (shared K=V, `rope_freqs`)**.
//! * **Fused post-MoE kernel** (`gemma4_post_moe`: post2 norm + residual + post_ffw_norm + layer_out_scale).
//! * **Batched prefill** (`PREFILL_CHUNK = 128`) and **GPU top-k sampling** (20 floats D2H per token).

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
mod imp {
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use cudarc::driver::CudaSlice;
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::token::LlamaToken;
    use tokio::sync::mpsc;
    use tracing::{info, warn};

    use crate::backend::nvme_moe::cache::{ExpertCacheStats, ExpertKey, NvmeExpertCache};
    use crate::backend::nvme_moe::cuda::{
        logits_topk_cand_len, CudaMoeDevice, DevAddr, PinnedBuf, RoutedExperts, LOGITS_TOPK,
    };
    use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex, GgufTensorInfo};
    use crate::backend::nvme_moe::placement::{self, GpuOrder, LayerSplit};
    use crate::backend::nvme_moe::{resolve_candidates, BenchGpuOptions};
    use crate::backend::parser::{
        format_gemma4_tool_call, format_gemma4_tool_response, format_gemma4_tools_block,
        NativeOutputParser,
    };
    use crate::backend::{BackendHealth, EventStream, InferenceBackend};
    use crate::config::BackendConfig;
    use crate::ir::{
        CanonicalRequest, CanonicalResponse, CanonicalStreamEvent, CanonicalToolCall, ContentPart,
        PriorityLane, Role, StopReason, UsageStats,
    };
    use crate::telemetry::{make_request_record, TelemetryStore};

    const PREFILL_CHUNK: usize = 512;
    const DECODE_SPLITS: u32 = 32;
    const GRAPH_KEY_STAGE: u64 = 0x6734_5354_4147_4501;

    #[derive(Clone, Copy)]
    struct TensorRef {
        offset: u64,
        rows: u32,
        cols: u32,
        ggml_type: GgmlType,
    }

    struct Gemma4LayerResident {
        layer_idx: usize,
        gpu: usize,
        is_swa: bool,
        head_dim: u32,
        n_head_kv: u32,
        rope_base: f32,
        buf: CudaSlice<u8>,
        attn_norm: TensorRef,
        wq: TensorRef,
        wk: TensorRef,
        wv: Option<TensorRef>,
        wo: TensorRef,
        attn_q_norm: TensorRef,
        attn_k_norm: TensorRef,
        post_attn_norm: TensorRef,
        ffn_norm: TensorRef,
        ffn_gate: TensorRef,
        ffn_up: TensorRef,
        ffn_down: TensorRef,
        post_ffw_norm_1: TensorRef,
        pre_ffw_norm_2: TensorRef,
        post_ffw_norm_2: TensorRef,
        post_ffw_norm: TensorRef,
        router_scale: TensorRef,
        router_weight: TensorRef,
        layer_out_scale: TensorRef,
        down_exps_scale: CudaSlice<f32>,
    }

    struct GpuScratch {
        x: CudaSlice<f32>,
        norm: CudaSlice<f32>,
        q: CudaSlice<f32>,
        k: CudaSlice<f32>,
        v: CudaSlice<f32>,
        attn_tmp: CudaSlice<f32>,
        attn_part: CudaSlice<f32>,
        o: CudaSlice<f32>,
        o_norm: CudaSlice<f32>,
        attn_out: CudaSlice<f32>,
        mlp_in: CudaSlice<f32>,
        mlp_gate: CudaSlice<f32>,
        mlp_up: CudaSlice<f32>,
        mlp_mid: CudaSlice<f32>,
        mlp_down: CudaSlice<f32>,
        mlp_out: CudaSlice<f32>,
        router_in: CudaSlice<f32>,
        router_logits: CudaSlice<f32>,
        moe_in: CudaSlice<f32>,
        moe_raw: CudaSlice<f32>,
        final_norm: CudaSlice<f32>,
        logits: CudaSlice<f32>,
        cand_v: CudaSlice<f32>,
        cand_i: CudaSlice<u32>,
        top_v: CudaSlice<f32>,
        top_i: CudaSlice<u32>,
        tok_ids_dev: CudaSlice<u32>,
        d_pos_dev: CudaSlice<u32>,
        hop_pin: PinnedBuf<f32>,
        top_v_pin: PinnedBuf<f32>,
        top_i_pin: PinnedBuf<u32>,
    }

    struct GpuCtx {
        ordinal: usize,
        assignment: placement::Assignment,
        dev: CudaMoeDevice,
        cache: Arc<NvmeExpertCache>,
        routed: Option<RoutedExperts>,
        rope_freqs: Option<CudaSlice<f32>>,
        sc: GpuScratch,
    }

    struct LayerKvCache {
        k_buf: CudaSlice<u16>,
        v_buf: CudaSlice<u16>,
        max_seq: u32,
        is_ring: bool,
    }

    struct Gemma4Hparams {
        n_embd: u32,
        n_head: u32,
        n_ff_shared: u32,
        n_expert: usize,
        n_expert_used: usize,
        n_vocab: u32,
        swa_window: u32,
        rms_eps: f32,
        final_logit_softcap: f32,
        max_ctx: u32,
    }

    struct Gemma4EngineInner {
        _llama_backend: LlamaBackend,
        vocab_model: LlamaModel,
        model_id: String,
        model_path: String,
        hparams: Gemma4Hparams,
        gpus: Vec<GpuCtx>,
        first_gpu: usize,
        last_gpu: usize,
        tok_embd_first: CudaSlice<u8>,
        tok_embd_last: Option<CudaSlice<u8>>,
        tok_embd_type: GgmlType,
        output_norm_buf: CudaSlice<u8>,
        layers: Vec<Gemma4LayerResident>,
        telemetry: Arc<TelemetryStore>,
    }

    unsafe impl Send for Gemma4EngineInner {}
    unsafe impl Sync for Gemma4EngineInner {}

    struct GenJob {
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    }

    pub struct Gemma4CudaBackend {
        inner: Arc<Gemma4EngineInner>,
        worker_tx: std::sync::mpsc::Sender<GenJob>,
    }

    fn align_up(n: usize, a: usize) -> usize {
        (n + a - 1) & !(a - 1)
    }

    fn read_tensor_bytes(files: &[File], info: &GgufTensorInfo) -> Result<Vec<u8>> {
        let mut raw = vec![0u8; info.byte_len as usize];
        files[info.shard_idx as usize]
            .read_exact_at(&mut raw, info.abs_offset)
            .with_context(|| format!("gagal membaca tensor {}", info.name))?;
        Ok(raw)
    }

    fn read_tensor_f32(files: &[File], info: &GgufTensorInfo) -> Result<Vec<f32>> {
        let raw = read_tensor_bytes(files, info)?;
        let n: usize = info.dims.iter().copied().map(|d| d as usize).product();
        match info.ggml_type {
            GgmlType::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            GgmlType::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            GgmlType::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            other => {
                let mut out = vec![0.0f32; n];
                crate::backend::nvme_moe::quant::ggml_dequant(other, &raw, &mut out)
                    .with_context(|| format!("gagal dequant {} ({other:?})", info.name))?;
                Ok(out)
            }
        }
    }

    fn read_tensor_as_f32_bytes(files: &[File], info: &GgufTensorInfo) -> Result<Vec<u8>> {
        if info.ggml_type == GgmlType::F32 {
            return read_tensor_bytes(files, info);
        }
        let vals = read_tensor_f32(files, info)?;
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }

    fn alloc_gpu_scratch(
        dev: &CudaMoeDevice,
        hp: &Gemma4Hparams,
        max_q_dim: usize,
        max_kv_dim: usize,
        is_last: bool,
    ) -> Result<GpuScratch> {
        let embd = hp.n_embd as usize;
        let ff_sh = hp.n_ff_shared as usize;
        let ne = hp.n_expert;
        let nv = if is_last { hp.n_vocab as usize } else { 1 };
        let cand_len = if is_last { logits_topk_cand_len(hp.n_vocab) } else { 1 };
        let max_hd = (max_q_dim / (hp.n_head as usize).max(1)).max(256);
        let part_len = (hp.n_head as usize) * (DECODE_SPLITS as usize) * (max_hd + 4);
        Ok(GpuScratch {
            x: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            norm: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            q: dev.alloc_f32(PREFILL_CHUNK * max_q_dim)?,
            k: dev.alloc_f32(PREFILL_CHUNK * max_kv_dim)?,
            v: dev.alloc_f32(PREFILL_CHUNK * max_kv_dim)?,
            attn_tmp: dev.alloc_f32(PREFILL_CHUNK * max_q_dim)?,
            attn_part: dev.alloc_f32(part_len)?,
            o: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            o_norm: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            attn_out: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            mlp_in: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            mlp_gate: dev.alloc_f32(PREFILL_CHUNK * ff_sh)?,
            mlp_up: dev.alloc_f32(PREFILL_CHUNK * ff_sh)?,
            mlp_mid: dev.alloc_f32(PREFILL_CHUNK * ff_sh)?,
            mlp_down: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            mlp_out: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            router_in: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            router_logits: dev.alloc_f32(PREFILL_CHUNK * ne)?,
            moe_in: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            moe_raw: dev.alloc_f32(PREFILL_CHUNK * embd)?,
            final_norm: dev.alloc_f32(embd)?,
            logits: dev.alloc_f32(nv)?,
            cand_v: dev.alloc_f32(cand_len)?,
            cand_i: dev.alloc_u32(cand_len)?,
            top_v: dev.alloc_f32(LOGITS_TOPK)?,
            top_i: dev.alloc_u32(LOGITS_TOPK)?,
            tok_ids_dev: dev.alloc_u32(PREFILL_CHUNK)?,
            d_pos_dev: dev.alloc_u32(1)?,
            hop_pin: dev.alloc_pinned::<f32>(PREFILL_CHUNK * embd)?,
            top_v_pin: dev.alloc_pinned::<f32>(LOGITS_TOPK)?,
            top_i_pin: dev.alloc_pinned::<u32>(LOGITS_TOPK)?,
        })
    }

    fn merge_cache_stats(gpus: &[GpuCtx]) -> ExpertCacheStats {
        let mut out = ExpertCacheStats {
            cached_experts: 0,
            capacity_experts: 0,
            slot_bytes: 0,
            vram_used_mb: 0.0,
            vram_budget_mb: 0.0,
            hits: 0,
            misses: 0,
            hit_rate_pct: 0.0,
            nvme_bytes_read: 0,
            nvme_read_mbps: 0.0,
            avg_miss_us: 0,
            direct_io_enabled: true,
        };
        for g in gpus {
            let s = g.cache.stats();
            out.hits += s.hits;
            out.misses += s.misses;
            out.cached_experts += s.cached_experts;
            out.capacity_experts += s.capacity_experts;
            out.slot_bytes = s.slot_bytes;
            out.vram_used_mb += s.vram_used_mb;
            out.vram_budget_mb += s.vram_budget_mb;
            out.nvme_bytes_read += s.nvme_bytes_read;
            out.direct_io_enabled &= s.direct_io_enabled;
        }
        let tot = out.hits + out.misses;
        if tot > 0 {
            out.hit_rate_pct = (out.hits as f64 / tot as f64) * 100.0;
        }
        out
    }

    impl Gemma4CudaBackend {
        pub fn load(
            cfg: &BackendConfig,
            telemetry: Arc<TelemetryStore>,
            vram_cache_mb: usize,
        ) -> Result<Self> {
            let path = Path::new(cfg.model_path.trim());
            if !path.exists() {
                bail!("File model GGUF tidak ditemukan: {}", path.display());
            }
            let t0 = Instant::now();
            let idx = GgufIndex::open(path)?;
            let plan = Arc::new(idx.build_moe_plan(path)?);
            if plan.arch != "gemma4" {
                bail!("Arsitektur '{}' bukan gemma4", plan.arch);
            }
            if plan.layers.is_empty() {
                bail!("Model '{}' bukan model MoE (tidak ada *_exps.weight)", plan.model_name);
            }

            let get_u32 = |key: &str, default: u32| -> u32 {
                idx.kv.get(key).and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(default)
            };
            let get_f32 = |key: &str, default: f32| -> f32 {
                idx.kv.get(key).and_then(|v| v.as_f32()).unwrap_or(default)
            };

            let n_layer = plan.block_count;
            let n_embd = plan.embedding_length as u32;
            let n_head = get_u32("gemma4.attention.head_count", 16);
            let head_dim_full = get_u32("gemma4.attention.key_length", 512);
            let head_dim_swa = get_u32("gemma4.attention.key_length_swa", 256);
            let swa_window = get_u32("gemma4.attention.sliding_window", 1024);
            let rope_base_full = get_f32("gemma4.rope.freq_base", 1_000_000.0);
            let rope_base_swa = get_f32("gemma4.rope.freq_base_swa", 10_000.0);
            let rms_eps = get_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
            let final_logit_softcap = get_f32("gemma4.final_logit_softcapping", 30.0);
            let ctx_train = get_u32("gemma4.context_length", 262_144).max(512);
            let max_ctx = cfg.max_model_len.clamp(512, ctx_train);
            let head_kv_arr = idx
                .kv
                .get("gemma4.attention.head_count_kv")
                .and_then(|v| v.as_u32_slice())
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![8; n_layer]);
            let swa_pattern = idx
                .kv
                .get("gemma4.attention.sliding_window_pattern")
                .and_then(|v| v.as_bool_slice())
                .map(|s| s.to_vec())
                .unwrap_or_else(|| (0..n_layer).map(|i| i % 6 != 5).collect());

            let tok_embd_info = plan
                .tensors
                .get("token_embd.weight")
                .ok_or_else(|| anyhow!("Tensor token_embd.weight tidak ditemukan"))?;
            let n_vocab = tok_embd_info.dims[1] as u32;
            let tok_embd_type = tok_embd_info.ggml_type;

            let hparams = Gemma4Hparams {
                n_embd,
                n_head,
                n_ff_shared: plan.shared_ffn_length as u32,
                n_expert: plan.expert_count,
                n_expert_used: plan.expert_used_count,
                n_vocab,
                swa_window,
                rms_eps,
                final_logit_softcap,
                max_ctx,
            };

            // GPU placement
            let gpu_opts = BenchGpuOptions {
                gpus: Some(cfg.gpus.clone()),
                layer_split: cfg.layer_split.clone(),
                gpu_order: cfg.gpu_order.clone(),
                primary: cfg.primary_gpu,
            };
            let cands = resolve_candidates(&gpu_opts)?;
            let min_cache_mb = NvmeExpertCache::min_budget_mb(&plan);
            let reserve_mb: usize = std::env::var("CMOD_GPU_RESERVE_MB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(256);
            let layer_ids: Vec<usize> = (0..n_layer).collect();
            let mut assignments = placement::place(
                &cands,
                GpuOrder::parse(gpu_opts.effective_order())?,
                &LayerSplit::parse(&gpu_opts.layer_split)?,
                &layer_ids,
                vram_cache_mb,
                reserve_mb,
                min_cache_mb,
            )?;

            // Speed-balance layer split when using `auto` across 2+ GPUs (shift layers toward faster GPU
            // while keeping 100% of experts resident in VRAM).
            let slot_bytes = NvmeExpertCache::slot_bytes_for(&plan);
            let free_mb: HashMap<usize, usize> =
                cands.iter().map(|c| (c.ordinal, c.free_bytes / (1024 * 1024))).collect();
            let speed_of: HashMap<usize, f64> = cands.iter().map(|c| (c.ordinal, c.speed)).collect();
            let n_gpu = assignments.len();
            if matches!(LayerSplit::parse(&gpu_opts.layer_split)?, LayerSplit::Auto) && n_gpu == 2 {
                let s0 = *speed_of.get(&assignments[0].ordinal).unwrap_or(&1.0);
                let s1 = *speed_of.get(&assignments[1].ordinal).unwrap_or(&1.0);
                let target1 = ((s1 / (s0 + s1).max(1e-9)) * n_layer as f64).round() as usize;
                let free1 = *free_mb.get(&assignments[1].ordinal).unwrap_or(&0);
                // Find max layers that fit 100% on GPU 1 (faster GPU, last stage with LM head)
                let mut best1 = assignments[1].n_layers;
                for try1 in (assignments[1].n_layers + 1)..=target1.min(n_layer - 1) {
                    let est_res = try1 * 130 + 1500;
                    let need_exp = (try1 * plan.expert_count * slot_bytes).div_ceil(1 << 20);
                    if est_res + need_exp + reserve_mb <= free1 {
                        best1 = try1;
                    } else {
                        break;
                    }
                }
                if best1 > assignments[1].n_layers {
                    let split = n_layer - best1;
                    assignments[0].end_layer = split;
                    assignments[0].n_layers = split;
                    assignments[1].first_layer = split;
                    assignments[1].n_layers = best1;
                }
            }
            for (i, a) in assignments.iter_mut().enumerate() {
                let free = *free_mb.get(&a.ordinal).unwrap_or(&0);
                // Resident estimate: dense weights (~110 MB/layer) + KV (~100 MB/global layer) + embd (~800 MB) + scratch (~300 MB)
                let est_res_mb = a.n_layers * 130 + if i == 0 || i + 1 == n_gpu { 1100 } else { 300 } + 400;
                let room = free.saturating_sub(reserve_mb + est_res_mb);
                let need_mb = (a.n_layers * plan.expert_count * slot_bytes).div_ceil(1 << 20);
                a.cache_mb = need_mb.min(room).min(vram_cache_mb).max(min_cache_mb);
            }

            info!(
                model = %plan.model_name,
                layers = n_layer,
                experts = plan.expert_count,
                top_k = plan.expert_used_count,
                resident_gb = format!("{:.2}", plan.resident_bytes as f64 / 1_073_741_824.0),
                nvme_gb = format!("{:.2}", plan.streamable_expert_bytes as f64 / 1_073_741_824.0),
                max_ctx,
                gpus = n_gpu,
                "Memuat Gemma-4 NVMe-MoE engine (CUDA)"
            );

            // 1. Vocab-only LlamaModel for exact Gemma-4 tokenizer
            let mut llama_backend = LlamaBackend::init().context("gagal init LlamaBackend vocab")?;
            if std::env::var("CMOD_INFERENCE_LLAMA_LOGS").is_err() {
                llama_backend.void_logs();
            }
            let vocab_params = LlamaModelParams::default()
                .with_vocab_only(true)
                .with_n_gpu_layers(0);
            let vocab_model = LlamaModel::load_from_file(&llama_backend, &plan.shard_paths[0], &vocab_params)
                .context("gagal memuat vocab GGUF")?;

            let shard_files: Vec<File> = plan
                .shard_paths
                .iter()
                .map(|p| File::open(p).with_context(|| format!("gagal buka shard {}", p.display())))
                .collect::<Result<Vec<_>>>()?;

            let rope_freqs_host = plan
                .tensors
                .get("rope_freqs.weight")
                .map(|rf| read_tensor_f32(&shard_files, rf))
                .transpose()?;

            let max_ff = plan.expert_ffn_length.max(hparams.n_ff_shared as usize).max(256);
            let max_q_dim = (n_head * head_dim_full.max(head_dim_swa)) as usize;
            let max_kv_dim = (head_kv_arr.iter().copied().max().unwrap_or(8) * head_dim_full.max(head_dim_swa)) as usize;

            let mut gpus: Vec<GpuCtx> = Vec::with_capacity(n_gpu);
            for (gi, a) in assignments.iter().enumerate() {
                let cache = NvmeExpertCache::new(plan.clone(), a.cache_mb, true, 8)?;
                let dev = CudaMoeDevice::from_cache(a.ordinal, &cache, n_embd as usize, max_ff)?;
                let is_last = gi + 1 == n_gpu;
                let sc = alloc_gpu_scratch(&dev, &hparams, max_q_dim, max_kv_dim, is_last)?;
                let rope_freqs = match &rope_freqs_host {
                    Some(rf) => Some(dev.upload_f32(rf)?),
                    None => None,
                };
                let last_s = if a.end_layer == usize::MAX { "end".to_string() } else { (a.end_layer - 1).to_string() };
                info!(
                    gpu = a.ordinal,
                    name = dev.device_name(),
                    layers = format!("{}..{}", a.first_layer, last_s),
                    cache_slots = cache.capacity(),
                    cache_mb = a.cache_mb,
                    "Gemma-4 GPU pipeline stage siap"
                );
                gpus.push(GpuCtx {
                    ordinal: a.ordinal,
                    assignment: a.clone(),
                    dev,
                    cache: Arc::new(cache),
                    routed: None,
                    rope_freqs,
                    sc,
                });
            }

            let gpu_of_layer = |l: usize| -> usize {
                gpus.iter().position(|g| g.assignment.owns(l)).unwrap_or(gpus.len() - 1)
            };
            let first_gpu = gpu_of_layer(0);
            let last_gpu = gpu_of_layer(n_layer.saturating_sub(1));

            let tok_embd_bytes = read_tensor_bytes(&shard_files, tok_embd_info)?;
            let tok_embd_first = gpus[first_gpu].dev.upload_u8(&tok_embd_bytes)?;
            let tok_embd_last = if last_gpu != first_gpu {
                Some(gpus[last_gpu].dev.upload_u8(&tok_embd_bytes)?)
            } else {
                None
            };
            drop(tok_embd_bytes);

            let output_norm_info = plan
                .tensors
                .get("output_norm.weight")
                .ok_or_else(|| anyhow!("output_norm.weight tidak ditemukan"))?;
            let output_norm_buf = gpus[last_gpu].dev.upload_u8(&read_tensor_as_f32_bytes(&shard_files, output_norm_info)?)?;

            // Load per-layer resident tensors
            let mut layers = Vec::with_capacity(n_layer);
            for l in 0..n_layer {
                let gi = gpu_of_layer(l);
                let is_swa = *swa_pattern.get(l).unwrap_or(&true);
                let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
                let n_head_kv = *head_kv_arr.get(l).unwrap_or(&8);
                let rope_base = if is_swa { rope_base_swa } else { rope_base_full };

                let req_t = |suffix: &str| -> Result<&GgufTensorInfo> {
                    let name = format!("blk.{l}.{suffix}");
                    plan.tensors.get(&name).ok_or_else(|| anyhow!("Tensor {name} tidak ditemukan"))
                };
                let opt_t = |suffix: &str| -> Option<&GgufTensorInfo> {
                    plan.tensors.get(&format!("blk.{l}.{suffix}"))
                };

                let t_attn_norm = req_t("attn_norm.weight")?;
                let t_wq = req_t("attn_q.weight")?;
                let t_wk = req_t("attn_k.weight")?;
                let t_wv = opt_t("attn_v.weight");
                let t_wo = req_t("attn_output.weight")?;
                let t_q_norm = req_t("attn_q_norm.weight")?;
                let t_k_norm = req_t("attn_k_norm.weight")?;
                let t_post_attn = req_t("post_attention_norm.weight")?;
                let t_ffn_norm = req_t("ffn_norm.weight")?;
                let t_gate = req_t("ffn_gate.weight")?;
                let t_up = req_t("ffn_up.weight")?;
                let t_down = req_t("ffn_down.weight")?;
                let t_post_ffw1 = req_t("post_ffw_norm_1.weight")?;
                let t_pre_ffw2 = req_t("pre_ffw_norm_2.weight")?;
                let t_post_ffw2 = req_t("post_ffw_norm_2.weight")?;
                let t_post_ffw = req_t("post_ffw_norm.weight")?;
                let t_r_scale = req_t("ffn_gate_inp.scale")?;
                let t_r_w = req_t("ffn_gate_inp.weight")?;
                let t_l_scale = req_t("layer_output_scale.weight")?;

                let down_scale_vec = match opt_t("ffn_down_exps.scale") {
                    Some(ds) => read_tensor_f32(&shard_files, ds)?,
                    None => vec![1.0f32; hparams.n_expert],
                };
                let down_exps_scale = gpus[gi].dev.upload_f32(&down_scale_vec)?;

                let mut packed = Vec::new();
                let mut add_t = |info: &GgufTensorInfo, force_f32: bool| -> Result<TensorRef> {
                    let off = align_up(packed.len(), 256);
                    packed.resize(off, 0);
                    let (bytes, ty) = if force_f32 {
                        (read_tensor_as_f32_bytes(&shard_files, info)?, GgmlType::F32)
                    } else {
                        (read_tensor_bytes(&shard_files, info)?, info.ggml_type)
                    };
                    packed.extend_from_slice(&bytes);
                    let cols = info.dims.first().copied().unwrap_or(1) as u32;
                    let rows = info.dims.get(1).copied().unwrap_or(1) as u32;
                    Ok(TensorRef { offset: off as u64, rows, cols, ggml_type: ty })
                };

                let attn_norm = add_t(t_attn_norm, true)?;
                let wq = add_t(t_wq, false)?;
                let wk = add_t(t_wk, false)?;
                let wv = match t_wv {
                    Some(v) => Some(add_t(v, false)?),
                    None => None,
                };
                let wo = add_t(t_wo, false)?;
                let attn_q_norm = add_t(t_q_norm, true)?;
                let attn_k_norm = add_t(t_k_norm, true)?;
                let post_attn_norm = add_t(t_post_attn, true)?;
                let ffn_norm = add_t(t_ffn_norm, true)?;
                let ffn_gate = add_t(t_gate, false)?;
                let ffn_up = add_t(t_up, false)?;
                let ffn_down = add_t(t_down, false)?;
                let post_ffw_norm_1 = add_t(t_post_ffw1, true)?;
                let pre_ffw_norm_2 = add_t(t_pre_ffw2, true)?;
                let post_ffw_norm_2 = add_t(t_post_ffw2, true)?;
                let post_ffw_norm = add_t(t_post_ffw, true)?;
                let router_scale = add_t(t_r_scale, true)?;
                let router_weight = add_t(t_r_w, false)?;
                let layer_out_scale = add_t(t_l_scale, true)?;

                let buf = gpus[gi].dev.upload_u8(&packed)?;
                layers.push(Gemma4LayerResident {
                    layer_idx: l,
                    gpu: gi,
                    is_swa,
                    head_dim,
                    n_head_kv,
                    rope_base,
                    buf,
                    attn_norm,
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_q_norm,
                    attn_k_norm,
                    post_attn_norm,
                    ffn_norm,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    post_ffw_norm_1,
                    pre_ffw_norm_2,
                    post_ffw_norm_2,
                    post_ffw_norm,
                    router_scale,
                    router_weight,
                    layer_out_scale,
                    down_exps_scale,
                });
            }

            // Preload 100% of each GPU's experts into VRAM RoutedExperts
            for (gi, g) in gpus.iter_mut().enumerate() {
                let own: Vec<usize> = layers.iter().filter(|l| l.gpu == gi).map(|l| l.layer_idx).collect();
                let need = own.len() * hparams.n_expert;
                if own.is_empty() {
                    continue;
                }
                if g.cache.capacity() < need {
                    bail!(
                        "Gemma-4 CUDA GPU {} kekurangan VRAM expert cache ({} < {} slots); naikkan --vram-cache-mb",
                        g.ordinal,
                        g.cache.capacity(),
                        need
                    );
                }
                let t_pre = Instant::now();
                let mut entries = Vec::with_capacity(need);
                for &l in &own {
                    for chunk in (0..hparams.n_expert).collect::<Vec<_>>().chunks(64) {
                        let keys: Vec<ExpertKey> =
                            chunk.iter().map(|&e| ExpertKey { layer: l as u16, expert: e as u16 }).collect();
                        let resolved = g.cache.fetch_experts_batch(&keys)?;
                        g.dev.sync_resolved(&g.cache, &resolved)?;
                        for r in &resolved {
                            entries.push((r.key.layer as usize, r.key.expert as usize, r.slot_idx, r.offsets));
                        }
                    }
                }
                let routed = g.dev.build_routed_with(
                    n_layer,
                    hparams.n_expert,
                    hparams.n_expert_used,
                    PREFILL_CHUNK,
                    &entries,
                    &[],
                )?;
                info!(
                    gpu = g.ordinal,
                    experts = need,
                    load_ms = t_pre.elapsed().as_millis(),
                    "Gemma-4 CUDA: semua expert dimuat ke VRAM; GPU routing aktif"
                );
                g.routed = Some(routed);
            }

            // Allocate KV caches per layer (SWA = 2x swa_window ring buffer for multi-turn prefix reuse, Global = max_ctx)
            let swa_ring_cap = (hparams.swa_window * 2).min(hparams.max_ctx);
            let mut kv_caches = Vec::with_capacity(n_layer);
            for l in &layers {
                let g = &gpus[l.gpu];
                let (max_seq, is_ring) = if l.is_swa {
                    (swa_ring_cap, true)
                } else {
                    (hparams.max_ctx, false)
                };
                let elems = (l.n_head_kv as usize) * (max_seq as usize) * (l.head_dim as usize);
                kv_caches.push(LayerKvCache {
                    k_buf: g.dev.alloc_u16(elems)?,
                    v_buf: g.dev.alloc_u16(elems)?,
                    max_seq,
                    is_ring,
                });
            }

            let model_id = if cfg.model.is_empty() || cfg.model == "cmod-doc-extract" {
                plan.model_name.clone()
            } else {
                cfg.model.clone()
            };

            let inner = Arc::new(Gemma4EngineInner {
                _llama_backend: llama_backend,
                vocab_model,
                model_id,
                model_path: cfg.model_path.clone(),
                hparams,
                gpus,
                first_gpu,
                last_gpu,
                tok_embd_first,
                tok_embd_last,
                tok_embd_type,
                output_norm_buf,
                layers,
                telemetry,
            });
            inner.telemetry.update_expert_cache(merge_cache_stats(&inner.gpus));
            info!(
                gpus = inner.gpus.len(),
                load_ms = t0.elapsed().as_millis(),
                "Gemma-4 NVMe-MoE engine (CUDA) siap!"
            );

            let (worker_tx, worker_rx) = std::sync::mpsc::channel::<GenJob>();
            let w_inner = inner.clone();
            std::thread::Builder::new()
                .name("cmod-gemma4-cuda-worker".to_string())
                .spawn(move || worker_loop(w_inner, worker_rx, kv_caches))
                .context("gagal membuat thread worker gemma4-cuda")?;

            Ok(Self { inner, worker_tx })
        }
    }

    fn format_gemma4_prompt(req: &CanonicalRequest) -> String {
        let enable_thinking = !req.sampling.non_thinking;
        let sys_text: String = req
            .system
            .iter()
            .map(|b| b.text.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let tools_block = format_gemma4_tools_block(&req.tools, req.tool_choice.as_ref());

        let mut rendered = String::new();
        if enable_thinking || !sys_text.is_empty() || tools_block.is_some() {
            rendered.push_str("<|turn>system\n");
            if enable_thinking {
                rendered.push_str("<|think|>\n");
            }
            if !sys_text.is_empty() {
                rendered.push_str(&sys_text);
            }
            if let Some(tb) = &tools_block {
                rendered.push_str(tb);
            }
            rendered.push_str("<turn|>\n");
        }

        // Map tool_call_id -> function name for official Gemma 4 `<|tool_response>response:name{...}<tool_response|>`
        let mut id_to_name: HashMap<String, String> = HashMap::new();
        for msg in &req.messages {
            for p in &msg.parts {
                if let ContentPart::ToolUse { id, name, .. } = p {
                    id_to_name.insert(id.clone(), name.clone());
                }
            }
        }

        let msgs = &req.messages;
        let mut prev_non_tool_assistant = false;
        let mut last_was_tool_response = false;
        let mut last_was_tool_call = false;

        let mut i = 0usize;
        while i < msgs.len() {
            let msg = &msgs[i];
            if msg.role == Role::Tool {
                // Standalone Role::Tool without preceding assistant ToolUse (defensive fallback)
                for p in &msg.parts {
                    if let ContentPart::ToolResult { tool_call_id, content, .. } = p {
                        let name = id_to_name
                            .get(tool_call_id)
                            .map(|s| s.as_str())
                            .unwrap_or("unknown");
                        rendered.push_str(&format_gemma4_tool_response(name, content));
                        last_was_tool_response = true;
                        last_was_tool_call = false;
                    }
                }
                i += 1;
                continue;
            }

            let is_assistant = msg.role == Role::Assistant;
            let continue_same_model_turn = is_assistant && prev_non_tool_assistant;
            if !continue_same_model_turn {
                let role_str = if is_assistant { "model" } else { "user" };
                rendered.push_str(&format!("<|turn>{role_str}\n"));
            }

            last_was_tool_response = false;
            last_was_tool_call = false;
            let mut has_tool_calls = false;
            let mut has_text = false;

            // 1. Emit tool calls (if any) in official `<|tool_call>call:name{...}<tool_call|>` DSL
            for p in &msg.parts {
                if let ContentPart::ToolUse { name, arguments, .. } = p {
                    rendered.push_str(&format_gemma4_tool_call(name, arguments));
                    has_tool_calls = true;
                    last_was_tool_call = true;
                }
            }

            // 2. Forward-scan immediately following Role::Tool messages and emit inside the SAME model turn
            let mut emitted_tool_resp = false;
            let mut k = i + 1;
            if is_assistant && has_tool_calls {
                while k < msgs.len() && msgs[k].role == Role::Tool {
                    for p in &msgs[k].parts {
                        if let ContentPart::ToolResult { tool_call_id, content, .. } = p {
                            let name = id_to_name
                                .get(tool_call_id)
                                .map(|s| s.as_str())
                                .unwrap_or("unknown");
                            rendered.push_str(&format_gemma4_tool_response(name, content));
                            emitted_tool_resp = true;
                            last_was_tool_response = true;
                            last_was_tool_call = false;
                        }
                    }
                    k += 1;
                }
            }

            // 3. Emit text parts (and any inline ToolResult parts on non-Tool messages)
            for p in &msg.parts {
                match p {
                    ContentPart::Text { text } => {
                        let t = text.trim();
                        if !t.is_empty() {
                            rendered.push_str(t);
                            has_text = true;
                        }
                    }
                    ContentPart::ToolResult { tool_call_id, content, .. } => {
                        let name = id_to_name
                            .get(tool_call_id)
                            .map(|s| s.as_str())
                            .unwrap_or("unknown");
                        rendered.push_str(&format_gemma4_tool_response(name, content));
                        emitted_tool_resp = true;
                        last_was_tool_response = true;
                        last_was_tool_call = false;
                    }
                    ContentPart::ToolUse { .. } | ContentPart::Image { .. } => {}
                }
            }

            // Find next non-tool message role
            let next_non_tool = msgs[k..].iter().find(|m| m.role != Role::Tool);
            let continues_into_next = is_assistant
                && next_non_tool.is_some_and(|m| m.role == Role::Assistant)
                && (!has_tool_calls || emitted_tool_resp);

            if last_was_tool_call && !emitted_tool_resp {
                rendered.push_str("<|tool_response>");
            } else if continues_into_next {
                // Keep model turn open into the next assistant message
            } else if !(emitted_tool_resp && !has_text && next_non_tool.is_none()) {
                rendered.push_str("<turn|>\n");
            }

            prev_non_tool_assistant = is_assistant;
            i = k;
        }

        // Generation prompt
        if !last_was_tool_response && !last_was_tool_call {
            rendered.push_str("<|turn>model\n");
            if !enable_thinking {
                rendered.push_str("<|channel>thought\n<channel|>");
            }
        } else if last_was_tool_response && enable_thinking {
            rendered.push_str("<|channel>thought\n");
        }
        rendered
    }

    struct WorkerHost {
        tok_pin: PinnedBuf<u32>,
        pos_pin: PinnedBuf<u32>,
        cached_tokens: Vec<u32>,
    }

    fn encode_gemma4_layer(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        l: usize,
        n: usize,
        pos0: u32,
        d_pos: Option<&CudaSlice<u32>>,
        n_splits: u32,
    ) -> Result<()> {
        let layer = &inner.layers[l];
        let hp = &inner.hparams;
        let embd = hp.n_embd;
        let embd_us = embd as usize;
        let eps = hp.rms_eps;
        let nn = n as u32;
        let inv_sqrt_embd = 1.0 / (embd as f32).sqrt();
        let g = &inner.gpus[layer.gpu];
        let m = &g.dev;
        let sc = &g.sc;
        let w = &layer.buf;
        let kv = &kv_caches[l];
        let q_dim = (hp.n_head * layer.head_dim) as usize;
        let kv_dim = (layer.n_head_kv * layer.head_dim) as usize;
        let ff_sh = hp.n_ff_shared as usize;

        // Pre-attention RMSNorm
        m.gemma4_rmsnorm_scaled(&sc.x, Some((w, layer.attn_norm.offset)), &sc.norm, embd, eps, 1.0, nn)?;

        // Q projection + Q-norm + RoPE
        m.launch_matvec_rows(w, layer.wq.offset as usize, layer.wq.ggml_type, layer.wq.rows, layer.wq.cols, &sc.norm, embd_us, &sc.q, q_dim, n)?;
        let freqs = if !layer.is_swa { g.rope_freqs.as_ref() } else { None };
        m.gemma4_head_norm_rope(&sc.q, Some((w, layer.attn_q_norm.offset)), freqs, hp.n_head, layer.head_dim, pos0, d_pos, layer.rope_base, eps, true, nn)?;

        // K & V projections (global layers share K=V before K-norm/RoPE)
        m.launch_matvec_rows(w, layer.wk.offset as usize, layer.wk.ggml_type, layer.wk.rows, layer.wk.cols, &sc.norm, embd_us, &sc.k, kv_dim, n)?;
        if let Some(wv) = layer.wv {
            m.launch_matvec_rows(w, wv.offset as usize, wv.ggml_type, wv.rows, wv.cols, &sc.norm, embd_us, &sc.v, kv_dim, n)?;
        } else {
            m.dtod_f32(&sc.v, &sc.k, n * kv_dim)?;
        }
        m.gemma4_head_norm_rope(&sc.k, Some((w, layer.attn_k_norm.offset)), freqs, layer.n_head_kv, layer.head_dim, pos0, d_pos, layer.rope_base, eps, true, nn)?;
        m.gemma4_head_norm_rope(&sc.v, None, None::<&CudaSlice<f32>>, layer.n_head_kv, layer.head_dim, pos0, d_pos, layer.rope_base, eps, false, nn)?;

        // KV store + Split-K register-resident GQA attention (attn_scale = 1.0)
        m.gemma4_kv_store_f16(&sc.k, &sc.v, &kv.k_buf, &kv.v_buf, layer.n_head_kv, layer.head_dim, kv.max_seq, pos0, d_pos, kv.is_ring, nn)?;
        m.gemma4_gqa_attn_f16(&sc.q, &kv.k_buf, &kv.v_buf, &sc.attn_tmp, &sc.attn_part, hp.n_head, layer.n_head_kv, layer.head_dim, kv.max_seq, pos0, d_pos, kv.is_ring, hp.swa_window, 1.0, n_splits, nn)?;

        // Output projection + post_attention_norm + residual
        m.launch_matvec_rows(w, layer.wo.offset as usize, layer.wo.ggml_type, layer.wo.rows, layer.wo.cols, &sc.attn_tmp, q_dim, &sc.o, embd_us, n)?;
        m.gemma4_rmsnorm_scaled(&sc.o, Some((w, layer.post_attn_norm.offset)), &sc.o_norm, embd, eps, 1.0, nn)?;
        m.gemma4_add(&sc.x, &sc.o_norm, &sc.attn_out, embd * nn)?;

        // Parallel Shared MLP branch (GeGLU)
        m.gemma4_rmsnorm_scaled(&sc.attn_out, Some((w, layer.ffn_norm.offset)), &sc.mlp_in, embd, eps, 1.0, nn)?;
        m.launch_matvec_rows(w, layer.ffn_gate.offset as usize, layer.ffn_gate.ggml_type, layer.ffn_gate.rows, layer.ffn_gate.cols, &sc.mlp_in, embd_us, &sc.mlp_gate, ff_sh, n)?;
        m.launch_matvec_rows(w, layer.ffn_up.offset as usize, layer.ffn_up.ggml_type, layer.ffn_up.rows, layer.ffn_up.cols, &sc.mlp_in, embd_us, &sc.mlp_up, ff_sh, n)?;
        m.geglu_separate_rows(&sc.mlp_gate, &sc.mlp_up, &sc.mlp_mid, hp.n_ff_shared * nn)?;
        m.launch_matvec_rows(w, layer.ffn_down.offset as usize, layer.ffn_down.ggml_type, layer.ffn_down.rows, layer.ffn_down.cols, &sc.mlp_mid, ff_sh, &sc.mlp_down, embd_us, n)?;
        m.gemma4_rmsnorm_scaled(&sc.mlp_down, Some((w, layer.post_ffw_norm_1.offset)), &sc.mlp_out, embd, eps, 1.0, nn)?;

        // MoE Router + GPU-routed Experts (GeGLU)
        m.gemma4_rmsnorm_scaled(&sc.attn_out, Some((w, layer.router_scale.offset)), &sc.router_in, embd, eps, inv_sqrt_embd, nn)?;
        m.launch_matvec_rows(w, layer.router_weight.offset as usize, layer.router_weight.ggml_type, layer.router_weight.rows, layer.router_weight.cols, &sc.router_in, embd_us, &sc.router_logits, hp.n_expert, n)?;
        m.gemma4_rmsnorm_scaled(&sc.attn_out, Some((w, layer.pre_ffw_norm_2.offset)), &sc.moe_in, embd, eps, 1.0, nn)?;

        let routed = g.routed.as_ref().ok_or_else(|| anyhow!("layer {l}: routing GPU tidak aktif"))?;
        m.router_topk_scaled(routed, &sc.router_logits, Some(&layer.down_exps_scale), nn)?;
        m.moe_experts_routed(routed, l, &sc.moe_in, &sc.moe_raw, embd, false, 0.0, nn)?;

        // Fused post-MoE: post_ffw_norm_2 + mlp_out + post_ffw_norm + residual * layer_output_scale
        m.gemma4_post_moe(
            &sc.attn_out,
            &sc.mlp_out,
            &sc.moe_raw,
            w,
            layer.post_ffw_norm_2.offset,
            layer.post_ffw_norm.offset,
            layer.layer_out_scale.offset,
            &sc.x,
            embd,
            eps,
            nn,
        )?;
        Ok(())
    }

    fn encode_gemma4_head(inner: &Gemma4EngineInner, n: usize) -> Result<()> {
        let hp = &inner.hparams;
        let embd = hp.n_embd;
        let embd_us = embd as usize;
        let lg = &inner.gpus[inner.last_gpu];
        let m = &lg.dev;
        let sc = &lg.sc;
        let last_row_addr = sc.x.addr() + ((n - 1) * embd_us * 4) as u64;
        struct RawAddr(u64);
        impl DevAddr for RawAddr {
            fn addr(&self) -> u64 { self.0 }
        }
        m.gemma4_rmsnorm_scaled(&RawAddr(last_row_addr), Some((&inner.output_norm_buf, 0)), &sc.final_norm, embd, hp.rms_eps, 1.0, 1)?;
        let lm_head = inner.tok_embd_last.as_ref().unwrap_or(&inner.tok_embd_first);
        m.launch_matvec_rows(lm_head, 0, inner.tok_embd_type, hp.n_vocab, embd, &sc.final_norm, embd_us, &sc.logits, hp.n_vocab as usize, 1)?;
        if hp.final_logit_softcap > 0.0 {
            m.gemma4_softcap(&sc.logits, hp.n_vocab, hp.final_logit_softcap)?;
        }
        m.logits_topk(&sc.logits, hp.n_vocab, &sc.cand_v, &sc.cand_i, &sc.top_v, &sc.top_i)?;
        Ok(())
    }

    fn forward_decode_graphed(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        wh: &mut WorkerHost,
        tok_id: u32,
        pos: u32,
    ) -> Result<()> {
        let hp = &inner.hparams;
        let embd = hp.n_embd;
        let embd_us = embd as usize;
        let n_gpu = inner.gpus.len();

        wh.tok_pin.as_mut_slice()[0] = tok_id;
        wh.pos_pin.as_mut_slice()[0] = pos;

        // Upload token id to first GPU and pos to every GPU (4 bytes each, async)
        let fg = &inner.gpus[inner.first_gpu];
        fg.dev.htod_pinned_async(&wh.tok_pin, 0, 1, &fg.sc.tok_ids_dev)?;
        for g in &inner.gpus {
            g.dev.htod_pinned_async(&wh.pos_pin, 0, 1, &g.sc.d_pos_dev)?;
        }

        for gi in 0..n_gpu {
            let g = &inner.gpus[gi];
            let is_first = gi == inner.first_gpu;
            let is_last = gi == inner.last_gpu;
            if gi > 0 {
                // Hop hidden state from previous GPU -> current GPU (11 KB)
                let prev = &inner.gpus[gi - 1];
                prev.dev.dtoh_pinned_async(&prev.sc.x, &prev.sc.hop_pin, 0, embd_us)?;
                prev.dev.sync_stream()?;
                g.dev.htod_pinned_async(&prev.sc.hop_pin, 0, embd_us, &g.sc.x)?;
            }
            if !g.dev.launch_cached_graph(GRAPH_KEY_STAGE)? {
                g.dev.capture_begin()?;
                let cap_res = (|| -> Result<()> {
                    if is_first {
                        let ok = g.dev.embed_rows(
                            inner.tok_embd_type,
                            &inner.tok_embd_first,
                            &g.sc.x,
                            &g.sc.tok_ids_dev,
                            embd,
                            (embd as f32).sqrt(),
                            1,
                        )?;
                        if !ok {
                            bail!("embed_rows tidak mendukung tipe {:?}", inner.tok_embd_type);
                        }
                    }
                    for (l, layer) in inner.layers.iter().enumerate() {
                        if layer.gpu == gi {
                            encode_gemma4_layer(inner, kv_caches, l, 1, 0, Some(&g.sc.d_pos_dev), DECODE_SPLITS)?;
                        }
                    }
                    if is_last {
                        encode_gemma4_head(inner, 1)?;
                    }
                    Ok(())
                })();
                match cap_res {
                    Ok(()) => g.dev.capture_end_launch(GRAPH_KEY_STAGE)?,
                    Err(e) => {
                        g.dev.capture_abort();
                        return Err(e);
                    }
                }
            }
        }

        let lg = &inner.gpus[inner.last_gpu];
        lg.dev.dtoh_pinned_async(&lg.sc.top_v, &lg.sc.top_v_pin, 0, LOGITS_TOPK)?;
        lg.dev.dtoh_pinned_async(&lg.sc.top_i, &lg.sc.top_i_pin, 0, LOGITS_TOPK)?;
        lg.dev.sync_stream()?;
        Ok(())
    }

    fn forward_rows(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        wh: &mut WorkerHost,
        tok_ids: &[u32],
        pos0: u32,
        compute_logits: bool,
    ) -> Result<()> {
        let n = tok_ids.len();
        debug_assert!((1..=PREFILL_CHUNK).contains(&n));
        if n == 1 && compute_logits && std::env::var("CMOD_GEMMA4_NO_GRAPH").is_err() {
            return forward_decode_graphed(inner, kv_caches, wh, tok_ids[0], pos0);
        }
        let hp = &inner.hparams;
        let embd = hp.n_embd;
        let embd_us = embd as usize;
        let nn = n as u32;

        // 1. Token embeddings on first_gpu (zero-alloc via pinned host buffer)
        let fg = &inner.gpus[inner.first_gpu];
        wh.tok_pin.as_mut_slice()[..n].copy_from_slice(tok_ids);
        fg.dev.htod_pinned_async(&wh.tok_pin, 0, n, &fg.sc.tok_ids_dev)?;
        let ok = fg.dev.embed_rows(
            inner.tok_embd_type,
            &inner.tok_embd_first,
            &fg.sc.x,
            &fg.sc.tok_ids_dev,
            embd,
            (embd as f32).sqrt(),
            nn,
        )?;
        if !ok {
            bail!("embed_rows tidak mendukung tipe {:?}", inner.tok_embd_type);
        }

        // 2. Transformer layers across pipeline GPUs
        let mut cur_gpu = inner.first_gpu;
        let n_splits = if n == 1 { DECODE_SPLITS } else { 1 };
        for (l, layer) in inner.layers.iter().enumerate() {
            if layer.gpu != cur_gpu {
                let from = &inner.gpus[cur_gpu];
                let to = &inner.gpus[layer.gpu];
                let count = n * embd_us;
                from.dev.dtoh_pinned_async(&from.sc.x, &from.sc.hop_pin, 0, count)?;
                from.dev.sync_stream()?;
                to.dev.htod_pinned_async(&from.sc.hop_pin, 0, count, &to.sc.x)?;
                cur_gpu = layer.gpu;
            }
            encode_gemma4_layer(inner, kv_caches, l, n, pos0, None, n_splits)?;
        }

        if compute_logits {
            encode_gemma4_head(inner, n)?;
            let lg = &inner.gpus[inner.last_gpu];
            lg.dev.dtoh_pinned_async(&lg.sc.top_v, &lg.sc.top_v_pin, 0, LOGITS_TOPK)?;
            lg.dev.dtoh_pinned_async(&lg.sc.top_i, &lg.sc.top_i_pin, 0, LOGITS_TOPK)?;
            lg.dev.sync_stream()?;
        }
        Ok(())
    }

    fn sample_from_topk(top_v: &[f32], top_i: &[u32], temperature: f64, top_p: f64, top_k: usize, rng: &mut u64) -> u32 {
        if temperature <= 0.01 || top_k <= 1 {
            return top_i[0];
        }
        let k = top_k.min(top_v.len()).max(1);
        let max_v = top_v[0];
        let inv_t = 1.0 / (temperature as f32);
        let mut probs = Vec::with_capacity(k);
        let mut sum = 0.0f32;
        for j in 0..k {
            let p = ((top_v[j] - max_v) * inv_t).exp();
            probs.push((top_i[j], p));
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return top_i[0];
        }
        let inv_sum = 1.0 / sum;
        let mut cum = 0.0f32;
        let mut cut = k;
        for (idx, (_, p)) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            cum += *p;
            if cum as f64 >= top_p {
                cut = idx + 1;
                break;
            }
        }
        probs.truncate(cut);
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let u = ((*rng >> 11) as f32 / ((1u64 << 53) as f32)) * renorm;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= u {
                return id;
            }
        }
        probs[0].0
    }

    fn execute_request(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        wh: &mut WorkerHost,
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    ) -> Result<()> {
        let req_started = Instant::now();
        let lane_str = match req.priority {
            PriorityLane::Interactive => "interactive",
            PriorityLane::Batch => "batch",
        };
        let prompt = format_gemma4_prompt(&req);
        let ids: Vec<u32> = inner
            .vocab_model
            .vocab()
            .tokenize(prompt.as_bytes(), true, true)
            .iter()
            .map(|t| t.0 as u32)
            .collect();
        if ids.is_empty() {
            bail!("Prompt kosong setelah tokenisasi");
        }
        let max_ctx = inner.hparams.max_ctx as usize;
        if ids.len() + 1 >= max_ctx {
            bail!("context_length_exceeded");
        }
        let input_count = ids.len() as u64;
        let available_out = max_ctx.saturating_sub(ids.len() + 1).max(1);
        let max_new = (req.sampling.max_tokens.unwrap_or(512) as usize).min(available_out);

        inner.telemetry.mark_slot_reading(0, &req.request_id, &req.model, lane_str, input_count, 0);
        let _ = tx.send(Ok(CanonicalStreamEvent::Start {
            id: req.request_id.clone(),
            model: req.model.clone(),
        }));

        // 1. Exact KV prefix reuse (2x SWA ring-buffer safe) + batched prefill
        let prefill_t0 = Instant::now();
        let swa_window = inner.hparams.swa_window as usize;
        let swa_ring_cap = (inner.hparams.swa_window * 2).min(inner.hparams.max_ctx) as usize;
        let ring_slack = swa_ring_cap.saturating_sub(swa_window);
        let common = ids.iter().zip(&wh.cached_tokens).take_while(|(a, b)| a == b).count();
        let reuse = if wh.cached_tokens.len() <= swa_window
            || wh.cached_tokens.len().saturating_sub(common) <= ring_slack
        {
            common.min(ids.len().saturating_sub(1))
        } else {
            0
        };
        let cached_in = reuse as u64;
        wh.cached_tokens.truncate(reuse);

        let mut pos = reuse;
        while pos < ids.len() {
            if tx.is_closed() {
                inner.telemetry.mark_slot_idle(0, pos as u64, None);
                return Ok(());
            }
            let end = (pos + PREFILL_CHUNK).min(ids.len());
            let is_last_chunk = end == ids.len();
            forward_rows(inner, kv_caches, wh, &ids[pos..end], pos as u32, is_last_chunk)?;
            wh.cached_tokens.extend_from_slice(&ids[pos..end]);
            pos = end;
        }
        let prefill_ms = prefill_t0.elapsed().as_millis() as u64;

        // 2. Decode loop
        let decode_started = Instant::now();
        let temperature = req.sampling.temperature.unwrap_or(1.0);
        let top_p = req.sampling.top_p.unwrap_or(0.95);
        let top_k = req.sampling.top_k.unwrap_or(64) as usize;
        let mut rng: u64 = 0x9e3779b97f4a7c15 ^ (req_started.elapsed().as_nanos() as u64);
        let mut parser = if prompt.ends_with("<|channel>thought\n") {
            NativeOutputParser::new_in_think()
        } else {
            NativeOutputParser::new()
        };
        let mut utf8_buf: Vec<u8> = Vec::new();
        let mut accumulated = String::new();
        let mut output_count = 0u64;
        let mut stop_reason = StopReason::MaxTokens;
        let lg = &inner.gpus[inner.last_gpu];
        let vocab = inner.vocab_model.vocab();

        for step in 0..max_new {
            let next_id = sample_from_topk(
                lg.sc.top_v_pin.as_slice(),
                lg.sc.top_i_pin.as_slice(),
                temperature,
                top_p,
                top_k,
                &mut rng,
            );
            let tok = LlamaToken(next_id as i32);
            if vocab.is_eog(tok) {
                stop_reason = StopReason::EndTurn;
                break;
            }
            let cur_pos = (ids.len() + step) as u32;
            output_count += 1;

            let piece = vocab.token_to_piece(tok, true, None);
            utf8_buf.extend_from_slice(&piece);
            let valid_len = match std::str::from_utf8(&utf8_buf) {
                Ok(_) => utf8_buf.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid_len > 0 {
                let text = String::from_utf8_lossy(&utf8_buf[..valid_len]).into_owned();
                utf8_buf.drain(..valid_len);
                accumulated.push_str(&text);
                if accumulated.ends_with("<turn|>")
                    || (parser.had_tool_calls() && accumulated.ends_with("<|tool_response>"))
                    || req.sampling.stop.iter().any(|s| !s.is_empty() && accumulated.ends_with(s))
                {
                    stop_reason = if parser.had_tool_calls() {
                        StopReason::ToolUse
                    } else {
                        StopReason::StopSequence
                    };
                    break;
                }
                for ev in parser.push(&text) {
                    if tx.send(Ok(ev)).is_err() {
                        inner.telemetry.mark_slot_idle(0, input_count + output_count, None);
                        return Ok(());
                    }
                }
            }

            if step + 1 >= max_new || (cur_pos as usize) + 1 >= max_ctx {
                stop_reason = StopReason::MaxTokens;
                break;
            }
            forward_rows(inner, kv_caches, wh, &[next_id], cur_pos, true)?;
            wh.cached_tokens.push(next_id);
        }

        for ev in parser.finish() {
            let _ = tx.send(Ok(ev));
        }
        if parser.had_tool_calls() {
            stop_reason = StopReason::ToolUse;
        }
        let decode_tps = if output_count > 0 {
            output_count as f64 / decode_started.elapsed().as_secs_f64().max(0.001)
        } else {
            0.0
        };
        let dur_ms = req_started.elapsed().as_millis() as u64;
        let ec = merge_cache_stats(&inner.gpus);
        inner.telemetry.update_expert_cache(ec.clone());
        info!(
            model = %inner.model_id,
            in_tok = input_count,
            cached_tok = cached_in,
            out_tok = output_count,
            prefill_ms,
            decode_tps = format!("{decode_tps:.1}"),
            exp_cached = format!("{}/{}", ec.cached_experts, ec.capacity_experts),
            gpus = inner.gpus.len(),
            "Gemma-4 NVMe-MoE (CUDA) request selesai"
        );
        inner.telemetry.record_request(make_request_record(
            req.request_id.clone(),
            "done",
            0,
            lane_str,
            req.model.clone(),
            input_count,
            cached_in,
            output_count,
            prefill_ms,
            decode_tps,
            dur_ms,
            stop_reason.as_openai_str(),
        ));
        inner.telemetry.mark_slot_idle(0, input_count + output_count, Some(&req.prefix_hash));
        let _ = tx.send(Ok(CanonicalStreamEvent::Usage(UsageStats {
            input_tokens: input_count,
            output_tokens: output_count,
            cached_input_tokens: cached_in,
        })));
        let _ = tx.send(Ok(CanonicalStreamEvent::Done { stop_reason }));
        Ok(())
    }

    fn worker_loop(
        inner: Arc<Gemma4EngineInner>,
        rx: std::sync::mpsc::Receiver<GenJob>,
        kv_caches: Vec<LayerKvCache>,
    ) {
        let fg = &inner.gpus[inner.first_gpu];
        let mut wh = match (fg.dev.alloc_pinned::<u32>(PREFILL_CHUNK), fg.dev.alloc_pinned::<u32>(1)) {
            (Ok(tok_pin), Ok(pos_pin)) => WorkerHost {
                tok_pin,
                pos_pin,
                cached_tokens: Vec::new(),
            },
            (Err(e), _) | (_, Err(e)) => {
                warn!("Gemma-4 NVMe-MoE (CUDA): gagal alokasi pinned host: {e:#}");
                return;
            }
        };
        while let Ok(job) = rx.recv() {
            if let Err(err) = execute_request(&inner, &kv_caches, &mut wh, job.req, job.tx.clone()) {
                warn!("Gemma-4 NVMe-MoE (CUDA) error: {err:#}");
                let _ = job.tx.send(Err(err));
            }
        }
    }

    impl InferenceBackend for Gemma4CudaBackend {
        fn kind_name(&self) -> &'static str {
            "nvme-moe-cuda"
        }

        fn default_model(&self) -> &str {
            &self.inner.model_id
        }

        fn reports_native_telemetry(&self) -> bool {
            true
        }

        fn chat_complete(
            &self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<CanonicalResponse>> + Send + '_>> {
            Box::pin(async move {
                let mut stream = self.chat_stream(req.clone()).await?;
                use futures::StreamExt;
                let mut text = String::new();
                let mut thinking = String::new();
                let mut usage = UsageStats::default();
                let mut stop_reason = StopReason::EndTurn;
                let mut id = req.request_id.clone();
                let mut model = req.model.clone();
                let mut pending_tools: Vec<(String, String, String)> = Vec::new();
                while let Some(ev) = stream.next().await {
                    match ev? {
                        CanonicalStreamEvent::Start { id: sid, model: sm } => {
                            id = sid;
                            model = sm;
                        }
                        CanonicalStreamEvent::ThinkingDelta(d) => thinking.push_str(&d),
                        CanonicalStreamEvent::TextDelta(d) => text.push_str(&d),
                        CanonicalStreamEvent::ToolCallStart { index, id: tid, name } => {
                            while pending_tools.len() <= index {
                                pending_tools.push((String::new(), String::new(), String::new()));
                            }
                            pending_tools[index].0 = tid;
                            pending_tools[index].1 = name;
                        }
                        CanonicalStreamEvent::ToolCallDelta { index, arguments_delta } => {
                            if let Some(entry) = pending_tools.get_mut(index) {
                                entry.2.push_str(&arguments_delta);
                            }
                        }
                        CanonicalStreamEvent::Usage(u) => usage = u,
                        CanonicalStreamEvent::Done { stop_reason: sr } => stop_reason = sr,
                    }
                }
                let tool_calls: Vec<CanonicalToolCall> = pending_tools
                    .into_iter()
                    .filter(|(_, name, _)| !name.is_empty())
                    .map(|(tid, name, args)| CanonicalToolCall {
                        id: tid,
                        name,
                        arguments: serde_json::from_str(&args)
                            .unwrap_or_else(|_| serde_json::json!({ "raw": args })),
                    })
                    .collect();
                Ok(CanonicalResponse {
                    id,
                    model,
                    text,
                    thinking: if thinking.is_empty() { None } else { Some(thinking) },
                    tool_calls,
                    stop_reason,
                    usage,
                })
            })
        }

        fn chat_stream(
            &self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn std::future::Future<Output = Result<EventStream>> + Send + '_>> {
            let sender = self.worker_tx.clone();
            Box::pin(async move {
                let (tx, mut rx) = mpsc::unbounded_channel();
                sender
                    .send(GenJob { req, tx })
                    .map_err(|_| anyhow!("worker gemma4-cuda berhenti"))?;
                let stream = async_stream::stream! {
                    while let Some(item) = rx.recv().await {
                        yield item;
                    }
                };
                Ok(Box::pin(stream) as EventStream)
            })
        }

        fn health(
            &self,
        ) -> Pin<Box<dyn std::future::Future<Output = BackendHealth> + Send + '_>> {
            let inner = self.inner.clone();
            Box::pin(async move {
                BackendHealth {
                    ready: true,
                    kind: "nvme-moe-cuda".to_string(),
                    upstream_url: format!("nvme-direct://{}", inner.model_path),
                    model: inner.model_id.clone(),
                    detail: Some(format!(
                        "Gemma-4 NVMe-MoE CUDA ({} GPU, {} layers, ctx {})",
                        inner.gpus.len(),
                        inner.layers.len(),
                        inner.hparams.max_ctx
                    )),
                }
            })
        }
    }
}

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
pub use imp::Gemma4CudaBackend;
