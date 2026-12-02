#[cfg(all(target_os = "macos", feature = "native"))]
mod imp {
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::token::LlamaToken;
    use metal::Buffer;
    use tokio::sync::mpsc;
    use tracing::{info, warn};

    use crate::backend::nvme_moe::cache::{ExpertKey, NvmeExpertCache, SlotTensorOffsets};
    use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex, GgufTensorInfo, MoeModelPlan};
    use crate::backend::nvme_moe::metal::MetalMoeDevice;
    use crate::backend::parser::{format_gemma4_tools_block, NativeOutputParser};
    use crate::backend::{BackendHealth, EventStream, InferenceBackend};
    use crate::config::BackendConfig;
    use crate::ir::{
        CanonicalRequest, CanonicalResponse, CanonicalStreamEvent, CanonicalToolCall, ContentPart,
        PriorityLane, Role, StopReason, UsageStats,
    };
    use crate::telemetry::{make_request_record, TelemetryStore};

    const RESIDENT_ALIGN: usize = 256;

    fn align_up(n: usize, a: usize) -> usize {
        n.div_ceil(a) * a
    }

    #[derive(Clone, Copy)]
    struct TensorRef {
        offset: u64,
        rows: u32,
        cols: u32,
        ggml_type: GgmlType,
    }

    struct Gemma4LayerResident {
        layer_idx: usize,
        is_swa: bool,
        head_dim: u32,
        n_head_kv: u32,
        rope_base: f32,
        buf: Buffer,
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
        down_exps_scale: Vec<f32>,
    }

    struct LayerKvCache {
        k_buf: Buffer,
        v_buf: Buffer,
        max_seq: u32,
        is_ring: bool,
    }

    struct Gemma4Scratch {
        x: Buffer,
        norm: Buffer,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        attn_tmp: Buffer,
        o: Buffer,
        o_norm: Buffer,
        attn_out: Buffer,
        mlp_in: Buffer,
        mlp_gate: Buffer,
        mlp_up: Buffer,
        mlp_mid: Buffer,
        mlp_down: Buffer,
        mlp_out: Buffer,
        router_in: Buffer,
        router_logits: Buffer,
        moe_in: Buffer,
        moe_raw: Buffer,
        moe_out: Buffer,
        ffn_sum: Buffer,
        ffn_post: Buffer,
        final_norm: Buffer,
        logits: Buffer,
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
        plan: Arc<MoeModelPlan>,
        expert_cache: Arc<NvmeExpertCache>,
        metal: MetalMoeDevice,
        tok_embd_buf: Buffer,
        tok_embd_type: GgmlType,
        output_norm_buf: Buffer,
        rope_freqs_buf: Option<Buffer>,
        layers: Vec<Gemma4LayerResident>,
        telemetry: Arc<TelemetryStore>,
    }

    unsafe impl Send for Gemma4EngineInner {}
    unsafe impl Sync for Gemma4EngineInner {}

    struct GenJob {
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    }

    pub struct Gemma4NvmeBackend {
        inner: Arc<Gemma4EngineInner>,
        worker_tx: std::sync::mpsc::Sender<GenJob>,
    }

    impl Gemma4NvmeBackend {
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
                bail!(
                    "Backend 'nvme-moe' saat ini baru mendukung arsitektur 'gemma4' (ditemukan '{}').",
                    plan.arch
                );
            }
            if plan.layers.is_empty() {
                bail!("Model '{}' bukan model MoE (tidak ada tensor *_exps.weight).", plan.model_name);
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
            let max_ctx = cfg.max_model_len.clamp(512, 32_768);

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

            info!(
                model = %plan.model_name,
                layers = n_layer,
                experts = plan.expert_count,
                top_k = plan.expert_used_count,
                resident_gb = format!("{:.2}", plan.resident_bytes as f64 / 1_073_741_824.0),
                nvme_gb = format!("{:.2}", plan.streamable_expert_bytes as f64 / 1_073_741_824.0),
                vram_cache_mb,
                max_ctx,
                "Memuat Gemma-4 NVMe-MoE engine (Direct GGUF + Zero-Copy Apple Metal)"
            );

            // 1. Load vocab-only LlamaModel for bit-exact Gemma-4 tokenizer & chat template (~15 MB RAM)
            let mut llama_backend = LlamaBackend::init().context("gagal init LlamaBackend vocab")?;
            if std::env::var("CMOD_INFERENCE_LLAMA_LOGS").is_err() {
                llama_backend.void_logs();
            }
            let vocab_params = LlamaModelParams::default()
                .with_vocab_only(true)
                .with_n_gpu_layers(0);
            let vocab_model = LlamaModel::load_from_file(&llama_backend, path, &vocab_params)
                .context("gagal memuat vocab/chat_template GGUF")?;

            // 2. Initialize Direct I/O NVMe Expert Cache + Zero-Copy Apple Metal Device
            let expert_cache = Arc::new(NvmeExpertCache::new(
                plan.clone(),
                vram_cache_mb,
                true,
                6,
            )?);
            let regions = expert_cache.slot_raw_regions();
            let metal = MetalMoeDevice::new_with_zero_copy_slots(
                &regions,
                n_embd as usize,
                plan.expert_ffn_length.max(plan.shared_ffn_length).max(256),
            )?;

            // 3. Load Resident Weights (~2.40 GB) into Apple Metal StorageModeShared buffers
            let shard_files: Vec<File> = plan
                .shard_paths
                .iter()
                .map(|p| File::open(p).with_context(|| format!("gagal membuka shard {}", p.display())))
                .collect::<Result<Vec<_>>>()?;
            let read_tensor_to_buf = |info: &GgufTensorInfo| -> Result<Buffer> {
                let buf = metal.alloc_shared_bytes(info.byte_len as usize);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(buf.contents() as *mut u8, info.byte_len as usize)
                };
                shard_files[info.shard_idx as usize]
                    .read_exact_at(dst, info.abs_offset)
                    .with_context(|| format!("gagal membaca resident tensor {}", info.name))?;
                Ok(buf)
            };

            if tok_embd_info.ggml_type != GgmlType::Q8_0 {
                bail!(
                    "token_embd.weight bertipe {:?}; saat ini engine gemma4 NVMe-MoE membutuhkan Q8_0 (mis. UD-IQ4_NL)",
                    tok_embd_info.ggml_type
                );
            }
            let tok_embd_buf = read_tensor_to_buf(tok_embd_info)?;
            let output_norm_info = plan
                .tensors
                .get("output_norm.weight")
                .ok_or_else(|| anyhow!("output_norm.weight tidak ditemukan"))?;
            let output_norm_buf = read_tensor_to_buf(output_norm_info)?;
            let rope_freqs_buf = match plan.tensors.get("rope_freqs.weight") {
                Some(rf) => Some(read_tensor_to_buf(rf)?),
                None => None,
            };

            let mut layers = Vec::with_capacity(n_layer);
            for l in 0..n_layer {
                let is_swa = *swa_pattern.get(l).unwrap_or(&true);
                let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
                let rope_base = if is_swa { rope_base_swa } else { rope_base_full };

                let req_t = |suffix: &str| -> Result<&GgufTensorInfo> {
                    let name = format!("blk.{l}.{suffix}");
                    plan.tensors
                        .get(&name)
                        .ok_or_else(|| anyhow!("Tensor resident tidak ditemukan: {name}"))
                };
                let opt_t = |suffix: &str| -> Option<&GgufTensorInfo> {
                    plan.tensors.get(&format!("blk.{l}.{suffix}"))
                };

                let t_attn_norm = req_t("attn_norm.weight")?;
                let t_wq = req_t("attn_q.weight")?;
                let t_wk = req_t("attn_k.weight")?;
                let n_head_kv_from_tensor = (t_wk.dims.get(1).copied().unwrap_or(0) as u32)
                    .checked_div(head_dim)
                    .unwrap_or(0);
                let n_head_kv = if n_head_kv_from_tensor > 0 {
                    n_head_kv_from_tensor
                } else {
                    *head_kv_arr.get(l).unwrap_or(&8)
                };
                let t_wv = opt_t("attn_v.weight");
                let t_wo = req_t("attn_output.weight")?;
                let t_q_norm = req_t("attn_q_norm.weight")?;
                let t_k_norm = req_t("attn_k_norm.weight")?;
                let t_post_attn = req_t("post_attention_norm.weight")?;
                let t_ffn_norm = req_t("ffn_norm.weight")?;
                let t_ffn_gate = req_t("ffn_gate.weight")?;
                let t_ffn_up = req_t("ffn_up.weight")?;
                let t_ffn_down = req_t("ffn_down.weight")?;
                let t_post_ffw_1 = req_t("post_ffw_norm_1.weight")?;
                let t_pre_ffw_2 = req_t("pre_ffw_norm_2.weight")?;
                let t_post_ffw_2 = req_t("post_ffw_norm_2.weight")?;
                let t_post_ffw = req_t("post_ffw_norm.weight")?;
                let t_r_scale = req_t("ffn_gate_inp.scale")?;
                let t_r_weight = req_t("ffn_gate_inp.weight")?;
                let t_out_scale = req_t("layer_output_scale.weight")?;
                let t_down_scale = req_t("ffn_down_exps.scale")?;

                // Pack all resident tensors of layer `l` into ONE Metal buffer!
                let mut packed_list: Vec<&GgufTensorInfo> = vec![
                    t_attn_norm,
                    t_wq,
                    t_wk,
                    t_wo,
                    t_q_norm,
                    t_k_norm,
                    t_post_attn,
                    t_ffn_norm,
                    t_ffn_gate,
                    t_ffn_up,
                    t_ffn_down,
                    t_post_ffw_1,
                    t_pre_ffw_2,
                    t_post_ffw_2,
                    t_post_ffw,
                    t_r_scale,
                    t_r_weight,
                    t_out_scale,
                ];
                if let Some(wv) = t_wv {
                    packed_list.push(wv);
                }

                let mut total_packed = 0usize;
                let mut offsets = Vec::with_capacity(packed_list.len());
                for info in &packed_list {
                    offsets.push(total_packed);
                    total_packed = align_up(total_packed + info.byte_len as usize, RESIDENT_ALIGN);
                }

                let layer_buf = metal.alloc_shared_bytes(total_packed);
                let base_slice = unsafe {
                    std::slice::from_raw_parts_mut(layer_buf.contents() as *mut u8, total_packed)
                };
                for (info, &off) in packed_list.iter().zip(offsets.iter()) {
                    shard_files[info.shard_idx as usize].read_exact_at(
                        &mut base_slice[off..off + info.byte_len as usize],
                        info.abs_offset,
                    )?;
                }

                let make_ref = |idx_i: usize| -> TensorRef {
                    let info = packed_list[idx_i];
                    let cols = info.dims.first().copied().unwrap_or(1) as u32;
                    let rows = info.dims.get(1).copied().unwrap_or(1) as u32;
                    TensorRef {
                        offset: offsets[idx_i] as u64,
                        rows,
                        cols,
                        ggml_type: info.ggml_type,
                    }
                };

                // Load 128 f32 down_exps.scale values to CPU for router weight fusion
                let mut down_scale_bytes = vec![0u8; t_down_scale.byte_len as usize];
                shard_files[t_down_scale.shard_idx as usize]
                    .read_exact_at(&mut down_scale_bytes, t_down_scale.abs_offset)?;
                let down_exps_scale: Vec<f32> = down_scale_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                layers.push(Gemma4LayerResident {
                    layer_idx: l,
                    is_swa,
                    head_dim,
                    n_head_kv,
                    rope_base,
                    buf: layer_buf,
                    attn_norm: make_ref(0),
                    wq: make_ref(1),
                    wk: make_ref(2),
                    wv: t_wv.map(|_| make_ref(18)),
                    wo: make_ref(3),
                    attn_q_norm: make_ref(4),
                    attn_k_norm: make_ref(5),
                    post_attn_norm: make_ref(6),
                    ffn_norm: make_ref(7),
                    ffn_gate: make_ref(8),
                    ffn_up: make_ref(9),
                    ffn_down: make_ref(10),
                    post_ffw_norm_1: make_ref(11),
                    pre_ffw_norm_2: make_ref(12),
                    post_ffw_norm_2: make_ref(13),
                    post_ffw_norm: make_ref(14),
                    router_scale: make_ref(15),
                    router_weight: make_ref(16),
                    layer_out_scale: make_ref(17),
                    down_exps_scale,
                });
            }

            telemetry.update_expert_cache(expert_cache.stats());

            info!(
                gpu = metal.device_name(),
                vram_slots = expert_cache.capacity(),
                direct_io = expert_cache.direct_io_enabled(),
                load_ms = t0.elapsed().as_millis(),
                "Gemma-4 NVMe-MoE engine siap melayani request!"
            );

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
                plan,
                expert_cache,
                metal,
                tok_embd_buf,
                tok_embd_type,
                output_norm_buf,
                rope_freqs_buf,
                layers,
                telemetry,
            });

            let (worker_tx, worker_rx) = std::sync::mpsc::channel::<GenJob>();
            let w_inner = inner.clone();
            std::thread::Builder::new()
                .name("cmod-nvme-moe-worker".to_string())
                .spawn(move || worker_loop(w_inner, worker_rx))
                .context("gagal membuat thread worker nvme-moe")?;

            Ok(Self { inner, worker_tx })
        }
    }

    fn alloc_kv_caches(inner: &Gemma4EngineInner) -> Vec<LayerKvCache> {
        let mut caches = Vec::with_capacity(inner.layers.len());
        for l in &inner.layers {
            let (max_seq, is_ring) = if l.is_swa {
                (inner.hparams.swa_window, true)
            } else {
                (inner.hparams.max_ctx, false)
            };
            let elems = (l.n_head_kv as usize) * (max_seq as usize) * (l.head_dim as usize);
            caches.push(LayerKvCache {
                k_buf: inner.metal.alloc_shared_f16(elems),
                v_buf: inner.metal.alloc_shared_f16(elems),
                max_seq,
                is_ring,
            });
        }
        caches
    }

    fn alloc_scratch(inner: &Gemma4EngineInner) -> Gemma4Scratch {
        let m = &inner.metal;
        let embd = inner.hparams.n_embd as usize;
        let max_q = (inner.hparams.n_head as usize) * 512;
        let max_kv = 8 * 512;
        let ff_shared = inner.hparams.n_ff_shared as usize;
        Gemma4Scratch {
            x: m.alloc_shared_f32(embd),
            norm: m.alloc_shared_f32(embd),
            q: m.alloc_shared_f32(max_q),
            k: m.alloc_shared_f32(max_kv),
            v: m.alloc_shared_f32(max_kv),
            attn_tmp: m.alloc_shared_f32(max_q),
            o: m.alloc_shared_f32(embd),
            o_norm: m.alloc_shared_f32(embd),
            attn_out: m.alloc_shared_f32(embd),
            mlp_in: m.alloc_shared_f32(embd),
            mlp_gate: m.alloc_shared_f32(ff_shared),
            mlp_up: m.alloc_shared_f32(ff_shared),
            mlp_mid: m.alloc_shared_f32(ff_shared),
            mlp_down: m.alloc_shared_f32(embd),
            mlp_out: m.alloc_shared_f32(embd),
            router_in: m.alloc_shared_f32(embd),
            router_logits: m.alloc_shared_f32(inner.hparams.n_expert),
            moe_in: m.alloc_shared_f32(embd),
            moe_raw: m.alloc_shared_f32(embd),
            moe_out: m.alloc_shared_f32(embd),
            ffn_sum: m.alloc_shared_f32(embd),
            ffn_post: m.alloc_shared_f32(embd),
            final_norm: m.alloc_shared_f32(embd),
            logits: m.alloc_shared_f32(inner.hparams.n_vocab as usize),
        }
    }

    fn worker_loop(inner: Arc<Gemma4EngineInner>, rx: std::sync::mpsc::Receiver<GenJob>) {
        let mut kv_caches = alloc_kv_caches(&inner);
        let scratch = alloc_scratch(&inner);

        while let Ok(job) = rx.recv() {
            let err_tx = job.tx.clone();
            let req_id = job.req.request_id.clone();
            let req_model = job.req.model.clone();
            let lane_str = match job.req.priority {
                PriorityLane::Interactive => "interactive",
                PriorityLane::Batch => "batch",
            };
            let t0 = Instant::now();
            if let Err(err) = execute_request(&inner, &mut kv_caches, &scratch, job.req, job.tx) {
                warn!("Gemma-4 NVMe-MoE error: {err:#}");
                inner.telemetry.record_request(make_request_record(
                    req_id,
                    "error",
                    0,
                    lane_str,
                    req_model,
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    t0.elapsed().as_millis() as u64,
                    "error",
                ));
                inner.telemetry.mark_slot_idle(0, 0, None);
                let _ = err_tx.send(Err(err));
            }
        }
    }

    const PREFILL_CHUNK: usize = 128;

    #[derive(Clone, Copy)]
    struct TokenIo<'a> {
        x: &'a Buffer,
        attn_out: &'a Buffer,
        mlp_out: &'a Buffer,
        moe_in: &'a Buffer,
        router_logits: &'a Buffer,
    }

    impl<'a> TokenIo<'a> {
        fn from_scratch(sc: &'a Gemma4Scratch) -> Self {
            Self {
                x: &sc.x,
                attn_out: &sc.attn_out,
                mlp_out: &sc.mlp_out,
                moe_in: &sc.moe_in,
                router_logits: &sc.router_logits,
            }
        }
    }

    struct PrefillBatchScratch {
        x: Vec<Buffer>,
        attn_out: Vec<Buffer>,
        mlp_out: Vec<Buffer>,
        moe_in: Vec<Buffer>,
        router_logits: Vec<Buffer>,
    }

    impl PrefillBatchScratch {
        fn new(inner: &Gemma4EngineInner, len: usize) -> Self {
            let m = &inner.metal;
            let embd = inner.hparams.n_embd as usize;
            let n_expert = inner.hparams.n_expert;
            let mut x = Vec::with_capacity(len);
            let mut attn_out = Vec::with_capacity(len);
            let mut mlp_out = Vec::with_capacity(len);
            let mut moe_in = Vec::with_capacity(len);
            let mut router_logits = Vec::with_capacity(len);
            for _ in 0..len {
                x.push(m.alloc_shared_f32(embd));
                attn_out.push(m.alloc_shared_f32(embd));
                mlp_out.push(m.alloc_shared_f32(embd));
                moe_in.push(m.alloc_shared_f32(embd));
                router_logits.push(m.alloc_shared_f32(n_expert));
            }
            Self {
                x,
                attn_out,
                mlp_out,
                moe_in,
                router_logits,
            }
        }

        fn io(&self, idx: usize) -> TokenIo<'_> {
            TokenIo {
                x: &self.x[idx],
                attn_out: &self.attn_out[idx],
                mlp_out: &self.mlp_out[idx],
                moe_in: &self.moe_in[idx],
                router_logits: &self.router_logits[idx],
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_pre_moe(
        inner: &Gemma4EngineInner,
        enc: &metal::ComputeCommandEncoderRef,
        layer: &Gemma4LayerResident,
        kv: &LayerKvCache,
        sc: &Gemma4Scratch,
        io: &TokenIo<'_>,
        pos: u32,
    ) -> Result<()> {
        let m = &inner.metal;
        let embd = inner.hparams.n_embd;
        let eps = inner.hparams.rms_eps;
        let n_head = inner.hparams.n_head;
        let n_head_kv = layer.n_head_kv;
        let head_dim = layer.head_dim;

        // 1. Attention RMSNorm
        m.encode_rmsnorm(
            enc,
            io.x,
            Some((&layer.buf, layer.attn_norm.offset)),
            &sc.norm,
            embd,
            eps,
            1.0,
        );

        // 2. Q projection + per-head Q-Norm + NEOX RoPE
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.wq.offset,
            layer.wq.ggml_type,
            layer.wq.rows,
            layer.wq.cols,
            &sc.norm,
            &sc.q,
        )?;
        let freq_ref = if !layer.is_swa {
            inner.rope_freqs_buf.as_ref().map(|b| (b, 0u64))
        } else {
            None
        };
        m.encode_head_norm_rope(
            enc,
            &sc.q,
            Some((&layer.buf, layer.attn_q_norm.offset)),
            freq_ref,
            n_head,
            head_dim,
            pos,
            layer.rope_base,
            eps,
            true,
        );

        // 3. K & V projections (full-attention layers share K=V before K-norm/RoPE!)
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.wk.offset,
            layer.wk.ggml_type,
            layer.wk.rows,
            layer.wk.cols,
            &sc.norm,
            &sc.k,
        )?;
        if let Some(wv) = layer.wv {
            m.encode_matvec(
                enc,
                &layer.buf,
                wv.offset,
                wv.ggml_type,
                wv.rows,
                wv.cols,
                &sc.norm,
                &sc.v,
            )?;
        } else {
            // V = raw K before K-norm and RoPE
            let kv_len = n_head_kv * head_dim;
            m.encode_zero(enc, &sc.v, kv_len);
            m.encode_weighted_accum(enc, &sc.v, &sc.k, kv_len, 1.0);
        }

        // 4. Per-head K-Norm + RoPE; Per-head V-Norm (no weight, no RoPE)
        m.encode_head_norm_rope(
            enc,
            &sc.k,
            Some((&layer.buf, layer.attn_k_norm.offset)),
            freq_ref,
            n_head_kv,
            head_dim,
            pos,
            layer.rope_base,
            eps,
            true,
        );
        m.encode_head_norm_rope(
            enc,
            &sc.v,
            None,
            None,
            n_head_kv,
            head_dim,
            pos,
            layer.rope_base,
            eps,
            false,
        );

        // 5. Store K, V in f16 KV-Cache
        let slot_pos = if kv.is_ring { pos % kv.max_seq } else { pos };
        m.encode_kv_store_f16(
            enc,
            &sc.k,
            &sc.v,
            &kv.k_buf,
            &kv.v_buf,
            n_head_kv,
            head_dim,
            kv.max_seq,
            slot_pos,
        );

        // 6. Online-Softmax GQA Attention (Gemma-4 uses attn_scale = 1.0)
        let (start_pos, seq_len) = if kv.is_ring {
            let total = pos + 1;
            let len = total.min(kv.max_seq);
            (total - len, len)
        } else {
            (0, pos + 1)
        };
        m.encode_gqa_attention_f16(
            enc,
            &sc.q,
            &kv.k_buf,
            &kv.v_buf,
            &sc.attn_tmp,
            n_head,
            n_head_kv,
            head_dim,
            kv.max_seq,
            start_pos,
            seq_len,
            kv.is_ring,
            kv.max_seq,
            1.0,
        );

        // 7. Output projection + post_attention_norm + residual
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.wo.offset,
            layer.wo.ggml_type,
            layer.wo.rows,
            layer.wo.cols,
            &sc.attn_tmp,
            &sc.o,
        )?;
        m.encode_rmsnorm(
            enc,
            &sc.o,
            Some((&layer.buf, layer.post_attn_norm.offset)),
            &sc.o_norm,
            embd,
            eps,
            1.0,
        );
        m.encode_add(enc, io.x, &sc.o_norm, io.attn_out, embd);

        // 8. Resident Shared Dense MLP branch
        m.encode_rmsnorm(
            enc,
            io.attn_out,
            Some((&layer.buf, layer.ffn_norm.offset)),
            &sc.mlp_in,
            embd,
            eps,
            1.0,
        );
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.ffn_gate.offset,
            layer.ffn_gate.ggml_type,
            layer.ffn_gate.rows,
            layer.ffn_gate.cols,
            &sc.mlp_in,
            &sc.mlp_gate,
        )?;
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.ffn_up.offset,
            layer.ffn_up.ggml_type,
            layer.ffn_up.rows,
            layer.ffn_up.cols,
            &sc.mlp_in,
            &sc.mlp_up,
        )?;
        m.encode_geglu_separate(
            enc,
            &sc.mlp_gate,
            &sc.mlp_up,
            &sc.mlp_mid,
            inner.hparams.n_ff_shared,
        );
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.ffn_down.offset,
            layer.ffn_down.ggml_type,
            layer.ffn_down.rows,
            layer.ffn_down.cols,
            &sc.mlp_mid,
            &sc.mlp_down,
        )?;
        m.encode_rmsnorm(
            enc,
            &sc.mlp_down,
            Some((&layer.buf, layer.post_ffw_norm_1.offset)),
            io.mlp_out,
            embd,
            eps,
            1.0,
        );

        // 9. MoE Router logits (operates on rms_norm_no_weight(attn_out) * (1/sqrt(n_embd)) * ffn_gate_inp.scale)
        let inv_sqrt_embd = 1.0 / (embd as f32).sqrt();
        m.encode_rmsnorm(
            enc,
            io.attn_out,
            Some((&layer.buf, layer.router_scale.offset)),
            &sc.router_in,
            embd,
            eps,
            inv_sqrt_embd,
        );
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.router_weight.offset,
            layer.router_weight.ggml_type,
            layer.router_weight.rows,
            layer.router_weight.cols,
            &sc.router_in,
            io.router_logits,
        )?;

        // 10. MoE Expert Pre-Norm
        m.encode_rmsnorm(
            enc,
            io.attn_out,
            Some((&layer.buf, layer.pre_ffw_norm_2.offset)),
            io.moe_in,
            embd,
            eps,
            1.0,
        );
        Ok(())
    }

    fn encode_layer_post_moe(
        inner: &Gemma4EngineInner,
        enc: &metal::ComputeCommandEncoderRef,
        layer: &Gemma4LayerResident,
        sc: &Gemma4Scratch,
        io: &TokenIo<'_>,
        experts: &[(usize, SlotTensorOffsets, f32)],
    ) -> Result<()> {
        let m = &inner.metal;
        let embd = inner.hparams.n_embd;
        let eps = inner.hparams.rms_eps;

        // 1. Zero-Copy NVMe Expert FFN (all top-8 experts in one encoder!)
        m.encode_moe_experts_fused(enc, io.moe_in, experts, &sc.moe_raw, embd)?;

        // 2. Post-MoE norm + combine with Shared MLP + post_ffw_norm + residual * layer_output_scale
        m.encode_rmsnorm(
            enc,
            &sc.moe_raw,
            Some((&layer.buf, layer.post_ffw_norm_2.offset)),
            &sc.moe_out,
            embd,
            eps,
            1.0,
        );
        m.encode_add(enc, io.mlp_out, &sc.moe_out, &sc.ffn_sum, embd);
        m.encode_rmsnorm(
            enc,
            &sc.ffn_sum,
            Some((&layer.buf, layer.post_ffw_norm.offset)),
            &sc.ffn_post,
            embd,
            eps,
            1.0,
        );
        m.encode_add_scale_ptr(
            enc,
            io.attn_out,
            &sc.ffn_post,
            &layer.buf,
            layer.layer_out_scale.offset,
            io.x,
            embd,
        );
        Ok(())
    }

    /// Runs a full 30-layer forward pass for token `tok_id` at position `pos`, pipelining
    /// Layer `L` post-MoE with Layer `L+1` pre-MoE so there is only ONE GPU sync per layer!
    fn forward_token(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        sc: &Gemma4Scratch,
        tok_id: u32,
        pos: u32,
        compute_logits: bool,
    ) -> Result<()> {
        let m = &inner.metal;
        let embd = inner.hparams.n_embd;
        let n_layer = inner.layers.len();
        let top_k = inner.hparams.n_expert_used;
        let n_expert = inner.hparams.n_expert;
        let io = TokenIo::from_scratch(sc);

        // Kick off: Embed token + Layer 0 pre-MoE (Attention + Shared MLP + Router)
        {
            let cmd = m.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            m.encode_embed_q8_0(
                enc,
                &inner.tok_embd_buf,
                io.x,
                tok_id,
                embd,
                (embd as f32).sqrt(),
            );
            encode_layer_pre_moe(inner, enc, &inner.layers[0], &kv_caches[0], sc, &io, pos)?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }

        for l in 0..n_layer {
            let layer = &inner.layers[l];

            // Read 128 router logits from shared memory -> Softmax -> Top-8 -> normalize -> apply down_exps_scale
            let logits_slice = unsafe {
                std::slice::from_raw_parts(io.router_logits.contents() as *const f32, n_expert)
            };
            let selected = select_topk_gemma4(logits_slice, top_k, &layer.down_exps_scale);
            let keys: Vec<ExpertKey> = selected
                .iter()
                .map(|&(e, _)| ExpertKey {
                    layer: layer.layer_idx as u16,
                    expert: e as u16,
                })
                .collect();

            // Fetch experts via Direct I/O F_NOCACHE + Zero-Copy VRAM LRU Cache
            let resolved = inner.expert_cache.fetch_experts_batch(&keys)?;
            let mut dispatch: Vec<(usize, SlotTensorOffsets, f32)> =
                Vec::with_capacity(resolved.len());
            for r in &resolved {
                let weight = selected
                    .iter()
                    .find(|&&(e, _)| e == r.key.expert as usize)
                    .map(|&(_, w)| w)
                    .unwrap_or(0.0);
                dispatch.push((r.slot_idx, r.offsets, weight));
            }

            // Fuse Layer `l` post-MoE + Layer `l+1` pre-MoE (or final LM Head) into ONE CommandBuffer!
            let cmd = m.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            encode_layer_post_moe(inner, enc, layer, sc, &io, &dispatch)?;

            if l + 1 < n_layer {
                encode_layer_pre_moe(
                    inner,
                    enc,
                    &inner.layers[l + 1],
                    &kv_caches[l + 1],
                    sc,
                    &io,
                    pos,
                )?;
            } else if compute_logits {
                m.encode_rmsnorm(
                    enc,
                    io.x,
                    Some((&inner.output_norm_buf, 0)),
                    &sc.final_norm,
                    embd,
                    inner.hparams.rms_eps,
                    1.0,
                );
                m.encode_matvec(
                    enc,
                    &inner.tok_embd_buf,
                    0,
                    inner.tok_embd_type,
                    inner.hparams.n_vocab,
                    embd,
                    &sc.final_norm,
                    &sc.logits,
                )?;
                if inner.hparams.final_logit_softcap > 0.0 {
                    m.encode_softcap(
                        enc,
                        &sc.logits,
                        inner.hparams.n_vocab,
                        inner.hparams.final_logit_softcap,
                    );
                }
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }

        Ok(())
    }

    /// Layer-by-layer batched prefill with cross-token expert deduplication for Gemma-4.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_chunk(
        inner: &Gemma4EngineInner,
        kv_caches: &[LayerKvCache],
        sc: &Gemma4Scratch,
        batch: &PrefillBatchScratch,
        chunk_tokens: &[u32],
        start_pos: u32,
        compute_logits: bool,
        prefill_t0: Instant,
    ) -> Result<()> {
        let b = chunk_tokens.len();
        if b == 0 {
            return Ok(());
        }
        let m = &inner.metal;
        let embd = inner.hparams.n_embd;
        let n_layer = inner.layers.len();
        let top_k = inner.hparams.n_expert_used;
        let n_expert = inner.hparams.n_expert;
        let cache_cap = inner.expert_cache.capacity();

        // 1. Embed + Layer 0 Pre-MoE for all B tokens in 1 command buffer
        {
            let cmd = m.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            let embd_scale = (embd as f32).sqrt();
            for (t, &tok_id) in chunk_tokens.iter().enumerate() {
                m.encode_embed_q8_0(enc, &inner.tok_embd_buf, &batch.x[t], tok_id, embd, embd_scale);
            }
            for t in 0..b {
                let io = batch.io(t);
                encode_layer_pre_moe(
                    inner,
                    enc,
                    &inner.layers[0],
                    &kv_caches[0],
                    sc,
                    &io,
                    start_pos + t as u32,
                )?;
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        }

        let mut selected_per_tok: Vec<Vec<(usize, f32)>> = Vec::with_capacity(b);
        let mut seen_exp = vec![false; n_expert];
        let mut unique_keys: Vec<ExpertKey> = Vec::with_capacity(n_expert);
        let mut slot_lut: Vec<Option<(usize, SlotTensorOffsets)>> = vec![None; n_expert];
        let mut dispatch: Vec<(usize, SlotTensorOffsets, f32)> = Vec::with_capacity(top_k);

        for l in 0..n_layer {
            let layer = &inner.layers[l];
            selected_per_tok.clear();
            seen_exp.fill(false);
            unique_keys.clear();

            for t in 0..b {
                let logits_slice = unsafe {
                    std::slice::from_raw_parts(
                        batch.router_logits[t].contents() as *const f32,
                        n_expert,
                    )
                };
                let sel = select_topk_gemma4(logits_slice, top_k, &layer.down_exps_scale);
                for &(e, _) in &sel {
                    if !seen_exp[e] {
                        seen_exp[e] = true;
                        unique_keys.push(ExpertKey {
                            layer: layer.layer_idx as u16,
                            expert: e as u16,
                        });
                    }
                }
                selected_per_tok.push(sel);
            }

            if unique_keys.len() <= cache_cap {
                let resolved = inner.expert_cache.fetch_experts_batch(&unique_keys)?;
                slot_lut.fill(None);
                for r in &resolved {
                    slot_lut[r.key.expert as usize] = Some((r.slot_idx, r.offsets));
                }

                let cmd = m.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for (t, sel) in selected_per_tok.iter().enumerate() {
                    dispatch.clear();
                    for &(e, w) in sel {
                        if let Some((slot_idx, offsets)) = slot_lut[e] {
                            dispatch.push((slot_idx, offsets, w));
                        }
                    }
                    let io = batch.io(t);
                    encode_layer_post_moe(inner, enc, layer, sc, &io, &dispatch)?;
                }

                if l + 1 < n_layer {
                    for t in 0..b {
                        let io = batch.io(t);
                        encode_layer_pre_moe(
                            inner,
                            enc,
                            &inner.layers[l + 1],
                            &kv_caches[l + 1],
                            sc,
                            &io,
                            start_pos + t as u32,
                        )?;
                    }
                } else if compute_logits {
                    let last_io = batch.io(b - 1);
                    m.encode_rmsnorm(
                        enc,
                        last_io.x,
                        Some((&inner.output_norm_buf, 0)),
                        &sc.final_norm,
                        embd,
                        inner.hparams.rms_eps,
                        1.0,
                    );
                    m.encode_matvec(
                        enc,
                        &inner.tok_embd_buf,
                        0,
                        inner.tok_embd_type,
                        inner.hparams.n_vocab,
                        embd,
                        &sc.final_norm,
                        &sc.logits,
                    )?;
                    if inner.hparams.final_logit_softcap > 0.0 {
                        m.encode_softcap(
                            enc,
                            &sc.logits,
                            inner.hparams.n_vocab,
                            inner.hparams.final_logit_softcap,
                        );
                    }
                }
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            } else {
                let mut sub_start = 0usize;
                while sub_start < b {
                    seen_exp.fill(false);
                    unique_keys.clear();
                    let mut sub_end = sub_start;
                    while sub_end < b {
                        let mut added = 0usize;
                        for &(e, _) in &selected_per_tok[sub_end] {
                            if !seen_exp[e] {
                                added += 1;
                            }
                        }
                        if sub_end > sub_start && unique_keys.len() + added > cache_cap {
                            break;
                        }
                        for &(e, _) in &selected_per_tok[sub_end] {
                            if !seen_exp[e] {
                                seen_exp[e] = true;
                                unique_keys.push(ExpertKey {
                                    layer: layer.layer_idx as u16,
                                    expert: e as u16,
                                });
                            }
                        }
                        sub_end += 1;
                    }

                    let resolved = inner.expert_cache.fetch_experts_batch(&unique_keys)?;
                    slot_lut.fill(None);
                    for r in &resolved {
                        slot_lut[r.key.expert as usize] = Some((r.slot_idx, r.offsets));
                    }

                    let cmd = m.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    for (t, sel) in selected_per_tok.iter().enumerate().take(sub_end).skip(sub_start) {
                        dispatch.clear();
                        for &(e, w) in sel {
                            if let Some((slot_idx, offsets)) = slot_lut[e] {
                                dispatch.push((slot_idx, offsets, w));
                            }
                        }
                        let io = batch.io(t);
                        encode_layer_post_moe(inner, enc, layer, sc, &io, &dispatch)?;
                    }
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    sub_start = sub_end;
                }

                if l + 1 < n_layer || compute_logits {
                    let cmd = m.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    if l + 1 < n_layer {
                        for t in 0..b {
                            let io = batch.io(t);
                            encode_layer_pre_moe(
                                inner,
                                enc,
                                &inner.layers[l + 1],
                                &kv_caches[l + 1],
                                sc,
                                &io,
                                start_pos + t as u32,
                            )?;
                        }
                    } else if compute_logits {
                        let last_io = batch.io(b - 1);
                        m.encode_rmsnorm(
                            enc,
                            last_io.x,
                            Some((&inner.output_norm_buf, 0)),
                            &sc.final_norm,
                            embd,
                            inner.hparams.rms_eps,
                            1.0,
                        );
                        m.encode_matvec(
                            enc,
                            &inner.tok_embd_buf,
                            0,
                            inner.tok_embd_type,
                            inner.hparams.n_vocab,
                            embd,
                            &sc.final_norm,
                            &sc.logits,
                        )?;
                        if inner.hparams.final_logit_softcap > 0.0 {
                            m.encode_softcap(
                                enc,
                                &sc.logits,
                                inner.hparams.n_vocab,
                                inner.hparams.final_logit_softcap,
                            );
                        }
                    }
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                }
            }

            let approx_done = start_pos as u64
                + ((((l + 1) * b) as u64) / (n_layer as u64)).max(1).min(b as u64);
            let secs = prefill_t0.elapsed().as_secs_f64().max(0.001);
            inner
                .telemetry
                .update_slot_prefill(0, approx_done, approx_done as f64 / secs);
            if l % 4 == 0 || l + 1 == n_layer {
                inner.telemetry.update_expert_cache(inner.expert_cache.stats());
            }
        }

        Ok(())
    }

    fn select_topk_gemma4(logits: &[f32], top_k: usize, down_scale: &[f32]) -> Vec<(usize, f32)> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, (v - max_l).exp()))
            .collect();
        let sum_exp: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= sum_exp;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs.truncate(top_k);
        let sum_top: f32 = probs
            .iter()
            .map(|&(_, p)| p)
            .sum::<f32>()
            .max(6.103_515_6e-5);
        for (e, p) in &mut probs {
            let sc = down_scale.get(*e).copied().unwrap_or(1.0);
            *p = (*p / sum_top) * sc;
        }
        probs
    }

    fn sample_token(logits: &[f32], temperature: f64, top_p: f64, rng: &mut u64) -> u32 {
        if temperature <= 0.05 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        // Top-64 + Top-P temperature sampling
        let inv_t = (1.0 / temperature) as f32;
        let mut indexed: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v.is_finite())
            .map(|(i, &v)| (i, v))
            .collect();
        let k = 64.min(indexed.len());
        if k == 0 {
            return 0;
        }
        indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        indexed.truncate(k);
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = indexed[0].1;
        let mut probs: Vec<(usize, f32)> = indexed
            .into_iter()
            .map(|(i, v)| (i, ((v - max_v) * inv_t).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= sum;
        }

        let tp = top_p.clamp(0.05, 1.0) as f32;
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= tp {
                cutoff = idx + 1;
                break;
            }
        }
        probs.truncate(cutoff.max(1));
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);

        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let u = ((*rng as f64) / (u64::MAX as f64)) as f32 * renorm;
        let mut acc = 0.0f32;
        for &(i, p) in &probs {
            acc += p;
            if acc >= u {
                return i as u32;
            }
        }
        probs[0].0 as u32
    }

    fn format_gemma4_prompt(req: &CanonicalRequest) -> String {
        let mut sys_parts: Vec<String> = req.system.iter().map(|b| b.text.clone()).collect();
        if let Some(tb) = format_gemma4_tools_block(&req.tools, req.tool_choice.as_ref()) {
            sys_parts.push(tb);
        }
        let mut rendered = String::new();
        if !sys_parts.is_empty() {
            rendered.push_str("<|turn>system\n");
            rendered.push_str(&sys_parts.join("\n\n"));
            rendered.push_str("<turn|>\n");
        }
        for msg in &req.messages {
            let role = match msg.role {
                Role::User => "user",
                Role::Assistant => "model",
                Role::Tool => "user",
            };
            rendered.push_str(&format!("<|turn>{role}\n"));
            for p in &msg.parts {
                match p {
                    ContentPart::Text { text } => rendered.push_str(text),
                    ContentPart::ToolResult {
                        tool_call_id,
                        content,
                        ..
                    } => rendered.push_str(&format!("<|tool_response>[{tool_call_id}] {content}")),
                    ContentPart::ToolUse {
                        name, arguments, ..
                    } => rendered.push_str(&format!("<|call:{name}{arguments}|>")),
                    ContentPart::Image { .. } => {}
                }
            }
            rendered.push_str("<turn|>\n");
        }
        rendered.push_str("<|turn>model\n");
        if req.sampling.non_thinking {
            rendered.push_str("<|channel>thought\n<channel|>");
        }
        rendered
    }

    fn execute_request(
        inner: &Gemma4EngineInner,
        kv_caches: &mut [LayerKvCache],
        sc: &Gemma4Scratch,
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    ) -> Result<()> {
        let req_started = Instant::now();
        let lane_str = match req.priority {
            PriorityLane::Interactive => "interactive",
            PriorityLane::Batch => "batch",
        };
        let prompt = format_gemma4_prompt(&req);
        let vocab = inner.vocab_model.vocab();
        let prompt_tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        if prompt_tokens.is_empty() {
            bail!("Prompt kosong setelah tokenisasi");
        }
        let max_ctx = inner.hparams.max_ctx as usize;
        if prompt_tokens.len() + 1 >= max_ctx {
            bail!(
                "context_length_exceeded: prompt ({}) >= max_ctx ({})",
                prompt_tokens.len(),
                max_ctx
            );
        }

        let input_count = prompt_tokens.len() as u64;
        let available_out = max_ctx.saturating_sub(prompt_tokens.len() + 1).max(1);
        let max_new = (req.sampling.max_tokens.unwrap_or(512) as usize).min(available_out);

        inner.telemetry.mark_slot_reading(
            0,
            &req.request_id,
            &req.model,
            lane_str,
            input_count,
            0,
        );
        let _ = tx.send(Ok(CanonicalStreamEvent::Start {
            id: req.request_id.clone(),
            model: req.model.clone(),
        }));

        // 1. Prefill prompt tokens (batched layer-by-layer with expert deduplication)
        let prefill_t0 = Instant::now();
        if prompt_tokens.len() == 1 {
            forward_token(inner, kv_caches, sc, prompt_tokens[0].0 as u32, 0, true)?;
            let secs = prefill_t0.elapsed().as_secs_f64().max(0.001);
            inner.telemetry.update_slot_prefill(0, 1, 1.0 / secs);
            inner
                .telemetry
                .update_expert_cache(inner.expert_cache.stats());
        } else {
            let prompt_u32: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
            let batch_len = prompt_u32.len().min(PREFILL_CHUNK);
            let batch = PrefillBatchScratch::new(inner, batch_len);
            let mut start_pos = 0usize;
            while start_pos < prompt_u32.len() {
                let end_pos = (start_pos + PREFILL_CHUNK).min(prompt_u32.len());
                let chunk = &prompt_u32[start_pos..end_pos];
                let is_last_chunk = end_pos == prompt_u32.len();
                forward_prefill_chunk(
                    inner,
                    kv_caches,
                    sc,
                    &batch,
                    chunk,
                    start_pos as u32,
                    is_last_chunk,
                    prefill_t0,
                )?;
                start_pos = end_pos;
            }
            let done = prompt_u32.len() as u64;
            let secs = prefill_t0.elapsed().as_secs_f64().max(0.001);
            inner
                .telemetry
                .update_slot_prefill(0, done, done as f64 / secs);
            inner
                .telemetry
                .update_expert_cache(inner.expert_cache.stats());
        }
        let prefill_ms = req_started.elapsed().as_millis() as u64;

        // 2. Autoregressive Decode loop
        let temperature = req.sampling.temperature.unwrap_or(0.2);
        let top_p = req.sampling.top_p.unwrap_or(0.95);
        let mut rng: u64 = 0x517cc1b727220a95 ^ (req_started.elapsed().as_nanos() as u64);

        let starts_in_think = prompt.ends_with("<|channel>thought\n");
        let mut parser = if starts_in_think && !req.sampling.non_thinking {
            NativeOutputParser::new_in_think()
        } else {
            NativeOutputParser::new()
        };
        let mut utf8_buf: Vec<u8> = Vec::new();
        let mut accumulated = String::new();
        let mut output_count = 0u64;
        let mut stop_reason = StopReason::EndTurn;
        let base_pos = prompt_tokens.len() as u32;
        let decode_started = Instant::now();

        for step in 0..max_new {
            let cur_pos = base_pos + step as u32;
            let logits_slice = unsafe {
                std::slice::from_raw_parts(
                    sc.logits.contents() as *const f32,
                    inner.hparams.n_vocab as usize,
                )
            };
            let next_id = sample_token(logits_slice, temperature, top_p, &mut rng);
            let token = LlamaToken(next_id as i32);

            if vocab.is_eog(token) {
                stop_reason = StopReason::EndTurn;
                break;
            }

            output_count += 1;
            let piece = vocab.token_to_piece(token, true, None);
            utf8_buf.extend_from_slice(&piece);

            let live_tps = output_count as f64 / decode_started.elapsed().as_secs_f64().max(0.001);
            inner
                .telemetry
                .update_slot_generating(0, output_count, live_tps, input_count + output_count);
            inner
                .telemetry
                .update_expert_cache(inner.expert_cache.stats());

            let valid_len = match std::str::from_utf8(&utf8_buf) {
                Ok(_) => utf8_buf.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid_len > 0 {
                let text = String::from_utf8_lossy(&utf8_buf[..valid_len]).to_string();
                utf8_buf.drain(..valid_len);
                accumulated.push_str(&text);

                if req
                    .sampling
                    .stop
                    .iter()
                    .any(|s| !s.is_empty() && accumulated.ends_with(s))
                {
                    stop_reason = StopReason::StopSequence;
                    break;
                }
                for ev in parser.push(&text) {
                    if tx.send(Ok(ev)).is_err() {
                        inner.telemetry.record_request(make_request_record(
                            req.request_id.clone(),
                            "cancelled",
                            0,
                            lane_str,
                            req.model.clone(),
                            input_count,
                            0,
                            output_count,
                            prefill_ms,
                            live_tps,
                            req_started.elapsed().as_millis() as u64,
                            "cancelled",
                        ));
                        inner.telemetry.mark_slot_idle(0, input_count + output_count, None);
                        return Ok(());
                    }
                }
            }

            if step + 1 >= max_new || (cur_pos as usize) + 1 >= max_ctx {
                stop_reason = StopReason::MaxTokens;
                break;
            }

            forward_token(inner, kv_caches, sc, next_id, cur_pos, true)?;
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
        let ec = inner.expert_cache.stats();
        inner.telemetry.update_expert_cache(ec.clone());
        info!(
            model = %inner.model_id,
            in_tok = input_count,
            out_tok = output_count,
            prefill_ms,
            decode_tps = format!("{decode_tps:.1}"),
            exp_hit = format!("{:.1}%", ec.hit_rate_pct),
            exp_cached = format!("{}/{}", ec.cached_experts, ec.capacity_experts),
            "NVMe-MoE request selesai"
        );

        inner.telemetry.record_request(make_request_record(
            req.request_id.clone(),
            "done",
            0,
            lane_str,
            req.model.clone(),
            input_count,
            0,
            output_count,
            prefill_ms,
            decode_tps,
            dur_ms,
            stop_reason.as_openai_str(),
        ));
        inner
            .telemetry
            .mark_slot_idle(0, input_count + output_count, Some(&req.prefix_hash));

        let _ = tx.send(Ok(CanonicalStreamEvent::Usage(UsageStats {
            input_tokens: input_count,
            output_tokens: output_count,
            cached_input_tokens: 0,
        })));
        let _ = tx.send(Ok(CanonicalStreamEvent::Done { stop_reason }));
        Ok(())
    }

    impl InferenceBackend for Gemma4NvmeBackend {
        fn kind_name(&self) -> &'static str {
            "nvme-moe-metal"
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
                        CanonicalStreamEvent::ToolCallDelta {
                            index,
                            arguments_delta,
                        } => {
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
                    thinking: if thinking.is_empty() {
                        None
                    } else {
                        Some(thinking)
                    },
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
                    .map_err(|_| anyhow!("Worker nvme-moe tidak aktif"))?;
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
                let ec = inner.expert_cache.stats();
                BackendHealth {
                    ready: true,
                    kind: "nvme-moe-metal".to_string(),
                    upstream_url: format!("nvme-direct://{}", inner.model_path),
                    model: inner.model_id.clone(),
                    detail: Some(format!(
                        "arch={}, experts_cached={}/{}, vram_cache_gb={:.2}, hit={:.1}%, direct_io={}, resident_gb={:.2}, ctx={}",
                        inner.plan.arch,
                        ec.cached_experts,
                        ec.capacity_experts,
                        ec.vram_budget_mb / 1024.0,
                        ec.hit_rate_pct,
                        ec.direct_io_enabled,
                        inner.plan.resident_bytes as f64 / 1_073_741_824.0,
                        inner.hparams.max_ctx,
                    )),
                }
            })
        }
    }

    #[cfg(test)]
    mod parity_tests {
        use super::*;
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_batch::LlamaBatch;
        use std::num::NonZeroU32;

        #[test]
        #[ignore]
        fn parity_gemma4_logits_vs_llama_cpp() -> Result<()> {
            let model_path = "/Users/agungpambudi/.cmod/models/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf";
            if !Path::new(model_path).exists() {
                eprintln!("Model not found, skipping");
                return Ok(());
            }

            let prompt = "<|turn>user\nJelaskan singkat apa itu Rust programming language dalam 2 kalimat.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

            // Step 1: Run llama.cpp reference FIRST and save logits, then drop it to keep peak RAM low!
            let (tokens, ref_all_logits, gen_tokens) = {
                let mut llama_backend = LlamaBackend::init()?;
                llama_backend.void_logs();
                let ref_params = LlamaModelParams::default().with_n_gpu_layers(99);
                let ref_model = LlamaModel::load_from_file(&llama_backend, model_path, &ref_params)?;
                let vocab = ref_model.vocab();
                let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
                println!("Prompt tokens ({}): {:?}", tokens.len(), tokens.iter().map(|t| t.0).collect::<Vec<_>>());
                let ctx_params = LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(2048))
                    .with_n_batch(512);
                let mut ref_ctx = ref_model.new_context(&llama_backend, ctx_params)?;
                let mut batch = LlamaBatch::new(512, 1);
                let mut saved = Vec::new();
                for (pos, &tok) in tokens.iter().enumerate() {
                    batch.clear();
                    batch.add(tok, pos as i32, &[0], true)?;
                    ref_ctx.decode(&mut batch)?;
                    saved.push(ref_ctx.get_logits_ith(0).to_vec());
                }
                let mut gen_toks = Vec::new();
                let mut cur_tok = saved.last().unwrap().iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as i32;
                for step in 0..6 {
                    gen_toks.push(LlamaToken(cur_tok));
                    let pos = tokens.len() + step;
                    batch.clear();
                    batch.add(LlamaToken(cur_tok), pos as i32, &[0], true)?;
                    ref_ctx.decode(&mut batch)?;
                    let lg = ref_ctx.get_logits_ith(0).to_vec();
                    cur_tok = lg.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as i32;
                    saved.push(lg);
                }
                (tokens, saved, gen_toks)
            };

            // Step 2: Load Gemma4NvmeBackend and compare every position!
            let mut cfg = BackendConfig::default();
            cfg.model = "gemma-4-26B-A4B".to_string();
            cfg.model_path = model_path.to_string();
            cfg.max_model_len = 2048;
            let hw = crate::hardware::detect_hardware();
            let telemetry = TelemetryStore::new(&hw, 1, 2048);
            let nvme = Gemma4NvmeBackend::load(&cfg, telemetry, 2048)?;
            let kv_caches = alloc_kv_caches(&nvme.inner);
            let scratch = alloc_scratch(&nvme.inner);
            let n_vocab = nvme.inner.hparams.n_vocab as usize;

            let mut all_in = tokens.clone();
            all_in.extend_from_slice(&gen_tokens);

            for (pos, &tok) in all_in.iter().enumerate() {
                forward_token(&nvme.inner, &kv_caches, &scratch, tok.0 as u32, pos as u32, true)?;
                let nvme_logits: Vec<f32> = unsafe {
                    std::slice::from_raw_parts(scratch.logits.contents() as *const f32, n_vocab).to_vec()
                };
                let ref_logits = &ref_all_logits[pos];
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut max_diff = 0.0f32;
                for i in 0..n_vocab {
                    let a = nvme_logits[i];
                    let b = ref_logits[i];
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                    let d = (a - b).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
                let top3 = |v: &[f32]| -> Vec<(usize, f32)> {
                    let mut idx: Vec<(usize, f32)> = v.iter().copied().enumerate().collect();
                    idx.sort_by(|a, b| b.1.total_cmp(&a.1));
                    idx.truncate(3);
                    idx
                };
                let kind = if pos < tokens.len() { "P" } else { "G" };
                let t_nvme = top3(&nvme_logits);
                let t_ref = top3(ref_logits);
                println!(
                    "[{kind}] pos={pos:2} tok={:6} | cos={cos:.6} max_diff={max_diff:.4} | nvme={:?} | ref={:?}",
                    tok.0, t_nvme, t_ref
                );
                assert!(cos > 0.9999, "Logit parity failed at pos={pos}: cos={cos}");
                assert_eq!(t_nvme[0].0, t_ref[0].0, "Top-1 mismatch at pos={pos}");
            }
            Ok(())
        }
    }
}

#[cfg(all(target_os = "macos", feature = "native"))]
pub use imp::Gemma4NvmeBackend;
