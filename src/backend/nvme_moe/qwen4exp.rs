#[cfg(all(target_os = "macos", feature = "native"))]
mod imp {
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use half::f16;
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
    use crate::backend::nvme_moe::qwen4exp_common::{
        dequant_ple_row, format_qwen4, is_qwen4_template, qwen4_continues_assistant, pick_pair, IndexerParams, IndexerState, LayerPack,
    };
    use crate::backend::parser::NativeOutputParser;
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

    struct HcRefs {
        norm: TensorRef,
        down: TensorRef,
        up: TensorRef,
        inject: Option<TensorRef>,
    }

    struct PleLayerRefs {
        key: TensorRef,
        value: TensorRef,
        norm_key: TensorRef,
        norm_query: TensorRef,
        norm_conv: TensorRef,
        conv1d: TensorRef,
    }

    enum LayerAttnKind {
        Gdn {
            wqkv: TensorRef,
            wqkv_gate: TensorRef,
            ssm_conv1d: TensorRef,
            ssm_dt: TensorRef,
            ssm_a: TensorRef,
            ssm_beta: TensorRef,
            ssm_alpha: TensorRef,
            ssm_norm: TensorRef,
            ssm_out: TensorRef,
        },
        Qsa {
            wq: TensorRef,
            wk: TensorRef,
            wv: TensorRef,
            wo: TensorRef,
            q_norm: TensorRef,
            k_norm: TensorRef,
            indexer: Option<QsaIndexerRefs>,
        },
    }

    /// Lightning-indexer weights of one QSA layer (`k_norm` is applied on the host when pooling).
    struct QsaIndexerRefs {
        q_proj: TensorRef,
        k_proj: TensorRef,
        q_norm: TensorRef,
        k_norm_host: Vec<f32>,
    }

    struct Qwen4LayerResident {
        layer_idx: usize,
        buf: Buffer,
        hc_attn: HcRefs,
        hc_ffn: HcRefs,
        ple: Option<PleLayerRefs>,
        attn: LayerAttnKind,
        router_weight: TensorRef,
        shexp_gate_inp: Option<TensorRef>,
        shexp_gate: Option<TensorRef>,
        shexp_up: Option<TensorRef>,
        shexp_down: Option<TensorRef>,
    }

    enum LayerRuntimeState {
        Gdn {
            conv_state: Buffer,
            ssm_state: Buffer,
        },
        Qsa {
            k_buf: Buffer,
            v_buf: Buffer,
            max_seq: u32,
        },
    }

    struct Qwen4Hparams {
        n_embd: u32,
        hc: u32,
        hc_lr: u32,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        rope_base: f32,
        rms_eps: f32,
        n_expert: usize,
        n_expert_used: usize,
        n_ff_shared: u32,
        n_vocab: u32,
        max_ctx: u32,
        // GDN
        ssm_d_conv: u32,
        ssm_d_inner: u32,
        ssm_d_state: u32,
        ssm_n_group: u32,
        ssm_dt_rank: u32,
        // PLE 51B n-gram
        ple_ngram_size: usize,
        ple_heads_per_ngram: usize,
        ple_head_dim: usize,
        ple_conv_kernel: u32,
        ple_eos_token_id: i64,
        ple_layer_multipliers: Vec<u64>,
        ple_head_vocab_sizes: Vec<u64>,
        ple_head_offsets: Vec<u64>,
        /// GGUF ships the Qwen4 chat template (reasoning-effort system line, `<think>` opener).
        qwen4_template: bool,
        /// QSA lightning indexer (models with `indexer.*` tensors); `None` = dense attention.
        indexer: Option<IndexerParams>,
    }

    struct Qwen4Scratch {
        tok_x: Buffer,
        res_hc: Buffer,
        hc_xn: Buffer,
        hc_lo: Buffer,
        hc_gate: Buffer,
        hc_mixed: Buffer,
        hc_inject: Buffer,
        // PLE
        ple_emb: Buffer,
        ple_key: Buffer,
        ple_key_n: Buffer,
        ple_q_n: Buffer,
        ple_val: Buffer,
        ple_gated: Buffer,
        ple_normed: Buffer,
        ple_conv_out: Buffer,
        // GDN
        gdn_qkv: Buffer,
        gdn_qkv_conv: Buffer,
        gdn_z: Buffer,
        gdn_beta: Buffer,
        gdn_alpha: Buffer,
        gdn_raw: Buffer,
        gdn_normed: Buffer,
        // QSA
        qsa_q_full: Buffer,
        qsa_q: Buffer,
        qsa_gate: Buffer,
        qsa_k: Buffer,
        qsa_v: Buffer,
        qsa_attn_tmp: Buffer,
        // Lightning indexer: query (n_head x head_dim) and the selected cells (u32)
        idx_q: Buffer,
        idx_k: Buffer,
        idx_sel: Buffer,
        // Shared block out / MoE / LM Head
        blk_out: Buffer,
        router_logits: Buffer,
        moe_out: Buffer,
        sh_gate: Buffer,
        sh_up: Buffer,
        sh_mid: Buffer,
        sh_down: Buffer,
        sh_scalar: Buffer,
        logits: Buffer,
    }

    struct Qwen4EngineInner {
        _llama_backend: LlamaBackend,
        vocab_model: LlamaModel,
        model_id: String,
        model_path: String,
        hparams: Qwen4Hparams,
        plan: Arc<MoeModelPlan>,
        expert_cache: Arc<NvmeExpertCache>,
        metal: MetalMoeDevice,
        tok_embd_buf: Buffer,
        tok_embd_type: GgmlType,
        output_buf: Buffer,
        output_type: GgmlType,
        hc_head_buf: Buffer,
        hc_head: HcRefs,
        ple_table_info: Option<GgufTensorInfo>,
        layers: Vec<Qwen4LayerResident>,
        telemetry: Arc<TelemetryStore>,
    }

    unsafe impl Send for Qwen4EngineInner {}
    unsafe impl Sync for Qwen4EngineInner {}

    struct GenJob {
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    }

    pub struct Qwen4ExpNvmeBackend {
        inner: Arc<Qwen4EngineInner>,
        worker_tx: std::sync::mpsc::Sender<GenJob>,
    }

    fn read_tensor_as_f32_bytes(files: &[File], info: &GgufTensorInfo) -> Result<Vec<u8>> {
        let mut raw = vec![0u8; info.byte_len as usize];
        files[info.shard_idx as usize]
            .read_exact_at(&mut raw, info.abs_offset)
            .with_context(|| format!("gagal membaca tensor {}", info.name))?;
        match info.ggml_type {
            GgmlType::F32 => Ok(raw),
            GgmlType::BF16 => {
                let mut out = Vec::with_capacity(raw.len() * 2);
                for c in raw.chunks_exact(2) {
                    let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
                    out.extend_from_slice(&bits.to_le_bytes());
                }
                Ok(out)
            }
            GgmlType::F16 => {
                let mut out = Vec::with_capacity(raw.len() * 2);
                for c in raw.chunks_exact(2) {
                    let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
            other => bail!("Tensor 1D/conv {} bertipe {:?} tidak bisa dikonversi ke F32", info.name, other),
        }
    }

    fn is_f32_vector_tensor(name: &str) -> bool {
        name.ends_with("_norm.weight")
            || name.ends_with("norm_key.weight")
            || name.ends_with("norm_query.weight")
            || name.ends_with("norm_conv.weight")
            || name.ends_with(".ssm_conv1d.weight")
            || name.ends_with(".ple_conv1d.weight")
            || name.ends_with(".ssm_dt.bias")
            || name.ends_with(".ssm_a")
    }

    impl Qwen4ExpNvmeBackend {
        pub fn load(
            cfg: &BackendConfig,
            telemetry: Arc<TelemetryStore>,
            vram_cache_mb: usize,
        ) -> Result<Self> {
            let path = Path::new(cfg.model_path.trim());
            if !path.exists() {
                bail!("File/direktori model GGUF tidak ditemukan: {}", path.display());
            }

            let t0 = Instant::now();
            let idx = GgufIndex::open(path)?;
            let plan = Arc::new(idx.build_moe_plan(path)?);
            if plan.arch != "qwen4exp" {
                bail!(
                    "Qwen4ExpNvmeBackend hanya untuk arsitektur 'qwen4exp' (ditemukan '{}').",
                    plan.arch
                );
            }
            if plan.layers.is_empty() {
                bail!("Model '{}' tidak memiliki tensor *_exps.weight.", plan.model_name);
            }

            let get_u32 = |key: &str, default: u32| -> u32 {
                idx.kv.get(key).and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(default)
            };
            let get_f32 = |key: &str, default: f32| -> f32 {
                idx.kv.get(key).and_then(|v| v.as_f32()).unwrap_or(default)
            };

            let n_layer = plan.block_count;
            let n_embd = plan.embedding_length as u32;
            let hc = get_u32("qwen4exp.hyper_connection.count", 4);
            let hc_lr = get_u32("qwen4exp.hyper_connection.low_rank", 320);
            let n_head = get_u32("qwen4exp.attention.head_count", 24);
            let n_head_kv = get_u32("qwen4exp.attention.head_count_kv", 2);
            let head_dim = get_u32("qwen4exp.attention.key_length", 256);
            let n_rot = get_u32("qwen4exp.rope.dimension_count", 64);
            let rope_base = get_f32("qwen4exp.rope.freq_base", 10_000_000.0);
            let rms_eps = get_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
            let n_ff_shared = get_u32("qwen4exp.expert_shared_feed_forward_length", 640);
            let ssm_d_conv = get_u32("qwen4exp.ssm.conv_kernel", 4);
            let ssm_d_inner = get_u32("qwen4exp.ssm.inner_size", 6144);
            let ssm_d_state = get_u32("qwen4exp.ssm.state_size", 128);
            let ssm_n_group = get_u32("qwen4exp.ssm.group_count", 16);
            let ssm_dt_rank = get_u32("qwen4exp.ssm.time_step_rank", 48);
            // GDN in-projection rows: q and k (state * groups each) plus v (inner).
            let gdn_qkv_rows = ssm_d_state * ssm_n_group * 2 + ssm_d_inner;

            let ple_ngram_size = get_u32("qwen4exp.ple.ngram_size", 3) as usize;
            let ple_heads_per_ngram = get_u32("qwen4exp.ple.heads_per_ngram", 8) as usize;
            let ple_head_dim = get_u32("qwen4exp.embedding_length_per_layer_input", 160) as usize;
            let ple_conv_kernel = get_u32("qwen4exp.ple.conv_kernel", 4);
            let ple_eos_token_id = get_u32("qwen4exp.ple.eos_token_id", 248044) as i64;
            let qwen4_template = idx
                .kv
                .get("tokenizer.chat_template")
                .and_then(|v| v.as_str())
                .is_some_and(is_qwen4_template);
            let ple_layer_multipliers = idx
                .kv
                .get("qwen4exp.ple.layer_multipliers")
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default();
            let ple_head_vocab_sizes = idx
                .kv
                .get("qwen4exp.ple.head_vocab_sizes")
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default();
            let ple_head_offsets = idx
                .kv
                .get("qwen4exp.ple.head_offsets")
                .and_then(|v| v.as_u64_vec())
                .unwrap_or_default();

            let tok_embd_info = plan
                .tensors
                .get("token_embd.weight")
                .ok_or_else(|| anyhow!("Tensor token_embd.weight tidak ditemukan"))?;
            let output_info = plan
                .tensors
                .get("output.weight")
                .unwrap_or(tok_embd_info);
            let n_vocab = output_info.dims[1] as u32;
            let output_type = output_info.ggml_type;
            let max_ctx = cfg.max_model_len.clamp(512, 32_768);
            // QSA lightning indexer: every QSA layer pools its indexer keys in blocks of one shared
            // compress ratio and attends to the `top_k` best cells plus the incomplete tail.
            let has_indexer = plan.tensors.keys().any(|k| k.ends_with(".indexer.k_proj.weight"));
            let indexer = if has_indexer {
                let ratios = idx
                    .kv
                    .get("qwen4exp.attention.compress_ratios")
                    .and_then(|v| v.as_u64_vec())
                    .unwrap_or_default();
                let mut kpool = 0u64;
                for &r in ratios.iter().filter(|&&r| r > 0) {
                    if kpool != 0 && r != kpool {
                        bail!("Layer QSA harus memakai satu compress ratio, dapat {kpool} dan {r}");
                    }
                    kpool = r;
                }
                let p = IndexerParams {
                    n_head: get_u32("qwen4exp.attention.indexer.head_count", 0) as usize,
                    head_dim: get_u32("qwen4exp.attention.indexer.key_length", 0) as usize,
                    top_k: get_u32("qwen4exp.attention.indexer.top_k", 0) as usize,
                    kpool: kpool as usize,
                    n_rot,
                    rope_base,
                    eps: rms_eps,
                };
                if p.n_head == 0 || p.head_dim == 0 || p.head_dim > 512 || p.top_k == 0 {
                    bail!("Hparam indexer tidak valid: {p:?}");
                }
                if p.kpool < 2 || p.top_k % p.kpool != 0 {
                    bail!("Indexer QSA butuh compress ratio > 1 yang membagi top_k, dapat {} dan {}", p.kpool, p.top_k);
                }
                Some(p)
            } else {
                None
            };
            let tok_embd_type = tok_embd_info.ggml_type;
            if !matches!(tok_embd_type, GgmlType::Q8_0 | GgmlType::Q6K) {
                bail!("token_embd.weight bertipe {tok_embd_type:?}; engine qwen4exp Metal mendukung Q8_0 atau Q6_K");
            }
            if tok_embd_type == GgmlType::Q6K && tok_embd_info.dims[0] % 256 != 0 {
                bail!("token_embd.weight Q6_K butuh n_embd kelipatan 256");
            }

            let hparams = Qwen4Hparams {
                n_embd,
                hc,
                hc_lr,
                n_head,
                n_head_kv,
                head_dim,
                n_rot,
                rope_base,
                rms_eps,
                n_expert: plan.expert_count,
                n_expert_used: plan.expert_used_count,
                n_ff_shared,
                n_vocab,
                max_ctx,
                ssm_d_conv,
                ssm_d_inner,
                ssm_d_state,
                ssm_n_group,
                ssm_dt_rank,
                ple_ngram_size,
                ple_heads_per_ngram,
                ple_head_dim,
                ple_conv_kernel,
                ple_eos_token_id,
                ple_layer_multipliers,
                ple_head_vocab_sizes,
                ple_head_offsets,
                qwen4_template,
                indexer,
            };

            info!(
                model = %plan.model_name,
                shards = plan.shard_paths.len(),
                layers = n_layer,
                experts = plan.expert_count,
                top_k = plan.expert_used_count,
                resident_gb = format!("{:.2}", plan.resident_bytes as f64 / 1_073_741_824.0),
                nvme_gb = format!("{:.2}", plan.streamable_expert_bytes as f64 / 1_073_741_824.0),
                lazy_engram_gb = format!("{:.2}", plan.lazy_table_bytes as f64 / 1_073_741_824.0),
                vram_cache_mb,
                max_ctx,
                "Memuat Qwen3.8-Flash-Next (qwen4exp) NVMe-MoE engine"
            );

            // 1. Vocab-only LlamaModel from shard 0 for exact tokenizer
            let mut llama_backend = LlamaBackend::init().context("gagal init LlamaBackend vocab")?;
            if std::env::var("CMOD_INFERENCE_LLAMA_LOGS").is_err() {
                llama_backend.void_logs();
            }
            let vocab_params = LlamaModelParams::default()
                .with_vocab_only(true)
                .with_n_gpu_layers(0);
            let vocab_model = LlamaModel::load_from_file(&llama_backend, &plan.shard_paths[0], &vocab_params)
                .context("gagal memuat vocab GGUF shard 0")?;

            // 2. Direct I/O Multi-Shard NVMe Expert Cache + Zero-Copy Apple Metal
            let expert_cache = Arc::new(NvmeExpertCache::new(
                plan.clone(),
                vram_cache_mb,
                true,
                8,
            )?);
            let regions = expert_cache.slot_raw_regions();
            let metal = MetalMoeDevice::new_with_zero_copy_slots(
                &regions,
                n_embd as usize,
                plan.expert_ffn_length.max(n_ff_shared as usize).max(256),
            )?;

            // 3. Load Resident Weights (~5.13 GB for UD-Q4_K_XL) into StorageModeShared buffers
            let shard_files: Vec<File> = plan
                .shard_paths
                .iter()
                .map(|p| File::open(p).with_context(|| format!("gagal buka shard {}", p.display())))
                .collect::<Result<Vec<_>>>()?;

            let read_raw_buf = |info: &GgufTensorInfo| -> Result<Buffer> {
                let buf = metal.alloc_shared_bytes(info.byte_len as usize);
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(buf.contents() as *mut u8, info.byte_len as usize)
                };
                shard_files[info.shard_idx as usize]
                    .read_exact_at(dst, info.abs_offset)
                    .with_context(|| format!("gagal baca resident tensor {}", info.name))?;
                Ok(buf)
            };

            let tok_embd_buf = read_raw_buf(tok_embd_info)?;
            let output_buf = read_raw_buf(output_info)?;

            let pack_tensors = |infos: &[&GgufTensorInfo]| -> Result<(Buffer, Vec<TensorRef>)> {
                let mut payloads: Vec<(Vec<u8>, GgmlType, u32, u32)> = Vec::with_capacity(infos.len());
                let mut total = 0usize;
                let mut offsets = Vec::with_capacity(infos.len());
                for &info in infos {
                    let (bytes, eff_type) = if is_f32_vector_tensor(&info.name) {
                        (read_tensor_as_f32_bytes(&shard_files, info)?, GgmlType::F32)
                    } else {
                        let mut raw = vec![0u8; info.byte_len as usize];
                        shard_files[info.shard_idx as usize]
                            .read_exact_at(&mut raw, info.abs_offset)
                            .with_context(|| format!("gagal baca {}", info.name))?;
                        (raw, info.ggml_type)
                    };
                    offsets.push(total);
                    total = align_up(total + bytes.len(), RESIDENT_ALIGN);
                    let cols = info.dims.first().copied().unwrap_or(1) as u32;
                    let rows = info.dims.get(1).copied().unwrap_or(1) as u32;
                    payloads.push((bytes, eff_type, rows, cols));
                }
                let buf = metal.alloc_shared_bytes(total);
                let dst = unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut u8, total) };
                let mut refs = Vec::with_capacity(infos.len());
                for ((bytes, eff_type, rows, cols), off) in payloads.into_iter().zip(offsets) {
                    dst[off..off + bytes.len()].copy_from_slice(&bytes);
                    refs.push(TensorRef {
                        offset: off as u64,
                        rows,
                        cols,
                        ggml_type: eff_type,
                    });
                }
                Ok((buf, refs))
            };

            let req_global = |name: &str| -> Result<&GgufTensorInfo> {
                plan.tensors
                    .get(name)
                    .ok_or_else(|| anyhow!("Tensor global tidak ditemukan: {name}"))
            };
            let (hc_head_buf, hc_head_refs) = pack_tensors(&[
                req_global("output_hc_norm.weight")?,
                req_global("output_hc_down.weight")?,
                req_global("output_hc_up.weight")?,
            ])?;
            let hc_head = HcRefs {
                norm: hc_head_refs[0],
                down: hc_head_refs[1],
                up: hc_head_refs[2],
                inject: None,
            };

            let ple_table_info = plan.tensors.get("per_layer_token_embd.weight").cloned();

            let mut layers = Vec::with_capacity(n_layer);
            for l in 0..n_layer {
                let req_t = |suffix: &str| -> Result<&GgufTensorInfo> {
                    let name = format!("blk.{l}.{suffix}");
                    plan.tensors
                        .get(&name)
                        .ok_or_else(|| anyhow!("Tensor layer tidak ditemukan: {name}"))
                };
                let opt_t = |suffix: &str| -> Option<&GgufTensorInfo> {
                    plan.tensors.get(&format!("blk.{l}.{suffix}"))
                };

                // Merged `[a | b]` weight if the converter wrote one, else the two separate tensors.
                let mut pk = LayerPack::default();
                let pick = |merged: &str, a: &str, b: &str| pick_pair(|n| plan.tensors.get(n), l, merged, a, b);
                pk.one(req_t("hc_attn_norm.weight")?);
                pk.pair(pick("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight")?, hc_lr, hc)?;
                pk.one(req_t("hc_attn_up.weight")?);
                pk.one(req_t("hc_ffn_norm.weight")?);
                pk.pair(pick("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight")?, hc_lr, hc)?;
                pk.one(req_t("hc_ffn_up.weight")?);
                pk.one(req_t("ffn_gate_inp.weight")?);

                let has_ple = opt_t("ple_key.weight").is_some();
                let ple_start = pk.len();
                if has_ple {
                    pk.one(req_t("ple_key.weight")?);
                    pk.one(req_t("ple_value.weight")?);
                    pk.one(req_t("ple_norm_key.weight")?);
                    pk.one(req_t("ple_norm_query.weight")?);
                    pk.one(req_t("ple_norm_conv.weight")?);
                    pk.one(req_t("ple_conv1d.weight")?);
                }

                // Recurrent (GDN) layers are the ones with SSM tensors; full-attention (QSA) the rest.
                let is_gdn = opt_t("ssm_a").is_some();
                let attn_start = pk.len();
                if is_gdn {
                    pk.pair(pick("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight")?, gdn_qkv_rows, ssm_d_inner)?;
                    pk.one(req_t("ssm_conv1d.weight")?);
                    pk.one(req_t("ssm_dt.bias")?);
                    pk.one(req_t("ssm_a")?);
                    pk.pair(pick("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight")?, ssm_dt_rank, ssm_dt_rank)?;
                    pk.one(req_t("ssm_norm.weight")?);
                    pk.one(req_t("ssm_out.weight")?);
                } else {
                    pk.one(req_t("attn_q.weight")?);
                    pk.one(req_t("attn_k.weight")?);
                    pk.one(req_t("attn_v.weight")?);
                    pk.one(req_t("attn_output.weight")?);
                    pk.one(req_t("attn_q_norm.weight")?);
                    pk.one(req_t("attn_k_norm.weight")?);
                }
                let idx_start = pk.len();
                let idx_k_norm = if !is_gdn && hparams.indexer.is_some() {
                    pk.one(req_t("indexer.q_proj.weight")?);
                    pk.one(req_t("indexer.k_proj.weight")?);
                    pk.one(req_t("indexer.q_norm.weight")?);
                    let raw = read_tensor_as_f32_bytes(&shard_files, req_t("indexer.k_norm.weight")?)?;
                    Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>())
                } else {
                    None
                };

                let has_shexp = opt_t("ffn_up_shexp.weight").is_some();
                let shexp_start = pk.len();
                if has_shexp {
                    pk.one(req_t("ffn_gate_inp_shexp.weight")?);
                    pk.one(req_t("ffn_gate_shexp.weight")?);
                    pk.one(req_t("ffn_up_shexp.weight")?);
                    pk.one(req_t("ffn_down_shexp.weight")?);
                }

                let (buf, packed_refs) = pack_tensors(&pk.list)?;
                let refs = pk
                    .want
                    .iter()
                    .map(|&(i, sub)| -> Result<TensorRef> {
                        let t = packed_refs[i];
                        Ok(match sub {
                            None => t,
                            Some((first, n)) => TensorRef { offset: t.offset + pk.row_offset(i, first)?, rows: n, ..t },
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                // order pushed above: norm, down, inject, up (x2), router
                let hc_attn = HcRefs {
                    norm: refs[0],
                    down: refs[1],
                    up: refs[3],
                    inject: Some(refs[2]),
                };
                let hc_ffn = HcRefs {
                    norm: refs[4],
                    down: refs[5],
                    up: refs[7],
                    inject: Some(refs[6]),
                };
                let router_weight = refs[8];
                let ple = if has_ple {
                    Some(PleLayerRefs {
                        key: refs[ple_start],
                        value: refs[ple_start + 1],
                        norm_key: refs[ple_start + 2],
                        norm_query: refs[ple_start + 3],
                        norm_conv: refs[ple_start + 4],
                        conv1d: refs[ple_start + 5],
                    })
                } else {
                    None
                };
                let attn = if is_gdn {
                    LayerAttnKind::Gdn {
                        wqkv: refs[attn_start],
                        wqkv_gate: refs[attn_start + 1],
                        ssm_conv1d: refs[attn_start + 2],
                        ssm_dt: refs[attn_start + 3],
                        ssm_a: refs[attn_start + 4],
                        ssm_beta: refs[attn_start + 5],
                        ssm_alpha: refs[attn_start + 6],
                        ssm_norm: refs[attn_start + 7],
                        ssm_out: refs[attn_start + 8],
                    }
                } else {
                    LayerAttnKind::Qsa {
                        wq: refs[attn_start],
                        wk: refs[attn_start + 1],
                        wv: refs[attn_start + 2],
                        wo: refs[attn_start + 3],
                        q_norm: refs[attn_start + 4],
                        k_norm: refs[attn_start + 5],
                        indexer: idx_k_norm.map(|k_norm_host| QsaIndexerRefs {
                            q_proj: refs[idx_start],
                            k_proj: refs[idx_start + 1],
                            q_norm: refs[idx_start + 2],
                            k_norm_host,
                        }),
                    }
                };
                let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) = if has_shexp {
                    (
                        Some(refs[shexp_start]),
                        Some(refs[shexp_start + 1]),
                        Some(refs[shexp_start + 2]),
                        Some(refs[shexp_start + 3]),
                    )
                } else {
                    (None, None, None, None)
                };

                layers.push(Qwen4LayerResident {
                    layer_idx: l,
                    buf,
                    hc_attn,
                    hc_ffn,
                    ple,
                    attn,
                    router_weight,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                });
            }

            telemetry.update_expert_cache(expert_cache.stats());
            info!(
                gpu = metal.device_name(),
                vram_slots = expert_cache.capacity(),
                direct_io = expert_cache.direct_io_enabled(),
                load_ms = t0.elapsed().as_millis(),
                "Qwen3.8-Flash-Next NVMe-MoE engine siap!"
            );

            let model_id = if cfg.model.is_empty() || cfg.model == "cmod-doc-extract" {
                plan.model_name.clone()
            } else {
                cfg.model.clone()
            };
            let inner = Arc::new(Qwen4EngineInner {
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
                output_buf,
                output_type,
                hc_head_buf,
                hc_head,
                ple_table_info,
                layers,
                telemetry,
            });

            let (worker_tx, worker_rx) = std::sync::mpsc::channel::<GenJob>();
            let w_inner = inner.clone();
            std::thread::Builder::new()
                .name("cmod-qwen4exp-worker".to_string())
                .spawn(move || worker_loop(w_inner, worker_rx))
                .context("gagal membuat worker thread qwen4exp")?;

            Ok(Self { inner, worker_tx })
        }
    }

    fn alloc_runtime_states(inner: &Qwen4EngineInner) -> (Vec<LayerRuntimeState>, Option<Buffer>) {
        let hp = &inner.hparams;
        let conv_channels = hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner;
        let conv_hist = hp.ssm_d_conv.saturating_sub(1);
        let ssm_elems = (hp.ssm_dt_rank as usize) * (hp.ssm_d_state as usize) * (hp.ssm_d_state as usize);

        let mut states = Vec::with_capacity(inner.layers.len());
        let mut ple_conv_state = None;
        for l in &inner.layers {
            if l.ple.is_some() && ple_conv_state.is_none() {
                let hist = (hp.ple_conv_kernel.saturating_sub(1) as usize) * hp.ple_ngram_size;
                let hc_dim = (hp.n_embd * hp.hc) as usize;
                ple_conv_state = Some(inner.metal.alloc_shared_f32(hc_dim * hist.max(1)));
            }
            match l.attn {
                LayerAttnKind::Gdn { .. } => {
                    states.push(LayerRuntimeState::Gdn {
                        conv_state: inner.metal.alloc_shared_f32((conv_channels * conv_hist) as usize),
                        ssm_state: inner.metal.alloc_shared_f32(ssm_elems),
                    });
                }
                LayerAttnKind::Qsa { .. } => {
                    let elems = (hp.n_head_kv as usize) * (hp.max_ctx as usize) * (hp.head_dim as usize);
                    states.push(LayerRuntimeState::Qsa {
                        k_buf: inner.metal.alloc_shared_f16(elems),
                        v_buf: inner.metal.alloc_shared_f16(elems),
                        max_seq: hp.max_ctx,
                    });
                }
            }
        }
        (states, ple_conv_state)
    }

    fn reset_runtime_states(states: &[LayerRuntimeState], ple_conv_state: &Option<Buffer>) {
        for st in states {
            if let LayerRuntimeState::Gdn {
                conv_state,
                ssm_state,
            } = st
            {
                unsafe {
                    std::ptr::write_bytes(conv_state.contents() as *mut u8, 0, conv_state.length() as usize);
                    std::ptr::write_bytes(ssm_state.contents() as *mut u8, 0, ssm_state.length() as usize);
                }
            }
        }
        if let Some(pbuf) = ple_conv_state {
            unsafe {
                std::ptr::write_bytes(pbuf.contents() as *mut u8, 0, pbuf.length() as usize);
            }
        }
    }

    fn alloc_scratch(inner: &Qwen4EngineInner) -> Qwen4Scratch {
        let m = &inner.metal;
        let hp = &inner.hparams;
        let embd = hp.n_embd as usize;
        let hc_dim = (hp.n_embd * hp.hc) as usize;
        let qkv_ch = (hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner) as usize;
        let qsa_q = (hp.n_head * hp.head_dim) as usize;
        let qsa_kv = (hp.n_head_kv * hp.head_dim) as usize;
        Qwen4Scratch {
            tok_x: m.alloc_shared_f32(embd),
            res_hc: m.alloc_shared_f32(hc_dim),
            hc_xn: m.alloc_shared_f32(hc_dim),
            hc_lo: m.alloc_shared_f32(hp.hc_lr as usize),
            hc_gate: m.alloc_shared_f32(hc_dim),
            hc_mixed: m.alloc_shared_f32(embd),
            hc_inject: m.alloc_shared_f32(hp.hc as usize),
            ple_emb: m.alloc_shared_f32(embd),
            ple_key: m.alloc_shared_f32(hc_dim),
            ple_key_n: m.alloc_shared_f32(hc_dim),
            ple_q_n: m.alloc_shared_f32(hc_dim),
            ple_val: m.alloc_shared_f32(embd),
            ple_gated: m.alloc_shared_f32(hc_dim),
            ple_normed: m.alloc_shared_f32(hc_dim),
            ple_conv_out: m.alloc_shared_f32(hc_dim),
            gdn_qkv: m.alloc_shared_f32(qkv_ch),
            gdn_qkv_conv: m.alloc_shared_f32(qkv_ch),
            gdn_z: m.alloc_shared_f32(hp.ssm_d_inner as usize),
            gdn_beta: m.alloc_shared_f32(hp.ssm_dt_rank as usize),
            gdn_alpha: m.alloc_shared_f32(hp.ssm_dt_rank as usize),
            gdn_raw: m.alloc_shared_f32(hp.ssm_d_inner as usize),
            gdn_normed: m.alloc_shared_f32(hp.ssm_d_inner as usize),
            qsa_q_full: m.alloc_shared_f32(qsa_q * 2),
            qsa_q: m.alloc_shared_f32(qsa_q),
            qsa_gate: m.alloc_shared_f32(qsa_q),
            qsa_k: m.alloc_shared_f32(qsa_kv),
            qsa_v: m.alloc_shared_f32(qsa_kv),
            qsa_attn_tmp: m.alloc_shared_f32(qsa_q),
            idx_q: m.alloc_shared_f32(hp.indexer.map_or(1, |p| p.n_head * p.head_dim)),
            idx_k: m.alloc_shared_f32(hp.indexer.map_or(1, |p| p.head_dim)),
            idx_sel: m.alloc_shared_bytes(4 * hp.indexer.map_or(1, |p| p.max_selected())),
            blk_out: m.alloc_shared_f32(embd),
            router_logits: m.alloc_shared_f32(hp.n_expert),
            moe_out: m.alloc_shared_f32(embd),
            sh_gate: m.alloc_shared_f32(hp.n_ff_shared as usize),
            sh_up: m.alloc_shared_f32(hp.n_ff_shared as usize),
            sh_mid: m.alloc_shared_f32(hp.n_ff_shared as usize),
            sh_down: m.alloc_shared_f32(embd),
            sh_scalar: m.alloc_shared_f32(16),
            logits: m.alloc_shared_f32(hp.n_vocab as usize),
        }
    }

    /// Computes exact PLE n-gram row indices and reads 16 rows (~1.44 KB) directly from the 51B table.
    fn load_ple_embedding_for_token(
        inner: &Qwen4EngineInner,
        token_history: &[i64],
        dst_buf: &Buffer,
    ) -> Result<()> {
        let Some(table) = inner.ple_table_info.as_ref() else {
            return Ok(());
        };
        let hp = &inner.hparams;
        let n_gram = hp.ple_ngram_size;
        let per_gram = hp.ple_heads_per_ngram;
        let eos = hp.ple_eos_token_id;
        let head_dim = hp.ple_head_dim;

        let cur_idx = token_history.len().saturating_sub(1);
        let mut ctx = vec![eos; n_gram];
        ctx[0] = token_history[cur_idx];
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut || s > cur_idx {
                -1
            } else {
                token_history[cur_idx - s]
            };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }

        let row_bytes_len = table.ggml_type.byte_size_for_shape(&[head_dim as u64])? as usize;
        let mut raw_row = vec![0u8; row_bytes_len];
        let out_slice = unsafe {
            std::slice::from_raw_parts_mut(dst_buf.contents() as *mut f32, hp.n_embd as usize)
        };

        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_layer_multipliers[0]);
            for (j, &c) in ctx.iter().enumerate().take(n).skip(1) {
                mixed ^= (c as u64).wrapping_mul(hp.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = (mixed % hp.ple_head_vocab_sizes[h_i]) + hp.ple_head_offsets[h_i];
                inner.expert_cache.read_lazy_row(table, row, &mut raw_row)?;
                let dst = &mut out_slice[h_i * head_dim..(h_i + 1) * head_dim];
                dequant_ple_row(table.ggml_type, &raw_row, dst)?;
            }
        }
        Ok(())
    }

    const PREFILL_CHUNK: usize = 128;

    #[derive(Clone, Copy)]
    struct TokenIo<'a> {
        res_hc: &'a Buffer,
        hc_mixed: &'a Buffer,
        hc_inject: &'a Buffer,
        sh_down: &'a Buffer,
        sh_scalar: &'a Buffer,
        router_logits: &'a Buffer,
        ple_emb: &'a Buffer,
        /// This token's raw lightning-indexer key (read back on the host after the layer).
        idx_k: &'a Buffer,
    }

    impl<'a> TokenIo<'a> {
        fn from_scratch(sc: &'a Qwen4Scratch) -> Self {
            Self {
                res_hc: &sc.res_hc,
                hc_mixed: &sc.hc_mixed,
                hc_inject: &sc.hc_inject,
                sh_down: &sc.sh_down,
                sh_scalar: &sc.sh_scalar,
                router_logits: &sc.router_logits,
                ple_emb: &sc.ple_emb,
                idx_k: &sc.idx_k,
            }
        }
    }

    struct PrefillBatchScratch {
        res_hc: Vec<Buffer>,
        hc_mixed: Vec<Buffer>,
        hc_inject: Vec<Buffer>,
        sh_down: Vec<Buffer>,
        sh_scalar: Vec<Buffer>,
        router_logits: Vec<Buffer>,
        ple_emb: Vec<Buffer>,
        idx_k: Vec<Buffer>,
    }

    impl PrefillBatchScratch {
        fn new(inner: &Qwen4EngineInner, len: usize) -> Self {
            let hp = &inner.hparams;
            let m = &inner.metal;
            let embd = hp.n_embd as usize;
            let hc_dim = (hp.n_embd * hp.hc) as usize;
            let mut res_hc = Vec::with_capacity(len);
            let mut hc_mixed = Vec::with_capacity(len);
            let mut hc_inject = Vec::with_capacity(len);
            let mut sh_down = Vec::with_capacity(len);
            let mut sh_scalar = Vec::with_capacity(len);
            let mut router_logits = Vec::with_capacity(len);
            let mut ple_emb = Vec::with_capacity(len);
            let mut idx_k = Vec::with_capacity(len);
            let idx_k_len = hp.indexer.map_or(1, |p| p.head_dim);
            for _ in 0..len {
                res_hc.push(m.alloc_shared_f32(hc_dim));
                hc_mixed.push(m.alloc_shared_f32(embd));
                hc_inject.push(m.alloc_shared_f32(hp.hc as usize));
                sh_down.push(m.alloc_shared_f32(embd));
                sh_scalar.push(m.alloc_shared_f32(16));
                router_logits.push(m.alloc_shared_f32(hp.n_expert));
                ple_emb.push(m.alloc_shared_f32(embd));
                idx_k.push(m.alloc_shared_f32(idx_k_len));
            }
            Self {
                res_hc,
                hc_mixed,
                hc_inject,
                sh_down,
                sh_scalar,
                router_logits,
                ple_emb,
                idx_k,
            }
        }

        fn io(&self, idx: usize) -> TokenIo<'_> {
            TokenIo {
                res_hc: &self.res_hc[idx],
                hc_mixed: &self.hc_mixed[idx],
                hc_inject: &self.hc_inject[idx],
                sh_down: &self.sh_down[idx],
                sh_scalar: &self.sh_scalar[idx],
                router_logits: &self.router_logits[idx],
                ple_emb: &self.ple_emb[idx],
                idx_k: &self.idx_k[idx],
            }
        }
    }

    fn encode_hc_mix(
        m: &MetalMoeDevice,
        enc: &metal::ComputeCommandEncoderRef,
        hp: &Qwen4Hparams,
        w_buf: &Buffer,
        hc_ref: &HcRefs,
        sc: &Qwen4Scratch,
        io: &TokenIo<'_>,
    ) -> Result<()> {
        m.encode_rmsnorm_grouped(
            enc,
            io.res_hc,
            w_buf,
            hc_ref.norm.offset,
            &sc.hc_xn,
            hp.hc,
            hp.n_embd,
            hp.rms_eps,
        );
        m.encode_matvec(
            enc,
            w_buf,
            hc_ref.down.offset,
            hc_ref.down.ggml_type,
            hc_ref.down.rows,
            hc_ref.down.cols,
            &sc.hc_xn,
            &sc.hc_lo,
        )?;
        m.encode_silu_scale_inplace(enc, &sc.hc_lo, hp.hc_lr, 1.0 / (hp.hc as f32));
        m.encode_matvec(
            enc,
            w_buf,
            hc_ref.up.offset,
            hc_ref.up.ggml_type,
            hc_ref.up.rows,
            hc_ref.up.cols,
            &sc.hc_lo,
            &sc.hc_gate,
        )?;
        m.encode_hc_mix(enc, &sc.hc_xn, &sc.hc_gate, io.hc_mixed, hp.n_embd, hp.hc);
        if let Some(inj) = hc_ref.inject {
            m.encode_matvec(
                enc,
                w_buf,
                inj.offset,
                inj.ggml_type,
                inj.rows,
                inj.cols,
                &sc.hc_xn,
                io.hc_inject,
            )?;
        }
        Ok(())
    }

    /// Which part of a layer's pre-MoE to encode. A QSA layer whose lightning indexer must pick
    /// cells needs a host round trip between computing its keys and attending.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PreMoeStage {
        /// Everything, with dense QSA attention (the indexer key still lands in `io.idx_k`).
        Full,
        /// Up to (not including) QSA attention; also the indexer query (into `sc.idx_q`) when `with_q`.
        BeforeAttn { with_q: bool },
        /// QSA attention over `sc.idx_sel[..n_sel]` (dense when `None`) and the rest of pre-MoE.
        AfterAttn { n_sel: Option<u32> },
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_pre_moe(
        inner: &Qwen4EngineInner,
        enc: &metal::ComputeCommandEncoderRef,
        layer: &Qwen4LayerResident,
        rt: &LayerRuntimeState,
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        io: &TokenIo<'_>,
        pos: u32,
        stage: PreMoeStage,
    ) -> Result<()> {
        let m = &inner.metal;
        let hp = &inner.hparams;
        let hc_dim = hp.n_embd * hp.hc;
        let do_before = !matches!(stage, PreMoeStage::AfterAttn { .. });
        let do_after = !matches!(stage, PreMoeStage::BeforeAttn { .. });

        // 0. Optional PLE 51B n-gram injection (blk.1)
        if let (true, Some(ple), Some(p_state)) = (do_before, &layer.ple, ple_conv_state) {
            m.encode_matvec(
                enc,
                &layer.buf,
                ple.key.offset,
                ple.key.ggml_type,
                ple.key.rows,
                ple.key.cols,
                io.ple_emb,
                &sc.ple_key,
            )?;
            m.encode_matvec(
                enc,
                &layer.buf,
                ple.value.offset,
                ple.value.ggml_type,
                ple.value.rows,
                ple.value.cols,
                io.ple_emb,
                &sc.ple_val,
            )?;
            m.encode_rmsnorm_grouped(
                enc,
                &sc.ple_key,
                &layer.buf,
                ple.norm_key.offset,
                &sc.ple_key_n,
                hp.hc,
                hp.n_embd,
                hp.rms_eps,
            );
            m.encode_rmsnorm_grouped(
                enc,
                io.res_hc,
                &layer.buf,
                ple.norm_query.offset,
                &sc.ple_q_n,
                hp.hc,
                hp.n_embd,
                hp.rms_eps,
            );
            m.encode_ple_gated(enc, &sc.ple_key_n, &sc.ple_q_n, &sc.ple_val, &sc.ple_gated, hp.n_embd, hp.hc);
            m.encode_rmsnorm_grouped(
                enc,
                &sc.ple_gated,
                &layer.buf,
                ple.norm_conv.offset,
                &sc.ple_normed,
                hp.hc,
                hp.n_embd,
                hp.rms_eps,
            );
            let hist = hp.ple_conv_kernel.saturating_sub(1) * (hp.ple_ngram_size as u32);
            m.encode_depthwise_conv1d_step(
                enc,
                &sc.ple_normed,
                p_state,
                &layer.buf,
                ple.conv1d.offset,
                &sc.ple_conv_out,
                hc_dim,
                hp.ple_conv_kernel,
                hp.ple_ngram_size as u32,
                hist,
                true,
            );
            m.encode_add_three_inplace(enc, io.res_hc, &sc.ple_gated, &sc.ple_conv_out, hc_dim);
        }

        // 1. Pre-Attention Hyper-Connection mix
        if do_before {
            encode_hc_mix(m, enc, hp, &layer.buf, &layer.hc_attn, sc, io)?;
        }

        // 2. Attention block (Gated DeltaNet OR Qwen Sparse Attention)
        match (&layer.attn, rt) {
            (LayerAttnKind::Gdn { .. }, LayerRuntimeState::Gdn { .. }) if !do_before => {}
            (
                LayerAttnKind::Gdn {
                    wqkv,
                    wqkv_gate,
                    ssm_conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_beta,
                    ssm_alpha,
                    ssm_norm,
                    ssm_out,
                },
                LayerRuntimeState::Gdn {
                    conv_state,
                    ssm_state,
                },
            ) => {
                m.encode_matvec(enc, &layer.buf, wqkv.offset, wqkv.ggml_type, wqkv.rows, wqkv.cols, io.hc_mixed, &sc.gdn_qkv)?;
                m.encode_matvec(enc, &layer.buf, wqkv_gate.offset, wqkv_gate.ggml_type, wqkv_gate.rows, wqkv_gate.cols, io.hc_mixed, &sc.gdn_z)?;
                m.encode_matvec(enc, &layer.buf, ssm_beta.offset, ssm_beta.ggml_type, ssm_beta.rows, ssm_beta.cols, io.hc_mixed, &sc.gdn_beta)?;
                m.encode_matvec(enc, &layer.buf, ssm_alpha.offset, ssm_alpha.ggml_type, ssm_alpha.rows, ssm_alpha.cols, io.hc_mixed, &sc.gdn_alpha)?;
                m.encode_gdn_beta_gate_prep(
                    enc,
                    &sc.gdn_beta,
                    &sc.gdn_alpha,
                    &layer.buf,
                    ssm_dt.offset,
                    &layer.buf,
                    ssm_a.offset,
                    hp.ssm_dt_rank,
                );
                let conv_ch = hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner;
                m.encode_depthwise_conv1d_step(
                    enc,
                    &sc.gdn_qkv,
                    conv_state,
                    &layer.buf,
                    ssm_conv1d.offset,
                    &sc.gdn_qkv_conv,
                    conv_ch,
                    hp.ssm_d_conv,
                    1,
                    hp.ssm_d_conv.saturating_sub(1),
                    true,
                );
                // L2 normalize Q and K heads inside gdn_qkv_conv
                let q_bytes = (hp.ssm_n_group * hp.ssm_d_state) as u64 * 4;
                m.encode_gdn_l2_norm(enc, &sc.gdn_qkv_conv, 0, hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps);
                m.encode_gdn_l2_norm(enc, &sc.gdn_qkv_conv, q_bytes, hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps);
                m.encode_gdn_recurrent_step(
                    enc,
                    &sc.gdn_qkv_conv,
                    &sc.gdn_beta,
                    &sc.gdn_alpha,
                    ssm_state,
                    &sc.gdn_raw,
                    hp.ssm_n_group,
                    hp.ssm_dt_rank,
                    hp.ssm_d_state,
                );
                m.encode_gdn_norm_gated_sigmoid(
                    enc,
                    &sc.gdn_raw,
                    &layer.buf,
                    ssm_norm.offset,
                    &sc.gdn_z,
                    &sc.gdn_normed,
                    hp.ssm_dt_rank,
                    hp.ssm_d_state,
                    hp.rms_eps,
                );
                m.encode_matvec(enc, &layer.buf, ssm_out.offset, ssm_out.ggml_type, ssm_out.rows, ssm_out.cols, &sc.gdn_normed, &sc.blk_out)?;
            }
            (
                LayerAttnKind::Qsa {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    indexer,
                },
                LayerRuntimeState::Qsa {
                    k_buf,
                    v_buf,
                    max_seq,
                },
            ) => {
                if do_before {
                    m.encode_matvec(enc, &layer.buf, wq.offset, wq.ggml_type, wq.rows, wq.cols, io.hc_mixed, &sc.qsa_q_full)?;
                    m.encode_qsa_split_q_gate_norm_rope(
                        enc,
                        &sc.qsa_q_full,
                        &layer.buf,
                        q_norm.offset,
                        &sc.qsa_q,
                        &sc.qsa_gate,
                        hp.n_head,
                        hp.head_dim,
                        pos,
                        hp.n_rot,
                        hp.rope_base,
                        hp.rms_eps,
                    );
                    m.encode_matvec(enc, &layer.buf, wk.offset, wk.ggml_type, wk.rows, wk.cols, io.hc_mixed, &sc.qsa_k)?;
                    m.encode_matvec(enc, &layer.buf, wv.offset, wv.ggml_type, wv.rows, wv.cols, io.hc_mixed, &sc.qsa_v)?;
                    m.encode_head_norm_rope_partial(
                        enc,
                        &sc.qsa_k,
                        Some((&layer.buf, k_norm.offset)),
                        None,
                        hp.n_head_kv,
                        hp.head_dim,
                        pos,
                        hp.rope_base,
                        hp.rms_eps,
                        true,
                        hp.n_rot,
                    );
                    m.encode_kv_store_f16(
                        enc,
                        &sc.qsa_k,
                        &sc.qsa_v,
                        k_buf,
                        v_buf,
                        hp.n_head_kv,
                        hp.head_dim,
                        *max_seq,
                        pos,
                    );
                    // Lightning indexer: the raw key of every token (pooled on the host), and the
                    // query only when this token must pick cells.
                    if let (Some(ix), Some(ip)) = (indexer, hp.indexer.as_ref()) {
                        let kp = &ix.k_proj;
                        m.encode_matvec(enc, &layer.buf, kp.offset, kp.ggml_type, kp.rows, kp.cols, io.hc_mixed, io.idx_k)?;
                        if let PreMoeStage::BeforeAttn { with_q: true } = stage {
                            let qp = &ix.q_proj;
                            m.encode_matvec(enc, &layer.buf, qp.offset, qp.ggml_type, qp.rows, qp.cols, io.hc_mixed, &sc.idx_q)?;
                            m.encode_head_norm_rope_partial(
                                enc,
                                &sc.idx_q,
                                Some((&layer.buf, ix.q_norm.offset)),
                                None,
                                ip.n_head as u32,
                                ip.head_dim as u32,
                                pos,
                                hp.rope_base,
                                hp.rms_eps,
                                true,
                                hp.n_rot,
                            );
                        }
                    }
                }
                if do_after {
                    let kq_scale = 1.0 / (hp.head_dim as f32).sqrt();
                    if let PreMoeStage::AfterAttn { n_sel: Some(n_sel) } = stage {
                        m.encode_gqa_attention_f16_sel(
                            enc,
                            &sc.qsa_q,
                            k_buf,
                            v_buf,
                            &sc.qsa_attn_tmp,
                            &sc.idx_sel,
                            hp.n_head,
                            hp.n_head_kv,
                            hp.head_dim,
                            *max_seq,
                            n_sel,
                            kq_scale,
                        );
                    } else {
                        m.encode_gqa_attention_f16(
                            enc,
                            &sc.qsa_q,
                            k_buf,
                            v_buf,
                            &sc.qsa_attn_tmp,
                            hp.n_head,
                            hp.n_head_kv,
                            hp.head_dim,
                            *max_seq,
                            0,
                            pos + 1,
                            false,
                            *max_seq,
                            kq_scale,
                        );
                    }
                    m.encode_mul_sigmoid_gate(enc, &sc.qsa_attn_tmp, &sc.qsa_gate, hp.n_head * hp.head_dim);
                    m.encode_matvec(enc, &layer.buf, wo.offset, wo.ggml_type, wo.rows, wo.cols, &sc.qsa_attn_tmp, &sc.blk_out)?;
                }
            }
            _ => bail!("Mismatch runtime state untuk layer {}", layer.layer_idx),
        }
        if !do_after {
            return Ok(());
        }

        // 3. Post-Attention Hyper-Connection combine
        m.encode_hc_combine(enc, io.res_hc, &sc.blk_out, io.hc_inject, hp.n_embd, hp.hc);

        // 4. Pre-FFN Hyper-Connection mix
        encode_hc_mix(m, enc, hp, &layer.buf, &layer.hc_ffn, sc, io)?;

        // 5. MoE Router logits (512 experts)
        m.encode_matvec(
            enc,
            &layer.buf,
            layer.router_weight.offset,
            layer.router_weight.ggml_type,
            layer.router_weight.rows,
            layer.router_weight.cols,
            io.hc_mixed,
            io.router_logits,
        )?;

        // 6. Resident Shared Expert FFN (computed while router runs; added after MoE)
        if let (Some(sg_inp), Some(sg), Some(su), Some(sd)) = (
            layer.shexp_gate_inp,
            layer.shexp_gate,
            layer.shexp_up,
            layer.shexp_down,
        ) {
            m.encode_matvec(enc, &layer.buf, sg.offset, sg.ggml_type, sg.rows, sg.cols, io.hc_mixed, &sc.sh_gate)?;
            m.encode_matvec(enc, &layer.buf, su.offset, su.ggml_type, su.rows, su.cols, io.hc_mixed, &sc.sh_up)?;
            m.encode_swiglu_separate(enc, &sc.sh_gate, &sc.sh_up, &sc.sh_mid, hp.n_ff_shared, 0.0);
            m.encode_matvec(enc, &layer.buf, sd.offset, sd.ggml_type, sd.rows, sd.cols, &sc.sh_mid, io.sh_down)?;
            m.encode_matvec(enc, &layer.buf, sg_inp.offset, sg_inp.ggml_type, sg_inp.rows, sg_inp.cols, io.hc_mixed, io.sh_scalar)?;
        }

        Ok(())
    }


    /// Host side of the lightning indexer for the current sequence.
    struct IdxHost {
        states: Vec<IndexerState>,
        sel: Vec<u32>,
    }

    impl IdxHost {
        fn new(n_layer: usize) -> Self {
            Self { states: (0..n_layer).map(|_| IndexerState::default()).collect(), sel: Vec::new() }
        }

        fn reset(&mut self) {
            for st in &mut self.states {
                st.reset();
            }
        }
    }

    fn shared_f32(buf: &Buffer, n: usize) -> &[f32] {
        debug_assert!(buf.length() as usize >= n * 4);
        unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, n) }
    }

    /// Encodes with `f` into a fresh command buffer, then commits and waits.
    fn run_commands(
        m: &MetalMoeDevice,
        f: impl FnOnce(&metal::ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<()> {
        let cmd = m.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let r = f(enc);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        r
    }

    /// Whether `layer` must run token by token at `pos` because its indexer picks cells there.
    fn needs_host_select(inner: &Qwen4EngineInner, layer: &Qwen4LayerResident, pos: u32) -> bool {
        matches!(&layer.attn, LayerAttnKind::Qsa { indexer: Some(_), .. })
            && inner.hparams.indexer.as_ref().is_some_and(|ip| IndexerState::needs_selection(ip, pos))
    }

    /// After a batched (dense) pre-MoE of `layer` completed: stores each token's indexer key.
    fn push_indexer_keys<'a>(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        host: &mut IdxHost,
        keys: impl IntoIterator<Item = (u32, &'a Buffer)>,
    ) -> Result<()> {
        let (LayerAttnKind::Qsa { indexer: Some(ix), .. }, Some(ip)) = (&layer.attn, inner.hparams.indexer.as_ref())
        else {
            return Ok(());
        };
        let st = &mut host.states[layer.layer_idx];
        for (pos, buf) in keys {
            st.push(ip, &ix.k_norm_host, pos, shared_f32(buf, ip.head_dim))?;
        }
        Ok(())
    }

    /// Pre-MoE of one token for a QSA layer whose indexer is active: keys and query on the GPU,
    /// block selection on the host, then attention over the picked cells.
    #[allow(clippy::too_many_arguments)]
    fn run_pre_moe_selected(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        rt: &LayerRuntimeState,
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        io: &TokenIo<'_>,
        pos: u32,
        host: &mut IdxHost,
    ) -> Result<()> {
        let m = &inner.metal;
        let (LayerAttnKind::Qsa { indexer: Some(ix), .. }, Some(ip)) = (&layer.attn, inner.hparams.indexer.as_ref())
        else {
            bail!("layer {} tidak punya lightning indexer", layer.layer_idx);
        };
        let with_q = IndexerState::needs_selection(ip, pos);
        run_commands(m, |enc| {
            encode_layer_pre_moe(inner, enc, layer, rt, ple_conv_state, sc, io, pos, PreMoeStage::BeforeAttn { with_q })
        })?;
        let st = &mut host.states[layer.layer_idx];
        st.push(ip, &ix.k_norm_host, pos, shared_f32(io.idx_k, ip.head_dim))?;
        let n_sel = if with_q {
            st.select(ip, shared_f32(&sc.idx_q, ip.n_head * ip.head_dim), pos, &mut host.sel)?;
            let cap = sc.idx_sel.length() as usize / 4;
            if host.sel.len() > cap {
                bail!("indexer memilih {} sel > buffer {cap}", host.sel.len());
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(sc.idx_sel.contents() as *mut u32, cap) };
            dst[..host.sel.len()].copy_from_slice(&host.sel);
            Some(host.sel.len() as u32)
        } else {
            None
        };
        run_commands(m, |enc| {
            encode_layer_pre_moe(inner, enc, layer, rt, ple_conv_state, sc, io, pos, PreMoeStage::AfterAttn { n_sel })
        })
    }

    /// Completes layer `l`'s pre-MoE for `tokens` after the command buffer that held it (or, when
    /// `selected`, that skipped it) finished.
    #[allow(clippy::too_many_arguments)]
    fn finish_pre_moe<'a>(
        inner: &Qwen4EngineInner,
        states: &[LayerRuntimeState],
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        host: &mut IdxHost,
        l: usize,
        selected: bool,
        tokens: impl IntoIterator<Item = (u32, TokenIo<'a>)>,
    ) -> Result<()> {
        let layer = &inner.layers[l];
        if selected {
            for (pos, io) in tokens {
                run_pre_moe_selected(inner, layer, &states[l], ple_conv_state, sc, &io, pos, host)?;
            }
            Ok(())
        } else {
            push_indexer_keys(inner, layer, host, tokens.into_iter().map(|(pos, io)| (pos, io.idx_k)))
        }
    }

    fn encode_layer_post_moe(
        inner: &Qwen4EngineInner,
        enc: &metal::ComputeCommandEncoderRef,
        layer: &Qwen4LayerResident,
        sc: &Qwen4Scratch,
        io: &TokenIo<'_>,
        experts: &[(usize, SlotTensorOffsets, f32)],
    ) -> Result<()> {
        let m = &inner.metal;
        let hp = &inner.hparams;

        // 1. Zero-Copy NVMe 10-Expert MoE (SwiGLU)
        m.encode_moe_experts_with_act(enc, io.hc_mixed, experts, &sc.moe_out, hp.n_embd, true, 0.0)?;

        // 2. Add gated shared expert: moe_out += sh_down * sigmoid(sh_scalar[0])
        if layer.shexp_gate_inp.is_some() {
            m.encode_add_sigmoid_scalar_mul(enc, &sc.moe_out, io.sh_down, io.sh_scalar, hp.n_embd);
        }

        // 3. Post-FFN Hyper-Connection combine
        m.encode_hc_combine(enc, io.res_hc, &sc.moe_out, io.hc_inject, hp.n_embd, hp.hc);
        Ok(())
    }

    fn select_topk_softmax(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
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
        for (_, p) in &mut probs {
            *p /= sum_top;
        }
        probs
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token(
        inner: &Qwen4EngineInner,
        states: &[LayerRuntimeState],
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        host: &mut IdxHost,
        token_history: &[i64],
        tok_id: u32,
        pos: u32,
        compute_logits: bool,
    ) -> Result<()> {
        let m = &inner.metal;
        let hp = &inner.hparams;
        let n_layer = inner.layers.len();
        let io = TokenIo::from_scratch(sc);

        // Pre-fetch 1.44 KB PLE n-gram embedding for this token from the 51B lazy table
        load_ple_embedding_for_token(inner, token_history, io.ple_emb)?;

        // Kick off: Embed token (scale=1.0) -> HC repeat (4x) -> Layer 0 pre-MoE
        let sel0 = needs_host_select(inner, &inner.layers[0], pos);
        run_commands(m, |enc| {
            m.encode_embed(enc, inner.tok_embd_type, &inner.tok_embd_buf, &sc.tok_x, tok_id, hp.n_embd, 1.0)?;
            m.encode_hc_init(enc, &sc.tok_x, io.res_hc, hp.n_embd, hp.hc);
            if !sel0 {
                encode_layer_pre_moe(inner, enc, &inner.layers[0], &states[0], ple_conv_state, sc, &io, pos, PreMoeStage::Full)?;
            }
            Ok(())
        })?;
        finish_pre_moe(inner, states, ple_conv_state, sc, host, 0, sel0, [(pos, io)])?;

        for l in 0..n_layer {
            let layer = &inner.layers[l];
            let logits_slice = shared_f32(io.router_logits, hp.n_expert);
            let selected = select_topk_softmax(logits_slice, hp.n_expert_used);
            let keys: Vec<ExpertKey> = selected
                .iter()
                .map(|&(e, _)| ExpertKey {
                    layer: layer.layer_idx as u16,
                    expert: e as u16,
                })
                .collect();

            let resolved = inner.expert_cache.fetch_experts_batch(&keys)?;
            let mut dispatch: Vec<(usize, SlotTensorOffsets, f32)> = Vec::with_capacity(resolved.len());
            for r in &resolved {
                let weight = selected
                    .iter()
                    .find(|&&(e, _)| e == r.key.expert as usize)
                    .map(|&(_, w)| w)
                    .unwrap_or(0.0);
                dispatch.push((r.slot_idx, r.offsets, weight));
            }

            let has_next = l + 1 < n_layer;
            let sel_next = has_next && needs_host_select(inner, &inner.layers[l + 1], pos);
            run_commands(m, |enc| {
                encode_layer_post_moe(inner, enc, layer, sc, &io, &dispatch)?;
                if has_next {
                    if !sel_next {
                        encode_layer_pre_moe(
                            inner,
                            enc,
                            &inner.layers[l + 1],
                            &states[l + 1],
                            ple_conv_state,
                            sc,
                            &io,
                            pos,
                            PreMoeStage::Full,
                        )?;
                    }
                } else if compute_logits {
                    encode_hc_mix(m, enc, hp, &inner.hc_head_buf, &inner.hc_head, sc, &io)?;
                    m.encode_matvec(
                        enc,
                        &inner.output_buf,
                        0,
                        inner.output_type,
                        hp.n_vocab,
                        hp.n_embd,
                        io.hc_mixed,
                        &sc.logits,
                    )?;
                }
                Ok(())
            })?;
            if has_next {
                finish_pre_moe(inner, states, ple_conv_state, sc, host, l + 1, sel_next, [(pos, io)])?;
            }
        }

        Ok(())
    }

    /// Layer-by-layer batched prefill with cross-token expert deduplication.
    ///
    /// Processes `chunk_tokens` (`1..=PREFILL_CHUNK`) one layer at a time:
    /// 1. Encodes all tokens' Pre-MoE (PLE + causal GDN/QSA + HC + Router + Shared Expert)
    ///    in a single Metal command buffer.
    /// 2. Deduplicates all top-k MoE experts across the entire chunk for layer `l`, fetching
    ///    every unique expert at most once in a single parallel NVMe burst (eliminating
    ///    48-layer cyclic LRU thrashing).
    /// 3. Pipelines layer `l` Post-MoE + layer `l+1` Pre-MoE for all tokens in one command
    ///    buffer (1 GPU sync per layer instead of `chunk_len` syncs per layer).
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_chunk(
        inner: &Qwen4EngineInner,
        states: &[LayerRuntimeState],
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        batch: &PrefillBatchScratch,
        host: &mut IdxHost,
        token_history_before: &[i64],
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
        let hp = &inner.hparams;
        let n_layer = inner.layers.len();
        let cache_cap = inner.expert_cache.capacity();
        let last_pos = start_pos + b as u32 - 1;
        let tokens = move || (0..b).map(move |t| (start_pos + t as u32, batch.io(t)));
        // A layer whose indexer picks cells for the chunk's last token runs token by token
        // (host round trip per token); otherwise the whole chunk is encoded at once.
        let host_select = |l: usize| needs_host_select(inner, &inner.layers[l], last_pos);
        let encode_pre_moe_all = |enc: &metal::ComputeCommandEncoderRef, l: usize| -> Result<()> {
            for (pos, io) in tokens() {
                encode_layer_pre_moe(inner, enc, &inner.layers[l], &states[l], ple_conv_state, sc, &io, pos, PreMoeStage::Full)?;
            }
            Ok(())
        };
        let encode_logits = |enc: &metal::ComputeCommandEncoderRef| -> Result<()> {
            let last_io = batch.io(b - 1);
            encode_hc_mix(m, enc, hp, &inner.hc_head_buf, &inner.hc_head, sc, &last_io)?;
            m.encode_matvec(enc, &inner.output_buf, 0, inner.output_type, hp.n_vocab, hp.n_embd, last_io.hc_mixed, &sc.logits)
        };

        // 1. Pre-load PLE 51B n-gram embeddings for every token in this chunk (1.44 KB/tok)
        if inner.ple_table_info.is_some() {
            let mut hist = Vec::with_capacity(token_history_before.len() + b);
            hist.extend_from_slice(token_history_before);
            for (t, &tok_id) in chunk_tokens.iter().enumerate() {
                hist.push(tok_id as i64);
                load_ple_embedding_for_token(inner, &hist, &batch.ple_emb[t])?;
            }
        }

        // 2. Kick off: Embed + HC repeat + Layer 0 Pre-MoE for all B tokens in 1 command buffer
        let sel0 = host_select(0);
        run_commands(m, |enc| {
            for (t, &tok_id) in chunk_tokens.iter().enumerate() {
                m.encode_embed(enc, inner.tok_embd_type, &inner.tok_embd_buf, &sc.tok_x, tok_id, hp.n_embd, 1.0)?;
                m.encode_hc_init(enc, &sc.tok_x, &batch.res_hc[t], hp.n_embd, hp.hc);
            }
            if !sel0 {
                encode_pre_moe_all(enc, 0)?;
            }
            Ok(())
        })?;
        finish_pre_moe(inner, states, ple_conv_state, sc, host, 0, sel0, tokens())?;

        // 3. Layer-by-layer deduplicated MoE + pipelined next-layer Pre-MoE
        let mut selected_per_tok: Vec<Vec<(usize, f32)>> = Vec::with_capacity(b);
        let mut seen_exp = vec![false; hp.n_expert];
        let mut unique_keys: Vec<ExpertKey> = Vec::with_capacity(hp.n_expert);
        let mut slot_lut: Vec<Option<(usize, SlotTensorOffsets)>> = vec![None; hp.n_expert];
        let mut dispatch: Vec<(usize, SlotTensorOffsets, f32)> = Vec::with_capacity(hp.n_expert_used);

        for l in 0..n_layer {
            let layer = &inner.layers[l];
            let has_next = l + 1 < n_layer;
            let sel_next = has_next && host_select(l + 1);
            selected_per_tok.clear();
            seen_exp.fill(false);
            unique_keys.clear();

            for logits in batch.router_logits.iter().take(b) {
                let sel = select_topk_softmax(shared_f32(logits, hp.n_expert), hp.n_expert_used);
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
                // Fast path: 1 parallel NVMe burst + 1 pipelined Metal command buffer for the layer.
                let resolved = inner.expert_cache.fetch_experts_batch(&unique_keys)?;
                slot_lut.fill(None);
                for r in &resolved {
                    slot_lut[r.key.expert as usize] = Some((r.slot_idx, r.offsets));
                }

                run_commands(m, |enc| {
                    for (t, sel) in selected_per_tok.iter().enumerate() {
                        dispatch.clear();
                        for &(e, w) in sel {
                            if let Some((slot_idx, offsets)) = slot_lut[e] {
                                dispatch.push((slot_idx, offsets, w));
                            }
                        }
                        encode_layer_post_moe(inner, enc, layer, sc, &batch.io(t), &dispatch)?;
                    }
                    if has_next {
                        if !sel_next {
                            encode_pre_moe_all(enc, l + 1)?;
                        }
                    } else if compute_logits {
                        encode_logits(enc)?;
                    }
                    Ok(())
                })?;
            } else {
                // Sub-batch fallback for very small VRAM cache budgets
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

                    run_commands(m, |enc| {
                        for (t, sel) in selected_per_tok.iter().enumerate().take(sub_end).skip(sub_start) {
                            dispatch.clear();
                            for &(e, w) in sel {
                                if let Some((slot_idx, offsets)) = slot_lut[e] {
                                    dispatch.push((slot_idx, offsets, w));
                                }
                            }
                            encode_layer_post_moe(inner, enc, layer, sc, &batch.io(t), &dispatch)?;
                        }
                        Ok(())
                    })?;
                    sub_start = sub_end;
                }

                // After all sub-batches finish Post-MoE for layer l, run next layer Pre-MoE or logits
                if (has_next && !sel_next) || (!has_next && compute_logits) {
                    run_commands(m, |enc| if has_next { encode_pre_moe_all(enc, l + 1) } else { encode_logits(enc) })?;
                }
            }
            if has_next {
                finish_pre_moe(inner, states, ple_conv_state, sc, host, l + 1, sel_next, tokens())?;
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

    fn format_qwen_chatml(req: &CanonicalRequest) -> String {
        let mut out = String::new();
        if !req.system.is_empty() {
            let sys: Vec<&str> = req.system.iter().map(|b| b.text.as_str()).collect();
            out.push_str("<|im_start|>system\n");
            out.push_str(&sys.join("\n\n"));
            out.push_str("<|im_end|>\n");
        }
        for msg in &req.messages {
            let role = match msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            out.push_str(&format!("<|im_start|>{role}\n"));
            for p in &msg.parts {
                match p {
                    ContentPart::Text { text } => out.push_str(text),
                    ContentPart::ToolResult { content, .. } => out.push_str(content),
                    ContentPart::ToolUse { name, arguments, .. } => {
                        out.push_str(&format!("<tool_call>{{\"name\":\"{name}\",\"arguments\":{arguments}}}</tool_call>"));
                    }
                    ContentPart::Image { .. } => {}
                }
            }
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        if req.sampling.non_thinking {
            out.push_str("<think>\n\n</think>\n\n");
        }
        out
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
        let inv_t = (1.0 / temperature) as f32;
        let mut indexed: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v.is_finite())
            .map(|(i, &v)| (i, v))
            .collect();
        let k = 20.min(indexed.len());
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

    fn worker_loop(inner: Arc<Qwen4EngineInner>, rx: std::sync::mpsc::Receiver<GenJob>) {
        let (states, ple_conv_state) = alloc_runtime_states(&inner);
        let scratch = alloc_scratch(&inner);
        let mut idx_host = IdxHost::new(inner.layers.len());

        while let Ok(job) = rx.recv() {
            let err_tx = job.tx.clone();
            let req_id = job.req.request_id.clone();
            let req_model = job.req.model.clone();
            let lane_str = match job.req.priority {
                PriorityLane::Interactive => "interactive",
                PriorityLane::Batch => "batch",
            };
            let t0 = Instant::now();
            reset_runtime_states(&states, &ple_conv_state);
            idx_host.reset();
            if let Err(err) = execute_request(&inner, &states, &ple_conv_state, &scratch, &mut idx_host, job.req, job.tx) {
                warn!("Qwen4Exp NVMe-MoE error: {err:#}");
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

    fn execute_request(
        inner: &Qwen4EngineInner,
        states: &[LayerRuntimeState],
        ple_conv_state: &Option<Buffer>,
        sc: &Qwen4Scratch,
        host: &mut IdxHost,
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    ) -> Result<()> {
        let req_started = Instant::now();
        let lane_str = match req.priority {
            PriorityLane::Interactive => "interactive",
            PriorityLane::Batch => "batch",
        };
        let prompt = if inner.hparams.qwen4_template { format_qwen4(&req) } else { format_qwen_chatml(&req) };
        tracing::debug!(%prompt, "qwen4exp prompt");
        let vocab = inner.vocab_model.vocab();
        let prompt_tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        if prompt_tokens.is_empty() {
            bail!("Prompt kosong setelah tokenisasi");
        }
        let max_ctx = inner.hparams.max_ctx as usize;
        if prompt_tokens.len() + 1 >= max_ctx {
            bail!("context_length_exceeded");
        }

        let input_count = prompt_tokens.len() as u64;
        let available_out = max_ctx.saturating_sub(prompt_tokens.len() + 1).max(1);
        let max_new = (req.sampling.max_tokens.unwrap_or(512) as usize).min(available_out);

        inner.telemetry.mark_slot_reading(0, &req.request_id, &req.model, lane_str, input_count, 0);
        let _ = tx.send(Ok(CanonicalStreamEvent::Start {
            id: req.request_id.clone(),
            model: req.model.clone(),
        }));

        let mut token_history: Vec<i64> = Vec::with_capacity(prompt_tokens.len() + max_new);
        let prefill_t0 = Instant::now();
        if prompt_tokens.len() == 1 {
            let tok = prompt_tokens[0];
            token_history.push(tok.0 as i64);
            forward_token(
                inner,
                states,
                ple_conv_state,
                sc,
                host,
                &token_history,
                tok.0 as u32,
                0,
                true,
            )?;
            let secs = prefill_t0.elapsed().as_secs_f64().max(0.001);
            inner.telemetry.update_slot_prefill(0, 1, 1.0 / secs);
            inner.telemetry.update_expert_cache(inner.expert_cache.stats());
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
                    states,
                    ple_conv_state,
                    sc,
                    &batch,
                    host,
                    &token_history,
                    chunk,
                    start_pos as u32,
                    is_last_chunk,
                    prefill_t0,
                )?;
                for &tok_id in chunk {
                    token_history.push(tok_id as i64);
                }
                start_pos = end_pos;
            }
            let done = prompt_u32.len() as u64;
            let secs = prefill_t0.elapsed().as_secs_f64().max(0.001);
            inner.telemetry.update_slot_prefill(0, done, done as f64 / secs);
            inner.telemetry.update_expert_cache(inner.expert_cache.stats());
        }
        let prefill_ms = req_started.elapsed().as_millis() as u64;

        let temperature = req.sampling.temperature.unwrap_or(0.2);
        let top_p = req.sampling.top_p.unwrap_or(0.95);
        let mut rng: u64 = 0x517cc1b727220a95 ^ (req_started.elapsed().as_nanos() as u64);
        // The Qwen4 prompt already opens `<think>` when reasoning is on, so output starts inside it.
        let mut parser = if inner.hparams.qwen4_template && !req.sampling.non_thinking && !qwen4_continues_assistant(&req) {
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
            inner.telemetry.update_expert_cache(inner.expert_cache.stats());

            let valid_len = match std::str::from_utf8(&utf8_buf) {
                Ok(_) => utf8_buf.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid_len > 0 {
                let text = String::from_utf8_lossy(&utf8_buf[..valid_len]).to_string();
                utf8_buf.drain(..valid_len);
                accumulated.push_str(&text);
                if req.sampling.stop.iter().any(|s| !s.is_empty() && accumulated.ends_with(s)) {
                    stop_reason = StopReason::StopSequence;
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
            token_history.push(next_id as i64);
            forward_token(
                inner,
                states,
                ple_conv_state,
                sc,
                host,
                &token_history,
                next_id,
                cur_pos,
                true,
            )?;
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
            "Qwen4Exp NVMe-MoE request selesai"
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
        inner.telemetry.mark_slot_idle(0, input_count + output_count, Some(&req.prefix_hash));
        let _ = tx.send(Ok(CanonicalStreamEvent::Usage(UsageStats {
            input_tokens: input_count,
            output_tokens: output_count,
            cached_input_tokens: 0,
        })));
        let _ = tx.send(Ok(CanonicalStreamEvent::Done { stop_reason }));
        Ok(())
    }

    impl InferenceBackend for Qwen4ExpNvmeBackend {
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
                    .map_err(|_| anyhow!("Worker qwen4exp tidak aktif"))?;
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
                        "arch={}, shards={}, experts_cached={}/{}, vram_cache_gb={:.2}, hit={:.1}%, direct_io={}, resident_gb={:.2}, lazy_engram_gb={:.2}, ctx={}",
                        inner.plan.arch,
                        inner.plan.shard_paths.len(),
                        ec.cached_experts,
                        ec.capacity_experts,
                        ec.vram_budget_mb / 1024.0,
                        ec.hit_rate_pct,
                        ec.direct_io_enabled,
                        inner.plan.resident_bytes as f64 / 1_073_741_824.0,
                        inner.plan.lazy_table_bytes as f64 / 1_073_741_824.0,
                        inner.hparams.max_ctx,
                    )),
                }
            })
        }
    }
}

#[cfg(all(target_os = "macos", feature = "native"))]
pub use imp::Qwen4ExpNvmeBackend;
