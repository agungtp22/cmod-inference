//! Qwen3.8-Flash-Next (`qwen4exp`) NVMe-MoE engine for NVIDIA GPUs (CUDA).
//!
//! Same model graph as the Metal engine in `qwen4exp.rs` (hyper-connections, PLE n-gram lookup,
//! Gated DeltaNet + Qwen sparse attention, 10-of-N MoE streamed from NVMe), driven through
//! `CudaMoeDevice`. Differences from the Metal engine:
//!
//! * **Multi-GPU pipeline split.** Layers are cut into contiguous ranges (see `placement.rs`);
//!   each GPU holds the resident weights, recurrent/KV state, scratch and expert cache for its own
//!   layers. Only the `hc * n_embd` residual stream crosses GPUs at a range boundary (via host).
//!   Token embedding lives on the first GPU, the output head on the last.
//! * **Continuous batching.** Up to `--slots` requests run at once. Each forward step carries
//!   one decode row per generating sequence plus prompt chunks (up to `STEP_ROWS` rows): weight
//!   matvecs are batched over the rows, stateful ops (conv, recurrent, KV, attention) run per row.
//! * Expert slots live in device memory and are uploaded on cache miss (no unified memory).
//! * **MTP speculative decoding** (`--mtp`, `--draft-max N`): the sidecar GGUF's next-token block
//!   drafts N tokens per sequence; the next step feeds the last token plus the drafts as rows and
//!   keeps samples while they match (exact for any temperature). Recurrent / conv states keep
//!   `1 + N` copies per sequence so a partial accept needs no rollback copy. On 5080 + 3090:
//!   decode 160 -> ~181 tok/s with N = 1 (~74% of drafts accepted on English and Indonesian prose).

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
mod imp {
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::pin::Pin;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use cudarc::driver::CudaSlice;
    use half::f16;
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::token::LlamaToken;
    use tokio::sync::mpsc;
    use tracing::{debug, error, info, warn};

    use crate::backend::nvme_moe::qwen4exp_common::{
        dequant_ple_row, format_qwen4, format_qwen4_media, is_qwen4_template, qwen4_continues_assistant, qwen4_request_images,
        pick_pair, script, IndexerParams, IndexerState, LayerPack,
    };
    use crate::backend::nvme_moe::vision::{MmPrompt, MEDIA_MARKER};
    #[cfg(feature = "multimodal")]
    use crate::backend::nvme_moe::vision::VisionEncoder;
    /// The mmproj encoder (vision input), when built with `multimodal`.
    #[cfg(feature = "multimodal")]
    type Vision = Arc<VisionEncoder>;
    #[cfg(not(feature = "multimodal"))]
    type Vision = ();

    use crate::backend::nvme_moe::cache::{ExpertCacheStats, ExpertKey, NvmeExpertCache, SlotTensorOffsets};
    use crate::backend::nvme_moe::cuda::{
        at, logits_topk_cand_len, At, CudaMoeDevice, DevAddr, KvPages, PinnedBuf, RopePos, PinnedF32, RoutedExperts,
        ShexpFused, LOGITS_TOPK,
    };
    use crate::backend::nvme_moe::gguf::{ExpertStorageLayout, GgmlType, GgufIndex, GgufTensorInfo, MoeModelPlan, TensorSliceRef};
    use crate::backend::nvme_moe::placement::{self, Assignment, GpuOrder, LayerSplit};
    use crate::backend::nvme_moe::{resolve_candidates, BenchGpuOptions};
    use crate::backend::parser::NativeOutputParser;
    use crate::backend::{BackendHealth, EventStream, InferenceBackend};
    use crate::config::BackendConfig;
    use crate::ir::{
        CanonicalRequest, CanonicalResponse, CanonicalStreamEvent, CanonicalToolCall, ContentPart,
        PriorityLane, Role, StopReason, UsageStats,
    };
    use crate::telemetry::{make_request_record, TelemetryStore};

    const RESIDENT_ALIGN: usize = 256;
    /// Extra per-GPU VRAM assumed for scratch buffers, logits and allocator slack.
    const SCRATCH_SLACK_BYTES: usize = 96 << 20;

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
            /// QSA lightning indexer (absent in GGUFs without indexer tensors: dense attention).
            indexer: Option<QsaIndexerRefs>,
        },
    }

    struct QsaIndexerRefs {
        q_proj: TensorRef,
        k_proj: TensorRef,
        q_norm: TensorRef,
        k_norm: TensorRef,
    }

    struct Qwen4LayerResident {
        layer_idx: usize,
        /// Index into `Qwen4EngineInner::gpus`.
        gpu: usize,
        buf: CudaSlice<u8>,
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
        /// `n_copies` copies of each state back to back (see `SeqState::cur`).
        Gdn {
            conv_state: CudaSlice<f32>,
            ssm_state: CudaSlice<f32>,
        },
        /// KV lives in the layer's shared pool (`Qwen4EngineInner::kv_pool`).
        Qsa,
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
        /// Pages of the shared KV pool of each QSA layer (`KV_PAGE` cells each, see `KvAlloc`).
        kv_pages: u32,
        // GDN
        ssm_d_conv: u32,
        ssm_d_inner: u32,
        ssm_d_state: u32,
        ssm_n_group: u32,
        ssm_dt_rank: u32,
        // PLE n-gram
        ple_ngram_size: usize,
        ple_heads_per_ngram: usize,
        ple_head_dim: usize,
        ple_conv_kernel: u32,
        ple_eos_token_id: i64,
        /// Token id of image tokens (0: none).
        image_token_id: u32,
        /// Packed M-RoPE sections (0: plain RoPE), see `RopePos`.
        rope_sect: u32,
        ple_layer_multipliers: Vec<u64>,
        ple_head_vocab_sizes: Vec<u64>,
        ple_head_offsets: Vec<u64>,
        /// GGUF ships the Qwen4 chat template (system effort line, `<think>` opened by the prompt).
        qwen4_template: bool,
        /// QSA lightning-indexer shape, when the GGUF has indexer tensors.
        indexer: Option<IndexerParams>,
    }

    /// Rows (tokens) one forward step can carry: decode rows of every active sequence plus a
    /// chunk of one or more prompts being prefilled.
    const STEP_ROWS: usize = 512;
    /// Sequence groups whose steps are in flight at the same time (with the layers split over
    /// two GPUs, one group's step runs on one GPU while the other's runs on the other).
    const N_GROUPS: usize = 2;
    /// Consecutive rows of one sequence from which the GDN state update runs as one launch.
    const GDN_MULTI_MIN: usize = 8;
    /// Rows of the step buffers: one `STEP_ROWS` region per group.
    const BUF_ROWS: usize = STEP_ROWS * N_GROUPS;
    /// KV cells per page of the shared KV pool (`1 << KV_PAGE_SHIFT`).
    const KV_PAGE_SHIFT: u32 = 8;
    const KV_PAGE: usize = 1 << KV_PAGE_SHIFT;

    /// Pages of the shared KV pool. Sequences take pages as they grow, so one sequence can use the
    /// whole context while short ones share the pool. Default: room for `max_ctx` tokens, and at
    /// least for every slot holding 32K (the memory of the old fixed 32K-per-slot cache);
    /// `CMOD_QWEN4_KV_POOL_TOKENS` overrides. Always enough for one full-context sequence.
    fn kv_pool_pages(max_ctx: u32, n_slots: usize) -> u32 {
        let ctx = max_ctx as usize;
        let tokens = std::env::var("CMOD_QWEN4_KV_POOL_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| ctx.max(n_slots * ctx.min(32_768)));
        // + 1 page: a sequence may reserve cells a little past its last position (MTP drafts).
        (tokens.max(ctx).div_ceil(KV_PAGE) + 1) as u32
    }

    /// KV cache quantization mode (`CMOD_KV_Q8`):
    /// - `"0"` / `"f16"`: FP16 on every GPU
    /// - `"hybrid"`: Q8_0 on GPUs with <= 20 GiB free VRAM and FP16 on larger GPUs / MTP
    /// - default (`"1"` / `"all"` / `"q8"`): Q8_0 on every GPU (~47% smaller KV pool, ~2x KV
    ///   bandwidth at long context, with measured identical MTP acceptance).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum KvQ8Mode {
        Off,
        All,
        Hybrid,
    }
    fn kv_q8_mode() -> KvQ8Mode {
        static V: std::sync::OnceLock<KvQ8Mode> = std::sync::OnceLock::new();
        *V.get_or_init(|| match std::env::var("CMOD_KV_Q8").ok().as_deref().map(str::trim) {
            Some("0") | Some("f16") | Some("false") => KvQ8Mode::Off,
            Some("hybrid") => KvQ8Mode::Hybrid,
            _ => KvQ8Mode::All,
        })
    }
    fn gpu_uses_kv_q8(hp: &Qwen4Hparams, gpu_free_mb: usize, is_mtp: bool) -> bool {
        if hp.head_dim % 32 != 0 {
            return false;
        }
        match kv_q8_mode() {
            KvQ8Mode::Off => false,
            KvQ8Mode::All => true,
            KvQ8Mode::Hybrid => !is_mtp && gpu_free_mb < 20_000,
        }
    }

    /// Bytes of one layer's KV pool (K and V, Q8_0 or F16).
    fn kv_pool_bytes_for(hp: &Qwen4Hparams, q8: bool) -> usize {
        let cells = (hp.kv_pages as usize) * KV_PAGE * (hp.n_head_kv as usize);
        let hd = hp.head_dim as usize;
        if q8 && hd % 32 == 0 {
            2 * cells * (hd + (hd / 32) * 2)
        } else {
            2 * cells * hd * 2
        }
    }

    /// Logical pages of one sequence's page table (covers `max_ctx` cells).
    fn kv_max_pages(hp: &Qwen4Hparams) -> usize {
        (hp.max_ctx as usize).div_ceil(KV_PAGE) + 1
    }

    /// Per-row sizes (floats) of the step buffers.
    #[derive(Clone, Copy)]
    struct RowDims {
        embd: usize,
        hc: usize,
        hc_dim: usize,
        hc_lr: usize,
        qkv_ch: usize,
        d_inner: usize,
        dt_rank: usize,
        q_dim: usize,
        kv_dim: usize,
        n_expert: usize,
        ff_sh: usize,
        idx_q: usize,
        idx_hd: usize,
        max_sel: usize,
        n_vocab: usize,
    }

    impl RowDims {
        fn new(hp: &Qwen4Hparams) -> Self {
            Self {
                embd: hp.n_embd as usize,
                hc: hp.hc as usize,
                hc_dim: (hp.n_embd * hp.hc) as usize,
                hc_lr: hp.hc_lr as usize,
                qkv_ch: (hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner) as usize,
                d_inner: hp.ssm_d_inner as usize,
                dt_rank: hp.ssm_dt_rank as usize,
                q_dim: (hp.n_head * hp.head_dim) as usize,
                kv_dim: (hp.n_head_kv * hp.head_dim) as usize,
                n_expert: hp.n_expert,
                ff_sh: hp.n_ff_shared as usize,
                idx_q: hp.indexer.map_or(1, |p| p.n_head * p.head_dim),
                idx_hd: hp.indexer.map_or(1, |p| p.head_dim),
                max_sel: hp.indexer.map_or(1, |p| p.max_selected()),
                n_vocab: hp.n_vocab as usize,
            }
        }

        /// Stream-local phase-union floats per row (`STEP_ROWS` rows; PLE, GDN, QSA, and FFN are
        /// mutually exclusive within one layer on a single in-order CUDA stream).
        fn phase_scratch_floats_per_row(&self) -> usize {
            let ple = self.hc_dim * 6 + self.embd;
            let gdn = self.qkv_ch * 2 + self.d_inner * 3 + self.dt_rank * 2;
            let qsa = self.q_dim * 5 + self.kv_dim * 2 + self.idx_q + self.idx_hd + self.max_sel;
            let ffn = self.n_expert + self.embd * 2 + self.ff_sh * 3 + 1;
            ple.max(gdn).max(qsa).max(ffn)
        }

        /// Total bytes of step buffers per GPU (cross-group buffers use `BUF_ROWS`; stream-local
        /// per-layer buffers use `STEP_ROWS` with phase aliasing, saving ~470 MB per GPU).
        fn step_buf_bytes(&self) -> usize {
            let cross_group = (self.embd * 2 + self.hc_dim) * BUF_ROWS;
            let hc_local = (self.hc_dim * 2 + self.hc_lr + self.embd * 2 + self.hc) * STEP_ROWS;
            let phase = self.phase_scratch_floats_per_row() * STEP_ROWS;
            (cross_group + hc_local + phase) * 4
        }

        /// Bytes per logits row (output head input, logits, top-k candidates).
        fn bytes_per_logits_row(&self) -> usize {
            (self.embd + self.n_vocab + logits_topk_cand_len(self.n_vocab as u32) * 2 + LOGITS_TOPK * 2) * 4
        }
    }

    /// Per-GPU buffers for one forward step.
    /// - `tok_x`, `res_hc`, `ple_emb` hold `BUF_ROWS` (both in-flight groups simultaneously).
    /// - `hc_*`, `blk_out`, and `phase_scratch` are stream-local to a single layer call (`STEP_ROWS`
    ///   rows, always starting at offset 0 — improves L2 locality and frees ~470 MB VRAM/GPU so
    ///   smaller-VRAM faster GPUs like RTX 5080 can host more layers).
    struct StepBufs {
        d: RowDims,
        tok_x: CudaSlice<f32>,
        res_hc: CudaSlice<f32>,
        ple_emb: CudaSlice<f32>,
        hc_xn: CudaSlice<f32>,
        hc_lo: CudaSlice<f32>,
        hc_gate: CudaSlice<f32>,
        hc_mixed: CudaSlice<f32>,
        hc_inject: CudaSlice<f32>,
        blk_out: CudaSlice<f32>,
        /// Aliased pool for mutually-exclusive per-layer phases (PLE | GDN | QSA+indexer | FFN+shexp).
        phase_scratch: CudaSlice<f32>,
        /// Output head (used on the last GPU): input rows, logits and top-k for `logit_rows` rows.
        out_x: CudaSlice<f32>,
        logits: CudaSlice<f32>,
        topk_cand_v: CudaSlice<f32>,
        topk_cand_i: CudaSlice<u32>,
        topk_v: CudaSlice<f32>,
        topk_i: CudaSlice<u32>,
    }

    impl StepBufs {
        fn new(m: &CudaMoeDevice, hp: &Qwen4Hparams, _n_layer: usize, logit_rows: usize) -> Result<Self> {
            let d = RowDims::new(hp);
            let fb = |n: usize| m.alloc_f32(n * BUF_ROWS);
            let fs = |n: usize| m.alloc_f32(n * STEP_ROWS);
            let lr = logit_rows.max(1);
            let cand = logits_topk_cand_len(d.n_vocab as u32);
            Ok(Self {
                d,
                tok_x: fb(d.embd)?,
                res_hc: fb(d.hc_dim)?,
                ple_emb: fb(d.embd)?,
                hc_xn: fs(d.hc_dim)?,
                hc_lo: fs(d.hc_lr)?,
                hc_gate: fs(d.hc_dim)?,
                hc_mixed: fs(d.embd)?,
                hc_inject: fs(d.hc)?,
                blk_out: fs(d.embd)?,
                phase_scratch: fs(d.phase_scratch_floats_per_row())?,
                out_x: m.alloc_f32(lr * d.embd)?,
                logits: m.alloc_f32(lr * d.n_vocab)?,
                topk_cand_v: m.alloc_f32(lr * cand)?,
                topk_cand_i: m.alloc_u32(lr * cand)?,
                topk_v: m.alloc_f32(lr * LOGITS_TOPK)?,
                topk_i: m.alloc_u32(lr * LOGITS_TOPK)?,
            })
        }
    }

    /// Address of row `t` of a `[rows × dim]` buffer of 4-byte elements (f32 / u32).
    fn row(buf: &impl DevAddr, t: usize, dim: usize) -> At {
        At(buf.addr() + (t * dim * 4) as u64)
    }

    /// The step buffers seen from row `r0` on: a micro-batch writes only its own rows, so two
    /// micro-batches can be in flight on different GPUs at once.
    struct StepView {
        d: RowDims,
        tok_x: At,
        res_hc: At,
        hc_xn: At,
        hc_lo: At,
        hc_gate: At,
        hc_mixed: At,
        hc_inject: At,
        ple_emb: At,
        ple_key: At,
        ple_key_n: At,
        ple_q_n: At,
        ple_val: At,
        ple_gated: At,
        ple_normed: At,
        ple_conv_out: At,
        gdn_qkv: At,
        gdn_qkv_conv: At,
        gdn_z: At,
        gdn_beta: At,
        gdn_alpha: At,
        gdn_raw: At,
        gdn_normed: At,
        qsa_q_full: At,
        qsa_q: At,
        qsa_gate: At,
        qsa_k: At,
        qsa_v: At,
        qsa_attn_tmp: At,
        blk_out: At,
        router_logits: At,
        moe_out: At,
        sh_gate: At,
        sh_up: At,
        sh_mid: At,
        sh_down: At,
        sh_scalar: At,
        idx_q: At,
        idx_k: At,
        idx_sel: At,
    }

    impl StepView {
        /// Indexer keys of the active QSA layer (stream-local to `encode_indexer_rows`).
        fn idx_k_layer(&self, _l: usize) -> At {
            self.idx_k
        }
    }

    impl StepBufs {
        fn view(&self, r0: usize) -> StepView {
            let d = self.d;
            let v = |b: &CudaSlice<f32>, dim: usize| at(b, r0 * dim);
            let s0 = |b: &CudaSlice<f32>| At(b.addr());
            let pool = self.phase_scratch.addr();
            let sub = |off_rows: &mut usize, dim: usize| -> At {
                let a = At(pool + (*off_rows * STEP_ROWS * 4) as u64);
                *off_rows += dim;
                a
            };
            // Phase 0 (PLE): mutually exclusive with GDN, QSA, and FFN.
            let mut p = 0usize;
            let ple_key = sub(&mut p, d.hc_dim);
            let ple_key_n = sub(&mut p, d.hc_dim);
            let ple_q_n = sub(&mut p, d.hc_dim);
            let ple_val = sub(&mut p, d.embd);
            let ple_gated = sub(&mut p, d.hc_dim);
            let ple_normed = sub(&mut p, d.hc_dim);
            let ple_conv_out = sub(&mut p, d.hc_dim);
            // Phase 2a (GDN): mutually exclusive with PLE, QSA, and FFN.
            let mut g = 0usize;
            let gdn_qkv = sub(&mut g, d.qkv_ch);
            let gdn_qkv_conv = sub(&mut g, d.qkv_ch);
            let gdn_z = sub(&mut g, d.d_inner);
            let gdn_beta = sub(&mut g, d.dt_rank);
            let gdn_alpha = sub(&mut g, d.dt_rank);
            let gdn_raw = sub(&mut g, d.d_inner);
            let gdn_normed = sub(&mut g, d.d_inner);
            // Phase 2b (QSA + indexer): mutually exclusive with PLE, GDN, and FFN.
            let mut q = 0usize;
            let qsa_q_full = sub(&mut q, 2 * d.q_dim);
            let qsa_q = sub(&mut q, d.q_dim);
            let qsa_gate = sub(&mut q, d.q_dim);
            let qsa_k = sub(&mut q, d.kv_dim);
            let qsa_v = sub(&mut q, d.kv_dim);
            let qsa_attn_tmp = sub(&mut q, d.q_dim);
            let idx_q = sub(&mut q, d.idx_q);
            let idx_k = sub(&mut q, d.idx_hd);
            let idx_sel = sub(&mut q, d.max_sel);
            // Phase 4 (FFN / router / shared expert): mutually exclusive with PLE, GDN, and QSA.
            let mut f = 0usize;
            let router_logits = sub(&mut f, d.n_expert);
            let moe_out = sub(&mut f, d.embd);
            let sh_gate = sub(&mut f, d.ff_sh);
            let sh_up = sub(&mut f, d.ff_sh);
            let sh_mid = sub(&mut f, d.ff_sh);
            let sh_down = sub(&mut f, d.embd);
            let sh_scalar = sub(&mut f, 1);
            StepView {
                d,
                tok_x: v(&self.tok_x, d.embd),
                res_hc: v(&self.res_hc, d.hc_dim),
                hc_xn: s0(&self.hc_xn),
                hc_lo: s0(&self.hc_lo),
                hc_gate: s0(&self.hc_gate),
                hc_mixed: s0(&self.hc_mixed),
                hc_inject: s0(&self.hc_inject),
                ple_emb: v(&self.ple_emb, d.embd),
                ple_key,
                ple_key_n,
                ple_q_n,
                ple_val,
                ple_gated,
                ple_normed,
                ple_conv_out,
                gdn_qkv,
                gdn_qkv_conv,
                gdn_z,
                gdn_beta,
                gdn_alpha,
                gdn_raw,
                gdn_normed,
                qsa_q_full,
                qsa_q,
                qsa_gate,
                qsa_k,
                qsa_v,
                qsa_attn_tmp,
                blk_out: s0(&self.blk_out),
                router_logits,
                moe_out,
                sh_gate,
                sh_up,
                sh_mid,
                sh_down,
                sh_scalar,
                idx_q,
                idx_k,
                idx_sel,
            }
        }
    }

    /// One GPU of the pipeline: compute device, its own expert cache, and scratch.
    struct GpuCtx {
        ordinal: usize,
        assignment: Assignment,
        dev: CudaMoeDevice,
        cache: NvmeExpertCache,
        bufs: StepBufs,
        /// Staging for asynchronous residual hops out of this GPU (`BUF_ROWS × hc_dim`).
        hop_pin: PinnedF32,
        /// Indexer block scores of the row being selected (`max_blocks` entries).
        idx_scores: CudaSlice<f32>,
        /// Set when every expert of this GPU's layers is resident: experts are picked and run
        /// on the GPU (no host round trip per layer).
        routed: Option<RoutedExperts>,
        /// Number of leading owned layers packed directly in per-layer VRAM buffers (`_packed_bufs`).
        /// `0` = fixed-slot cache mode; `own.len()` = all layers packed (staging pool released after preload);
        /// `1..own.len()` = hybrid per-layer offload (packed layers use GPU routing + CUDA graphs,
        /// remaining overflow layers share the leftover VRAM as a dedicated LRU cache, MTP stays active).
        packed_layers: usize,
        /// Batched token-id upload buffers (`BUF_ROWS`, one region per group) for `embed_rows`.
        tok_ids_dev: CudaSlice<u32>,
        tok_ids_pin: PinnedBuf<u32>,
    }

    /// Shared KV pool storage for one QSA layer (F16 or Q8_0).
    enum KvPool {
        F16(CudaSlice<u16>, CudaSlice<u16>),
        Q8 {
            k: CudaSlice<u8>,
            ks: CudaSlice<u16>,
            v: CudaSlice<u8>,
            vs: CudaSlice<u16>,
        },
    }

    /// The MTP (multi-token prediction) block of the sidecar GGUF, on one GPU: from the trunk's
    /// last residual `h` at position p and the token at p+1 it predicts the token at p+2. Runs as
    /// global layer `n_layer` (QSA attention + MoE) between an input projection and its own
    /// hyper-connection head, then the trunk's output matrix.
    struct MtpModel {
        /// Index into `Qwen4EngineInner::gpus`.
        gpu: usize,
        /// The block; its buffer also holds `eh_proj`, `enorm`, `hnorm` and the head mixer.
        layer: Qwen4LayerResident,
        eh_proj: TensorRef,
        enorm: TensorRef,
        hnorm: TensorRef,
        hc_head: HcRefs,
        /// Routed experts `[gate | up | down]`, addressed from the GPU's routing table.
        _experts: CudaSlice<u8>,
        /// Token embedding / output matrix on this GPU when the trunk's live on another one.
        tok_embd: Option<CudaSlice<u8>>,
        output: Option<CudaSlice<u8>>,
        /// Most draft tokens per sequence and verify step.
        n_draft: usize,
        /// Trunk residual rows of each group's last step (`BUF_ROWS × hc_dim`, group regions).
        h_in: CudaSlice<f32>,
        /// Block outputs of the rows that drafted, kept for the next draft pass (`STEP_ROWS × hc_dim`).
        h_keep: CudaSlice<f32>,
        /// Pass scratch: gathered and normed `h`, normed embeddings, `[e ; h_s]` rows.
        h_c: CudaSlice<f32>,
        h_n: CudaSlice<f32>,
        e_n: CudaSlice<f32>,
        cat: CudaSlice<f32>,
        zero_h: CudaSlice<f32>,
    }

    /// Read-only `mmap` of a large lazy host tensor (e.g. `per_layer_token_embd.weight`), backed
    /// by the OS page cache (0 anonymous RAM, zero `pread` syscalls per row).
    struct LazyTableMmap {
        #[cfg(target_os = "linux")]
        base: *mut libc::c_void,
        #[cfg(target_os = "linux")]
        map_len: usize,
        #[cfg(target_os = "linux")]
        data_off: usize,
        #[cfg(target_os = "linux")]
        data_len: usize,
        #[cfg(not(target_os = "linux"))]
        _unused: (),
    }
    // SAFETY: read-only MAP_SHARED mapping is immutable and safe to share across threads.
    unsafe impl Send for LazyTableMmap {}
    unsafe impl Sync for LazyTableMmap {}

    impl LazyTableMmap {
        #[cfg(target_os = "linux")]
        fn open(file: &File, abs_offset: u64, byte_len: u64) -> Option<Self> {
            use std::os::unix::io::AsRawFd;
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
            if page == 0 || byte_len == 0 {
                return None;
            }
            let aligned_off = (abs_offset / page) * page;
            let data_off = (abs_offset - aligned_off) as usize;
            let data_len = usize::try_from(byte_len).ok()?;
            let map_len = data_off.checked_add(data_len)?;
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    aligned_off as libc::off_t,
                )
            };
            if base == libc::MAP_FAILED {
                return None;
            }
            unsafe {
                libc::madvise(base, map_len, libc::MADV_RANDOM);
            }
            Some(Self { base, map_len, data_off, data_len })
        }

        #[cfg(not(target_os = "linux"))]
        fn open(_file: &File, _abs_offset: u64, _byte_len: u64) -> Option<Self> {
            None
        }

        #[inline]
        fn as_slice(&self) -> &[u8] {
            #[cfg(target_os = "linux")]
            unsafe {
                std::slice::from_raw_parts((self.base as *const u8).add(self.data_off), self.data_len)
            }
            #[cfg(not(target_os = "linux"))]
            &[]
        }
    }

    impl Drop for LazyTableMmap {
        fn drop(&mut self) {
            #[cfg(target_os = "linux")]
            unsafe {
                libc::munmap(self.base, self.map_len);
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn mem_available_bytes() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    /// Genuinely warms BOTH the OS page cache AND the process page-table entries (PTEs) for
    /// `ple_mmap` in the background when host RAM has abundant headroom (`MemAvailable >= byte_len
    /// + 8 GiB`, `CMOD_PLE_WARM=0`: off). Issues `MADV_WILLNEED` in 16 MiB chunks and touches 1
    /// byte per 4 KiB page directly through `ple_mmap`, eliminating minor page faults during decode.
    fn spawn_ple_pagecache_warmup(
        mm: Arc<LazyTableMmap>,
        done: Arc<std::sync::atomic::AtomicBool>,
    ) {
        #[cfg(target_os = "linux")]
        {
            let byte_len = mm.data_len as u64;
            if std::env::var("CMOD_PLE_WARM").is_ok_and(|v| v == "0") || byte_len == 0 {
                return;
            }
            let headroom = 8u64 << 30;
            let Some(avail) = mem_available_bytes() else { return };
            if avail < byte_len.saturating_add(headroom) {
                return;
            }
            let _ = std::thread::Builder::new().name("cmod-ple-warm".into()).spawn(move || {
                let t0 = Instant::now();
                let data = mm.as_slice();
                const CHUNK: usize = 16 << 20;
                const AHEAD: usize = 4 * CHUNK;
                let advise = |start: usize, len: usize| {
                    if len == 0 { return; }
                    unsafe {
                        let ptr = data.as_ptr().add(start) as *mut libc::c_void;
                        let aligned = (ptr as usize) & !4095usize;
                        let alen = len + ((ptr as usize) - aligned);
                        libc::madvise(aligned as *mut libc::c_void, alen, libc::MADV_WILLNEED);
                    }
                };
                // Prefetch 64 MiB ahead of the PTE-touch cursor so NVMe I/O pipelines cleanly.
                advise(0, data.len().min(AHEAD));
                let mut off = 0usize;
                let mut acc = 0u8;
                while off < data.len() {
                    let len = (data.len() - off).min(CHUNK);
                    let pf = off + AHEAD;
                    if pf < data.len() {
                        advise(pf, (data.len() - pf).min(CHUNK));
                    }
                    let mut p = off;
                    let end = off + len;
                    while p < end {
                        acc ^= data[p];
                        p += 4096;
                    }
                    off = end;
                }
                std::hint::black_box(acc);
                done.store(true, std::sync::atomic::Ordering::Release);
                tracing::info!(
                    gb = format!("{:.2}", byte_len as f64 / (1u64 << 30) as f64),
                    ms = t0.elapsed().as_millis() as u64,
                    "PLE page-cache + PTE warmup selesai"
                );
                // Keep it resident: other file I/O on the host (builds, sidecar model loads) evicts
                // the table from the page cache, and every evicted n-gram row then costs a major
                // fault on the decode path (measured: 50% resident, +2–3 ms host time per step).
                if !ple_try_mlock(&mm) {
                    let weak = Arc::downgrade(&mm);
                    drop(mm);
                    ple_keep_warm(weak);
                }
            });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (mm, done);
    }

    /// Locks the PLE mapping in RAM (`CMOD_PLE_MLOCK=0`: off). Needs `RLIMIT_MEMLOCK` at least the
    /// table size: for a systemd user service, `LimitMEMLOCK=infinity` in the unit and in the user
    /// manager (`/etc/systemd/system/user@.service.d/`), since the default is 8 MiB.
    #[cfg(target_os = "linux")]
    fn ple_try_mlock(mm: &LazyTableMmap) -> bool {
        if std::env::var("CMOD_PLE_MLOCK").is_ok_and(|v| v == "0") {
            return false;
        }
        let need = mm.map_len as u64;
        let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: valid out-pointer.
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } == 0 && rl.rlim_cur < rl.rlim_max {
            rl.rlim_cur = rl.rlim_max;
            // SAFETY: raising the soft limit up to the hard limit needs no privilege.
            unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &rl) };
        }
        let limit = rl.rlim_max;
        if limit != libc::RLIM_INFINITY && limit < need {
            tracing::warn!(
                limit_mb = limit >> 20,
                need_mb = need >> 20,
                "PLE tidak di-mlock: LimitMEMLOCK terlalu kecil; pakai keep-warm berkala"
            );
            return false;
        }
        // SAFETY: the whole live mapping; locking faults in pages already in the page cache.
        if unsafe { libc::mlock(mm.base, mm.map_len) } != 0 {
            tracing::warn!(err = %std::io::Error::last_os_error(), "PLE mlock gagal; pakai keep-warm berkala");
            return false;
        }
        tracing::info!(gb = format!("{:.2}", need as f64 / (1u64 << 30) as f64), "PLE di-mlock di RAM");
        true
    }

    #[cfg(not(target_os = "linux"))]
    fn ple_try_mlock(_mm: &LazyTableMmap) -> bool {
        false
    }

    /// Without `mlock`: every `CMOD_PLE_KEEPWARM_SECS` (default 120; `0` = off) re-read the pages
    /// of the PLE table that were evicted (`mincore` + `MADV_WILLNEED`) and touch every page, so the
    /// kernel sees them referenced and keeps them on the active list. ~3.7M page reads per pass at
    /// low thread priority. Ends when the engine (the mapping) is dropped.
    #[cfg(target_os = "linux")]
    fn ple_keep_warm(weak: std::sync::Weak<LazyTableMmap>) {
        let secs = std::env::var("CMOD_PLE_KEEPWARM_SECS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(120);
        if secs == 0 {
            return;
        }
        // SAFETY: lowers only this thread's priority (Linux `setpriority` on a thread id).
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            libc::setpriority(libc::PRIO_PROCESS, tid, 10);
        }
        const PAGE: usize = 4096;
        const CHUNK: usize = 16 << 20;
        let headroom = 8u64 << 30;
        let mut resident = vec![0u8; CHUNK / PAGE];
        loop {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            let Some(mm) = weak.upgrade() else { return };
            if mem_available_bytes().is_some_and(|a| a < headroom) {
                continue;
            }
            let t0 = Instant::now();
            let base = mm.base as usize;
            let len = mm.map_len;
            let (mut missing, mut acc) = (0usize, 0u8);
            let mut off = 0usize;
            while off < len {
                let clen = (len - off).min(CHUNK);
                let pages = clen.div_ceil(PAGE);
                // SAFETY: `base + off` is page aligned (mmap base, CHUNK a page multiple) and the
                // range lies inside the live mapping; `resident` holds one byte per page.
                let ok = unsafe { libc::mincore((base + off) as *mut libc::c_void, clen, resident.as_mut_ptr()) } == 0;
                let miss = if ok { resident[..pages].iter().filter(|&&b| b & 1 == 0).count() } else { 0 };
                if miss > 0 {
                    missing += miss;
                    // SAFETY: as above.
                    unsafe { libc::madvise((base + off) as *mut libc::c_void, clen, libc::MADV_WILLNEED) };
                }
                let mut p = 0usize;
                while p < clen {
                    // SAFETY: inside the live read-only mapping.
                    acc ^= unsafe { std::ptr::read_volatile((base + off + p) as *const u8) };
                    p += PAGE;
                }
                off += clen;
            }
            std::hint::black_box(acc);
            if missing > 0 {
                tracing::info!(
                    reread_mb = (missing * PAGE) >> 20,
                    ms = t0.elapsed().as_millis() as u64,
                    "PLE keep-warm: halaman yang tergeser dari page cache dibaca ulang"
                );
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn ple_keep_warm(_weak: std::sync::Weak<LazyTableMmap>) {}

    /// Expert-Parallel (EP=2) runtime state: primary GPU runs all dense layers + experts
    /// `[0, split_e)`, worker GPU runs experts `[split_e, n_expert)` concurrently each layer.
    struct EpCtx {
        primary: usize,
        worker: usize,
        p2p: bool,
        worker_in: CudaSlice<f32>,
        worker_out: CudaSlice<f32>,
        primary_remote_out: CudaSlice<f32>,
        pin_in: PinnedBuf<f32>,
        pin_sel_idx: PinnedBuf<u32>,
        pin_sel_w: PinnedBuf<f32>,
        pin_out: PinnedBuf<f32>,
    }

    struct Qwen4EngineInner {
        /// Sequences decoded concurrently (one KV/recurrent state set each).
        n_slots: usize,
        /// Copies of each recurrent / conv state per sequence (1 + MTP draft tokens).
        n_copies: usize,
        /// Logits rows per group step (`n_slots`; with MTP, `n_slots × n_copies` up to `STEP_ROWS`).
        logit_rows: usize,
        mtp: Option<MtpModel>,
        _llama_backend: LlamaBackend,
        vocab_model: LlamaModel,
        /// `script::token_mask` of every vocabulary token (sampler script filter).
        token_scripts: Vec<u8>,
        /// Sorted Latin-only token IDs (`token_scripts[i] == 0`) for indexed `lm_head` skip.
        latin_vocab_host: Vec<u32>,
        latin_vocab_dev: Option<CudaSlice<u32>>,
        /// Sorted Latin-only token IDs `< mtp_draft_vocab` for indexed MTP head skip.
        latin_mtp_host: Vec<u32>,
        latin_mtp_dev: Option<CudaSlice<u32>>,
        model_id: String,
        model_path: String,
        hparams: Qwen4Hparams,
        plan: Arc<MoeModelPlan>,
        gpus: Vec<GpuCtx>,
        first_gpu: usize,
        last_gpu: usize,
        ep: Option<EpCtx>,
        tok_embd_buf: CudaSlice<u8>,
        tok_embd_type: GgmlType,
        output_buf: CudaSlice<u8>,
        output_type: GgmlType,
        hc_head_buf: CudaSlice<u8>,
        hc_head: HcRefs,
        ple_table_info: Option<GgufTensorInfo>,
        ple_mmap: Option<Arc<LazyTableMmap>>,
        ple_warmed: Arc<std::sync::atomic::AtomicBool>,
        /// GPUs hosting at least one PLE layer (they need `ple_emb` refreshed each token).
        ple_gpus: Vec<usize>,
        layers: Vec<Qwen4LayerResident>,
        /// Shared KV pool (K, V) of each QSA layer, by global layer index (`n_layer` = MTP block),
        /// on the layer's GPU: `kv_pages` pages of `[n_head_kv][KV_PAGE][head_dim]` (Q8_0 or F16).
        kv_pool: Vec<Option<KvPool>>,
        /// Per GPU: every slot's page table (`n_slots × kv_max_pages`), written from `KvAlloc`.
        kv_pt: Vec<CudaSlice<u32>>,
        /// L2 Host RAM prefix KV-cache budget in bytes (from `--kv-cache-ram-mb`, 0 = disabled).
        ram_kv_budget_bytes: usize,
        telemetry: Arc<TelemetryStore>,
    }

    unsafe impl Send for Qwen4EngineInner {}
    unsafe impl Sync for Qwen4EngineInner {}

    struct GenJob {
        req: CanonicalRequest,
        /// The prompt with its images already encoded (requests with images).
        mm: Option<Arc<MmPrompt>>,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
    }

    pub struct Qwen4ExpCudaBackend {
        inner: Arc<Qwen4EngineInner>,
        worker_tx: std::sync::mpsc::Sender<GenJob>,
        vision: Option<Vision>,
    }

    /// mmproj file to load: `--mmproj`, else an `mmproj*.gguf` next to the model.
    fn find_mmproj(cfg: &BackendConfig, model: &Path) -> Option<PathBuf> {
        let explicit = cfg.mmproj_path.trim();
        if !explicit.is_empty() {
            return Some(PathBuf::from(explicit));
        }
        let dir = model.parent()?;
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    let n = n.to_ascii_lowercase();
                    n.starts_with("mmproj") && n.ends_with(".gguf")
                })
            })
            .collect();
        found.sort();
        found.into_iter().next()
    }

    /// VRAM the vision encoder needs beyond its weights (compute buffers), checked before loading.
    #[cfg(feature = "multimodal")]
    const VISION_HEADROOM_BYTES: u64 = 768 << 20;

    /// Loads the vision encoder on the engine GPU with the most free VRAM (after the model and
    /// the runtime state took theirs). Failures leave the engine text-only.
    #[cfg(feature = "multimodal")]
    fn load_vision(inner: &Qwen4EngineInner, cfg: &BackendConfig) -> Option<Vision> {
        let path = find_mmproj(cfg, Path::new(cfg.model_path.trim()))?;
        if inner.hparams.image_token_id == 0 {
            warn!(mmproj = %path.display(), "model tanpa image_token_id: mmproj diabaikan");
            return None;
        }
        let ords: Vec<usize> = inner.gpus.iter().map(|g| g.ordinal).collect();
        let best = crate::backend::nvme_moe::cuda::probe_gpus(Some(&ords))
            .ok()
            .and_then(|v| v.into_iter().max_by_key(|g| g.free_bytes));
        // ggml aborts the whole process (GGML_ASSERT) when a buffer allocation fails, so check
        // first: weights plus room for the encoder's compute buffers.
        let need = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) + VISION_HEADROOM_BYTES;
        if let Some(g) = best.as_ref().filter(|g| (g.free_bytes as u64) < need) {
            warn!(mmproj = %path.display(), free_mb = g.free_bytes as u64 >> 20, need_mb = need >> 20,
                  "vision (mmproj) tidak aktif: VRAM kosong tidak cukup");
            return None;
        }
        let gpu = best.map(|g| g.ordinal).unwrap_or(ords[0]);
        match VisionEncoder::load(&path, Path::new(cfg.model_path.trim()), gpu, inner.hparams.n_embd as usize,
                                  inner.hparams.image_token_id, cfg.image_min_tokens) {
            Ok(v) => Some(Arc::new(v)),
            Err(e) => {
                warn!(mmproj = %path.display(), "vision (mmproj) tidak aktif: {e:#}");
                None
            }
        }
    }
    #[cfg(not(feature = "multimodal"))]
    fn load_vision(_inner: &Qwen4EngineInner, cfg: &BackendConfig) -> Option<Vision> {
        if find_mmproj(cfg, Path::new(cfg.model_path.trim())).is_some() {
            warn!("mmproj ditemukan tapi binary dibangun tanpa fitur `multimodal`: input gambar tidak aktif");
        }
        None
    }

    /// Builds the prompt of a request with images and encodes them (blocking: ViT on a GPU).
    #[cfg(feature = "multimodal")]
    fn prepare_mm(inner: &Qwen4EngineInner, vision: Option<&Vision>, req: &CanonicalRequest) -> Result<MmPrompt> {
        use base64::Engine as _;
        let Some(v) = vision else {
            bail!("model ini belum mendukung gambar: jalankan server dengan --mmproj <mmproj.gguf>");
        };
        if !inner.hparams.qwen4_template {
            bail!("input gambar butuh template Qwen4");
        }
        let images = qwen4_request_images(req)
            .into_iter()
            .enumerate()
            .map(|(i, (_, b64))| {
                base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| anyhow!("gambar {} bukan base64 yang valid: {e}", i + 1))
            })
            .collect::<Result<Vec<_>>>()?;
        let prompt = format_qwen4_media(req, Some(MEDIA_MARKER));
        let t0 = Instant::now();
        let mm = v.prepare(&prompt, &images)?;
        info!(images = images.len(), image_tokens = mm.images.iter().map(|i| i.1).sum::<usize>(), prompt = mm.tokens.len(),
              ms = t0.elapsed().as_millis() as u64, "gambar di-encode (mmproj)");
        Ok(mm)
    }
    #[cfg(not(feature = "multimodal"))]
    fn prepare_mm(_inner: &Qwen4EngineInner, _vision: Option<&Vision>, _req: &CanonicalRequest) -> Result<MmPrompt> {
        bail!("binary ini dibangun tanpa fitur `multimodal`: input gambar tidak didukung")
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
            other => {
                let n = info.dims.iter().product::<u64>() as usize;
                let mut f = vec![0f32; n];
                crate::backend::nvme_moe::quant::ggml_dequant(other, &raw, &mut f).with_context(|| {
                    format!("Tensor 1D/conv {} bertipe {:?} tidak bisa dikonversi ke F32", info.name, other)
                })?;
                Ok(f.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        }
    }

    /// Q8_0 blocks (f16 scale + 32 × i8) -> F16 values, little endian.
    fn q8_0_to_f16_bytes(raw: &[u8]) -> Result<Vec<u8>> {
        if raw.len() % 34 != 0 {
            bail!("data Q8_0 {} byte bukan kelipatan 34", raw.len());
        }
        let mut out = Vec::with_capacity(raw.len() / 34 * 64);
        for blk in raw.chunks_exact(34) {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for &q in &blk[2..] {
                out.extend_from_slice(&f16::from_f32(d * (q as i8) as f32).to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Quantize BF16/F16 2D weight matrix (`cols % 32 == 0`) to Q8_0 (f16 scale + 32 × i8).
    /// Halves Hyper-Connection DRAM traffic (~676 MB -> 359 MB/step) & VRAM (~160 MB/GPU)
    /// while staying higher precision (~8.5 bpw) than Q6_K/Q5_K/Q4_K model weights.
    fn float16_to_q8_0_bytes(raw: &[u8], ty: GgmlType) -> Result<Vec<u8>> {
        if raw.len() % 64 != 0 {
            bail!("data {ty:?} {} byte bukan kelipatan 64 (32 elemen)", raw.len());
        }
        let n_blk = raw.len() / 64;
        let mut out = Vec::with_capacity(n_blk * 34);
        let is_bf16 = ty == GgmlType::BF16;
        let mut vals = [0.0f32; 32];
        for blk in raw.chunks_exact(64) {
            let mut amax = 0.0f32;
            for (i, pair) in blk.chunks_exact(2).enumerate() {
                let u = u16::from_le_bytes([pair[0], pair[1]]);
                let v = if is_bf16 {
                    f32::from_bits((u as u32) << 16)
                } else {
                    f16::from_bits(u).to_f32()
                };
                vals[i] = v;
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
            for &v in &vals {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
        Ok(out)
    }

    /// On-load BF16/F16 -> Q8_0 compression for Hyper-Connection (`hc_*_down_inject`, `hc_*_up`,
    /// `output_hc_*`) matrices (`CMOD_HC_Q8=0` keeps original BF16/F16).
    fn hc_q8_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_HC_Q8").map_or(true, |v| v != "0"))
    }

    /// Full-stage zero-capture CUDA graphs using device-side `d_pos` for QSA + MTP (`CMOD_STAGE_DPOS=0` disables).
    fn stage_dpos_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_STAGE_DPOS").map_or(true, |v| v != "0"))
    }

    fn router_f16_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_ROUTER_F16").map_or(true, |v| v != "0"))
    }

    fn is_router_f16_candidate(name: &str, info: &GgufTensorInfo) -> bool {
        router_f16_on()
            && info.ggml_type == GgmlType::F32
            && !info.dims.is_empty()
            && info.dims[0] % 8 == 0
            && (name.ends_with(".ffn_gate_inp.weight") || name.ends_with(".ffn_gate_inp_shexp.weight"))
    }

    fn f32_to_f16_bytes(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() / 2);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn is_hc_q8_candidate(name: &str, info: &GgufTensorInfo) -> bool {
        hc_q8_on()
            && matches!(info.ggml_type, GgmlType::BF16 | GgmlType::F16)
            && info.dims.len() == 2
            && info.dims[0] % 32 == 0
            && (name.ends_with(".hc_attn_down_inject.weight")
                || name.ends_with(".hc_attn_down.weight")
                || name.ends_with(".hc_attn_inject.weight")
                || name.ends_with(".hc_attn_up.weight")
                || name.ends_with(".hc_ffn_down_inject.weight")
                || name.ends_with(".hc_ffn_down.weight")
                || name.ends_with(".hc_ffn_inject.weight")
                || name.ends_with(".hc_ffn_up.weight")
                || name.ends_with(".indexer.q_proj.weight")
                || name.ends_with(".indexer.k_proj.weight")
                || name == "output_hc_down.weight"
                || name == "output_hc_up.weight")
    }

    fn packed_tensor_bytes(name: &str, info: &GgufTensorInfo) -> usize {
        if is_f32_vector_tensor(name) && info.ggml_type != GgmlType::F32 {
            info.byte_len as usize * 2
        } else if is_hc_q8_candidate(name, info) {
            (info.byte_len as usize / 64) * 34
        } else {
            info.byte_len as usize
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

    /// Resident bytes (weights + recurrent/KV state) that a GPU owning layers `[first, end)` must hold.
    fn estimate_gpu_resident_bytes(
        plan: &MoeModelPlan,
        hp: &Qwen4Hparams,
        a: &Assignment,
        is_first: bool,
        is_last: bool,
        n_slots: usize,
        n_copies: usize,
        logit_rows: usize,
        kv_q8: bool,
    ) -> usize {
        let mut total = SCRATCH_SLACK_BYTES;
        let mut qsa_layers = 0usize;
        let mut gdn_layers = 0usize;
        for (name, info) in plan.tensors.iter() {
            if let Some(rest) = name.strip_prefix("blk.") {
                let Some(l) = rest.split('.').next().and_then(|x| x.parse::<usize>().ok()) else {
                    continue;
                };
                if !a.owns(l) || name.contains("_exps") {
                    continue;
                }
                total += packed_tensor_bytes(name, info) + RESIDENT_ALIGN;
                if name.ends_with(".ssm_a") {
                    gdn_layers += 1;
                } else if name.ends_with(".attn_q.weight") {
                    qsa_layers += 1;
                }
            }
        }
        let gdn_per_layer = ((hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner) * hp.ssm_d_conv.saturating_sub(1)) as usize * 4
            + (hp.ssm_dt_rank as usize) * (hp.ssm_d_state as usize) * (hp.ssm_d_state as usize) * 4;
        let ple_per_layer = (hp.n_embd * hp.hc) as usize * (hp.ple_conv_kernel.saturating_sub(1) as usize * hp.ple_ngram_size).max(1) * 4;
        // Indexer cache per QSA layer (f16 ring + pooled keys) and the per-GPU score scratch.
        let idx_per_layer = hp.indexer.map_or(0, |ip| (ip.kpool + ip.max_blocks(hp.max_ctx)) * ip.head_dim * 2);
        total += hp.indexer.map_or(0, |ip| ip.max_blocks(hp.max_ctx) * 4);
        // The shared KV pool of each QSA layer, one page table per slot, and one recurrent /
        // PLE-conv / indexer state set per concurrent sequence.
        total += qsa_layers * kv_pool_bytes_for(hp, kv_q8) + n_slots * kv_max_pages(hp) * 4;
        total += n_slots * (qsa_layers * idx_per_layer + gdn_layers * n_copies * (gdn_per_layer + ple_per_layer));
        // Step buffers (all GPUs) and GPU-routing scratch for STEP_ROWS tokens.
        let d = RowDims::new(hp);
        total += d.step_buf_bytes() + N_GROUPS * logit_rows * d.bytes_per_logits_row();
        total += STEP_ROWS * plan.expert_used_count * (4 * plan.expert_ffn_length + hp.n_embd as usize + 2) * 4;
        let size_of = |n: &str| plan.tensors.get(n).map(|t| t.byte_len as usize).unwrap_or(0);
        if is_first {
            total += size_of("token_embd.weight");
        }
        if is_last {
            let out = if plan.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
            let psize_of = |n: &str| plan.tensors.get(n).map(|t| packed_tensor_bytes(n, t)).unwrap_or(0);
            total += size_of(out) + psize_of("output_hc_norm.weight") + psize_of("output_hc_down.weight") + psize_of("output_hc_up.weight");
        }
        total
    }

    /// Packed VRAM stride (bytes) for one expert of `layer`, matching `NvmeExpertCache`'s
    /// 256-byte intra-slot tensor alignment.
    fn layer_expert_packed_bytes(plan: &MoeModelPlan, layer: usize) -> usize {
        const ALIGN: usize = 256;
        let align_up = |v: usize| (v + ALIGN - 1) & !(ALIGN - 1);
        let Some(li) = plan.layers.iter().find(|l| l.layer == layer) else {
            return NvmeExpertCache::slot_bytes_for(plan);
        };
        let Some(&layout) = li.experts.first() else {
            return NvmeExpertCache::slot_bytes_for(plan);
        };
        let end = match layout {
            ExpertStorageLayout::FusedGateUp { gate_up, down } => {
                align_up(gate_up.byte_len as usize) + down.byte_len as usize
            }
            ExpertStorageLayout::SplitGateUp { gate, up, down } => {
                let up_off = align_up(gate.byte_len as usize);
                let down_off = align_up(up_off + up.byte_len as usize);
                down_off + down.byte_len as usize
            }
        };
        align_up(end)
    }

    /// Exact packed VRAM bytes for all experts owned by `[first_layer, end_layer)`.
    fn actual_experts_bytes(plan: &MoeModelPlan, first_layer: usize, end_layer: usize, n_layer: usize) -> usize {
        let hi = end_layer.min(n_layer);
        (first_layer..hi)
            .map(|l| plan.expert_count * layer_expert_packed_bytes(plan, l))
            .sum()
    }

    /// VRAM of the MTP block on its GPU: the sidecar's tensors minus its own embedding / head (the
    /// trunk's are used; copied here when they live on another GPU), dense matrices widened to
    /// F16, its KV + indexer cache per sequence, and the pass buffers.
    fn estimate_mtp_bytes(
        plan: &MoeModelPlan,
        hp: &Qwen4Hparams,
        ix: &GgufIndex,
        is_first: bool,
        is_last: bool,
        n_slots: usize,
        kv_q8: bool,
    ) -> usize {
        let mut total = 0usize;
        let mtp_prefix = format!("blk.{}.", plan.block_count);
        for t in &ix.tensors {
            if !t.name.starts_with(&mtp_prefix) {
                continue;
            }
            total += packed_tensor_bytes(&t.name, t) + RESIDENT_ALIGN;
        }
        let idx = hp.indexer.map_or(0, |ip| (ip.kpool + ip.max_blocks(hp.max_ctx)) * ip.head_dim * 2);
        total += kv_pool_bytes_for(hp, kv_q8) + n_slots * idx;
        let size_of = |n: &str| plan.tensors.get(n).map(|t| t.byte_len as usize).unwrap_or(0);
        if !is_first {
            total += size_of("token_embd.weight");
        }
        if !is_last {
            let out = if plan.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
            total += size_of(out);
        }
        let d = RowDims::new(hp);
        total + (BUF_ROWS + 6 * STEP_ROWS) * d.hc_dim * 4
    }

    /// The MTP sidecar GGUF: `--draft-model` when given, else a `*mtp*.gguf` in the model's
    /// directory or its `MTP/` subdirectory.
    fn find_mtp_sidecar(cfg: &BackendConfig, model: &Path) -> Option<std::path::PathBuf> {
        let explicit = cfg.draft_model_path.trim();
        if !explicit.is_empty() {
            let p = std::path::PathBuf::from(explicit);
            return p.exists().then_some(p);
        }
        let dir = if model.is_dir() { model.to_path_buf() } else { model.parent()?.to_path_buf() };
        for d in [dir.join("MTP"), dir.join("mtp"), dir] {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            let mut found: Vec<std::path::PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    p.is_file() && name.ends_with(".gguf") && name.contains("mtp")
                })
                .collect();
            found.sort();
            if let Some(p) = found.into_iter().next() {
                return Some(p);
            }
        }
        None
    }

    fn merge_cache_stats(all: &[ExpertCacheStats]) -> ExpertCacheStats {
        let mut m = ExpertCacheStats {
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
        let mut miss_us_total = 0u128;
        for s in all {
            m.cached_experts += s.cached_experts;
            m.capacity_experts += s.capacity_experts;
            m.slot_bytes = m.slot_bytes.max(s.slot_bytes);
            m.vram_used_mb += s.vram_used_mb;
            m.vram_budget_mb += s.vram_budget_mb;
            m.hits += s.hits;
            m.misses += s.misses;
            m.nvme_bytes_read += s.nvme_bytes_read;
            m.nvme_read_mbps += s.nvme_read_mbps;
            m.direct_io_enabled &= s.direct_io_enabled;
            miss_us_total += s.avg_miss_us as u128 * s.misses as u128;
        }
        if m.hits + m.misses > 0 {
            m.hit_rate_pct = m.hits as f64 * 100.0 / (m.hits + m.misses) as f64;
        }
        if m.misses > 0 {
            m.avg_miss_us = (miss_us_total / m.misses as u128) as u64;
        }
        m
    }

    fn engine_cache_stats(inner: &Qwen4EngineInner) -> ExpertCacheStats {
        let all: Vec<ExpertCacheStats> = inner.gpus.iter().map(|g| g.cache.stats()).collect();
        merge_cache_stats(&all)
    }

    impl Qwen4ExpCudaBackend {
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
                    "Qwen4ExpCudaBackend hanya untuk arsitektur 'qwen4exp' (ditemukan '{}').",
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
            // Image tokens (vision input) carry this id; PLE uses it for them as llama.cpp does.
            let image_token_id = get_u32("qwen4exp.ple.image_token_id", 0);
            // M-RoPE t/h/w section sizes, packed for the rope kernels (`RopePos::sect`).
            let rope_sect = {
                let s = idx.kv.get("qwen4exp.rope.dimension_sections").and_then(|v| v.as_u64_vec()).unwrap_or_default();
                if s.len() >= 3 && s[..3].iter().all(|&x| x < 256) && s[..3].iter().any(|&x| x > 0) {
                    (s[0] | (s[1] << 8) | (s[2] << 16)) as u32
                } else {
                    0
                }
            };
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
            let output_info = plan.tensors.get("output.weight").unwrap_or(tok_embd_info);
            let n_vocab = output_info.dims[1] as u32;
            let output_type = output_info.ggml_type;
            // Up to the model's trained context: attention reads at most the indexer's top-k
            // cells, and indexer scoring runs on the GPU, so only KV memory grows with it.
            let ctx_train = get_u32("qwen4exp.context_length", 32_768).max(512);
            let max_ctx = cfg.max_model_len.clamp(512, ctx_train);
            // Concurrent sequences (`--slots`): each has its own KV/recurrent state.
            let n_slots = (cfg.parallel_slots as usize).clamp(1, 16);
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
            if !CudaMoeDevice::supports_embed(tok_embd_type, tok_embd_info.dims[0] as u32) {
                bail!("token_embd.weight bertipe {tok_embd_type:?} (n_embd {}) belum didukung kernel CUDA", tok_embd_info.dims[0]);
            }
            if !CudaMoeDevice::supports_matvec(output_type) {
                bail!("output.weight bertipe {:?} belum didukung kernel CUDA", output_type);
            }
            if head_dim > 512 {
                bail!("head_dim={head_dim} > 512 belum didukung kernel attention CUDA");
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
                kv_pages: kv_pool_pages(max_ctx, n_slots),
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
                image_token_id,
                rope_sect,
                ple_layer_multipliers,
                ple_head_vocab_sizes,
                ple_head_offsets,
                qwen4_template,
                indexer,
            };

            // MTP sidecar (`--mtp`): its block drafts tokens that one batched step then verifies.
            // Supports both an external sidecar (`MTP/*mtp*.gguf` / `--draft-model`) and an
            // embedded MTP block inside the main GGUF (e.g. Unsloth `nextn_predict_layers = 1`).
            let mtp_idx = if cfg.enable_mtp {
                let embedded_mtp_name = format!("blk.{n_layer}.nextn.eh_proj.weight");
                if let Some(p) = find_mtp_sidecar(cfg, path) {
                    match GgufIndex::open(&p) {
                        Ok(ix) => Some(ix),
                        Err(e) => {
                            warn!(path = %p.display(), "MTP sidecar tidak bisa dibaca, MTP nonaktif: {e:#}");
                            None
                        }
                    }
                } else if idx.tensors.iter().any(|t| t.name == embedded_mtp_name) {
                    match GgufIndex::open(path) {
                        Ok(ix) => {
                            info!(path = %path.display(), layer = n_layer, "MTP embedded ditemukan di dalam GGUF utama");
                            Some(ix)
                        }
                        Err(e) => {
                            warn!(path = %path.display(), "MTP embedded tidak bisa dibaca, MTP nonaktif: {e:#}");
                            None
                        }
                    }
                } else {
                    warn!("--mtp: file MTP sidecar tidak ditemukan (MTP/*mtp*.gguf di samping model, atau --draft-model)");
                    None
                }
            } else {
                None
            };
            let n_draft = if mtp_idx.is_some() { (cfg.draft_max as usize).clamp(1, 7) } else { 0 };
            let n_copies = 1 + n_draft;
            // Logits rows of a group step: every decoding sequence's rows plus prompt-final rows.
            let logit_rows = if mtp_idx.is_some() { (n_slots * n_copies).min(STEP_ROWS) } else { n_slots };
            let mtp_on_last = std::env::var("CMOD_QWEN4_MTP_GPU").is_ok_and(|v| v == "last");
            let n_layer_bufs = n_layer + usize::from(mtp_idx.is_some());

            // --- GPU placement (pipeline layer split over the selected GPUs) ---
            let gpu_opts = BenchGpuOptions {
                gpus: Some(cfg.gpus.clone()),
                layer_split: cfg.layer_split.clone(),
                gpu_order: cfg.gpu_order.clone(),
                primary: cfg.primary_gpu,
            };
            let mut cands = resolve_candidates(&gpu_opts)?;
            let min_cache_mb = NvmeExpertCache::min_budget_mb(&plan);
            let reserve_mb: usize = std::env::var("CMOD_GPU_RESERVE_MB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(160);
            let reserve_for = |ordinal: usize| -> usize {
                std::env::var(format!("CMOD_GPU_RESERVE_MB_{ordinal}"))
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(reserve_mb)
            };
            // Reflect any per-GPU reserve override in `cands.free_bytes` before initial placement.
            let raw_free_mb: HashMap<usize, usize> =
                cands.iter().map(|c| (c.ordinal, c.free_bytes / (1024 * 1024))).collect();
            for c in &mut cands {
                let extra = reserve_for(c.ordinal).saturating_sub(reserve_mb);
                if extra > 0 {
                    c.free_bytes = c.free_bytes.saturating_sub(extra << 20);
                }
            }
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
            // The first pass sized each cache from free VRAM alone; now subtract what each GPU must
            // keep resident for its own layers (weights, KV/recurrent state, embeddings, head).
            let n_gpu = assignments.len();
            let free_mb: HashMap<usize, usize> = raw_free_mb;
            let speed_of: HashMap<usize, f64> = cands.iter().map(|c| (c.ordinal, c.speed)).collect();
            let ep_requested = std::env::var("CMOD_PARALLEL")
                .unwrap_or_else(|_| cfg.parallel_mode.clone())
                .trim()
                .eq_ignore_ascii_case("ep");
            if ep_requested && n_gpu < 2 {
                warn!("--parallel ep membutuhkan >= 2 GPU; fallback ke single-GPU");
            }
            let mut ep_plan: Option<(usize, usize, usize)> = None;
            let mut packed_counts: Vec<usize> = Vec::with_capacity(n_gpu);
            if ep_requested && n_gpu >= 2 {
                // Asymmetric Expert Parallel (EP=2):
                // Primary = fastest GPU (last in `assignments`): all dense layers + KV pool + experts [0, split_e).
                // Worker = GPU 0: experts [split_e, n_expert) + MTP + vision.
                let ep_primary = n_gpu - 1;
                let ep_worker = 0usize;
                for (i, a) in assignments.iter_mut().enumerate() {
                    if i == ep_primary {
                        a.first_layer = 0;
                        a.end_layer = usize::MAX;
                        a.n_layers = n_layer;
                    } else {
                        a.first_layer = n_layer;
                        a.end_layer = n_layer;
                        a.n_layers = 0;
                    }
                }
                let p_free = *free_mb.get(&assignments[ep_primary].ordinal).unwrap_or(&0);
                let w_free = *free_mb.get(&assignments[ep_worker].ordinal).unwrap_or(&0);
                let p_q8 = gpu_uses_kv_q8(&hparams, p_free, false);
                let w_q8_mtp = gpu_uses_kv_q8(&hparams, w_free, true);
                let p_res_mb = estimate_gpu_resident_bytes(
                    &plan, &hparams, &assignments[ep_primary], true, true, n_slots, n_copies, logit_rows, p_q8,
                ).div_ceil(1 << 20);
                let w_mtp_mb = mtp_idx
                    .as_ref()
                    .map_or(0, |ix| estimate_mtp_bytes(&plan, &hparams, ix, false, false, n_slots, w_q8_mtp))
                    .div_ceil(1 << 20);
                let w_res_mb = estimate_gpu_resident_bytes(
                    &plan, &hparams, &assignments[ep_worker], false, false, n_slots, n_copies, logit_rows, false,
                ).div_ceil(1 << 20) + w_mtp_mb + 128; // +128 MB EP scratch
                let p_room = p_free.saturating_sub(reserve_for(assignments[ep_primary].ordinal) + p_res_mb);
                let w_room = w_free.saturating_sub(reserve_for(assignments[ep_worker].ordinal) + w_res_mb);
                let slot_bytes = NvmeExpertCache::slot_bytes_for(&plan);
                let ne = plan.expert_count;
                let max_p = ((p_room << 20) / (n_layer * slot_bytes)).min(ne.saturating_sub(1));
                let max_w = ((w_room << 20) / (n_layer * slot_bytes)).min(ne.saturating_sub(1));
                if max_p == 0 || max_w == 0 || max_p + max_w < ne {
                    bail!(
                        "EP=2 kekurangan VRAM untuk memuat semua expert ({ne}/layer): \
                         primary GPU {} muat maks {max_p}/layer ({p_room} MB bebas), \
                         worker GPU {} muat maks {max_w}/layer ({w_room} MB bebas). \
                         Gunakan --parallel pp atau kurangi --ctx.",
                        assignments[ep_primary].ordinal,
                        assignments[ep_worker].ordinal
                    );
                }
                let sp = *speed_of.get(&assignments[ep_primary].ordinal).unwrap_or(&1.0);
                let sw = *speed_of.get(&assignments[ep_worker].ordinal).unwrap_or(&1.0);
                let ideal_p = ((sp / (sp + sw).max(1e-9)) * ne as f64).round() as usize;
                let min_p = ne.saturating_sub(max_w).max(1);
                let auto_split = ideal_p.clamp(min_p, max_p);
                let split_e = std::env::var("CMOD_EP_SPLIT")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|v| v.clamp(min_p, max_p))
                    .unwrap_or(auto_split);
                let p_mb = (n_layer * split_e * slot_bytes).div_ceil(1 << 20).max(min_cache_mb);
                let w_mb = (n_layer * (ne - split_e) * slot_bytes).div_ceil(1 << 20).max(min_cache_mb);
                for (i, a) in assignments.iter_mut().enumerate() {
                    a.cache_mb = if i == ep_primary { p_mb } else if i == ep_worker { w_mb } else { min_cache_mb };
                    packed_counts.push(0);
                }
                ep_plan = Some((ep_primary, ep_worker, split_e));
                info!(
                    primary_gpu = assignments[ep_primary].ordinal,
                    worker_gpu = assignments[ep_worker].ordinal,
                    primary_experts = split_e,
                    worker_experts = ne - split_e,
                    primary_cache_mb = p_mb,
                    worker_cache_mb = w_mb,
                    "Mode Expert Parallel (EP=2) dipilih"
                );
            }
            if ep_plan.is_none() {
            // Room left for the expert cache on GPU `i` after its resident set, and the MB needed to
            // hold every expert of its layers (the condition for GPU-side routing).
            let room_need = |a: &placement::Assignment, i: usize| -> (usize, usize) {
                let (is_first, is_last) = (i == 0, i + 1 == n_gpu);
                let free = *free_mb.get(&a.ordinal).unwrap_or(&0);
                let q8_trunk = gpu_uses_kv_q8(&hparams, free, false);
                let q8_mtp = gpu_uses_kv_q8(&hparams, free, true);
                let mtp_here = if mtp_on_last { is_last } else { is_first };
                let mtp_bytes = match (&mtp_idx, mtp_here) {
                    (Some(ix), true) => estimate_mtp_bytes(&plan, &hparams, ix, is_first, is_last, n_slots, q8_mtp),
                    _ => 0,
                };
                let resident = estimate_gpu_resident_bytes(&plan, &hparams, a, is_first, is_last, n_slots, n_copies, logit_rows, q8_trunk)
                    + mtp_bytes;
                let room = free.saturating_sub(reserve_for(a.ordinal) + resident.div_ceil(1 << 20));
                let slot_bytes = NvmeExpertCache::slot_bytes_for(&plan);
                let staging_mb = (64 * slot_bytes).div_ceil(1 << 20).max(min_cache_mb);
                let fixed_mb = (a.n_layers * plan.expert_count * slot_bytes).div_ceil(1 << 20);
                let packed_mb = actual_experts_bytes(&plan, a.first_layer, a.end_layer, n_layer).div_ceil(1 << 20);
                let need = if packed_mb + staging_mb < fixed_mb { packed_mb + staging_mb } else { fixed_mb };
                (room.min(vram_cache_mb), need)
            };
            // Auto split: if a GPU cannot hold all of its layers' experts (GPU routing off there) but a
            // neighbour has room to spare, shift boundary layers to that neighbour.
            if matches!(LayerSplit::parse(&gpu_opts.layer_split)?, LayerSplit::Auto) && n_gpu > 1 {
                for _ in 0..n_layer {
                    let rn: Vec<(usize, usize)> = assignments.iter().enumerate().map(|(i, a)| room_need(a, i)).collect();
                    let Some(i) = (0..n_gpu).find(|&i| rn[i].0 < rn[i].1 && assignments[i].n_layers > 1) else { break };
                    let mut moved = false;
                    for j in [i.wrapping_sub(1), i + 1] {
                        if j >= n_gpu || rn[j].0 < rn[j].1 {
                            continue;
                        }
                        let mut trial = assignments.clone();
                        if j < i {
                            trial[i].first_layer += 1;
                            trial[j].end_layer += 1;
                        } else {
                            trial[i].end_layer -= 1;
                            trial[j].first_layer -= 1;
                        }
                        trial[i].n_layers -= 1;
                        trial[j].n_layers += 1;
                        let (r, n) = room_need(&trial[j], j);
                        if r >= n {
                            info!(from = assignments[i].ordinal, to = assignments[j].ordinal, "Geser 1 layer agar semua expert muat di VRAM");
                            assignments = trial;
                            moved = true;
                            break;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
                // Speed balance: when all experts already fit, shift boundary layers from slower
                // GPUs to faster neighbours up to their speed-proportional share (`CMOD_BALANCE_SPEED=0`: off).
                let balance_speed = std::env::var("CMOD_BALANCE_SPEED").map_or(true, |v| v != "0");
                if balance_speed {
                    let tot_speed: f64 = assignments.iter().map(|a| *speed_of.get(&a.ordinal).unwrap_or(&1.0)).sum::<f64>().max(1e-9);
                    let target: Vec<usize> = assignments
                        .iter()
                        .map(|a| ((*speed_of.get(&a.ordinal).unwrap_or(&1.0) / tot_speed) * n_layer as f64).round() as usize)
                        .collect();
                    for _ in 0..n_layer {
                        let mut moved = false;
                        for j in 0..n_gpu {
                            if assignments[j].n_layers >= target[j] {
                                continue;
                            }
                            let sj = *speed_of.get(&assignments[j].ordinal).unwrap_or(&1.0);
                            for i in [j.wrapping_sub(1), j + 1] {
                                if i >= n_gpu || assignments[i].n_layers <= 1 {
                                    continue;
                                }
                                let si = *speed_of.get(&assignments[i].ordinal).unwrap_or(&1.0);
                                if si >= sj {
                                    continue;
                                }
                                let mut trial = assignments.clone();
                                if i < j {
                                    trial[i].end_layer -= 1;
                                    trial[j].first_layer -= 1;
                                } else {
                                    trial[i].first_layer += 1;
                                    trial[j].end_layer += 1;
                                }
                                trial[i].n_layers -= 1;
                                trial[j].n_layers += 1;
                                let (rj, nj) = room_need(&trial[j], j);
                                let (ri, ni) = room_need(&trial[i], i);
                                if rj >= nj && ri >= ni {
                                    info!(
                                        from = assignments[i].ordinal,
                                        to = assignments[j].ordinal,
                                        to_layers = trial[j].n_layers,
                                        "Geser 1 layer ke GPU lebih cepat (speed balance)"
                                    );
                                    assignments = trial;
                                    moved = true;
                                    break;
                                }
                            }
                            if moved {
                                break;
                            }
                        }
                        if !moved {
                            break;
                        }
                    }
                }
            }
            let hybrid_on = std::env::var("CMOD_HYBRID_PACK").map_or(true, |v| v != "0");
            for (i, a) in assignments.iter_mut().enumerate() {
                let (is_first, is_last) = (i == 0, i + 1 == n_gpu);
                let free = *free_mb.get(&a.ordinal).unwrap_or(&0);
                let q8_trunk = gpu_uses_kv_q8(&hparams, free, false);
                let q8_mtp = gpu_uses_kv_q8(&hparams, free, true);
                let mtp_here = if mtp_on_last { is_last } else { is_first };
                let mtp_bytes = match (&mtp_idx, mtp_here) {
                    (Some(ix), true) => estimate_mtp_bytes(&plan, &hparams, ix, is_first, is_last, n_slots, q8_mtp),
                    _ => 0,
                };
                let resident = estimate_gpu_resident_bytes(&plan, &hparams, a, is_first, is_last, n_slots, n_copies, logit_rows, q8_trunk)
                    + mtp_bytes;
                let resident_mb = resident.div_ceil(1 << 20);
                let room = free.saturating_sub(reserve_for(a.ordinal) + resident_mb);
                if room < min_cache_mb {
                    bail!(
                        "GPU {} ({}) kekurangan VRAM: bebas {} MB, resident ~{} MB, cache minimal {} MB. \
                         Kurangi --ctx / --slots, tambah GPU, atau ubah --layer-split.",
                        a.ordinal,
                        a.name,
                        free,
                        resident_mb,
                        min_cache_mb
                    );
                }
                // Size expert VRAM budget automatically for any quantization (uniform, mixed, or
                // larger-than-VRAM):
                // 1) Mixed-quant that fits 100% when packed per-layer -> pack all layers + 64-slot staging.
                // 2) Uniform-quant that fits 100% in fixed slots -> fixed slots (zero change).
                // 3) Larger than VRAM -> hybrid per-layer offload: pack as many contiguous layers as
                //    fit in VRAM and devote the remaining VRAM to an LRU cache for overflow layers,
                //    keeping GPU routing, CUDA graphs, and MTP active!
                let budget = vram_cache_mb.min(room);
                let slot_bytes = NvmeExpertCache::slot_bytes_for(&plan);
                let staging_mb = (64 * slot_bytes).div_ceil(1 << 20).max(min_cache_mb);
                let fixed_mb = (a.n_layers * plan.expert_count * slot_bytes).div_ceil(1 << 20);
                let packed_mb = actual_experts_bytes(&plan, a.first_layer, a.end_layer, n_layer).div_ceil(1 << 20);
                let (n_packed, cache_mb) = if packed_mb + staging_mb < fixed_mb && budget >= packed_mb + staging_mb {
                    (a.n_layers, staging_mb)
                } else if budget >= fixed_mb {
                    (0, fixed_mb.max(min_cache_mb))
                } else if hybrid_on {
                    let hi = a.end_layer.min(n_layer);
                    let mut k = 0usize;
                    let mut used_mb = 0usize;
                    for l in a.first_layer..hi {
                        let l_mb = (plan.expert_count * layer_expert_packed_bytes(&plan, l)).div_ceil(1 << 20);
                        if used_mb + l_mb + staging_mb <= budget {
                            used_mb += l_mb;
                            k += 1;
                        } else {
                            break;
                        }
                    }
                    if k > 0 {
                        (k, budget.saturating_sub(used_mb).max(staging_mb))
                    } else {
                        (0, budget.max(min_cache_mb))
                    }
                } else {
                    (0, budget.max(min_cache_mb))
                };
                a.cache_mb = cache_mb;
                packed_counts.push(n_packed);
            }
            } // end if ep_plan.is_none()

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
                gpus = n_gpu,
                "Memuat Qwen3.8-Flash-Next (qwen4exp) NVMe-MoE engine (CUDA)"
            );

            // 1. Vocab-only LlamaModel from shard 0 for the exact tokenizer
            let mut llama_backend = LlamaBackend::init().context("gagal init LlamaBackend vocab")?;
            if std::env::var("CMOD_INFERENCE_LLAMA_LOGS").is_err() {
                llama_backend.void_logs();
            }
            let vocab_params = LlamaModelParams::default()
                .with_vocab_only(true)
                .with_n_gpu_layers(0);
            let vocab_model = LlamaModel::load_from_file(&llama_backend, &plan.shard_paths[0], &vocab_params)
                .context("gagal memuat vocab GGUF shard 0")?;

            // 2. Per-GPU: Direct I/O expert cache + CUDA device + scratch
            let max_ff = plan.expert_ffn_length.max(n_ff_shared as usize).max(256);
            let direct_io_env = std::env::var("CMOD_DIRECT_IO").ok();
            let avail_ram = mem_available_bytes().unwrap_or(0);
            let mut gpus: Vec<GpuCtx> = Vec::with_capacity(n_gpu);
            for (gi, a) in assignments.iter().enumerate() {
                let packed_layers = packed_counts[gi];
                let is_hybrid = packed_layers > 0 && packed_layers < a.n_layers;
                let use_direct_io = match direct_io_env.as_deref() {
                    Some("0") | Some("off") | Some("false") => false,
                    Some("1") | Some("on") | Some("true") => true,
                    _ if is_hybrid => {
                        let overflow_bytes = actual_experts_bytes(&plan, a.first_layer + packed_layers, a.end_layer, n_layer) as u64;
                        let need_ram = overflow_bytes.saturating_add(plan.lazy_table_bytes).saturating_add(8u64 << 30);
                        avail_ram < need_ram
                    }
                    _ => true,
                };
                let cache = NvmeExpertCache::new(plan.clone(), a.cache_mb, use_direct_io, 8)?;
                let dev = CudaMoeDevice::from_cache(a.ordinal, &cache, n_embd as usize, max_ff)?;
                let bufs = StepBufs::new(&dev, &hparams, n_layer_bufs, N_GROUPS * logit_rows)?;
                let last = if a.end_layer == usize::MAX { "end".to_string() } else { (a.end_layer - 1).to_string() };
                info!(
                    gpu = a.ordinal,
                    name = dev.device_name(),
                    layers = format!("{}..{}", a.first_layer, last),
                    cache_slots = cache.capacity(),
                    cache_mb = a.cache_mb,
                    packed_layers,
                    direct_io = cache.direct_io_enabled(),
                    "GPU pipeline stage siap"
                );
                let hop_pin = dev.alloc_pinned::<f32>(BUF_ROWS * bufs.d.hc_dim)?;
                let idx_scores = dev.alloc_f32(hparams.indexer.map_or(1, |ip| ip.max_blocks(hparams.max_ctx)))?;
                let tok_ids_dev = dev.alloc_u32(BUF_ROWS)?;
                let tok_ids_pin = dev.alloc_pinned::<u32>(BUF_ROWS)?;
                gpus.push(GpuCtx {
                    ordinal: a.ordinal,
                    assignment: a.clone(),
                    dev,
                    cache,
                    bufs,
                    hop_pin,
                    idx_scores,
                    routed: None,
                    packed_layers,
                    tok_ids_dev,
                    tok_ids_pin,
                });
            }
            let gpu_of_layer = |l: usize| -> usize {
                gpus.iter().position(|g| g.assignment.owns(l)).unwrap_or(gpus.len() - 1)
            };
            let first_gpu = gpu_of_layer(0);
            let last_gpu = gpu_of_layer(n_layer.saturating_sub(1));

            // 3. Resident weights, uploaded to the GPU that owns each layer
            let shard_files: Vec<File> = plan
                .shard_paths
                .iter()
                .map(|p| File::open(p).with_context(|| format!("gagal buka shard {}", p.display())))
                .collect::<Result<Vec<_>>>()?;

            let read_raw_in = |files: &[File], info: &GgufTensorInfo| -> Result<Vec<u8>> {
                let mut raw = vec![0u8; info.byte_len as usize];
                files[info.shard_idx as usize]
                    .read_exact_at(&mut raw, info.abs_offset)
                    .with_context(|| format!("gagal baca resident tensor {}", info.name))?;
                Ok(raw)
            };
            let read_raw = |info: &GgufTensorInfo| read_raw_in(&shard_files, info);

            let tok_embd_buf = gpus[first_gpu].dev.upload_u8(&read_raw(tok_embd_info)?)?;
            let output_buf = gpus[last_gpu].dev.upload_u8(&read_raw(output_info)?)?;

            // Packs tensors into one upload; returns their refs and packed byte sizes. With `q8_to_f16`,
            // Q8_0 matrices are widened to F16 (batched multi-row kernels exist for F16, not Q8_0).
            let pack_tensors = |gpu: usize, files: &[File], infos: &[&GgufTensorInfo], q8_to_f16: bool|
             -> Result<(CudaSlice<u8>, Vec<TensorRef>, Vec<usize>)> {
                let mut payloads: Vec<(Vec<u8>, GgmlType, u32, u32)> = Vec::with_capacity(infos.len());
                let mut total = 0usize;
                let mut offsets = Vec::with_capacity(infos.len());
                for &info in infos {
                    let (bytes, eff_type) = if is_f32_vector_tensor(&info.name) {
                        (read_tensor_as_f32_bytes(files, info)?, GgmlType::F32)
                    } else if is_hc_q8_candidate(&info.name, info) {
                        (float16_to_q8_0_bytes(&read_raw_in(files, info)?, info.ggml_type)?, GgmlType::Q8_0)
                    } else if is_router_f16_candidate(&info.name, info) {
                        (f32_to_f16_bytes(&read_raw_in(files, info)?), GgmlType::F16)
                    } else if q8_to_f16 && info.ggml_type == GgmlType::Q8_0 && info.dims.len() == 2 {
                        (q8_0_to_f16_bytes(&read_raw_in(files, info)?)?, GgmlType::F16)
                    } else {
                        if !CudaMoeDevice::supports_matvec(info.ggml_type) {
                            bail!(
                                "Tensor resident {} bertipe {:?} belum didukung kernel CUDA",
                                info.name,
                                info.ggml_type
                            );
                        }
                        (read_raw_in(files, info)?, info.ggml_type)
                    };
                    offsets.push(total);
                    total = align_up(total + bytes.len(), RESIDENT_ALIGN);
                    let cols = info.dims.first().copied().unwrap_or(1) as u32;
                    let rows = info.dims.get(1).copied().unwrap_or(1) as u32;
                    payloads.push((bytes, eff_type, rows, cols));
                }
                let mut packed = vec![0u8; total];
                let mut refs = Vec::with_capacity(infos.len());
                let mut lens = Vec::with_capacity(infos.len());
                for ((bytes, eff_type, rows, cols), off) in payloads.into_iter().zip(offsets) {
                    packed[off..off + bytes.len()].copy_from_slice(&bytes);
                    refs.push(TensorRef { offset: off as u64, rows, cols, ggml_type: eff_type });
                    lens.push(bytes.len());
                }
                Ok((gpus[gpu].dev.upload_u8(&packed)?, refs, lens))
            };

            let req_global = |name: &str| -> Result<&GgufTensorInfo> {
                plan.tensors
                    .get(name)
                    .ok_or_else(|| anyhow!("Tensor global tidak ditemukan: {name}"))
            };
            let (hc_head_buf, hc_head_refs, _) = pack_tensors(
                last_gpu,
                &shard_files,
                &[
                    req_global("output_hc_norm.weight")?,
                    req_global("output_hc_down.weight")?,
                    req_global("output_hc_up.weight")?,
                ],
                false,
            )?;
            let hc_head = HcRefs {
                norm: hc_head_refs[0],
                down: hc_head_refs[1],
                up: hc_head_refs[2],
                inject: None,
            };

            let ple_table_info = plan.tensors.get("per_layer_token_embd.weight").cloned();
            let ple_warmed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let ple_mmap = ple_table_info.as_ref().and_then(|t| {
                let f = shard_files.get(t.shard_idx as usize)?;
                LazyTableMmap::open(f, t.abs_offset, t.byte_len).map(Arc::new)
            });

            // One block `blk.{l}` of `tensors` (read from `files`) onto `gpu`. `extra` = more tensor
            // suffixes of the block to pack into the same buffer; their refs are returned too.
            let load_layer = |l: usize,
                              gpu: usize,
                              tensors: &HashMap<String, GgufTensorInfo>,
                              files: &[File],
                              extra: &[&str],
                              q8_to_f16: bool|
             -> Result<(Qwen4LayerResident, Vec<TensorRef>)> {
                let req_t = |suffix: &str| -> Result<&GgufTensorInfo> {
                    let name = format!("blk.{l}.{suffix}");
                    tensors.get(&name).ok_or_else(|| anyhow!("Tensor layer tidak ditemukan: {name}"))
                };
                let opt_t = |suffix: &str| -> Option<&GgufTensorInfo> { tensors.get(&format!("blk.{l}.{suffix}")) };

                // Merged `[a | b]` weight if the converter wrote one, else the two separate tensors.
                let mut pk = LayerPack::default();
                let pick = |merged: &str, a: &str, b: &str| pick_pair(|n| tensors.get(n), l, merged, a, b);
                pk.one(req_t("hc_attn_norm.weight")?);
                pk.pair(pick("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight")?, hc_lr, hc)?;
                pk.one(req_t("hc_attn_up.weight")?);
                pk.one(req_t("hc_ffn_norm.weight")?);
                pk.pair(pick("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight")?, hc_lr, hc)?;
                pk.one(req_t("hc_ffn_up.weight")?);
                pk.one(req_t("ffn_gate_inp.weight")?);
                // The shared expert's gate scalar right after the router: both read the same x, so
                // they go in one segmented launch.
                let has_shexp = opt_t("ffn_up_shexp.weight").is_some();
                let sg_inp_at = pk.len();
                if has_shexp {
                    pk.one(req_t("ffn_gate_inp_shexp.weight")?);
                }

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
                let has_idx = !is_gdn && indexer.is_some();
                if has_idx {
                    pk.one(req_t("indexer.q_proj.weight")?);
                    pk.one(req_t("indexer.k_proj.weight")?);
                    pk.one(req_t("indexer.q_norm.weight")?);
                    pk.one(req_t("indexer.k_norm.weight")?);
                }

                let shexp_start = pk.len();
                if has_shexp {
                    pk.one(req_t("ffn_gate_shexp.weight")?);
                    pk.one(req_t("ffn_up_shexp.weight")?);
                    pk.one(req_t("ffn_down_shexp.weight")?);
                }

                let extra_start = pk.len();
                for e in extra {
                    pk.one(req_t(e)?);
                }
                let (buf, packed_refs, packed_lens) = pack_tensors(gpu, files, &pk.list, q8_to_f16)?;
                let refs = pk
                    .want
                    .iter()
                    .map(|&(i, sub)| -> Result<TensorRef> {
                        let t = packed_refs[i];
                        Ok(match sub {
                            None => t,
                            Some((first, n)) => {
                                // rows of the packed copy (its type may differ from the file's)
                                let rows = crate::backend::nvme_moe::qwen4exp_common::tensor_rows(pk.list[i]) as usize;
                                if rows == 0 || packed_lens[i] % rows != 0 {
                                    bail!("Tensor {}: ukuran tidak habis dibagi {rows} baris", pk.list[i].name);
                                }
                                TensorRef { offset: t.offset + (packed_lens[i] / rows * first as usize) as u64, rows: n, ..t }
                            }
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
                        indexer: has_idx.then(|| QsaIndexerRefs {
                            q_proj: refs[idx_start],
                            k_proj: refs[idx_start + 1],
                            q_norm: refs[idx_start + 2],
                            k_norm: refs[idx_start + 3],
                        }),
                    }
                };
                let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) = if has_shexp {
                    (
                        Some(refs[sg_inp_at]),
                        Some(refs[shexp_start]),
                        Some(refs[shexp_start + 1]),
                        Some(refs[shexp_start + 2]),
                    )
                } else {
                    (None, None, None, None)
                };

                Ok((
                    Qwen4LayerResident {
                        layer_idx: l,
                        gpu,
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
                    },
                    refs[extra_start..].to_vec(),
                ))
            };
            let mut layers = Vec::with_capacity(n_layer);
            for l in 0..n_layer {
                layers.push(load_layer(l, gpu_of_layer(l), &plan.tensors, &shard_files, &[], false)?.0);
            }

            // MTP block onto its GPU (in EP mode on the worker GPU which has spare VRAM;
            // in PP mode on first_gpu by default, or last_gpu with `CMOD_QWEN4_MTP_GPU=last`).
            let mtp_gpu = if let Some((_, worker, _)) = ep_plan {
                worker
            } else if mtp_on_last {
                last_gpu
            } else {
                first_gpu
            };
            let mut mtp_raw: Vec<(usize, usize, u64, SlotTensorOffsets)> = Vec::new();
            let mut mtp: Option<MtpModel> = None;
            if let Some(midx) = mtp_idx.as_ref() {
                let t_mtp = Instant::now();
                let res = (|| -> Result<(MtpModel, Vec<(usize, usize, u64, SlotTensorOffsets)>)> {
                    let files: Vec<File> = midx
                        .shard_paths
                        .iter()
                        .map(|p| File::open(p).with_context(|| format!("gagal buka {}", p.display())))
                        .collect::<Result<Vec<_>>>()?;
                    let mt: HashMap<String, GgufTensorInfo> =
                        midx.tensors.iter().map(|t| (t.name.clone(), t.clone())).collect();
                    let ml = n_layer;
                    let extra = [
                        "nextn.eh_proj.weight",
                        "nextn.enorm.weight",
                        "nextn.hnorm.weight",
                        "nextn.hc_head_norm.weight",
                        "nextn.hc_head_down.weight",
                        "nextn.hc_head_up.weight",
                    ];
                    // Keep MTP Q8_0 matrices native (uses native Q8_0 decode/hc_up_mix/mmq8_q8_0,
                    // halving MTP dense bandwidth and VRAM compared to F16 widening).
                    let (layer, ex) = load_layer(ml, mtp_gpu, &mt, &files, &extra, false)?;
                    if !matches!(layer.attn, LayerAttnKind::Qsa { .. }) || layer.ple.is_some() {
                        bail!("blok MTP blk.{ml} bukan layer attention tanpa PLE");
                    }
                    let (eh, hd) = (ex[0], hparams.n_embd);
                    if eh.cols != 2 * hd || eh.rows != hd || ex[1].cols != hd || ex[2].cols != hd * hparams.hc {
                        bail!("bentuk tensor nextn MTP tidak cocok dengan model");
                    }
                    // Routed experts: the three stacked tensors back to back, so every expert sits at
                    // one fixed layout from its own base address.
                    let get = |n: &str| {
                        mt.get(&format!("blk.{ml}.{n}")).ok_or_else(|| anyhow!("tensor MTP blk.{ml}.{n} tidak ada"))
                    };
                    let parts = [get("ffn_gate_exps.weight")?, get("ffn_up_exps.weight")?, get("ffn_down_exps.weight")?];
                    let ne = plan.expert_count;
                    let per = parts[0].byte_len as usize / ne;
                    for t in parts {
                        if t.byte_len as usize != per * ne
                            || t.dims.len() != 3
                            || t.dims[2] != ne as u64
                            || !CudaMoeDevice::supports_matvec(t.ggml_type)
                        {
                            bail!("tensor expert MTP {} tidak didukung ({:?} {:?})", t.name, t.dims, t.ggml_type);
                        }
                    }
                    let region = align_up(per * ne, RESIDENT_ALIGN);
                    let mut packed = vec![0u8; 3 * region];
                    for (i, t) in parts.iter().enumerate() {
                        files[t.shard_idx as usize]
                            .read_exact_at(&mut packed[i * region..i * region + per * ne], t.abs_offset)
                            .with_context(|| format!("gagal baca {}", t.name))?;
                    }
                    let m = &gpus[mtp_gpu].dev;
                    let experts = m.upload_u8(&packed)?;
                    drop(packed);
                    let sref = |t: &GgufTensorInfo| TensorSliceRef {
                        shard_idx: 0,
                        abs_offset: 0,
                        byte_len: per as u64,
                        cols: t.dims[0] as u32,
                        rows: t.dims[1] as u32,
                        ggml_type: t.ggml_type,
                    };
                    let off = SlotTensorOffsets::SplitGateUp {
                        gate_offset: 0,
                        gate: sref(parts[0]),
                        up_offset: region,
                        up: sref(parts[1]),
                        down_offset: 2 * region,
                        down: sref(parts[2]),
                    };
                    let base = experts.addr();
                    let raw = (0..ne).map(|e| (ml, e, base + (e * per) as u64, off)).collect();
                    let d = RowDims::new(&hparams);
                    let tok_embd = if mtp_gpu == first_gpu { None } else { Some(m.upload_u8(&read_raw(tok_embd_info)?)?) };
                    let output = if mtp_gpu == last_gpu { None } else { Some(m.upload_u8(&read_raw(output_info)?)?) };
                    Ok((
                        MtpModel {
                            gpu: mtp_gpu,
                            layer,
                            eh_proj: ex[0],
                            enorm: ex[1],
                            hnorm: ex[2],
                            hc_head: HcRefs { norm: ex[3], down: ex[4], up: ex[5], inject: None },
                            _experts: experts,
                            tok_embd,
                            output,
                            n_draft,
                            h_in: m.alloc_f32(BUF_ROWS * d.hc_dim)?,
                            h_keep: m.alloc_f32(STEP_ROWS * d.hc_dim)?,
                            h_c: m.alloc_f32(STEP_ROWS * d.hc_dim)?,
                            h_n: m.alloc_f32(STEP_ROWS * d.hc_dim)?,
                            e_n: m.alloc_f32(STEP_ROWS * d.embd)?,
                            cat: m.alloc_f32(STEP_ROWS * 2 * d.hc_dim)?,
                            zero_h: m.alloc_f32(d.hc_dim)?,
                        },
                        raw,
                    ))
                })();
                match res {
                    Ok((mm, raw)) => {
                        info!(
                            gpu = gpus[mtp_gpu].ordinal,
                            draft = n_draft,
                            load_ms = t_mtp.elapsed().as_millis(),
                            "Blok MTP dimuat (speculative decoding)"
                        );
                        mtp = Some(mm);
                        mtp_raw = raw;
                    }
                    Err(e) => warn!("Blok MTP gagal dimuat, MTP nonaktif: {e:#}"),
                }
            }

            let ep = if let Some((ep_primary, ep_worker, split_e)) = ep_plan {
                enable_gpu_routing_ep(
                    &mut gpus,
                    n_layer,
                    n_layer_bufs,
                    plan.expert_count,
                    plan.expert_used_count,
                    ep_primary,
                    ep_worker,
                    split_e,
                    STEP_ROWS,
                    (mtp_gpu, &mtp_raw),
                )?;
                let p2p_pw = gpus[ep_primary].dev.try_enable_peer_access(&gpus[ep_worker].dev);
                let p2p_wp = gpus[ep_worker].dev.try_enable_peer_access(&gpus[ep_primary].dev);
                let p2p = p2p_pw && p2p_wp && std::env::var("CMOD_EP_NO_P2P").is_err();
                let d = RowDims::new(&hparams);
                let k = plan.expert_used_count;
                let worker_in = gpus[ep_worker].dev.alloc_f32(STEP_ROWS * d.embd)?;
                let worker_out = gpus[ep_worker].dev.alloc_f32(STEP_ROWS * d.embd)?;
                let primary_remote_out = gpus[ep_primary].dev.alloc_f32(STEP_ROWS * d.embd)?;
                let pin_in = gpus[ep_primary].dev.alloc_pinned::<f32>(STEP_ROWS * d.embd)?;
                let pin_sel_idx = gpus[ep_primary].dev.alloc_pinned::<u32>(STEP_ROWS * k)?;
                let pin_sel_w = gpus[ep_primary].dev.alloc_pinned::<f32>(STEP_ROWS * k)?;
                let pin_out = gpus[ep_primary].dev.alloc_pinned::<f32>(STEP_ROWS * d.embd)?;
                info!(
                    primary_gpu = gpus[ep_primary].ordinal,
                    worker_gpu = gpus[ep_worker].ordinal,
                    split = format!("{split_e}/{}", plan.expert_count - split_e),
                    p2p,
                    "Expert Parallel (EP=2) siap"
                );
                Some(EpCtx {
                    primary: ep_primary,
                    worker: ep_worker,
                    p2p,
                    worker_in,
                    worker_out,
                    primary_remote_out,
                    pin_in,
                    pin_sel_idx,
                    pin_sel_w,
                    pin_out,
                })
            } else {
                enable_gpu_routing(
                    &mut gpus,
                    &plan,
                    &layers,
                    n_layer_bufs,
                    plan.expert_count,
                    plan.expert_used_count,
                    NvmeExpertCache::slot_bytes_for(&plan),
                    STEP_ROWS,
                    (mtp_gpu, &mtp_raw),
                );
                None
            };
            // The MTP block needs GPU routing on its GPU (its experts are not in the slot pool).
            if mtp.as_ref().is_some_and(|mm| !gpus[mm.gpu].routed.as_ref().is_some_and(|r| r.has_layer(n_layer))) {
                warn!("MTP nonaktif: routing expert di GPU-nya tidak aktif (naikkan --vram-cache-mb)");
                mtp = None;
            }
            let (n_copies, logit_rows) = if mtp.is_some() { (n_copies, logit_rows) } else { (1, n_slots) };

            let mut ple_gpus: Vec<usize> = layers.iter().filter(|l| l.ple.is_some()).map(|l| l.gpu).collect();
            ple_gpus.sort_unstable();
            ple_gpus.dedup();

            let model_id = if cfg.model.is_empty() || cfg.model == "cmod-doc-extract" {
                plan.model_name.clone()
            } else {
                cfg.model.clone()
            };
            // Shared KV pools and page tables (here, so running out of VRAM fails `load`).
            let kv_cells = (hparams.kv_pages as usize) * KV_PAGE * (hparams.n_head_kv as usize);
            let kv_elems = kv_cells * (hparams.head_dim as usize);
            let kv_scales = kv_cells * (hparams.head_dim as usize / 32);
            let mut pool_bytes_total = 0usize;
            let mut n_q8_layers = 0usize;
            let mut n_f16_layers = 0usize;
            let kv_pool = layers
                .iter()
                .chain(mtp.as_ref().map(|m| &m.layer))
                .map(|l| match l.attn {
                    LayerAttnKind::Qsa { .. } => {
                        let g = &gpus[l.gpu];
                        let free = *free_mb.get(&g.ordinal).unwrap_or(&0);
                        let q8 = gpu_uses_kv_q8(&hparams, free, l.layer_idx == n_layer);
                        pool_bytes_total += kv_pool_bytes_for(&hparams, q8);
                        if q8 {
                            n_q8_layers += 1;
                            Ok(Some(KvPool::Q8 {
                                k: g.dev.alloc_u8(kv_elems)?,
                                ks: g.dev.alloc_u16(kv_scales)?,
                                v: g.dev.alloc_u8(kv_elems)?,
                                vs: g.dev.alloc_u16(kv_scales)?,
                            }))
                        } else {
                            n_f16_layers += 1;
                            Ok(Some(KvPool::F16(g.dev.alloc_u16(kv_elems)?, g.dev.alloc_u16(kv_elems)?)))
                        }
                    }
                    LayerAttnKind::Gdn { .. } => Ok(None),
                })
                .collect::<Result<Vec<_>>>()
                .context("gagal alokasi KV pool di GPU; kurangi --ctx atau CMOD_QWEN4_KV_POOL_TOKENS")?;
            let kv_pt = gpus
                .iter()
                .map(|g| g.dev.alloc_u32(n_slots * kv_max_pages(&hparams)))
                .collect::<Result<Vec<_>>>()?;
            info!(
                pool_tokens = hparams.kv_pages as usize * KV_PAGE,
                page = KV_PAGE,
                max_ctx = hparams.max_ctx,
                slots = n_slots,
                kv_q8_layers = n_q8_layers,
                kv_f16_layers = n_f16_layers,
                pool_mb = pool_bytes_total / (1 << 20),
                "KV pool bersama (paged): satu sequence bisa memakai seluruh context"
            );
            let token_scripts: Vec<u8> = {
                let v = vocab_model.vocab();
                (0..v.n_tokens()).map(|t| script::token_mask(&v.token_to_piece(LlamaToken(t), true, None))).collect()
            };
            let latin_vocab_host: Vec<u32> = if script_filter_on() && CudaMoeDevice::supports_indexed_matvec(output_type) {
                (0..hparams.n_vocab as usize)
                    .filter(|&i| token_scripts.get(i).copied().unwrap_or(0) == 0)
                    .map(|i| i as u32)
                    .collect()
            } else {
                Vec::new()
            };
            let latin_vocab_dev = if !latin_vocab_host.is_empty() && latin_vocab_host.len() < hparams.n_vocab as usize {
                Some(gpus[last_gpu].dev.upload_u32(&latin_vocab_host)?)
            } else {
                None
            };
            let mtp_nv = mtp_draft_vocab(hparams.n_vocab) as usize;
            let latin_mtp_host: Vec<u32> = if latin_vocab_dev.is_some() && mtp.is_some() {
                latin_vocab_host.iter().copied().take_while(|&i| (i as usize) < mtp_nv).collect()
            } else {
                Vec::new()
            };
            let latin_mtp_dev = match (&mtp, latin_mtp_host.is_empty()) {
                (Some(mt), false) if latin_mtp_host.len() < mtp_nv => {
                    Some(gpus[mt.gpu].dev.upload_u32(&latin_mtp_host)?)
                }
                _ => None,
            };
            tracing::info!(
                filtered = token_scripts.iter().filter(|&&m| m != 0).count(),
                vocab = token_scripts.len(),
                latin_head = latin_vocab_dev.is_some(),
                latin_mtp = latin_mtp_dev.is_some(),
                on = script_filter_on(),
                "filter huruf non-Latin (CMOD_SCRIPT_FILTER)"
            );
            if let Some(mm) = ple_mmap.as_ref() {
                spawn_ple_pagecache_warmup(Arc::clone(mm), Arc::clone(&ple_warmed));
            }
            let inner = Arc::new(Qwen4EngineInner {
                n_slots,
                n_copies,
                logit_rows,
                mtp,
                _llama_backend: llama_backend,
                vocab_model,
                token_scripts,
                latin_vocab_host,
                latin_vocab_dev,
                latin_mtp_host,
                latin_mtp_dev,
                model_id,
                model_path: cfg.model_path.clone(),
                hparams,
                plan,
                gpus,
                first_gpu,
                last_gpu,
                ep,
                tok_embd_buf,
                tok_embd_type,
                output_buf,
                output_type,
                hc_head_buf,
                hc_head,
                ple_table_info,
                ple_mmap,
                ple_warmed,
                ple_gpus,
                layers,
                kv_pool,
                kv_pt,
                ram_kv_budget_bytes: (cfg.kv_cache_ram_mb as usize) << 20,
                telemetry,
            });
            if inner.ram_kv_budget_bytes > 0 {
                info!(
                    ram_mb = inner.ram_kv_budget_bytes >> 20,
                    "L2 Host RAM prefix KV-cache aktif (anti re-prefill saat ganti slot/thread)"
                );
            }
            inner.telemetry.update_expert_cache(engine_cache_stats(&inner));
            info!(
                gpus = inner.gpus.len(),
                load_ms = t0.elapsed().as_millis(),
                "Qwen3.8-Flash-Next NVMe-MoE engine (CUDA) siap!"
            );

            // Allocate KV / recurrent state here so an out-of-VRAM failure (e.g. --ctx or --slots
            // too large) fails `load` instead of leaving a server whose worker already exited.
            let slots = (0..inner.n_slots)
                .map(|_| alloc_seq_state(&inner))
                .collect::<Result<Vec<_>>>()
                .context("gagal alokasi state runtime (KV/recurrent) di GPU; kurangi --ctx atau --slots")?;
            info!(slots = inner.n_slots, step_rows = STEP_ROWS, "Multi-user aktif: sequence diproses bersamaan (continuous batching)");

            let (worker_tx, worker_rx) = std::sync::mpsc::channel::<GenJob>();
            let w_inner = inner.clone();
            std::thread::Builder::new()
                .name("cmod-qwen4exp-cuda-worker".to_string())
                .spawn(move || worker_loop(w_inner, worker_rx, slots))
                .context("gagal membuat worker thread qwen4exp-cuda")?;

            let vision = load_vision(&inner, cfg);
            Ok(Self { inner, worker_tx, vision })
        }
    }

    /// State of one sequence slot: per-layer recurrent/KV state and PLE conv state on the GPU
    /// owning the layer, plus the lightning-indexer cache of each QSA layer (same GPU).
    /// Per-layer vectors are indexed by global layer; with MTP, index `n_layer` is the MTP block.
    struct SeqState {
        layers: Vec<LayerRuntimeState>,
        /// `None` for layers without PLE (`n_copies` conv-state copies otherwise).
        ple: Vec<Option<CudaSlice<f32>>>,
        /// `None` for layers without an indexer.
        indexer: Vec<Option<GpuIndexer>>,
        /// Which of the `n_copies` recurrent / conv state copies holds the live state. A step's
        /// i-th row of this sequence reads copy `cur + i` and writes copy `cur + i + 1` (mod
        /// `n_copies`), so after a verify step the state after any accepted prefix of its rows
        /// is still there: the host then moves `cur` past the accepted rows (no copy, no rerun).
        cur: usize,
        /// Prefix-cache snapshot (see `PrefixEntry`); `None` when prefix caching is off.
        snap: Option<StateSnapshot>,
        /// Images of the slot's sequence: their embeddings and the M-RoPE positions of its
        /// prompt (`None`: text only, rope position = cell).
        mm: Option<Arc<MmPrompt>>,
    }

    /// Rope position of cell `c` of the slot's sequence.
    fn rope_pos(hp: &Qwen4Hparams, st: &SeqState, c: u32) -> RopePos {
        match &st.mm {
            None => RopePos::plain(c),
            Some(m) => {
                let [t, h, w] = m.rope_at(c as usize);
                RopePos { t, h, w, sect: hp.rope_sect }
            }
        }
    }

    /// One copy of a slot's recurrent state taken at a prompt position: GDN conv/ssm and PLE
    /// conv state of the trunk layers and the indexer ring of every QSA layer (MTP included).
    /// With the slot's KV pages up to that position it lets a later prompt that starts with the
    /// same tokens skip them. Kept in pinned host memory (VRAM goes to experts); only the GPU
    /// queue of the layer's GPU copies to and from it, so its copies stay in queue order.
    struct StateSnapshot {
        gdn: Vec<Option<(PinnedBuf<f32>, PinnedBuf<f32>)>>,
        ple: Vec<Option<PinnedBuf<f32>>>,
        ring: Vec<Option<PinnedBuf<u16>>>,
    }

/// Shortest run of prompt rows of one text sequence whose QSA attention block (q/k norm + rope,
    /// KV store, attention) goes in one launch per op instead of one per row.
    const QSA_ROWS_MIN: u32 = 32;
    /// Batched QSA attention for prompt chunks (`CMOD_QWEN4_QSA_ROWS=0` turns it off).
    fn qsa_rows_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_QWEN4_QSA_ROWS").map_or(true, |v| v != "0"))
    }

    /// Fused PLE norm+gate+norm and add_three+rmsnorm (`CMOD_PLE_FUSED=0` turns it off).
    fn ple_fused_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_PLE_FUSED").map_or(true, |v| v != "0"))
    }

    /// Prefix caching on (`CMOD_QWEN4_PREFIX_CACHE=0` turns it off).
    fn prefix_cache_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_QWEN4_PREFIX_CACHE").map_or(true, |v| v != "0"))
    }

    /// Shortest prompt worth a snapshot (the extra prefill step costs more below this).
    const PREFIX_MIN_TOKENS: usize = 64;

    /// Floats of one copy of each per-sequence recurrent state.
    struct StateElems {
        conv: usize,
        ssm: usize,
        ple: usize,
    }

    impl StateElems {
        fn new(hp: &Qwen4Hparams) -> Self {
            let conv_channels = (hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_inner) as usize;
            let hist = (hp.ple_conv_kernel.saturating_sub(1) as usize) * hp.ple_ngram_size;
            Self {
                conv: conv_channels * hp.ssm_d_conv.saturating_sub(1) as usize,
                ssm: (hp.ssm_dt_rank as usize) * (hp.ssm_d_state as usize) * (hp.ssm_d_state as usize),
                ple: (hp.n_embd * hp.hc) as usize * hist.max(1),
            }
        }
    }

    /// One sequence's indexer cache of one layer: the last `kpool` raw keys and one pooled key
    /// per complete block (f16). Never reset: every cell is written before it is read.
    struct GpuIndexer {
        ring: CudaSlice<u16>,
        pooled: CudaSlice<u16>,
    }

    fn alloc_seq_state(inner: &Qwen4EngineInner) -> Result<SeqState> {
        let hp = &inner.hparams;
        let se = StateElems::new(hp);
        let nc = inner.n_copies;
        let all: Vec<&Qwen4LayerResident> = inner.layers.iter().chain(inner.mtp.as_ref().map(|m| &m.layer)).collect();

        let mut layers = Vec::with_capacity(all.len());
        let mut ple = Vec::with_capacity(all.len());
        for l in all.iter().copied() {
            let m = &inner.gpus[l.gpu].dev;
            if l.ple.is_some() {
                ple.push(Some(m.alloc_f32(se.ple * nc)?));
            } else {
                ple.push(None);
            }
            match l.attn {
                LayerAttnKind::Gdn { .. } => layers.push(LayerRuntimeState::Gdn {
                    conv_state: m.alloc_f32(se.conv * nc)?,
                    ssm_state: m.alloc_f32(se.ssm * nc)?,
                }),
                LayerAttnKind::Qsa { .. } => layers.push(LayerRuntimeState::Qsa),
            }
        }
        let mut indexer = Vec::with_capacity(all.len());
        for l in all.iter().copied() {
            let has = matches!(l.attn, LayerAttnKind::Qsa { indexer: Some(_), .. });
            indexer.push(match (has, hp.indexer.as_ref()) {
                (true, Some(ip)) => {
                    let m = &inner.gpus[l.gpu].dev;
                    Some(GpuIndexer {
                        ring: m.alloc_u16(ip.kpool * ip.head_dim)?,
                        pooled: m.alloc_u16(ip.max_blocks(hp.max_ctx) * ip.head_dim)?,
                    })
                }
                _ => None,
            });
        }
        let snap = if prefix_cache_on() {
            let n_layer = inner.layers.len();
            let mut gdn = Vec::with_capacity(all.len());
            let mut sple = Vec::with_capacity(all.len());
            let mut ring = Vec::with_capacity(all.len());
            for (i, l) in all.iter().copied().enumerate() {
                let m = &inner.gpus[l.gpu].dev;
                gdn.push(match l.attn {
                    LayerAttnKind::Gdn { .. } if i < n_layer => {
                        Some((m.alloc_pinned::<f32>(se.conv)?, m.alloc_pinned::<f32>(se.ssm)?))
                    }
                    _ => None,
                });
                sple.push(if l.ple.is_some() && i < n_layer { Some(m.alloc_pinned::<f32>(se.ple)?) } else { None });
                ring.push(match (&indexer[i], hp.indexer.as_ref()) {
                    (Some(_), Some(ip)) => Some(m.alloc_pinned::<u16>(ip.kpool * ip.head_dim)?),
                    _ => None,
                });
            }
            Some(StateSnapshot { gdn, ple: sple, ring })
        } else {
            None
        };
        Ok(SeqState { layers, ple, indexer, cur: 0, snap, mm: None })
    }

    /// Copies the slot's live state (copy `cur`) into its snapshot, queued on each GPU after the
    /// work already there.
    fn take_snapshot(inner: &Qwen4EngineInner, st: &SeqState) -> Result<()> {
        let Some(sn) = st.snap.as_ref() else { return Ok(()) };
        let se = StateElems::new(&inner.hparams);
        let all: Vec<&Qwen4LayerResident> = inner.layers.iter().chain(inner.mtp.as_ref().map(|m| &m.layer)).collect();
        for (i, l) in all.iter().enumerate() {
            let m = &inner.gpus[l.gpu].dev;
            if let (Some((sc, ss)), LayerRuntimeState::Gdn { conv_state, ssm_state }) = (&sn.gdn[i], &st.layers[i]) {
                m.dtoh_pinned_async(&at(conv_state, st.cur * se.conv), sc, 0, se.conv)?;
                m.dtoh_pinned_async(&at(ssm_state, st.cur * se.ssm), ss, 0, se.ssm)?;
            }
            if let (Some(sp), Some(p)) = (&sn.ple[i], &st.ple[i]) {
                m.dtoh_pinned_async(&at(p, st.cur * se.ple), sp, 0, se.ple)?;
            }
            if let (Some(sr), Some(ix)) = (&sn.ring[i], &st.indexer[i]) {
                m.dtoh_pinned_async(&ix.ring, sr, 0, sr.len())?;
            }
        }
        Ok(())
    }

    /// Makes the snapshot the slot's live state (copy 0), queued on each GPU.
    fn restore_snapshot(inner: &Qwen4EngineInner, st: &mut SeqState) -> Result<()> {
        let Some(sn) = st.snap.as_ref() else { bail!("prefix cache: slot tanpa snapshot") };
        let se = StateElems::new(&inner.hparams);
        let all: Vec<&Qwen4LayerResident> = inner.layers.iter().chain(inner.mtp.as_ref().map(|m| &m.layer)).collect();
        for (i, l) in all.iter().enumerate() {
            let m = &inner.gpus[l.gpu].dev;
            if let (Some((sc, ss)), LayerRuntimeState::Gdn { conv_state, ssm_state }) = (&sn.gdn[i], &st.layers[i]) {
                m.htod_pinned_async(sc, 0, se.conv, conv_state)?;
                m.htod_pinned_async(ss, 0, se.ssm, ssm_state)?;
            }
            if let (Some(sp), Some(p)) = (&sn.ple[i], &st.ple[i]) {
                m.htod_pinned_async(sp, 0, se.ple, p)?;
            }
            if let (Some(sr), Some(ix)) = (&sn.ring[i], &st.indexer[i]) {
                m.htod_pinned_async(sr, 0, sr.len(), &ix.ring)?;
            }
        }
        st.cur = 0;
        Ok(())
    }

    /// Clears a slot for a new sequence (recurrent + PLE conv state, indexer cache).
    fn reset_seq_state(inner: &Qwen4EngineInner, st: &mut SeqState) -> Result<()> {
        for (l, ls) in inner.layers.iter().zip(st.layers.iter_mut()) {
            let m = &inner.gpus[l.gpu].dev;
            if let LayerRuntimeState::Gdn { conv_state, ssm_state } = ls {
                m.zero_f32(conv_state)?;
                m.zero_f32(ssm_state)?;
            }
            // Qsa KV needs no reset: attention only reads slots [0, pos] written by this sequence.
        }
        for (l, ps) in inner.layers.iter().zip(st.ple.iter_mut()) {
            if let Some(buf) = ps {
                inner.gpus[l.gpu].dev.zero_f32(buf)?;
            }
        }
        for g in &inner.gpus {
            g.dev.synchronize()?;
        }
        st.cur = 0;
        Ok(())
    }

    /// PLE table rows `(head index, row)` of the token whose n-gram window is `win`:
    /// `win[s]` is the token `s` positions back (`win[0]` = the token itself, `-1` = before the
    /// sequence start).
    fn ple_rows_for(hp: &Qwen4Hparams, win: &[i64], out: &mut Vec<(usize, u64)>) {
        let n_gram = hp.ple_ngram_size;
        let per_gram = hp.ple_heads_per_ngram;
        let eos = hp.ple_eos_token_id;
        let mut stack = [0i64; 16];
        let mut heap = Vec::new();
        let ctx: &mut [i64] = if n_gram <= stack.len() {
            stack[..n_gram].fill(eos);
            &mut stack[..n_gram]
        } else {
            heap.resize(n_gram, eos);
            &mut heap
        };
        ctx[0] = win[0];
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut { -1 } else { win[s] };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_layer_multipliers[0]);
            for (j, &c) in ctx.iter().enumerate().take(n).skip(1) {
                mixed ^= (c as u64).wrapping_mul(hp.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                out.push((h_i, (mixed % hp.ple_head_vocab_sizes[h_i]) + hp.ple_head_offsets[h_i]));
            }
        }
    }

    /// PLE n-gram embeddings of `n` tokens (`wins` = `n × ple_ngram_size` windows, see
    /// `ple_rows_for`) into `out[t * n_embd ..]`. Every row read of the step is started before
    /// any is waited on: the rows are random spots in a ~51 GB table.
    fn load_ple_rows(inner: &Qwen4EngineInner, wins: &[i64], n: usize, out: &mut [f32]) -> Result<()> {
        let embd = inner.hparams.n_embd as usize;
        out[..n * embd].iter_mut().for_each(|v| *v = 0.0);
        let Some(table) = inner.ple_table_info.as_ref() else {
            return Ok(());
        };
        let hp = &inner.hparams;
        let (n_gram, head_dim) = (hp.ple_ngram_size, hp.ple_head_dim);
        let row_bytes_len = table.ggml_type.byte_size_for_shape(&[head_dim as u64])? as usize;
        // Fast path: read directly from MAP_SHARED page-cache mapping (zero syscalls once warm;
        // while still cold, issue parallel posix_fadvise hints before faulting rows).
        if let Some(mm) = inner.ple_mmap.as_ref() {
            let data = mm.as_slice();
            let warm = inner.ple_warmed.load(std::sync::atomic::Ordering::Acquire);
            if warm {
                let mut r = Vec::with_capacity((n_gram - 1) * hp.ple_heads_per_ngram);
                for t in 0..n {
                    r.clear();
                    ple_rows_for(hp, &wins[t * n_gram..(t + 1) * n_gram], &mut r);
                    let dst_row = &mut out[t * embd..(t + 1) * embd];
                    for &(h_i, row) in &r {
                        let start = (row as usize).checked_mul(row_bytes_len).ok_or_else(|| anyhow!("PLE row overflow"))?;
                        let end = start.checked_add(row_bytes_len).ok_or_else(|| anyhow!("PLE row overflow"))?;
                        let raw_row = data.get(start..end).ok_or_else(|| anyhow!("PLE row {row} di luar batas mmap"))?;
                        dequant_ple_row(table.ggml_type, raw_row, &mut dst_row[h_i * head_dim..(h_i + 1) * head_dim])?;
                    }
                }
            } else {
                let reader = &inner.gpus[inner.first_gpu].cache;
                let mut all_rows: Vec<(usize, usize, u64)> = Vec::with_capacity(n * (n_gram - 1) * hp.ple_heads_per_ngram);
                let mut tmp = Vec::with_capacity((n_gram - 1) * hp.ple_heads_per_ngram);
                for t in 0..n {
                    tmp.clear();
                    ple_rows_for(hp, &wins[t * n_gram..(t + 1) * n_gram], &mut tmp);
                    for &(h_i, row) in &tmp {
                        reader.prefetch_lazy_row(table, row, row_bytes_len as u64);
                        all_rows.push((t, h_i, row));
                    }
                }
                for (t, h_i, row) in all_rows {
                    let start = (row as usize).checked_mul(row_bytes_len).ok_or_else(|| anyhow!("PLE row overflow"))?;
                    let end = start.checked_add(row_bytes_len).ok_or_else(|| anyhow!("PLE row overflow"))?;
                    let raw_row = data.get(start..end).ok_or_else(|| anyhow!("PLE row {row} di luar batas mmap"))?;
                    let dst_row = &mut out[t * embd..(t + 1) * embd];
                    dequant_ple_row(table.ggml_type, raw_row, &mut dst_row[h_i * head_dim..(h_i + 1) * head_dim])?;
                }
            }
            return Ok(());
        }
        // Fallback when mmap is unavailable: issue posix_fadvise + pread.
        let reader = &inner.gpus[inner.first_gpu].cache;
        let mut rows: Vec<Vec<(usize, u64)>> = Vec::with_capacity(n);
        for t in 0..n {
            let mut r = Vec::with_capacity((n_gram - 1) * hp.ple_heads_per_ngram);
            ple_rows_for(hp, &wins[t * n_gram..(t + 1) * n_gram], &mut r);
            for &(_, row) in &r {
                reader.prefetch_lazy_row(table, row, row_bytes_len as u64);
            }
            rows.push(r);
        }
        let mut raw_row = vec![0u8; row_bytes_len];
        for (t, r) in rows.iter().enumerate() {
            let dst_row = &mut out[t * embd..(t + 1) * embd];
            for &(h_i, row) in r {
                reader.read_lazy_row(table, row, &mut raw_row)?;
                dequant_ple_row(table.ggml_type, &raw_row, &mut dst_row[h_i * head_dim..(h_i + 1) * head_dim])?;
            }
        }
        Ok(())
    }

    /// `y_t = W · x_t` for `n` rows of a resident tensor (strides in floats).
    #[allow(clippy::too_many_arguments)]
    fn mvr(
        m: &CudaMoeDevice,
        w: &CudaSlice<u8>,
        t: &TensorRef,
        x: &impl DevAddr,
        xs: usize,
        y: &impl DevAddr,
        ys: usize,
        n: usize,
    ) -> Result<()> {
        m.launch_matvec_rows(w, t.offset as usize, t.ggml_type, t.rows, t.cols, x, xs, y, ys, n)
    }

    /// `mvr` for several matrices that share the input `x` (`xs` floats per row): `outs[i] =
    /// (W_i, y_i, y_i's row stride)`. Up to 4 tokens on matrices of one type stored back to back
    /// is a single segmented launch (bit-identical); anything else is one `mvr` each.
    fn mvr_segs(
        m: &CudaMoeDevice,
        w: &CudaSlice<u8>,
        outs: &[(&TensorRef, &dyn DevAddr, usize)],
        x: &impl DevAddr,
        xs: usize,
        n: usize,
    ) -> Result<()> {
        let t0 = outs[0].0;
        if n == 1 && outs.iter().all(|o| o.0.ggml_type == t0.ggml_type && o.0.cols == t0.cols) {
            let segs: Vec<(usize, u32, u64)> = outs.iter().map(|o| (o.0.offset as usize, o.0.rows, o.1.addr())).collect();
            return m.launch_matvec_segs(w, t0.ggml_type, t0.cols, &segs, x);
        }
        if n > 1 && outs.iter().all(|o| o.0.ggml_type == t0.ggml_type && o.0.cols == t0.cols) {
            let segs: Vec<(usize, u32, u64, usize)> =
                outs.iter().map(|o| (o.0.offset as usize, o.0.rows, o.1.addr(), o.2)).collect();
            if m.launch_matvec_segs_rows(w, t0.ggml_type, t0.cols, &segs, x, xs, n)? {
                return Ok(());
            }
        }
        for &(t, y, ys) in outs {
            mvr(m, w, t, x, xs, &At(y.addr()), ys, n)?;
        }
        Ok(())
    }

    /// Hyper-connection mix of `n` rows: `res_hc` -> `hc_mixed` (and `hc_inject`). With
    /// `normed`, `hc_xn` already holds the RMS-normed `res_hc` (see `hc_combine_rmsnorm_rows`).
    fn encode_hc_mix_rows(
        m: &CudaMoeDevice,
        hp: &Qwen4Hparams,
        w_buf: &CudaSlice<u8>,
        hc_ref: &HcRefs,
        b: &StepView,
        n: usize,
        normed: bool,
    ) -> Result<()> {
        let d = b.d;
        if !normed {
            m.rmsnorm_rows(&b.res_hc, w_buf, hc_ref.norm.offset, &b.hc_xn, hp.hc, hp.n_embd, hp.rms_eps, n as u32)?;
        }
        // `inject` reads hc_xn like `down`, so both go in one launch when they sit back to back.
        match &hc_ref.inject {
            Some(inj) => mvr_segs(m, w_buf, &[(&hc_ref.down, &b.hc_lo, d.hc_lr), (inj, &b.hc_inject, d.hc)], &b.hc_xn, d.hc_dim, n)?,
            None => mvr(m, w_buf, &hc_ref.down, &b.hc_xn, d.hc_dim, &b.hc_lo, d.hc_lr, n)?,
        }
        let scale = 1.0 / (hp.hc as f32);
        let up = &hc_ref.up;
        // silu-scale + up matvec + mix in one launch when the layout allows it (same results).
        let fused = up.rows == d.hc_dim as u32
            && up.cols == d.hc_lr as u32
            && m.hc_up_mix_rows(w_buf, up.offset, up.ggml_type, up.cols, &b.hc_lo, scale, &b.hc_xn, &b.hc_mixed,
                hp.n_embd, hp.hc, n as u32)?;
        if !fused {
            m.silu_scale_inplace(&b.hc_lo, (d.hc_lr * n) as u32, scale)?;
            mvr(m, w_buf, up, &b.hc_lo, d.hc_lr, &b.hc_gate, d.hc_dim, n)?;
            m.hc_mix_rows(&b.hc_xn, &b.hc_gate, &b.hc_mixed, hp.n_embd, hp.hc, n as u32)?;
        }
        Ok(())
    }

    /// Preloads experts split across two GPUs for Expert Parallel (EP=2):
    /// `primary` gets experts `0..split_e` of every layer, `worker` gets `split_e..n_expert`.
    #[allow(clippy::too_many_arguments)]
    fn enable_gpu_routing_ep(
        gpus: &mut [GpuCtx],
        n_layer: usize,
        n_layer_bufs: usize,
        n_expert: usize,
        k: usize,
        primary: usize,
        worker: usize,
        split_e: usize,
        max_rows: usize,
        extra: (usize, &[(usize, usize, u64, SlotTensorOffsets)]),
    ) -> Result<()> {
        for (gi, range) in [(primary, 0..split_e), (worker, split_e..n_expert)] {
            let g = &mut gpus[gi];
            let need = n_layer * range.len();
            let cap = g.cache.capacity();
            if cap < need {
                bail!(
                    "EP=2 GPU {} kekurangan slot expert ({cap} < {need}); kurangi --ctx atau ubah CMOD_EP_SPLIT",
                    g.ordinal
                );
            }
            let t0 = Instant::now();
            let mut entries = Vec::with_capacity(need);
            let eids: Vec<usize> = range.clone().collect();
            for l in 0..n_layer {
                for chunk in eids.chunks(64) {
                    let keys: Vec<ExpertKey> =
                        chunk.iter().map(|&e| ExpertKey { layer: l as u16, expert: e as u16 }).collect();
                    let resolved = g.cache.fetch_experts_batch(&keys)?;
                    g.dev.sync_resolved(&g.cache, &resolved)?;
                    for r in &resolved {
                        entries.push((r.key.layer as usize, r.key.expert as usize, r.slot_idx, r.offsets));
                    }
                }
            }
            let raw = if extra.0 == gi { extra.1 } else { &[] };
            let routed = g.dev.build_routed_with(n_layer_bufs, n_expert, k, max_rows, &entries, raw)?;
            info!(
                gpu = g.ordinal,
                experts_per_layer = range.len(),
                total_experts = need,
                load_ms = t0.elapsed().as_millis(),
                "EP=2: subset expert dimuat ke VRAM"
            );
            g.routed = Some(routed);
        }
        Ok(())
    }

    /// Preloads every expert of each GPU's layers into its slot pool when the pool can hold
    /// them all, and turns on GPU-side routing for that GPU (a step then needs no host round
    /// trip per layer). A GPU whose pool is too small keeps host routing with NVMe streaming.
    /// `extra` = (GPU index, experts outside the slot pool for that GPU's table: the MTP block's).
    #[allow(clippy::too_many_arguments)]
    fn enable_gpu_routing(
        gpus: &mut [GpuCtx],
        plan: &MoeModelPlan,
        layers: &[Qwen4LayerResident],
        n_layer: usize,
        n_expert: usize,
        k: usize,
        slot_bytes: usize,
        max_rows: usize,
        extra: (usize, &[(usize, usize, u64, SlotTensorOffsets)]),
    ) {
        for (gi, g) in gpus.iter_mut().enumerate() {
            let own: Vec<usize> = layers.iter().filter(|l| l.gpu == gi).map(|l| l.layer_idx).collect();
            let need = own.len() * n_expert;
            let cap = g.cache.capacity();
            if own.is_empty() {
                continue;
            }
            if g.packed_layers == 0 && cap < need {
                let need_mb = (need * slot_bytes).div_ceil(1 << 20);
                info!(
                    gpu = g.ordinal,
                    slots = cap,
                    needed = need,
                    needed_mb = need_mb,
                    "Routing expert di GPU nonaktif: tidak semua expert muat di VRAM (naikkan --vram-cache-mb); \
                     memakai routing host + streaming NVMe"
                );
                continue;
            }
            let pack_n = g.packed_layers.min(own.len());
            let t0 = Instant::now();
            let preload = || -> Result<RoutedExperts> {
                if pack_n > 0 {
                    let pack_own = &own[..pack_n];
                    let extra_slice = if extra.0 == gi { extra.1 } else { &[] };
                    let mut packed_bufs: Vec<CudaSlice<u8>> = Vec::with_capacity(pack_n);
                    let mut raw_entries: Vec<(usize, usize, u64, SlotTensorOffsets)> =
                        Vec::with_capacity(pack_n * n_expert + extra_slice.len());
                    let chunk_sz = cap.min(64).max(1);
                    for &l in pack_own {
                        let stride = layer_expert_packed_bytes(plan, l);
                        let buf = g.dev.alloc_u8(n_expert * stride)?;
                        let base = buf.addr();
                        for chunk in (0..n_expert).collect::<Vec<_>>().chunks(chunk_sz) {
                            let keys: Vec<ExpertKey> =
                                chunk.iter().map(|&e| ExpertKey { layer: l as u16, expert: e as u16 }).collect();
                            let resolved = g.cache.fetch_experts_batch(&keys)?;
                            for r in &resolved {
                                let e = r.key.expert as usize;
                                let dst = base + (e * stride) as u64;
                                g.cache.with_slot_bytes(r.slot_idx, |bytes, offsets| {
                                    g.dev.htod_u8_at(&bytes[..stride.min(bytes.len())], dst)?;
                                    raw_entries.push((l, e, dst, offsets));
                                    Ok(())
                                })?;
                            }
                        }
                        packed_bufs.push(buf);
                    }
                    raw_entries.extend_from_slice(extra_slice);
                    let mut routed = g.dev.build_routed_with(n_layer, n_expert, k, max_rows, &[], &raw_entries)?;
                    routed.attach_packed_bufs(packed_bufs);
                    Ok(routed)
                } else {
                    let mut entries = Vec::with_capacity(need);
                    for &l in &own {
                        for chunk in (0..n_expert).collect::<Vec<_>>().chunks(64) {
                            let keys: Vec<ExpertKey> =
                                chunk.iter().map(|&e| ExpertKey { layer: l as u16, expert: e as u16 }).collect();
                            let resolved = g.cache.fetch_experts_batch(&keys)?;
                            g.dev.sync_resolved(&g.cache, &resolved)?;
                            for r in &resolved {
                                entries.push((r.key.layer as usize, r.key.expert as usize, r.slot_idx, r.offsets));
                            }
                        }
                    }
                    let raw = if extra.0 == gi { extra.1 } else { &[] };
                    g.dev.build_routed_with(n_layer, n_expert, k, max_rows, &entries, raw)
                }
            };
            match preload() {
                Ok(r) => {
                    if pack_n > 0 && pack_n == own.len() {
                        g.dev.release_slots();
                    }
                    if pack_n > 0 && pack_n < own.len() {
                        let pinned_slots = g.dev.pin_cache_slots(&g.cache);
                        g.cache.prewarm_layers_page_cache(&own[pack_n..]);
                        info!(
                            gpu = g.ordinal,
                            packed_layers = pack_n,
                            streamed_layers = own.len() - pack_n,
                            lru_slots = cap,
                            pinned_slots,
                            experts = pack_n * n_expert,
                            load_ms = t0.elapsed().as_millis(),
                            "Hybrid offload aktif: sebagian layer packed di VRAM (GPU routing + CUDA graph), sisanya LRU cache"
                        );
                    } else {
                        info!(
                            gpu = g.ordinal,
                            experts = need,
                            packed = pack_n > 0,
                            load_ms = t0.elapsed().as_millis(),
                            "Semua expert dimuat ke VRAM; routing expert di GPU aktif"
                        );
                    }
                    g.routed = Some(r);
                }
                Err(e) => warn!(gpu = g.ordinal, "Routing expert di GPU gagal disiapkan, memakai routing host: {e:#}"),
            }
        }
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
        let sum_top: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(6.103_515_6e-5);
        for (_, p) in &mut probs {
            *p /= sum_top;
        }
        probs
    }

    /// One row (token) of a forward step.
    #[derive(Clone, Copy, Debug)]
    struct RowIn {
        /// Sequence slot the token belongs to.
        slot: usize,
        tok: u32,
        pos: u32,
        /// Compute logits (and sampling candidates) for this row.
        logits: bool,
    }

    /// Host-side scratch for the synchronous parts of a step (host expert routing).
    struct StepHost {
        router: Vec<f32>,
    }

    impl StepHost {
        fn new(hp: &Qwen4Hparams) -> Self {
            let d = RowDims::new(hp);
            Self { router: vec![0.0; STEP_ROWS * d.n_expert] }
        }
    }

    /// One sequence group's step: its rows, its regions of the step buffers, and the pinned
    /// buffers its results come back in. Queued by `enqueue_step`, finished by `complete_step`.
    struct GroupStep {
        /// First row of this group's region in the step buffers.
        r_base: usize,
        /// First logits row of this group's region.
        lt_base: usize,
        rows: Vec<RowIn>,
        /// PLE n-gram windows (`rows × ple_ngram_size`) and embeddings (`rows × n_embd`).
        ple_win: Vec<i64>,
        ple_pin: PinnedBuf<f32>,
        /// Image-token input embeddings of the step's rows (`STEP_ROWS × n_embd`), copied over the
        /// token embedding of those rows.
        emb_pin: PinnedBuf<f32>,
        /// Sampling candidates of the logits rows, in row order: `n_logits × LOGITS_TOPK`.
        top_v: PinnedBuf<f32>,
        top_i: PinnedBuf<u32>,
        n_logits: usize,
        /// True when `top_i` holds indices into `inner.latin_vocab_host` and must be remapped in `complete_step`.
        latin_remapped: bool,
        /// True when `mt.h_in` was already queued asynchronously during `enqueue_step` (overlapped with `lm_head`).
        mtp_hin_ready: bool,
        done: Option<cudarc::driver::CudaEvent>,
    }

    impl GroupStep {
        fn new(inner: &Qwen4EngineInner, g: usize) -> Result<Self> {
            let hp = &inner.hparams;
            let d = RowDims::new(hp);
            let m = &inner.gpus[inner.first_gpu].dev;
            Ok(Self {
                r_base: g * STEP_ROWS,
                lt_base: g * inner.logit_rows,
                rows: Vec::with_capacity(STEP_ROWS),
                ple_win: vec![0; STEP_ROWS * hp.ple_ngram_size.max(1)],
                ple_pin: m.alloc_pinned::<f32>(STEP_ROWS * d.embd)?,
                emb_pin: m.alloc_pinned::<f32>(STEP_ROWS * d.embd)?,
                top_v: m.alloc_pinned::<f32>(inner.logit_rows * LOGITS_TOPK)?,
                top_i: m.alloc_pinned::<u32>(inner.logit_rows * LOGITS_TOPK)?,
                n_logits: 0,
                latin_remapped: false,
                mtp_hin_ready: false,
                done: None,
            })
        }
    }

    /// Queues the move of residual rows `r0..r0+n` from one GPU to another (through pinned
    /// host memory, ordered by an event): the host does not wait, so the source GPU can go on
    /// with the next micro-batch while the destination works on this one.
    fn hop_rows(inner: &Qwen4EngineInner, from: usize, to: usize, r0: usize, n: usize) -> Result<()> {
        let (src, dst) = (&inner.gpus[from], &inner.gpus[to]);
        let hd = src.bufs.d.hc_dim;
        src.dev.dtoh_pinned_async(&at(&src.bufs.res_hc, r0 * hd), &src.hop_pin, r0 * hd, n * hd)?;
        let ev = src.dev.record_event()?;
        dst.dev.wait_event(&ev)?;
        dst.dev.htod_pinned_async(&src.hop_pin, r0 * hd, n * hd, &at(&dst.bufs.res_hc, r0 * hd))
    }

    /// QSA lightning indexer of one layer for every row, on the layer's GPU: stores each row's
    /// raw key in its sequence's cache and, for rows that see more blocks than the budget,
    /// writes the cells to attend to `idx_sel` row t. Fills the selection size per row
    /// (`None` = dense). Rows of one sequence are in position order, and the per-row kernels run
    /// in row order, so each row sees the blocks completed by the rows before it.
    #[allow(clippy::too_many_arguments)]
    fn encode_indexer_rows(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        ix: &QsaIndexerRefs,
        ip: &IndexerParams,
        rows: &[RowIn],
        b: &StepView,
        slots: &[SeqState],
        n_sel: &mut [Option<u32>],
    ) -> Result<()> {
        let g = &inner.gpus[layer.gpu];
        let (m, hp) = (&g.dev, &inner.hparams);
        let d = b.d;
        let n = rows.len();
        let l = layer.layer_idx;
        let kreg = b.idx_k_layer(l);
        mvr(m, &layer.buf, &ix.k_proj, &b.hc_mixed, d.embd, &kreg, d.idx_hd, n)?;
        if rows.iter().any(|r| IndexerState::needs_selection(ip, r.pos)) {
            mvr(m, &layer.buf, &ix.q_proj, &b.hc_mixed, d.embd, &b.idx_q, d.idx_q, n)?;
        }
        let (kp, hd, nh) = (ip.kpool as u32, ip.head_dim as u32, ip.n_head as u32);
        let n_top = ip.n_top_pools() as u32;
        let scale = 1.0 / (ip.head_dim as f32).sqrt();
        // Prompt chunks of text sequences: push and select every row of the run in a few launches.
        let mut done = [false; STEP_ROWS];
        let mut t0 = 0usize;
        while t0 < n {
            let r = &rows[t0];
            let mut t1 = t0 + 1;
            while t1 < n && rows[t1].slot == r.slot && rows[t1].pos == rows[t1 - 1].pos + 1 {
                t1 += 1;
            }
            let run = (t1 - t0) as u32;
            if (run >= QSA_ROWS_MIN || m.dpos_active()) && slots[r.slot].mm.is_none() && qsa_rows_on() {
                let Some(st) = slots[r.slot].indexer[l].as_ref() else {
                    bail!("layer {l}: slot {} tanpa cache indexer", r.slot);
                };
                m.idx_push_rows(&row(&kreg, t0, d.idx_hd), d.idx_hd as u64, &st.ring, &st.pooled, &layer.buf, ix.k_norm.offset,
                    r.pos, run, kp, hd, ip.n_rot, ip.rope_base, ip.eps)?;
                if IndexerState::needs_selection(ip, rows[t1 - 1].pos) {
                    let q = row(&b.idx_q, t0, d.idx_q);
                    m.head_norm_rope_rows(&q, d.idx_q as u64, &layer.buf, Some(ix.q_norm.offset), nh, hd, r.pos, hp.rope_base,
                        hp.rms_eps, true, hp.n_rot, run)?;
                    m.idx_select_rows(&q, d.idx_q as u64, &st.pooled, &row(&b.idx_sel, t0, d.max_sel), d.max_sel as u64,
                        r.pos, run, kp, n_top, nh, hd, scale)?;
                    for t in t0..t1 {
                        if IndexerState::needs_selection(ip, rows[t].pos) {
                            n_sel[t] = Some(n_top * kp + (rows[t].pos + 1) % kp);
                        }
                    }
                }
                done[t0..t1].iter_mut().for_each(|x| *x = true);
            }
            t0 = t1;
        }
        for (t, r) in rows.iter().enumerate() {
            if done[t] {
                continue;
            }
            let Some(st) = slots[r.slot].indexer[l].as_ref() else {
                bail!("layer {l}: slot {} tanpa cache indexer", r.slot);
            };
            // the pooled key of a completed block is roped at its first token's position
            let bpos = rope_pos(hp, &slots[r.slot], (r.pos + 1).saturating_sub(kp));
            m.idx_push(&row(&kreg, t, d.idx_hd), &st.ring, &st.pooled, &layer.buf, ix.k_norm.offset, r.pos, bpos, kp, hd,
                       ip.n_rot, ip.rope_base, ip.eps)?;
            if !IndexerState::needs_selection(ip, r.pos) {
                continue;
            }
            let q = row(&b.idx_q, t, d.idx_q);
            m.head_norm_rope(&q, &layer.buf, Some(ix.q_norm.offset), nh, hd, rope_pos(hp, &slots[r.slot], r.pos), hp.rope_base, hp.rms_eps, true,
                             hp.n_rot)?;
            let n_vis = (r.pos + 1) / kp;
            m.idx_score(&q, &st.pooled, &g.idx_scores, n_vis, nh, hd, scale)?;
            m.idx_topk(&g.idx_scores, &row(&b.idx_sel, t, d.max_sel), n_vis, n_top, kp, r.pos)?;
            n_sel[t] = Some(n_top * kp + (r.pos + 1) % kp);
        }
        Ok(())
    }

    /// Queues one layer for every row of the step: PLE, attention (per-row stateful ops in row
    /// order, batched weight matvecs), routed + shared experts, hyper-connection combines.
    /// `ri[t]` = index of row t among its sequence's rows of the whole step (picks the state copies).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn encode_layer_rows(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        rows: &[RowIn],
        ri: &[usize],
        r0: usize,
        slots: &mut [SeqState],
        host: &mut StepHost,
        attn_normed: bool,
        next_norm: Option<(&CudaSlice<u8>, u64)>,
    ) -> Result<()> {
        let nc = inner.n_copies;
        let se = StateElems::new(&inner.hparams);
        // (read, write) addresses of row t's state copy in a buffer of `nc` copies of `elems` floats
        let st_io = |buf: &CudaSlice<f32>, elems: usize, t: usize, cur: usize| -> (At, At) {
            (at(buf, (cur + ri[t]) % nc * elems), at(buf, (cur + ri[t] + 1) % nc * elems))
        };
        let g = &inner.gpus[layer.gpu];
        let view = g.bufs.view(r0);
        let (m, b, hp) = (&g.dev, &view, &inner.hparams);
        let d = b.d;
        let n = rows.len();
        let nn = n as u32;
        let l = layer.layer_idx;
        let w = &layer.buf;

        // 0. PLE n-gram injection
        let mut ple_attn_normed = attn_normed && layer.ple.is_none();
        if let Some(ple) = &layer.ple {
            let hc_dim = d.hc_dim as u32;
            mvr_segs(m, w, &[(&ple.key, &b.ple_key, d.hc_dim), (&ple.value, &b.ple_val, d.embd)], &b.ple_emb, d.embd, n)?;
            if ple_fused_on() {
                m.ple_norm_gate_norm_rows(
                    &b.ple_key,
                    &b.res_hc,
                    &b.ple_val,
                    w,
                    ple.norm_key.offset,
                    ple.norm_query.offset,
                    ple.norm_conv.offset,
                    &b.ple_gated,
                    &b.ple_normed,
                    hp.n_embd,
                    hp.hc,
                    hp.rms_eps,
                    nn,
                )?;
            } else {
                m.rmsnorm_rows(&b.ple_key, w, ple.norm_key.offset, &b.ple_key_n, hp.hc, hp.n_embd, hp.rms_eps, nn)?;
                m.rmsnorm_rows(&b.res_hc, w, ple.norm_query.offset, &b.ple_q_n, hp.hc, hp.n_embd, hp.rms_eps, nn)?;
                m.ple_gated_rows(&b.ple_key_n, &b.ple_q_n, &b.ple_val, &b.ple_gated, hp.n_embd, hp.hc, nn)?;
                m.rmsnorm_rows(&b.ple_gated, w, ple.norm_conv.offset, &b.ple_normed, hp.hc, hp.n_embd, hp.rms_eps, nn)?;
            }
            let hist = hp.ple_conv_kernel.saturating_sub(1) * (hp.ple_ngram_size as u32);
            let mut ple_done = [false; STEP_ROWS];
            let mut t0 = 0usize;
            while t0 < n {
                let slot = rows[t0].slot;
                let mut t1 = t0 + 1;
                while t1 < n && rows[t1].slot == slot && ri[t1] == ri[t1 - 1] + 1 {
                    t1 += 1;
                }
                let run = t1 - t0;
                if run >= GDN_MULTI_MIN && qsa_rows_on() {
                    let state = slots[slot].ple[l].as_ref().ok_or_else(|| anyhow!("layer {l}: state PLE hilang"))?;
                    let cur = slots[slot].cur;
                    let s_in = st_io(state, se.ple, t0, cur).0;
                    let s_last = at(state, (cur + ri[t0] + run) % nc * se.ple);
                    m.depthwise_conv1d_rows(
                        &row(&b.ple_normed, t0, d.hc_dim),
                        d.hc_dim as u64,
                        &s_in,
                        &s_last,
                        w,
                        ple.conv1d.offset,
                        &row(&b.ple_conv_out, t0, d.hc_dim),
                        d.hc_dim as u64,
                        hc_dim,
                        hp.ple_conv_kernel,
                        hp.ple_ngram_size as u32,
                        hist,
                        true,
                        run as u32,
                    )?;
                    ple_done[t0..t1].iter_mut().for_each(|x| *x = true);
                } else if (2..=4).contains(&run) {
                    let state = slots[slot].ple[l].as_ref().ok_or_else(|| anyhow!("layer {l}: state PLE hilang"))?;
                    let cur = slots[slot].cur;
                    let s_in = st_io(state, se.ple, t0, cur).0;
                    let outs: Vec<u64> = (t0..t1).map(|t| st_io(state, se.ple, t, cur).1.addr()).collect();
                    if m.depthwise_conv1d_keep(
                        &row(&b.ple_normed, t0, d.hc_dim),
                        d.hc_dim as u64,
                        &s_in,
                        &outs,
                        w,
                        ple.conv1d.offset,
                        &row(&b.ple_conv_out, t0, d.hc_dim),
                        d.hc_dim as u64,
                        hc_dim,
                        hp.ple_conv_kernel,
                        hp.ple_ngram_size as u32,
                        hist,
                        true,
                    )? {
                        ple_done[t0..t1].iter_mut().for_each(|x| *x = true);
                    }
                }
                t0 = t1;
            }
            for (t, r) in rows.iter().enumerate() {
                if ple_done[t] {
                    continue;
                }
                let state = slots[r.slot].ple[l].as_ref().ok_or_else(|| anyhow!("layer {l}: state PLE hilang"))?;
                let (s_in, s_out) = st_io(state, se.ple, t, slots[r.slot].cur);
                m.depthwise_conv1d_step(
                    &row(&b.ple_normed, t, d.hc_dim),
                    &s_in,
                    &s_out,
                    w,
                    ple.conv1d.offset,
                    &row(&b.ple_conv_out, t, d.hc_dim),
                    hc_dim,
                    hp.ple_conv_kernel,
                    hp.ple_ngram_size as u32,
                    hist,
                    true,
                )?;
            }
            if ple_fused_on() {
                m.add_three_rmsnorm_rows(
                    &b.res_hc,
                    &b.ple_gated,
                    &b.ple_conv_out,
                    hp.n_embd,
                    hp.hc,
                    w,
                    layer.hc_attn.norm.offset,
                    &b.hc_xn,
                    hp.rms_eps,
                    nn,
                )?;
                ple_attn_normed = true;
            } else {
                m.add_three_inplace(&b.res_hc, &b.ple_gated, &b.ple_conv_out, hc_dim * nn)?;
            }
        }

        // 1. Pre-attention hyper-connection mix
        encode_hc_mix_rows(m, hp, w, &layer.hc_attn, b, n, ple_attn_normed)?;

        // 2. Attention (Gated DeltaNet or Qwen sparse attention)
        match &layer.attn {
            LayerAttnKind::Gdn { wqkv, wqkv_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_beta, ssm_alpha, ssm_norm, ssm_out } => {
                mvr_segs(m, w, &[(wqkv, &b.gdn_qkv, d.qkv_ch), (wqkv_gate, &b.gdn_z, d.d_inner)], &b.hc_mixed, d.embd, n)?;
                mvr_segs(m, w, &[(ssm_beta, &b.gdn_beta, d.dt_rank), (ssm_alpha, &b.gdn_alpha, d.dt_rank)], &b.hc_mixed, d.embd, n)?;
                let k_floats = hp.ssm_n_group * hp.ssm_d_state;
                // Prompt chunks: the conv prep of a run of rows in one launch (final state only,
                // as gdn_recurrent_multi keeps only the run's last ssm state).
                let mut done = [false; STEP_ROWS];
                let mut t0 = 0usize;
                while t0 < n && qsa_rows_on() {
                    let slot = rows[t0].slot;
                    let mut t1 = t0 + 1;
                    while t1 < n && rows[t1].slot == slot && ri[t1] == ri[t1 - 1] + 1 {
                        t1 += 1;
                    }
                    let run = t1 - t0;
                    if run >= QSA_ROWS_MIN as usize && run >= GDN_MULTI_MIN {
                        let LayerRuntimeState::Gdn { conv_state, .. } = &slots[slot].layers[l] else {
                            bail!("Mismatch runtime state untuk layer {l}");
                        };
                        let cur = slots[slot].cur;
                        let conv_in = st_io(conv_state, se.conv, t0, cur).0;
                        let conv_last = at(conv_state, (cur + ri[t0] + run) % nc * se.conv);
                        let ok = m.gdn_prep_conv_l2_rows(&row(&b.gdn_qkv, t0, d.qkv_ch), d.qkv_ch as u64, &conv_in, &conv_last,
                            w, ssm_conv1d.offset, &row(&b.gdn_qkv_conv, t0, d.qkv_ch), d.qkv_ch as u64, d.qkv_ch as u32,
                            hp.ssm_d_conv, hp.ssm_d_conv.saturating_sub(1), hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps,
                            &row(&b.gdn_beta, t0, d.dt_rank), &row(&b.gdn_alpha, t0, d.dt_rank), d.dt_rank as u64,
                            ssm_dt.offset, ssm_a.offset, hp.ssm_dt_rank, run as u32)?;
                        if ok {
                            done[t0..t1].iter_mut().for_each(|x| *x = true);
                        }
                    }
                    t0 = t1;
                }
                // Decode / verify rows of one sequence (2-4): one launch, every row's state copy kept.
                let mut t0 = 0usize;
                while t0 < n {
                    let slot = rows[t0].slot;
                    let mut t1 = t0 + 1;
                    while t1 < n && rows[t1].slot == slot && ri[t1] == ri[t1 - 1] + 1 {
                        t1 += 1;
                    }
                    if !done[t0] && (2..=4).contains(&(t1 - t0)) {
                        let LayerRuntimeState::Gdn { conv_state, .. } = &slots[slot].layers[l] else {
                            bail!("Mismatch runtime state untuk layer {l}");
                        };
                        let cur = slots[slot].cur;
                        let conv_in = st_io(conv_state, se.conv, t0, cur).0;
                        let outs: Vec<u64> = (t0..t1).map(|t| st_io(conv_state, se.conv, t, cur).1.addr()).collect();
                        let ok = m.gdn_prep_conv_l2_keep(&row(&b.gdn_qkv, t0, d.qkv_ch), d.qkv_ch as u64, &conv_in, &outs,
                            w, ssm_conv1d.offset, &row(&b.gdn_qkv_conv, t0, d.qkv_ch), d.qkv_ch as u64, d.qkv_ch as u32,
                            hp.ssm_d_conv, hp.ssm_d_conv.saturating_sub(1), hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps,
                            &row(&b.gdn_beta, t0, d.dt_rank), &row(&b.gdn_alpha, t0, d.dt_rank), d.dt_rank as u64,
                            ssm_dt.offset, ssm_a.offset, hp.ssm_dt_rank)?;
                        if ok {
                            done[t0..t1].iter_mut().for_each(|x| *x = true);
                        }
                    }
                    t0 = t1;
                }
                for (t, r) in rows.iter().enumerate() {
                    if done[t] {
                        continue;
                    }
                    let LayerRuntimeState::Gdn { conv_state, .. } = &slots[r.slot].layers[l] else {
                        bail!("Mismatch runtime state untuk layer {l}");
                    };
                    let cur = slots[r.slot].cur;
                    let (conv_in, conv_out) = st_io(conv_state, se.conv, t, cur);
                    let (beta, alpha) = (row(&b.gdn_beta, t, d.dt_rank), row(&b.gdn_alpha, t, d.dt_rank));
                    let conv = row(&b.gdn_qkv_conv, t, d.qkv_ch);
                    let hist = hp.ssm_d_conv.saturating_sub(1);
                    // beta/alpha prep, the conv step and the Q/K L2 norms in one launch if possible
                    let fused = m.gdn_prep_conv_l2(&row(&b.gdn_qkv, t, d.qkv_ch), &conv_in, &conv_out, w, ssm_conv1d.offset,
                        &conv, d.qkv_ch as u32, hp.ssm_d_conv, hist, hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps,
                        &beta, &alpha, ssm_dt.offset, ssm_a.offset, hp.ssm_dt_rank)?;
                    if !fused {
                        m.gdn_beta_gate_prep(&beta, &alpha, w, ssm_dt.offset, ssm_a.offset, hp.ssm_dt_rank)?;
                        m.depthwise_conv1d_step(
                            &row(&b.gdn_qkv, t, d.qkv_ch),
                            &conv_in,
                            &conv_out,
                            w,
                            ssm_conv1d.offset,
                            &conv,
                            d.qkv_ch as u32,
                            hp.ssm_d_conv,
                            1,
                            hist,
                            true,
                        )?;
                        // L2-normalise Q then K heads inside gdn_qkv_conv ([Q | K | V])
                        m.gdn_l2_norm(&conv, 0, hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps)?;
                        m.gdn_l2_norm(&conv, k_floats, hp.ssm_n_group, hp.ssm_d_state, hp.rms_eps)?;
                    }
                }
                // Recurrent state update: a run of >= GDN_MULTI_MIN consecutive rows of one sequence
                // (a prompt chunk) keeps the state on chip and writes only its final copy; shorter
                // runs (decode, MTP verify) keep one step per row, so every row's state copy exists.
                let mut t0 = 0usize;
                while t0 < n {
                    let slot = rows[t0].slot;
                    let mut t1 = t0 + 1;
                    while t1 < n && rows[t1].slot == slot && ri[t1] == ri[t1 - 1] + 1 {
                        t1 += 1;
                    }
                    let LayerRuntimeState::Gdn { ssm_state, .. } = &slots[slot].layers[l] else {
                        bail!("Mismatch runtime state untuk layer {l}");
                    };
                    let cur = slots[slot].cur;
                    let run = t1 - t0;
                    let multi = run >= GDN_MULTI_MIN && {
                        let ssm_in = st_io(ssm_state, se.ssm, t0, cur).0;
                        let ssm_last = at(ssm_state, (cur + ri[t0] + run) % nc * se.ssm);
                        m.gdn_recurrent_multi(&row(&b.gdn_qkv_conv, t0, d.qkv_ch), d.qkv_ch as u32,
                            &row(&b.gdn_beta, t0, d.dt_rank), &row(&b.gdn_alpha, t0, d.dt_rank), d.dt_rank as u32,
                            &ssm_in, &ssm_last, &row(&b.gdn_raw, t0, d.d_inner), d.d_inner as u32,
                            hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state, run as u32)?
                    };
                    // decode / verify rows: one launch, every row's state copy written
                    let keep = !multi && run <= 4 && {
                        let ssm_in = st_io(ssm_state, se.ssm, t0, cur).0;
                        let outs: Vec<u64> = (t0..t1).map(|t| st_io(ssm_state, se.ssm, t, cur).1.addr()).collect();
                        m.gdn_recurrent_keep(&row(&b.gdn_qkv_conv, t0, d.qkv_ch), d.qkv_ch as u32,
                            &row(&b.gdn_beta, t0, d.dt_rank), &row(&b.gdn_alpha, t0, d.dt_rank), d.dt_rank as u32,
                            &ssm_in, &outs, &row(&b.gdn_raw, t0, d.d_inner), d.d_inner as u32,
                            hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state)?
                    };
                    if !multi && !keep {
                        for t in t0..t1 {
                            let (ssm_in, ssm_out) = st_io(ssm_state, se.ssm, t, cur);
                            let (beta, alpha) = (row(&b.gdn_beta, t, d.dt_rank), row(&b.gdn_alpha, t, d.dt_rank));
                            let conv = row(&b.gdn_qkv_conv, t, d.qkv_ch);
                            let raw = row(&b.gdn_raw, t, d.d_inner);
                            m.gdn_recurrent_step(&conv, &beta, &alpha, &ssm_in, &ssm_out, &raw, hp.ssm_n_group, hp.ssm_dt_rank, hp.ssm_d_state)?;
                        }
                    }
                    t0 = t1;
                }
                // Gated norm of every row at once (rows are contiguous groups of the same norm)
                m.gdn_norm_gated_sigmoid(&b.gdn_raw, w, ssm_norm.offset, &b.gdn_z, &b.gdn_normed,
                    hp.ssm_dt_rank * nn, hp.ssm_d_state, hp.rms_eps)?;
                mvr(m, w, ssm_out, &b.gdn_normed, d.d_inner, &b.blk_out, d.embd, n)?;
            }
            LayerAttnKind::Qsa { wq, wk, wv, wo, q_norm, k_norm, indexer } => {
                let mut n_sel = [None::<u32>; STEP_ROWS];
                if let (Some(ix), Some(ip)) = (indexer, hp.indexer.as_ref()) {
                    encode_indexer_rows(inner, layer, ix, ip, rows, b, slots, &mut n_sel[..n])?;
                }
                mvr_segs(
                    m,
                    w,
                    &[(wq, &b.qsa_q_full, 2 * d.q_dim), (wk, &b.qsa_k, d.kv_dim), (wv, &b.qsa_v, d.kv_dim)],
                    &b.hc_mixed,
                    d.embd,
                    n,
                )?;
                let kq_scale = 1.0 / (hp.head_dim as f32).sqrt();
                // Prompt chunks of text sequences: the per-row ops below in one launch each.
                let mut done = [false; STEP_ROWS];
                let mut t0 = 0usize;
                while t0 < n {
                    let r = &rows[t0];
                    let mut t1 = t0 + 1;
                    while t1 < n && rows[t1].slot == r.slot && rows[t1].pos == rows[t1 - 1].pos + 1 {
                        t1 += 1;
                    }
                    let run = (t1 - t0) as u32;
                    // Also batch MTP verify runs (run >= 2): packs 2 rows per Tensor Core MMA
                    // (halves KV reads and QSA kernel launches on decode & prefill).
                    if (run >= 2 || m.dpos_active()) && slots[r.slot].mm.is_none() && qsa_rows_on() {
                        let (LayerRuntimeState::Qsa, Some(pool)) = (&slots[r.slot].layers[l], &inner.kv_pool[l]) else {
                            bail!("Mismatch runtime state untuk layer {l}");
                        };
                        let pages = Some(KvPages { table: at(&inner.kv_pt[layer.gpu], r.slot * kv_max_pages(hp)).0, shift: KV_PAGE_SHIFT });
                        let (qd, kvd) = (d.q_dim as u64, d.kv_dim as u64);
                        let sel = match (indexer, hp.indexer.as_ref()) {
                            (Some(_), Some(ip)) if IndexerState::needs_selection(ip, rows[t1 - 1].pos) => {
                                Some((row(&b.idx_sel, t0, d.max_sel).addr(), d.max_sel as u64, ip.kpool as u32, ip.n_top_pools() as u32))
                            }
                            _ => None,
                        };
                        let q = row(&b.qsa_q, t0, d.q_dim);
                        let ok = {
                            m.qsa_split_rows(&row(&b.qsa_q_full, t0, 2 * d.q_dim), 2 * qd, w, q_norm.offset, &q, qd,
                                &row(&b.qsa_gate, t0, d.q_dim), qd, hp.n_head, hp.head_dim, r.pos, hp.n_rot, hp.rope_base, hp.rms_eps, run)?;
                            let kk = row(&b.qsa_k, t0, d.kv_dim);
                            m.head_norm_rope_rows(&kk, kvd, w, Some(k_norm.offset), hp.n_head_kv, hp.head_dim, r.pos, hp.rope_base,
                                hp.rms_eps, true, hp.n_rot, run)?;
                            match pool {
                                KvPool::F16(k_buf, v_buf) => {
                                    m.kv_store_f16_rows(&kk, &row(&b.qsa_v, t0, d.kv_dim), kvd, k_buf, v_buf, hp.n_head_kv, hp.head_dim,
                                        hp.max_ctx, r.pos, pages, run)?;
                                    m.gqa_attention_rows(&q, qd, k_buf, v_buf, &row(&b.qsa_attn_tmp, t0, d.q_dim), qd, hp.n_head,
                                        hp.n_head_kv, hp.head_dim, hp.max_ctx, sel, r.pos, run, kq_scale, pages)?
                                }
                                KvPool::Q8 { k, ks, v, vs } => {
                                    m.kv_store_q8_rows(&kk, &row(&b.qsa_v, t0, d.kv_dim), kvd, k, ks, v, vs, hp.n_head_kv, hp.head_dim,
                                        hp.max_ctx, r.pos, pages, run)?;
                                    m.gqa_attention_q8_rows(&q, qd, k, ks, v, vs, &row(&b.qsa_attn_tmp, t0, d.q_dim), qd, hp.n_head,
                                        hp.n_head_kv, hp.head_dim, hp.max_ctx, sel, r.pos, run, kq_scale, pages)?
                                }
                            }
                        };
                        if !ok {
                            bail!("layer {l}: attention batch tidak didukung untuk layout ini");
                        }
                        done[t0..t1].iter_mut().for_each(|x| *x = true);
                    }
                    t0 = t1;
                }
                for (t, r) in rows.iter().enumerate() {
                    if done[t] {
                        continue;
                    }
                    let (LayerRuntimeState::Qsa, Some(pool)) = (&slots[r.slot].layers[l], &inner.kv_pool[l]) else {
                        bail!("Mismatch runtime state untuk layer {l}");
                    };
                    let max_seq = &hp.max_ctx;
                    let pages = Some(KvPages {
                        table: at(&inner.kv_pt[layer.gpu], r.slot * kv_max_pages(hp)).0,
                        shift: KV_PAGE_SHIFT,
                    });
                    let (q, kk, vv) = (row(&b.qsa_q, t, d.q_dim), row(&b.qsa_k, t, d.kv_dim), row(&b.qsa_v, t, d.kv_dim));
                    let out = row(&b.qsa_attn_tmp, t, d.q_dim);
                    m.qsa_split_q_gate_norm_rope(
                        &row(&b.qsa_q_full, t, 2 * d.q_dim),
                        w,
                        q_norm.offset,
                        &q,
                        &row(&b.qsa_gate, t, d.q_dim),
                        hp.n_head,
                        hp.head_dim,
                        rope_pos(hp, &slots[r.slot], r.pos),
                        hp.n_rot,
                        hp.rope_base,
                        hp.rms_eps,
                    )?;
                    m.head_norm_rope(&kk, w, Some(k_norm.offset), hp.n_head_kv, hp.head_dim, rope_pos(hp, &slots[r.slot], r.pos), hp.rope_base, hp.rms_eps, true, hp.n_rot)?;
                    match pool {
                        KvPool::F16(k_buf, v_buf) => {
                            m.kv_store_f16(&kk, &vv, k_buf, v_buf, hp.n_head_kv, hp.head_dim, *max_seq, r.pos, pages)?;
                            match n_sel[t] {
                                Some(k) => m.gqa_attention_f16_sel(
                                    &q, k_buf, v_buf, &out, hp.n_head, hp.n_head_kv, hp.head_dim, *max_seq,
                                    &row(&b.idx_sel, t, d.max_sel), k, kq_scale, pages,
                                )?,
                                None => m.gqa_attention_f16(
                                    &q, k_buf, v_buf, &out, hp.n_head, hp.n_head_kv, hp.head_dim, *max_seq,
                                    0, r.pos + 1, kq_scale, pages,
                                )?,
                            }
                        }
                        KvPool::Q8 { k: k_buf, ks, v: v_buf, vs } => {
                            m.kv_store_q8(&kk, &vv, k_buf, ks, v_buf, vs, hp.n_head_kv, hp.head_dim, *max_seq, r.pos, pages)?;
                            match n_sel[t] {
                                Some(k) => m.gqa_attention_q8_sel(
                                    &q, k_buf, ks, v_buf, vs, &out, hp.n_head, hp.n_head_kv, hp.head_dim, *max_seq,
                                    &row(&b.idx_sel, t, d.max_sel), k, kq_scale, pages,
                                )?,
                                None => m.gqa_attention_q8(
                                    &q, k_buf, ks, v_buf, vs, &out, hp.n_head, hp.n_head_kv, hp.head_dim, *max_seq,
                                    0, r.pos + 1, kq_scale, pages,
                                )?,
                            }
                        }
                    }
                }
                m.mul_sigmoid_gate(&b.qsa_attn_tmp, &b.qsa_gate, (d.q_dim * n) as u32)?;
                mvr(m, w, wo, &b.qsa_attn_tmp, d.q_dim, &b.blk_out, d.embd, n)?;
            }
        }

        // 3. Post-attention hyper-connection combine + the pre-FFN norm (one launch), then the mix
        m.hc_combine_rmsnorm_rows(&b.res_hc, &b.blk_out, &b.hc_inject, hp.n_embd, hp.hc, w,
            layer.hc_ffn.norm.offset, &b.hc_xn, hp.rms_eps, nn)?;
        encode_hc_mix_rows(m, hp, w, &layer.hc_ffn, b, n, true)?;

        // 4. Router; 5. resident gated shared expert:
        //    moe_out = routed experts + down(swiglu(gate, up)) * sigmoid(gate_inp · x);
        // 6. post-FFN hyper-connection combine.
        // The shared expert's gate scalar reads x like the router: one launch when stored next to it.
        let sg_inp = layer.shexp_gate_inp.filter(|_| layer.shexp_gate.is_some() && layer.shexp_up.is_some() && layer.shexp_down.is_some());
        match &sg_inp {
            Some(gi) => {
                let rt = &layer.router_weight;
                let pair = [(rt, &b.router_logits as &dyn DevAddr, d.n_expert), (gi, &b.sh_scalar as &dyn DevAddr, 1)];
                let rev = [pair[1], pair[0]];
                let first_is_router = gi.offset > rt.offset;
                mvr_segs(m, w, if first_is_router { &pair } else { &rev }, &b.hc_mixed, d.embd, n)?;
            }
            None => mvr(m, w, &layer.router_weight, &b.hc_mixed, d.embd, &b.router_logits, d.n_expert, n)?,
        }
        let routed = g.routed.as_ref().filter(|r| r.has_layer(l));
        // Few-row steps: the shared expert rides in the routed expert launches (same sums).
        let sh_fused = match (routed, layer.shexp_gate, layer.shexp_up, layer.shexp_down) {
            (Some(r), Some(sg), Some(su), Some(sd)) if layer.shexp_gate_inp.is_some() => {
                let q = |t: &TensorRef| (t.ggml_type, t.rows, t.cols, t.offset as usize);
                m.routed_can_fuse_shexp(r, l, &b.hc_mixed, hp.n_embd, nn, [q(&sg), q(&su), q(&sd)]).then(|| ShexpFused {
                    w: w.addr(),
                    gate_off: sg.offset as u64,
                    up_off: su.offset as u64,
                    down_off: sd.offset as u64,
                    mid: b.sh_mid.addr(),
                    down_out: b.sh_down.addr(),
                })
            }
            _ => None,
        };
        let shexp = match (layer.shexp_gate_inp, layer.shexp_gate, layer.shexp_up, layer.shexp_down) {
            (Some(_), Some(_), Some(_), Some(_)) if sh_fused.is_some() => true,
            (Some(_), Some(sg), Some(su), Some(sd)) => {
                mvr_segs(m, w, &[(&sg, &b.sh_gate, d.ff_sh), (&su, &b.sh_up, d.ff_sh)], &b.hc_mixed, d.embd, n)?;
                m.swiglu_separate(&b.sh_gate, &b.sh_up, &b.sh_mid, (d.ff_sh * n) as u32, 0.0)?;
                mvr(m, w, &sd, &b.sh_mid, d.ff_sh, &b.sh_down, d.embd, n)?;
                true
            }
            _ => false,
        };
        if let Some(r) = routed {
            // Expert choice and compute stay on the GPU: no host round trip for this layer. The
            // expert combine, the shared-expert add, the hc combine (and optionally the next
            // layer's pre-attention rmsnorm) are one launch.
            m.router_topk(r, &b.router_logits, nn)?;
            let shared: Option<(&dyn DevAddr, &dyn DevAddr)> = shexp.then_some((&b.sh_down, &b.sh_scalar));
            let nn_arg = next_norm.map(|(nw, noff)| (nw, noff, &b.hc_xn, hp.rms_eps));
            if let Some(ep) = inner.ep.as_ref().filter(|e| layer.gpu == e.primary && l < inner.layers.len()) {
                let gw = &inner.gpus[ep.worker];
                let rw = gw.routed.as_ref().ok_or_else(|| anyhow!("EP=2 worker tanpa routing GPU"))?;
                let n_x = n * d.embd;
                let n_sel = n * (hp.n_expert_used as usize);
                // 1. Send (hc_mixed, sel_idx, sel_w) from Primary -> Worker
                if ep.p2p {
                    m.memcpy_peer_async(&gw.dev, ep.worker_in.addr(), b.hc_mixed.addr(), n_x * 4)?;
                    m.memcpy_peer_async(&gw.dev, rw.sel_idx().addr(), r.sel_idx().addr(), n_sel * 4)?;
                    m.memcpy_peer_async(&gw.dev, rw.sel_w().addr(), r.sel_w().addr(), n_sel * 4)?;
                    let ev_in = m.record_event()?;
                    gw.dev.wait_event(&ev_in)?;
                } else {
                    m.dtoh_pinned_async(&b.hc_mixed, &ep.pin_in, 0, n_x)?;
                    m.dtoh_pinned_async(r.sel_idx(), &ep.pin_sel_idx, 0, n_sel)?;
                    m.dtoh_pinned_async(r.sel_w(), &ep.pin_sel_w, 0, n_sel)?;
                    m.sync_stream()?;
                    gw.dev.htod_pinned_async(&ep.pin_in, 0, n_x, &ep.worker_in)?;
                    gw.dev.htod_pinned_async(&ep.pin_sel_idx, 0, n_sel, rw.sel_idx())?;
                    gw.dev.htod_pinned_async(&ep.pin_sel_w, 0, n_sel, rw.sel_w())?;
                }
                // 2. Launch BOTH GPUs' routed experts concurrently!
                gw.dev.moe_experts_routed(rw, l, &ep.worker_in, &ep.worker_out, hp.n_embd, true, 0.0, nn)?;
                let ev_out = if ep.p2p {
                    gw.dev.memcpy_peer_async(m, ep.primary_remote_out.addr(), ep.worker_out.addr(), n_x * 4)?;
                    Some(gw.dev.record_event()?)
                } else {
                    gw.dev.dtoh_pinned_async(&ep.worker_out, &ep.pin_out, 0, n_x)?;
                    None
                };
                m.moe_routed_down_only(r, l, &b.hc_mixed, hp.n_embd, nn, sh_fused.as_ref())?;
                // 3. Receive Worker partial sum and fuse reduce + shared + HC combine + next_norm
                if let Some(ev) = ev_out {
                    m.wait_event(&ev)?;
                } else {
                    gw.dev.sync_stream()?;
                    m.htod_pinned_async(&ep.pin_out, 0, n_x, &ep.primary_remote_out)?;
                }
                m.moe_tail_only(r, hp.n_embd, nn, shared, &b.moe_out, &b.res_hc, &b.hc_inject, hp.hc, nn_arg, Some(&ep.primary_remote_out))?;
            } else {
                m.moe_experts_routed_tail(r, l, &b.hc_mixed, hp.n_embd, nn, shared, sh_fused.as_ref(), &b.moe_out, &b.res_hc,
                    &b.hc_inject, hp.hc, nn_arg)?;
            }
        } else {
            encode_moe_host_rows(inner, layer, b, n, host)?;
            if shexp {
                m.add_sigmoid_scalar_mul_rows(&b.moe_out, &b.sh_down, &b.sh_scalar, hp.n_embd, nn)?;
            }
            if let Some((nw, noff)) = next_norm {
                m.hc_combine_rmsnorm_rows(&b.res_hc, &b.moe_out, &b.hc_inject, hp.n_embd, hp.hc, nw, noff, &b.hc_xn, hp.rms_eps, nn)?;
            } else {
                m.hc_combine_rows(&b.res_hc, &b.moe_out, &b.hc_inject, hp.n_embd, hp.hc, nn)?;
            }
        }
        Ok(())
    }

    /// Host-routed experts of one layer for `n` rows: read the router logits, pick each row's
    /// experts, fetch the step's unique experts from NVMe in sub-batches that fit the slot pool,
    /// and queue every row's experts.
    fn encode_moe_host_rows(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        b: &StepView,
        n: usize,
        host: &mut StepHost,
    ) -> Result<()> {
        let g = &inner.gpus[layer.gpu];
        let (m, hp) = (&g.dev, &inner.hparams);
        let ne = hp.n_expert;
        // This read also waits for the queued work.
        m.dtoh_f32(&b.router_logits, &mut host.router[..n * ne])?;
        let selected: Vec<Vec<(usize, f32)>> =
            (0..n).map(|t| select_topk_softmax(&host.router[t * ne..(t + 1) * ne], hp.n_expert_used)).collect();
        let cap = g.cache.capacity();
        let mut seen = vec![false; ne];
        let mut unique: Vec<ExpertKey> = Vec::with_capacity(ne);
        let mut slot_lut: Vec<Option<(usize, SlotTensorOffsets)>> = vec![None; ne];
        let mut dispatch: Vec<(usize, SlotTensorOffsets, f32)> = Vec::with_capacity(hp.n_expert_used);
        let mut t0 = 0usize;
        while t0 < n {
            seen.fill(false);
            unique.clear();
            let mut t1 = t0;
            while t1 < n {
                let added = selected[t1].iter().filter(|&&(e, _)| !seen[e]).count();
                if t1 > t0 && unique.len() + added > cap {
                    break;
                }
                for &(e, _) in &selected[t1] {
                    if !seen[e] {
                        seen[e] = true;
                        unique.push(ExpertKey { layer: layer.layer_idx as u16, expert: e as u16 });
                    }
                }
                t1 += 1;
            }
            let resolved = g.cache.fetch_experts_batch(&unique)?;
            m.sync_resolved(&g.cache, &resolved)?;
            slot_lut.fill(None);
            for r in &resolved {
                slot_lut[r.key.expert as usize] = Some((r.slot_idx, r.offsets));
            }
            for (t, sel) in selected.iter().enumerate().take(t1).skip(t0) {
                dispatch.clear();
                for &(e, wt) in sel {
                    if let Some((slot, off)) = slot_lut[e] {
                        dispatch.push((slot, off, wt));
                    }
                }
                m.moe_experts(&row(&b.hc_mixed, t, b.d.embd), &dispatch, &row(&b.moe_out, t, b.d.embd), hp.n_embd, true, 0.0)?;
            }
            // The slots are reused by the next sub-batch's fetch: let this one finish first.
            if t1 < n {
                m.synchronize()?;
            }
            t0 = t1;
        }
        Ok(())
    }

    /// Queues one forward step of a group over `grp.rows` (tokens of one or more sequences;
    /// rows of the same sequence consecutive and in position order; `grp.ple_win` filled).
    /// Only the synchronous parts (host routing, indexer selections) block the host; the step
    /// ends with an event, so another group's step can be queued while this one runs.
    /// `split` cuts the rows into one micro-batch per pipeline stage (GPU k works on part i
    /// while GPU k+1 works on part i-1; causality holds per layer since each GPU runs the parts
    /// in order, so one sequence's rows may be split too).
    fn enqueue_step(
        inner: &Qwen4EngineInner,
        grp: &mut GroupStep,
        slots: &mut [SeqState],
        host: &mut StepHost,
        split: bool,
        all_latin: bool,
    ) -> Result<()> {
        let n = grp.rows.len();
        grp.n_logits = 0;
        grp.latin_remapped = false;
        grp.mtp_hin_ready = false;
        grp.done = None;
        if n == 0 {
            return Ok(());
        }
        if n > STEP_ROWS {
            bail!("forward step {n} baris > {STEP_ROWS}");
        }
        let hp = &inner.hparams;
        let n_layer = inner.layers.len();
        let rb = grp.r_base;

        // PLE n-gram embeddings (host) -> every GPU hosting a PLE layer
        if !inner.ple_gpus.is_empty() {
            let embd = hp.n_embd as usize;
            let t_ple = Instant::now();
            load_ple_rows(inner, &grp.ple_win, n, grp.ple_pin.as_mut_slice())?;
            trace_add(5, t_ple);
            for &gi in &inner.ple_gpus {
                let g = &inner.gpus[gi];
                g.dev.htod_pinned_async(&grp.ple_pin, 0, n * embd, &at(&g.bufs.ple_emb, rb * embd))?;
            }
        }

        static NO_PIPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pipe_ok = !*NO_PIPE.get_or_init(|| std::env::var_os("CMOD_QWEN4_NO_PIPELINE").is_some());
        // Index of each row among its sequence's rows of this step (rows of a sequence are
        // consecutive): picks the recurrent state copies the row reads and writes.
        let mut ri = vec![0usize; n];
        for t in 1..n {
            if grp.rows[t].slot == grp.rows[t - 1].slot {
                ri[t] = ri[t - 1] + 1;
            }
        }
        let stages = 1 + inner.layers.windows(2).filter(|w| w[0].gpu != w[1].gpu).count();
        // Micro-batches re-read every weight: worth it only for prompt-sized steps, not for a few
        // decode / verify rows.
        const MIN_SPLIT_ROWS: usize = 8;
        let n_mb = if pipe_ok && split && n >= MIN_SPLIT_ROWS { stages.min(n) } else { 1 };
        let use_stage_graph = inner.ep.is_none() && stage_graph_on()
            && graphs_ok()
            && n_mb == 1
            && n <= graph_max_rows()
            && grp.rows.iter().all(|r| slots[r.slot].mm.is_none())
            && inner.layers.iter().all(|l| inner.gpus[l.gpu].routed.as_ref().is_some_and(|r| r.has_layer(l.layer_idx)));

        let mut l_base = 0usize;
        let mut cur = inner.first_gpu;
        let mut mtp_copied_early = false;
        for mb in 0..n_mb {
            let (t0, t1) = (mb * n / n_mb, (mb + 1) * n / n_mb);
            let r0 = rb + t0;
            let nm = t1 - t0;
            let mrows = &grp.rows[t0..t1];
            let lrows: Vec<usize> = mrows.iter().enumerate().filter(|(_, r)| r.logits).map(|(t, _)| t).collect();
            let n_l = lrows.len();
            if n_l > 0 && (l_base + n_l) * LOGITS_TOPK > grp.top_v.len() {
                bail!("forward step: {} baris logits > kapasitas", l_base + n_l);
            }

            // Embed every token -> repeat across the hyper-connection streams
            let g0 = &inner.gpus[inner.first_gpu];
            let v0 = g0.bufs.view(r0);
            let use_batched_emb = nm >= 4 && CudaMoeDevice::supports_embed_rows(inner.tok_embd_type, hp.n_embd);
            if use_batched_emb {
                let ids: Vec<u32> = mrows.iter().map(|r| r.tok).collect();
                // SAFETY: group regions `r0..r0+nm` are disjoint across in-flight groups and
                // `worker_loop` is the sole writer of `tok_ids_pin`.
                unsafe { g0.tok_ids_pin.write_region(r0, &ids) };
                g0.dev.htod_pinned_async(&g0.tok_ids_pin, r0, nm, &at(&g0.tok_ids_dev, r0))?;
            }

            if use_stage_graph {
                for g in &inner.gpus {
                    g.dev.reserve_attn_partial(hp.n_head, hp.head_dim)?;
                }
                let stage_key = |gi: usize, nl: usize| -> u64 {
                    (1u64 << 60) | ((gi as u64) << 16) | ((nm as u64) << 8) | (nl as u64)
                };
                cur = inner.first_gpu;
                inner.gpus[cur].dev.capture_begin()?;
                let res: Result<()> = (|| {
                    if use_batched_emb {
                        g0.dev.embed_rows(inner.tok_embd_type, &inner.tok_embd_buf, &v0.tok_x, &at(&g0.tok_ids_dev, r0), hp.n_embd, 1.0, nm as u32)?;
                    } else {
                        for (t, r) in mrows.iter().enumerate() {
                            g0.dev.embed_row(inner.tok_embd_type, &inner.tok_embd_buf, &row(&v0.tok_x, t, v0.d.embd), r.tok, hp.n_embd, 1.0)?;
                        }
                    }
                    g0.dev.hc_init_rows(&v0.tok_x, &v0.res_hc, hp.n_embd, hp.hc, nm as u32)?;
                    for l in 0..n_layer {
                        let layer = &inner.layers[l];
                        if layer.gpu != cur {
                            inner.gpus[cur].dev.capture_end_launch(stage_key(cur, 0))?;
                            hop_rows(inner, cur, layer.gpu, r0, nm)?;
                            cur = layer.gpu;
                            inner.gpus[cur].dev.capture_begin()?;
                        }
                        encode_layer_rows(inner, layer, mrows, &ri[t0..t1], r0, slots, host, false, None)?;
                    }
                    if n_l > 0 {
                        if cur != inner.last_gpu {
                            inner.gpus[cur].dev.capture_end_launch(stage_key(cur, 0))?;
                            hop_rows(inner, cur, inner.last_gpu, r0, nm)?;
                            cur = inner.last_gpu;
                            inner.gpus[cur].dev.capture_begin()?;
                        }
                        let gl = &inner.gpus[inner.last_gpu];
                        let (m, b) = (&gl.dev, &gl.bufs);
                        let v = b.view(r0);
                        let d = b.d;
                        let lb = grp.lt_base + l_base;
                        encode_hc_mix_rows(m, hp, &inner.hc_head_buf, &inner.hc_head, &v, nm, false)?;
                        for (j, &t) in lrows.iter().enumerate() {
                            m.dtod_f32(&row(&b.out_x, lb + j, d.embd), &row(&v.hc_mixed, t, d.embd), d.embd)?;
                        }
                        m.launch_matvec_rows(
                            &inner.output_buf,
                            0,
                            inner.output_type,
                            hp.n_vocab,
                            hp.n_embd,
                            &row(&b.out_x, lb, d.embd),
                            d.embd,
                            &row(&b.logits, lb, d.n_vocab),
                            d.n_vocab,
                            n_l,
                        )?;
                        let cand = logits_topk_cand_len(hp.n_vocab);
                        m.logits_topk_rows(
                            &row(&b.logits, lb, d.n_vocab),
                            hp.n_vocab,
                            d.n_vocab as u64,
                            &row(&b.topk_cand_v, lb, cand),
                            &row(&b.topk_cand_i, lb, cand),
                            cand as u64,
                            &row(&b.topk_v, lb, LOGITS_TOPK),
                            &row(&b.topk_i, lb, LOGITS_TOPK),
                            LOGITS_TOPK as u64,
                            n_l as u32,
                        )?;
                    }
                    inner.gpus[cur].dev.capture_end_launch(stage_key(cur, n_l))
                })();
                if let Err(e) = res {
                    inner.gpus[cur].dev.capture_abort();
                    return Err(e);
                }
                l_base += n_l;
                continue;
            }

            let batched_emb = use_batched_emb
                && g0.dev.embed_rows(inner.tok_embd_type, &inner.tok_embd_buf, &v0.tok_x, &at(&g0.tok_ids_dev, r0), hp.n_embd, 1.0, nm as u32)?;
            for (t, r) in mrows.iter().enumerate() {
                if !batched_emb {
                    g0.dev.embed_row(inner.tok_embd_type, &inner.tok_embd_buf, &row(&v0.tok_x, t, v0.d.embd), r.tok, hp.n_embd, 1.0)?;
                }
                // image tokens: the vision encoder's embedding instead (queued after the token
                // embedding; the staging rows are free again once this group's step completed)
                if let Some(e) = slots[r.slot].mm.as_ref().and_then(|m| m.embd_at(r.pos as usize, v0.d.embd)) {
                    let off = (t0 + t) * v0.d.embd;
                    grp.emb_pin.as_mut_slice()[off..off + v0.d.embd].copy_from_slice(e);
                    g0.dev.htod_pinned_async(&grp.emb_pin, off, v0.d.embd, &row(&v0.tok_x, t, v0.d.embd))?;
                }
            }
            g0.dev.hc_init_rows(&v0.tok_x, &v0.res_hc, hp.n_embd, hp.hc, nm as u32)?;

            cur = inner.first_gpu;
            let ri_slice = &ri[t0..t1];
            let sprof = stage_prof_on();
            let t_sprof0 = if sprof {
                inner.gpus[cur].dev.synchronize()?;
                Some(Instant::now())
            } else {
                None
            };
            let mut sprof_gpu_ms = [0.0f64; 4];
            let mut sprof_hop_ms = 0.0f64;
            let mut t_stage = t_sprof0;
            // Single-sequence decode/verify steps:
            // - With `stage_dpos_on` (default): capture ALL contiguous routed layers on a GPU
            //   (both GDN and QSA!) into ONE cached CUgraphExec using device-side `d_pos` (4-byte
            //   async HtoD) + power-of-2 bucketed `n_split`/`idx_nvis` -> 1 `cuGraphLaunch` per GPU!
            // - Fallback (`CMOD_STAGE_DPOS=0`): cache contiguous GDN layer runs only.
            let stage_dpos_on = stage_dpos_on();
            let single_seq_consec = inner.ep.is_none() && gdn_cached_graph_on()
                && graphs_ok()
                && nm <= graph_max_rows()
                && !mrows.is_empty()
                && mrows.iter().all(|r| r.slot == mrows[0].slot)
                && slots[mrows[0].slot].mm.is_none()
                && ri_slice.iter().enumerate().all(|(i, &v)| v == i);
            let consec_pos = single_seq_consec
                && mrows.windows(2).all(|w| w[1].pos == w[0].pos + 1);
            let full_stage_slot = (stage_dpos_on && qsa_rows_on() && consec_pos && nm <= 4)
                .then_some(mrows[0].slot);
            let gdn_replay_slot = single_seq_consec.then_some(mrows[0].slot);
            let mut l = 0usize;
            while l < n_layer {
                let layer = &inner.layers[l];
                if layer.gpu != cur {
                    if let Some(ts) = t_stage {
                        inner.gpus[cur].dev.synchronize()?;
                        if cur < 4 { sprof_gpu_ms[cur] += ts.elapsed().as_secs_f64() * 1e3; }
                        let th = Instant::now();
                        hop_rows(inner, cur, layer.gpu, r0, nm)?;
                        inner.gpus[layer.gpu].dev.synchronize()?;
                        sprof_hop_ms += th.elapsed().as_secs_f64() * 1e3;
                        cur = layer.gpu;
                        t_stage = Some(Instant::now());
                    } else {
                        hop_rows(inner, cur, layer.gpu, r0, nm)?;
                        cur = layer.gpu;
                    }
                }
                if let Some(slot0) = full_stage_slot {
                    let g = &inner.gpus[cur];
                    let is_routed = |idx: usize| -> bool {
                        let ly = &inner.layers[idx];
                        ly.gpu == cur && g.routed.as_ref().is_some_and(|r| r.has_layer(ly.layer_idx))
                    };
                    if is_routed(l) {
                        let l0 = l;
                        let mut l1 = l + 1;
                        while l1 < n_layer && is_routed(l1) {
                            l1 += 1;
                        }
                        let has_qsa = (l0..l1).any(|idx| matches!(inner.layers[idx].attn, LayerAttnKind::Qsa { .. }));
                        let st_cur = slots[slot0].cur;
                        let (sel_flag, attn_split, idx_nvis) = if has_qsa {
                            let pos0 = mrows[0].pos;
                            let last = pos0 + nm as u32 - 1;
                            let (sf, iv, longest) = match hp.indexer.as_ref() {
                                Some(ip) if IndexerState::needs_selection(ip, last) => {
                                    let nv = ((last + 1) / ip.kpool as u32).next_power_of_two().max(64);
                                    (1u64, nv, ((ip.n_top_pools() * ip.kpool + ip.kpool) as u32).max(1))
                                }
                                _ => (0u64, 0u32, last + 1),
                            };
                            let max_sp = (256u32 / (nm as u32).max(1)).clamp(1, 64);
                            let sp = if longest <= 512 { 4 } else if longest <= 2048 { 16 } else { 64 }.min(max_sp);
                            g.dev.write_dpos(pos0)?;
                            (sf, sp, iv)
                        } else {
                            (0u64, 0u32, 0u32)
                        };
                        let sp_b = if attn_split > 0 { attn_split.trailing_zeros() as u64 } else { 0 };
                        let iv_b = if idx_nvis > 0 { idx_nvis.trailing_zeros() as u64 } else { 0 };
                        let key = (5u64 << 60)
                            | (u64::from(l1 == n_layer && n_l > 0 && cur == inner.last_gpu) << 59)
                            | (((l0 as u64) & 0x7f) << 52)
                            | (((l1 as u64) & 0xff) << 44)
                            | (((slot0 as u64) & 0xff) << 36)
                            | (((st_cur as u64) & 0x0f) << 32)
                            | (((r0 as u64) & 0xfff) << 20)
                            | (sel_flag << 19)
                            | ((sp_b & 7) << 16)
                            | ((iv_b & 15) << 12)
                            | (nm as u64);
                        if !g.dev.launch_cached_graph(key)? {
                            g.dev.reserve_attn_partial(hp.n_head, hp.head_dim)?;
                            if sel_flag != 0 {
                                g.dev.reserve_idx_scores()?;
                            }
                            if has_qsa {
                                g.dev.set_dpos_mode(true, attn_split, idx_nvis);
                            }
                            g.dev.capture_begin()?;
                            let mut cap_res = Ok(());
                            for li in l0..l1 {
                                let attn_normed = li > l0 && inner.layers[li].ple.is_none();
                                let next_norm = if li + 1 < l1 && inner.layers[li + 1].ple.is_none() {
                                    Some((&inner.layers[li + 1].buf, inner.layers[li + 1].hc_attn.norm.offset))
                                } else if li + 1 == n_layer && n_l > 0 && cur == inner.last_gpu {
                                    Some((&inner.hc_head_buf, inner.hc_head.norm.offset))
                                } else {
                                    None
                                };
                                if let Err(e) = encode_layer_rows(inner, &inner.layers[li], mrows, ri_slice, r0, slots, host, attn_normed, next_norm) {
                                    cap_res = Err(e);
                                    break;
                                }
                            }
                            if has_qsa {
                                g.dev.set_dpos_mode(false, 0, 0);
                            }
                            match cap_res {
                                Ok(()) => g.dev.capture_end_launch(key)?,
                                Err(e) => {
                                    g.dev.capture_abort();
                                    return Err(e);
                                }
                            }
                        }
                        l = l1;
                        continue;
                    }
                }
                if let Some(slot0) = gdn_replay_slot {
                    let g = &inner.gpus[cur];
                    let is_gdn_routed = |idx: usize| -> bool {
                        let ly = &inner.layers[idx];
                        ly.gpu == cur
                            && matches!(ly.attn, LayerAttnKind::Gdn { .. })
                            && g.routed.as_ref().is_some_and(|r| r.has_layer(ly.layer_idx))
                    };
                    if is_gdn_routed(l) {
                        let l0 = l;
                        let mut l1 = l + 1;
                        while l1 < n_layer && is_gdn_routed(l1) {
                            l1 += 1;
                        }
                        let st_cur = slots[slot0].cur;
                        let key = (3u64 << 60)
                            | ((l0 as u64) << 48)
                            | ((l1 as u64) << 40)
                            | ((slot0 as u64) << 32)
                            | ((st_cur as u64) << 24)
                            | ((r0 as u64) << 8)
                            | (nm as u64);
                        if !g.dev.launch_cached_graph(key)? {
                            g.dev.reserve_attn_partial(hp.n_head, hp.head_dim)?;
                            g.dev.capture_begin()?;
                            let mut cap_res = Ok(());
                            for li in l0..l1 {
                                let attn_normed = li > l0 && inner.layers[li].ple.is_none();
                                let next_norm = if li + 1 < l1 && inner.layers[li + 1].ple.is_none() {
                                    Some((&inner.layers[li + 1].buf, inner.layers[li + 1].hc_attn.norm.offset))
                                } else if li + 1 == n_layer && n_l > 0 && cur == inner.last_gpu {
                                    Some((&inner.hc_head_buf, inner.hc_head.norm.offset))
                                } else {
                                    None
                                };
                                if let Err(e) = encode_layer_rows(inner, &inner.layers[li], mrows, ri_slice, r0, slots, host, attn_normed, next_norm) {
                                    cap_res = Err(e);
                                    break;
                                }
                            }
                            match cap_res {
                                Ok(()) => g.dev.capture_end_launch(key)?,
                                Err(e) => {
                                    g.dev.capture_abort();
                                    return Err(e);
                                }
                            }
                        }
                        l = l1;
                        continue;
                    }
                }
                run_layer(inner, layer, mrows, ri_slice, r0, slots, host)?;
                l += 1;
            }

            if let Some(ts) = t_stage {
                inner.gpus[cur].dev.synchronize()?;
                if cur < 4 { sprof_gpu_ms[cur] += ts.elapsed().as_secs_f64() * 1e3; }
            }
            // Output head for the rows that need logits (numbered across the group's step)
            if n_l == 0 {
                if sprof {
                    info!(nm, gpu0_ms = format!("{:.2}", sprof_gpu_ms[0]), gpu1_ms = format!("{:.2}", sprof_gpu_ms[1]),
                          hop_ms = format!("{:.2}", sprof_hop_ms), "stage_prof(no_head)");
                }
                continue;
            }
            if cur != inner.last_gpu {
                hop_rows(inner, cur, inner.last_gpu, r0, nm)?;
                cur = inner.last_gpu;
            }
            let gl = &inner.gpus[inner.last_gpu];
            let (m, b) = (&gl.dev, &gl.bufs);
            let v = b.view(r0);
            let d = b.d;
            let lb = grp.lt_base + l_base;
            // For single-microbatch decode steps, copy `res_hc` for MTP BEFORE `lm_head` (~0.5ms)
            // so the PCIe transfer finishes while `lm_head` runs on `last_gpu`.
            let mut mtp_res_copied = false;
            if n_mb == 1 {
                if let Some(mt) = &inner.mtp {
                    let hd = d.hc_dim;
                    let src = at(&b.res_hc, rb * hd);
                    if mt.gpu == inner.last_gpu {
                        m.dtod_f32(&at(&mt.h_in, rb * hd), &src, n * hd)?;
                        grp.mtp_hin_ready = true;
                    } else {
                        m.dtoh_pinned_async(&src, &gl.hop_pin, rb * hd, n * hd)?;
                        let ev = m.record_event()?;
                        let mg = &inner.gpus[mt.gpu].dev;
                        mg.wait_event(&ev)?;
                        mg.htod_pinned_async(&gl.hop_pin, rb * hd, n * hd, &at(&mt.h_in, rb * hd))?;
                        grp.mtp_hin_ready = true;
                    }
                    mtp_res_copied = true;
                }
            }
            let use_latin_head = n_mb == 1
                && all_latin
                && CudaMoeDevice::supports_indexed_matvec(inner.output_type)
                && inner.latin_vocab_dev.is_some()
                && (1..=4).contains(&n_l);
            if use_latin_head {
                grp.latin_remapped = true;
            }
            let head_normed = full_stage_slot.is_some()
                && cur == inner.last_gpu
                && inner.gpus[cur].routed.as_ref().is_some_and(|r| r.has_layer(n_layer - 1));
            let t_head = sprof.then(Instant::now);
            let encode_head = || -> Result<()> {
                encode_hc_mix_rows(m, hp, &inner.hc_head_buf, &inner.hc_head, &v, nm, head_normed)?;
                for (j, &t) in lrows.iter().enumerate() {
                    m.dtod_f32(&row(&b.out_x, lb + j, d.embd), &row(&v.hc_mixed, t, d.embd), d.embd)?;
                }
                let eff_vocab = if let (true, Some(lids)) = (use_latin_head, inner.latin_vocab_dev.as_ref()) {
                    let nl_ids = inner.latin_vocab_host.len() as u32;
                    m.launch_matvec_indexed_rows(
                        inner.output_type,
                        &inner.output_buf,
                        0,
                        hp.n_embd,
                        lids,
                        nl_ids,
                        &row(&b.out_x, lb, d.embd),
                        d.embd,
                        &row(&b.logits, lb, d.n_vocab),
                        d.n_vocab,
                        n_l,
                    )?;
                    nl_ids
                } else {
                    m.launch_matvec_rows(
                        &inner.output_buf,
                        0,
                        inner.output_type,
                        hp.n_vocab,
                        hp.n_embd,
                        &row(&b.out_x, lb, d.embd),
                        d.embd,
                        &row(&b.logits, lb, d.n_vocab),
                        d.n_vocab,
                        n_l,
                    )?;
                    hp.n_vocab
                };
                let cand = logits_topk_cand_len(eff_vocab);
                m.logits_topk_rows(
                    &row(&b.logits, lb, d.n_vocab),
                    eff_vocab,
                    d.n_vocab as u64,
                    &row(&b.topk_cand_v, lb, cand),
                    &row(&b.topk_cand_i, lb, cand),
                    cand as u64,
                    &row(&b.topk_v, lb, LOGITS_TOPK),
                    &row(&b.topk_i, lb, LOGITS_TOPK),
                    LOGITS_TOPK as u64,
                    n_l as u32,
                )?;
                Ok(())
            };
            if graphs_ok() && gdn_cached_graph_on() && nm <= graph_max_rows() && nm <= 16 {
                let mut lmask = 0u64;
                for &t in &lrows {
                    lmask |= 1u64 << t;
                }
                let hkey = (4u64 << 60)
                    | (u64::from(use_latin_head) << 59)
                    | (u64::from(head_normed) << 58)
                    | ((r0 as u64) << 40)
                    | ((lb as u64) << 28)
                    | (lmask << 8)
                    | (nm as u64);
                if !m.launch_cached_graph(hkey)? {
                    m.capture_begin()?;
                    match encode_head() {
                        Ok(()) => m.capture_end_launch(hkey)?,
                        Err(e) => {
                            m.capture_abort();
                            return Err(e);
                        }
                    }
                }
            } else {
                encode_head()?;
            }
            if let Some(th) = t_head {
                m.synchronize()?;
                let head_ms = th.elapsed().as_secs_f64() * 1e3;
                info!(nm, n_l, stage0_ms = format!("{:.2}", sprof_gpu_ms[0]), stage1_ms = format!("{:.2}", sprof_gpu_ms[1]),
                      hop_ms = format!("{:.2}", sprof_hop_ms), head_ms = format!("{:.2}", head_ms), "stage_prof");
            }
            if mtp_res_copied {
                mtp_copied_early = true;
            }
            l_base += n_l;
        }
        let gl = &inner.gpus[cur];
        if l_base > 0 {
            let b = &gl.bufs;
            gl.dev.dtoh_pinned_async(&row(&b.topk_v, grp.lt_base, LOGITS_TOPK), &grp.top_v, 0, l_base * LOGITS_TOPK)?;
            gl.dev.dtoh_pinned_async(&row(&b.topk_i, grp.lt_base, LOGITS_TOPK), &grp.top_i, 0, l_base * LOGITS_TOPK)?;
        }
        grp.n_logits = l_base;
        // The MTP block reads the trunk's last residual of every row: keep a copy for its GPU
        // (the step buffers' rows are rewritten by the MTP pass itself). Across GPUs it goes to
        // pinned memory here and on to the MTP GPU when the pass starts (`mtp_draft`): a wait
        // on this step here would stall the other group's work queued on that GPU.
        if !mtp_copied_early {
            if let Some(mt) = &inner.mtp {
                let lg = &inner.gpus[inner.last_gpu];
                let hd = lg.bufs.d.hc_dim;
                let src = at(&lg.bufs.res_hc, rb * hd);
                if mt.gpu == inner.last_gpu {
                    lg.dev.dtod_f32(&at(&mt.h_in, rb * hd), &src, n * hd)?;
                } else {
                    lg.dev.dtoh_pinned_async(&src, &lg.hop_pin, rb * hd, n * hd)?;
                }
            }
        }
        // The last stage's queue ends after every earlier stage's work of this step (each hop
        // waits for its source), so one event covers the whole step.
        grp.done = Some(inner.gpus[inner.last_gpu].dev.record_event()?);
        Ok(())
    }

    fn graphs_ok() -> bool {
        static NO_GRAPHS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*NO_GRAPHS.get_or_init(|| std::env::var_os("CMOD_QWEN4_NO_GRAPHS").is_some())
    }
    fn graph_max_rows() -> usize {
        static MAX_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MAX_ROWS.get_or_init(|| {
            std::env::var("CMOD_QWEN4_GRAPH_MAX_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
        })
    }
    /// Captures one CUDA graph per GPU pipeline stage (experimental, `CMOD_STAGE_GRAPH=1`);
    /// default false because per-layer graphs pipeline CPU graph-update with GPU execution.
    fn stage_graph_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_STAGE_GRAPH").is_ok_and(|v| v == "1"))
    }
    fn stage_prof_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_QWEN4_STAGE_PROF").is_ok_and(|v| v == "1"))
    }
    /// Replays invariant contiguous GDN layer runs via cached CUDA graphs with zero capture/update
    /// (`CMOD_GDN_CACHED_GRAPH=0`: off; default on).
    fn gdn_cached_graph_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_GDN_CACHED_GRAPH").map_or(true, |v| v != "0"))
    }
    /// Captures the 1-layer `mtp_pass` (prep + MTP block + head + topk) as one CUDA graph
    /// (`CMOD_MTP_GRAPH=0`: off; default on).
    fn mtp_graph_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_MTP_GRAPH").map_or(true, |v| v != "0"))
    }

    /// Queues one layer for `rows` (see `encode_layer_rows`). A layer with GPU expert routing
    /// queues only kernels: it is captured as a CUDA graph and that is replayed (the stored graph
    /// is updated with this call's parameters).
    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        inner: &Qwen4EngineInner,
        layer: &Qwen4LayerResident,
        rows: &[RowIn],
        ri: &[usize],
        r0: usize,
        slots: &mut [SeqState],
        host: &mut StepHost,
    ) -> Result<()> {
        let hp = &inner.hparams;
        let g = &inner.gpus[layer.gpu];
        if inner.ep.is_none() && graphs_ok() && rows.len() <= graph_max_rows() && g.routed.as_ref().is_some_and(|r| r.has_layer(layer.layer_idx)) {
            g.dev.reserve_attn_partial(hp.n_head, hp.head_dim)?;
            g.dev.capture_begin()?;
            match encode_layer_rows(inner, layer, rows, ri, r0, slots, host, false, None) {
                Ok(()) => g.dev.capture_end_launch(((layer.layer_idx as u64) << 8) | rows.len() as u64),
                Err(e) => {
                    g.dev.capture_abort();
                    Err(e)
                }
            }
        } else {
            encode_layer_rows(inner, layer, rows, ri, r0, slots, host, false, None)
        }
    }

    /// Tokens the MTP head drafts from: the first `CMOD_QWEN4_MTP_VOCAB` ids (BPE ids are roughly
    /// in frequency order), default 32768 (cuts MTP head bandwidth ~7.5x with near-zero acceptance
    /// loss; `0` = full vocabulary).
    fn mtp_draft_vocab(n_vocab: u32) -> u32 {
        static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        match *V.get_or_init(|| std::env::var("CMOD_QWEN4_MTP_VOCAB").ok().and_then(|v| v.parse().ok())) {
            Some(0) => n_vocab,
            Some(v) => v.clamp(1024, n_vocab),
            None => 32_768u32.min(n_vocab),
        }
    }

    /// Where an MTP row's `h` (residual of the position before it) comes from.
    #[derive(Clone, Copy)]
    enum HSrc {
        /// Trunk row t of the group's last step.
        Trunk(usize),
        /// Block output of drafting row k of the previous MTP pass (`MtpModel::h_keep`).
        Keep(usize),
        /// Position 0 has no previous position.
        Zero,
    }

    struct MtpRow {
        slot: usize,
        tok: u32,
        pos: u32,
        src: HSrc,
        /// Draft the next token from this row.
        logits: bool,
    }

    /// Runs the MTP block over `rows` (rows of one sequence consecutive, in position order) in
    /// the group's buffer region: writes their positions into the block's KV / indexer cache and
    /// returns the greedy next token of each `logits` row, in order. Logits row k's block output
    /// goes to `h_keep` row k (input of a further draft pass).
    fn mtp_pass(
        inner: &Qwen4EngineInner,
        grp: &mut GroupStep,
        rows: &[MtpRow],
        slots: &mut [SeqState],
        host: &mut StepHost,
        all_latin: bool,
    ) -> Result<Vec<u32>> {
        let mt = inner.mtp.as_ref().ok_or_else(|| anyhow!("MTP tidak aktif"))?;
        let g = &inner.gpus[mt.gpu];
        let (m, hp) = (&g.dev, &inner.hparams);
        let d = g.bufs.d;
        let r0 = grp.r_base;
        let v = g.bufs.view(r0);
        let w = &mt.layer.buf;
        let tok_buf = mt.tok_embd.as_ref().unwrap_or(&inner.tok_embd_buf);
        let out_buf = mt.output.as_ref().unwrap_or(&inner.output_buf);
        let mut n_keep = 0usize;
        for chunk in rows.chunks(STEP_ROWS) {
            let n = chunk.len();
            let lsel: Vec<usize> = chunk.iter().enumerate().filter(|(_, r)| r.logits).map(|(j, _)| j).collect();
            if !lsel.is_empty() && n_keep + lsel.len() > STEP_ROWS.min(inner.logit_rows) {
                bail!("MTP: {} baris draft > kapasitas", n_keep + lsel.len());
            }
            let capture_mtp = mtp_graph_on()
                && graphs_ok()
                && n <= graph_max_rows()
                && g.routed.as_ref().is_some_and(|r| r.has_layer(mt.layer.layer_idx));
            let stage_dpos_on = stage_dpos_on();
            let lb = grp.lt_base;
            let nl = lsel.len();
            let use_latin_mtp = all_latin
                && CudaMoeDevice::supports_indexed_matvec(inner.output_type)
                && inner.latin_mtp_dev.is_some()
                && (1..=4).contains(&nl);
            let mut chunk_remapped = false;
            // Zero-capture cached MTP graph using embed_rows + device-side d_pos (eliminates
            // cuStreamBeginCapture + cuGraphExecUpdate_v2 on every MTP draft step!).
            let mtp_hsrc_code = (|| -> Option<u64> {
                if n > 4 { return None; }
                let mut code = 0u64;
                for (i, r) in chunk.iter().enumerate() {
                    let nibble = match r.src {
                        HSrc::Zero => 0u64,
                        HSrc::Trunk(t) if t < 4 => 1 + t as u64,
                        HSrc::Keep(k) if k < 4 => 5 + k as u64,
                        _ => return None,
                    };
                    code |= nibble << (i * 4);
                }
                Some(code)
            })();
            let mtp_cached_info = if stage_dpos_on
                && capture_mtp
                && gdn_cached_graph_on()
                && qsa_rows_on()
                && n_keep == 0
                && n >= 1
                && n <= 4
                && r0 % STEP_ROWS == 0
                && CudaMoeDevice::supports_embed_rows(inner.tok_embd_type, hp.n_embd)
                && chunk.iter().all(|r| r.slot == chunk[0].slot)
                && slots[chunk[0].slot].mm.is_none()
                && chunk.windows(2).all(|w| w[1].pos == w[0].pos + 1)
            {
                mtp_hsrc_code.map(|hc_code| {
                    let slot0 = chunk[0].slot;
                    let pos0 = chunk[0].pos;
                    let last = pos0 + n as u32 - 1;
                    let (sf, iv, longest) = match hp.indexer.as_ref() {
                        Some(ip) if IndexerState::needs_selection(ip, last) => {
                            let nv = ((last + 1) / ip.kpool as u32).next_power_of_two().max(64);
                            (1u64, nv, ((ip.n_top_pools() * ip.kpool + ip.kpool) as u32).max(1))
                        }
                        _ => (0u64, 0u32, last + 1),
                    };
                    let max_sp = (256u32 / (n as u32).max(1)).clamp(1, 64);
                    let sp = if longest <= 512 { 4 } else if longest <= 2048 { 16 } else { 64 }.min(max_sp);
                    let sp_b = sp.trailing_zeros() as u64;
                    let iv_b = if iv > 0 { iv.trailing_zeros() as u64 } else { 0 };
                    let mut lmask = 0u64;
                    for &j in &lsel { lmask |= 1u64 << j; }
                    let r0_grp = (r0 / STEP_ROWS) as u64;
                    let mkey = (6u64 << 60)
                        | (u64::from(use_latin_mtp) << 59)
                        | (((slot0 as u64) & 0x7f) << 52)
                        | ((r0_grp & 0x0f) << 48)
                        | (hc_code << 32)
                        | ((lmask & 0x0f) << 24)
                        | (sf << 23)
                        | ((sp_b & 7) << 20)
                        | ((iv_b & 15) << 16)
                        | (n as u64);
                    (mkey, pos0, sf, sp, iv)
                })
            } else {
                None
            };
            let use_batched_emb = (n >= 4 || mtp_cached_info.is_some())
                && CudaMoeDevice::supports_embed_rows(inner.tok_embd_type, hp.n_embd);
            if use_batched_emb {
                let ids: Vec<u32> = chunk.iter().map(|r| r.tok).collect();
                // SAFETY: group region `r0..r0+n` is owned by this group on `worker_loop`.
                unsafe { g.tok_ids_pin.write_region(r0, &ids) };
                m.htod_pinned_async(&g.tok_ids_pin, r0, n, &at(&g.tok_ids_dev, r0))?;
            }
            if let Some((mkey, pos0, sf, sp, iv)) = mtp_cached_info {
                m.write_dpos(pos0)?;
                if m.launch_cached_graph(mkey)? {
                    if !lsel.is_empty() {
                        m.dtoh_pinned_async(&row(&g.bufs.topk_i, lb, LOGITS_TOPK), &grp.top_i, n_keep * LOGITS_TOPK, nl * LOGITS_TOPK)?;
                        n_keep += nl;
                        if use_latin_mtp {
                            chunk_remapped = true;
                        }
                    }
                    let _ = chunk_remapped;
                    continue;
                }
                m.reserve_attn_partial(hp.n_head, hp.head_dim)?;
                if sf != 0 {
                    m.reserve_idx_scores()?;
                }
                m.set_dpos_mode(true, sp, iv);
                m.capture_begin()?;
            } else if capture_mtp {
                m.reserve_attn_partial(hp.n_head, hp.head_dim)?;
                m.capture_begin()?;
            }
            let body: Result<()> = (|| {
                // Coalesce contiguous HSrc::Trunk / Keep runs into a single dtod_f32 (avoids 512 tiny
                // memcpy launches per prefill chunk that overflow the GPU stream pushbuffer).
                let mut j = 0usize;
                while j < n {
                    match chunk[j].src {
                        HSrc::Trunk(t0) => {
                            let mut k = 1usize;
                            while j + k < n && matches!(chunk[j + k].src, HSrc::Trunk(t) if t == t0 + k) {
                                k += 1;
                            }
                            m.dtod_f32(&row(&mt.h_c, j, d.hc_dim), &row(&mt.h_in, r0 + t0, d.hc_dim), k * d.hc_dim)?;
                            j += k;
                        }
                        HSrc::Keep(k0) => {
                            let mut k = 1usize;
                            while j + k < n && matches!(chunk[j + k].src, HSrc::Keep(x) if x == k0 + k) {
                                k += 1;
                            }
                            m.dtod_f32(&row(&mt.h_c, j, d.hc_dim), &row(&mt.h_keep, k0, d.hc_dim), k * d.hc_dim)?;
                            j += k;
                        }
                        HSrc::Zero => {
                            m.dtod_f32(&row(&mt.h_c, j, d.hc_dim), &mt.zero_h, d.hc_dim)?;
                            j += 1;
                        }
                    }
                }
                let batched_emb = use_batched_emb
                    && m.embed_rows(inner.tok_embd_type, tok_buf, &v.tok_x, &at(&g.tok_ids_dev, r0), hp.n_embd, 1.0, n as u32)?;
                if !batched_emb {
                    for (i, r) in chunk.iter().enumerate() {
                        m.embed_row(inner.tok_embd_type, tok_buf, &row(&v.tok_x, i, d.embd), r.tok, hp.n_embd, 1.0)?;
                    }
                }
                // res_hc[t][s] = eh_proj · [enorm(e_t) ; hnorm(h_t,s)]
                m.rmsnorm_rows(&v.tok_x, w, mt.enorm.offset, &mt.e_n, 1, hp.n_embd, hp.rms_eps, n as u32)?;
                m.rmsnorm_rows(&mt.h_c, w, mt.hnorm.offset, &mt.h_n, hp.hc, hp.n_embd, hp.rms_eps, n as u32)?;
                m.mtp_concat_rows(&mt.e_n, &mt.h_n, &mt.cat, hp.n_embd, hp.hc, n as u32)?;
                mvr(m, w, &mt.eh_proj, &mt.cat, 2 * d.embd, &v.res_hc, d.embd, n * d.hc)?;
                let lrows: Vec<RowIn> =
                    chunk.iter().map(|r| RowIn { slot: r.slot, tok: r.tok, pos: r.pos, logits: r.logits }).collect();
                let fuse_mtp_head_norm = !lsel.is_empty() && capture_mtp;
                if capture_mtp {
                    let nn = fuse_mtp_head_norm.then_some((w, mt.hc_head.norm.offset));
                    encode_layer_rows(inner, &mt.layer, &lrows, &vec![0; n], r0, slots, host, false, nn)?;
                } else {
                    run_layer(inner, &mt.layer, &lrows, &vec![0; n], r0, slots, host)?;
                }
                if !lsel.is_empty() {
                    encode_hc_mix_rows(m, hp, w, &mt.hc_head, &v, n, fuse_mtp_head_norm)?;
                    for (i, &j) in lsel.iter().enumerate() {
                        m.dtod_f32(&row(&g.bufs.out_x, lb + i, d.embd), &row(&v.hc_mixed, j, d.embd), d.embd)?;
                        m.dtod_f32(&row(&mt.h_keep, n_keep + i, d.hc_dim), &row(&v.res_hc, j, d.hc_dim), d.hc_dim)?;
                    }
                    // Draft over the first `nv` tokens only (or Latin-only subset when script filter is on).
                    let eff_nv = if let (true, Some(lids)) = (use_latin_mtp, inner.latin_mtp_dev.as_ref()) {
                        let nl_ids = inner.latin_mtp_host.len() as u32;
                        m.launch_matvec_indexed_rows(
                            inner.output_type,
                            out_buf,
                            0,
                            hp.n_embd,
                            lids,
                            nl_ids,
                            &row(&g.bufs.out_x, lb, d.embd),
                            d.embd,
                            &row(&g.bufs.logits, lb, d.n_vocab),
                            d.n_vocab,
                            nl,
                        )?;
                        nl_ids
                    } else {
                        let nv = mtp_draft_vocab(hp.n_vocab);
                        m.launch_matvec_rows(out_buf, 0, inner.output_type, nv, hp.n_embd, &row(&g.bufs.out_x, lb, d.embd),
                            d.embd, &row(&g.bufs.logits, lb, d.n_vocab), d.n_vocab, nl)?;
                        nv
                    };
                    let cand = logits_topk_cand_len(eff_nv);
                    let b = &g.bufs;
                    m.logits_topk_rows(
                        &row(&b.logits, lb, d.n_vocab),
                        eff_nv,
                        d.n_vocab as u64,
                        &row(&b.topk_cand_v, lb, cand),
                        &row(&b.topk_cand_i, lb, cand),
                        cand as u64,
                        &row(&b.topk_v, lb, LOGITS_TOPK),
                        &row(&b.topk_i, lb, LOGITS_TOPK),
                        LOGITS_TOPK as u64,
                        nl as u32,
                    )?;
                }
                Ok(())
            })();
            if let Some((mkey, _, _, _, _)) = mtp_cached_info {
                m.set_dpos_mode(false, 0, 0);
                match body {
                    Ok(()) => m.capture_end_launch(mkey)?,
                    Err(e) => {
                        m.capture_abort();
                        return Err(e);
                    }
                }
            } else if capture_mtp {
                match body {
                    Ok(()) => m.capture_end_launch((2u64 << 60) | (u64::from(use_latin_mtp) << 59) | ((n as u64) << 8) | (nl as u64))?,
                    Err(e) => {
                        m.capture_abort();
                        return Err(e);
                    }
                }
            } else {
                body?;
            }
            if lsel.is_empty() {
                continue;
            }
            m.dtoh_pinned_async(&row(&g.bufs.topk_i, lb, LOGITS_TOPK), &grp.top_i, n_keep * LOGITS_TOPK, nl * LOGITS_TOPK)?;
            n_keep += nl;
        }
        if n_keep == 0 {
            return Ok(Vec::new());
        }
        m.record_event()?.synchronize().map_err(|e| anyhow!("sync MTP gagal: {e:?}"))?;
        // candidates are sorted by logit: the first is the greedy token
        let use_latin_remap = all_latin
            && CudaMoeDevice::supports_indexed_matvec(inner.output_type)
            && inner.latin_mtp_dev.is_some()
            && (1..=4).contains(&n_keep);
        Ok((0..n_keep)
            .map(|k| {
                let raw = grp.top_i.as_slice()[k * LOGITS_TOPK];
                if use_latin_remap {
                    inner.latin_mtp_host.get(raw as usize).copied().unwrap_or(raw)
                } else {
                    raw
                }
            })
            .collect())
    }

    /// Waits for a group's queued step. The sampling candidates are then in `grp.top_v/top_i`.
    fn complete_step(inner: &Qwen4EngineInner, grp: &mut GroupStep) -> Result<()> {
        if let Some(ev) = grp.done.take() {
            ev.synchronize().map_err(|e| anyhow!("sync step gagal: {e:?}"))?;
        }
        if grp.latin_remapped && grp.n_logits > 0 {
            let ids = &inner.latin_vocab_host;
            for v in &mut grp.top_i.as_mut_slice()[..grp.n_logits * LOGITS_TOPK] {
                if let Some(&orig) = ids.get(*v as usize) {
                    *v = orig;
                }
            }
            grp.latin_remapped = false;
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

    /// Sampling used when the request leaves a parameter unset: Qwen's recommended settings
    /// (thinking: T 0.6, top-p 0.95, top-k 20; non-thinking: T 0.7, top-p 0.8, top-k 20). Low
    /// temperatures in thinking mode make the model repeat itself until max_tokens.
    struct SamplingDefaults {
        temperature: f64,
        top_p: f64,
        top_k: usize,
        presence_penalty: f64,
    }

    impl SamplingDefaults {
        fn for_mode(thinking: bool) -> Self {
            if thinking {
                Self { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 0.0 }
            } else {
                Self { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 0.0 }
            }
        }
    }

    /// OpenAI-style repetition penalties over the tokens generated so far, and the script filter:
    /// candidates whose `scripts` mask meets `ban` are dropped (unless every candidate would be).
    struct Penalties<'a> {
        presence: f32,
        frequency: f32,
        counts: &'a HashMap<u32, u32>,
        ban: u8,
        scripts: &'a [u8],
    }

    /// Keep non-Latin scripts the request does not use out of the answer (`CMOD_SCRIPT_FILTER=0`: off).
    fn script_filter_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_SCRIPT_FILTER").map_or(true, |v| v != "0"))
    }

    impl Penalties<'_> {
        fn adjust(&self, tok: u32, logit: f32) -> f32 {
            match self.counts.get(&tok) {
                Some(&c) if c > 0 => logit - self.presence - self.frequency * c as f32,
                _ => logit,
            }
        }
    }

    /// Samples from the GPU-selected candidates (`top_v` desc, ties by lower id): penalties on
    /// the logits, then greedy below T=0.05, else top-k (≤ the candidates) + top-p. Without
    /// penalties the order (and so the result) is that of the candidates as given.
    fn sample_token(top_v: &[f32], top_i: &[u32], temperature: f64, top_p: f64, top_k: usize, pen: &Penalties,
                    rng: &mut u64) -> u32 {
        let banned = |i: u32| pen.ban != 0 && pen.scripts.get(i as usize).is_some_and(|&m| m & pen.ban != 0);
        let finite = || top_i.iter().zip(top_v).filter(|(_, v)| v.is_finite());
        let mut cands: Vec<(u32, f32)> =
            finite().filter(|(&i, _)| !banned(i)).map(|(&i, &v)| (i, pen.adjust(i, v))).collect();
        if cands.is_empty() {
            cands = finite().map(|(&i, &v)| (i, pen.adjust(i, v))).collect();
        }
        if pen.presence != 0.0 || pen.frequency != 0.0 {
            // stable: equal logits keep the candidates' order (lower id first)
            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        cands.truncate(top_k.max(1));
        let Some(&(best_i, max_v)) = cands.first() else {
            return 0;
        };
        if temperature <= 0.05 {
            return best_i;
        }
        let inv_t = (1.0 / temperature) as f32;
        let mut probs: Vec<(u32, f32)> = cands.into_iter().map(|(i, v)| (i, ((v - max_v) * inv_t).exp())).collect();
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
                return i;
            }
        }
        probs[0].0
    }

    /// One request being served in a sequence slot.
    struct ActiveSeq {
        slot: usize,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
        request_id: String,
        tenant_id: String,
        model: String,
        lane: &'static str,
        prefix_hash: String,
        stop: Vec<String>,
        /// Prompt tokens, then every sampled token (the last one may not be fed yet).
        tokens: Vec<u32>,
        prompt_len: usize,
        /// Tokens to prefill before decoding: `prompt_len`, or every token after a preemption
        /// (KV pages taken back: the sequence runs its tokens again, nothing is re-streamed).
        prefill_end: usize,
        /// Tokens already run through the model (they occupy positions `0..fed`).
        fed: usize,
        /// Prompt tokens taken from the slot's prefix cache.
        cached: usize,
        /// Prompt position to snapshot the state at for the prefix cache (0: none, or taken).
        snap_at: usize,
        /// The prompt's images (also on the slot's `SeqState`); its `key` is the cache key.
        mm: Option<Arc<MmPrompt>>,
        max_new: usize,
        output_count: u64,
        temperature: f64,
        top_p: f64,
        /// Candidates kept (≤ LOGITS_TOPK).
        top_k: usize,
        presence_penalty: f32,
        frequency_penalty: f32,
        /// Script groups (`script::*`) this sequence may not sample: the non-Latin scripts its
        /// request does not use itself.
        script_ban: u8,
        /// Occurrences of each generated token (kept only when a penalty is set).
        gen_counts: HashMap<u32, u32>,
        rng: u64,
        parser: NativeOutputParser,
        utf8_buf: Vec<u8>,
        accumulated: String,
        started: Instant,
        prefill_t0: Option<Instant>,
        /// When the prompt last got rows in a step (admission before that): ages a starved prompt.
        prefill_seen: Instant,
        prefill_ms: u64,
        decode_started: Option<Instant>,
        /// MTP draft tokens for positions `tokens.len()..`, verified by the next step.
        draft: Vec<u32>,
        /// Draft tokens verified / accepted so far.
        drafted: u64,
        accepted: u64,
    }

    fn lane_name(p: PriorityLane) -> &'static str {
        match p {
            PriorityLane::Interactive => "interactive",
            PriorityLane::Batch => "batch",
        }
    }

    /// Picks one of the `free` slots for a prompt: the one whose cached prefix it starts with
    /// (same tenant, longest first), else one with nothing cached, else the least recently used.
    /// Returns the slot and the prompt position its cached state resumes at (0: start over).
    fn pick_slot(kv: &KvAlloc, free: &[usize], tenant_id: &str, ids: &[u32]) -> (usize, usize) {
        let hit = free
            .iter()
            .filter_map(|&si| {
                let e = kv.cache[si].as_ref()?;
                (e.tenant_id == tenant_id && ids.len() > e.tokens.len() && ids.starts_with(&e.tokens))
                    .then_some((si, e.at))
            })
            .max_by_key(|&(_, at)| at);
        if let Some(h) = hit {
            return h;
        }
        let slot = free
            .iter()
            .copied()
            .min_by_key(|&si| kv.cache[si].as_ref().map(|e| e.used))
            .expect("at least one free slot");
        (slot, 0)
    }

    /// A tokenized, validated job waiting for a free slot and KV pool headroom.
    struct PendingJob {
        req: CanonicalRequest,
        tx: mpsc::UnboundedSender<Result<CanonicalStreamEvent>>,
        mm: Option<Arc<MmPrompt>>,
        ids: Vec<u32>,
        enqueued_at: Instant,
        deferred_kv: bool,
        deferred_quota: bool,
    }

    /// KV-aware admission control (`CMOD_QWEN4_KV_ADMISSION`, default on; `0` = off).
    /// Defers new jobs when the shared KV pool lacks headroom alongside active sequences,
    /// avoiding preemption thrashing.
    fn kv_admission_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_QWEN4_KV_ADMISSION").map_or(true, |v| v.trim() != "0"))
    }

    /// Per-user/tenant KV cache quota as % of the KV pool while other sequences are active
    /// (`CMOD_QWEN4_USER_KV_QUOTA_PCT`, default 70; `0` = disabled). Solo users can always
    /// burst up to 100% of `max_ctx`.
    fn user_kv_quota_pct() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            match std::env::var("CMOD_QWEN4_USER_KV_QUOTA_PCT").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
                Some(0) => 0,
                Some(v) => v.clamp(10, 100),
                None => 70,
            }
        })
    }

    /// Decode headroom (KV pages) kept free when admitting alongside active sequences
    /// (`CMOD_QWEN4_ADMISSION_HEADROOM_PAGES`, default 4 = 1024 tokens).
    fn kv_admission_headroom_pages() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CMOD_QWEN4_ADMISSION_HEADROOM_PAGES")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(4)
        })
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DeferReason {
        KvCapacity,
        UserQuota,
    }

    struct AdmissionCandidate<'a> {
        need_pages: usize,
        tenant_id: &'a str,
        interactive: bool,
        aged: bool,
    }

    /// Selects the next queued job to admit under KV-aware admission control and per-tenant
    /// KV quota. Returns `(Some(index), deferrals)` if a job can be admitted, or `(None, deferrals)`
    /// if all queued jobs must wait. Never deadlocks when `active_count == 0`.
    fn select_admission_candidate(
        candidates: &[AdmissionCandidate<'_>],
        active_count: usize,
        total_pages: usize,
        active_reserved_pages: usize,
        tenant_reserved_pages: &HashMap<&str, usize>,
        starving: bool,
        admission_on: bool,
        quota_pct: usize,
        headroom_pages: usize,
    ) -> (Option<usize>, Vec<(usize, DeferReason)>) {
        if candidates.is_empty() {
            return (None, Vec::new());
        }
        // Solo burst / anti-deadlock: when nothing is running, always admit one job
        // (prefer Interactive unless an older Batch job has aged).
        if active_count == 0 {
            let aged_idx = candidates.iter().position(|c| c.aged);
            let idx = aged_idx
                .or_else(|| candidates.iter().position(|c| c.interactive))
                .unwrap_or(0);
            return (Some(idx), Vec::new());
        }
        if starving {
            return (None, vec![(0, DeferReason::KvCapacity)]);
        }
        let avail_pages = total_pages.saturating_sub(active_reserved_pages);
        let quota_pages = if quota_pct > 0 { (total_pages * quota_pct / 100).max(1) } else { usize::MAX };

        // Anti-starvation: if an aged job is waiting for KV pool space (and fits in total_pages),
        // stop letting newer jobs jump ahead so active sequences drain and free pages for it.
        if admission_on {
            if let Some(aged_i) = candidates.iter().position(|c| {
                c.aged && c.need_pages <= total_pages && c.need_pages + headroom_pages > avail_pages
            }) {
                return (None, vec![(aged_i, DeferReason::KvCapacity)]);
            }
        }

        let mut deferrals = Vec::new();
        for want_interactive in [true, false] {
            for (i, c) in candidates.iter().enumerate() {
                if c.interactive != want_interactive {
                    continue;
                }
                if admission_on && c.need_pages + headroom_pages > avail_pages {
                    deferrals.push((i, DeferReason::KvCapacity));
                    continue;
                }
                let t_used = tenant_reserved_pages.get(c.tenant_id).copied().unwrap_or(0);
                if quota_pct > 0 && t_used + c.need_pages > quota_pages {
                    deferrals.push((i, DeferReason::UserQuota));
                    continue;
                }
                return (Some(i), deferrals);
            }
        }
        (None, deferrals)
    }

    /// Tokenizes and validates an incoming request before it enters the admission queue.
    /// Reports validation errors to the client immediately.
    fn prepare_job(inner: &Qwen4EngineInner, job: GenJob) -> Option<PendingJob> {
        let started = Instant::now();
        let req = job.req;
        let mm = job.mm;
        let lane = lane_name(req.priority);
        let res: Result<Vec<u32>> = (|| {
            let ids: Vec<u32> = if let Some(m) = &mm {
                m.tokens.clone()
            } else {
                let prompt = if inner.hparams.qwen4_template { format_qwen4(&req) } else { format_qwen_chatml(&req) };
                tracing::debug!(%prompt, "qwen4exp prompt");
                inner.vocab_model.vocab().tokenize(prompt.as_bytes(), false, true).iter().map(|t| t.0 as u32).collect()
            };
            if ids.is_empty() {
                bail!("Prompt kosong setelah tokenisasi");
            }
            if ids.len() + 1 >= inner.hparams.max_ctx as usize {
                bail!("context_length_exceeded");
            }
            Ok(ids)
        })();
        match res {
            Ok(ids) => Some(PendingJob {
                req,
                tx: job.tx,
                mm,
                ids,
                enqueued_at: started,
                deferred_kv: false,
                deferred_quota: false,
            }),
            Err(err) => {
                warn!("Qwen4Exp NVMe-MoE (CUDA) error: {err:#}");
                inner.telemetry.record_request(make_request_record(
                    req.request_id.clone(),
                    "error",
                    0,
                    lane,
                    req.model.clone(),
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    started.elapsed().as_millis() as u64,
                    "error",
                ));
                let _ = job.tx.send(Err(err));
                None
            }
        }
    }

    /// Claims one of the `free` slots for a prepared job, resuming from that slot's cached prefix
    /// when the same tenant's prompt starts with it. Errors are reported to the client here.
    fn admit_pending(
        inner: &Qwen4EngineInner,
        job: PendingJob,
        free: &[usize],
        kv: &mut KvAlloc,
        slots: &mut [SeqState],
    ) -> Option<ActiveSeq> {
        let started = job.enqueued_at;
        let req = job.req;
        let mm = job.mm;
        let ids = job.ids;
        let lane = lane_name(req.priority);
        let mut slot = free[0];
        let mut cached = 0usize;
        let mut setup = || -> Result<()> {
            let key = mm.as_ref().map_or(&ids[..], |m| &m.key[..]);
            let (si, at) = pick_slot(kv, free, &req.tenant_id, key);
            slot = si;
            slots[si].mm = mm.clone();
            if at > 0 {
                restore_snapshot(inner, &mut slots[si])?;
                if let Some(e) = kv.cache[si].as_mut() {
                    e.used = Instant::now();
                }
                cached = at;
            } else {
                if kv.cache[si].is_some() {
                    kv.offload_slot_to_ram(inner, &slots[si], si);
                    kv.release(si);
                }
                let ram_hit = kv.restore_from_ram(inner, slots, si, &req.tenant_id, key, |v| free.contains(&v) && v != si)?;
                if ram_hit > 0 {
                    cached = ram_hit;
                } else {
                    reset_seq_state(inner, &mut slots[si])?;
                }
            }
            Ok(())
        };
        if let Err(err) = setup() {
            warn!("Qwen4Exp NVMe-MoE (CUDA) error: {err:#}");
            inner.telemetry.record_request(make_request_record(
                req.request_id.clone(),
                "error",
                slot,
                lane,
                req.model.clone(),
                0,
                0,
                0,
                0,
                0.0,
                started.elapsed().as_millis() as u64,
                "error",
            ));
            let msg = format!("{err:#}");
            let _ = job.tx.send(Err(err));
            maybe_trigger_cuda_recovery(&msg);
            return None;
        }
        let max_ctx = inner.hparams.max_ctx as usize;
        let available_out = max_ctx.saturating_sub(ids.len() + 1).max(1);
        let max_new = (req.sampling.max_tokens.unwrap_or(512) as usize).min(available_out);
        inner.telemetry.mark_slot_reading(slot, &req.request_id, &req.model, lane, ids.len() as u64, cached as u64);
        let _ = job.tx.send(Ok(CanonicalStreamEvent::Start { id: req.request_id.clone(), model: req.model.clone() }));
        // The Qwen4 prompt already opens `<think>` when reasoning is on, so output starts inside it.
        let def = SamplingDefaults::for_mode(inner.hparams.qwen4_template && !req.sampling.non_thinking);
        let parser = if inner.hparams.qwen4_template && !req.sampling.non_thinking && !qwen4_continues_assistant(&req) {
            NativeOutputParser::new_in_think()
        } else {
            NativeOutputParser::new()
        };
        let prompt_len = ids.len();
        if cached > 0 {
            info!(request_id = %req.request_id, tenant = %req.tenant_id, slot, cached, prompt = prompt_len, "prefix cache hit");
        }
        // Snapshot at the last prompt position but one (see `PrefixEntry`), when it is new.
        let snap_at = if slots[slot].snap.is_some() && prompt_len >= PREFIX_MIN_TOKENS && prompt_len - 1 > cached {
            prompt_len - 1
        } else {
            0
        };
        let mut tokens = ids;
        tokens.reserve(max_new);
        let script_ban = if script_filter_on() { script::ALL & !script::request_mask(&req) } else { 0 };
        Some(ActiveSeq {
            slot,
            tx: job.tx,
            request_id: req.request_id,
            tenant_id: req.tenant_id,
            model: req.model,
            lane,
            prefix_hash: req.prefix_hash,
            stop: req.sampling.stop,
            tokens,
            prompt_len,
            prefill_end: prompt_len,
            fed: cached,
            cached,
            snap_at,
            mm,
            max_new,
            output_count: 0,
            temperature: req.sampling.temperature.unwrap_or(def.temperature),
            top_p: req.sampling.top_p.unwrap_or(def.top_p),
            top_k: req.sampling.top_k.map_or(def.top_k, |k| k as usize).clamp(1, LOGITS_TOPK),
            presence_penalty: req.sampling.presence_penalty.unwrap_or(def.presence_penalty) as f32,
            frequency_penalty: req.sampling.frequency_penalty.unwrap_or(0.0) as f32,
            script_ban,
            gen_counts: HashMap::new(),
            rng: 0x517cc1b727220a95 ^ (started.elapsed().as_nanos() as u64) ^ ((slot as u64) << 32),
            parser,
            utf8_buf: Vec::new(),
            accumulated: String::new(),
            started,
            prefill_t0: None,
            prefill_seen: Instant::now(),
            prefill_ms: 0,
            decode_started: None,
            draft: Vec::new(),
            drafted: 0,
            accepted: 0,
        })
    }

    enum SeqOutcome {
        Continue,
        Done(StopReason),
        /// The client went away.
        Dropped,
    }

    /// Handles the token sampled for a sequence: stream it and decide whether to continue.
    fn accept_token(inner: &Qwen4EngineInner, s: &mut ActiveSeq, tok: u32) -> SeqOutcome {
        let vocab = inner.vocab_model.vocab();
        let token = LlamaToken(tok as i32);
        if vocab.is_eog(token) {
            return SeqOutcome::Done(StopReason::EndTurn);
        }
        s.output_count += 1;
        if s.presence_penalty != 0.0 || s.frequency_penalty != 0.0 {
            *s.gen_counts.entry(tok).or_insert(0) += 1;
        }
        s.utf8_buf.extend_from_slice(&vocab.token_to_piece(token, true, None));
        let started = *s.decode_started.get_or_insert_with(Instant::now);
        let live_tps = s.output_count as f64 / started.elapsed().as_secs_f64().max(0.001);
        inner
            .telemetry
            .update_slot_generating(s.slot, s.output_count, live_tps, s.prompt_len as u64 + s.output_count);

        let valid_len = match std::str::from_utf8(&s.utf8_buf) {
            Ok(_) => s.utf8_buf.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid_len > 0 {
            let text = String::from_utf8_lossy(&s.utf8_buf[..valid_len]).to_string();
            s.utf8_buf.drain(..valid_len);
            s.accumulated.push_str(&text);
            if s.stop.iter().any(|st| !st.is_empty() && s.accumulated.ends_with(st)) {
                return SeqOutcome::Done(StopReason::StopSequence);
            }
            for ev in s.parser.push(&text) {
                if s.tx.send(Ok(ev)).is_err() {
                    return SeqOutcome::Dropped;
                }
            }
        }
        // `tokens.len()` is the position this token would be fed at.
        if s.output_count as usize >= s.max_new || s.tokens.len() + 1 >= inner.hparams.max_ctx as usize {
            return SeqOutcome::Done(StopReason::MaxTokens);
        }
        s.tokens.push(tok);
        SeqOutcome::Continue
    }

    /// Sends the closing events of a finished sequence and frees its telemetry slot.
    fn finish_seq(inner: &Qwen4EngineInner, mut s: ActiveSeq, outcome: SeqOutcome) {
        let ctx_used = s.prompt_len as u64 + s.output_count;
        let mut stop_reason = match outcome {
            SeqOutcome::Done(r) => r,
            SeqOutcome::Continue | SeqOutcome::Dropped => {
                inner.telemetry.mark_slot_idle(s.slot, ctx_used, None);
                return;
            }
        };
        for ev in s.parser.finish() {
            let _ = s.tx.send(Ok(ev));
        }
        if s.parser.had_tool_calls() {
            stop_reason = StopReason::ToolUse;
        }
        let decode_tps = match s.decode_started {
            Some(t) if s.output_count > 0 => s.output_count as f64 / t.elapsed().as_secs_f64().max(0.001),
            _ => 0.0,
        };
        let ec = engine_cache_stats(inner);
        inner.telemetry.update_expert_cache(ec.clone());
        if trace_on() {
            let v: Vec<u64> = TRACE.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
            let ms = |x: u64| format!("{:.1}", x as f64 / 1e6);
            info!(steps = v[4], enqueue_ms = ms(v[0]), ple_ms = ms(v[5]), build_ms = ms(v[6]), wait_ms = ms(v[1]), mtp_catchup_ms = ms(v[2]),
                mtp_chain_ms = ms(v[3]), "trace fase worker");
        }
        info!(
            model = %inner.model_id,
            slot = s.slot,
            in_tok = s.prompt_len,
            out_tok = s.output_count,
            prefill_ms = s.prefill_ms,
            decode_tps = format!("{decode_tps:.1}"),
            mtp_accept = format!("{}/{}", s.accepted, s.drafted),
            exp_hit = format!("{:.1}%", ec.hit_rate_pct),
            exp_cached = format!("{}/{}", ec.cached_experts, ec.capacity_experts),
            gpus = inner.gpus.len(),
            "Qwen4Exp NVMe-MoE (CUDA) request selesai"
        );
        inner.telemetry.record_request(make_request_record(
            s.request_id.clone(),
            "done",
            s.slot,
            s.lane,
            s.model.clone(),
            s.prompt_len as u64,
            s.cached as u64,
            s.output_count,
            s.prefill_ms,
            decode_tps,
            s.started.elapsed().as_millis() as u64,
            stop_reason.as_openai_str(),
        ));
        inner.telemetry.record_tenant_request(
            &s.tenant_id,
            s.prompt_len as u64,
            s.cached as u64,
            s.output_count,
        );
        inner.telemetry.mark_slot_idle(s.slot, ctx_used, Some(&s.prefix_hash));
        let _ = s.tx.send(Ok(CanonicalStreamEvent::Usage(UsageStats {
            input_tokens: s.prompt_len as u64,
            output_tokens: s.output_count,
            cached_input_tokens: s.cached as u64,
        })));
        let _ = s.tx.send(Ok(CanonicalStreamEvent::Done { stop_reason }));
    }

    /// A prompt that got no rows for this long is prefilled before shorter ones.
    const PREFILL_AGE: std::time::Duration = std::time::Duration::from_secs(10);

    /// What one queued step carried, kept until the step completes (`CMOD_STEP_LOG`).
    struct StepRec {
        kind: &'static str,
        dec_rows: usize,
        pre_rows: usize,
        dec_seqs: usize,
        pre_seqs: usize,
        ctx_max: usize,
        /// Sum over the rows of the KV cells each row attends to (attention work), by row kind.
        dec_attn: u64,
        pre_attn: u64,
        split: bool,
        t_enq: Instant,
        enqueue: std::time::Duration,
        /// From this group's previous step completing to this step being queued.
        host: Option<std::time::Duration>,
    }

    impl StepRec {
        #[allow(clippy::too_many_arguments)]
        fn new(
            rows: &[RowIn],
            active: &[Option<ActiveSeq>],
            kind: &'static str,
            split: bool,
            t_enq: Instant,
            enqueue: std::time::Duration,
            host: Option<std::time::Duration>,
        ) -> Self {
            let mut r = StepRec {
                kind,
                dec_rows: 0,
                pre_rows: 0,
                dec_seqs: 0,
                pre_seqs: 0,
                ctx_max: 0,
                dec_attn: 0,
                pre_attn: 0,
                split,
                t_enq,
                enqueue,
                host,
            };
            let (mut dec_slots, mut pre_slots) = (Vec::new(), Vec::new());
            for row in rows {
                let Some(s) = active[row.slot].as_ref() else { continue };
                let cells = row.pos as usize + 1;
                r.ctx_max = r.ctx_max.max(cells);
                if (row.pos as usize) < s.prefill_end {
                    r.pre_rows += 1;
                    r.pre_attn += cells as u64;
                    pre_slots.push(row.slot);
                } else {
                    r.dec_rows += 1;
                    r.dec_attn += cells as u64;
                    dec_slots.push(row.slot);
                }
            }
            for v in [&mut dec_slots, &mut pre_slots] {
                v.sort_unstable();
                v.dedup();
            }
            (r.dec_seqs, r.pre_seqs) = (dec_slots.len(), pre_slots.len());
            r
        }
    }

    /// Per-step timing as CSV, one line per completed step (`CMOD_STEP_LOG=<path>`; off when
    /// unset). For measuring how prompt chunks stretch the steps of sequences that are decoding.
    struct StepLog {
        w: std::io::LineWriter<std::fs::File>,
        t0: Instant,
    }

    impl StepLog {
        fn open() -> Option<Self> {
            let path = std::env::var("CMOD_STEP_LOG").ok().filter(|p| !p.is_empty())?;
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path);
            let mut log = match file {
                Ok(f) => StepLog { w: std::io::LineWriter::new(f), t0: Instant::now() },
                Err(e) => {
                    warn!(path = %path, "CMOD_STEP_LOG: file tidak bisa dibuka: {e}");
                    return None;
                }
            };
            use std::io::Write;
            let header = "t_s,group,kind,dec_rows,pre_rows,dec_seqs,pre_seqs,ctx_max,dec_attn_k,pre_attn_k,split,\
                          enqueue_ms,host_ms,wait_ms,flight_ms,cycle_ms";
            if let Err(e) = writeln!(log.w, "{header}") {
                warn!(path = %path, "CMOD_STEP_LOG: gagal menulis: {e}");
                return None;
            }
            info!(path = %path, "CMOD_STEP_LOG aktif: timing per step ditulis sebagai CSV");
            Some(log)
        }

        /// `wait` is the host blocking on the step; `prev_done` this group's previous completion.
        fn write(&mut self, g: usize, r: &StepRec, wait: std::time::Duration, done: Instant, prev_done: Option<Instant>) -> std::io::Result<()> {
            use std::io::Write;
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let opt = |d: Option<std::time::Duration>| d.map_or(String::new(), |d| format!("{:.3}", ms(d)));
            writeln!(
                self.w,
                "{:.4},{g},{},{},{},{},{},{},{},{},{},{:.3},{},{:.3},{:.3},{}",
                done.duration_since(self.t0).as_secs_f64(),
                r.kind,
                r.dec_rows,
                r.pre_rows,
                r.dec_seqs,
                r.pre_seqs,
                r.ctx_max,
                r.dec_attn / 1000,
                r.pre_attn / 1000,
                u8::from(r.split),
                ms(r.enqueue),
                opt(r.host),
                ms(wait),
                ms(done.duration_since(r.t_enq)),
                opt(prev_done.map(|p| done.duration_since(p))),
            )
        }
    }

    /// Prompt chunks run ahead into the other group's step (`CMOD_QWEN4_RUN_AHEAD=0`: off).
    fn run_ahead_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_QWEN4_RUN_AHEAD").map_or(true, |v| v != "0"))
    }

    /// Prompt rows per step while other sequences are decoding (`CMOD_QWEN4_PREFILL_ROWS_MIXED`).
    fn prefill_rows_mixed() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CMOD_QWEN4_PREFILL_ROWS_MIXED").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, STEP_ROWS)
        })
    }

    /// Decode-priority interleaving while any sequence decodes and any prompt waits, in whichever
    /// groups they are (`CMOD_DECODE_INTERLEAVE`, default on; `0` = off, prompts then ride along
    /// `CMOD_QWEN4_PREFILL_ROWS_MIXED` rows in every step). Steps alternate between decode rows
    /// only (keeping the fast cached `d_pos` CUDA graphs) and one prompt chunk of
    /// `decode_interleave_chunk()` rows without decode rows, time-shared by `decode_share()`.
    fn decode_interleave_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_DECODE_INTERLEAVE").map_or(true, |v| v.trim() != "0"))
    }

    /// Share of the GPU time decoding sequences get while a prompt is prefilled
    /// (`CMOD_DECODE_SHARE`, default 0.5): after a prompt chunk that took `t`, decode steps alone
    /// run for `t * share / (1 - share)` before the next chunk.
    fn decode_share() -> f64 {
        static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("CMOD_DECODE_SHARE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5).clamp(0.05, 0.95))
    }

    /// Prompt chunk on interleaved prefill steps (`CMOD_DECODE_INTERLEAVE_CHUNK`, default 256).
    /// Measured on Qwen4: a step with prompt rows costs ~50 ms already at 16–64 rows (the rows
    /// touch most experts, so nearly all expert weights are read) and ~+0.45 ms per row past that,
    /// so small chunks waste most of the step: keep chunks large and share time instead.
    fn decode_interleave_chunk() -> usize {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            std::env::var("CMOD_DECODE_INTERLEAVE_CHUNK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(256)
                .clamp(16, STEP_ROWS)
        })
    }

    /// Wall-time counters (ns) of the worker's phases, logged per request with
    /// `CMOD_QWEN4_MTP_TRACE`: enqueue, step wait, MTP catch-up pass, MTP draft chain, steps, PLE
    /// rows (part of enqueue).
    static TRACE: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
    fn trace_on() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var_os("CMOD_QWEN4_MTP_TRACE").is_some())
    }
    fn trace_add(i: usize, t0: Instant) {
        if trace_on() {
            TRACE[i].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// MTP after a step: runs the block over `rows` (the step's kept rows paired with the token
    /// after each), flagging each decoding sequence's last row to draft from, then chains further
    /// single-row passes until each sequence has its draft tokens (`ActiveSeq::draft`).
    fn mtp_draft(
        inner: &Qwen4EngineInner,
        grp: &mut GroupStep,
        rows: &mut [MtpRow],
        active: &mut [Option<ActiveSeq>],
        slots: &mut [SeqState],
        host: &mut StepHost,
    ) -> Result<()> {
        let Some(mt) = inner.mtp.as_ref() else { return Ok(()) };
        let max_ctx = inner.hparams.max_ctx as usize;
        // Draft tokens a sequence may still use: the verify step's own sample always counts too.
        let budget = |s: &ActiveSeq| {
            mt.n_draft
                .min(s.max_new.saturating_sub(s.output_count as usize + 1))
                .min(max_ctx.saturating_sub(s.tokens.len() + 2))
        };
        rows.iter_mut().for_each(|r| r.logits = false);
        let mut drafting: Vec<usize> = Vec::new();
        let mut i = rows.len();
        while i > 0 {
            i -= 1;
            let r = &mut rows[i];
            let Some(s) = active[r.slot].as_ref() else { continue };
            // the row of the unfed last token of a decoding sequence predicts the next one
            if r.pos as usize + 1 == s.tokens.len() && s.fed + 1 == s.tokens.len() && budget(s) > 0 {
                r.logits = true;
                drafting.push(r.slot);
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        if mt.gpu != inner.last_gpu && !grp.mtp_hin_ready {
            // the step is done (its event waited on): its residual rows are in pinned memory
            let lg = &inner.gpus[inner.last_gpu];
            let hd = lg.bufs.d.hc_dim;
            let (rb, n) = (grp.r_base, grp.rows.len());
            inner.gpus[mt.gpu].dev.htod_pinned_async(&lg.hop_pin, rb * hd, n * hd, &at(&mt.h_in, rb * hd))?;
        }
        grp.mtp_hin_ready = false;
        let all_latin = script_filter_on()
            && drafting.iter().all(|&si| active[si].as_ref().is_some_and(|s| s.script_ban == script::ALL));
        let t_pass = Instant::now();
        let toks = mtp_pass(inner, grp, rows, slots, host, all_latin)?;
        trace_add(2, t_pass);
        let t_chain = Instant::now();
        // `toks` follows row order; `drafting` was filled back to front.
        drafting.reverse();
        for (&si, &tok) in drafting.iter().zip(&toks) {
            if let Some(s) = active[si].as_mut() {
                s.draft.push(tok);
            }
        }
        let mut chain: Vec<(usize, usize)> = drafting.iter().copied().enumerate().map(|(k, si)| (si, k)).collect();
        while !chain.is_empty() {
            let mut next: Vec<MtpRow> = Vec::new();
            let mut who: Vec<usize> = Vec::new();
            for &(si, k) in &chain {
                let Some(s) = active[si].as_ref() else { continue };
                if s.draft.is_empty() || s.draft.len() >= budget(s) {
                    continue;
                }
                let pos = s.tokens.len() - 1 + s.draft.len();
                next.push(MtpRow { slot: si, tok: *s.draft.last().unwrap_or(&0), pos: pos as u32, src: HSrc::Keep(k), logits: true });
                who.push(si);
            }
            if next.is_empty() {
                break;
            }
            let toks = mtp_pass(inner, grp, &next, slots, host, all_latin)?;
            for (&si, &tok) in who.iter().zip(&toks) {
                if let Some(s) = active[si].as_mut() {
                    s.draft.push(tok);
                }
            }
            chain = who.into_iter().enumerate().map(|(k, si)| (si, k)).collect();
        }
        trace_add(3, t_chain);
        Ok(())
    }

    enum RamLayerKv {
        F16 { k: Vec<u16>, v: Vec<u16> },
        Q8 { k: Vec<u8>, ks: Vec<u16>, v: Vec<u8>, vs: Vec<u16> },
    }

    struct RamPrefixEntry {
        tenant_id: String,
        tokens: Vec<u32>,
        at: usize,
        used: Instant,
        n_pages: usize,
        bytes: usize,
        kv: Vec<Option<RamLayerKv>>,
        gdn: Vec<Option<(Vec<f32>, Vec<f32>)>>,
        ple: Vec<Option<Vec<f32>>>,
        ring: Vec<Option<Vec<u16>>>,
    }

    /// L2 Host RAM LRU cache for evicted slot prefixes (QSA paged KV + GDN/PLE/indexer state).
    /// Restores 50K-100K token prefixes over PCIe in ~150-300ms instead of 10-15s full re-prefill.
    struct RamPrefixCache {
        budget_bytes: usize,
        used_bytes: usize,
        entries: Vec<RamPrefixEntry>,
    }

    impl RamPrefixCache {
        fn new(budget_bytes: usize) -> Self {
            Self { budget_bytes, used_bytes: 0, entries: Vec::new() }
        }

        fn evict_to_fit(&mut self, need_bytes: usize) {
            while self.used_bytes + need_bytes > self.budget_bytes && !self.entries.is_empty() {
                if let Some((idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used) {
                    let removed = self.entries.swap_remove(idx);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
                } else {
                    break;
                }
            }
        }
    }

    /// Host side of the shared KV pool: free pool pages and each slot's pages (its page table),
    /// mirrored in pinned memory and copied to every GPU's `kv_pt` on the GPU queues. A slot's
    /// table only grows while its sequence lives (entries already in use never change), and pages
    /// go back to the pool only once none of the sequence's work is queued.
    struct KvAlloc {
        free: Vec<u32>,
        pages: Vec<Vec<u32>>,
        pin: PinnedBuf<u32>,
        max_pages: usize,
        /// Prefix cache of each slot, valid while the slot holds the pages it needs.
        cache: Vec<Option<PrefixEntry>>,
        /// L2 Host RAM prefix cache holding evicted idle slots.
        ram: RamPrefixCache,
    }

    /// A slot's cached prompt prefix: its snapshot holds the state after `tokens[..at]` and its
    /// KV pages cells `0..=at` (the MTP cell `at` comes from token `at`, so a prompt reuses the
    /// entry only when it starts with all of `tokens`, `at + 1` of them).
    struct PrefixEntry {
        tenant_id: String,
        tokens: Vec<u32>,
        at: usize,
        used: Instant,
    }

    impl KvAlloc {
        fn new(inner: &Qwen4EngineInner) -> Result<Self> {
            let max_pages = kv_max_pages(&inner.hparams);
            Ok(Self {
                free: (0..inner.hparams.kv_pages).rev().collect(),
                pages: vec![Vec::new(); inner.n_slots],
                pin: inner.gpus[inner.first_gpu].dev.alloc_pinned::<u32>(inner.n_slots * max_pages)?,
                max_pages,
                cache: (0..inner.n_slots).map(|_| None).collect(),
                ram: RamPrefixCache::new(inner.ram_kv_budget_bytes),
            })
        }

        /// Copies an idle slot's QSA KV pages + recurrent snapshot from GPU to L2 Host RAM before
        /// freeing its VRAM pages. Best-effort: errors simply skip offloading.
        fn offload_slot_to_ram(&mut self, inner: &Qwen4EngineInner, st: &SeqState, si: usize) {
            if self.ram.budget_bytes == 0 {
                return;
            }
            let Some(pe) = self.cache[si].as_ref() else { return };
            if pe.at < 256 {
                return;
            }
            let Some(sn) = st.snap.as_ref() else { return };
            let n_pages = (pe.at + 1).div_ceil(KV_PAGE);
            if self.pages[si].len() < n_pages || n_pages == 0 {
                return;
            }
            let hp = &inner.hparams;
            let page_cells = KV_PAGE * (hp.n_head_kv as usize);
            let page_elems = page_cells * (hp.head_dim as usize);
            let page_scales = page_cells * (hp.head_dim as usize / 32);
            let all_layers: Vec<&Qwen4LayerResident> =
                inner.layers.iter().chain(inner.mtp.as_ref().map(|m| &m.layer)).collect();

            // Estimate byte size first so we don't allocate entries larger than the entire budget.
            let mut est_bytes = 0usize;
            for (li, pool_opt) in inner.kv_pool.iter().enumerate() {
                if li >= all_layers.len() {
                    break;
                }
                if let Some(pool) = pool_opt {
                    est_bytes += match pool {
                        KvPool::F16(_, _) => n_pages * page_elems * 2 * 2,
                        KvPool::Q8 { .. } => n_pages * (page_elems * 2 + page_scales * 2 * 2),
                    };
                }
            }
            for g in &sn.gdn {
                if let Some((c, s)) = g {
                    est_bytes += (c.len() + s.len()) * 4;
                }
            }
            for p in &sn.ple {
                if let Some(b) = p {
                    est_bytes += b.len() * 4;
                }
            }
            for r in &sn.ring {
                if let Some(b) = r {
                    est_bytes += b.len() * 2;
                }
            }
            if est_bytes > self.ram.budget_bytes {
                return;
            }

            // Copy QSA KV pages from each GPU asynchronously, then sync once per GPU.
            let mut kv_host: Vec<Option<RamLayerKv>> = Vec::with_capacity(inner.kv_pool.len());
            let slot_pages = &self.pages[si][..n_pages];
            for (li, pool_opt) in inner.kv_pool.iter().enumerate() {
                let Some(pool) = pool_opt else {
                    kv_host.push(None);
                    continue;
                };
                let dev = &inner.gpus[all_layers[li].gpu].dev;
                match pool {
                    KvPool::F16(dk, dv) => {
                        let mut hk = vec![0u16; n_pages * page_elems];
                        let mut hv = vec![0u16; n_pages * page_elems];
                        for (idx, &p) in slot_pages.iter().enumerate() {
                            let poff = (p as usize) * page_elems;
                            let hoff = idx * page_elems;
                            if dev.dtoh_u16_async(&at(dk, poff), &mut hk[hoff..hoff + page_elems]).is_err()
                                || dev.dtoh_u16_async(&at(dv, poff), &mut hv[hoff..hoff + page_elems]).is_err()
                            {
                                return;
                            }
                        }
                        kv_host.push(Some(RamLayerKv::F16 { k: hk, v: hv }));
                    }
                    KvPool::Q8 { k, ks, v, vs } => {
                        let mut hk = vec![0u8; n_pages * page_elems];
                        let mut hks = vec![0u16; n_pages * page_scales];
                        let mut hv = vec![0u8; n_pages * page_elems];
                        let mut hvs = vec![0u16; n_pages * page_scales];
                        for (idx, &p) in slot_pages.iter().enumerate() {
                            let pe_off = (p as usize) * page_elems;
                            let ps_off = (p as usize) * page_scales;
                            let he_off = idx * page_elems;
                            let hs_off = idx * page_scales;
                            if dev.dtoh_u8_async(&at(k, pe_off), &mut hk[he_off..he_off + page_elems]).is_err()
                                || dev.dtoh_u16_async(&at(ks, ps_off), &mut hks[hs_off..hs_off + page_scales]).is_err()
                                || dev.dtoh_u8_async(&at(v, pe_off), &mut hv[he_off..he_off + page_elems]).is_err()
                                || dev.dtoh_u16_async(&at(vs, ps_off), &mut hvs[hs_off..hs_off + page_scales]).is_err()
                            {
                                return;
                            }
                        }
                        kv_host.push(Some(RamLayerKv::Q8 { k: hk, ks: hks, v: hv, vs: hvs }));
                    }
                }
            }
            for g in &inner.gpus {
                if g.dev.synchronize().is_err() {
                    return;
                }
            }

            let gdn: Vec<Option<(Vec<f32>, Vec<f32>)>> = sn
                .gdn
                .iter()
                .map(|o| o.as_ref().map(|(c, s)| (c.as_slice().to_vec(), s.as_slice().to_vec())))
                .collect();
            let ple: Vec<Option<Vec<f32>>> = sn.ple.iter().map(|o| o.as_ref().map(|b| b.as_slice().to_vec())).collect();
            let ring: Vec<Option<Vec<u16>>> = sn.ring.iter().map(|o| o.as_ref().map(|b| b.as_slice().to_vec())).collect();

            // Remove any older RAM entry for the same tenant whose prefix is a subset of this one.
            let tenant_id = pe.tenant_id.clone();
            let tokens = pe.tokens.clone();
            let at_pos = pe.at;
            let mut i = 0;
            while i < self.ram.entries.len() {
                if self.ram.entries[i].tenant_id == tenant_id && tokens.starts_with(&self.ram.entries[i].tokens) {
                    let old = self.ram.entries.swap_remove(i);
                    self.ram.used_bytes = self.ram.used_bytes.saturating_sub(old.bytes);
                } else {
                    i += 1;
                }
            }
            self.ram.evict_to_fit(est_bytes);
            self.ram.used_bytes += est_bytes;
            self.ram.entries.push(RamPrefixEntry {
                tenant_id: tenant_id.clone(),
                tokens,
                at: at_pos,
                used: pe.used,
                n_pages,
                bytes: est_bytes,
                kv: kv_host,
                gdn,
                ple,
                ring,
            });
            debug!(
                slot = si,
                tenant = %tenant_id,
                tokens = at_pos,
                mb = est_bytes >> 20,
                ram_used_mb = self.ram.used_bytes >> 20,
                "L2 RAM prefix cache: tersimpan"
            );
        }

        /// Looks up a matching prefix in L2 Host RAM and restores it into slot `si`'s VRAM pages
        /// + recurrent snapshot. Returns the cached token count (`0` on miss).
        fn restore_from_ram(
            &mut self,
            inner: &Qwen4EngineInner,
            slots: &mut [SeqState],
            si: usize,
            tenant_id: &str,
            key: &[u32],
            idle: impl Fn(usize) -> bool,
        ) -> Result<usize> {
            if self.ram.entries.is_empty() || slots[si].snap.is_none() {
                return Ok(0);
            }
            let best_idx = self
                .ram
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.tenant_id == tenant_id && key.len() > e.tokens.len() && key.starts_with(&e.tokens))
                .max_by_key(|(_, e)| e.at)
                .map(|(idx, _)| idx);
            let Some(idx) = best_idx else { return Ok(0) };

            let entry = self.ram.entries.swap_remove(idx);
            self.ram.used_bytes = self.ram.used_bytes.saturating_sub(entry.bytes);
            let t0 = Instant::now();

            // Ensure VRAM KV pool has enough pages (evicting other idle slots into RAM if needed).
            let need = self.need(si, entry.n_pages * KV_PAGE);
            if need > self.free.len() {
                self.evict_idle(inner, slots, idle, need);
            }
            if !self.grow(inner, si, entry.n_pages * KV_PAGE)? {
                // Not enough VRAM pages right now; put entry back in RAM and fall back to fresh prefill.
                self.ram.used_bytes += entry.bytes;
                self.ram.entries.push(entry);
                return Ok(0);
            }

            let hp = &inner.hparams;
            let page_cells = KV_PAGE * (hp.n_head_kv as usize);
            let page_elems = page_cells * (hp.head_dim as usize);
            let page_scales = page_cells * (hp.head_dim as usize / 32);
            let all_layers: Vec<&Qwen4LayerResident> =
                inner.layers.iter().chain(inner.mtp.as_ref().map(|m| &m.layer)).collect();
            let slot_pages = &self.pages[si][..entry.n_pages];

            for (li, (pool_opt, host_opt)) in inner.kv_pool.iter().zip(entry.kv.iter()).enumerate() {
                let (Some(pool), Some(host_kv)) = (pool_opt, host_opt) else { continue };
                let dev = &inner.gpus[all_layers[li].gpu].dev;
                match (pool, host_kv) {
                    (KvPool::F16(dk, dv), RamLayerKv::F16 { k: hk, v: hv }) => {
                        for (i, &p) in slot_pages.iter().enumerate() {
                            let poff = (p as usize) * page_elems;
                            let hoff = i * page_elems;
                            dev.htod_u16_async(&hk[hoff..hoff + page_elems], &at(dk, poff))?;
                            dev.htod_u16_async(&hv[hoff..hoff + page_elems], &at(dv, poff))?;
                        }
                    }
                    (KvPool::Q8 { k, ks, v, vs }, RamLayerKv::Q8 { k: hk, ks: hks, v: hv, vs: hvs }) => {
                        for (i, &p) in slot_pages.iter().enumerate() {
                            let pe_off = (p as usize) * page_elems;
                            let ps_off = (p as usize) * page_scales;
                            let he_off = i * page_elems;
                            let hs_off = i * page_scales;
                            dev.htod_u8_async(&hk[he_off..he_off + page_elems], &at(k, pe_off))?;
                            dev.htod_u16_async(&hks[hs_off..hs_off + page_scales], &at(ks, ps_off))?;
                            dev.htod_u8_async(&hv[he_off..he_off + page_elems], &at(v, pe_off))?;
                            dev.htod_u16_async(&hvs[hs_off..hs_off + page_scales], &at(vs, ps_off))?;
                        }
                    }
                    _ => {}
                }
            }
            for g in &inner.gpus {
                g.dev.synchronize()?;
            }

            if let Some(sn) = slots[si].snap.as_mut() {
                for (dst, src) in sn.gdn.iter_mut().zip(entry.gdn.iter()) {
                    if let (Some((dc, ds)), Some((sc, ss))) = (dst.as_mut(), src.as_ref()) {
                        dc.as_mut_slice()[..sc.len()].copy_from_slice(sc);
                        ds.as_mut_slice()[..ss.len()].copy_from_slice(ss);
                    }
                }
                for (dst, src) in sn.ple.iter_mut().zip(entry.ple.iter()) {
                    if let (Some(db), Some(sb)) = (dst.as_mut(), src.as_ref()) {
                        db.as_mut_slice()[..sb.len()].copy_from_slice(sb);
                    }
                }
                for (dst, src) in sn.ring.iter_mut().zip(entry.ring.iter()) {
                    if let (Some(db), Some(sb)) = (dst.as_mut(), src.as_ref()) {
                        db.as_mut_slice()[..sb.len()].copy_from_slice(sb);
                    }
                }
            }
            restore_snapshot(inner, &mut slots[si])?;

            let cached = entry.at;
            self.cache[si] = Some(PrefixEntry {
                tenant_id: entry.tenant_id,
                tokens: entry.tokens,
                at: cached,
                used: Instant::now(),
            });
            info!(
                tenant = %tenant_id,
                slot = si,
                cached,
                restore_ms = t0.elapsed().as_millis(),
                "L2 RAM prefix cache hit (restored to VRAM)"
            );
            Ok(cached)
        }

        /// Pages slot `si` still needs to hold cells `0..cells`.
        fn need(&self, si: usize, cells: usize) -> usize {
            cells.div_ceil(KV_PAGE).min(self.max_pages).saturating_sub(self.pages[si].len())
        }

        /// Gives slot `si` pages for cells `0..cells`; false (nothing taken) if the pool is short.
        fn grow(&mut self, inner: &Qwen4EngineInner, si: usize, cells: usize) -> Result<bool> {
            let need = self.need(si, cells);
            if need == 0 {
                return Ok(true);
            }
            if need > self.free.len() {
                return Ok(false);
            }
            let old = self.pages[si].len();
            let base = si * self.max_pages;
            for k in 0..need {
                let p = self.free.pop().expect("checked above");
                self.pages[si].push(p);
                self.pin.as_mut_slice()[base + old + k] = p;
            }
            for (g, pt) in inner.gpus.iter().zip(&inner.kv_pt) {
                g.dev.htod_pinned_async(&self.pin, base + old, need, &at(pt, base + old))?;
            }
            Ok(true)
        }

        fn release(&mut self, si: usize) {
            self.free.append(&mut self.pages[si]);
            self.cache[si] = None;
        }

        /// Pages of a slot whose sequence ended: kept up to its prefix entry, else all freed.
        fn retire(&mut self, si: usize) {
            let keep = self.cache[si].as_ref().map_or(0, |e| (e.at + 1).div_ceil(KV_PAGE));
            if keep == 0 {
                self.release(si);
            } else if self.pages[si].len() > keep {
                let tail = self.pages[si].split_off(keep);
                self.free.extend(tail);
            }
        }

        /// Frees idle slots' cached prefixes, least recently used first (offloading each to L2
        /// Host RAM before releasing VRAM pages), until `want` pages are free or none is left.
        fn evict_idle(&mut self, inner: &Qwen4EngineInner, slots: &[SeqState], idle: impl Fn(usize) -> bool, want: usize) {
            while self.free.len() < want {
                let lru = (0..self.cache.len())
                    .filter(|&si| idle(si) && self.cache[si].is_some())
                    .min_by_key(|&si| self.cache[si].as_ref().map(|e| e.used));
                let Some(si) = lru else { break };
                self.offload_slot_to_ram(inner, &slots[si], si);
                debug!(slot = si, "prefix cache dipindah ke L2 RAM (KV pool dibutuhkan)");
                self.release(si);
            }
        }
    }

    /// Takes a sequence's KV pages back: it keeps its slot and tokens and prefills them all again
    /// (state reset), then goes on decoding where it was. Only for a sequence with no queued work.
    fn preempt_seq(inner: &Qwen4EngineInner, kv: &mut KvAlloc, s: &mut ActiveSeq, st: &mut SeqState) -> Result<()> {
        warn!(
            request_id = %s.request_id,
            tenant = %s.tenant_id,
            tokens = s.tokens.len(),
            "KV pool penuh: sequence dijeda dan diproses ulang nanti (preempt)"
        );
        inner.telemetry.record_kv_preemption();
        kv.release(s.slot);
        s.fed = 0;
        s.prefill_end = s.tokens.len();
        s.draft.clear();
        reset_seq_state(inner, st)
    }

    /// Publishes live KV pool utilization and per-tenant active KV usage to telemetry.
    fn publish_kv_telemetry(
        inner: &Qwen4EngineInner,
        kv: &KvAlloc,
        active: &[Option<ActiveSeq>],
        pending_jobs: usize,
        kv_extra: usize,
    ) {
        let total_pages = inner.hparams.kv_pages as usize;
        let used_pages: usize = kv.pages.iter().map(Vec::len).sum();
        let free_pages = kv.free.len();
        let mut reserved_pages = 0usize;
        let mut by_tenant: HashMap<&str, (usize, usize, usize)> = HashMap::new();
        for s in active.iter().flatten() {
            let committed_tokens = s.tokens.len().max(s.prefill_end) + kv_extra;
            let seq_reserved = kv.pages[s.slot].len().max(committed_tokens.div_ceil(KV_PAGE));
            reserved_pages += seq_reserved;
            let entry = by_tenant.entry(s.tenant_id.as_str()).or_insert((0, 0, 0));
            entry.0 += 1;
            entry.1 += kv.pages[s.slot].len();
            entry.2 += committed_tokens;
        }
        let tenant_active: Vec<(String, usize, usize, usize)> = by_tenant
            .into_iter()
            .map(|(tid, (act, pages, toks))| (tid.to_string(), act, pages, toks))
            .collect();
        inner.telemetry.update_kv_pool(
            total_pages,
            used_pages,
            reserved_pages,
            free_pages,
            KV_PAGE,
            pending_jobs,
            &tenant_active,
        );
    }

    /// Continuous-batching scheduler: up to `n_slots` requests are served at once. Each step
    /// carries one decode row per generating sequence of a group plus prompt chunks of its
    /// sequences still prefilling (up to `STEP_ROWS` rows), so the weights read per step serve
    /// every user. Sequences are split into `N_GROUPS` groups whose steps are kept in flight
    /// together: while the host waits for one group's step, the other's runs on the GPUs.
    fn worker_loop(inner: Arc<Qwen4EngineInner>, rx: std::sync::mpsc::Receiver<GenJob>, mut slots: Vec<SeqState>) {
        let n_slots = slots.len();
        let n_gram = inner.hparams.ple_ngram_size.max(1);
        let mut host = StepHost::new(&inner.hparams);
        let mut groups: Vec<GroupStep> = match (0..N_GROUPS).map(|g| GroupStep::new(&inner, g)).collect::<Result<Vec<_>>>() {
            Ok(g) => g,
            Err(e) => {
                warn!("Qwen4Exp NVMe-MoE (CUDA): gagal menyiapkan buffer step: {e:#}");
                return;
            }
        };
        let mut in_flight = [false; N_GROUPS];
        let mut active: Vec<Option<ActiveSeq>> = (0..n_slots).map(|_| None).collect();
        let mut seq_group = vec![0usize; n_slots];
        // Admission order of the sequences (oldest first), for fair prefill scheduling.
        let mut order: Vec<usize> = Vec::with_capacity(n_slots);
        let mut row_seq: Vec<usize> = Vec::with_capacity(STEP_ROWS);
        let mut disconnected = false;
        let mut turn = 0usize;
        // Interleaving: when the next prompt chunk may start (decode steps alone until then), and
        // per group when its in-flight prompt chunk was queued.
        let mut prefill_gate: Option<Instant> = None;
        let mut prefill_chunk_enq: [Option<Instant>; N_GROUPS] = [None; N_GROUPS];
        let mut step_log = StepLog::open();
        let mut step_rec: [Option<StepRec>; N_GROUPS] = std::array::from_fn(|_| None);
        let mut step_done: [Option<Instant>; N_GROUPS] = [None; N_GROUPS];
        let mut kv = match KvAlloc::new(&inner) {
            Ok(k) => k,
            Err(e) => {
                warn!("Qwen4Exp NVMe-MoE (CUDA): gagal menyiapkan KV pool: {e:#}");
                return;
            }
        };
        // Oldest sequence that could not get KV pages: younger ones take no new pages and give
        // theirs back (preempted) until it has them, so the oldest always moves on.
        let mut starving: Option<usize> = None;
        let max_ctx = inner.hparams.max_ctx as usize;
        // KV cells a step needs past its rows: the MTP pass after it writes up to n_draft more.
        let kv_extra = inner.mtp.as_ref().map_or(1, |m| m.n_draft.max(1));
        let mut pending: std::collections::VecDeque<PendingJob> = std::collections::VecDeque::new();
        let total_kv_pages = inner.hparams.kv_pages as usize;
        let admission_on = kv_admission_on();
        let quota_pct = user_kv_quota_pct();
        let headroom_pages = kv_admission_headroom_pages();
        publish_kv_telemetry(&inner, &kv, &active, 0, kv_extra);

        loop {
            let mut kv_dirty = false;
            // Pages of finished sequences go back to the pool (none of their work is queued).
            for si in 0..n_slots {
                if active[si].is_none() && !kv.pages[si].is_empty() {
                    kv.retire(si);
                    kv_dirty = true;
                }
            }
            if kv_dirty {
                publish_kv_telemetry(&inner, &kv, &active, pending.len(), kv_extra);
                kv_dirty = false;
            }
            // 1a. Receive waiting jobs into the admission queue (block only when completely idle).
            loop {
                let job = if order.is_empty() && !in_flight.iter().any(|&f| f) && pending.is_empty() {
                    if disconnected {
                        return;
                    }
                    match rx.recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    }
                } else {
                    match rx.try_recv() {
                        Ok(j) => j,
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                };
                if let Some(pj) = prepare_job(&inner, job) {
                    pending.push_back(pj);
                    kv_dirty = true;
                }
            }
            // Drop queued jobs whose client disconnected while waiting for admission.
            let prev_pending = pending.len();
            pending.retain(|p| !p.tx.is_closed());
            if pending.len() != prev_pending {
                kv_dirty = true;
            }
            // 1b. Admit eligible queued jobs into free slots under KV-aware admission control
            //     and per-user KV cache quota.
            while !pending.is_empty() && active.iter().any(|a| a.is_none()) {
                let now = Instant::now();
                let mut active_reserved_pages = 0usize;
                let mut tenant_reserved_pages: HashMap<&str, usize> = HashMap::new();
                for s in active.iter().flatten() {
                    let committed = kv.pages[s.slot]
                        .len()
                        .max((s.tokens.len().max(s.prefill_end) + kv_extra).div_ceil(KV_PAGE));
                    active_reserved_pages += committed;
                    *tenant_reserved_pages.entry(s.tenant_id.as_str()).or_insert(0) += committed;
                }
                let candidates: Vec<AdmissionCandidate<'_>> = pending
                    .iter()
                    .map(|p| AdmissionCandidate {
                        need_pages: (p.ids.len() + kv_extra).div_ceil(KV_PAGE),
                        tenant_id: p.req.tenant_id.as_str(),
                        interactive: p.req.priority == PriorityLane::Interactive,
                        aged: now.duration_since(p.enqueued_at) >= PREFILL_AGE,
                    })
                    .collect();
                let (chosen, deferrals) = select_admission_candidate(
                    &candidates,
                    order.len(),
                    total_kv_pages,
                    active_reserved_pages,
                    &tenant_reserved_pages,
                    starving.is_some(),
                    admission_on,
                    quota_pct,
                    headroom_pages,
                );
                for (di, reason) in deferrals {
                    if let Some(p) = pending.get_mut(di) {
                        match reason {
                            DeferReason::KvCapacity if !p.deferred_kv => {
                                p.deferred_kv = true;
                                inner.telemetry.record_kv_admission_defer();
                                info!(
                                    request_id = %p.req.request_id,
                                    tenant = %p.req.tenant_id,
                                    prompt_tokens = p.ids.len(),
                                    active_reserved_pages,
                                    total_kv_pages,
                                    "KV admission: request antre menunggu kapasitas KV pool"
                                );
                            }
                            DeferReason::UserQuota if !p.deferred_quota => {
                                p.deferred_quota = true;
                                inner.telemetry.record_tenant_quota_defer(&p.req.tenant_id);
                                info!(
                                    request_id = %p.req.request_id,
                                    tenant = %p.req.tenant_id,
                                    prompt_tokens = p.ids.len(),
                                    quota_pct,
                                    "KV quota: request antre karena melebihi kuota KV per-user"
                                );
                            }
                            _ => {}
                        }
                    }
                }
                let Some(idx) = chosen else {
                    break;
                };
                let pj = pending.remove(idx).expect("valid index");
                // A slot whose last step may still be running is never handed out: its state
                // is reset on the GPU queue (stream-ordered after that step) and on the host.
                let free: Vec<usize> = (0..n_slots).filter(|&si| active[si].is_none()).collect();
                if let Some(s) = admit_pending(&inner, pj, &free, &mut kv, &mut slots) {
                    let free = s.slot;
                    let mut count = [0usize; N_GROUPS];
                    for &si in &order {
                        count[seq_group[si]] += 1;
                    }
                    seq_group[free] = (0..N_GROUPS).min_by_key(|&g| count[g]).unwrap_or(0);
                    active[free] = Some(s);
                    order.push(free);
                    kv_dirty = true;
                }
            }
            if kv_dirty {
                publish_kv_telemetry(&inner, &kv, &active, pending.len(), kv_extra);
            }

            let g = turn;
            turn = (turn + 1) % N_GROUPS;
            let mut t_built: Option<Instant> = None;

            // 2. Finish this group's step in flight: advance its sequences, sample, stream. With
            //    MTP, a decoding sequence's rows are its last token then its draft tokens: each
            //    row's sample is accepted while it matches the next row's draft (sampling stays
            //    exact: a draft row only stands in for the token the sampler then picks), and the
            //    rows after a mismatch are void. Then the MTP block catches up on the kept rows and
            //    drafts the next tokens.
            if in_flight[g] {
                in_flight[g] = false;
                let grp = &mut groups[g];
                let t_wait = Instant::now();
                let waited = complete_step(&inner, grp);
                trace_add(1, t_wait);
                if let Err(err) = waited {
                    fail_all(&inner, &mut active, &mut order, &mut in_flight, &err);
                    continue;
                }
                if let Some(t) = prefill_chunk_enq[g].take() {
                    let share = decode_share();
                    let now = Instant::now();
                    prefill_gate = Some(now + now.duration_since(t).mul_f64(share / (1.0 - share)));
                }
                if let Some(log) = step_log.as_mut() {
                    let done = Instant::now();
                    if let Some(rec) = step_rec[g].take() {
                        if let Err(e) = log.write(g, &rec, done.duration_since(t_wait), done, step_done[g]) {
                            warn!("CMOD_STEP_LOG: gagal menulis, log dimatikan: {e}");
                            step_log = None;
                        }
                    }
                    step_done[g] = Some(done);
                }
                let mut li = 0usize;
                let mut finished: Vec<(usize, SeqOutcome)> = Vec::new();
                let mut kept = vec![0usize; n_slots];
                let mut void = vec![false; n_slots];
                let mut mtp_rows: Vec<MtpRow> = Vec::new();
                for (t, r) in grp.rows.iter().enumerate() {
                    let cand = r.logits.then(|| {
                        li += 1;
                        li - 1
                    });
                    if void[r.slot] {
                        continue;
                    }
                    let Some(s) = active[r.slot].as_mut() else { continue };
                    kept[r.slot] += 1;
                    s.fed = r.pos as usize + 1;
                    let last_of_seq = grp.rows.get(t + 1).is_none_or(|nx| nx.slot != r.slot);
                    if s.fed <= s.prompt_len && last_of_seq {
                        let secs = s.prefill_t0.map_or(1.0, |t| t.elapsed().as_secs_f64().max(0.001));
                        inner.telemetry.update_slot_prefill(r.slot, s.fed as u64, s.fed as f64 / secs);
                        if s.fed == s.prompt_len {
                            s.prefill_ms = s.started.elapsed().as_millis() as u64;
                        }
                    }
                    if let Some(c) = cand {
                        let k = LOGITS_TOPK;
                        let (tv, ti) = (&grp.top_v.as_slice()[c * k..(c + 1) * k], &grp.top_i.as_slice()[c * k..(c + 1) * k]);
                        let pen = Penalties {
                            presence: s.presence_penalty,
                            frequency: s.frequency_penalty,
                            counts: &s.gen_counts,
                            ban: s.script_ban,
                            scripts: &inner.token_scripts,
                        };
                        let tok = sample_token(tv, ti, s.temperature, s.top_p, s.top_k, &pen, &mut s.rng);
                        let next_draft = grp.rows.get(t + 1).filter(|nx| nx.slot == r.slot).map(|nx| nx.tok);
                        match accept_token(&inner, s, tok) {
                            SeqOutcome::Continue => {
                                if let Some(dt) = next_draft {
                                    s.drafted += 1;
                                    if dt == tok {
                                        s.accepted += 1;
                                    } else {
                                        void[r.slot] = true;
                                    }
                                }
                            }
                            other => {
                                finished.push((r.slot, other));
                                void[r.slot] = true;
                                continue;
                            }
                        }
                    }
                    // MTP row of the next position: its token is known now (prompt or sampled).
                    if inner.mtp.is_some() && (r.pos as usize + 1) < s.tokens.len() {
                        if r.pos == 0 {
                            mtp_rows.push(MtpRow { slot: r.slot, tok: s.tokens[0], pos: 0, src: HSrc::Zero, logits: false });
                        }
                        let p1 = r.pos as usize + 1;
                        mtp_rows.push(MtpRow { slot: r.slot, tok: s.tokens[p1], pos: p1 as u32, src: HSrc::Trunk(t), logits: false });
                    }
                }
                // Each sequence's live state copy moves past its kept rows.
                let mut seen = vec![false; n_slots];
                for r in &grp.rows {
                    if !seen[r.slot] {
                        seen[r.slot] = true;
                        slots[r.slot].cur = (slots[r.slot].cur + kept[r.slot]) % inner.n_copies;
                        if let Some(s) = active[r.slot].as_mut() {
                            s.draft.clear();
                        }
                    }
                }
                inner.telemetry.update_expert_cache(engine_cache_stats(&inner));
                let had_finished = !finished.is_empty();
                for (si, outcome) in finished {
                    if let Some(s) = active[si].take() {
                        finish_seq(&inner, s, outcome);
                    }
                    order.retain(|&x| x != si);
                }
                if had_finished {
                    publish_kv_telemetry(&inner, &kv, &active, pending.len(), kv_extra);
                }
                if let Err(err) = mtp_draft(&inner, grp, &mut mtp_rows, &mut active, &mut slots, &mut host) {
                    fail_all(&inner, &mut active, &mut order, &mut in_flight, &err);
                    continue;
                }
                t_built = Some(Instant::now());
                // Prefix cache: snapshot sequences that just reached their snapshot position
                // (queued after this step's work and its MTP pass, before the slot's next step).
                let mut snap_err = None;
                let mut in_step = vec![false; n_slots];
                for r in &groups[g].rows {
                    in_step[r.slot] = true;
                }
                for si in 0..n_slots {
                    let Some(s) = active[si].as_mut() else { continue };
                    if s.snap_at == 0 || s.fed != s.snap_at || !in_step[si] {
                        continue;
                    }
                    if let Err(e) = take_snapshot(&inner, &slots[si]) {
                        snap_err = Some(e);
                        break;
                    }
                    let key = s.mm.as_ref().map_or(&s.tokens[..], |m| &m.key[..]);
                    kv.cache[si] = Some(PrefixEntry {
                        tenant_id: s.tenant_id.clone(),
                        tokens: key[..s.snap_at + 1].to_vec(),
                        at: s.snap_at,
                        used: Instant::now(),
                    });
                    s.snap_at = 0;
                }
                if let Some(err) = snap_err {
                    fail_all(&inner, &mut active, &mut order, &mut in_flight, &err);
                    continue;
                }
            }

            // Rows of each sequence queued in another group's step still in flight (a prompt run
            // ahead there, see below), and whether one of them wants logits.
            let mut ahead = vec![0usize; n_slots];
            let mut ahead_logits = vec![false; n_slots];
            for (h, gs) in groups.iter().enumerate() {
                if h != g && in_flight[h] {
                    for r in &gs.rows {
                        ahead[r.slot] += 1;
                        ahead_logits[r.slot] |= r.logits;
                    }
                }
            }

            // 3. Drop this group's sequences whose client went away (none of its rows is in
            //    flight now).
            order.retain(|&si| {
                let gone = seq_group[si] == g && ahead[si] == 0 && active[si].as_ref().is_some_and(|s| s.tx.is_closed());
                if gone {
                    let s = active[si].take().expect("active");
                    finish_seq(&inner, s, SeqOutcome::Dropped);
                }
                !gone
            });

            // 4. Build the group's next step: decode rows first, then prompt chunks in
            //    admission order. When both decode and prefill are active and
            //    `CMOD_DECODE_INTERLEAVE > 0`, alternate N pure decode steps (preserving fast
            //    cached CUDA graphs) with 1 pure prefill chunk (preserving MMQ8 prefill speed).
            row_seq.clear();
            let mine = |si: &usize| seq_group[*si] == g;
            let has_my_prefill = order.iter().any(|&si| {
                mine(&si) && ahead[si] == 0 && active[si].as_ref().is_some_and(|s| s.fed < s.prefill_end)
            });
            // Decoding and prefilling sequences usually sit in different groups, so whether to
            // interleave is decided over all of them: a prompt chunk in one group stretches the
            // other group's decode step too (the GPUs run the queued steps in order).
            let anyone_decoding = order.iter().any(|&si| active[si].as_ref().is_some_and(|s| s.fed >= s.prefill_end));
            let anyone_prefilling = order.iter().any(|&si| active[si].as_ref().is_some_and(|s| s.fed < s.prefill_end));
            let interleave_active = decode_interleave_on() && anyone_decoding && anyone_prefilling;
            if !interleave_active {
                prefill_gate = None;
            }
            // One prompt chunk at a time: not while another group's chunk is still in flight.
            let chunk_in_flight = prefill_chunk_enq.iter().zip(in_flight.iter()).any(|(c, &f)| f && c.is_some());
            let prefill_turn = interleave_active
                && has_my_prefill
                && !chunk_in_flight
                && prefill_gate.is_none_or(|t| Instant::now() >= t);
            let decode_only_turn = interleave_active && !prefill_turn;
            if !prefill_turn {
                for &si in order.iter().filter(|si| mine(si)) {
                    let s = active[si].as_mut().expect("active");
                    if ahead[si] == 0 && s.fed >= s.prefill_end && s.fed < s.tokens.len() {
                        // the last token, then the draft tokens that fit
                        let room = STEP_ROWS.saturating_sub(row_seq.len());
                        if room == 0 {
                            s.draft.clear();
                            continue;
                        }
                        s.draft.truncate(room - 1);
                        for _ in 0..=s.draft.len() {
                            row_seq.push(si);
                        }
                    }
                }
            }
            let row_cap = if decode_only_turn {
                row_seq.len()
            } else if prefill_turn {
                decode_interleave_chunk()
            } else if anyone_decoding {
                (row_seq.len() + prefill_rows_mixed()).min(STEP_ROWS)
            } else {
                STEP_ROWS
            };
            // A prompt whose previous chunk is still in flight in another group runs ahead here
            // (its next chunk queues behind that one on every GPU): each GPU then works on one
            // chunk while the next GPU works on the one before, with whole-step batches. Not past
            // a snapshot position (the state there is copied first) nor after a logits row, and
            // only with the rows this group's own sequences leave.
            let ahead_ok = |si: usize, s: &ActiveSeq| {
                run_ahead_on() && !s.tx.is_closed() && !ahead_logits[si] && s.draft.is_empty() && s.fed + ahead[si] < s.prefill_end
                    && !(s.snap_at > 0 && s.snap_at == s.fed + ahead[si])
            };
            // The group's own prompts go shortest-remaining first (a short question does not wait
            // behind a long document), except that one that got no rows for `PREFILL_AGE` goes
            // first in admission order so a stream of short prompts cannot starve it.
            let mut own: Vec<usize> = order.iter().copied().filter(|&si| ahead[si] == 0 && mine(&si)).collect();
            own.sort_by_key(|&si| {
                let s = active[si].as_ref().expect("active");
                if s.prefill_seen.elapsed() >= PREFILL_AGE { 0 } else { s.prefill_end.saturating_sub(s.fed).max(1) }
            });
            let runs = order.iter().copied().filter(|&si| ahead[si] > 0 && ahead_ok(si, active[si].as_ref().expect("active")));
            for si in own.into_iter().chain(runs) {
                let s = active[si].as_ref().expect("active");
                let fed = s.fed + ahead[si];
                if fed < s.prefill_end {
                    let budget = row_cap.saturating_sub(row_seq.len());
                    // a chunk stops at the snapshot position so the state there can be copied
                    let end = if s.snap_at > fed { s.snap_at } else { s.prefill_end };
                    for _ in 0..budget.min(end - fed) {
                        row_seq.push(si);
                    }
                }
                if row_seq.len() >= row_cap {
                    break;
                }
            }
            // KV pages for the rows (see `KvAlloc`), oldest sequence first.
            let mut retired_any = false;
            for si in 0..n_slots {
                if active[si].is_none() && !kv.pages[si].is_empty() {
                    kv.retire(si);
                    retired_any = true;
                }
            }
            if retired_any {
                publish_kv_telemetry(&inner, &kv, &active, pending.len(), kv_extra);
            }
            if let Err(err) = alloc_step_pages(
                &inner,
                &mut kv,
                &mut starving,
                &mut row_seq,
                &order,
                &mut active,
                &mut slots,
                &seq_group,
                &in_flight,
                &ahead,
                max_ctx,
                kv_extra,
            ) {
                fail_all(&inner, &mut active, &mut order, &mut in_flight, &err);
                continue;
            }
            if row_seq.is_empty() {
                // Nothing to decode here and no step anywhere on the GPUs (e.g. the decoding
                // sequence is starved of KV pages): let the prompt go next instead of spinning.
                if decode_only_turn && !in_flight.iter().any(|&f| f) {
                    prefill_gate = None;
                }
                continue;
            }
            let grp = &mut groups[g];
            grp.rows.clear();
            let mut next_pos = ahead.clone();
            for &si in &row_seq {
                let s = active[si].as_mut().expect("active");
                let pos = s.fed + next_pos[si];
                next_pos[si] += 1;
                if s.prefill_t0.is_none() {
                    s.prefill_t0 = Some(Instant::now());
                }
                s.prefill_seen = Instant::now();
                let t = grp.rows.len();
                // positions past the sampled tokens hold draft tokens
                let tok_at = |p: usize| if p < s.tokens.len() { s.tokens[p] } else { s.draft[p - s.tokens.len()] };
                grp.rows.push(RowIn { slot: si, tok: tok_at(pos), pos: pos as u32, logits: pos + 1 >= s.tokens.len() });
                for k in 0..n_gram {
                    grp.ple_win[t * n_gram + k] = if pos >= k { tok_at(pos - k) as i64 } else { -1 };
                }
            }

            // 5. Queue it. Split into per-GPU micro-batches only when no other group's step is
            //    there to fill the pipeline.
            let split = !in_flight.iter().enumerate().any(|(o, &f)| o != g && f);
            let t_enq = Instant::now();
            if let Some(t) = t_built.take() {
                trace_add(6, t);
            }
            // Rows running ahead read the state copy the in-flight rows end on.
            let shift: Vec<(usize, usize)> = (0..n_slots).filter(|&si| ahead[si] > 0 && next_pos[si] > ahead[si]).map(|si| (si, slots[si].cur)).collect();
            for &(si, c) in &shift {
                slots[si].cur = (c + ahead[si]) % inner.n_copies;
            }
            let all_latin = script_filter_on()
                && grp.rows.iter().all(|r| active[r.slot].as_ref().is_some_and(|s| s.script_ban == script::ALL));
            let enq = enqueue_step(&inner, grp, &mut slots, &mut host, split, all_latin);
            let enq_dur = t_enq.elapsed();
            for &(si, c) in &shift {
                slots[si].cur = c;
            }
            trace_add(0, t_enq);
            if trace_on() {
                TRACE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Err(err) = enq {
                fail_all(&inner, &mut active, &mut order, &mut in_flight, &err);
                continue;
            }
            in_flight[g] = true;
            prefill_chunk_enq[g] = prefill_turn.then_some(t_enq);
            if step_log.is_some() {
                let rows = &groups[g].rows;
                let has_dec = rows.iter().any(|r| active[r.slot].as_ref().is_some_and(|s| r.pos as usize >= s.prefill_end));
                let has_pre = rows.iter().any(|r| active[r.slot].as_ref().is_some_and(|s| (r.pos as usize) < s.prefill_end));
                let kind = match (decode_only_turn, prefill_turn, has_dec, has_pre) {
                    (true, _, _, _) => "il_decode",
                    (_, true, _, _) => "il_prefill",
                    (_, _, true, true) => "mixed",
                    (_, _, false, true) => "prefill",
                    _ => "decode",
                };
                let host = step_done[g].map(|d| t_enq.saturating_duration_since(d));
                step_rec[g] = Some(StepRec::new(rows, &active, kind, split, t_enq, enq_dur, host));
            }
        }
    }

    /// Gives the sequences of a step being built (`row_seq`, rows of a sequence consecutive) the KV
    /// pages their rows and the MTP pass after them write. Oldest sequence first; when the pool is
    /// short, younger sequences with no queued work are preempted (`preempt_seq`), a prompt chunk
    /// shrinks to what fits, and otherwise the sequence sits this step out (`starving`).
    #[allow(clippy::too_many_arguments)]
    fn alloc_step_pages(
        inner: &Qwen4EngineInner,
        kv: &mut KvAlloc,
        starving: &mut Option<usize>,
        row_seq: &mut Vec<usize>,
        order: &[usize],
        active: &mut [Option<ActiveSeq>],
        slots: &mut [SeqState],
        seq_group: &[usize],
        in_flight: &[bool; N_GROUPS],
        ahead: &[usize],
        max_ctx: usize,
        kv_extra: usize,
    ) -> Result<()> {
        let n_slots = active.len();
        let age = |si: usize| order.iter().position(|&x| x == si).unwrap_or(usize::MAX);
        if starving.is_some_and(|st| active[st].is_none()) {
            *starving = None;
        }
        // Frees pages for `si` by preempting younger sequences whose group has nothing queued,
        // youngest first, until `need` pages are free.
        let reclaim = |kv: &mut KvAlloc, active: &mut [Option<ActiveSeq>], slots: &mut [SeqState], si: usize,
                           need: usize, preempted: &mut Vec<usize>|
         -> Result<()> {
            // idle slots' cached prefixes go first (saved to L2 Host RAM before releasing VRAM)
            kv.evict_idle(inner, slots, |v| active[v].is_none(), need);
            for &v in order.iter().rev() {
                if kv.free.len() >= need || v == si || age(v) <= age(si) {
                    break;
                }
                if kv.pages[v].is_empty() || in_flight[seq_group[v]] || ahead[v] > 0 {
                    continue;
                }
                if let Some(s) = active[v].as_mut() {
                    preempt_seq(inner, kv, s, &mut slots[v])?;
                    preempted.push(v);
                }
            }
            Ok(())
        };
        let mut preempted: Vec<usize> = Vec::new();
        if let Some(st) = *starving {
            if let Some(s) = active[st].as_ref() {
                let need = kv.need(st, (s.fed + 1 + kv_extra).min(max_ctx));
                reclaim(kv, active, slots, st, need, &mut preempted)?;
            }
        }
        let mut count = vec![0usize; n_slots];
        for &si in row_seq.iter() {
            count[si] += 1;
        }
        for &si in order {
            if count[si] == 0 {
                continue;
            }
            if preempted.contains(&si) {
                count[si] = 0;
                continue;
            }
            let Some(s) = active[si].as_ref() else {
                count[si] = 0;
                continue;
            };
            let (fed, prefilling) = (s.fed + ahead[si], s.fed + ahead[si] < s.prefill_end);
            let cells = |rows: usize| (fed + rows + kv_extra).min(max_ctx);
            let blocked = starving.is_some_and(|st| st != si && age(si) > age(st));
            if blocked && kv.need(si, cells(count[si])) > 0 {
                count[si] = 0;
                continue;
            }
            if !kv.grow(inner, si, cells(count[si]))? {
                let need = kv.need(si, cells(count[si]));
                reclaim(kv, active, slots, si, need, &mut preempted)?;
                if !kv.grow(inner, si, cells(count[si]))? {
                    // a prompt chunk shrinks to the cells left; otherwise wait for pages
                    let room = (kv.pages[si].len() + kv.free.len()) * KV_PAGE;
                    let fit = room.saturating_sub(fed + kv_extra).min(count[si]);
                    if prefilling && fit > 0 && kv.grow(inner, si, cells(fit))? {
                        count[si] = fit;
                    } else {
                        count[si] = 0;
                        if starving.is_none_or(|st| age(si) < age(st)) {
                            *starving = Some(si);
                        }
                        continue;
                    }
                }
            }
            if *starving == Some(si) {
                *starving = None;
            }
        }
        for &v in &preempted {
            count[v] = 0;
        }
        let mut kept = vec![0usize; n_slots];
        row_seq.retain(|&si| {
            kept[si] += 1;
            kept[si] <= count[si]
        });
        Ok(())
    }

    /// Returns true if the error string indicates a sticky/unrecoverable CUDA context fault
    /// where every subsequent CUDA call on this process will keep failing until restart.
    fn is_sticky_cuda_error(msg: &str) -> bool {
        const FATAL: &[&str] = &[
            "CUDA_ERROR_LAUNCH_FAILED",
            "CUDA_ERROR_ILLEGAL_ADDRESS",
            "CUDA_ERROR_ILLEGAL_INSTRUCTION",
            "CUDA_ERROR_LAUNCH_TIMEOUT",
            "CUDA_ERROR_ECC_UNCORRECTABLE",
            "CUDA_ERROR_HARDWARE_STACK_ERROR",
            "CUDA_ERROR_MISALIGNED_ADDRESS",
            "CUDA_ERROR_INVALID_PC",
            "CUDA_ERROR_CONTEXT_IS_DESTROYED",
            "CUDA_ERROR_ASSERT",
        ];
        FATAL.iter().any(|k| msg.contains(k))
    }

    /// Exits the process with code 75 after a short grace period so systemd (`Restart=on-failure`)
    /// automatically recreates a clean CUDA context instead of staying stuck returning 502s.
    /// Disable with `CMOD_CUDA_AUTO_RECOVER=0`.
    fn maybe_trigger_cuda_recovery(msg: &str) {
        if !is_sticky_cuda_error(msg) {
            return;
        }
        if std::env::var("CMOD_CUDA_AUTO_RECOVER")
            .ok()
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
        {
            return;
        }
        static TRIGGERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if TRIGGERED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let reason = msg.to_string();
        error!(
            error = %reason,
            "Fatal sticky CUDA context error detected — exiting with code 75 in 250ms for automatic systemd recovery"
        );
        std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(250));
            std::process::exit(75);
        });
    }

    /// Fails every active request after an engine error and drains the GPU queues.
    fn fail_all(
        inner: &Qwen4EngineInner,
        active: &mut [Option<ActiveSeq>],
        order: &mut Vec<usize>,
        in_flight: &mut [bool; N_GROUPS],
        err: &anyhow::Error,
    ) {
        warn!("Qwen4Exp NVMe-MoE (CUDA) error: {err:#}");
        for g in &inner.gpus {
            let _ = g.dev.synchronize();
        }
        *in_flight = [false; N_GROUPS];
        let msg = format!("{err:#}");
        for si in order.drain(..) {
            let Some(s) = active[si].take() else { continue };
            inner.telemetry.record_request(make_request_record(
                s.request_id.clone(),
                "error",
                si,
                s.lane,
                s.model.clone(),
                s.prompt_len as u64,
                0,
                s.output_count,
                0,
                0.0,
                s.started.elapsed().as_millis() as u64,
                "error",
            ));
            inner.telemetry.mark_slot_idle(si, 0, None);
            let _ = s.tx.send(Err(anyhow!("{msg}")));
        }
        maybe_trigger_cuda_recovery(&msg);
    }

    impl InferenceBackend for Qwen4ExpCudaBackend {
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
            let (inner, vision) = (self.inner.clone(), self.vision.clone());
            Box::pin(async move {
                let (tx, mut rx) = mpsc::unbounded_channel();
                // Images are encoded here, off the worker thread (one request at a time).
                let mm = if qwen4_request_images(&req).is_empty() {
                    None
                } else {
                    let r = req.clone();
                    let mm = tokio::task::spawn_blocking(move || prepare_mm(&inner, vision.as_ref(), &r))
                        .await
                        .map_err(|e| anyhow!("encode gambar gagal: {e}"))??;
                    Some(Arc::new(mm))
                };
                sender
                    .send(GenJob { req, mm, tx })
                    .map_err(|_| anyhow!("Worker qwen4exp-cuda tidak aktif"))?;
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
            let multimodal = self.vision.is_some();
            Box::pin(async move {
                let ec = engine_cache_stats(&inner);
                let gpu_list: Vec<String> = inner
                    .gpus
                    .iter()
                    .map(|g| {
                        let last = if g.assignment.end_layer == usize::MAX {
                            "end".to_string()
                        } else {
                            (g.assignment.end_layer - 1).to_string()
                        };
                        format!("gpu{}:{}..{}", g.ordinal, g.assignment.first_layer, last)
                    })
                    .collect();
                BackendHealth {
                    ready: true,
                    kind: "nvme-moe-cuda".to_string(),
                    upstream_url: format!("nvme-direct://{}", inner.model_path),
                    model: inner.model_id.clone(),
                    detail: Some(format!(
                        "arch={}, shards={}, gpus=[{}], experts_cached={}/{}, vram_cache_gb={:.2}, hit={:.1}%, direct_io={}, resident_gb={:.2}, lazy_engram_gb={:.2}, ctx={}, multimodal={}",
                        inner.plan.arch,
                        inner.plan.shard_paths.len(),
                        gpu_list.join(","),
                        ec.cached_experts,
                        ec.capacity_experts,
                        ec.vram_budget_mb / 1024.0,
                        ec.hit_rate_pct,
                        ec.direct_io_enabled,
                        inner.plan.resident_bytes as f64 / 1_073_741_824.0,
                        inner.plan.lazy_table_bytes as f64 / 1_073_741_824.0,
                        inner.hparams.max_ctx,
                        multimodal,
                    )),
                }
            })
        }
    }

    #[cfg(test)]
    mod sampling_tests {
        use super::{
            sample_token, script, select_admission_candidate, AdmissionCandidate, DeferReason,
            Penalties, SamplingDefaults,
        };
        use std::collections::HashMap;

        fn none() -> HashMap<u32, u32> {
            HashMap::new()
        }

        #[test]
        fn script_filter_skips_banned_candidates() {
            let counts = none();
            let scripts = [0u8, script::CJK, 0, 0, 0, 0, 0, 0, 0, 0];
            let pen = Penalties { presence: 0.0, frequency: 0.0, counts: &counts, ban: script::CJK, scripts: &scripts };
            let mut rng = 1u64;
            // token 1 (CJK) is the best candidate: the next one is taken
            assert_eq!(sample_token(&[5.0, 4.0, 1.0], &[1, 7, 3], 0.0, 0.95, 20, &pen, &mut rng), 7);
            // allowed by the request (ban 0): kept
            let pen = Penalties { ban: 0, ..pen };
            assert_eq!(sample_token(&[5.0, 4.0, 1.0], &[1, 7, 3], 0.0, 0.95, 20, &pen, &mut rng), 1);
            // only banned candidates: the best one rather than nothing
            let pen = Penalties { ban: script::CJK, ..pen };
            assert_eq!(sample_token(&[5.0], &[1], 0.0, 0.95, 20, &pen, &mut rng), 1);
        }

        #[test]
        fn greedy_takes_first_candidate_without_penalties() {
            let counts = none();
            let pen = Penalties { presence: 0.0, frequency: 0.0, counts: &counts, ban: 0, scripts: &[] };
            let mut rng = 1u64;
            assert_eq!(sample_token(&[5.0, 5.0, 1.0], &[7, 9, 3], 0.0, 0.95, 20, &pen, &mut rng), 7);
        }

        #[test]
        fn presence_penalty_moves_off_a_repeated_token() {
            let mut counts = none();
            counts.insert(7, 1);
            let pen = Penalties { presence: 1.5, frequency: 0.0, counts: &counts, ban: 0, scripts: &[] };
            let mut rng = 1u64;
            // 5.0 - 1.5 < 4.0: the second candidate wins under greedy
            assert_eq!(sample_token(&[5.0, 4.0, 1.0], &[7, 9, 3], 0.0, 0.95, 20, &pen, &mut rng), 9);
            let pen = Penalties { presence: 0.5, frequency: 0.0, counts: &counts, ban: 0, scripts: &[] };
            assert_eq!(sample_token(&[5.0, 4.0, 1.0], &[7, 9, 3], 0.0, 0.95, 20, &pen, &mut rng), 7);
        }

        #[test]
        fn frequency_penalty_scales_with_count() {
            let mut counts = none();
            counts.insert(7, 3);
            let pen = Penalties { presence: 0.0, frequency: 0.4, counts: &counts, ban: 0, scripts: &[] };
            let mut rng = 1u64;
            // 5.0 - 3*0.4 = 3.8 < 4.0
            assert_eq!(sample_token(&[5.0, 4.0], &[7, 9], 0.0, 1.0, 20, &pen, &mut rng), 9);
        }

        #[test]
        fn top_k_one_is_greedy_at_any_temperature() {
            let counts = none();
            let pen = Penalties { presence: 0.0, frequency: 0.0, counts: &counts, ban: 0, scripts: &[] };
            let mut rng = 12345u64;
            for _ in 0..50 {
                assert_eq!(sample_token(&[1.0, 0.9, 0.8], &[4, 5, 6], 1.0, 1.0, 1, &pen, &mut rng), 4);
            }
        }

        #[test]
        fn defaults_follow_the_mode() {
            let (t, n) = (SamplingDefaults::for_mode(true), SamplingDefaults::for_mode(false));
            assert_eq!((t.temperature, t.top_p, t.top_k), (0.6, 0.95, 20));
            assert_eq!((n.temperature, n.top_p, n.top_k), (0.7, 0.8, 20));
        }

        #[test]
        fn admission_allows_solo_burst_up_to_full_pool() {
            let cands = [AdmissionCandidate { need_pages: 1000, tenant_id: "alice", interactive: true, aged: false }];
            let tenant_used = HashMap::new();
            let (chosen, defers) = select_admission_candidate(&cands, 0, 1024, 0, &tenant_used, false, true, 70, 4);
            assert_eq!(chosen, Some(0));
            assert!(defers.is_empty());
        }

        #[test]
        fn admission_defers_when_kv_pool_tight_and_lets_small_job_pass() {
            let cands = [
                AdmissionCandidate { need_pages: 400, tenant_id: "bob", interactive: true, aged: false },
                AdmissionCandidate { need_pages: 50, tenant_id: "carol", interactive: true, aged: false },
            ];
            let mut tenant_used = HashMap::new();
            tenant_used.insert("alice", 700);
            // Total 1024, active reserved 700 -> avail 324. Bob needs 400 (+4 headroom) -> deferred;
            // Carol needs 50 (+4 headroom) <= 324 -> admitted without head-of-line blocking!
            let (chosen, defers) = select_admission_candidate(&cands, 1, 1024, 700, &tenant_used, false, true, 70, 4);
            assert_eq!(chosen, Some(1));
            assert_eq!(defers, vec![(0, DeferReason::KvCapacity)]);
        }

        #[test]
        fn admission_enforces_per_user_kv_quota_without_blocking_other_users() {
            let cands = [
                AdmissionCandidate { need_pages: 300, tenant_id: "alice", interactive: true, aged: false },
                AdmissionCandidate { need_pages: 100, tenant_id: "bob", interactive: true, aged: false },
            ];
            let mut tenant_used = HashMap::new();
            tenant_used.insert("alice", 500);
            // Total 1000, quota 70% = 700. Alice already uses 500 -> +300 = 800 > 700 (deferred).
            // Pool has 500 avail, so Bob (0 + 100 <= 700) is admitted.
            let (chosen, defers) = select_admission_candidate(&cands, 1, 1000, 500, &tenant_used, false, true, 70, 4);
            assert_eq!(chosen, Some(1));
            assert_eq!(defers, vec![(0, DeferReason::UserQuota)]);
        }

        #[test]
        fn admission_aging_prevents_large_prompt_starvation() {
            let cands = [
                AdmissionCandidate { need_pages: 400, tenant_id: "bob", interactive: true, aged: true },
                AdmissionCandidate { need_pages: 10, tenant_id: "carol", interactive: true, aged: false },
            ];
            let mut tenant_used = HashMap::new();
            tenant_used.insert("alice", 700);
            // Bob has aged waiting for KV space -> Carol cannot jump ahead until active drains.
            let (chosen, defers) = select_admission_candidate(&cands, 1, 1024, 700, &tenant_used, false, true, 70, 4);
            assert_eq!(chosen, None);
            assert_eq!(defers, vec![(0, DeferReason::KvCapacity)]);
        }

        #[test]
        fn admission_prefers_interactive_over_batch() {
            let cands = [
                AdmissionCandidate { need_pages: 20, tenant_id: "batch-user", interactive: false, aged: false },
                AdmissionCandidate { need_pages: 20, tenant_id: "chat-user", interactive: true, aged: false },
            ];
            let tenant_used = HashMap::new();
            let (chosen, _) = select_admission_candidate(&cands, 1, 1024, 100, &tenant_used, false, true, 70, 4);
            assert_eq!(chosen, Some(1));
        }

        #[test]
        fn admission_pauses_while_active_sequence_starving() {
            let cands = [AdmissionCandidate { need_pages: 10, tenant_id: "bob", interactive: true, aged: false }];
            let tenant_used = HashMap::new();
            let (chosen, defers) = select_admission_candidate(&cands, 1, 1024, 500, &tenant_used, true, true, 70, 4);
            assert_eq!(chosen, None);
            assert_eq!(defers, vec![(0, DeferReason::KvCapacity)]);
        }
    }
}

#[cfg(all(feature = "nvme-cuda", feature = "native"))]
pub use imp::Qwen4ExpCudaBackend;
