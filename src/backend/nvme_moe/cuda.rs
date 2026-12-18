//! CUDA compute device for NVMe-MoE expert FFN (Linux / Windows with NVIDIA GPUs).
//!
//! Counterpart of `metal.rs`. Metal wraps the NVMe cache slots zero-copy (unified memory);
//! on a discrete GPU the slots live in device memory instead, and freshly streamed experts
//! are uploaded host→device (`sync_resolved`) right after `NvmeExpertCache::fetch_experts_batch`.
//! Kernels are compiled at runtime with NVRTC (`cuda_kernels.cu`), so no `nvcc` is needed at
//! build time and the PTX is JIT-compiled by the driver for whatever GPU is present.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

use crate::backend::nvme_moe::cache::{NvmeExpertCache, ResolvedExpert, SlotTensorOffsets};
use crate::backend::nvme_moe::gguf::GgmlType;
use crate::backend::nvme_moe::quant::IQ3S_GRID;

const CUDA_SOURCE: &str = include_str!("cuda_kernels.cu");
/// Tensor-core prefill GEMMs (sm_80+), compiled as a separate module. The generic dequantizers
/// (`deq8<QT>`, with their grids generated from ggml-common.h) feed the `mmq_*` / `mmgq_*` GEMMs.
const CUDA_MMA_SOURCE: &str =
    concat!(include_str!("quant_grids.cuh"), include_str!("cuda_quant.cuh"), include_str!("cuda_mma.cu"));
/// Generic matvec / routed-expert matvec / embedding kernels for every GGML weight type.
const CUDA_QUANT_SOURCE: &str =
    concat!(include_str!("quant_grids.cuh"), include_str!("cuda_quant.cuh"), include_str!("cuda_quant.cu"));

/// Kernels of one GGML type in cuda_quant.cu (and, with `mma`, cuda_mma.cu).
struct GenQuant {
    t: GgmlType,
    mv: &'static str,
    mv_b2: &'static str,
    multi: &'static str,
    embed: &'static str,
    embed_rows: &'static str,
    deq: &'static str,
    /// Dense / expert-grouped tensor-core GEMMs (cols % 128 == 0).
    mma: Option<(&'static str, &'static str)>,
}

macro_rules! gen_quant {
    ($t:ident, $n:literal, mma) => {
        GenQuant {
            t: GgmlType::$t,
            mv: concat!("mvq_", $n),
            mv_b2: concat!("mvq_", $n, "_b2"),
            multi: concat!("mvq_", $n, "_multi"),
            embed: concat!("embq_", $n),
            embed_rows: concat!("embq_", $n, "_rows"),
            deq: concat!("deqq_", $n),
            mma: Some((concat!("mmq_", $n, "_tc"), concat!("mmgq_", $n, "_tc"))),
        }
    };
    ($t:ident, $n:literal) => {
        GenQuant {
            t: GgmlType::$t,
            mv: concat!("mvq_", $n),
            mv_b2: concat!("mvq_", $n, "_b2"),
            multi: concat!("mvq_", $n, "_multi"),
            embed: concat!("embq_", $n),
            embed_rows: concat!("embq_", $n, "_rows"),
            deq: concat!("deqq_", $n),
            mma: None,
        }
    };
}

/// Every type in `QT_FOR_EACH` (cuda_quant.cuh); `mma` = also in `QT_FOR_EACH_MMA`.
const GEN_QUANT: &[GenQuant] = &[
    gen_quant!(F32, "f32"),
    gen_quant!(F16, "f16", mma),
    gen_quant!(BF16, "bf16"),
    gen_quant!(Q4_0, "q4_0", mma),
    gen_quant!(Q4_1, "q4_1", mma),
    gen_quant!(Q5_0, "q5_0", mma),
    gen_quant!(Q5_1, "q5_1", mma),
    gen_quant!(Q8_0, "q8_0", mma),
    gen_quant!(MXFP4, "mxfp4", mma),
    gen_quant!(Q2K, "q2_k", mma),
    gen_quant!(Q3K, "q3_k", mma),
    gen_quant!(Q4K, "q4_k", mma),
    gen_quant!(Q5K, "q5_k", mma),
    gen_quant!(Q6K, "q6_k"),
    gen_quant!(IQ2XXS, "iq2_xxs", mma),
    gen_quant!(IQ2XS, "iq2_xs", mma),
    gen_quant!(IQ2S, "iq2_s", mma),
    gen_quant!(IQ3XXS, "iq3_xxs", mma),
    gen_quant!(IQ3S, "iq3_s", mma),
    gen_quant!(IQ1S, "iq1_s", mma),
    gen_quant!(IQ1M, "iq1_m", mma),
    gen_quant!(IQ4NL, "iq4_nl", mma),
    gen_quant!(IQ4XS, "iq4_xs", mma),
];

/// `CMOD_GDN_KEEP=0`: one gdn_recurrent_step launch per decode / verify row again (A/B checks).
/// Shared expert computed inside the few-row routed expert launches (`moe_experts_routed_tail`):
/// Q6_K gate/up/down at byte offsets of the weight buffer at `w`; `mid` gets swiglu(gate, up)
/// (`[n_rows × ff]`) and `down_out` the down projection (`[n_rows × embd]`).
pub struct ShexpFused {
    pub w: u64,
    pub gate_off: u64,
    pub up_off: u64,
    pub down_off: u64,
    pub mid: u64,
    pub down_out: u64,
}

/// `CMOD_SHEXP_FUSE=0`: shared expert in its own launches again (A/B checks).
fn shexp_fuse_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("CMOD_SHEXP_FUSE").is_ok_and(|v| v == "0"))
}

/// `CMOD_DD_GU=0`: separate gate, up and swiglu launches for few-row Q6_K experts.
fn dd_gu_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("CMOD_DD_GU").is_ok_and(|v| v == "0"))
}

fn gdn_keep_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("CMOD_GDN_KEEP").is_ok_and(|v| v == "0"))
}

/// `CMOD_HC_ROWS=0`: one hc_up_mix block row per token again (A/B checks).
fn hc_rows_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("CMOD_HC_ROWS").is_ok_and(|v| v == "0"))
}

/// Types with the tuned v3-layout kernels (dense, batched, segmented, few-row routed experts).
/// `CMOD_Q4K_TUNED=0` / `CMOD_Q5K_TUNED=0` / `CMOD_Q8_0_TUNED=0` disable each type for A/B checks.
fn tuned_kq(t: GgmlType) -> Option<&'static str> {
    static Q4K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static Q5K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static Q8_0: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match t {
        GgmlType::Q6K => Some("q6_k"),
        GgmlType::Q4K if *Q4K.get_or_init(|| std::env::var("CMOD_Q4K_TUNED").map_or(true, |v| v != "0")) => Some("q4_k"),
        GgmlType::Q5K if *Q5K.get_or_init(|| std::env::var("CMOD_Q5K_TUNED").map_or(true, |v| v != "0")) => Some("q5_k"),
        GgmlType::Q8_0 if *Q8_0.get_or_init(|| std::env::var("CMOD_Q8_0_TUNED").map_or(true, |v| v != "0")) => Some("q8_0"),
        _ => None,
    }
}

/// Column alignment required by `tuned_kq(t)`'s tuned decode kernels.
fn tuned_kq_col_align(t: GgmlType) -> u32 {
    if t == GgmlType::Q8_0 { 128 } else { 256 }
}

/// Quant types with fused, deduplicated multi-expert `multi_dd` / `multi_dd_gu` kernels.
fn tuned_moe_dd(t: GgmlType) -> Option<&'static str> {
    if t == GgmlType::IQ4XS {
        Some("iq4_xs")
    } else {
        tuned_kq(t)
    }
}

/// Q4_K matrices whose shape the warp-per-row kernels serve badly: one 256-block per row
/// (half-warp per row, `matvec_q4_k_hw_b*`) or few long rows (block per row, `matvec_q4_k_split_b*`).
/// Returns the kernel prefix and launch config of the `_b{n}` kernels (MVB arguments).
fn q4k_shape(rows: u32, cols: u32) -> Option<(&'static str, LaunchConfig)> {
    if cols == 256 {
        Some(("q4_k_hw", LaunchConfig { grid_dim: (rows.div_ceil(8).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }))
    } else if rows <= Q4K_SPLIT_MAX_ROWS && cols >= Q4K_SPLIT_MIN_COLS {
        Some(("q4_k_split", LaunchConfig { grid_dim: (rows.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }))
    } else {
        None
    }
}
const Q4K_SPLIT_MAX_ROWS: u32 = 1024;
const Q4K_SPLIT_MIN_COLS: u32 = 2048;

fn q8_0_wide_cfg(rows: u32, cols: u32) -> Option<LaunchConfig> {
    if rows <= 512 && cols >= 2048 && cols % 32 == 0 {
        Some(LaunchConfig { grid_dim: (rows.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
    } else {
        None
    }
}

fn gen_quant(t: GgmlType) -> Option<&'static GenQuant> {
    GEN_QUANT.iter().find(|g| g.t == t)
}

/// `CMOD_GENERIC_QUANT=1`: the generic matvec kernels also for the types that have their own
/// (benchmarks / A-B checks). Q6_K and the dense types always keep their tuned kernels.
fn force_generic(t: GgmlType) -> Option<&'static GenQuant> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("CMOD_GENERIC_QUANT").is_ok_and(|v| v == "1"));
    if on && !matches!(t, GgmlType::Q6K | GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        gen_quant(t)
    } else {
        None
    }
}
const MMA_KERNELS: &[&str] = &["mm_q6_k_tc", "mmg_q6_k_tc", "moe_group_pairs", "mm_bf16_tc", "mm_hc_up_mix_bf16",
    "mm_f16_tc", "mm_hc_up_mix_f16",
    "mm_bf16_tc_splitk", "mm_splitk_sum", "quant_q8_32", "quant_q8_32_pair", "swiglu_to_q8_32", "mmq8_q6_k", "mmgq8_q6_k",
    "mmq8_q6_k_128x64", "mmgq8_q6_k_128x32",
    "mmq8_q8_0_128x64", "mmq8_q8_0_128x32", "mmq8_q8_0_64x32", "mmgq8_q8_0_128x32",
    "mmq8_q4_k_128x64", "mmq8_q4_k_128x32", "mmgq8_q4_k_128x32",
    "mmq8_q5_k_128x64", "mmq8_q5_k_128x32", "mmgq8_q5_k_128x32",
    "attn_gqa8_tc_rows_partial", "attn_gqa8_tc_q8_rows_partial",
    "attn_gqa8_tc_rows2_partial", "attn_gqa8_tc_q8_rows2_partial",
    "mvq_dp4a_q6_k_b1", "mvq_dp4a_q6_k_b2", "mvq_dp4a_q6_k_b3", "mvq_dp4a_q6_k_b4",
    "mvq_dp4a_q4_k_b1", "mvq_dp4a_q4_k_b2", "mvq_dp4a_q4_k_b3", "mvq_dp4a_q4_k_b4",
    "mvq_dp4a_q5_k_b1", "mvq_dp4a_q5_k_b2", "mvq_dp4a_q5_k_b3", "mvq_dp4a_q5_k_b4",
    "mvq_dp4a_q8_0_b1", "mvq_dp4a_q8_0_b2", "mvq_dp4a_q8_0_b3", "mvq_dp4a_q8_0_b4",
    "moe_dp4a_q6_k_dd2_gu", "moe_dp4a_q6_k_dd2_gu_sh", "moe_dp4a_q6_k_dd_gu", "moe_dp4a_q6_k_dd_gu_sh",
    "moe_dp4a_q6_k_dd2_dn", "moe_dp4a_q6_k_dd2_dn_sh", "moe_dp4a_q6_k_dd_dn", "moe_dp4a_q6_k_dd_dn_sh",
    "moe_dp4a_q4_k_dd2_gu", "moe_dp4a_q4_k_dd2_gu_sh", "moe_dp4a_q4_k_dd_gu", "moe_dp4a_q4_k_dd_gu_sh",
    "moe_dp4a_q4_k_dd2_dn", "moe_dp4a_q4_k_dd2_dn_sh", "moe_dp4a_q4_k_dd_dn", "moe_dp4a_q4_k_dd_dn_sh",
    "moe_dp4a_q5_k_dd2_gu", "moe_dp4a_q5_k_dd2_gu_sh", "moe_dp4a_q5_k_dd_gu", "moe_dp4a_q5_k_dd_gu_sh",
    "moe_dp4a_q5_k_dd2_dn", "moe_dp4a_q5_k_dd2_dn_sh", "moe_dp4a_q5_k_dd_dn", "moe_dp4a_q5_k_dd_dn_sh",
    "moe_dp4a_q8_0_dd2_gu", "moe_dp4a_q8_0_dd2_gu_sh", "moe_dp4a_q8_0_dd_gu", "moe_dp4a_q8_0_dd_gu_sh",
    "moe_dp4a_q8_0_dd2_dn", "moe_dp4a_q8_0_dd2_dn_sh", "moe_dp4a_q8_0_dd_dn", "moe_dp4a_q8_0_dd_dn_sh"];
/// BF16 matrices with fewer rows (e.g. the MoE router) keep the exact f32 matvec.
/// (Prefill batches only, >= MMA_MIN_TOK tokens.) `CMOD_MMA_MIN_BF16_ROWS` overrides it; the
/// Qwen4 router is F32 and stays exact anyway. Default 1: the small BF16 matrices (hc_*_down /
/// inject, ssm_beta_alpha, indexer k_proj) were ~20% of prefill as row-by-row matvecs.
/// BF16 prefill GEMMs with at most this many rows split K over the grid (`CMOD_SPLITK=0`: off).
const SPLITK_MAX_ROWS: u32 = 256;
fn f32_gemm_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_F32_GEMM").map_or(true, |v| v != "0"))
}
fn splitk_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_SPLITK").map_or(true, |v| v != "0"))
}
/// DP4A int8 decode matvec & MoE kernels for Q6_K/Q4_K/Q5_K/Q8_0 (`CMOD_DP4A=0`: FP32 decode).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dp4aMode {
    Off,
    Force,
    Auto,
}
fn dp4a_mode() -> Dp4aMode {
    static V: std::sync::OnceLock<Dp4aMode> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMOD_DP4A").ok().as_deref().map(str::trim) {
        Some("0") | Some("off") | Some("false") => Dp4aMode::Off,
        Some("1") | Some("on") | Some("true") => Dp4aMode::Force,
        _ => Dp4aMode::Auto,
    })
}
/// Q6_K prefill GEMMs in int8 (`mmq8_q6_k` / `mmgq8_q6_k`; `CMOD_MMQ8=0`: f16 `mm_q6_k_tc`).
/// Loads a PTX module. CUDA_ERROR_INVALID_PTX for PTX that NVRTC just produced means a corrupted
/// entry in the driver's JIT cache (~/.nv/ComputeCache; seen on a machine with faulty RAM): the
/// server (`JIT_CACHE_REEXEC`) then re-runs itself with `CUDA_CACHE_DISABLE=1`; anything else
/// gets an error that says so.
pub(crate) fn load_ptx(ctx: &Arc<CudaContext>, ptx: cudarc::nvrtc::Ptx, what: &str) -> Result<Arc<cudarc::driver::CudaModule>> {
    use cudarc::driver::sys::CUresult;
    let cache_on = std::env::var("CUDA_CACHE_DISABLE").map_or(true, |v| v != "1");
    // CMOD_FAKE_INVALID_PTX=1: act as if the cache were corrupted (tests the recovery path)
    let fake = cache_on && std::env::var("CMOD_FAKE_INVALID_PTX").is_ok_and(|v| v == "1");
    let res = if fake { Err(cudarc::driver::DriverError(CUresult::CUDA_ERROR_INVALID_PTX)) } else { ctx.load_module(ptx) };
    match res {
        Ok(m) => Ok(m),
        Err(e) if e.0 == CUresult::CUDA_ERROR_INVALID_PTX && cache_on => {
            if super::JIT_CACHE_REEXEC.load(std::sync::atomic::Ordering::Relaxed) {
                tracing::error!(
                    "modul {what}: driver menolak PTX (cache JIT ~/.nv/ComputeCache kemungkinan rusak); \
                     menjalankan ulang server dengan CUDA_CACHE_DISABLE=1. Bersihkan cache itu."
                );
                use std::os::unix::process::CommandExt;
                let exe = std::env::current_exe().map_err(|e2| anyhow!("re-exec gagal: {e2}"))?;
                let err = std::process::Command::new(exe)
                    .args(std::env::args_os().skip(1))
                    .env("CUDA_CACHE_DISABLE", "1")
                    .exec();
                bail!("re-exec dengan CUDA_CACHE_DISABLE=1 gagal: {err}");
            }
            bail!("gagal memuat modul {what} CUDA: {e:?}. Cache JIT driver (~/.nv/ComputeCache) kemungkinan \
                   rusak: coba CUDA_CACHE_DISABLE=1, lalu pindahkan file terbaru di cache itu")
        }
        Err(e) => bail!("gagal memuat modul {what} CUDA: {e:?}"),
    }
}
/// Larger-tile int8 MMQ for Q6_K (`128x64` dense, `128x32` grouped; `CMOD_MMQ8_BIG=0`: `64x32`).
fn mmq8_big_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_MMQ8_BIG").map_or(true, |v| v != "0"))
}

/// Compiles NVRTC PTX for `ctx`'s compute capability (e.g. `compute_86` on RTX 3090, `compute_120`
/// on RTX 5080), falling back down the arch ladder if NVRTC is older. `CMOD_NVRTC_ARCH` overrides
/// (`default` keeps NVRTC's built-in default; `compute_80` matches the legacy target).
pub(crate) fn compile_ptx_for_device(
    ctx: &Arc<CudaContext>,
    src: &str,
    min_sm: Option<i32>,
) -> Result<(cudarc::nvrtc::Ptx, &'static str)> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    if let Ok(ov) = std::env::var("CMOD_NVRTC_ARCH") {
        let ov = ov.trim();
        if ov.eq_ignore_ascii_case("default") && min_sm.is_none() {
            let ptx = compile_ptx(src).map_err(|e| anyhow!("{e}"))?;
            return Ok((ptx, "default"));
        }
        if !ov.is_empty() {
            let arch_static: &'static str = Box::leak(ov.to_string().into_boxed_str());
            let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch_static), ..Default::default() };
            let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts).map_err(|e| anyhow!("{e}"))?;
            return Ok((ptx, arch_static));
        }
    }
    let maj = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or(8);
    let min = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or(0);
    let sm = maj * 10 + min;
    const LADDER: &[(i32, &str)] = &[
        (120, "compute_120"),
        (90, "compute_90"),
        (89, "compute_89"),
        (86, "compute_86"),
        (80, "compute_80"),
    ];
    let floor = min_sm.unwrap_or(0);
    let mut last_err = None;
    for &(cap, arch) in LADDER {
        if cap > sm || cap < floor {
            continue;
        }
        let opts = cudarc::nvrtc::CompileOptions { arch: Some(arch), ..Default::default() };
        match cudarc::nvrtc::compile_ptx_with_opts(src, opts) {
            Ok(ptx) => return Ok((ptx, arch)),
            Err(e) => last_err = Some(anyhow!("{e}")),
        }
    }
    if min_sm.is_none() {
        let ptx = compile_ptx(src).map_err(|e| anyhow!("{e}"))?;
        return Ok((ptx, "default"));
    }
    Err(last_err.unwrap_or_else(|| anyhow!("GPU sm_{sm} tidak memenuhi minimum sm_{floor}")))
}

/// Prompt GDN recurrence with several state rows per thread (`CMOD_GDN_ROWS=0`: one warp per
/// row, bit-identical to the per-token step).
fn gdn_rows_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_GDN_ROWS").map_or(true, |v| v != "0"))
}
/// Prompt attention (GQA8, head_dim 256) on tensor cores (`CMOD_ATTN_TC=0`: f32 kernel).
fn attn_tc_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_ATTN_TC").map_or(true, |v| v != "0"))
}
/// Segmented matvec for 2-4 token rows (`CMOD_SEG_ROWS=0`: one batched launch per matrix).
fn seg_rows_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_SEG_ROWS").map_or(true, |v| v != "0"))
}
/// Q6_K matvec of 2-4 tokens with two rows per warp (`CMOD_Q6K_R2=1`: force on, `=0`: force off,
/// default auto: ON on small-L2 GPUs like RTX 3090, OFF on large-L2/Blackwell like RTX 5080 where
/// 1-row/warp `matvec_q6_k_b2` is +7% to +22% faster across every shape including `lm_head`).
fn q6k_r2_mode() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMOD_Q6K_R2").ok().as_deref().map(str::trim) {
        Some("0") | Some("off") | Some("false") => Some(false),
        Some("1") | Some("on") | Some("true") => Some(true),
        _ => None,
    })
}
/// Whether the two-rows-per-warp Q6_K kernels take `nb` tokens at weight offset `off`, x at `xa`
/// with row stride `xs` floats (their aligned path only).
fn q6k_r2_ok(nb: usize, off: u64, xa: u64, xs: u64, l2_bytes: usize) -> bool {
    let en = q6k_r2_mode().unwrap_or(l2_bytes < (24 << 20));
    en && (2..=4).contains(&nb) && off % 2 == 0 && xa % 16 == 0 && xs % 4 == 0
}
/// Prompt indexer scores in 8-row × 64-block tiles (`CMOD_IDX_TILE=0`: one block of 8 keys per row).
fn idx_tile_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_IDX_TILE").map_or(true, |v| v != "0"))
}
/// F16 prompt GEMMs (the MTP block) in the BF16 tensor-core kernel layout (`CMOD_F16_TC=0`: the
/// generic dequantizing kernel, and the f32 hc up-mix).
fn f16_tc_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_F16_TC").map_or(true, |v| v != "0"))
}
fn mmq8_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_MMQ8").map_or(true, |v| v != "0"))
}
fn mma_f16_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_MMA_F16").map_or(true, |v| v != "0"))
}
fn mma_min_bf16_rows() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_MMA_MIN_BF16_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}
/// Dense Q6_K batches of at least this many tokens use the tensor-core GEMM.
const MMA_MIN_TOK: usize = 32;
/// Routed experts of at least this many rows are grouped by expert (tensor-core GEMM per expert).
const MMA_MIN_MOE_ROWS: u32 = 16;
const MMA_TILE_TOK: usize = 32;
const ROWS_PER_BLOCK: u32 = 4;
const ELEM_BLOCK: u32 = 256;
/// Q6_K matrices with few, long rows use the 4-warps-per-row kernel (measured: it wins for
/// 512x2048 and loses for 2048x512, 4096x2048 and the batched expert matrices).
const Q6K_SPLIT_MAX_ROWS: u32 = 1024;
const Q6K_SPLIT_MIN_COLS: u32 = 1024;

/// A device address passed to a kernel: a whole buffer, or a position inside one (`at`).
pub trait DevAddr {
    fn addr(&self) -> u64;
}
impl<T> DevAddr for CudaSlice<T> {
    fn addr(&self) -> u64 {
        use cudarc::driver::DevicePtr;
        let (p, _guard) = self.device_ptr(self.stream());
        p
    }
}
/// Raw device address (from `at`); the buffer it points into must outlive every use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At(pub u64);
impl DevAddr for At {
    fn addr(&self) -> u64 {
        self.0
    }
}
/// A paged KV cache: the pool holds pages of `2^shift` cells laid out
/// `[page][n_head_kv][2^shift][head_dim]`; `table` is the device address of the sequence's page
/// table (`u32` pool page of each logical page `cell >> shift`).
#[derive(Clone, Copy, Debug)]
pub struct KvPages {
    pub table: u64,
    pub shift: u32,
}

/// M-RoPE position of a token: (t, h, w) and the packed section sizes (`sect`, see `mrope_pos` in
/// cuda_kernels.cu; 0 = plain RoPE at `t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopePos {
    pub t: u32,
    pub h: u32,
    pub w: u32,
    pub sect: u32,
}
impl RopePos {
    /// Plain RoPE at `pos`.
    pub fn plain(pos: u32) -> Self {
        Self { t: pos, h: pos, w: pos, sect: 0 }
    }
}

/// Address of element `elems` of `buf`.
pub fn at<T>(buf: &CudaSlice<T>, elems: usize) -> At {
    At(buf.addr() + (elems * std::mem::size_of::<T>()) as u64)
}

/// Argument of the `matvec_*_seg` kernels: rows `[end[i-1], end[i])` of the launch go to `y[i]`.
#[repr(C)]
#[derive(Clone, Copy)]
struct MvSegs {
    y: [u64; 4],
    end: [u32; 4],
}
// SAFETY: plain #[repr(C)] data, laid out like `struct MvSegs` in cuda_kernels.cu.
unsafe impl cudarc::driver::DeviceRepr for MvSegs {}

/// Argument of the `matvec_*_seg_b<N>` kernels: `MvSegs` plus each segment's y row stride.
#[repr(C)]
#[derive(Clone, Copy)]
struct MvSegsB {
    y: [u64; 4],
    end: [u32; 4],
    ys: [u32; 4],
}
// SAFETY: plain #[repr(C)] data, laid out like `struct MvSegsB` in cuda_kernels.cu.
unsafe impl cudarc::driver::DeviceRepr for MvSegsB {}

/// Argument of `gdn_prep_conv_l2_keep`: each row's conv state copy.
#[repr(C)]
#[derive(Clone, Copy)]
struct GdnStateOuts {
    p: [u64; 4],
}
// SAFETY: plain #[repr(C)] data, laid out like `struct GdnStateOuts` in cuda_kernels.cu.
unsafe impl cudarc::driver::DeviceRepr for GdnStateOuts {}

/// One launch for the GDN conv prep of a sequence's decode / verify rows (`CMOD_GDN_PREP_KEEP=0`:
/// one launch per row).
fn gdn_prep_keep_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CMOD_GDN_PREP_KEEP").map_or(true, |v| v != "0"))
}

/// Batched matvec kernels exist for 2..=MAX_MV_BATCH tokens per launch.
pub const MAX_MV_BATCH: usize = 8;

/// Launches an element-wise kernel; args are borrowed only for the duration of the call.
macro_rules! launch_elem {
    ($self:expr, $name:expr, $len:expr, |$b:ident| $body:block) => {{
        let func = $self.func($name)?;
        let mut $b = $self.stream.launch_builder(func);
        $body
        unsafe { $b.launch(Self::elem_cfg($len)) }
            .map(|_| ())
            .map_err(|e| anyhow!("launch {} gagal: {e:?}", $name))?
    }};
}

/// Static info about one visible CUDA GPU (used for multi-GPU placement).
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub ordinal: usize,
    pub name: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub sm_count: i32,
    pub clock_khz: i32,
}

impl GpuInfo {
    /// Rough relative compute speed (SM count x clock) for ordering cards.
    pub fn speed(&self) -> f64 {
        self.sm_count.max(1) as f64 * self.clock_khz.max(1) as f64
    }
}

/// Enumerates all visible CUDA GPUs with free/total VRAM (initialises a context on each).
/// Probes CUDA devices. `wanted = None` probes every visible card and skips (with a warning)
/// any that cannot be opened; `Some(list)` probes only those ordinals and fails if one is
/// missing or broken.
pub fn probe_gpus(wanted: Option<&[usize]>) -> Result<Vec<GpuInfo>> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let n = CudaContext::device_count().map_err(|e| anyhow!("gagal menghitung GPU CUDA: {e:?}"))?.max(0) as usize;
    let probe = |i: usize| -> Result<GpuInfo> {
        let ctx = CudaContext::new(i).map_err(|e| anyhow!("gagal membuka CUDA device {i}: {e:?}"))?;
        let (free, total) = ctx.mem_get_info().map_err(|e| anyhow!("mem_get_info GPU {i}: {e:?}"))?;
        Ok(GpuInfo {
            ordinal: i,
            name: ctx.name().unwrap_or_else(|_| format!("cuda:{i}")),
            free_bytes: free,
            total_bytes: total,
            sm_count: ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(1),
            clock_khz: ctx.attribute(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE).unwrap_or(1),
        })
    };
    match wanted {
        Some(list) => list
            .iter()
            .map(|&i| {
                if i >= n {
                    bail!("GPU {i} tidak ada (terdeteksi {n} GPU)");
                }
                probe(i)
            })
            .collect(),
        None => Ok((0..n)
            .filter_map(|i| match probe(i) {
                Ok(g) => Some(g),
                Err(e) => {
                    tracing::warn!("GPU {i} dilewati: {e:#}");
                    None
                }
            })
            .collect()),
    }
}

/// Launches `$name` with an explicit launch config.
macro_rules! launch_k {
    ($self:expr, $name:expr, $cfg:expr, |$b:ident| $body:block) => {{
        let func = $self.func($name)?;
        let mut $b = $self.stream.launch_builder(func);
        $body
        unsafe { $b.launch($cfg) }
            .map(|_| ())
            .map_err(|e| anyhow!("launch {} gagal: {e:?}", $name))?
    }};
}

/// Logits candidates kept for sampling (the host sampler uses the top 20).
pub const LOGITS_TOPK: usize = 20;
const TOPK_CHUNK: u32 = 4096;
/// Length of the first-pass candidate buffers of `logits_topk` for `n` logits.
pub fn logits_topk_cand_len(n: u32) -> usize {
    n.div_ceil(TOPK_CHUNK) as usize * LOGITS_TOPK
}

const KERNELS: &[&str] = &[
    "hc_up_mix_bf16_r2",
    "hc_up_mix_bf16_r3",
    "hc_up_mix_bf16_r4",
    "hc_up_mix_f16_r2",
    "hc_up_mix_f16_r3",
    "hc_up_mix_f16_r4",
    "hc_up_mix_f32_r2",
    "hc_up_mix_f32_r3",
    "hc_up_mix_f32_r4",
    "hc_up_mix_q8_0",
    "hc_up_mix_q8_0_r2",
    "hc_up_mix_q8_0_r3",
    "hc_up_mix_q8_0_r4",
    "matvec_f32",
    "matvec_f16",
    "matvec_bf16",
    "matvec_q6_k",
    "matvec_q8_0",
    "matvec_f32_wide",
    "matvec_f16_wide",
    "matvec_bf16_wide",
    "matvec_f32_tall",
    "matvec_f16_tall",
    "matvec_bf16_tall",
    "matvec_q6_k_split",
    "matvec_f32_multi",
    "matvec_f16_multi",
    "matvec_bf16_multi",
    "matvec_q6_k_multi",
    "matvec_q6_k_multi_dd",
    "matvec_q6_k_multi_dd2",
    "matvec_q6_k_multi_dd_gu",
    "matvec_q6_k_multi_dd2_gu",
    "matvec_q6_k_multi_dd_gu_sh",
    "matvec_q6_k_multi_dd2_gu_sh",
    "matvec_q6_k_multi_dd_sh",
    "matvec_q6_k_multi_dd2_sh",
    "matvec_q6_k_multi_dd2_r2",
    "matvec_q6_k_multi_dd2_sh_r2",
    "matvec_q8_0_multi",
    "matvec_q4_k",
    "matvec_q4_k_seg",
    "matvec_q4_k_hw_b1",
    "matvec_q4_k_split_b1",
    "matvec_q4_k_hw_b2",
    "matvec_q4_k_split_b2",
    "matvec_q4_k_hw_b3",
    "matvec_q4_k_split_b3",
    "matvec_q4_k_hw_b4",
    "matvec_q4_k_split_b4",
    "matvec_q4_k_hw_b5",
    "matvec_q4_k_split_b5",
    "matvec_q4_k_hw_b6",
    "matvec_q4_k_split_b6",
    "matvec_q4_k_hw_b7",
    "matvec_q4_k_split_b7",
    "matvec_q4_k_hw_b8",
    "matvec_q4_k_split_b8",
    "matvec_q4_k_hw_b16",
    "matvec_q4_k_split_b16",
    "matvec_q4_k_hw_b32",
    "matvec_q4_k_split_b32",
    "matvec_q4_k_b2",
    "matvec_q4_k_b3",
    "matvec_q4_k_b4",
    "matvec_q4_k_b5",
    "matvec_q4_k_b6",
    "matvec_q4_k_b7",
    "matvec_q4_k_b8",
    "matvec_q4_k_b16",
    "matvec_q4_k_b32",
    "matvec_q4_k_seg_b2",
    "matvec_q4_k_seg_b3",
    "matvec_q4_k_seg_b4",
    "matvec_q4_k_multi_dd",
    "matvec_q4_k_multi_dd2",
    "matvec_q4_k_multi_dd_gu",
    "matvec_q4_k_multi_dd2_gu",
    "matvec_q4_k_multi_dd_gu_sh",
    "matvec_q4_k_multi_dd2_gu_sh",
    "matvec_q4_k_multi_dd_sh",
    "matvec_q4_k_multi_dd2_sh",
    "matvec_q5_k",
    "matvec_q5_k_seg",
    "matvec_q5_k_b2",
    "matvec_q5_k_b3",
    "matvec_q5_k_b4",
    "matvec_q5_k_b5",
    "matvec_q5_k_b6",
    "matvec_q5_k_b7",
    "matvec_q5_k_b8",
    "matvec_q5_k_b16",
    "matvec_q5_k_b32",
    "matvec_q5_k_seg_b2",
    "matvec_q5_k_seg_b3",
    "matvec_q5_k_seg_b4",
    "matvec_q5_k_multi_dd",
    "matvec_q5_k_multi_dd2",
    "matvec_q5_k_multi_dd_gu",
    "matvec_q5_k_multi_dd2_gu",
    "matvec_q5_k_multi_dd_gu_sh",
    "matvec_q5_k_multi_dd2_gu_sh",
    "matvec_q5_k_multi_dd_sh",
    "matvec_q5_k_multi_dd2_sh",
    "matvec_q8_0_seg",
    "matvec_q8_0_b2",
    "matvec_q8_0_b3",
    "matvec_q8_0_b4",
    "matvec_q8_0_b5",
    "matvec_q8_0_b6",
    "matvec_q8_0_b7",
    "matvec_q8_0_b8",
    "matvec_q8_0_b16",
    "matvec_q8_0_b32",
    "matvec_q8_0_seg_b2",
    "matvec_q8_0_seg_b3",
    "matvec_q8_0_seg_b4",
    "matvec_q8_0_wide",
    "matvec_q8_0_wide_seg",
    "matvec_q8_0_wide_b2",
    "matvec_q8_0_wide_b3",
    "matvec_q8_0_wide_b4",
    "matvec_q8_0_wide_b5",
    "matvec_q8_0_wide_b6",
    "matvec_q8_0_wide_b7",
    "matvec_q8_0_wide_b8",
    "matvec_q8_0_wide_b16",
    "matvec_q8_0_wide_b32",
    "matvec_q8_0_wide_seg_b2",
    "matvec_q8_0_wide_seg_b3",
    "matvec_q8_0_wide_seg_b4",
    "matvec_q8_0_multi_dd",
    "matvec_q8_0_multi_dd2",
    "matvec_q8_0_multi_dd_gu",
    "matvec_q8_0_multi_dd2_gu",
    "matvec_q8_0_multi_dd_gu_sh",
    "matvec_q8_0_multi_dd2_gu_sh",
    "matvec_q8_0_multi_dd_sh",
    "matvec_q8_0_multi_dd2_sh",
    "matvec_iq4_xs_multi_dd",
    "matvec_iq4_xs_multi_dd2",
    "matvec_iq4_xs_multi_dd_gu",
    "matvec_iq4_xs_multi_dd2_gu",
    "matvec_iq4_xs_multi_dd_gu_sh",
    "matvec_iq4_xs_multi_dd2_gu_sh",
    "matvec_iq4_xs_multi_dd_sh",
    "matvec_iq4_xs_multi_dd2_sh",
    "router_topk_softmax",
    "topk_pass",
    "swiglu_fused_multi",
    "moe_combine",
    "geglu_fused",
    "geglu_separate",
    "swiglu_fused",
    "swiglu_separate",
    "weighted_accum",
    "zero_buf",
    // engine kernels
    "embed_q8_0",
    "embed_q6_k",
    "embed_q8_0_rows",
    "embed_q6_k_rows",
    "hc_init_repeat",
    "rmsnorm_grouped",
    "silu_scale_inplace",
    "hc_mix_reduce",
    "hc_combine_add",
    "depthwise_conv1d_step",
    "depthwise_conv1d_rows",
    "depthwise_conv1d_keep",
    "gdn_l2_norm_heads",
    "gdn_beta_gate_prep",
    "gdn_recurrent_step",
    "gdn_norm_gated_sigmoid",
    "gdn_norm_gated_sigmoid_128",
    "qsa_split_q_gate_norm_rope",
    "head_norm_rope_neox",
    "head_norm_rope_neox_rows",
    "qsa_split_q_gate_norm_rope_rows",
    "kv_store_f16",
    "kv_store_f16_rows",
    "kv_store_q8",
    "kv_store_q8_rows",
    "idx_score_rows",
    "idx_score_rows_t",
    "gdn_prep_conv_l2_rows",
    "gdn_conv_state_rows",
    "idx_topk_rows",
    "idx_pool_rows",
    "idx_ring_rows",
    "attn_gqa8_rows_partial",
    "attn_gqa8_q8_rows_partial",
    "attn_split_combine_rows",
    "idx_push",
    "idx_score",
    "idx_topk",
    "attn_split_partial",
    "attn_split_q8_partial",
    "attn_gqa8_partial",
    "attn_gqa8_q8_partial",
    "gdn_recurrent_multi4",
    "gdn_recurrent_keep4",
    "gdn_recurrent_keep8",
    "gdn_recurrent_multi8",
    "gdn_recurrent_rows128",
    "gdn_recurrent_rows256",
    "attn_split_combine",
    "mul_sigmoid_gate",
    "add_sigmoid_scalar_mul",
    "ple_compute_gated",
    "add_three_inplace",
    "ple_norm_gate_norm",
    "add_three_rmsnorm",
    "geglu_fused_multi",
    "router_topk_softmax_scale",
    "gemma4_rmsnorm_scaled",
    "gemma4_head_norm_rope",
    "gemma4_kv_store_f16",
    "gemma4_gqa_attn_f16_splitk",
    "gemma4_gqa_attn_f16_reduce",
    "gemma4_post_moe",
    "gemma4_add",
    "gemma4_softcap",
    "matvec_q6_k_seg",
    "matvec_f32_wide_seg",
    "matvec_f16_wide_seg",
    "matvec_bf16_wide_seg",
    "matvec_f32_tall_seg",
    "matvec_f16_tall_seg",
    "matvec_bf16_tall_seg",
    "gdn_prep_conv_l2_keep",
    "matvec_q6_k_r2_b2",
    "matvec_q6_k_r2_b3",
    "matvec_q6_k_r2_b4",
    "matvec_q6_k_idx_r2_b1",
    "matvec_q6_k_idx_r2_b2",
    "matvec_q6_k_idx_r2_b3",
    "matvec_q6_k_idx_r2_b4",
    "matvec_q6_k_idx_b1",
    "matvec_q6_k_idx_b2",
    "matvec_q6_k_idx_b3",
    "matvec_q6_k_idx_b4",
    "matvec_q8_0_idx_b1",
    "matvec_q8_0_idx_b2",
    "matvec_q8_0_idx_b3",
    "matvec_q8_0_idx_b4",
    "matvec_q4_k_idx_b1",
    "matvec_q4_k_idx_b2",
    "matvec_q4_k_idx_b3",
    "matvec_q4_k_idx_b4",
    "matvec_q5_k_idx_b1",
    "matvec_q5_k_idx_b2",
    "matvec_q5_k_idx_b3",
    "matvec_q5_k_idx_b4",
    "matvec_q6_k_seg_r2_b2",
    "matvec_q6_k_seg_r2_b3",
    "matvec_q6_k_seg_r2_b4",
    "matvec_q6_k_seg_b2",
    "matvec_q6_k_seg_b3",
    "matvec_q6_k_seg_b4",
    "matvec_f32_wide_seg_b2",
    "matvec_f32_wide_seg_b3",
    "matvec_f32_wide_seg_b4",
    "matvec_f16_wide_seg_b2",
    "matvec_f16_wide_seg_b3",
    "matvec_f16_wide_seg_b4",
    "matvec_bf16_wide_seg_b2",
    "matvec_bf16_wide_seg_b3",
    "matvec_bf16_wide_seg_b4",
    "matvec_f32_tall_seg_b2",
    "matvec_f32_tall_seg_b3",
    "matvec_f32_tall_seg_b4",
    "matvec_f16_tall_seg_b2",
    "matvec_f16_tall_seg_b3",
    "matvec_f16_tall_seg_b4",
    "matvec_bf16_tall_seg_b2",
    "matvec_bf16_tall_seg_b3",
    "matvec_bf16_tall_seg_b4",
    "hc_up_mix_f32",
    "hc_up_mix_f16",
    "hc_up_mix_bf16",
    "hc_combine_rmsnorm",
    "moe_tail_hc",
    "moe_tail_hc_rmsnorm",
    "gdn_prep_conv_l2",
    "mtp_concat_rows",
];

/// Batched matvec entry points (`matvec_<kind>_b<N>`, N = 2..=8, 16, 32).
const BATCH_KERNELS: &[&str] = &[
    "matvec_q6_k_b2",
    "matvec_f32_wide_b2",
    "matvec_f16_wide_b2",
    "matvec_bf16_wide_b2",
    "matvec_f32_tall_b2",
    "matvec_f16_tall_b2",
    "matvec_bf16_tall_b2",
    "matvec_q6_k_b3",
    "matvec_f32_wide_b3",
    "matvec_f16_wide_b3",
    "matvec_bf16_wide_b3",
    "matvec_f32_tall_b3",
    "matvec_f16_tall_b3",
    "matvec_bf16_tall_b3",
    "matvec_q6_k_b4",
    "matvec_f32_wide_b4",
    "matvec_f16_wide_b4",
    "matvec_bf16_wide_b4",
    "matvec_f32_tall_b4",
    "matvec_f16_tall_b4",
    "matvec_bf16_tall_b4",
    "matvec_q6_k_b5",
    "matvec_f32_wide_b5",
    "matvec_f16_wide_b5",
    "matvec_bf16_wide_b5",
    "matvec_f32_tall_b5",
    "matvec_f16_tall_b5",
    "matvec_bf16_tall_b5",
    "matvec_q6_k_b6",
    "matvec_f32_wide_b6",
    "matvec_f16_wide_b6",
    "matvec_bf16_wide_b6",
    "matvec_f32_tall_b6",
    "matvec_f16_tall_b6",
    "matvec_bf16_tall_b6",
    "matvec_q6_k_b7",
    "matvec_f32_wide_b7",
    "matvec_f16_wide_b7",
    "matvec_bf16_wide_b7",
    "matvec_f32_tall_b7",
    "matvec_f16_tall_b7",
    "matvec_bf16_tall_b7",
    "matvec_q6_k_b8",
    "matvec_f32_wide_b8",
    "matvec_f16_wide_b8",
    "matvec_bf16_wide_b8",
    "matvec_f32_tall_b8",
    "matvec_f16_tall_b8",
    "matvec_bf16_tall_b8",
    "matvec_q6_k_b16",
    "matvec_f32_wide_b16",
    "matvec_f16_wide_b16",
    "matvec_bf16_wide_b16",
    "matvec_f32_tall_b16",
    "matvec_f16_tall_b16",
    "matvec_bf16_tall_b16",
    "matvec_q6_k_b32",
    "matvec_f32_wide_b32",
    "mm_f32_simt",
    "mm_f32_simt_64x64",
    "mm_f32_simt_thin",
    "matvec_f16_wide_b32",
    "matvec_bf16_wide_b32",
    "matvec_f32_tall_b32",
    "matvec_f16_tall_b32",
    "matvec_bf16_tall_b32",
];

/// True when two experts' slots hold their tensors at the same offsets, shapes and types (their
/// file offsets differ).
fn same_slot_layout(a: &SlotTensorOffsets, b: &SlotTensorOffsets) -> bool {
    use crate::backend::nvme_moe::gguf::TensorSliceRef;
    let t = |x: &TensorSliceRef, y: &TensorSliceRef| {
        x.rows == y.rows && x.cols == y.cols && x.ggml_type == y.ggml_type && x.byte_len == y.byte_len
    };
    match (a, b) {
        (
            SlotTensorOffsets::FusedGateUp { gate_up_offset: o1, gate_up: g1, down_offset: d1, down: w1 },
            SlotTensorOffsets::FusedGateUp { gate_up_offset: o2, gate_up: g2, down_offset: d2, down: w2 },
        ) => o1 == o2 && d1 == d2 && t(g1, g2) && t(w1, w2),
        (
            SlotTensorOffsets::SplitGateUp { gate_offset: a1, gate: g1, up_offset: b1, up: u1, down_offset: c1, down: d1 },
            SlotTensorOffsets::SplitGateUp { gate_offset: a2, gate: g2, up_offset: b2, up: u2, down_offset: c2, down: d2 },
        ) => a1 == a2 && b1 == b2 && c1 == c2 && t(g1, g2) && t(u1, u2) && t(d1, d2),
        _ => false,
    }
}

/// GPU-side routing for one pipeline stage whose experts are all resident in VRAM: the device
/// address of every (layer, expert) slot, the per-layer slot layout, and scratch for the `k`
/// selected experts. Built once after preloading; valid while the slots are never reused.
pub struct RoutedExperts {
    n_expert: u32,
    k: u32,
    max_ff: u32,
    /// Tokens per launch the selection/scratch buffers hold.
    max_rows: u32,
    /// `[n_layer * n_expert]` device addresses (0 = not resident).
    table: CudaSlice<u64>,
    /// Slot layout per global layer (identical for every expert of a layer).
    offsets: Vec<Option<SlotTensorOffsets>>,
    sel_idx: CudaSlice<u32>,
    sel_w: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    down: CudaSlice<f32>,
    /// Pair ids sorted by expert and the per-expert tiles (expert, start, count, 0) for the
    /// grouped tensor-core path.
    perm: CudaSlice<u32>,
    tiles: CudaSlice<u32>,
    max_tiles: u32,
    /// Per-layer packed VRAM buffers owned by this routing table (used for mixed-quant MoE models
    /// where fixed max-slot sizing would waste gigabytes of VRAM on padding).
    _packed_bufs: Vec<CudaSlice<u8>>,
}

impl RoutedExperts {
    pub fn has_layer(&self, layer: usize) -> bool {
        self.offsets.get(layer).is_some_and(|o| o.is_some())
    }
    pub fn sel_idx(&self) -> &CudaSlice<u32> {
        &self.sel_idx
    }
    pub fn sel_w(&self) -> &CudaSlice<f32> {
        &self.sel_w
    }

    pub fn attach_packed_bufs(&mut self, bufs: Vec<CudaSlice<u8>>) {
        self._packed_bufs = bufs;
    }
}

struct DeviceState {
    slots: Vec<CudaSlice<u8>>,
    x_buf: CudaSlice<f32>,
    gate_up_buf: CudaSlice<f32>,
    hidden_buf: CudaSlice<f32>,
    expert_out_buf: CudaSlice<f32>,
    layer_out_buf: CudaSlice<f32>,
    /// Which expert each device slot currently mirrors, so unchanged slots are never re-uploaded.
    resident: Vec<Option<(u16, u16)>>,
    /// Host cache slot addresses registered via `cuMemHostRegister` for async DMA in hybrid mode.
    pinned_host_slots: Vec<usize>,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        for ptr in self.pinned_host_slots.drain(..) {
            unsafe {
                let _ = cudarc::driver::sys::cuMemHostUnregister(ptr as *mut std::ffi::c_void);
            }
        }
    }
}

/// Page-locked (portable) host memory for asynchronous copies (between GPUs, and results the
/// host reads after waiting on an event instead of a whole-stream sync).
pub struct PinnedBuf<T> {
    ptr: *mut T,
    len: usize,
}

pub type PinnedF32 = PinnedBuf<f32>;

// SAFETY: plain host memory; the engine serialises access (one worker thread, and a region is
// only touched once the copies queued on it have completed).
unsafe impl<T> Send for PinnedBuf<T> {}
unsafe impl<T> Sync for PinnedBuf<T> {}

impl<T> PinnedBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Caller must ensure no queued copy into this buffer is still pending.
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// Caller must ensure no queued copy from or into this buffer is still pending.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    /// Writes `src` into `[off..off+src.len()]`; caller must ensure that region has no pending copy.
    pub unsafe fn write_region(&self, off: usize, src: &[T])
    where
        T: Copy,
    {
        debug_assert!(off + src.len() <= self.len);
        std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(off), src.len());
    }
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        unsafe {
            let _ = cudarc::driver::result::free_host(self.ptr as *mut std::ffi::c_void);
        }
    }
}

pub struct CudaMoeDevice {
    stream: Arc<CudaStream>,
    name: String,
    funcs: HashMap<&'static str, CudaFunction>,
    /// The tensor-core module loaded (sm_80+, not disabled by CMOD_MMA=0).
    has_mma: bool,
    /// L2 cache size in bytes (used for auto DP4A vs FP32 dispatch: small-L2 GPUs like RTX 3090
    /// benefit from lower-register DP4A on Q4_K/Q5_K/Q6_K MoE & Q4_K/Q5_K dense).
    l2_bytes: usize,
    /// CMOD_ATTN_PER_HEAD=1: keep the per-head attention kernel (no GQA grouping).
    attn_per_head: bool,
    iq3s_grid: CudaSlice<u32>,
    state: Mutex<DeviceState>,
    slot_bytes: usize,
    max_embd: usize,
    max_ff: usize,
    /// Scratch for split-sequence attention partials (stream-ordered reuse is safe).
    attn_partial: Mutex<Option<CudaSlice<f32>>>,
    /// Activations quantized for the int8 GEMMs (`quant_q8_rows`): int8 values (as u32 words)
    /// and one f32 scale per 32.
    q8_scratch: Mutex<Option<(CudaSlice<u32>, CudaSlice<f32>)>>,
    /// Scratch for split-K GEMM partials (`launch_matvec_rows`, small BF16 matrices).
    splitk_part: Mutex<Option<CudaSlice<f32>>>,
    /// Scratch for the indexer scores of a batch of prompt rows (`idx_select_rows`).
    idx_rows_scores: Mutex<Option<CudaSlice<f32>>>,
    /// Instantiated CUDA graphs by caller key (see `capture_end_launch`).
    graphs: Mutex<HashMap<u64, GraphExec>>,
    /// Device-side 1-word `pos0` buffer + 16-slot pinned staging ring for zero-capture QSA CUDA graphs.
    d_pos_dev: CudaSlice<u32>,
    d_pos_pin: PinnedBuf<u32>,
    d_pos_ring: std::sync::atomic::AtomicUsize,
    d_pos_override: std::sync::atomic::AtomicU64,
    attn_split_override: std::sync::atomic::AtomicU32,
    idx_nvis_override: std::sync::atomic::AtomicU32,
}

/// An instantiated CUDA graph, destroyed on drop.
struct GraphExec(cudarc::driver::sys::CUgraphExec);
// SAFETY: a CUgraphExec is a handle; every use goes through the device's `graphs` mutex.
unsafe impl Send for GraphExec {}
impl Drop for GraphExec {
    fn drop(&mut self) {
        // SAFETY: the handle came from cuGraphInstantiateWithFlags and is destroyed once.
        unsafe {
            cudarc::driver::sys::cuGraphExecDestroy(self.0);
        }
    }
}

impl Drop for CudaMoeDevice {
    fn drop(&mut self) {
        // The graph execs must go while the context is alive and current (the stream, dropped
        // before the `graphs` field, may release the context).
        let _ = self.stream.context().bind_to_thread();
        let _ = self.stream.synchronize();
        self.graphs.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn cu_check(r: cudarc::driver::sys::CUresult, what: &str) -> Result<()> {
    if r == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        bail!("{what} gagal: {r:?}")
    }
}

impl CudaMoeDevice {
    /// `slot_count`/`slot_bytes` must match the host `NvmeExpertCache` (see `from_cache`).
    pub fn new(
        ordinal: usize,
        slot_count: usize,
        slot_bytes: usize,
        max_embd: usize,
        max_ff: usize,
    ) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| anyhow!("gagal membuka CUDA device {ordinal}: {e:?}"))?;
        let name = ctx.name().unwrap_or_else(|_| format!("cuda:{ordinal}"));
        // Our own stream, not the legacy NULL stream: only a real stream can be captured into a
        // CUDA graph (capture_begin).
        // SAFETY: this device queues all of its work on this one stream and orders work across
        // devices with explicit events, so cudarc's per-buffer event tracking (which a second
        // stream would switch on, and whose events cannot be captured) is not needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(|e| anyhow!("gagal membuat CUDA stream: {e:?}"))?;

        let (ptx, k_arch) = compile_ptx_for_device(&ctx, CUDA_SOURCE, None)
            .map_err(|e| anyhow!("NVRTC gagal compile kernel: {e}"))?;
        let module = load_ptx(&ctx, ptx, "kernel")?;
        let mut funcs = HashMap::new();
        for &k in KERNELS.iter().chain(BATCH_KERNELS) {
            let f = module
                .load_function(k)
                .map_err(|e| anyhow!("kernel '{k}' tidak ditemukan: {e:?}"))?;
            funcs.insert(k, f);
        }
        let (qptx, _q_arch) = compile_ptx_for_device(&ctx, CUDA_QUANT_SOURCE, None)
            .map_err(|e| anyhow!("NVRTC gagal compile kernel kuantisasi: {e}"))?;
        let qmodule = load_ptx(&ctx, qptx, "kuantisasi")?;
        for g in GEN_QUANT {
            for k in [g.mv, g.mv_b2, g.multi, g.embed, g.embed_rows, g.deq] {
                let f = qmodule
                    .load_function(k)
                    .map_err(|e| anyhow!("kernel '{k}' tidak ditemukan: {e:?}"))?;
                funcs.insert(k, f);
            }
        }
        let mma_off = std::env::var("CMOD_MMA").is_ok_and(|v| v == "0");
        let has_mma = !mma_off && {
            // a GPU without tensor cores fails to compile / load: run without them; a corrupted
            // JIT cache entry must not (load_ptx re-runs the server or fails)
            match compile_ptx_for_device(&ctx, CUDA_MMA_SOURCE, Some(80))
                .and_then(|(ptx, m_arch)| {
                    tracing::info!(gpu = ordinal, name = %name, arch = k_arch, mma_arch = m_arch, "NVRTC modul CUDA dimuat");
                    load_ptx(&ctx, ptx, "tensor-core")
                })
            {
                Ok(m) => {
                    let mut ok = true;
                    let gen = GEN_QUANT.iter().filter_map(|g| g.mma).flat_map(|(a, b)| [a, b]);
                    for k in MMA_KERNELS.iter().copied().chain(gen) {
                        match m.load_function(k) {
                            Ok(f) => {
                                funcs.insert(k, f);
                            }
                            Err(_) => ok = false,
                        }
                    }
                    ok
                }
                Err(e) if format!("{e}").contains("ComputeCache") => return Err(e),
                Err(e) => {
                    tracing::info!("kernel tensor-core tidak aktif di GPU {ordinal}: {e}");
                    false
                }
            }
        };

        let iq3s_grid = stream
            .clone_htod(&IQ3S_GRID[..])
            .map_err(|e| anyhow!("upload IQ3S grid gagal: {e:?}"))?;

        let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
            stream
                .alloc_zeros::<f32>(n.max(1))
                .map_err(|e| anyhow!("alokasi scratch GPU gagal: {e:?}"))
        };
        let mut slots = Vec::with_capacity(slot_count);
        for i in 0..slot_count {
            slots.push(
                stream
                    .alloc_zeros::<u8>(slot_bytes)
                    .map_err(|e| anyhow!("alokasi VRAM slot {i}/{slot_count} ({slot_bytes} B) gagal: {e:?}"))?,
            );
        }
        let state = DeviceState {
            slots,
            x_buf: alloc_f32(max_embd)?,
            gate_up_buf: alloc_f32(max_ff * 2)?,
            hidden_buf: alloc_f32(max_ff)?,
            expert_out_buf: alloc_f32(max_embd)?,
            layer_out_buf: alloc_f32(max_embd)?,
            resident: vec![None; slot_count],
            pinned_host_slots: Vec::new(),
        };
        let l2_bytes = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(0)
            .max(0) as usize;
        let d_pos_dev = stream
            .alloc_zeros::<u32>(1)
            .map_err(|e| anyhow!("alokasi d_pos_dev gagal: {e:?}"))?;
        let d_pos_pin = {
            let bytes = 16 * std::mem::size_of::<u32>();
            let ptr = unsafe {
                cudarc::driver::result::malloc_host(bytes, cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE)
            }
            .map_err(|e| anyhow!("alokasi d_pos_pin gagal: {e:?}"))? as *mut u32;
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, bytes) };
            PinnedBuf { ptr, len: 16 }
        };
        Ok(Self {
            stream,
            name,
            funcs,
            has_mma,
            l2_bytes,
            attn_per_head: std::env::var("CMOD_ATTN_PER_HEAD").is_ok_and(|v| v == "1"),
            iq3s_grid,
            state: Mutex::new(state),
            slot_bytes,
            max_embd,
            max_ff,
            attn_partial: Mutex::new(None),
            idx_rows_scores: Mutex::new(None),
            splitk_part: Mutex::new(None),
            q8_scratch: Mutex::new(None),
            graphs: Mutex::new(HashMap::new()),
            d_pos_dev,
            d_pos_pin,
            d_pos_ring: std::sync::atomic::AtomicUsize::new(0),
            d_pos_override: std::sync::atomic::AtomicU64::new(0),
            attn_split_override: std::sync::atomic::AtomicU32::new(0),
            idx_nvis_override: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// Builds a device whose slot pool mirrors `cache` (same slot count and slot size).
    pub fn from_cache(
        ordinal: usize,
        cache: &NvmeExpertCache,
        max_embd: usize,
        max_ff: usize,
    ) -> Result<Self> {
        Self::new(ordinal, cache.capacity(), cache.slot_bytes(), max_embd, max_ff)
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub fn slot_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).slots.len()
    }

    /// Bytes of a slot that actually hold expert tensors (the tail up to `slot_bytes` is padding).
    fn used_bytes(offsets: &SlotTensorOffsets) -> usize {
        match *offsets {
            SlotTensorOffsets::FusedGateUp { down_offset, down, .. } => down_offset + down.byte_len as usize,
            SlotTensorOffsets::SplitGateUp { down_offset, down, .. } => down_offset + down.byte_len as usize,
        }
    }

    /// Uploads every expert in `resolved` whose device slot is stale (cache miss or evicted/reused slot).
    /// Returns the number of bytes copied host→device.
    /// Pins `cache`'s host LRU slot buffers via `cuMemHostRegister` (`PORTABLE`) so `sync_resolved`
    /// can issue full-speed async PCIe DMA (~24 GB/s) instead of synchronous pageable copies (~8-10 GB/s).
    /// Returns the number of slots successfully pinned.
    pub fn pin_cache_slots(&self, cache: &NvmeExpertCache) -> usize {
        if self.bind().is_err() {
            return 0;
        }
        let regions = cache.slot_raw_regions();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.pinned_host_slots.is_empty() {
            return st.pinned_host_slots.len();
        }
        let flags = cudarc::driver::sys::CU_MEMHOSTREGISTER_PORTABLE;
        for (ptr, len) in regions {
            if ptr.is_null() || len == 0 {
                continue;
            }
            let rc = unsafe { cudarc::driver::sys::cuMemHostRegister_v2(ptr as *mut std::ffi::c_void, len, flags) };
            if rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                st.pinned_host_slots.push(ptr as usize);
            } else {
                // Stop registering if OS RLIMIT_MEMLOCK or driver rejects further pinning.
                break;
            }
        }
        st.pinned_host_slots.len()
    }

    pub fn sync_resolved(&self, cache: &NvmeExpertCache, resolved: &[ResolvedExpert]) -> Result<u64> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let use_async = !st.pinned_host_slots.is_empty();
        if use_async {
            self.bind()?;
        }
        let mut copied = 0u64;
        for r in resolved {
            let tag = Some((r.key.layer, r.key.expert));
            let slot = st
                .slots
                .get(r.slot_idx)
                .ok_or_else(|| anyhow!("slot {} di luar jangkauan VRAM pool", r.slot_idx))?;
            let _ = slot;
            if r.was_hit && st.resident[r.slot_idx] == tag {
                continue;
            }
            let n = Self::used_bytes(&r.offsets);
            let stream = self.stream.clone();
            let DeviceState { slots, resident, .. } = &mut *st;
            cache.with_slot_bytes(r.slot_idx, |buf, _| -> Result<()> {
                if use_async {
                    let dst_addr = slots[r.slot_idx].addr();
                    unsafe { cudarc::driver::result::memcpy_htod_async(dst_addr, &buf[..n], stream.cu_stream()) }
                        .map_err(|e| anyhow!("H2D async slot {} gagal: {e:?}", r.slot_idx))
                } else {
                    let mut dst = slots[r.slot_idx].slice_mut(0..n);
                    stream
                        .memcpy_htod(&buf[..n], &mut dst)
                        .map_err(|e| anyhow!("H2D slot {} gagal: {e:?}", r.slot_idx))
                }
            })?;
            resident[r.slot_idx] = tag;
            copied += n as u64;
        }
        Ok(copied)
    }

    /// True if `matvec` has a CUDA kernel for this quantisation type.
    pub fn supports_matvec(t: GgmlType) -> bool {
        Self::matvec_kernel(t).is_ok()
    }

    /// Vectorised kernel for a dense (F32/F16/BF16) matrix when its rows are 16-byte aligned:
    /// a block per row for long rows, a warp per row otherwise. `None` = use the scalar kernel.
    fn dense_vec_kernel(t: GgmlType, rows: u32, cols: u32, off: usize) -> Option<(&'static str, LaunchConfig)> {
        let es = match t {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::BF16 => 2,
            _ => return None,
        };
        if cols % 8 != 0 || off % 16 != 0 || (cols as usize * es) % 16 != 0 {
            return None;
        }
        let wide = cols >= 2048 && rows <= 4096;
        let name = match (t, wide) {
            (GgmlType::F32, true) => "matvec_f32_wide",
            (GgmlType::F16, true) => "matvec_f16_wide",
            (GgmlType::BF16, true) => "matvec_bf16_wide",
            (GgmlType::F32, false) => "matvec_f32_tall",
            (GgmlType::F16, false) => "matvec_f16_tall",
            _ => "matvec_bf16_tall",
        };
        let grid = if wide { rows } else { rows.div_ceil(8) };
        Some((name, LaunchConfig { grid_dim: (grid.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }))
    }

    fn matvec_multi_kernel(t: GgmlType) -> Result<&'static str> {
        if let Some(g) = force_generic(t) {
            return Ok(g.multi);
        }
        Ok(match t {
            GgmlType::F32 => "matvec_f32_multi",
            GgmlType::F16 => "matvec_f16_multi",
            GgmlType::BF16 => "matvec_bf16_multi",
            GgmlType::Q6K => "matvec_q6_k_multi",
            GgmlType::Q8_0 => "matvec_q8_0_multi",
            other => match gen_quant(other) {
                Some(g) => g.multi,
                None => bail!("CUDA matvec multi-expert belum mendukung tipe {other:?}"),
            },
        })
    }

    /// Builds GPU routing from `entries` = (global layer, expert, slot index, slot layout) of
    /// experts already uploaded to their device slots (see `sync_resolved`).
    pub fn build_routed(
        &self,
        n_layer: usize,
        n_expert: usize,
        k: usize,
        max_rows: usize,
        entries: &[(usize, usize, usize, SlotTensorOffsets)],
    ) -> Result<RoutedExperts> {
        self.build_routed_with(n_layer, n_expert, k, max_rows, entries, &[])
    }

    /// `build_routed` plus experts outside the slot pool: `raw` = (global layer, expert, device
    /// address of the expert's base on this GPU, layout from that base). The memory behind each
    /// address must outlive the returned table.
    pub fn build_routed_with(
        &self,
        n_layer: usize,
        n_expert: usize,
        k: usize,
        max_rows: usize,
        entries: &[(usize, usize, usize, SlotTensorOffsets)],
        raw: &[(usize, usize, u64, SlotTensorOffsets)],
    ) -> Result<RoutedExperts> {
        use cudarc::driver::DevicePtr;
        if n_expert == 0 || n_expert > 1024 || k == 0 || k > 32 || k > n_expert {
            bail!("routing GPU butuh n_expert <= 1024 dan 0 < k <= 32 (dapat {n_expert}, {k})");
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut table = vec![0u64; n_layer * n_expert];
        let mut offsets: Vec<Option<SlotTensorOffsets>> = vec![None; n_layer];
        let mut max_ff = 0u32;
        for &(layer, expert, slot_idx, off) in entries {
            if layer >= n_layer || expert >= n_expert {
                bail!("expert ({layer}, {expert}) di luar jangkauan");
            }
            if st.resident.get(slot_idx).copied().flatten() != Some((layer as u16, expert as u16)) {
                bail!("slot {slot_idx} tidak memuat expert ({layer}, {expert})");
            }
            match &offsets[layer] {
                None => offsets[layer] = Some(off),
                Some(prev) if same_slot_layout(prev, &off) => {}
                Some(_) => bail!("layout slot expert layer {layer} tidak seragam"),
            }
            let ff = match off {
                SlotTensorOffsets::FusedGateUp { gate_up, .. } => gate_up.rows / 2,
                SlotTensorOffsets::SplitGateUp { gate, .. } => gate.rows,
            };
            max_ff = max_ff.max(ff);
            let (ptr, _guard) = st.slots[slot_idx].device_ptr(&self.stream);
            table[layer * n_expert + expert] = ptr;
        }
        drop(st);
        for &(layer, expert, ptr, off) in raw {
            if layer >= n_layer || expert >= n_expert || ptr == 0 {
                bail!("expert ({layer}, {expert}) di luar jangkauan");
            }
            match &offsets[layer] {
                None => offsets[layer] = Some(off),
                Some(prev) if same_slot_layout(prev, &off) => {}
                Some(_) => bail!("layout slot expert layer {layer} tidak seragam"),
            }
            let ff = match off {
                SlotTensorOffsets::FusedGateUp { gate_up, .. } => gate_up.rows / 2,
                SlotTensorOffsets::SplitGateUp { gate, .. } => gate.rows,
            };
            max_ff = max_ff.max(ff);
            table[layer * n_expert + expert] = ptr;
        }
        let max_rows = max_rows.max(1);
        let rk = max_rows * k;
        let k_ff = rk * max_ff as usize;
        let max_tiles = rk.div_ceil(MMA_TILE_TOK) + n_expert.min(rk);
        Ok(RoutedExperts {
            perm: self.alloc_u32(rk)?,
            tiles: self.alloc_u32(4 * max_tiles)?,
            max_tiles: max_tiles as u32,
            n_expert: n_expert as u32,
            k: k as u32,
            max_ff,
            max_rows: max_rows as u32,
            table: self.htod_new(&table)?,
            offsets,
            sel_idx: self.alloc_u32(rk)?,
            sel_w: self.alloc_f32(rk)?,
            gate: self.alloc_f32(2 * k_ff)?,
            up: self.alloc_f32(k_ff)?,
            hidden: self.alloc_f32(k_ff)?,
            down: self.alloc_f32(rk * self.max_embd.max(1))?,
            _packed_bufs: Vec::new(),
        })
    }

    /// Test hook: writes `data` into device slot `slot_idx` and tags it as holding (layer, expert).
    #[cfg(test)]
    pub fn write_slot_for_test(&self, slot_idx: usize, data: &[u8], layer: u16, expert: u16) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let DeviceState { slots, resident, .. } = &mut *st;
        let mut dst = slots[slot_idx].slice_mut(0..data.len());
        self.stream.memcpy_htod(data, &mut dst).map_err(|e| anyhow!("H2D slot gagal: {e:?}"))?;
        resident[slot_idx] = Some((layer, expert));
        Ok(())
    }

    /// Test hook: the experts and weights `router_topk` picked (`max_rows × k`, row-major).
    #[cfg(test)]
    pub fn routed_selection(&self, r: &RoutedExperts) -> Result<(Vec<u32>, Vec<f32>)> {
        let k = (r.k * r.max_rows) as usize;
        let mut idx = vec![0u32; k];
        let mut w = vec![0f32; k];
        self.stream.memcpy_dtoh(&r.sel_idx.slice(0..k), &mut idx).map_err(|e| anyhow!("{e:?}"))?;
        self.stream.memcpy_dtoh(&r.sel_w.slice(0..k), &mut w).map_err(|e| anyhow!("{e:?}"))?;
        self.stream.synchronize().context("sync")?;
        Ok((idx, w))
    }

    fn htod_new(&self, data: &[u64]) -> Result<CudaSlice<u64>> {
        self.stream.clone_htod(data).map_err(|e| anyhow!("upload tabel expert gagal: {e:?}"))
    }

    /// Whether `t` has an int8 MMQ kernel for `(cols, off)`: returns `(quant_name, needs_xsum)`.
    fn mmq8_kind(t: GgmlType, cols: u32, off: usize) -> Option<(&'static str, bool)> {
        if !mmq8_on() || off % 2 != 0 {
            return None;
        }
        match t {
            GgmlType::Q6K if cols % 256 == 0 => Some(("q6_k", false)),
            GgmlType::Q8_0 if cols % 32 == 0 => Some(("q8_0", false)),
            GgmlType::Q4K if cols % 256 == 0 => Some(("q4_k", true)),
            GgmlType::Q5K if cols % 256 == 0 => Some(("q5_k", true)),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mmq8_dense(
        &self,
        w: &CudaSlice<u8>,
        off: usize,
        t: GgmlType,
        rows: u32,
        cols: u32,
        qa: u64,
        da: u64,
        sa: u64,
        ya: u64,
        y_stride: usize,
        nt: u32,
    ) -> Result<()> {
        let (qname, needs_sum) = Self::mmq8_kind(t, cols, off)
            .ok_or_else(|| anyhow!("mmq8 dense tidak didukung untuk {t:?}"))?;
        let (ys, offu) = (y_stride as u64, off as u64);
        let big = mmq8_big_on() && rows >= 128 && nt >= 48;
        let (kname, bm, bn) = match (qname, big) {
            ("q6_k", true) => ("mmq8_q6_k_128x64", 128u32, 64u32),
            ("q6_k", false) => ("mmq8_q6_k", 64u32, MMA_TILE_TOK as u32),
            ("q8_0", _) if rows <= 512 && nt >= 64 => ("mmq8_q8_0_64x32", 64u32, 32u32),
            ("q8_0", true) => ("mmq8_q8_0_128x64", 128u32, 64u32),
            ("q8_0", false) => ("mmq8_q8_0_128x32", 128u32, 32u32),
            ("q4_k", true) => ("mmq8_q4_k_128x64", 128u32, 64u32),
            ("q4_k", false) => ("mmq8_q4_k_128x32", 128u32, 32u32),
            ("q5_k", true) => ("mmq8_q5_k_128x64", 128u32, 64u32),
            ("q5_k", false) => ("mmq8_q5_k_128x32", 128u32, 32u32),
            _ => unreachable!(),
        };
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(bm), nt.div_ceil(bn), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if needs_sum {
            launch_k!(self, kname, cfg, |b| {
                b.arg(w).arg(&qa).arg(&da).arg(&sa).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
            });
        } else {
            launch_k!(self, kname, cfg, |b| {
                b.arg(w).arg(&qa).arg(&da).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
            });
        }
        Ok(())
    }

    /// One matvec per (row, expert) pair j < n_rows*k: weights at `table[base + sel[j]]`,
    /// x advances by `x_stride` every `x_group` pairs, y by `y_stride` per pair.
    /// When `pre_q8` is given, reuses already-quantized `(qa, da, sa)` activations.
    #[allow(clippy::too_many_arguments)]
    fn launch_matvec_multi(
        &self,
        r: &RoutedExperts,
        table_base: u32,
        off: usize,
        t: GgmlType,
        rows: u32,
        cols: u32,
        x: &impl DevAddr,
        x_stride: u64,
        x_group: u32,
        y: &impl DevAddr,
        y_stride: u64,
        n_rows: u32,
        grouped: bool,
        pre_q8: Option<(u64, u64, u64)>,
    ) -> Result<()> {
        let mmg = match t {
            GgmlType::Q6K if cols % 256 == 0 => Some("mmg_q6_k_tc"),
            _ if cols % 128 == 0 => gen_quant(t).and_then(|g| g.mma).map(|m| m.1),
            _ => None,
        };
        // Not below MMA_MIN_TOK rows: decode-sized steps are captured as CUDA graphs, and the q8
        // scratch may be (re)allocated here.
        if let Some((qname, needs_sum)) = Self::mmq8_kind(t, cols, off)
            .filter(|_| grouped && x_group > 0 && n_rows as usize >= MMA_MIN_TOK)
        {
            let (qa, da, sa) = match pre_q8 {
                Some(q) if !needs_sum || q.2 != 0 => q,
                _ => {
                    let nx = (n_rows * r.k).div_ceil(x_group);
                    self.quant_q8_rows(x.addr(), x_stride, nx, cols, needs_sum)?
                }
            };
            let (kname, bm) = match qname {
                "q6_k" if mmq8_big_on() && rows >= 128 => ("mmgq8_q6_k_128x32", 128u32),
                "q6_k" => ("mmgq8_q6_k", 64u32),
                "q8_0" => ("mmgq8_q8_0_128x32", 128u32),
                "q4_k" => ("mmgq8_q4_k_128x32", 128u32),
                "q5_k" => ("mmgq8_q5_k_128x32", 128u32),
                _ => unreachable!(),
            };
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(bm), r.max_tiles, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (offu, ya) = (off as u64, y.addr());
            if needs_sum {
                launch_k!(self, kname, cfg, |b| {
                    b.arg(&r.table).arg(&table_base).arg(&r.tiles).arg(&r.perm).arg(&qa).arg(&da).arg(&sa).arg(&x_group)
                        .arg(&ya).arg(&y_stride).arg(&rows).arg(&cols).arg(&offu);
                });
            } else {
                launch_k!(self, kname, cfg, |b| {
                    b.arg(&r.table).arg(&table_base).arg(&r.tiles).arg(&r.perm).arg(&qa).arg(&da).arg(&x_group)
                        .arg(&ya).arg(&y_stride).arg(&rows).arg(&cols).arg(&offu);
                });
            }
            return Ok(());
        }
        if let Some(kname) = mmg.filter(|_| grouped && x.addr() % 16 == 0 && x_stride % 4 == 0) {
            let f = self.func(kname)?;
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(64), r.max_tiles, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let off = off as u64;
            let (xa, ya) = (x.addr(), y.addr());
            let mut b = self.stream.launch_builder(f);
            b.arg(&r.table).arg(&table_base).arg(&r.tiles).arg(&r.perm).arg(&xa).arg(&x_stride).arg(&x_group)
                .arg(&ya).arg(&y_stride).arg(&rows).arg(&cols).arg(&off);
            return unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {kname} gagal: {e:?}"));
        }
        // A few rows (MTP verify, small batches) share many experts: read each one once.
        let kq_dd = tuned_moe_dd(t).filter(|_| {
            t != GgmlType::Q6K && cols % tuned_kq_col_align(t) == 0 && off % 2 == 0
                && x.addr() % 16 == 0 && x_stride % 4 == 0
        });
        let name: String = if t == GgmlType::Q6K && (2..=4).contains(&n_rows) && r.k * n_rows <= 32 {
            (if n_rows == 2 { "matvec_q6_k_multi_dd2" } else { "matvec_q6_k_multi_dd" }).to_string()
        } else if let Some(q) = kq_dd.filter(|_| (1..=4).contains(&n_rows) && r.k * n_rows <= 32) {
            format!("matvec_{q}_multi_{}", if n_rows <= 2 { "dd2" } else { "dd" })
        } else {
            Self::matvec_multi_kernel(t)?.to_string()
        };
        let f = self.func(&name)?;
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(ROWS_PER_BLOCK), r.k * n_rows, 1),
            block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let off = off as u64;
        let (xa, ya) = (x.addr(), y.addr());
        let mut b = self.stream.launch_builder(f);
        b.arg(&r.table).arg(&table_base).arg(&r.sel_idx).arg(&xa).arg(&x_stride).arg(&ya).arg(&y_stride)
            .arg(&rows).arg(&cols).arg(&off).arg(&x_group);
        unsafe { b.launch(cfg) }
            .map(|_| ())
            .map_err(|e| anyhow!("launch {name} gagal: {e:?}"))
    }

    /// Top `LOGITS_TOPK` of `logits[..n]` (value desc, index asc on ties; non-finite = -inf) into
    /// `out_v`/`out_i`, in two `topk_pass` launches. `cand_*` hold `logits_topk_cand_len(n)`.
    pub fn logits_topk(&self, logits: &impl DevAddr, n: u32, cand_v: &impl DevAddr, cand_i: &impl DevAddr,
                       out_v: &impl DevAddr, out_i: &impl DevAddr) -> Result<()> {
        self.logits_topk_rows(logits, n, n as u64, cand_v, cand_i, logits_topk_cand_len(n) as u64,
                              out_v, out_i, LOGITS_TOPK as u64, 1)
    }

    /// Batched `logits_topk` for `n_rows` rows in 2 launches total (`blockIdx.y = row`).
    #[allow(clippy::too_many_arguments)]
    pub fn logits_topk_rows(&self, logits: &impl DevAddr, n: u32, logits_stride: u64,
                            cand_v: &impl DevAddr, cand_i: &impl DevAddr, cand_stride: u64,
                            out_v: &impl DevAddr, out_i: &impl DevAddr, out_stride: u64,
                            n_rows: u32) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let blocks = n.div_ceil(TOPK_CHUNK);
        if blocks * LOGITS_TOPK as u32 > TOPK_CHUNK {
            bail!("logits_topk: n={n} terlalu besar");
        }
        let chunk = TOPK_CHUNK;
        let none: u64 = 0;
        let (la, cva, cia, ova, oia) = (logits.addr(), cand_v.addr(), cand_i.addr(), out_v.addr(), out_i.addr());
        launch_k!(self, "topk_pass", cfg2(blocks, n_rows, 256), |b| {
            b.arg(&la).arg(&none).arg(&n).arg(&logits_stride).arg(&chunk).arg(&cva).arg(&cia).arg(&cand_stride);
        });
        let m = blocks * LOGITS_TOPK as u32;
        launch_k!(self, "topk_pass", cfg2(1, n_rows, 256), |b| {
            b.arg(&cva).arg(&cia).arg(&m).arg(&cand_stride).arg(&chunk).arg(&ova).arg(&oia).arg(&out_stride);
        });
        Ok(())
    }

    /// Picks the top-k experts of each of `n_rows` router-logit rows (`[n_rows × n_expert]`)
    /// and scales each picked normalized weight by `scale[expert_id]` (`down_exps_scale` for Gemma 4).
    pub fn router_topk_scaled(
        &self,
        r: &RoutedExperts,
        logits: &impl DevAddr,
        scale: Option<&impl DevAddr>,
        n_rows: u32,
    ) -> Result<()> {
        if n_rows > r.max_rows {
            bail!("router_topk_scaled: {n_rows} baris > kapasitas {}", r.max_rows);
        }
        let (n, k) = (r.n_expert, r.k);
        let la = logits.addr();
        let sa = scale.map_or(0u64, DevAddr::addr);
        launch_k!(self, "router_topk_softmax_scale", cfg1(n_rows, 32), |b| {
            b.arg(&la).arg(&sa).arg(&n).arg(&k).arg(&r.sel_idx).arg(&r.sel_w);
        });
        Ok(())
    }

    /// Picks the top-k experts of each of `n_rows` router-logit rows (`[n_rows × n_expert]`).
    pub fn router_topk(&self, r: &RoutedExperts, logits: &impl DevAddr, n_rows: u32) -> Result<()> {
        if n_rows > r.max_rows {
            bail!("router_topk: {n_rows} baris > kapasitas {}", r.max_rows);
        }
        let (n, k) = (r.n_expert, r.k);
        let la = logits.addr();
        launch_k!(self, "router_topk_softmax", cfg1(n_rows, 32), |b| {
            b.arg(&la).arg(&n).arg(&k).arg(&r.sel_idx).arg(&r.sel_w);
        });
        Ok(())
    }

    /// `moe_out[t] = Σ_j w_tj · FFN_{sel_tj}(moe_in[t])` for `n_rows` contiguous token rows (each
    /// `embd` floats), using the experts `router_topk` picked; entirely on the GPU, no host sync.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts_routed(
        &self,
        r: &RoutedExperts,
        layer: usize,
        moe_in: &impl DevAddr,
        moe_out: &impl DevAddr,
        embd: u32,
        use_swiglu: bool,
        clamp_limit: f32,
        n_rows: u32,
    ) -> Result<()> {
        self.routed_down(r, layer, moe_in, embd, use_swiglu, clamp_limit, n_rows, None)?;
        let (k, oa) = (r.k, moe_out.addr());
        let cfg = LaunchConfig {
            grid_dim: (embd.div_ceil(ELEM_BLOCK).max(1), n_rows.max(1), 1),
            block_dim: (ELEM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        launch_k!(self, "moe_combine", cfg, |b| {
            b.arg(&r.down).arg(&r.sel_w).arg(&k).arg(&embd).arg(&oa);
        });
        Ok(())
    }

    /// `moe_experts_routed`, then the rest of the FFN block in the same launch as the expert
    /// combine: `moe_out[t] = Σ_j w_tj FFN_j(moe_in[t]) (+ sh_down[t] · σ(sh_scalar[t]))` and
    /// `res_hc[t][c] += moe_out[t] · 2σ(inject[t][c] / hc)` for every stream c.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_experts_routed_tail(
        &self,
        r: &RoutedExperts,
        layer: usize,
        moe_in: &impl DevAddr,
        embd: u32,
        n_rows: u32,
        shared: Option<(&dyn DevAddr, &dyn DevAddr)>,
        shexp: Option<&ShexpFused>,
        moe_out: &impl DevAddr,
        res_hc: &impl DevAddr,
        inject: &impl DevAddr,
        hc: u32,
        next_norm: Option<(&CudaSlice<u8>, u64, &impl DevAddr, f32)>,
    ) -> Result<()> {
        self.routed_down(r, layer, moe_in, embd, true, 0.0, n_rows, shexp)?;
        self.moe_tail_only(r, embd, n_rows, shared, moe_out, res_hc, inject, hc, next_norm, None::<&CudaSlice<f32>>)
    }

    /// Runs only the routed experts FFN (gate/up/swiglu/down) into `r.down`, without combining.
    /// Used by Expert Parallelism so both GPUs run their expert subsets concurrently before reduce.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_routed_down_only(
        &self,
        r: &RoutedExperts,
        layer: usize,
        moe_in: &impl DevAddr,
        embd: u32,
        n_rows: u32,
        shexp: Option<&ShexpFused>,
    ) -> Result<()> {
        self.routed_down(r, layer, moe_in, embd, true, 0.0, n_rows, shexp)
    }

    /// Runs the fused MoE tail (`moe_tail_hc` or `moe_tail_hc_rmsnorm`), optionally adding a
    /// remote Expert-Parallel partial sum `ep_remote` (`[n_rows × embd]`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_tail_only(
        &self,
        r: &RoutedExperts,
        embd: u32,
        n_rows: u32,
        shared: Option<(&dyn DevAddr, &dyn DevAddr)>,
        moe_out: &impl DevAddr,
        res_hc: &impl DevAddr,
        inject: &impl DevAddr,
        hc: u32,
        next_norm: Option<(&CudaSlice<u8>, u64, &impl DevAddr, f32)>,
        ep_remote: Option<&impl DevAddr>,
    ) -> Result<()> {
        let k = r.k;
        let (sd, ss) = shared.map_or((0u64, 0u64), |(d, s)| (d.addr(), s.addr()));
        let (ra, ia) = (res_hc.addr(), inject.addr());
        let ep_addr = ep_remote.map_or(0u64, DevAddr::addr);
        if let Some((nw, noff, yn, eps)) = next_norm {
            let block = (embd / 4).next_power_of_two().clamp(64, 512);
            let ya = yn.addr();
            launch_k!(self, "moe_tail_hc_rmsnorm", cfg2(hc, n_rows, block), |b| {
                b.arg(&r.down).arg(&r.sel_w).arg(&k).arg(&embd).arg(&sd).arg(&ss)
                    .arg(&ra).arg(&ia).arg(&hc).arg(nw).arg(&noff).arg(&ya).arg(&eps).arg(&ep_addr);
            });
        } else {
            let oa = moe_out.addr();
            launch_k!(self, "moe_tail_hc", cfg2(embd.div_ceil(ELEM_BLOCK), n_rows, ELEM_BLOCK), |b| {
                b.arg(&r.down).arg(&r.sel_w).arg(&k).arg(&embd).arg(&sd).arg(&ss).arg(&oa).arg(&ra).arg(&ia).arg(&hc).arg(&ep_addr);
            });
        }
        Ok(())
    }

    /// True if `launch_matvec_indexed_rows` supports this quantization type.
    pub fn supports_indexed_matvec(ty: GgmlType) -> bool {
        matches!(ty, GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K)
    }

    /// Indexed matvec for 1..=4 rows (script-filtered `lm_head` / MTP head) for Q6_K, Q8_0, Q4_K, Q5_K.
    /// For Q6_K, picks 2-rows/warp on small-L2 GPUs (RTX 3090) and 1-row/warp on large-L2/Blackwell (RTX 5080).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec_indexed_rows(
        &self,
        ty: GgmlType,
        w_buf: &CudaSlice<u8>,
        w_off: u64,
        cols: u32,
        row_ids: &CudaSlice<u32>,
        n_ids: u32,
        x: &impl DevAddr,
        x_stride: usize,
        y: &impl DevAddr,
        y_stride: usize,
        n_rows: usize,
    ) -> Result<()> {
        debug_assert!((1..=4).contains(&n_rows));
        let (xa, xs, ya, ys) = (x.addr(), x_stride as u64, y.addr(), y_stride as u64);
        let (name, rows_per_blk) = match ty {
            GgmlType::Q6K => {
                let r2 = q6k_r2_ok(n_rows, w_off, xa, xs, self.l2_bytes);
                let name = if r2 {
                    format!("matvec_q6_k_idx_r2_b{n_rows}")
                } else {
                    format!("matvec_q6_k_idx_b{n_rows}")
                };
                (name, if r2 { ROWS_PER_BLOCK * 2 } else { ROWS_PER_BLOCK })
            }
            GgmlType::Q8_0 => (format!("matvec_q8_0_idx_b{n_rows}"), ROWS_PER_BLOCK),
            GgmlType::Q4K => (format!("matvec_q4_k_idx_b{n_rows}"), ROWS_PER_BLOCK),
            GgmlType::Q5K => (format!("matvec_q5_k_idx_b{n_rows}"), ROWS_PER_BLOCK),
            other => bail!("launch_matvec_indexed_rows: unsupported quant {other:?}"),
        };
        let cfg = LaunchConfig {
            grid_dim: (n_ids.div_ceil(rows_per_blk), 1, 1),
            block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        launch_k!(self, &name, cfg, |b| {
            b.arg(w_buf).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(row_ids).arg(&n_ids).arg(&cols).arg(&w_off);
        });
        Ok(())
    }

    /// Offsets (gate, up, down) and down ref of `layer`'s experts when its few-row step can use the
    /// fused gate/up/swiglu kernel (split Q6_K gate/up, 2..=4 rows, aligned x and weights).
    fn dd_gu_layout(&self, r: &RoutedExperts, layer: usize, x: u64, embd: u32, n_rows: u32, use_swiglu: bool)
        -> Option<(usize, usize, usize, GgmlType, crate::backend::nvme_moe::gguf::TensorSliceRef)> {
        let SlotTensorOffsets::SplitGateUp { gate_offset, gate, up_offset, up, down_offset, down } =
            r.offsets.get(layer).copied().flatten()?
        else {
            return None;
        };
        let grouped = self.has_mma && n_rows >= MMA_MIN_MOE_ROWS && r.n_expert <= 1024;
        let min_rows = if gate.ggml_type == GgmlType::Q6K && down.ggml_type == GgmlType::Q6K { 2 } else { 1 };
        let ok = use_swiglu && !grouped && !dd_gu_off() && tuned_moe_dd(gate.ggml_type).is_some()
            && up.ggml_type == gate.ggml_type && tuned_moe_dd(down.ggml_type).is_some() && up.rows == gate.rows
            && gate.cols == up.cols && gate.cols == embd && gate.cols % tuned_kq_col_align(gate.ggml_type) == 0
            && down.cols == gate.rows && down.cols % tuned_kq_col_align(down.ggml_type) == 0 && down.rows == embd
            && gate.rows <= r.max_ff
            && (min_rows..=4).contains(&n_rows) && n_rows <= r.max_rows && r.k * n_rows <= 32
            && x % 16 == 0 && embd % 4 == 0 && gate_offset % 2 == 0 && up_offset % 2 == 0 && down_offset % 2 == 0;
        ok.then_some((gate_offset, up_offset, down_offset, gate.ggml_type, down))
    }

    /// Whether `moe_experts_routed_tail` can take the shared expert along (see `ShexpFused`) for
    /// `n_rows` rows of `x` at `layer`, given its Q6_K gate/up `[ff × embd]` and down `[embd × ff]`.
    pub fn routed_can_fuse_shexp(&self, r: &RoutedExperts, layer: usize, x: &impl DevAddr, embd: u32, n_rows: u32,
                                 sh: [(GgmlType, u32, u32, usize); 3]) -> bool {
        let Some((_, _, _, gu_t, down)) = self.dd_gu_layout(r, layer, x.addr(), embd, n_rows, true) else { return false };
        let ff = down.cols;
        let want = [(ff, embd, gu_t), (ff, embd, gu_t), (embd, ff, down.ggml_type)];
        !shexp_fuse_off()
            && sh.iter().zip(want).all(|(&(t, rows, cols, off), (wr, wc, wt))| {
                t == wt && rows == wr && cols == wc && off % 2 == 0
            })
    }

    /// Few-row routed experts: gate/up/swiglu in one launch into `r.hidden`, then the down
    /// projections, each with the shared expert as an extra grid slice when given.
    #[allow(clippy::too_many_arguments)]
    fn routed_dd_gu(&self, r: &RoutedExperts, base: u32, moe_in: &impl DevAddr, embd: u32, n_rows: u32,
                    clamp_limit: f32, g_off: usize, u_off: usize, d_off: usize, gu_t: GgmlType,
                    down: crate::backend::nvme_moe::gguf::TensorSliceRef, shexp: Option<&ShexpFused>) -> Result<()> {
        let k = r.k;
        let ff = down.cols;
        let ys = u32::from(shexp.is_some());
        let cfg = |rows: u32| LaunchConfig {
            grid_dim: (rows.div_ceil(ROWS_PER_BLOCK), k * n_rows + ys, 1),
            block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let (xa, ha, xs, cols) = (moe_in.addr(), r.hidden.addr(), embd as u64, embd);
        let (go, uo) = (g_off as u64, u_off as u64);
        let d2 = n_rows <= 2;
        let gq = tuned_moe_dd(gu_t).ok_or_else(|| anyhow!("dd_gu: tipe {gu_t:?}"))?;
        let dq = tuned_moe_dd(down.ggml_type).ok_or_else(|| anyhow!("dd_gu: tipe {:?}", down.ggml_type))?;
        let use_dp4a_moe = match dp4a_mode() {
            Dp4aMode::Off => false,
            Dp4aMode::Force => true,
            Dp4aMode::Auto => false,
        };
        if self.has_mma && use_dp4a_moe && ff % 32 == 0
            && (!matches!(gu_t, GgmlType::Q4K | GgmlType::Q5K) || (g_off % 4 == 0 && u_off % 4 == 0))
            && (!matches!(down.ggml_type, GgmlType::Q4K | GgmlType::Q5K) || d_off % 4 == 0)
        {
            let gu_need_sum = matches!(gu_t, GgmlType::Q4K | GgmlType::Q5K);
            let dn_need_sum = matches!(down.ggml_type, GgmlType::Q4K | GgmlType::Q5K);
            let pairs = k * n_rows;
            let mid_rows = pairs + if shexp.is_some() { n_rows } else { 0 };
            let ((qa, da, sa), (dqa, dda, dsa)) =
                self.quant_q8_rows_with_mid(xa, xs, n_rows, cols, gu_need_sum, mid_rows, ff, dn_need_sum)?;
            let dd_tag = if d2 { "dd2" } else { "dd" };
            let gu_name = format!("moe_dp4a_{gq}_{dd_tag}_{}", if shexp.is_some() { "gu_sh" } else { "gu" });
            let gu_cfg = LaunchConfig {
                grid_dim: (ff / 32, k * n_rows + ys, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            match shexp {
                None => launch_k!(self, &gu_name, gu_cfg, |b| {
                    b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&qa).arg(&da).arg(&sa)
                        .arg(&k).arg(&dqa).arg(&dda).arg(&dsa).arg(&ff).arg(&cols).arg(&go).arg(&uo).arg(&clamp_limit);
                }),
                Some(sh) => launch_k!(self, &gu_name, gu_cfg, |b| {
                    b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&qa).arg(&da).arg(&sa)
                        .arg(&k).arg(&dqa).arg(&dda).arg(&dsa).arg(&ff).arg(&cols).arg(&go).arg(&uo).arg(&clamp_limit)
                        .arg(&sh.w).arg(&sh.gate_off).arg(&sh.up_off).arg(&n_rows);
                }),
            }
            let (rows, doff, ya, es) = (embd, d_off as u64, r.down.addr(), embd as u64);
            let dn_cfg = cfg(rows);
            let dn_name = format!("moe_dp4a_{dq}_{dd_tag}_{}", if shexp.is_some() { "dn_sh" } else { "dn" });
            match shexp {
                None => launch_k!(self, &dn_name, dn_cfg, |b| {
                    b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&dqa).arg(&dda).arg(&dsa)
                        .arg(&ya).arg(&es).arg(&rows).arg(&ff).arg(&doff);
                }),
                Some(sh) => launch_k!(self, &dn_name, dn_cfg, |b| {
                    b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&dqa).arg(&dda).arg(&dsa)
                        .arg(&ya).arg(&es).arg(&rows).arg(&ff).arg(&doff)
                        .arg(&sh.w).arg(&sh.down_off).arg(&sh.down_out).arg(&es).arg(&n_rows);
                }),
            }
            return Ok(());
        }
        let kn = |q: &str, sfx: &str| format!("matvec_{q}_multi_{}{sfx}", if d2 { "dd2" } else { "dd" });
        match shexp {
            None => launch_k!(self, &kn(gq, "_gu"), cfg(ff), |b| {
                b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&xa).arg(&xs).arg(&k).arg(&ha).arg(&ff)
                    .arg(&cols).arg(&go).arg(&uo).arg(&clamp_limit);
            }),
            Some(sh) => launch_k!(self, &kn(gq, "_gu_sh"), cfg(ff), |b| {
                b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&xa).arg(&xs).arg(&k).arg(&ha).arg(&ff)
                    .arg(&cols).arg(&go).arg(&uo).arg(&clamp_limit)
                    .arg(&sh.w).arg(&sh.gate_off).arg(&sh.up_off).arg(&sh.mid).arg(&n_rows);
            }),
        }
        let (rows, doff, one, ffs, ya, es) = (embd, d_off as u64, 1u32, ff as u64, r.down.addr(), embd as u64);
        let dd_r2 = {
            static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
            let en = *V.get_or_init(|| match std::env::var("CMOD_Q6K_DD_R2").ok().as_deref().map(str::trim) {
                Some("0") | Some("off") => Some(false),
                Some("1") | Some("on") => Some(true),
                _ => None,
            });
            en.unwrap_or(true)
                && d2
                && down.ggml_type == GgmlType::Q6K
                && ff <= 1024
                && ha % 16 == 0
                && ff % 4 == 0
        };
        let dn_cfg = if dd_r2 {
            LaunchConfig {
                grid_dim: (rows.div_ceil(2 * ROWS_PER_BLOCK), k * n_rows + ys, 1),
                block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            cfg(rows)
        };
        match shexp {
            None => launch_k!(self, &kn(dq, if dd_r2 { "_r2" } else { "" }), dn_cfg, |b| {
                b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&ha).arg(&ffs).arg(&ya).arg(&es)
                    .arg(&rows).arg(&ff).arg(&doff).arg(&one);
            }),
            Some(sh) => launch_k!(self, &kn(dq, if dd_r2 { "_sh_r2" } else { "_sh" }), dn_cfg, |b| {
                b.arg(&r.table).arg(&base).arg(&r.sel_idx).arg(&ha).arg(&ffs).arg(&ya).arg(&es)
                    .arg(&rows).arg(&ff).arg(&doff).arg(&one)
                    .arg(&sh.w).arg(&sh.down_off).arg(&sh.mid).arg(&sh.down_out).arg(&ffs).arg(&es).arg(&n_rows);
            }),
        }
        Ok(())
    }

    /// Routed experts up to their down projections: `r.down[t*k + j] = FFN_{sel_tj}(moe_in[t])`.
    #[allow(clippy::too_many_arguments)]
    fn routed_down(
        &self,
        r: &RoutedExperts,
        layer: usize,
        moe_in: &impl DevAddr,
        embd: u32,
        use_swiglu: bool,
        clamp_limit: f32,
        n_rows: u32,
        shexp: Option<&ShexpFused>,
    ) -> Result<()> {
        let off = r.offsets.get(layer).copied().flatten().ok_or_else(|| anyhow!("layer {layer} tanpa routing GPU"))?;
        if n_rows > r.max_rows {
            bail!("moe_experts_routed: {n_rows} baris > kapasitas {}", r.max_rows);
        }
        let base = layer as u32 * r.n_expert;
        let k = r.k;
        let pairs = k * n_rows;
        let grouped = self.has_mma && n_rows >= MMA_MIN_MOE_ROWS && r.n_expert <= 1024;
        if grouped {
            let f = self.func("moe_group_pairs")?;
            let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut b = self.stream.launch_builder(f);
            b.arg(&r.sel_idx).arg(&pairs).arg(&r.n_expert).arg(&r.perm).arg(&r.tiles).arg(&r.max_tiles);
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("launch moe_group_pairs gagal: {e:?}"))?;
        }
        if let Some((g_off, u_off, d_off, gu_t, down)) = self.dd_gu_layout(r, layer, moe_in.addr(), embd, n_rows, use_swiglu) {
            return self.routed_dd_gu(r, base, moe_in, embd, n_rows, clamp_limit, g_off, u_off, d_off, gu_t, down, shexp);
        }
        if shexp.is_some() {
            bail!("routing GPU: shared expert fused tanpa jalur dd_gu");
        }
        let (down_off, down, ff, down_pre_q8) = match off {
            SlotTensorOffsets::FusedGateUp { gate_up_offset, gate_up, down_offset, down } => {
                let ff = gate_up.rows / 2;
                self.launch_matvec_multi(r, base, gate_up_offset, gate_up.ggml_type, gate_up.rows,
                    gate_up.cols, moe_in, embd as u64, k, &r.gate, 2 * ff as u64, n_rows, grouped, None)?;
                let len = ff * pairs;
                if use_swiglu {
                    launch_elem!(self, "swiglu_fused_multi", len, |b| {
                        b.arg(&r.gate).arg(&r.hidden).arg(&ff).arg(&pairs).arg(&clamp_limit);
                    });
                } else {
                    launch_elem!(self, "geglu_fused_multi", len, |b| {
                        b.arg(&r.gate).arg(&r.hidden).arg(&ff).arg(&pairs);
                    });
                }
                (down_offset, down, ff, None)
            }
            SlotTensorOffsets::SplitGateUp { gate_offset, gate, up_offset, up, down_offset, down } => {
                let ff = gate.rows;
                // Quantize moe_in once when both gate & up take the grouped int8 MMQ path.
                let pre_q8 = if grouped && n_rows as usize >= MMA_MIN_TOK && gate.cols == up.cols {
                    match (Self::mmq8_kind(gate.ggml_type, gate.cols, gate_offset),
                           Self::mmq8_kind(up.ggml_type, up.cols, up_offset)) {
                        (Some((_, sg)), Some((_, su))) => {
                            let nx = (n_rows * k).div_ceil(k);
                            Some(self.quant_q8_rows(moe_in.addr(), embd as u64, nx, gate.cols, sg || su)?)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                self.launch_matvec_multi(r, base, gate_offset, gate.ggml_type, gate.rows, gate.cols,
                    moe_in, embd as u64, k, &r.gate, ff as u64, n_rows, grouped, pre_q8)?;
                self.launch_matvec_multi(r, base, up_offset, up.ggml_type, up.rows, up.cols,
                    moe_in, embd as u64, k, &r.up, ff as u64, n_rows, grouped, pre_q8)?;
                let len = ff * pairs;
                // Fused SwiGLU + Q8_1 quantization directly into down's MMQ8 scratch (skips r.hidden DRAM round-trip!).
                let fused_down_q8 = if use_swiglu && grouped && n_rows as usize >= MMA_MIN_TOK && ff % 32 == 0 {
                    Self::mmq8_kind(down.ggml_type, down.cols, down_offset)
                        .map(|(_, need_sum)| self.swiglu_to_q8_rows(r.gate.addr(), r.up.addr(), pairs, ff, clamp_limit, need_sum))
                        .transpose()?
                } else {
                    None
                };
                if fused_down_q8.is_none() {
                    if use_swiglu {
                        launch_elem!(self, "swiglu_separate", len, |b| {
                            b.arg(&r.gate).arg(&r.up).arg(&r.hidden).arg(&len).arg(&clamp_limit);
                        });
                    } else {
                        launch_elem!(self, "geglu_separate", len, |b| {
                            b.arg(&r.gate).arg(&r.up).arg(&r.hidden).arg(&len);
                        });
                    }
                }
                (down_offset, down, ff, fused_down_q8)
            }
        };
        if ff > r.max_ff || down.rows != embd {
            bail!("routing GPU: dimensi expert tidak cocok (ff {ff}, down rows {})", down.rows);
        }
        self.launch_matvec_multi(r, base, down_off, down.ggml_type, down.rows, down.cols,
            &r.hidden, ff as u64, 1, &r.down, embd as u64, n_rows, grouped, down_pre_q8)
    }

    fn matvec_kernel(t: GgmlType) -> Result<&'static str> {
        if let Some(g) = force_generic(t) {
            return Ok(g.mv);
        }
        Ok(match t {
            GgmlType::F32 => "matvec_f32",
            GgmlType::F16 => "matvec_f16",
            GgmlType::BF16 => "matvec_bf16",
            GgmlType::Q6K => "matvec_q6_k",
            GgmlType::Q8_0 => "matvec_q8_0",
            other => match gen_quant(other) {
                Some(g) => g.mv,
                None => bail!("CUDA matvec belum mendukung tipe kuantisasi {other:?}"),
            },
        })
    }

    fn func(&self, name: &str) -> Result<&CudaFunction> {
        self.funcs.get(name).ok_or_else(|| anyhow!("kernel {name} tidak terdaftar"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec(
        &self,
        w: &CudaSlice<u8>,
        off: usize,
        t: GgmlType,
        rows: u32,
        cols: u32,
        x: &impl DevAddr,
        y: &impl DevAddr,
    ) -> Result<()> {
        let q4 = t == GgmlType::Q4K && tuned_kq(t).is_some() && cols % 256 == 0 && off % 2 == 0 && x.addr() % 16 == 0;
        let q5 = t == GgmlType::Q5K && tuned_kq(t).is_some() && cols % 256 == 0 && off % 2 == 0 && x.addr() % 16 == 0;
        if let Some((k, cfg)) = q4k_shape(rows, cols).filter(|_| q4) {
            let name = format!("matvec_{k}_b1");
            let (xa, ya, z, offu) = (x.addr(), y.addr(), 0u64, off as u64);
            launch_k!(self, &name, cfg, |b| {
                b.arg(w).arg(&xa).arg(&z).arg(&ya).arg(&z).arg(&rows).arg(&cols).arg(&offu);
            });
            return Ok(());
        }
        let (name, cfg) = match Self::dense_vec_kernel(t, rows, cols, off) {
            Some(v) => v,
            None if q4 || q5 => (
                if q4 { "matvec_q4_k" } else { "matvec_q5_k" },
                LaunchConfig {
                    grid_dim: (rows.div_ceil(ROWS_PER_BLOCK), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            ),
            None if t == GgmlType::Q8_0 && off % 2 == 0 && x.addr() % 16 == 0
                && q8_0_wide_cfg(rows, cols).is_some() => (
                "matvec_q8_0_wide",
                q8_0_wide_cfg(rows, cols).unwrap(),
            ),
            None if t == GgmlType::Q6K && rows <= Q6K_SPLIT_MAX_ROWS && cols >= Q6K_SPLIT_MIN_COLS => (
                "matvec_q6_k_split",
                LaunchConfig { grid_dim: (rows.max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
            ),
            None => (
                Self::matvec_kernel(t)?,
                LaunchConfig {
                    grid_dim: (rows.div_ceil(ROWS_PER_BLOCK), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            ),
        };
        let f = self.func(name)?;
        let off = off as u64;
        let (xa, ya) = (x.addr(), y.addr());
        let mut b = self.stream.launch_builder(f);
        b.arg(w).arg(&xa).arg(&ya).arg(&rows).arg(&cols).arg(&off);
        unsafe { b.launch(cfg) }
            .map(|_| ())
            .map_err(|e| anyhow!("launch {name} gagal: {e:?}"))
    }

    /// `y_i = W_i x` for up to 4 matrices `segs[i] = (offset, rows, y_i)` of one type and column
    /// count. When they are stored back to back in `w`, this is one launch (bit-identical to one
    /// launch each, and faster: fewer launches, and small matrices get a larger grid); otherwise,
    /// or for types without a segmented kernel, one launch per matrix.
    pub fn launch_matvec_segs(
        &self,
        w: &CudaSlice<u8>,
        t: GgmlType,
        cols: u32,
        segs: &[(usize, u32, u64)],
        x: &impl DevAddr,
    ) -> Result<()> {
        let xa = x.addr();
        let row_bytes = t.block_geometry().filter(|g| g.0 > 0 && cols as u64 % g.0 == 0).map(|(e, b)| cols as u64 / e * b);
        let contiguous = row_bytes.is_some_and(|rb| {
            segs.windows(2).all(|p| p[1].0 as u64 == p[0].0 as u64 + p[0].1 as u64 * rb)
        });
        let total: u32 = segs.iter().map(|s| s.1).sum();
        let kernel = if !(2..=4).contains(&segs.len()) || !contiguous || segs.iter().any(|s| s.1 == 0) {
            None
        } else if t == GgmlType::Q8_0 && segs[0].0 % 2 == 0 && xa % 16 == 0 && q8_0_wide_cfg(total, cols).is_some() {
            Some(("matvec_q8_0_wide_seg", q8_0_wide_cfg(total, cols).unwrap()))
        } else if (t == GgmlType::Q6K
            || (tuned_kq(t).is_some() && segs[0].0 % 2 == 0 && xa % 16 == 0
                && (t != GgmlType::Q4K || segs.iter().all(|s| q4k_shape(s.1, cols).is_none()))))
            && cols % tuned_kq_col_align(t) == 0
        {
            Some((
                match t {
                    GgmlType::Q6K => "matvec_q6_k_seg",
                    GgmlType::Q4K => "matvec_q4_k_seg",
                    GgmlType::Q5K => "matvec_q5_k_seg",
                    _ => "matvec_q8_0_seg",
                },
                LaunchConfig {
                    grid_dim: (total.div_ceil(ROWS_PER_BLOCK), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            ))
        } else if xa % 16 == 0 {
            Self::dense_vec_kernel(t, total, cols, segs[0].0).map(|(name, cfg)| {
                let seg = match name {
                    "matvec_f32_wide" => "matvec_f32_wide_seg",
                    "matvec_f16_wide" => "matvec_f16_wide_seg",
                    "matvec_bf16_wide" => "matvec_bf16_wide_seg",
                    "matvec_f32_tall" => "matvec_f32_tall_seg",
                    "matvec_f16_tall" => "matvec_f16_tall_seg",
                    _ => "matvec_bf16_tall_seg",
                };
                (seg, cfg)
            })
        } else {
            None
        };
        let Some((name, cfg)) = kernel else {
            for &(off, rows, y) in segs {
                self.launch_matvec(w, off, t, rows, cols, x, &At(y))?;
            }
            return Ok(());
        };
        let mut arg = MvSegs { y: [0; 4], end: [u32::MAX; 4] };
        let mut end = 0u32;
        for (i, &(_, rows, y)) in segs.iter().enumerate() {
            end += rows;
            arg.y[i] = y;
            arg.end[i] = end;
        }
        let f = self.func(name)?;
        let off = segs[0].0 as u64;
        let mut b = self.stream.launch_builder(f);
        b.arg(w).arg(&xa).arg(&arg).arg(&total).arg(&cols).arg(&off);
        unsafe { b.launch(cfg) }
            .map(|_| ())
            .map_err(|e| anyhow!("launch {name} gagal: {e:?}"))
    }

    /// Tests: the batched Q6_K kernel for `nb` tokens, one (`matvec_q6_k_b<nb>`) or two
    /// (`matvec_q6_k_r2_b<nb>`) rows per warp.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn test_matvec_q6k_batch(&self, w: &CudaSlice<u8>, off: u64, rows: u32, cols: u32, x: &impl DevAddr, xs: u64,
                                 y: &impl DevAddr, ys: u64, nb: usize, r2: bool) -> Result<()> {
        let name = if r2 { format!("matvec_q6_k_r2_b{nb}") } else { format!("matvec_q6_k_b{nb}") };
        let per = if r2 { 2 * ROWS_PER_BLOCK } else { ROWS_PER_BLOCK };
        let cfg = LaunchConfig { grid_dim: (rows.div_ceil(per), 1, 1), block_dim: (32 * ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 };
        let f = self.funcs.get(name.as_str()).ok_or_else(|| anyhow!("kernel {name} tidak terdaftar"))?;
        let (xa, ya) = (x.addr(), y.addr());
        let mut b = self.stream.launch_builder(f);
        b.arg(w).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&off);
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("launch {name} gagal: {e:?}"))?;
        Ok(())
    }

    /// `launch_matvec_segs` for `n` token rows (2..=4): x_t at `x + t*x_stride` floats, and
    /// segment i's y_t at `y_i + t*ys_i` floats (`segs[i] = (offset, rows, y_i, ys_i)`). One launch
    /// when the matrices are Q6_K or dense, stored back to back; bit-identical to
    /// `launch_matvec_rows` per matrix. Returns false (nothing queued) when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec_segs_rows(
        &self,
        w: &CudaSlice<u8>,
        t: GgmlType,
        cols: u32,
        segs: &[(usize, u32, u64, usize)],
        x: &impl DevAddr,
        x_stride: usize,
        n: usize,
    ) -> Result<bool> {
        let xa = x.addr();
        // Prefill batches: quantize `x` once and share it across every MMQ8-supported segment
        // (segments do not need to be contiguous for separate GEMM launches).
        if n >= MMA_MIN_TOK && self.has_mma && (2..=4).contains(&segs.len())
            && segs.iter().all(|s| s.1 > 0 && Self::mmq8_kind(t, cols, s.0).is_some())
        {
            let needs_sum = Self::mmq8_kind(t, cols, segs[0].0).is_some_and(|k| k.1);
            let nt = n as u32;
            let (qa, da, sa) = self.quant_q8_rows(xa, x_stride as u64, nt, cols, needs_sum)?;
            for &(off, rows, ya, ys) in segs {
                self.launch_mmq8_dense(w, off, t, rows, cols, qa, da, sa, ya, ys, nt)?;
            }
            return Ok(true);
        }
        // Decode / MTP verify (1..=4 rows): quantize `x` once and share across all DP4A segments
        // (Q/K/V, GDN QKV+Z, etc.) when the combined weight size justifies the ~1.2 us quant launch.
        let seg_total_rows: u32 = segs.iter().map(|s| s.1).sum();
        let use_dp4a_seg = match dp4a_mode() {
            Dp4aMode::Off => false,
            Dp4aMode::Force => seg_total_rows >= 1024,
            Dp4aMode::Auto => self.l2_bytes < (24 << 20)
                && matches!(t, GgmlType::Q4K | GgmlType::Q5K)
                && seg_total_rows >= 4096,
        };
        if (1..=4).contains(&n) && self.has_mma && use_dp4a_seg && (2..=4).contains(&segs.len())
            && segs.iter().all(|s| s.1 > 0 && Self::mmq8_kind(t, cols, s.0).is_some()
                && (!matches!(t, GgmlType::Q4K | GgmlType::Q5K) || s.0 % 4 == 0))
        {
            let (qname, need_sum) = Self::mmq8_kind(t, cols, segs[0].0).expect("checked above");
            let (qa, da, sa) = self.quant_q8_rows(xa, x_stride as u64, n as u32, cols, need_sum)?;
            let kname = format!("mvq_dp4a_{qname}_b{n}");
            for &(off, rows, ya, ys) in segs {
                let (offu, ysu) = (off as u64, ys as u64);
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(2 * ROWS_PER_BLOCK).max(1), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch_k!(self, &kname, cfg, |b| {
                    b.arg(w).arg(&qa).arg(&da).arg(&sa).arg(&ya).arg(&ysu).arg(&rows).arg(&cols).arg(&offu);
                });
            }
            return Ok(true);
        }
        if !seg_rows_on() || !(2..=4).contains(&n) || n > MAX_MV_BATCH || n >= MMA_MIN_TOK || !(2..=4).contains(&segs.len())
            || segs.iter().any(|s| s.1 == 0 || s.3 > u32::MAX as usize)
        {
            return Ok(false);
        }
        let Some(rb) = t.block_geometry().filter(|g| g.0 > 0 && cols as u64 % g.0 == 0).map(|(e, b)| cols as u64 / e * b)
        else {
            return Ok(false);
        };
        if !segs.windows(2).all(|p| p[1].0 as u64 == p[0].0 as u64 + p[0].1 as u64 * rb) {
            return Ok(false);
        }
        let total: u32 = segs.iter().map(|s| s.1).sum();
        let (name, cfg) = if t == GgmlType::Q6K && cols % 256 == 0 && q6k_r2_ok(n, segs[0].0 as u64, xa, x_stride as u64, self.l2_bytes) {
            (
                format!("matvec_q6_k_seg_r2_b{n}"),
                LaunchConfig { grid_dim: (total.div_ceil(2 * ROWS_PER_BLOCK), 1, 1), block_dim: (32 * ROWS_PER_BLOCK, 1, 1), shared_mem_bytes: 0 },
            )
        } else if t == GgmlType::Q6K && cols % 256 == 0 {
            (
                format!("matvec_q6_k_seg_b{n}"),
                LaunchConfig {
                    grid_dim: (total.div_ceil(ROWS_PER_BLOCK), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        } else if t == GgmlType::Q8_0 && segs[0].0 % 2 == 0 && xa % 16 == 0 && x_stride % 4 == 0
            && q8_0_wide_cfg(total, cols).is_some()
        {
            (format!("matvec_q8_0_wide_seg_b{n}"), q8_0_wide_cfg(total, cols).unwrap())
        } else if let Some(q) = tuned_kq(t).filter(|_| {
            t != GgmlType::Q6K && cols % tuned_kq_col_align(t) == 0 && segs[0].0 % 2 == 0
                && xa % 16 == 0 && x_stride % 4 == 0
                && (t != GgmlType::Q4K || segs.iter().all(|s| q4k_shape(s.1, cols).is_none()))
        }) {
            (
                format!("matvec_{q}_seg_b{n}"),
                LaunchConfig {
                    grid_dim: (total.div_ceil(ROWS_PER_BLOCK), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        } else if matches!(t, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) && x_stride % 4 == 0 && xa % 16 == 0 {
            // as launch_matvec_rows picks for each matrix: the same kind for all of them
            let kinds: Vec<_> = segs.iter().map(|s| Self::dense_vec_kernel(t, s.1, cols, s.0).map(|k| k.0)).collect();
            let Some((k, cfg)) = Self::dense_vec_kernel(t, total, cols, segs[0].0) else { return Ok(false) };
            if kinds.iter().any(|&x| x != Some(k)) {
                return Ok(false);
            }
            (format!("{k}_seg_b{n}"), cfg)
        } else {
            return Ok(false);
        };
        let mut arg = MvSegsB { y: [0; 4], end: [u32::MAX; 4], ys: [0; 4] };
        let mut end = 0u32;
        for (i, &(_, rows, y, ys)) in segs.iter().enumerate() {
            end += rows;
            arg.y[i] = y;
            arg.end[i] = end;
            arg.ys[i] = ys as u32;
        }
        let f = self.funcs.get(name.as_str()).ok_or_else(|| anyhow!("kernel {name} tidak terdaftar"))?;
        let (off, xs) = (segs[0].0 as u64, x_stride as u64);
        let mut b = self.stream.launch_builder(f);
        b.arg(w).arg(&xa).arg(&xs).arg(&arg).arg(&total).arg(&cols).arg(&off);
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("launch {name} gagal: {e:?}"))?;
        Ok(true)
    }

    /// Quantizes `nrows` rows of x (row r at `xa + r*x_stride` floats, `cols % 32 == 0`) for the
    /// int8 GEMMs: device addresses `(xq, xd, xsum)`. When `need_sum` is true, `xsum` holds
    /// `xd * sum(xq)` per 32-element block (Q8_1 sum for Q4_K / Q5_K); otherwise `xsum == 0`.
    /// The scratch is shared: valid until the next call (all on this stream).
    fn quant_q8_rows(&self, xa: u64, x_stride: u64, nrows: u32, cols: u32, need_sum: bool) -> Result<(u64, u64, u64)> {
        let nq = (nrows as usize * cols as usize).div_ceil(4);
        let nd = nrows as usize * (cols as usize / 32);
        let need_d = if need_sum { nd * 2 } else { nd };
        let mut g = self.q8_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_none_or(|(q, d)| q.len() < nq || d.len() < need_d) {
            *g = Some((self.alloc_u32(nq.max(1 << 20))?, self.alloc_f32(need_d.max(1 << 18))?));
        }
        let (q, d) = g.as_ref().expect("allocated above");
        let (qa, da) = (q.addr(), d.addr());
        let sa = if need_sum { da + (nd * 4) as u64 } else { 0u64 };
        let warps = nrows as u64 * (cols / 32) as u64;
        let blocks = u32::try_from(warps.div_ceil(8)).map_err(|_| anyhow!("quant_q8: terlalu besar"))?;
        launch_k!(self, "quant_q8_32", cfg1(blocks, 256), |b| {
            b.arg(&xa).arg(&x_stride).arg(&qa).arg(&da).arg(&sa).arg(&nrows).arg(&cols);
        });
        Ok((qa, da, sa))
    }

    /// Quantizes `nrows x cols` of `x` into region 0 of `q8_scratch`, AND reserves a non-overlapping
    /// region 1 of `(mid_rows x mid_cols)` inside the same `q8_scratch` for fused `moe_dp4a_gu` Q8 output.
    #[allow(clippy::too_many_arguments)]
    fn quant_q8_rows_with_mid(
        &self,
        xa: u64,
        x_stride: u64,
        nrows: u32,
        cols: u32,
        in_need_sum: bool,
        mid_rows: u32,
        mid_cols: u32,
        mid_need_sum: bool,
    ) -> Result<((u64, u64, u64), (u64, u64, u64))> {
        let nq0 = (nrows as usize * cols as usize).div_ceil(4).div_ceil(4) * 4;
        let nd0 = (nrows as usize * (cols as usize / 32)).div_ceil(4) * 4;
        let d0_tot = if in_need_sum { nd0 * 2 } else { nd0 };
        let nq1 = (mid_rows as usize * mid_cols as usize).div_ceil(4).div_ceil(4) * 4;
        let nd1 = (mid_rows as usize * (mid_cols as usize / 32)).div_ceil(4) * 4;
        let d1_tot = if mid_need_sum { nd1 * 2 } else { nd1 };
        let mut g = self.q8_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_none_or(|(q, d)| q.len() < nq0 + nq1 || d.len() < d0_tot + d1_tot) {
            *g = Some((self.alloc_u32((nq0 + nq1).max(1 << 20))?, self.alloc_f32((d0_tot + d1_tot).max(1 << 18))?));
        }
        let (q, d) = g.as_ref().expect("allocated above");
        let (qa0, da0) = (q.addr(), d.addr());
        let sa0 = if in_need_sum { da0 + (nd0 * 4) as u64 } else { 0u64 };
        let qa1 = qa0 + (nq0 * 4) as u64;
        let da1 = da0 + (d0_tot * 4) as u64;
        let sa1 = if mid_need_sum { da1 + (nd1 * 4) as u64 } else { 0u64 };
        let warps = nrows as u64 * (cols / 32) as u64;
        let blocks = u32::try_from(warps.div_ceil(8)).map_err(|_| anyhow!("quant_q8: terlalu besar"))?;
        launch_k!(self, "quant_q8_32", cfg1(blocks, 256), |b| {
            b.arg(&xa).arg(&x_stride).arg(&qa0).arg(&da0).arg(&sa0).arg(&nrows).arg(&cols);
        });
        Ok(((qa0, da0, sa0), (qa1, da1, sa1)))
    }

    /// Fused SwiGLU + Q8_1 quantization directly from `gate` & `up` into `q8_scratch`.
    fn swiglu_to_q8_rows(
        &self,
        gate: u64,
        up: u64,
        nrows: u32,
        cols: u32,
        limit: f32,
        need_sum: bool,
    ) -> Result<(u64, u64, u64)> {
        let nq = (nrows as usize * cols as usize).div_ceil(4);
        let nd = nrows as usize * (cols as usize / 32);
        let need_d = if need_sum { nd * 2 } else { nd };
        let mut g = self.q8_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_none_or(|(q, d)| q.len() < nq || d.len() < need_d) {
            *g = Some((self.alloc_u32(nq.max(1 << 20))?, self.alloc_f32(need_d.max(1 << 18))?));
        }
        let (q, d) = g.as_ref().expect("allocated above");
        let (qa, da) = (q.addr(), d.addr());
        let sa = if need_sum { da + (nd * 4) as u64 } else { 0u64 };
        let warps = nrows as u64 * (cols / 32) as u64;
        let blocks = u32::try_from(warps.div_ceil(8)).map_err(|_| anyhow!("swiglu_to_q8: terlalu besar"))?;
        launch_k!(self, "swiglu_to_q8_32", cfg1(blocks, 256), |b| {
            b.arg(&gate).arg(&up).arg(&qa).arg(&da).arg(&sa).arg(&nrows).arg(&cols).arg(&limit);
        });
        Ok((qa, da, sa))
    }

    /// `y_t = W x_t` for `n` tokens: x_t at `x + t*x_stride`, y_t at `y + t*y_stride` (floats).
    /// Q6_K and dense (F32/F16/BF16) matrices are read once per group of up to `MAX_MV_BATCH`
    /// tokens; other types fall back to one launch per token.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec_rows(
        &self,
        w: &CudaSlice<u8>,
        off: usize,
        t: GgmlType,
        rows: u32,
        cols: u32,
        x: &impl DevAddr,
        x_stride: usize,
        y: &impl DevAddr,
        y_stride: usize,
        n: usize,
    ) -> Result<()> {
        let (xa, ya) = (x.addr(), y.addr());
        let mma = match t {
            GgmlType::Q6K if cols % 256 == 0 => Some("mm_q6_k_tc"),
            GgmlType::BF16 if cols % 128 == 0 && off % 16 == 0 && rows >= mma_min_bf16_rows() => Some("mm_bf16_tc"),
            // F16 here is mostly Q8_0 widened on upload (the MTP block, pack_tensors): prefill
            // batches take the generic f16 GEMM (CMOD_MMA_F16=0 keeps the exact batched matvec).
            GgmlType::F16 if !mma_f16_on() => None,
            GgmlType::F16 if cols % 128 == 0 && off % 16 == 0 && f16_tc_on() => Some("mm_f16_tc"),
            GgmlType::F32 | GgmlType::BF16 | GgmlType::Q6K => None,
            _ if cols % 128 == 0 => gen_quant(t).and_then(|g| g.mma).map(|m| m.0),
            _ => None,
        };
        // Few rows, long rows: too few blocks to fill the GPU, so K is split over the grid as well.
        if mma == Some("mm_bf16_tc") && self.has_mma && n >= MMA_MIN_TOK && xa % 16 == 0 && x_stride % 4 == 0
            && rows <= SPLITK_MAX_ROWS && cols >= 1024 && splitk_on()
        {
            let nsplit = (cols / 512).clamp(2, 16);
            let kc = cols.div_ceil(nsplit).div_ceil(128) * 128;
            let nsplit = cols.div_ceil(kc);
            let need = nsplit as usize * n * rows as usize;
            let mut guard = self.splitk_part.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_none_or(|b| b.len() < need) {
                *guard = Some(self.alloc_f32(need.max(1 << 20))?);
            }
            let part = guard.as_ref().expect("allocated above");
            let (xs, offu, nt) = (x_stride as u64, off as u64, n as u32);
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(64), n.div_ceil(MMA_TILE_TOK) as u32, nsplit),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            launch_k!(self, "mm_bf16_tc_splitk", cfg, |b| {
                b.arg(w).arg(&xa).arg(&xs).arg(part).arg(&rows).arg(&cols).arg(&offu).arg(&nt).arg(&kc);
            });
            let (ys, total) = (y_stride as u64, rows * nt);
            launch_k!(self, "mm_splitk_sum", cfg1(total.div_ceil(256), 256), |b| {
                b.arg(part).arg(&ya).arg(&ys).arg(&rows).arg(&nt).arg(&nsplit);
            });
            return Ok(());
        }
        if let Some((_, needs_sum)) = Self::mmq8_kind(t, cols, off).filter(|_| self.has_mma && n >= MMA_MIN_TOK) {
            let nt = n as u32;
            let (qa, da, sa) = self.quant_q8_rows(xa, x_stride as u64, nt, cols, needs_sum)?;
            return self.launch_mmq8_dense(w, off, t, rows, cols, qa, da, sa, ya, y_stride, nt);
        }
        // Decode / MTP verify (1..=4 rows): DP4A int8 matvec (2 rows/warp) for Q4_K/Q5_K on small-L2 GPUs (or forced).
        let use_dp4a_dense = match dp4a_mode() {
            Dp4aMode::Off => false,
            Dp4aMode::Force => rows >= 1024,
            Dp4aMode::Auto => self.l2_bytes < (24 << 20)
                && matches!(t, GgmlType::Q4K | GgmlType::Q5K)
                && rows >= 4096,
        };
        if (1..=4).contains(&n) && self.has_mma && use_dp4a_dense
            && (!matches!(t, GgmlType::Q4K | GgmlType::Q5K) || off % 4 == 0)
        {
            if let Some((qname, need_sum)) = Self::mmq8_kind(t, cols, off) {
                let (qa, da, sa) = self.quant_q8_rows(xa, x_stride as u64, n as u32, cols, need_sum)?;
                let kname = format!("mvq_dp4a_{qname}_b{n}");
                let (offu, ysu) = (off as u64, y_stride as u64);
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(2 * ROWS_PER_BLOCK).max(1), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch_k!(self, &kname, cfg, |b| {
                    b.arg(w).arg(&qa).arg(&da).arg(&sa).arg(&ya).arg(&ysu).arg(&rows).arg(&cols).arg(&offu);
                });
                return Ok(());
            }
        }
        if let Some(kname) = mma.filter(|_| self.has_mma && n >= MMA_MIN_TOK && xa % 16 == 0 && x_stride % 4 == 0) {
            let f = self.func(kname)?;
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(64), n.div_ceil(MMA_TILE_TOK) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (xs, ys, offu, nt) = (x_stride as u64, y_stride as u64, off as u64, n as u32);
            let mut b = self.stream.launch_builder(f);
            b.arg(w).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
            return unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {kname} gagal: {e:?}"));
        }
        // F32 (router, shared-expert gate) over a prompt chunk: tiled FP32 GEMM, x read once per tile
        if t == GgmlType::F32 && n >= MMA_MIN_TOK && cols % 4 == 0 && off % 16 == 0 && xa % 16 == 0
            && x_stride % 4 == 0 && f32_gemm_on()
        {
            let (xs, ys, offu, nt) = (x_stride as u64, y_stride as u64, off as u64, n as u32);
            if rows <= 8 {
                let cfg = LaunchConfig {
                    grid_dim: (nt.div_ceil(4), rows, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch_k!(self, "mm_f32_simt_thin", cfg, |b| {
                    b.arg(w).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
                });
            } else if rows >= 64 && nt >= 64 && cols % 16 == 0 {
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(64), nt.div_ceil(64), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch_k!(self, "mm_f32_simt_64x64", cfg, |b| {
                    b.arg(w).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
                });
            } else {
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(32), nt.div_ceil(32), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch_k!(self, "mm_f32_simt", cfg, |b| {
                    b.arg(w).arg(&xa).arg(&xs).arg(&ya).arg(&ys).arg(&rows).arg(&cols).arg(&offu).arg(&nt);
                });
            }
            return Ok(());
        }
        let tuned_q = tuned_kq(t).filter(|_| {
            t != GgmlType::Q6K && cols % tuned_kq_col_align(t) == 0 && off % 2 == 0
                && xa % 16 == 0 && x_stride % 4 == 0
        });
        let kind: Option<(&str, LaunchConfig)> = if let Some(sh) = q4k_shape(rows, cols).filter(|_| t == GgmlType::Q4K && tuned_q.is_some()) {
            Some(sh)
        } else if let Some(cfg) = q8_0_wide_cfg(rows, cols).filter(|_| t == GgmlType::Q8_0 && tuned_q.is_some()) {
            Some(("q8_0_wide", cfg))
        } else if t == GgmlType::Q6K || tuned_q.is_some() {
            Some((
                tuned_q.unwrap_or("q6_k"),
                LaunchConfig {
                    grid_dim: (rows.div_ceil(ROWS_PER_BLOCK).max(1), 1, 1),
                    block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                },
            ))
        } else if x_stride % 4 == 0 && xa % 16 == 0 {
            Self::dense_vec_kernel(t, rows, cols, off).map(|(name, cfg)| (name.trim_start_matches("matvec_"), cfg))
        } else {
            None
        };
        let mut t0 = 0usize;
        while t0 < n {
            // wide batches (prefill chunks) read the weights once per 32 / 16 tokens
            let rem = n - t0;
            let nb = if rem >= 32 { 32 } else if rem >= 16 { 16 } else { rem.min(MAX_MV_BATCH) };
            let (xt, yt) = (xa + (t0 * x_stride * 4) as u64, ya + (t0 * y_stride * 4) as u64);
            match kind {
                Some((k, cfg)) if nb >= 2 => {
                    let r2 = k == "q6_k" && q6k_r2_ok(nb, off as u64, xt, x_stride as u64, self.l2_bytes);
                    let name = if r2 { format!("matvec_q6_k_r2_b{nb}") } else { format!("matvec_{k}_b{nb}") };
                    let cfg = if r2 {
                        LaunchConfig { grid_dim: (rows.div_ceil(2 * ROWS_PER_BLOCK).max(1), 1, 1), ..cfg }
                    } else {
                        cfg
                    };
                    let f = self.funcs.get(name.as_str()).ok_or_else(|| anyhow!("kernel {name} tidak terdaftar"))?;
                    let (xs, ys, offu) = (x_stride as u64, y_stride as u64, off as u64);
                    let mut b = self.stream.launch_builder(f);
                    b.arg(w).arg(&xt).arg(&xs).arg(&yt).arg(&ys).arg(&rows).arg(&cols).arg(&offu);
                    unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {name} gagal: {e:?}"))?;
                }
                _ => {
                    // Generic 2-token batched fallback for every other GGML quant type (IQ4_XS, MXFP4, ...).
                    let g2 = gen_quant(t).filter(|_| cols % 8 == 0);
                    let mut i = 0usize;
                    while i < nb {
                        if let Some(g) = g2.filter(|_| i + 2 <= nb) {
                            let (x2, y2) = (xt + (i * x_stride * 4) as u64, yt + (i * y_stride * 4) as u64);
                            let (xs, ys, offu) = (x_stride as u64, y_stride as u64, off as u64);
                            let cfg = LaunchConfig {
                                grid_dim: (rows.div_ceil(ROWS_PER_BLOCK).max(1), 1, 1),
                                block_dim: (32 * ROWS_PER_BLOCK, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            launch_k!(self, g.mv_b2, cfg, |b| {
                                b.arg(w).arg(&x2).arg(&xs).arg(&y2).arg(&ys).arg(&rows).arg(&cols).arg(&offu);
                            });
                            i += 2;
                        } else {
                            let xi = At(xt + (i * x_stride * 4) as u64);
                            let yi = At(yt + (i * y_stride * 4) as u64);
                            self.launch_matvec(w, off, t, rows, cols, &xi, &yi)?;
                            i += 1;
                        }
                    }
                }
            }
            t0 += nb;
        }
        Ok(())
    }

    fn elem_cfg(len: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (len.div_ceil(ELEM_BLOCK).max(1), 1, 1),
            block_dim: (ELEM_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Queues every `top-K` expert FFN of one MoE layer: `out = Σ weight_i · down_i(act(gate_i·x, up_i·x))`.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_experts(
        &self,
        st: &DeviceState,
        moe_in: &impl DevAddr,
        experts: &[(usize, SlotTensorOffsets, f32)],
        moe_out: &impl DevAddr,
        embd: u32,
        use_swiglu: bool,
        clamp_limit: f32,
    ) -> Result<()> {
        let oa = moe_out.addr();
        launch_elem!(self, "zero_buf", embd, |b| {
            b.arg(&oa).arg(&embd);
        });
        for &(slot_idx, offsets, weight) in experts {
            let slot = st
                .slots
                .get(slot_idx)
                .ok_or_else(|| anyhow!("slot {slot_idx} di luar jangkauan VRAM pool"))?;
            let (down_off, down, ff) = match offsets {
                SlotTensorOffsets::FusedGateUp { gate_up_offset, gate_up, down_offset, down } => {
                    let half_ff = gate_up.rows / 2;
                    self.launch_matvec(slot, gate_up_offset, gate_up.ggml_type, gate_up.rows, gate_up.cols, moe_in, &st.gate_up_buf)?;
                    if use_swiglu {
                        launch_elem!(self, "swiglu_fused", half_ff, |b| {
                            b.arg(&st.gate_up_buf).arg(&st.hidden_buf).arg(&half_ff).arg(&clamp_limit);
                        });
                    } else {
                        launch_elem!(self, "geglu_fused", half_ff, |b| {
                            b.arg(&st.gate_up_buf).arg(&st.hidden_buf).arg(&half_ff);
                        });
                    }
                    (down_offset, down, half_ff)
                }
                SlotTensorOffsets::SplitGateUp { gate_offset, gate, up_offset, up, down_offset, down } => {
                    let ff = gate.rows;
                    self.launch_matvec(slot, gate_offset, gate.ggml_type, gate.rows, gate.cols, moe_in, &st.gate_up_buf)?;
                    self.launch_matvec(slot, up_offset, up.ggml_type, up.rows, up.cols, moe_in, &st.hidden_buf)?;
                    // In-place: each thread reads gate[i]/up[i] before writing hidden[i].
                    if use_swiglu {
                        launch_elem!(self, "swiglu_separate", ff, |b| {
                            b.arg(&st.gate_up_buf).arg(&st.hidden_buf).arg(&st.hidden_buf).arg(&ff).arg(&clamp_limit);
                        });
                    } else {
                        launch_elem!(self, "geglu_separate", ff, |b| {
                            b.arg(&st.gate_up_buf).arg(&st.hidden_buf).arg(&st.hidden_buf).arg(&ff);
                        });
                    }
                    (down_offset, down, ff)
                }
            };
            let _ = ff;
            self.launch_matvec(slot, down_off, down.ggml_type, down.rows, down.cols, &st.hidden_buf, &st.expert_out_buf)?;
            launch_elem!(self, "weighted_accum", embd, |b| {
                b.arg(&oa).arg(&st.expert_out_buf).arg(&embd).arg(&weight);
            });
        }
        Ok(())
    }

    /// Runs one quantized `matvec` from a device slot (used for kernel verification).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_from_slot(
        &self,
        slot_idx: usize,
        weight_byte_offset: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if x.len() != cols || out.len() != rows {
            bail!("CUDA matvec dim mismatch");
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ok_a = cols <= self.max_embd && rows <= self.max_ff * 2;
        let ok_b = cols <= self.max_ff && rows <= self.max_embd;
        if !ok_a && !ok_b {
            bail!("CUDA scratch buffer terlalu kecil (rows={rows}, cols={cols})");
        }
        let DeviceState { slots, x_buf, gate_up_buf, hidden_buf, expert_out_buf, .. } = &mut *st;
        let (in_buf, out_buf) = if ok_a { (x_buf, gate_up_buf) } else { (hidden_buf, expert_out_buf) };
        self.stream
            .memcpy_htod(x, &mut in_buf.slice_mut(0..cols))
            .map_err(|e| anyhow!("H2D x gagal: {e:?}"))?;
        let slot = slots.get(slot_idx).ok_or_else(|| anyhow!("slot {slot_idx} di luar jangkauan"))?;
        self.launch_matvec(slot, weight_byte_offset, ggml_type, rows as u32, cols as u32, in_buf, out_buf)?;
        self.stream
            .memcpy_dtoh(&out_buf.slice(0..rows), out)
            .map_err(|e| anyhow!("D2H y gagal: {e:?}"))?;
        self.stream.synchronize().context("sync stream")?;
        Ok(())
    }

    /// Standalone helper: full `top-K` expert layer from host `x` to host `out` (GeGLU).
    pub fn exec_moe_layer_fused(
        &self,
        x: &[f32],
        experts: &[(usize, SlotTensorOffsets, f32)],
        out: &mut [f32],
    ) -> Result<()> {
        self.exec_moe_layer_with_act(x, experts, out, false, 0.0)
    }

    pub fn exec_moe_layer_with_act(
        &self,
        x: &[f32],
        experts: &[(usize, SlotTensorOffsets, f32)],
        out: &mut [f32],
        use_swiglu: bool,
        clamp_limit: f32,
    ) -> Result<()> {
        let embd = x.len();
        if out.len() != embd || embd > self.max_embd {
            bail!("exec_moe_layer_fused dim mismatch: embd={embd} max={}", self.max_embd);
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.stream
            .memcpy_htod(x, &mut st.x_buf.slice_mut(0..embd))
            .map_err(|e| anyhow!("H2D x gagal: {e:?}"))?;
        self.enqueue_experts(&st, &st.x_buf, experts, &st.layer_out_buf, embd as u32, use_swiglu, clamp_limit)?;
        self.stream
            .memcpy_dtoh(&st.layer_out_buf.slice(0..embd), out)
            .map_err(|e| anyhow!("D2H out gagal: {e:?}"))?;
        self.stream.synchronize().context("sync stream")?;
        Ok(())
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
}

fn cfg1(grid: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.max(1), 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// Grid with `x` blocks of `block` threads and `y` batch rows.
fn cfg2(x: u32, y: u32, block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (x.max(1), y.max(1), 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

/// Engine-level primitives (non-expert kernels + buffer helpers) used by the CUDA qwen4exp engine.
/// All kernels are queued on the device's stream; nothing synchronises until a `dtoh_*`/`synchronize`.
/// Head-splits the attention scratch holds: 64 for one row (`attn_split`), or rows × splits of a
/// batched prompt chunk (`gqa_attention_rows`).
const ATTN_PARTIAL_SPLITS: u32 = 256;

/// Buffers are passed by device address (`DevAddr`): a whole `CudaSlice` or `at(buf, offset)`.
/// `*_rows` variants process `rows` contiguous token rows in one launch.
#[allow(clippy::too_many_arguments)]
impl CudaMoeDevice {
    /// Allocates the attention scratch for `n_heads` heads of `head_dim` now, so attention never
    /// allocates later (an allocation must not happen inside a graph capture).
    pub fn reserve_attn_partial(&self, n_heads: u32, head_dim: u32) -> Result<()> {
        let need = (n_heads * ATTN_PARTIAL_SPLITS * (head_dim + 2)) as usize;
        let mut guard = self.attn_partial.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|b| b.len() < need) {
            *guard = Some(self.alloc_f32(need)?);
        }
        drop(guard);
        let mut qg = self.q8_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if qg.is_none() {
            *qg = Some((self.alloc_u32(1 << 20)?, self.alloc_f32(1 << 18)?));
        }
        Ok(())
    }

    /// Starts capturing this device's stream into a CUDA graph: the work queued until
    /// `capture_end_launch` is recorded, not run. Only kernel launches (and copies between
    /// device buffers) may be queued meanwhile: no host sync, no allocation.
    pub fn capture_begin(&self) -> Result<()> {
        use cudarc::driver::sys;
        self.stream.context().bind_to_thread().map_err(|e| anyhow!("bind context: {e:?}"))?;
        // SAFETY: valid stream; RELAXED leaves other threads' CUDA calls alone.
        cu_check(
            unsafe { sys::cuStreamBeginCapture_v2(self.stream.cu_stream(), sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) },
            "cuStreamBeginCapture",
        )
    }

    /// Replays an already-instantiated CUDA graph for `key` with zero capture/update overhead.
    /// Returns `Ok(true)` if cached and launched, `Ok(false)` if not yet captured.
    pub fn launch_cached_graph(&self, key: u64) -> Result<bool> {
        use cudarc::driver::sys;
        let graphs = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(exec) = graphs.get(&key) else {
            return Ok(false);
        };
        let st = self.stream.cu_stream();
        // SAFETY: live exec on this device's stream; caller guarantees every kernel argument is identical.
        cu_check(unsafe { sys::cuGraphLaunch(exec.0, st) }, "cuGraphLaunch(cached)")?;
        Ok(true)
    }

    /// Ends the capture and runs it: the captured graph updates the instantiated graph stored
    /// under `key` (or replaces it when the update is refused, e.g. a different set of kernels),
    /// which is then launched on the stream. Replaying a graph skips most of the per-kernel launch
    /// gap (~0.9 us per kernel on an RTX 3090, little on Blackwell).
    pub fn capture_end_launch(&self, key: u64) -> Result<()> {
        use cudarc::driver::sys;
        let st = self.stream.cu_stream();
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        // SAFETY: the stream is capturing (capture_begin); `graph` receives the new graph.
        cu_check(unsafe { sys::cuStreamEndCapture(st, &mut graph) }, "cuStreamEndCapture")?;
        if graph.is_null() {
            bail!("capture menghasilkan graph kosong");
        }
        let res = (|| -> Result<()> {
            let mut graphs = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            let updated = match graphs.get(&key) {
                Some(exec) => {
                    // SAFETY: zeroed is a valid CUgraphExecUpdateResultInfo (plain C struct).
                    let mut info: sys::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
                    // SAFETY: live exec and graph; launches already queued keep their old parameters.
                    let r = unsafe { sys::cuGraphExecUpdate_v2(exec.0, graph, &mut info) };
                    r == sys::CUresult::CUDA_SUCCESS
                }
                None => false,
            };
            if !updated {
                let mut exec: sys::CUgraphExec = std::ptr::null_mut();
                // SAFETY: valid graph; `exec` receives the instantiated graph.
                let mut r = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                if r == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY && !graphs.is_empty() {
                    // VRAM is nearly full (expert slots take what is left): drop every cached exec
                    // and retry. Queued launches of those execs complete first.
                    tracing::warn!(cached = graphs.len(), "cuGraphInstantiate OOM: cache graph dikosongkan");
                    let _ = self.stream.synchronize();
                    graphs.clear();
                    exec = std::ptr::null_mut();
                    // SAFETY: as above.
                    r = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
                }
                cu_check(r, "cuGraphInstantiate")?;
                graphs.insert(key, GraphExec(exec));
            }
            let exec = graphs.get(&key).expect("present above");
            // SAFETY: live exec on this device's stream.
            cu_check(unsafe { sys::cuGraphLaunch(exec.0, st) }, "cuGraphLaunch")
        })();
        // SAFETY: the exec keeps its own copy; the captured graph is no longer needed.
        unsafe {
            sys::cuGraphDestroy(graph);
        }
        res
    }

    /// Ends a capture after an error while queuing, discarding what was captured.
    pub fn capture_abort(&self) {
        use cudarc::driver::sys;
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        // SAFETY: ends this stream's capture (if any) and frees the partial graph.
        unsafe {
            if sys::cuStreamEndCapture(self.stream.cu_stream(), &mut graph) == sys::CUresult::CUDA_SUCCESS && !graph.is_null() {
                sys::cuGraphDestroy(graph);
            }
        }
    }

    pub fn alloc_f32(&self, n: usize) -> Result<CudaSlice<f32>> {
        self.stream.alloc_zeros::<f32>(n.max(1)).map_err(|e| anyhow!("alokasi f32[{n}] gagal: {e:?}"))
    }
    pub fn alloc_u8(&self, n: usize) -> Result<CudaSlice<u8>> {
        self.stream.alloc_zeros::<u8>(n.max(1)).map_err(|e| anyhow!("alokasi u8[{n}] gagal: {e:?}"))
    }
    pub fn alloc_u16(&self, n: usize) -> Result<CudaSlice<u16>> {
        self.stream.alloc_zeros::<u16>(n.max(1)).map_err(|e| anyhow!("alokasi u16[{n}] gagal: {e:?}"))
    }
    pub fn alloc_u32(&self, n: usize) -> Result<CudaSlice<u32>> {
        self.stream.alloc_zeros::<u32>(n.max(1)).map_err(|e| anyhow!("alokasi u32[{n}] gagal: {e:?}"))
    }
    pub fn upload_u8(&self, data: &[u8]) -> Result<CudaSlice<u8>> {
        self.stream.clone_htod(data).map_err(|e| anyhow!("upload {} B ke GPU gagal: {e:?}", data.len()))
    }
    pub fn upload_u32(&self, data: &[u32]) -> Result<CudaSlice<u32>> {
        self.stream.clone_htod(data).map_err(|e| anyhow!("upload u32[{}] ke GPU gagal: {e:?}", data.len()))
    }
    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        self.stream.clone_htod(data).map_err(|e| anyhow!("upload f32[{}] ke GPU gagal: {e:?}", data.len()))
    }
    fn bind(&self) -> Result<()> {
        // Raw driver calls use whatever context is current on this thread; with one context per
        // GPU that may be another card's, so bind ours first.
        self.stream.context().bind_to_thread().map_err(|e| anyhow!("bind CUDA context gagal: {e:?}"))
    }
    /// Copies `src` to device address `dst` and waits for completion (the caller guarantees the
    /// destination range is inside a live buffer).
    pub fn htod_f32(&self, src: &[f32], dst: &impl DevAddr) -> Result<()> {
        self.htod_raw(src, dst.addr())
    }
    pub fn htod_u32(&self, src: &[u32], dst: &impl DevAddr) -> Result<()> {
        self.htod_raw(src, dst.addr())
    }
    pub fn htod_u8_at(&self, src: &[u8], dst: u64) -> Result<()> {
        self.htod_raw(src, dst)
    }
    pub fn htod_u8_async(&self, src: &[u8], dst: &impl DevAddr) -> Result<()> {
        self.htod_raw_async(src, dst.addr())
    }
    pub fn htod_u16_async(&self, src: &[u16], dst: &impl DevAddr) -> Result<()> {
        self.htod_raw_async(src, dst.addr())
    }
    fn htod_raw_async<T: cudarc::driver::DeviceRepr>(&self, src: &[T], dst: u64) -> Result<()> {
        use cudarc::driver::result;
        if src.is_empty() {
            return Ok(());
        }
        self.bind()?;
        unsafe { result::memcpy_htod_async(dst, src, self.stream.cu_stream()) }.map_err(|e| anyhow!("H2D gagal: {e:?}"))
    }
    pub fn dtoh_u8_async(&self, src: &impl DevAddr, out: &mut [u8]) -> Result<()> {
        self.dtoh_raw_async(src.addr(), out)
    }
    pub fn dtoh_u16_async(&self, src: &impl DevAddr, out: &mut [u16]) -> Result<()> {
        self.dtoh_raw_async(src.addr(), out)
    }
    fn dtoh_raw_async<T: cudarc::driver::DeviceRepr>(&self, src: u64, out: &mut [T]) -> Result<()> {
        use cudarc::driver::result;
        if out.is_empty() {
            return Ok(());
        }
        self.bind()?;
        unsafe { result::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }.map_err(|e| anyhow!("D2H gagal: {e:?}"))
    }
    /// Releases the device expert slot pool (used after packed per-layer preload succeeds,
    /// freeing ~205 MB VRAM per GPU for vision / KV headroom).
    pub fn release_slots(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.slots.clear();
        st.slots.shrink_to_fit();
        st.resident.clear();
        st.resident.shrink_to_fit();
    }
    fn htod_raw<T: cudarc::driver::DeviceRepr>(&self, src: &[T], dst: u64) -> Result<()> {
        use cudarc::driver::result;
        if src.is_empty() {
            return Ok(());
        }
        self.bind()?;
        unsafe { result::memcpy_htod_async(dst, src, self.stream.cu_stream()) }.map_err(|e| anyhow!("H2D gagal: {e:?}"))?;
        self.stream.synchronize().context("sync stream")
    }
    /// Copies `out.len()` floats from device address `src` and waits for completion.
    pub fn dtoh_f32(&self, src: &impl DevAddr, out: &mut [f32]) -> Result<()> {
        self.dtoh_raw(src.addr(), out)
    }
    pub fn dtoh_u32(&self, src: &impl DevAddr, out: &mut [u32]) -> Result<()> {
        self.dtoh_raw(src.addr(), out)
    }
    fn dtoh_raw<T: cudarc::driver::DeviceRepr>(&self, src: u64, out: &mut [T]) -> Result<()> {
        use cudarc::driver::result;
        if out.is_empty() {
            return Ok(());
        }
        self.bind()?;
        unsafe { result::memcpy_dtoh_async(out, src, self.stream.cu_stream()) }.map_err(|e| anyhow!("D2H gagal: {e:?}"))?;
        self.stream.synchronize().context("sync stream")
    }
    /// Queues a copy of `n` elements from device address `src` into `dst[off..off+n]`; no sync.
    /// The host buffer must not be touched until the stream (or a recorded event) passes it.
    pub fn dtoh_pinned_async<T: cudarc::driver::DeviceRepr>(&self, src: &impl DevAddr, dst: &PinnedBuf<T>, off: usize,
                                                           n: usize) -> Result<()> {
        use cudarc::driver::result;
        if n == 0 {
            return Ok(());
        }
        if off + n > dst.len {
            bail!("dtoh_pinned_async: {off}+{n} > {}", dst.len);
        }
        self.bind()?;
        // SAFETY: in bounds (checked above); the engine waits for the copy before reading or
        // dropping the buffer.
        let out = unsafe { std::slice::from_raw_parts_mut(dst.ptr.add(off), n) };
        unsafe { result::memcpy_dtoh_async(out, src.addr(), self.stream.cu_stream()) }.map_err(|e| anyhow!("D2H gagal: {e:?}"))
    }
    /// Queues a copy of `src[off..off+n]` to device address `dst`; no sync.
    pub fn htod_pinned_async<T: cudarc::driver::DeviceRepr>(&self, src: &PinnedBuf<T>, off: usize, n: usize,
                                                           dst: &impl DevAddr) -> Result<()> {
        use cudarc::driver::result;
        if n == 0 {
            return Ok(());
        }
        if off + n > src.len {
            bail!("htod_pinned_async: {off}+{n} > {}", src.len);
        }
        self.bind()?;
        let inp = unsafe { std::slice::from_raw_parts(src.ptr.add(off) as *const T, n) };
        unsafe { result::memcpy_htod_async(dst.addr(), inp, self.stream.cu_stream()) }.map_err(|e| anyhow!("H2D gagal: {e:?}"))
    }
    /// Page-locked host buffer usable by every GPU's context (zero-filled).
    pub fn alloc_pinned<T: cudarc::driver::DeviceRepr>(&self, n: usize) -> Result<PinnedBuf<T>> {
        use cudarc::driver::{result, sys};
        self.bind()?;
        let bytes = n.max(1) * std::mem::size_of::<T>();
        let ptr = unsafe { result::malloc_host(bytes, sys::CU_MEMHOSTALLOC_PORTABLE) }
            .map_err(|e| anyhow!("alokasi pinned host gagal: {e:?}"))? as *mut T;
        unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, bytes) };
        Ok(PinnedBuf { ptr, len: n })
    }
    /// Marks the current end of this GPU's queue.
    pub fn record_event(&self) -> Result<cudarc::driver::CudaEvent> {
        self.stream
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(|e| anyhow!("record event gagal: {e:?}"))
    }
    /// Makes this GPU's queue wait for `ev` (possibly recorded on another GPU); host does not block.
    pub fn wait_event(&self, ev: &cudarc::driver::CudaEvent) -> Result<()> {
        self.stream.wait(ev).map_err(|e| anyhow!("wait event gagal: {e:?}"))
    }
    /// Synchronizes this GPU's CUDA stream.
    pub fn sync_stream(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("stream synchronize gagal: {e:?}"))
    }
    /// Enables direct CUDA P2P access from `self` to `peer` if hardware supports it.
    pub fn try_enable_peer_access(&self, peer: &CudaMoeDevice) -> bool {
        use cudarc::driver::sys;
        let mut can = 0i32;
        let ok = unsafe {
            sys::cuDeviceCanAccessPeer(
                &mut can,
                self.stream.context().ordinal() as i32,
                peer.stream.context().ordinal() as i32,
            )
        };
        if ok != sys::CUresult::CUDA_SUCCESS || can == 0 {
            return false;
        }
        if self.bind().is_err() {
            return false;
        }
        let r = unsafe { sys::cuCtxEnablePeerAccess(peer.stream.context().cu_ctx(), 0) };
        matches!(
            r,
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        )
    }
    /// Asynchronous GPU-to-GPU copy via CUDA P2P on `self`'s stream.
    pub fn memcpy_peer_async(
        &self,
        dst_dev: &CudaMoeDevice,
        dst_addr: u64,
        src_addr: u64,
        bytes: usize,
    ) -> Result<()> {
        use cudarc::driver::sys;
        if bytes == 0 {
            return Ok(());
        }
        self.bind()?;
        let r = unsafe {
            sys::cuMemcpyPeerAsync(
                dst_addr,
                dst_dev.stream.context().cu_ctx(),
                src_addr,
                self.stream.context().cu_ctx(),
                bytes,
                self.stream.cu_stream(),
            )
        };
        if r != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyPeerAsync gagal: {r:?}");
        }
        Ok(())
    }
    /// Queues a device-to-device copy of `n` floats (same GPU); no sync.
    pub fn dtod_f32(&self, dst: &impl DevAddr, src: &impl DevAddr, n: usize) -> Result<()> {
        use cudarc::driver::result;
        if n == 0 {
            return Ok(());
        }
        self.bind()?;
        unsafe { result::memcpy_dtod_async(dst.addr(), src.addr(), n * 4, self.stream.cu_stream()) }
            .map_err(|e| anyhow!("D2D gagal: {e:?}"))
    }
    pub fn zero_f32(&self, buf: &mut CudaSlice<f32>) -> Result<()> {
        self.stream.memset_zeros(buf).map_err(|e| anyhow!("memset gagal: {e:?}"))
    }
    pub fn zero_u16(&self, buf: &mut CudaSlice<u16>) -> Result<()> {
        self.stream.memset_zeros(buf).map_err(|e| anyhow!("memset gagal: {e:?}"))
    }
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().context("sync stream")
    }

    pub fn embed_q8_0(&self, embd: &CudaSlice<u8>, out: &impl DevAddr, tok_id: u32, cols: u32, scale: f32) -> Result<()> {
        let oa = out.addr();
        launch_k!(self, "embed_q8_0", Self::elem_cfg(cols), |b| {
            b.arg(embd).arg(&oa).arg(&tok_id).arg(&cols).arg(&scale);
        });
        Ok(())
    }
    pub fn embed_q6_k(&self, embd: &CudaSlice<u8>, out: &impl DevAddr, tok_id: u32, cols: u32, scale: f32) -> Result<()> {
        let oa = out.addr();
        launch_k!(self, "embed_q6_k", Self::elem_cfg(cols), |b| {
            b.arg(embd).arg(&oa).arg(&tok_id).arg(&cols).arg(&scale);
        });
        Ok(())
    }
    /// Dequantizes row `tok_id` of a token-embedding matrix (Q8_0 or Q6_K) into `out`.
    pub fn embed_row(&self, ty: GgmlType, embd: &CudaSlice<u8>, out: &impl DevAddr, tok_id: u32, cols: u32, scale: f32) -> Result<()> {
        match ty {
            GgmlType::Q8_0 => self.embed_q8_0(embd, out, tok_id, cols, scale),
            GgmlType::Q6K => self.embed_q6_k(embd, out, tok_id, cols, scale),
            other => {
                let g = gen_quant(other)
                    .filter(|_| cols % 8 == 0)
                    .ok_or_else(|| anyhow!("embedding bertipe {other:?} belum didukung kernel CUDA"))?;
                let oa = out.addr();
                launch_k!(self, g.embed, Self::elem_cfg(cols / 8), |b| {
                    b.arg(embd).arg(&oa).arg(&tok_id).arg(&cols).arg(&scale);
                });
                Ok(())
            }
        }
    }

    /// Whether `embed_rows` has a batched kernel for `(ty, cols)`.
    pub fn supports_embed_rows(ty: GgmlType, cols: u32) -> bool {
        matches!(ty, GgmlType::Q8_0 | GgmlType::Q6K) || (cols % 8 == 0 && gen_quant(ty).is_some())
    }

    /// Batched `embed_row` for `rows` tokens whose ids live in `tok_ids`: 1 launch instead of `rows`.
    /// Supports Q8_0, Q6_K (tuned) and every GGML type in `GEN_QUANT` (Q4_K, Q5_K, F16, BF16, ...).
    pub fn embed_rows(
        &self,
        ty: GgmlType,
        embd: &CudaSlice<u8>,
        out: &impl DevAddr,
        tok_ids: &impl DevAddr,
        cols: u32,
        scale: f32,
        rows: u32,
    ) -> Result<bool> {
        let (oa, ta) = (out.addr(), tok_ids.addr());
        match ty {
            GgmlType::Q8_0 | GgmlType::Q6K => {
                let kname = if ty == GgmlType::Q8_0 { "embed_q8_0_rows" } else { "embed_q6_k_rows" };
                launch_k!(self, kname, cfg2(cols.div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
                    b.arg(embd).arg(&oa).arg(&ta).arg(&cols).arg(&scale);
                });
                Ok(true)
            }
            other if cols % 8 == 0 => {
                let Some(g) = gen_quant(other) else { return Ok(false) };
                launch_k!(self, g.embed_rows, cfg2((cols / 8).div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
                    b.arg(embd).arg(&oa).arg(&ta).arg(&cols).arg(&scale);
                });
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// True if `embed_row` handles this type for rows of `cols` values.
    pub fn supports_embed(t: GgmlType, cols: u32) -> bool {
        matches!(t, GgmlType::Q8_0) || (t == GgmlType::Q6K && cols % 256 == 0) || (gen_quant(t).is_some() && cols % 8 == 0)
    }

    /// Dequantizes `nrows` rows of `cols` values (GGML type `t`, starting at byte `off` of `w`)
    /// into `out` as f32 with the generic kernels.
    pub fn dequant_rows(&self, t: GgmlType, w: &CudaSlice<u8>, off: u64, cols: u32, nrows: u32, out: &impl DevAddr) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let g = gen_quant(t).ok_or_else(|| anyhow!("dequant: tipe {t:?} tidak didukung"))?;
        if cols % 8 != 0 {
            bail!("dequant: cols={cols} bukan kelipatan 8");
        }
        let (wp, _guard) = w.device_ptr(&self.stream);
        let wa = wp + off;
        let oa = out.addr();
        let n = (cols / 8) * nrows;
        launch_k!(self, g.deq, Self::elem_cfg(n), |b| {
            b.arg(&wa).arg(&oa).arg(&cols).arg(&nrows);
        });
        Ok(())
    }
    pub fn hc_init(&self, src: &impl DevAddr, dst: &impl DevAddr, embd: u32, hc: u32) -> Result<()> {
        self.hc_init_rows(src, dst, embd, hc, 1)
    }
    pub fn hc_init_rows(&self, src: &impl DevAddr, dst: &impl DevAddr, embd: u32, hc: u32, rows: u32) -> Result<()> {
        let (sa, da) = (src.addr(), dst.addr());
        launch_k!(self, "hc_init_repeat", cfg2((embd * hc).div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&sa).arg(&da).arg(&embd).arg(&hc);
        });
        Ok(())
    }
    pub fn rmsnorm_grouped(&self, x: &impl DevAddr, w: &CudaSlice<u8>, w_off: u64, y: &impl DevAddr,
                           n_groups: u32, group_len: u32, eps: f32) -> Result<()> {
        self.rmsnorm_rows(x, w, w_off, y, n_groups, group_len, eps, 1)
    }
    /// `rows` contiguous rows of `n_groups` groups each, all sharing the `[n_groups, group_len]` weight.
    pub fn rmsnorm_rows(&self, x: &impl DevAddr, w: &CudaSlice<u8>, w_off: u64, y: &impl DevAddr,
                        n_groups: u32, group_len: u32, eps: f32, rows: u32) -> Result<()> {
        let threads = group_len.div_ceil(2).div_ceil(32).clamp(1, 32) * 32;
        let total = n_groups * rows;
        let (xa, ya) = (x.addr(), y.addr());
        launch_k!(self, "rmsnorm_grouped", cfg1(total, threads), |b| {
            b.arg(&xa).arg(w).arg(&w_off).arg(&ya).arg(&total).arg(&group_len).arg(&eps).arg(&n_groups);
        });
        Ok(())
    }
    pub fn silu_scale_inplace(&self, buf: &impl DevAddr, len: u32, scalar: f32) -> Result<()> {
        let ba = buf.addr();
        launch_k!(self, "silu_scale_inplace", Self::elem_cfg(len), |b| {
            b.arg(&ba).arg(&len).arg(&scalar);
        });
        Ok(())
    }
    pub fn hc_mix(&self, xn: &impl DevAddr, gate: &impl DevAddr, out: &impl DevAddr, embd: u32, hc: u32) -> Result<()> {
        self.hc_mix_rows(xn, gate, out, embd, hc, 1)
    }
    pub fn hc_mix_rows(&self, xn: &impl DevAddr, gate: &impl DevAddr, out: &impl DevAddr, embd: u32, hc: u32, rows: u32) -> Result<()> {
        let (xa, ga, oa) = (xn.addr(), gate.addr(), out.addr());
        launch_k!(self, "hc_mix_reduce", cfg2(embd.div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&xa).arg(&ga).arg(&oa).arg(&embd).arg(&hc);
        });
        Ok(())
    }
    pub fn hc_combine(&self, res_hc: &impl DevAddr, blk: &impl DevAddr, inject: &impl DevAddr, embd: u32, hc: u32) -> Result<()> {
        self.hc_combine_rows(res_hc, blk, inject, embd, hc, 1)
    }
    pub fn hc_combine_rows(&self, res_hc: &impl DevAddr, blk: &impl DevAddr, inject: &impl DevAddr, embd: u32, hc: u32,
                           rows: u32) -> Result<()> {
        let (ra, ba, ia) = (res_hc.addr(), blk.addr(), inject.addr());
        launch_k!(self, "hc_combine_add", cfg2((embd * hc).div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&ra).arg(&ba).arg(&ia).arg(&embd).arg(&hc);
        });
        Ok(())
    }
    /// `hc_combine_rows` and then `rmsnorm_rows` of the updated `res_hc` (`hc` groups of `embd`,
    /// weight group c for stream c) into `y`, in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_rmsnorm_rows(&self, res_hc: &impl DevAddr, blk: &impl DevAddr, inject: &impl DevAddr,
                                   embd: u32, hc: u32, w: &CudaSlice<u8>, w_off: u64, y: &impl DevAddr,
                                   eps: f32, rows: u32) -> Result<()> {
        let threads = embd.div_ceil(2).div_ceil(32).clamp(1, 32) * 32;
        let (ra, ba, ia, ya) = (res_hc.addr(), blk.addr(), inject.addr(), y.addr());
        launch_k!(self, "hc_combine_rmsnorm", cfg2(hc, rows, threads), |b| {
            b.arg(&ra).arg(&ba).arg(&ia).arg(&embd).arg(&hc).arg(w).arg(&w_off).arg(&ya).arg(&eps);
        });
        Ok(())
    }

    /// `silu_scale_inplace(lo, scale)`, the up matvec (`rows = hc*embd`, `cols`) and `hc_mix_rows`
    /// in one launch: `out[t][i] = (1/hc) Σ_c xn[t][c*embd+i] σ(up[c*embd+i] · silu(lo[t]·scale))`.
    /// Returns false (nothing queued) when the type or layout has no fused kernel; `lo` is left
    /// unchanged either way.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix_rows(&self, w: &CudaSlice<u8>, w_off: u64, t: GgmlType, cols: u32, lo: &impl DevAddr,
                          scale: f32, xn: &impl DevAddr, out: &impl DevAddr, embd: u32, hc: u32,
                          rows: u32) -> Result<bool> {
        let name = match t {
            GgmlType::F32 => "hc_up_mix_f32",
            GgmlType::F16 => "hc_up_mix_f16",
            GgmlType::BF16 => "hc_up_mix_bf16",
            GgmlType::Q8_0 => "hc_up_mix_q8_0",
            _ => return Ok(false),
        };
        if t == GgmlType::Q8_0 {
            // Prefill batches: let encode_hc_mix_rows take the int8 Tensor Core GEMM (mmq8_q8_0).
            if (self.has_mma && rows as usize >= MMA_MIN_TOK && cols % 128 == 0)
                || cols % 32 != 0 || cols > 1024 || w_off % 2 != 0
            {
                return Ok(false);
            }
        } else {
            let es = if t == GgmlType::F32 { 4 } else { 2 };
            if cols % 8 != 0 || cols > 1024 || w_off % 16 != 0 || (cols as u64 * es) % 16 != 0 {
                return Ok(false);
            }
        }
        let (la, xa, oa) = (lo.addr(), xn.addr(), out.addr());
        let tc = match t {
            GgmlType::BF16 => Some("mm_hc_up_mix_bf16"),
            GgmlType::F16 if f16_tc_on() => Some("mm_hc_up_mix_f16"),
            _ => None,
        };
        if let Some(k) = tc.filter(|_| hc == 4 && self.has_mma && rows as usize >= MMA_MIN_TOK && cols % 128 == 0 && la % 16 == 0) {
            launch_k!(self, k, cfg2(embd.div_ceil(16), rows.div_ceil(MMA_TILE_TOK as u32), 256), |b| {
                b.arg(w).arg(&w_off).arg(&la).arg(&scale).arg(&cols).arg(&xa).arg(&oa).arg(&embd).arg(&rows);
            });
            return Ok(true);
        }
        // 2-4 rows (MTP verify): one launch reads each weight row once for all of them
        let multi = match (t, rows) {
            (GgmlType::BF16, 2) => Some("hc_up_mix_bf16_r2"),
            (GgmlType::BF16, 3) => Some("hc_up_mix_bf16_r3"),
            (GgmlType::BF16, 4) => Some("hc_up_mix_bf16_r4"),
            (GgmlType::F16, 2) => Some("hc_up_mix_f16_r2"),
            (GgmlType::F16, 3) => Some("hc_up_mix_f16_r3"),
            (GgmlType::F16, 4) => Some("hc_up_mix_f16_r4"),
            (GgmlType::F32, 2) => Some("hc_up_mix_f32_r2"),
            (GgmlType::F32, 3) => Some("hc_up_mix_f32_r3"),
            (GgmlType::F32, 4) => Some("hc_up_mix_f32_r4"),
            (GgmlType::Q8_0, 2) => Some("hc_up_mix_q8_0_r2"),
            (GgmlType::Q8_0, 3) => Some("hc_up_mix_q8_0_r3"),
            (GgmlType::Q8_0, 4) => Some("hc_up_mix_q8_0_r4"),
            _ => None,
        };
        let (name, grid_y) = match multi.filter(|_| !hc_rows_off()) {
            Some(m) => (m, 1),
            None => (name, rows),
        };
        launch_k!(self, name, cfg2(embd.div_ceil(8), grid_y, 256), |b| {
            b.arg(w).arg(&w_off).arg(&la).arg(&scale).arg(&cols).arg(&xa).arg(&oa).arg(&embd).arg(&hc);
        });
        Ok(true)
    }

    /// Reads the history from `state` and writes the shifted one to `state_out` (may be the same).
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d_step(&self, x: &impl DevAddr, state: &impl DevAddr, state_out: &impl DevAddr,
                                 w: &CudaSlice<u8>, w_off: u64,
                                 out: &impl DevAddr, channels: u32, kern: u32, dil: u32, hist_len: u32,
                                 apply_silu: bool) -> Result<()> {
        let silu = u32::from(apply_silu);
        let (xa, sa, soa, oa) = (x.addr(), state.addr(), state_out.addr(), out.addr());
        launch_k!(self, "depthwise_conv1d_step", cfg1(channels.div_ceil(64), 64), |b| {
            b.arg(&xa).arg(&sa).arg(&soa).arg(w).arg(&w_off).arg(&oa).arg(&channels).arg(&kern).arg(&dil).arg(&hist_len).arg(&silu);
        });
        Ok(())
    }

    /// Batched `depthwise_conv1d` for `n_rows` consecutive tokens of one sequence (prompt chunks):
    /// writes only the final state `state_out` in 1 launch instead of `n_rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d_rows(&self, x: &impl DevAddr, x_stride: u64, state_in: &impl DevAddr,
                                 state_out: &impl DevAddr, w: &CudaSlice<u8>, w_off: u64,
                                 out: &impl DevAddr, out_stride: u64, channels: u32, kern: u32, dil: u32,
                                 hist_len: u32, apply_silu: bool, n_rows: u32) -> Result<()> {
        let silu = u32::from(apply_silu);
        let (xa, sa, soa, oa) = (x.addr(), state_in.addr(), state_out.addr(), out.addr());
        launch_k!(self, "depthwise_conv1d_rows", cfg1(channels.div_ceil(256), 256), |b| {
            b.arg(&xa).arg(&x_stride).arg(&sa).arg(&soa).arg(w).arg(&w_off).arg(&oa).arg(&out_stride)
                .arg(&channels).arg(&kern).arg(&dil).arg(&hist_len).arg(&silu).arg(&n_rows);
        });
        Ok(())
    }

    /// `depthwise_conv1d` for 2-4 consecutive decode/verify rows of one sequence, writing every
    /// row's state copy `state_outs[t]` (none may alias `state_in`). Returns false if not applicable.
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d_keep(&self, x: &impl DevAddr, x_stride: u64, state_in: &impl DevAddr,
                                 state_outs: &[u64], w: &CudaSlice<u8>, w_off: u64,
                                 out: &impl DevAddr, out_stride: u64, channels: u32, kern: u32, dil: u32,
                                 hist_len: u32, apply_silu: bool) -> Result<bool> {
        let n_rows = state_outs.len() as u32;
        if !(2..=4).contains(&n_rows) || state_outs.contains(&state_in.addr()) {
            return Ok(false);
        }
        let mut so = GdnStateOuts { p: [0; 4] };
        so.p[..state_outs.len()].copy_from_slice(state_outs);
        let silu = u32::from(apply_silu);
        let (xa, sa, oa) = (x.addr(), state_in.addr(), out.addr());
        launch_k!(self, "depthwise_conv1d_keep", cfg1(channels.div_ceil(256), 256), |b| {
            b.arg(&xa).arg(&x_stride).arg(&sa).arg(&so).arg(w).arg(&w_off).arg(&oa).arg(&out_stride)
                .arg(&channels).arg(&kern).arg(&dil).arg(&hist_len).arg(&silu).arg(&n_rows);
        });
        Ok(true)
    }
    /// L2-normalises `n_groups` consecutive vectors starting at float offset `f_off`.
    pub fn gdn_l2_norm(&self, vec: &impl DevAddr, f_off: u32, n_groups: u32, group_len: u32, eps: f32) -> Result<()> {
        let va = vec.addr();
        launch_k!(self, "gdn_l2_norm_heads", cfg1(n_groups, 128), |b| {
            b.arg(&va).arg(&f_off).arg(&n_groups).arg(&group_len).arg(&eps);
        });
        Ok(())
    }
    pub fn gdn_beta_gate_prep(&self, beta: &impl DevAddr, alpha: &impl DevAddr, w: &CudaSlice<u8>, dt_off: u64,
                              a_off: u64, len: u32) -> Result<()> {
        let (ba, aa) = (beta.addr(), alpha.addr());
        launch_k!(self, "gdn_beta_gate_prep", Self::elem_cfg(len), |b| {
            b.arg(&ba).arg(&aa).arg(w).arg(&dt_off).arg(&a_off).arg(&len);
        });
        Ok(())
    }
    /// For one token, in one launch: `gdn_beta_gate_prep(beta, alpha)`, the SiLU depthwise conv step
    /// (dilation 1) of all `qkv_ch` channels of `x` into `out`, and the L2 norm of the first
    /// `2*n_qk_heads` heads of `out` (Q then K). Returns false (nothing queued) when
    /// `head_dim` is not a power of two in 32..=256, does not divide `qkv_ch` or is below `dt_len`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prep_conv_l2(&self, x: &impl DevAddr, state: &impl DevAddr, state_out: &impl DevAddr,
                            w: &CudaSlice<u8>, conv_off: u64,
                            out: &impl DevAddr, qkv_ch: u32, kern: u32, hist_len: u32, n_qk_heads: u32,
                            head_dim: u32, eps: f32, beta: &impl DevAddr, alpha: &impl DevAddr, dt_off: u64,
                            a_off: u64, dt_len: u32) -> Result<bool> {
        if !head_dim.is_power_of_two() || !(32..=256).contains(&head_dim) || qkv_ch % head_dim != 0
            || dt_len > head_dim || 2 * n_qk_heads * head_dim > qkv_ch
        {
            return Ok(false);
        }
        let (xa, sa, soa, oa, ba, aa) = (x.addr(), state.addr(), state_out.addr(), out.addr(), beta.addr(), alpha.addr());
        launch_k!(self, "gdn_prep_conv_l2", cfg1(qkv_ch / head_dim, head_dim), |b| {
            b.arg(&xa).arg(&sa).arg(&soa).arg(w).arg(&conv_off).arg(&oa).arg(&kern).arg(&hist_len).arg(&n_qk_heads)
                .arg(&eps).arg(&ba).arg(&aa).arg(&dt_off).arg(&a_off).arg(&dt_len);
        });
        Ok(true)
    }
    /// `gdn_prep_conv_l2` for `rows` consecutive prompt rows of one sequence (row strides in
    /// floats: x/out `xs`/`os`, beta/alpha `abs`): reads the conv state before the run from `state`
    /// and writes the state after it to `state_out` (may be the same buffer). false (nothing
    /// queued) when the fused layout does not apply or rows < hist_len.
    pub fn gdn_prep_conv_l2_rows(&self, x: &impl DevAddr, xs: u64, state: &impl DevAddr, state_out: &impl DevAddr,
                                 w: &CudaSlice<u8>, conv_off: u64, out: &impl DevAddr, os: u64, qkv_ch: u32, kern: u32,
                                 hist_len: u32, n_qk_heads: u32, head_dim: u32, eps: f32, beta: &impl DevAddr,
                                 alpha: &impl DevAddr, abs: u64, dt_off: u64, a_off: u64, dt_len: u32, rows: u32) -> Result<bool> {
        if !head_dim.is_power_of_two() || !(32..=256).contains(&head_dim) || qkv_ch % head_dim != 0
            || dt_len > head_dim || 2 * n_qk_heads * head_dim > qkv_ch || rows < hist_len || kern != hist_len + 1
        {
            return Ok(false);
        }
        let (xa, sa, soa, oa, ba, aa) = (x.addr(), state.addr(), state_out.addr(), out.addr(), beta.addr(), alpha.addr());
        launch_k!(self, "gdn_prep_conv_l2_rows", cfg2(qkv_ch / head_dim, rows, head_dim), |b| {
            b.arg(&xa).arg(&xs).arg(&sa).arg(w).arg(&conv_off).arg(&oa).arg(&os).arg(&kern).arg(&hist_len)
                .arg(&n_qk_heads).arg(&eps).arg(&ba).arg(&aa).arg(&abs).arg(&dt_off).arg(&a_off).arg(&dt_len);
        });
        launch_k!(self, "gdn_conv_state_rows", cfg1(qkv_ch.div_ceil(256), 256), |b| {
            b.arg(&xa).arg(&xs).arg(&soa).arg(&rows).arg(&hist_len).arg(&qkv_ch);
        });
        Ok(true)
    }
    /// `gdn_prep_conv_l2` for 2-4 consecutive rows of one sequence, row r's conv state copy to
    /// `state_outs[r]` (none may be `state`). Returns false (nothing queued) when it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prep_conv_l2_keep(&self, x: &impl DevAddr, xs: u64, state: &impl DevAddr, state_outs: &[u64],
                                 w: &CudaSlice<u8>, conv_off: u64, out: &impl DevAddr, os: u64, qkv_ch: u32, kern: u32,
                                 hist_len: u32, n_qk_heads: u32, head_dim: u32, eps: f32, beta: &impl DevAddr,
                                 alpha: &impl DevAddr, abs: u64, dt_off: u64, a_off: u64, dt_len: u32) -> Result<bool> {
        let rows = state_outs.len() as u32;
        if !gdn_prep_keep_on() || !head_dim.is_power_of_two() || !(32..=256).contains(&head_dim) || qkv_ch % head_dim != 0
            || dt_len > head_dim || 2 * n_qk_heads * head_dim > qkv_ch || !(2..=4).contains(&rows) || kern != hist_len + 1
            || state_outs.contains(&state.addr())
        {
            return Ok(false);
        }
        let mut so = GdnStateOuts { p: [0; 4] };
        so.p[..state_outs.len()].copy_from_slice(state_outs);
        let (xa, sa, oa, ba, aa) = (x.addr(), state.addr(), out.addr(), beta.addr(), alpha.addr());
        launch_k!(self, "gdn_prep_conv_l2_keep", cfg2(qkv_ch / head_dim, rows, head_dim), |b| {
            b.arg(&xa).arg(&xs).arg(&sa).arg(&so).arg(w).arg(&conv_off).arg(&oa).arg(&os).arg(&kern).arg(&hist_len)
                .arg(&n_qk_heads).arg(&eps).arg(&ba).arg(&aa).arg(&abs).arg(&dt_off).arg(&a_off).arg(&dt_len);
        });
        Ok(true)
    }
    /// One token: reads the state from `state`, writes the new one to `state_out` (may be the same).
    #[allow(clippy::too_many_arguments)]
    /// MTP input rows: `out[t][s] = [e[t] ; h[t][s]]` (`e`: rows×embd, `h`: rows×hc×embd).
    pub fn mtp_concat_rows(&self, e: &impl DevAddr, h: &impl DevAddr, out: &impl DevAddr, embd: u32, hc: u32,
                           rows: u32) -> Result<()> {
        let (ea, ha, oa) = (e.addr(), h.addr(), out.addr());
        launch_elem!(self, "mtp_concat_rows", rows * hc * 2 * embd, |b| {
            b.arg(&ea).arg(&ha).arg(&oa).arg(&embd).arg(&hc).arg(&rows);
        });
        Ok(())
    }
    pub fn gdn_recurrent_step(&self, qkv: &impl DevAddr, beta: &impl DevAddr, gate: &impl DevAddr,
                              state: &impl DevAddr, state_out: &impl DevAddr, out: &impl DevAddr,
                              num_k_heads: u32, num_v_heads: u32, head_dim: u32) -> Result<()> {
        let k_total = num_k_heads * head_dim;
        let (q_off, k_off, v_off) = (0u32, k_total, k_total * 2);
        let cfg = LaunchConfig { grid_dim: (head_dim, num_v_heads, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let (qa, ba, ga, sa, soa, oa) = (qkv.addr(), beta.addr(), gate.addr(), state.addr(), state_out.addr(), out.addr());
        launch_k!(self, "gdn_recurrent_step", cfg, |b| {
            b.arg(&qa).arg(&ba).arg(&ga).arg(&sa).arg(&soa).arg(&oa).arg(&num_k_heads).arg(&num_v_heads).arg(&head_dim)
                .arg(&q_off).arg(&k_off).arg(&v_off);
        });
        Ok(())
    }
    /// `gdn_recurrent_step` for `ntok` consecutive tokens of one sequence (rows `qkv_stride`,
    /// `ab_stride`, `out_stride` floats apart), state kept on chip: only the final state is written.
    /// Returns false (nothing queued) when head_dim is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_multi(&self, qkv: &impl DevAddr, qkv_stride: u32, beta: &impl DevAddr, gate: &impl DevAddr,
                               ab_stride: u32, state: &impl DevAddr, state_out: &impl DevAddr, out: &impl DevAddr,
                               out_stride: u32, num_k_heads: u32, num_v_heads: u32, head_dim: u32, ntok: u32) -> Result<bool> {
        // 8 state rows per warp, one warp per block (CMOD_GDN_ROWS=0: one warp per row)
        let rows_ok = gdn_rows_on() && qkv.addr() % 16 == 0 && qkv_stride % 4 == 0;
        let (name, rows_per_block, threads) = match (head_dim, rows_ok) {
            (128, true) => ("gdn_recurrent_rows128", 8, 32),
            (256, true) => ("gdn_recurrent_rows256", 4, 32),
            (128, false) => ("gdn_recurrent_multi4", 4, 128),
            (256, false) => ("gdn_recurrent_multi8", 4, 128),
            _ => return Ok(false),
        };
        let k_total = num_k_heads * head_dim;
        let (q_off, k_off, v_off) = (0u32, k_total, k_total * 2);
        let cfg = LaunchConfig { grid_dim: (head_dim / rows_per_block, num_v_heads, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let (qa, ba, ga, sa, soa, oa) = (qkv.addr(), beta.addr(), gate.addr(), state.addr(), state_out.addr(), out.addr());
        launch_k!(self, name, cfg, |b| {
            b.arg(&qa).arg(&qkv_stride).arg(&ba).arg(&ga).arg(&ab_stride).arg(&sa).arg(&soa).arg(&oa).arg(&out_stride)
                .arg(&num_k_heads).arg(&num_v_heads).arg(&head_dim).arg(&q_off).arg(&k_off).arg(&v_off).arg(&ntok);
        });
        Ok(true)
    }
    /// `gdn_recurrent_step` for 1..=4 consecutive tokens in one launch, writing token t's state to
    /// `states_out[t]` (bit-identical to one step per token). Returns false (nothing queued) when
    /// head_dim is unsupported or there are more than 4 tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_keep(&self, qkv: &impl DevAddr, qkv_stride: u32, beta: &impl DevAddr, gate: &impl DevAddr,
                              ab_stride: u32, state: &impl DevAddr, states_out: &[u64], out: &impl DevAddr,
                              out_stride: u32, num_k_heads: u32, num_v_heads: u32, head_dim: u32) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GdnKeep {
            p: [u64; 4],
        }
        // SAFETY: plain struct of device addresses, matching `struct GdnKeep` in cuda_kernels.cu.
        unsafe impl cudarc::driver::DeviceRepr for GdnKeep {}
        let name = match head_dim {
            128 => "gdn_recurrent_keep4",
            256 => "gdn_recurrent_keep8",
            _ => return Ok(false),
        };
        let ntok = states_out.len();
        if ntok == 0 || ntok > 4 || gdn_keep_off() {
            return Ok(false);
        }
        let mut keep = GdnKeep { p: [0; 4] };
        keep.p[..ntok].copy_from_slice(states_out);
        let ntok = ntok as u32;
        let k_total = num_k_heads * head_dim;
        let (q_off, k_off, v_off) = (0u32, k_total, k_total * 2);
        let cfg = LaunchConfig { grid_dim: (head_dim / 4, num_v_heads, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (qa, ba, ga, sa, oa) = (qkv.addr(), beta.addr(), gate.addr(), state.addr(), out.addr());
        launch_k!(self, name, cfg, |b| {
            b.arg(&qa).arg(&qkv_stride).arg(&ba).arg(&ga).arg(&ab_stride).arg(&sa).arg(&keep).arg(&oa).arg(&out_stride)
                .arg(&num_k_heads).arg(&num_v_heads).arg(&head_dim).arg(&q_off).arg(&k_off).arg(&v_off).arg(&ntok);
        });
        Ok(true)
    }
    pub fn gdn_norm_gated_sigmoid(&self, x: &impl DevAddr, w: &CudaSlice<u8>, w_off: u64, z: &impl DevAddr,
                                  y: &impl DevAddr, n_groups: u32, group_len: u32, eps: f32) -> Result<()> {
        let (xa, za, ya) = (x.addr(), z.addr(), y.addr());
        if group_len == 128 && ((xa | za | ya | w_off) & 15) == 0 {
            launch_k!(self, "gdn_norm_gated_sigmoid_128", cfg1(n_groups.div_ceil(4), 128), |b| {
                b.arg(&xa).arg(w).arg(&w_off).arg(&za).arg(&ya).arg(&n_groups).arg(&eps);
            });
            return Ok(());
        }
        launch_k!(self, "gdn_norm_gated_sigmoid", cfg1(n_groups, 128), |b| {
            b.arg(&xa).arg(w).arg(&w_off).arg(&za).arg(&ya).arg(&n_groups).arg(&group_len).arg(&eps);
        });
        Ok(())
    }
    pub fn qsa_split_q_gate_norm_rope(&self, q_full: &impl DevAddr, w: &CudaSlice<u8>, w_off: u64,
                                      q_out: &impl DevAddr, gate_out: &impl DevAddr, n_heads: u32, head_dim: u32,
                                      pos: RopePos, n_rot: u32, rope_base: f32, eps: f32) -> Result<()> {
        let (fa, qa, ga) = (q_full.addr(), q_out.addr(), gate_out.addr());
        launch_k!(self, "qsa_split_q_gate_norm_rope", cfg1(n_heads, 256), |b| {
            b.arg(&fa).arg(w).arg(&w_off).arg(&qa).arg(&ga).arg(&n_heads).arg(&head_dim).arg(&pos.t).arg(&pos.h)
                .arg(&pos.w).arg(&pos.sect).arg(&n_rot).arg(&rope_base).arg(&eps);
        });
        Ok(())
    }
    /// Per-head RMSNorm (weight at `w_off` if `Some`) + optional partial NEOX RoPE, in place.
    pub fn head_norm_rope(&self, vec: &impl DevAddr, w: &CudaSlice<u8>, w_off: Option<u64>, n_heads: u32,
                          head_dim: u32, pos: RopePos, rope_base: f32, eps: f32, apply_rope: bool, n_rot: u32) -> Result<()> {
        let has_w = u32::from(w_off.is_some());
        let off = w_off.unwrap_or(0);
        let rope = u32::from(apply_rope);
        let va = vec.addr();
        launch_k!(self, "head_norm_rope_neox", cfg1(n_heads, 256), |b| {
            b.arg(&va).arg(w).arg(&off).arg(&has_w).arg(&n_heads).arg(&head_dim).arg(&pos.t).arg(&pos.h).arg(&pos.w)
                .arg(&pos.sect).arg(&rope_base).arg(&eps).arg(&rope).arg(&n_rot);
        });
        Ok(())
    }
    /// Pre-allocates the indexer row-scores buffer before stream capture.
    pub fn reserve_idx_scores(&self) -> Result<()> {
        const BUDGET: usize = 1 << 20;
        let mut guard = self.idx_rows_scores.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(self.alloc_f32(BUDGET)?);
        }
        Ok(())
    }

    /// Asynchronously updates the 1-word device `pos0` buffer used by zero-capture QSA CUDA graphs.
    pub fn write_dpos(&self, pos0: u32) -> Result<()> {
        let slot = self.d_pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 15;
        // SAFETY: 16-slot ring ensures disjoint pinned slots for back-to-back async HtoD copies.
        unsafe { self.d_pos_pin.write_region(slot, &[pos0]) };
        self.htod_pinned_async(&self.d_pos_pin, slot, 1, &self.d_pos_dev)
    }

    /// Enables/disables device-side `d_pos` mode for batched QSA/indexer kernels during graph capture.
    pub fn set_dpos_mode(&self, on: bool, attn_split: u32, idx_nvis: u32) {
        let addr = if on { self.d_pos_dev.addr() } else { 0 };
        self.d_pos_override.store(addr, std::sync::atomic::Ordering::Relaxed);
        self.attn_split_override.store(if on { attn_split } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        self.idx_nvis_override.store(if on { idx_nvis } else { 0 }, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn dpos_active(&self) -> bool {
        self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed) != 0
    }

    /// `qsa_split_q_gate_norm_rope` for `rows` prompt rows of one text sequence at plain
    /// positions `pos0..` (row strides in floats).
    pub fn qsa_split_rows(&self, q_full: &impl DevAddr, fs: u64, w: &CudaSlice<u8>, w_off: u64, q_out: &impl DevAddr,
                          qs: u64, gate_out: &impl DevAddr, gs: u64, n_heads: u32, head_dim: u32, pos0: u32, n_rot: u32,
                          rope_base: f32, eps: f32, rows: u32) -> Result<()> {
        let (fa, qa, ga) = (q_full.addr(), q_out.addr(), gate_out.addr());
        let dpos = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        launch_k!(self, "qsa_split_q_gate_norm_rope_rows", cfg2(n_heads, rows, 256), |b| {
            b.arg(&fa).arg(&fs).arg(w).arg(&w_off).arg(&qa).arg(&qs).arg(&ga).arg(&gs).arg(&n_heads).arg(&head_dim)
                .arg(&pos0).arg(&n_rot).arg(&rope_base).arg(&eps).arg(&dpos);
        });
        Ok(())
    }
    /// `head_norm_rope` for `rows` rows (stride `vs` floats) at plain positions `pos0..`.
    pub fn head_norm_rope_rows(&self, vec: &impl DevAddr, vs: u64, w: &CudaSlice<u8>, w_off: Option<u64>, n_heads: u32,
                               head_dim: u32, pos0: u32, rope_base: f32, eps: f32, apply_rope: bool, n_rot: u32,
                               rows: u32) -> Result<()> {
        let has_w = u32::from(w_off.is_some());
        let off = w_off.unwrap_or(0);
        let rope = u32::from(apply_rope);
        let va = vec.addr();
        let dpos = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        launch_k!(self, "head_norm_rope_neox_rows", cfg2(n_heads, rows, 256), |b| {
            b.arg(&va).arg(&vs).arg(w).arg(&off).arg(&has_w).arg(&n_heads).arg(&head_dim).arg(&pos0).arg(&rope_base)
                .arg(&eps).arg(&rope).arg(&n_rot).arg(&dpos);
        });
        Ok(())
    }
    /// `kv_store_f16` of `rows` rows (k/v stride `ks` floats) into cells `pos0..`.
    pub fn kv_store_f16_rows(&self, k_src: &impl DevAddr, v_src: &impl DevAddr, ks: u64, k_cache: &CudaSlice<u16>,
                             v_cache: &CudaSlice<u16>, n_head_kv: u32, head_dim: u32, max_seq: u32, pos0: u32,
                             pages: Option<KvPages>, rows: u32) -> Result<()> {
        let (ka, va) = (k_src.addr(), v_src.addr());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let len = n_head_kv * head_dim;
        let dpos = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        launch_k!(self, "kv_store_f16_rows", cfg2(len.div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&ka).arg(&va).arg(&ks).arg(k_cache).arg(v_cache).arg(&n_head_kv).arg(&head_dim).arg(&max_seq)
                .arg(&pos0).arg(&pt).arg(&sh).arg(&dpos);
        });
        Ok(())
    }
    /// Attention of `rows` prompt rows of one sequence at cells `pos0..` (q/out strides in
    /// floats), each over cells 0..=pos or, past the indexer budget, its selection (`sel` =
    /// (selection rows, row stride, kpool, top blocks)). Only the GQA-8 / head_dim 256 layout:
    /// returns false (nothing queued) otherwise.
    pub fn gqa_attention_rows(&self, q: &impl DevAddr, qs: u64, k_cache: &CudaSlice<u16>, v_cache: &CudaSlice<u16>,
                              out: &impl DevAddr, os: u64, n_heads: u32, n_head_kv: u32, head_dim: u32, max_seq: u32,
                              sel: Option<(u64, u64, u32, u32)>, pos0: u32, rows: u32, scale: f32,
                              pages: Option<KvPages>) -> Result<bool> {
        if self.attn_per_head || head_dim != 256 || n_head_kv == 0 || n_heads != 8 * n_head_kv || q.addr() % 16 != 0 || qs % 4 != 0 {
            return Ok(false);
        }
        let per_row = (n_heads * (head_dim + 2)) as usize;
        let mut guard = self.attn_partial.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|b| b.len() < per_row * ATTN_PARTIAL_SPLITS as usize) {
            *guard = Some(self.alloc_f32(per_row * ATTN_PARTIAL_SPLITS as usize)?);
        }
        let partial = guard.as_ref().expect("allocated above");
        let budget = (partial.len() / per_row) as u32;
        let (sel_a, sel_s, kp, n_top) = sel.unwrap_or((self.iq3s_grid.addr(), 0, 0, 0));
        let sel_on = u32::from(sel.is_some());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let sp_ov = self.attn_split_override.load(std::sync::atomic::Ordering::Relaxed);
        let dpos_ov = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        let mut r0 = 0u32;
        while r0 < rows {
            // splits per row from the longest row of the chunk; rows × splits within the scratch
            let rem = rows - r0;
            let last = pos0 + rows - 1;
            let longest = if sel_on == 1 && kp > 0 && (last + 1) / kp > n_top { (n_top * kp + kp).max(1) } else { last + 1 };
            let (target_per_split, max_sp) = if rem <= 4 {
                (64u32, (budget / rem.max(1)).clamp(1, 64))
            } else {
                (512u32, 8u32)
            };
            let n_split = if sp_ov > 0 && r0 == 0 {
                sp_ov.clamp(1, max_sp).min(budget.max(1))
            } else {
                longest.div_ceil(target_per_split).clamp(1, max_sp).min(budget.max(1))
            };
            let rc = (budget / n_split).max(1).min(rem);
            let (qa, oa) = (q.addr() + r0 as u64 * qs * 4, out.addr() + r0 as u64 * os * 4);
            let sa = if sel_on == 1 { sel_a + r0 as u64 * sel_s * 4 } else { sel_a };
            let p0 = pos0 + r0;
            let dpos = if r0 == 0 { dpos_ov } else { 0u64 };
            // Packed 2-row Tensor Core attention (dense causal, head_dim 256): reads KV once per pair.
            if self.has_mma && attn_tc_on() && sel_on == 0 && rc >= 2 {
                let pairs = rc / 2;
                let cfg2p = LaunchConfig { grid_dim: (n_head_kv, n_split, pairs), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                launch_k!(self, "attn_gqa8_tc_rows2_partial", cfg2p, |b| {
                    b.arg(&qa).arg(&qs).arg(k_cache).arg(v_cache).arg(partial).arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                        .arg(&p0).arg(&scale).arg(&pt).arg(&sh).arg(&dpos);
                });
                if rc % 2 == 1 {
                    let rem_r = pairs * 2;
                    let qa_rem = qa + rem_r as u64 * qs * 4;
                    let part_rem = partial.addr() + rem_r as u64 * (n_heads * n_split * (head_dim + 2)) as u64 * 4;
                    let p_rem = p0 + rem_r;
                    let dpos0 = 0u64;
                    let cfg1p = LaunchConfig { grid_dim: (n_head_kv, n_split, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    launch_k!(self, "attn_gqa8_tc_rows_partial", cfg1p, |b| {
                        b.arg(&qa_rem).arg(&qs).arg(k_cache).arg(v_cache).arg(&part_rem).arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                            .arg(&sa).arg(&sel_s).arg(&sel_on).arg(&kp).arg(&n_top).arg(&p_rem).arg(&scale).arg(&pt).arg(&sh).arg(&dpos0);
                    });
                }
            } else {
                // tensor cores (4 warps) or the f32 kernel (8 warps); same partials
                let (kname, threads) =
                    if self.has_mma && attn_tc_on() { ("attn_gqa8_tc_rows_partial", 128) } else { ("attn_gqa8_rows_partial", 256) };
                let cfg = LaunchConfig { grid_dim: (n_head_kv, n_split, rc), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
                launch_k!(self, kname, cfg, |b| {
                    b.arg(&qa).arg(&qs).arg(k_cache).arg(v_cache).arg(partial).arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                        .arg(&sa).arg(&sel_s).arg(&sel_on).arg(&kp).arg(&n_top).arg(&p0).arg(&scale).arg(&pt).arg(&sh).arg(&dpos);
                });
            }
            launch_k!(self, "attn_split_combine_rows", cfg2(n_heads, rc, 256), |b| {
                b.arg(partial).arg(&oa).arg(&os).arg(&head_dim).arg(&n_split);
            });
            r0 += rc;
        }
        Ok(true)
    }
    /// Q8_0 KV cache store of `rows` rows (k/v stride `ks` floats) into cells `pos0..`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_q8_rows(
        &self,
        k_src: &impl DevAddr,
        v_src: &impl DevAddr,
        ks: u64,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        pos0: u32,
        pages: Option<KvPages>,
        rows: u32,
    ) -> Result<()> {
        let (ka, va) = (k_src.addr(), v_src.addr());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let blocks = n_head_kv * (head_dim / 32);
        let dpos = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        launch_k!(self, "kv_store_q8_rows", cfg2(blocks, rows, 32), |b| {
            b.arg(&ka).arg(&va).arg(&ks).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale)
                .arg(&n_head_kv).arg(&head_dim).arg(&max_seq).arg(&pos0).arg(&pt).arg(&sh).arg(&dpos);
        });
        Ok(())
    }
    /// Prompt attention over a Q8_0 KV cache (GQA-8, head_dim 256).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_q8_rows(
        &self,
        q: &impl DevAddr,
        qs: u64,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        out: &impl DevAddr,
        os: u64,
        n_heads: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        sel: Option<(u64, u64, u32, u32)>,
        pos0: u32,
        rows: u32,
        scale: f32,
        pages: Option<KvPages>,
    ) -> Result<bool> {
        if self.attn_per_head || head_dim != 256 || n_head_kv == 0 || n_heads != 8 * n_head_kv || q.addr() % 16 != 0 || qs % 4 != 0 {
            return Ok(false);
        }
        let per_row = (n_heads * (head_dim + 2)) as usize;
        let mut guard = self.attn_partial.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|b| b.len() < per_row * ATTN_PARTIAL_SPLITS as usize) {
            *guard = Some(self.alloc_f32(per_row * ATTN_PARTIAL_SPLITS as usize)?);
        }
        let partial = guard.as_ref().expect("allocated above");
        let budget = (partial.len() / per_row) as u32;
        let (sel_a, sel_s, kp, n_top) = sel.unwrap_or((self.iq3s_grid.addr(), 0, 0, 0));
        let sel_on = u32::from(sel.is_some());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let sp_ov = self.attn_split_override.load(std::sync::atomic::Ordering::Relaxed);
        let dpos_ov = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        let mut r0 = 0u32;
        while r0 < rows {
            let rem = rows - r0;
            let last = pos0 + rows - 1;
            let longest = if sel_on == 1 && kp > 0 && (last + 1) / kp > n_top { (n_top * kp + kp).max(1) } else { last + 1 };
            let (target_per_split, max_sp) = if rem <= 4 {
                (64u32, (budget / rem.max(1)).clamp(1, 64))
            } else {
                (512u32, 8u32)
            };
            let n_split = if sp_ov > 0 && r0 == 0 {
                sp_ov.clamp(1, max_sp).min(budget.max(1))
            } else {
                longest.div_ceil(target_per_split).clamp(1, max_sp).min(budget.max(1))
            };
            let rc = (budget / n_split).max(1).min(rem);
            let (qa, oa) = (q.addr() + r0 as u64 * qs * 4, out.addr() + r0 as u64 * os * 4);
            let sa = if sel_on == 1 { sel_a + r0 as u64 * sel_s * 4 } else { sel_a };
            let p0 = pos0 + r0;
            let dpos = if r0 == 0 { dpos_ov } else { 0u64 };
            if self.has_mma && attn_tc_on() && sel_on == 0 && rc >= 2 {
                let pairs = rc / 2;
                let cfg2p = LaunchConfig { grid_dim: (n_head_kv, n_split, pairs), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                launch_k!(self, "attn_gqa8_tc_q8_rows2_partial", cfg2p, |b| {
                    b.arg(&qa).arg(&qs).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale).arg(partial)
                        .arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                        .arg(&p0).arg(&scale).arg(&pt).arg(&sh).arg(&dpos);
                });
                if rc % 2 == 1 {
                    let rem_r = pairs * 2;
                    let qa_rem = qa + rem_r as u64 * qs * 4;
                    let part_rem = partial.addr() + rem_r as u64 * (n_heads * n_split * (head_dim + 2)) as u64 * 4;
                    let p_rem = p0 + rem_r;
                    let dpos0 = 0u64;
                    let cfg1p = LaunchConfig { grid_dim: (n_head_kv, n_split, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    launch_k!(self, "attn_gqa8_tc_q8_rows_partial", cfg1p, |b| {
                        b.arg(&qa_rem).arg(&qs).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale).arg(&part_rem)
                            .arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                            .arg(&sa).arg(&sel_s).arg(&sel_on).arg(&kp).arg(&n_top).arg(&p_rem).arg(&scale).arg(&pt).arg(&sh).arg(&dpos0);
                    });
                }
            } else {
                let (kname, threads) =
                    if self.has_mma && attn_tc_on() { ("attn_gqa8_tc_q8_rows_partial", 128) } else { ("attn_gqa8_q8_rows_partial", 256) };
                let cfg = LaunchConfig { grid_dim: (n_head_kv, n_split, rc), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
                launch_k!(self, kname, cfg, |b| {
                    b.arg(&qa).arg(&qs).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale).arg(partial)
                        .arg(&n_heads).arg(&n_head_kv).arg(&max_seq)
                        .arg(&sa).arg(&sel_s).arg(&sel_on).arg(&kp).arg(&n_top).arg(&p0).arg(&scale).arg(&pt).arg(&sh).arg(&dpos);
                });
            }
            launch_k!(self, "attn_split_combine_rows", cfg2(n_heads, rc, 256), |b| {
                b.arg(partial).arg(&oa).arg(&os).arg(&head_dim).arg(&n_split);
            });
            r0 += rc;
        }
        Ok(true)
    }
    /// `idx_push` of `rows` prompt rows of one text sequence at positions `pos0..` (raw keys row
    /// stride `ks` floats): pools every block they complete, then leaves the last raw keys in the
    /// ring. Same values as one `idx_push` per row.
    pub fn idx_push_rows(&self, k_raw: &impl DevAddr, ks: u64, ring: &impl DevAddr, pooled: &impl DevAddr,
                         w: &CudaSlice<u8>, w_off: u64, pos0: u32, rows: u32, kpool: u32, hd: u32, n_rot: u32,
                         rope_base: f32, eps: f32) -> Result<()> {
        if hd > 512 || kpool == 0 {
            bail!("idx_push_rows: head_dim {hd} > 512 atau kpool 0");
        }
        let (ka, ra, pa) = (k_raw.addr(), ring.addr(), pooled.addr());
        let dpos = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        launch_k!(self, "idx_pool_rows", cfg1(rows, 128), |b| {
            b.arg(&ka).arg(&ks).arg(&ra).arg(&pa).arg(w).arg(&w_off).arg(&pos0).arg(&kpool).arg(&hd).arg(&n_rot)
                .arg(&rope_base).arg(&eps).arg(&dpos);
        });
        launch_k!(self, "idx_ring_rows", cfg1(rows.min(kpool), 128), |b| {
            b.arg(&ka).arg(&ks).arg(&ra).arg(&pos0).arg(&rows).arg(&kpool).arg(&hd).arg(&dpos);
        });
        Ok(())
    }
    /// Indexer selection (`idx_score` + `idx_topk`) of `rows` prompt rows at positions `pos0..`
    /// (q row stride `qs` floats, `sel` row stride `sls`); rows within the budget are left alone.
    pub fn idx_select_rows(&self, q: &impl DevAddr, qs: u64, pooled: &impl DevAddr, sel: &impl DevAddr, sls: u64,
                           pos0: u32, rows: u32, kpool: u32, n_top: u32, n_head: u32, hd: u32, scale: f32) -> Result<()> {
        if hd > 512 || n_head * hd > 2048 || kpool == 0 {
            bail!("idx_select_rows: n_head {n_head} × head_dim {hd} melebihi batas kernel");
        }
        const BUDGET: usize = 1 << 20;
        let mut guard = self.idx_rows_scores.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(self.alloc_f32(BUDGET)?);
        }
        let scores = guard.as_ref().expect("allocated above");
        let pa = pooled.addr();
        let iv_ov = self.idx_nvis_override.load(std::sync::atomic::Ordering::Relaxed);
        let dpos_ov = self.d_pos_override.load(std::sync::atomic::Ordering::Relaxed);
        let mut r0 = 0u32;
        while r0 < rows {
            let n_vis_max = if iv_ov > 0 && r0 == 0 { iv_ov } else { (pos0 + rows) / kpool };
            let rc = ((BUDGET as u32) / n_vis_max.max(1)).clamp(1, rows - r0);
            let ss = n_vis_max as u64;
            let (p0, qa, sa) = (pos0 + r0, q.addr() + r0 as u64 * qs * 4, sel.addr() + r0 as u64 * sls * 4);
            let dpos = if r0 == 0 { dpos_ov } else { 0u64 };
            if idx_tile_on() && n_head <= 4 && n_head * hd <= 512 && hd % 8 == 0 && pa % 16 == 0 {
                launch_k!(self, "idx_score_rows_t", cfg2(n_vis_max.div_ceil(64), rc.div_ceil(8), 256), |b| {
                    b.arg(&qa).arg(&qs).arg(&pa).arg(scores).arg(&ss).arg(&p0).arg(&rc).arg(&kpool).arg(&n_top)
                        .arg(&n_head).arg(&hd).arg(&scale).arg(&dpos);
                });
            } else {
                launch_k!(self, "idx_score_rows", cfg2(n_vis_max.div_ceil(8), rc, 256), |b| {
                    b.arg(&qa).arg(&qs).arg(&pa).arg(scores).arg(&ss).arg(&p0).arg(&kpool).arg(&n_top).arg(&n_head)
                        .arg(&hd).arg(&scale).arg(&dpos);
                });
            }
            launch_k!(self, "idx_topk_rows", cfg1(rc, 1024), |b| {
                b.arg(scores).arg(&ss).arg(&sa).arg(&sls).arg(&n_top).arg(&kpool).arg(&p0).arg(&dpos);
            });
            r0 += rc;
        }
        Ok(())
    }
    /// Indexer: stores the raw key of token (cell) `pos` in `ring` (f16, `kpool × hd`) and, when it
    /// completes a block, writes the block's pooled (mean, RMS-normed, roped) key to `pooled`,
    /// roped at `block_pos`, the rope position of the block's first token.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_push(&self, k_raw: &impl DevAddr, ring: &impl DevAddr, pooled: &impl DevAddr, w: &CudaSlice<u8>,
                    w_off: u64, pos: u32, block_pos: RopePos, kpool: u32, hd: u32, n_rot: u32, rope_base: f32,
                    eps: f32) -> Result<()> {
        if hd > 512 || kpool == 0 {
            bail!("idx_push: head_dim {hd} > 512 atau kpool 0");
        }
        let (ka, ra, pa) = (k_raw.addr(), ring.addr(), pooled.addr());
        launch_k!(self, "idx_push", cfg1(1, 128), |b| {
            b.arg(&ka).arg(&ra).arg(&pa).arg(w).arg(&w_off).arg(&pos).arg(&block_pos.t).arg(&block_pos.h)
                .arg(&block_pos.w).arg(&block_pos.sect).arg(&kpool).arg(&hd).arg(&n_rot).arg(&rope_base).arg(&eps);
        });
        Ok(())
    }
    /// Indexer: `scores[j] = Σ_h relu(q_h · pooled_j) * scale` for `j < n_vis`.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score(&self, q: &impl DevAddr, pooled: &impl DevAddr, scores: &impl DevAddr, n_vis: u32,
                     n_head: u32, hd: u32, scale: f32) -> Result<()> {
        if hd > 512 || n_head * hd > 2048 {
            bail!("idx_score: n_head {n_head} × head_dim {hd} melebihi batas kernel");
        }
        let (qa, pa, sa) = (q.addr(), pooled.addr(), scores.addr());
        launch_k!(self, "idx_score", cfg1(n_vis.div_ceil(8), 256), |b| {
            b.arg(&qa).arg(&pa).arg(&sa).arg(&n_vis).arg(&n_head).arg(&hd).arg(&scale);
        });
        Ok(())
    }
    /// Indexer: writes the ascending cells token `pos` attends to (`n_top` best blocks of
    /// `kpool` cells, ties to the earlier block, then the tail) to `sel`.
    pub fn idx_topk(&self, scores: &impl DevAddr, sel: &impl DevAddr, n_vis: u32, n_top: u32, kpool: u32,
                    pos: u32) -> Result<()> {
        if n_top == 0 || n_top > n_vis {
            bail!("idx_topk: n_top {n_top} tidak valid untuk {n_vis} blok");
        }
        let (sa, oa) = (scores.addr(), sel.addr());
        launch_k!(self, "idx_topk", cfg1(1, 1024), |b| {
            b.arg(&sa).arg(&oa).arg(&n_vis).arg(&n_top).arg(&kpool).arg(&pos);
        });
        Ok(())
    }
    /// Writes cell `slot_pos` of a KV cache: contiguous `[n_head_kv][max_seq][head_dim]`, or paged
    /// (`pages`, see [`KvPages`]).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_f16(&self, k_src: &impl DevAddr, v_src: &impl DevAddr, k_cache: &CudaSlice<u16>,
                        v_cache: &CudaSlice<u16>, n_head_kv: u32, head_dim: u32, max_seq: u32, slot_pos: u32,
                        pages: Option<KvPages>) -> Result<()> {
        let (ka, va) = (k_src.addr(), v_src.addr());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        launch_k!(self, "kv_store_f16", Self::elem_cfg(n_head_kv * head_dim), |b| {
            b.arg(&ka).arg(&va).arg(k_cache).arg(v_cache).arg(&n_head_kv).arg(&head_dim).arg(&max_seq).arg(&slot_pos)
                .arg(&pt).arg(&sh);
        });
        Ok(())
    }
    pub fn gqa_attention_f16(&self, q: &impl DevAddr, k_cache: &CudaSlice<u16>, v_cache: &CudaSlice<u16>,
                             out: &impl DevAddr, n_heads: u32, n_head_kv: u32, head_dim: u32, max_seq: u32,
                             start_pos: u32, seq_len: u32, scale: f32, pages: Option<KvPages>) -> Result<()> {
        let n_pos = seq_len.saturating_sub(start_pos);
        self.attn_split(q, k_cache, v_cache, out, n_heads, n_head_kv, head_dim, max_seq, None, start_pos, n_pos, scale, pages)
    }
    /// Attention over the cache cells `sel[..n_sel]` (QSA lightning-indexer selection).
    pub fn gqa_attention_f16_sel(&self, q: &impl DevAddr, k_cache: &CudaSlice<u16>, v_cache: &CudaSlice<u16>,
                                 out: &impl DevAddr, n_heads: u32, n_head_kv: u32, head_dim: u32, max_seq: u32,
                                 sel: &impl DevAddr, n_sel: u32, scale: f32, pages: Option<KvPages>) -> Result<()> {
        self.attn_split(q, k_cache, v_cache, out, n_heads, n_head_kv, head_dim, max_seq, Some(sel.addr()), 0, n_sel, scale, pages)
    }
    /// Split-sequence (flash-decoding) attention: `n_split` blocks per head each reduce a slice
    /// of the attended entries, then one combine pass merges them. Parallel over positions, so a
    /// long context no longer serialises on one block per head.
    fn attn_split(&self, q: &impl DevAddr, k_cache: &CudaSlice<u16>, v_cache: &CudaSlice<u16>,
                  out: &impl DevAddr, n_heads: u32, n_head_kv: u32, head_dim: u32, max_seq: u32,
                  sel: Option<u64>, start_pos: u32, n_pos: u32, scale: f32, pages: Option<KvPages>) -> Result<()> {
        if head_dim > 512 {
            bail!("gqa attention mendukung head_dim <= 512 (dapat {head_dim})");
        }
        if n_head_kv == 0 || n_heads % n_head_kv != 0 {
            bail!("gqa attention: n_heads {n_heads} bukan kelipatan n_head_kv {n_head_kv}");
        }
        const MIN_PER_SPLIT: u32 = 64;
        const MAX_SPLIT: u32 = 64;
        let n_split = n_pos.div_ceil(MIN_PER_SPLIT).clamp(1, MAX_SPLIT);
        let per_split = n_pos.div_ceil(n_split).max(1);
        let need = (n_heads * n_split * (head_dim + 2)) as usize;
        let mut guard = self.attn_partial.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|b| b.len() < need) {
            // Sized for the largest split at once: no allocation later (e.g. inside a graph capture).
            *guard = Some(self.alloc_f32((n_heads * ATTN_PARTIAL_SPLITS.max(MAX_SPLIT) * (head_dim + 2)) as usize)?);
        }
        let partial = guard.as_ref().expect("allocated above");
        let use_sel: u32 = sel.is_some() as u32;
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        // Never read when use_sel == 0; any live u32 buffer satisfies the argument.
        let sel_a = sel.unwrap_or_else(|| self.iq3s_grid.addr());
        let (qa, oa) = (q.addr(), out.addr());
        // GQA groups of 8 with head_dim 256: one block per kv head reads each cell once for the group
        let grouped = !self.attn_per_head && head_dim == 256 && n_heads == 8 * n_head_kv && qa % 16 == 0;
        let (kname, cfg) = if grouped {
            ("attn_gqa8_partial", LaunchConfig { grid_dim: (n_head_kv, n_split, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        } else {
            ("attn_split_partial", LaunchConfig { grid_dim: (n_heads.max(1), n_split, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
        };
        launch_k!(self, kname, cfg, |b| {
            b.arg(&qa).arg(k_cache).arg(v_cache).arg(partial).arg(&n_heads).arg(&n_head_kv).arg(&head_dim)
                .arg(&max_seq).arg(&sel_a).arg(&use_sel).arg(&start_pos).arg(&n_pos).arg(&per_split).arg(&scale)
                .arg(&pt).arg(&sh);
        });
        launch_k!(self, "attn_split_combine", cfg1(n_heads, 256), |b| {
            b.arg(partial).arg(&oa).arg(&head_dim).arg(&n_split);
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_q8(
        &self,
        k_src: &impl DevAddr,
        v_src: &impl DevAddr,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        slot_pos: u32,
        pages: Option<KvPages>,
    ) -> Result<()> {
        let (ka, va) = (k_src.addr(), v_src.addr());
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let blocks = n_head_kv * (head_dim / 32);
        launch_k!(self, "kv_store_q8", cfg1(blocks, 32), |b| {
            b.arg(&ka).arg(&va).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale)
                .arg(&n_head_kv).arg(&head_dim).arg(&max_seq).arg(&slot_pos).arg(&pt).arg(&sh);
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_q8(
        &self,
        q: &impl DevAddr,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        out: &impl DevAddr,
        n_heads: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        start_pos: u32,
        seq_len: u32,
        scale: f32,
        pages: Option<KvPages>,
    ) -> Result<()> {
        let n_pos = seq_len.saturating_sub(start_pos);
        self.attn_split_q8(q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_head_kv, head_dim, max_seq, None, start_pos, n_pos, scale, pages)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_q8_sel(
        &self,
        q: &impl DevAddr,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        out: &impl DevAddr,
        n_heads: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        sel: &impl DevAddr,
        n_sel: u32,
        scale: f32,
        pages: Option<KvPages>,
    ) -> Result<()> {
        self.attn_split_q8(q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_head_kv, head_dim, max_seq, Some(sel.addr()), 0, n_sel, scale, pages)
    }
    #[allow(clippy::too_many_arguments)]
    fn attn_split_q8(
        &self,
        q: &impl DevAddr,
        k_cache: &CudaSlice<u8>,
        k_scale: &CudaSlice<u16>,
        v_cache: &CudaSlice<u8>,
        v_scale: &CudaSlice<u16>,
        out: &impl DevAddr,
        n_heads: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        sel: Option<u64>,
        start_pos: u32,
        n_pos: u32,
        scale: f32,
        pages: Option<KvPages>,
    ) -> Result<()> {
        if head_dim > 512 || head_dim % 32 != 0 {
            bail!("gqa attention q8 butuh head_dim <= 512 kelipatan 32 (dapat {head_dim})");
        }
        if n_head_kv == 0 || n_heads % n_head_kv != 0 {
            bail!("gqa attention: n_heads {n_heads} bukan kelipatan n_head_kv {n_head_kv}");
        }
        const MIN_PER_SPLIT: u32 = 64;
        const MAX_SPLIT: u32 = 64;
        let n_split = n_pos.div_ceil(MIN_PER_SPLIT).clamp(1, MAX_SPLIT);
        let per_split = n_pos.div_ceil(n_split).max(1);
        let need = (n_heads * n_split * (head_dim + 2)) as usize;
        let mut guard = self.attn_partial.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|b| b.len() < need) {
            *guard = Some(self.alloc_f32((n_heads * ATTN_PARTIAL_SPLITS.max(MAX_SPLIT) * (head_dim + 2)) as usize)?);
        }
        let partial = guard.as_ref().expect("allocated above");
        let use_sel: u32 = sel.is_some() as u32;
        let (pt, sh) = pages.map_or((0u64, 0u32), |p| (p.table, p.shift));
        let sel_a = sel.unwrap_or_else(|| self.iq3s_grid.addr());
        let (qa, oa) = (q.addr(), out.addr());
        let grouped = !self.attn_per_head && head_dim == 256 && n_heads == 8 * n_head_kv && qa % 16 == 0;
        let (kname, cfg) = if grouped {
            ("attn_gqa8_q8_partial", LaunchConfig { grid_dim: (n_head_kv, n_split, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        } else {
            ("attn_split_q8_partial", LaunchConfig { grid_dim: (n_heads.max(1), n_split, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })
        };
        launch_k!(self, kname, cfg, |b| {
            b.arg(&qa).arg(k_cache).arg(k_scale).arg(v_cache).arg(v_scale).arg(partial)
                .arg(&n_heads).arg(&n_head_kv).arg(&head_dim)
                .arg(&max_seq).arg(&sel_a).arg(&use_sel).arg(&start_pos).arg(&n_pos).arg(&per_split).arg(&scale)
                .arg(&pt).arg(&sh);
        });
        launch_k!(self, "attn_split_combine", cfg1(n_heads, 256), |b| {
            b.arg(partial).arg(&oa).arg(&head_dim).arg(&n_split);
        });
        Ok(())
    }
    pub fn mul_sigmoid_gate(&self, x: &impl DevAddr, gate: &impl DevAddr, len: u32) -> Result<()> {
        let (xa, ga) = (x.addr(), gate.addr());
        launch_k!(self, "mul_sigmoid_gate", Self::elem_cfg(len), |b| {
            b.arg(&xa).arg(&ga).arg(&len);
        });
        Ok(())
    }
    pub fn add_sigmoid_scalar_mul(&self, acc: &impl DevAddr, x: &impl DevAddr, gate_ptr: &impl DevAddr, len: u32) -> Result<()> {
        self.add_sigmoid_scalar_mul_rows(acc, x, gate_ptr, len, 1)
    }
    /// Per row t: `acc_t += x_t * sigmoid(gate[t])` (acc/x rows of `len`, one gate scalar per row).
    pub fn add_sigmoid_scalar_mul_rows(&self, acc: &impl DevAddr, x: &impl DevAddr, gate: &impl DevAddr, len: u32,
                                       rows: u32) -> Result<()> {
        let (aa, xa, ga) = (acc.addr(), x.addr(), gate.addr());
        launch_k!(self, "add_sigmoid_scalar_mul", cfg2(len.div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&aa).arg(&xa).arg(&ga).arg(&len);
        });
        Ok(())
    }
    pub fn ple_gated(&self, key_n: &impl DevAddr, query_n: &impl DevAddr, value: &impl DevAddr,
                     gated: &impl DevAddr, embd: u32, hc: u32) -> Result<()> {
        self.ple_gated_rows(key_n, query_n, value, gated, embd, hc, 1)
    }
    pub fn ple_gated_rows(&self, key_n: &impl DevAddr, query_n: &impl DevAddr, value: &impl DevAddr,
                          gated: &impl DevAddr, embd: u32, hc: u32, rows: u32) -> Result<()> {
        let (ka, qa, va, ga) = (key_n.addr(), query_n.addr(), value.addr(), gated.addr());
        launch_k!(self, "ple_compute_gated", cfg2(hc, rows, 256), |b| {
            b.arg(&ka).arg(&qa).arg(&va).arg(&ga).arg(&embd).arg(&hc);
        });
        Ok(())
    }
    pub fn add_three_inplace(&self, dst: &impl DevAddr, a: &impl DevAddr, b_: &impl DevAddr, len: u32) -> Result<()> {
        let (da, aa, ba) = (dst.addr(), a.addr(), b_.addr());
        launch_k!(self, "add_three_inplace", Self::elem_cfg(len), |b| {
            b.arg(&da).arg(&aa).arg(&ba).arg(&len);
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple_norm_gate_norm_rows(
        &self,
        key: &impl DevAddr,
        query: &impl DevAddr,
        value: &impl DevAddr,
        w: &CudaSlice<u8>,
        wk_off: u64,
        wq_off: u64,
        wc_off: u64,
        gated: &impl DevAddr,
        normed: &impl DevAddr,
        embd: u32,
        hc: u32,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        let (ka, qa, va, ga, na) = (key.addr(), query.addr(), value.addr(), gated.addr(), normed.addr());
        launch_k!(self, "ple_norm_gate_norm", cfg2(hc, rows, 256), |b| {
            b.arg(&ka).arg(&qa).arg(&va).arg(w).arg(&wk_off).arg(&wq_off).arg(&wc_off)
                .arg(&ga).arg(&na).arg(&embd).arg(&hc).arg(&eps);
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn add_three_rmsnorm_rows(
        &self,
        dst: &impl DevAddr,
        a: &impl DevAddr,
        b_: &impl DevAddr,
        embd: u32,
        hc: u32,
        w: &CudaSlice<u8>,
        w_off: u64,
        y: &impl DevAddr,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        let (da, aa, ba, ya) = (dst.addr(), a.addr(), b_.addr(), y.addr());
        launch_k!(self, "add_three_rmsnorm", cfg2(hc, rows, 256), |b| {
            b.arg(&da).arg(&aa).arg(&ba).arg(&embd).arg(&hc).arg(w).arg(&w_off).arg(&ya).arg(&eps);
        });
        Ok(())
    }

    // ---- Gemma 4 CUDA wrappers ----

    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_rmsnorm_scaled(
        &self,
        x: &impl DevAddr,
        w: Option<(&CudaSlice<u8>, u64)>,
        y: &impl DevAddr,
        len: u32,
        eps: f32,
        scale: f32,
        rows: u32,
    ) -> Result<()> {
        let (xa, ya) = (x.addr(), y.addr());
        let (wa, wo) = w.map_or((0u64, 0u64), |(buf, off)| (buf.addr(), off));
        launch_k!(self, "gemma4_rmsnorm_scaled", cfg1(rows, 256), |b| {
            b.arg(&xa).arg(&wa).arg(&wo).arg(&ya).arg(&len).arg(&eps).arg(&scale);
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_head_norm_rope(
        &self,
        vec: &impl DevAddr,
        w: Option<(&CudaSlice<u8>, u64)>,
        freq_factors: Option<&impl DevAddr>,
        n_heads: u32,
        head_dim: u32,
        pos0: u32,
        d_pos: Option<&impl DevAddr>,
        rope_base: f32,
        eps: f32,
        apply_rope: bool,
        rows: u32,
    ) -> Result<()> {
        let va = vec.addr();
        let (wa, wo) = w.map_or((0u64, 0u64), |(buf, off)| (buf.addr(), off));
        let fa = freq_factors.map_or(0u64, DevAddr::addr);
        let dp = d_pos.map_or(0u64, DevAddr::addr);
        let ar = u32::from(apply_rope);
        launch_k!(self, "gemma4_head_norm_rope", cfg2(n_heads, rows, 256), |b| {
            b.arg(&va).arg(&wa).arg(&wo).arg(&fa).arg(&n_heads).arg(&head_dim)
                .arg(&pos0).arg(&dp).arg(&rope_base).arg(&eps).arg(&ar);
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_kv_store_f16(
        &self,
        k_src: &impl DevAddr,
        v_src: &impl DevAddr,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        pos0: u32,
        d_pos: Option<&impl DevAddr>,
        is_ring: bool,
        rows: u32,
    ) -> Result<()> {
        let (ka, va) = (k_src.addr(), v_src.addr());
        let dp = d_pos.map_or(0u64, DevAddr::addr);
        let ring = u32::from(is_ring);
        let total = n_head_kv * head_dim;
        launch_k!(self, "gemma4_kv_store_f16", cfg2(total.div_ceil(ELEM_BLOCK), rows, ELEM_BLOCK), |b| {
            b.arg(&ka).arg(&va).arg(k_cache).arg(v_cache).arg(&n_head_kv).arg(&head_dim)
                .arg(&max_seq).arg(&pos0).arg(&dp).arg(&ring).arg(&rows);
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_gqa_attn_f16(
        &self,
        q: &impl DevAddr,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        out: &impl DevAddr,
        part: &impl DevAddr,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        pos0: u32,
        d_pos: Option<&impl DevAddr>,
        is_ring: bool,
        swa_window: u32,
        attn_scale: f32,
        n_splits: u32,
        rows: u32,
    ) -> Result<()> {
        let (qa, oa, pa) = (q.addr(), out.addr(), part.addr());
        let dp = d_pos.map_or(0u64, DevAddr::addr);
        let ring = u32::from(is_ring);
        let group = (n_head / n_head_kv.max(1)).clamp(1, 8);
        let cfg = LaunchConfig {
            grid_dim: (n_head_kv, n_splits, rows),
            block_dim: (32 * group, 1, 1),
            shared_mem_bytes: 0,
        };
        launch_k!(self, "gemma4_gqa_attn_f16_splitk", cfg, |b| {
            b.arg(&qa).arg(k_cache).arg(v_cache).arg(&oa).arg(&pa).arg(&n_head).arg(&n_head_kv)
                .arg(&head_dim).arg(&max_seq).arg(&pos0).arg(&dp).arg(&ring).arg(&swa_window)
                .arg(&attn_scale).arg(&n_splits);
        });
        if n_splits > 1 {
            launch_k!(self, "gemma4_gqa_attn_f16_reduce", cfg2(n_head, rows, 256), |b| {
                b.arg(&pa).arg(&oa).arg(&n_head).arg(&head_dim).arg(&n_splits);
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemma4_post_moe(
        &self,
        attn_out: &impl DevAddr,
        mlp_out: &impl DevAddr,
        moe_raw: &impl DevAddr,
        w: &CudaSlice<u8>,
        post2_off: u64,
        post_ffw_off: u64,
        out_scale_off: u64,
        x_out: &impl DevAddr,
        embd: u32,
        eps: f32,
        rows: u32,
    ) -> Result<()> {
        let (aa, ma, mra, xa) = (attn_out.addr(), mlp_out.addr(), moe_raw.addr(), x_out.addr());
        launch_k!(self, "gemma4_post_moe", cfg1(rows, 256), |b| {
            b.arg(&aa).arg(&ma).arg(&mra).arg(w).arg(&post2_off).arg(&post_ffw_off)
                .arg(&out_scale_off).arg(&xa).arg(&embd).arg(&eps);
        });
        Ok(())
    }

    pub fn geglu_separate_rows(&self, gate: &impl DevAddr, up: &impl DevAddr, out: &impl DevAddr, len: u32) -> Result<()> {
        let (ga, ua, oa) = (gate.addr(), up.addr(), out.addr());
        launch_elem!(self, "geglu_separate", len, |b| {
            b.arg(&ga).arg(&ua).arg(&oa).arg(&len);
        });
        Ok(())
    }

    pub fn gemma4_add(&self, a: &impl DevAddr, b_: &impl DevAddr, out: &impl DevAddr, len: u32) -> Result<()> {
        let (aa, ba, oa) = (a.addr(), b_.addr(), out.addr());
        launch_elem!(self, "gemma4_add", len, |b| {
            b.arg(&aa).arg(&ba).arg(&oa).arg(&len);
        });
        Ok(())
    }

    pub fn gemma4_softcap(&self, logits: &impl DevAddr, len: u32, cap: f32) -> Result<()> {
        let la = logits.addr();
        launch_elem!(self, "gemma4_softcap", len, |b| {
            b.arg(&la).arg(&len).arg(&cap);
        });
        Ok(())
    }
    pub fn swiglu_separate(&self, gate: &impl DevAddr, up: &impl DevAddr, out: &impl DevAddr, len: u32, limit: f32) -> Result<()> {
        let (ga, ua, oa) = (gate.addr(), up.addr(), out.addr());
        launch_k!(self, "swiglu_separate", Self::elem_cfg(len), |b| {
            b.arg(&ga).arg(&ua).arg(&oa).arg(&len).arg(&limit);
        });
        Ok(())
    }

    /// Queues all selected experts of one MoE layer (`moe_out = Σ w_i · FFN_i(moe_in)`); no sync.
    pub fn moe_experts(&self, moe_in: &impl DevAddr, experts: &[(usize, SlotTensorOffsets, f32)],
                       moe_out: &impl DevAddr, embd: u32, use_swiglu: bool, clamp_limit: f32) -> Result<()> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.enqueue_experts(&st, moe_in, experts, moe_out, embd, use_swiglu, clamp_limit)
    }
}
