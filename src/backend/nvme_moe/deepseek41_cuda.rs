//! DeepSeek-V4.1-Flash (`deepseek41`) NVMe-MoE engine for NVIDIA GPUs (CUDA).
//!
//! Everything except the routed experts is resident on the GPUs (layers split into two
//! contiguous ranges, the hidden stream hops between GPUs through the host). Routed experts
//! (384 per layer, top-6) are streamed from NVMe through the host `NvmeExpertCache` (O_DIRECT)
//! into a per-GPU VRAM expert LRU. The Engram tables stay on disk; 24 rows per Engram layer are
//! read per token.
//!
//! Reference implementation: llama.cpp b12973 `src/models/deepseek41.cpp`. Architecture notes:
//! /home/dev/deepseek-dev/DS41_NOTES.md.
//!
//! Status: single sequence, token-by-token forward (prompt processed one token at a time).

#[cfg(feature = "nvme-cuda")]
pub mod engine {
    use std::collections::HashMap;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Context, Result};
    use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
    use tracing::info;

    use crate::backend::nvme_moe::cache::{ExpertKey, NvmeExpertCache, SlotTensorOffsets};
    use crate::backend::nvme_moe::cuda::{at, DevAddr};
    use crate::backend::nvme_moe::deepseek41_common::{dequant_row, route_ref, row_bytes, Ds41Hparams};
    use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex, GgufTensorInfo, MoeModelPlan};

    const KERNEL_SRC: &str = include_str!("deepseek41_kernels.cu");
    const TABLES_SRC: &str = include_str!("deepseek41_tables.cuh");

    const KERNELS: &[&str] = &[
        "ds_mv_f32", "ds_mv_f16", "ds_mv_bf16", "ds_mv_q8_0", "ds_mv_iq4_nl", "ds_mv_q5_k",
        "ds_mv_iq2_xxs", "ds_mv_iq2_xs", "ds_mv_iq1_m",
        "ds_mv_f32_b", "ds_mv_f16_b", "ds_mv_bf16_b", "ds_mv_q8_0_b", "ds_mv_iq4_nl_b", "ds_mv_q5_k_b",
        "ds_mv_iq2_xxs_b", "ds_mv_iq2_xs_b", "ds_mv_iq1_m_b",
        "ds_mv_f32_m", "ds_mv_f16_m", "ds_mv_bf16_m", "ds_mv_q8_0_m", "ds_mv_iq4_nl_m", "ds_mv_q5_k_m",
        "ds_mv_iq2_xxs_m", "ds_mv_iq2_xs_m", "ds_mv_iq1_m_m",
        "ds_mv_q4_k", "ds_mv_q6_k", "ds_mv_iq3_xxs", "ds_mv_iq2_s", "ds_mv_mxfp4",
        "ds_mv_q4_k_b", "ds_mv_q6_k_b", "ds_mv_iq3_xxs_b", "ds_mv_iq2_s_b", "ds_mv_mxfp4_b",
        "ds_mv_q4_k_m", "ds_mv_q6_k_m", "ds_mv_iq3_xxs_m", "ds_mv_iq2_s_m", "ds_mv_mxfp4_m",
        "ds_gather_iq4_nl", "ds_gather_q5_k", "ds_gather_q8_0", "ds_gather_f32",
        "ds_rmsnorm", "ds_rope_tail", "ds_hc_mixes", "ds_hc_pre", "ds_hc_post", "ds_hc_init", "ds_engram",
        "ds_swiglu_clamp", "ds_axpy", "ds_add", "ds_compress", "ds_attn", "ds_idx_score", "ds_copy",
        "ds_concat2", "ds_scale",
        "ds4_comp_emit", "ds4_ring_store", "ds4_add_ape", "ds_rope_tail_b", "ds4_hc_head",
    ];

    /// Keys one attention call can see (window + compressed rows); DS_ATTN_MAXK in the kernel.
    pub const ATTN_MAXK: usize = 4096;

    pub fn kernel_source() -> String {
        format!("{TABLES_SRC}\n{KERNEL_SRC}")
    }

    pub fn mv_kernel(t: GgmlType) -> Result<&'static str> {
        Ok(match t {
            GgmlType::F32 => "ds_mv_f32",
            GgmlType::F16 => "ds_mv_f16",
            GgmlType::BF16 => "ds_mv_bf16",
            GgmlType::Q8_0 => "ds_mv_q8_0",
            GgmlType::IQ4NL => "ds_mv_iq4_nl",
            GgmlType::Q5K => "ds_mv_q5_k",
            GgmlType::IQ2XXS => "ds_mv_iq2_xxs",
            GgmlType::IQ2XS => "ds_mv_iq2_xs",
            GgmlType::IQ1M => "ds_mv_iq1_m",
            GgmlType::Q4K => "ds_mv_q4_k",
            GgmlType::Q6K => "ds_mv_q6_k",
            GgmlType::IQ3XXS => "ds_mv_iq3_xxs",
            GgmlType::IQ2S => "ds_mv_iq2_s",
            GgmlType::MXFP4 => "ds_mv_mxfp4",
            other => bail!("matvec CUDA deepseek41 untuk {other:?} belum ada"),
        })
    }

    /// One GPU: its stream and the compiled deepseek41 kernels.
    pub struct DsGpu {
        pub ordinal: usize,
        pub name: String,
        pub stream: Arc<CudaStream>,
        funcs: HashMap<&'static str, CudaFunction>,
    }

    pub(crate) fn elem_cfg(n: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: (n.div_ceil(256).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
    }

    impl DsGpu {
        pub fn new(ordinal: usize) -> Result<Self> {
            let ctx = CudaContext::new(ordinal).map_err(|e| anyhow!("gagal membuka CUDA device {ordinal}: {e:?}"))?;
            let name = ctx.name().unwrap_or_else(|_| format!("cuda:{ordinal}"));
            let stream = ctx.default_stream();
            let ptx = cudarc::nvrtc::compile_ptx(kernel_source())
                .map_err(|e| anyhow!("NVRTC gagal compile kernel deepseek41: {e}"))?;
            let module = ctx.load_module(ptx).map_err(|e| anyhow!("gagal memuat modul CUDA: {e:?}"))?;
            let mut funcs = HashMap::new();
            for &k in KERNELS {
                funcs.insert(k, module.load_function(k).map_err(|e| anyhow!("kernel '{k}' tidak ditemukan: {e:?}"))?);
            }
            Ok(Self { ordinal, name, stream, funcs })
        }

        pub(crate) fn f(&self, k: &str) -> Result<&CudaFunction> {
            self.funcs.get(k).ok_or_else(|| anyhow!("kernel {k} tidak dimuat"))
        }

        pub fn upload_u8(&self, b: &[u8]) -> Result<CudaSlice<u8>> {
            self.stream.clone_htod(b).map_err(|e| anyhow!("upload {} B gagal: {e:?}", b.len()))
        }
        pub fn upload_f32(&self, b: &[f32]) -> Result<CudaSlice<f32>> {
            self.stream.clone_htod(b).map_err(|e| anyhow!("upload f32 gagal: {e:?}"))
        }
        pub fn upload_u32(&self, b: &[u32]) -> Result<CudaSlice<u32>> {
            self.stream.clone_htod(b).map_err(|e| anyhow!("upload u32 gagal: {e:?}"))
        }
        pub fn alloc_f32(&self, n: usize) -> Result<CudaSlice<f32>> {
            self.stream.alloc_zeros::<f32>(n.max(1)).map_err(|e| anyhow!("alokasi {n} f32 gagal: {e:?}"))
        }
        pub fn alloc_u8(&self, n: usize) -> Result<CudaSlice<u8>> {
            self.stream.alloc_zeros::<u8>(n.max(1)).map_err(|e| anyhow!("alokasi {n} B gagal: {e:?}"))
        }
        pub fn alloc_u32(&self, n: usize) -> Result<CudaSlice<u32>> {
            self.stream.alloc_zeros::<u32>(n.max(1)).map_err(|e| anyhow!("alokasi {n} u32 gagal: {e:?}"))
        }
        pub(crate) fn bind(&self) -> Result<()> {
            self.stream.context().bind_to_thread().map_err(|e| anyhow!("bind CUDA context gagal: {e:?}"))
        }
        /// Blocking host -> device copy to a raw device address.
        fn htod_raw<T: cudarc::driver::DeviceRepr>(&self, src: &[T], dst: u64) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            self.bind()?;
            unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, self.stream.cu_stream()) }
                .map_err(|e| anyhow!("H2D gagal: {e:?}"))?;
            self.sync()
        }
        pub fn htod_f32(&self, src: &[f32], dst: &impl DevAddr) -> Result<()> {
            self.htod_raw(src, dst.addr())
        }
        pub fn htod_u32(&self, src: &[u32], dst: &impl DevAddr) -> Result<()> {
            self.htod_raw(src, dst.addr())
        }
        pub fn htod_u8(&self, src: &[u8], dst: &impl DevAddr) -> Result<()> {
            self.htod_raw(src, dst.addr())
        }
        /// Async host -> device copy (no sync): `src` must be pinned and stay valid until the
        /// next `sync()` of this GPU.
        pub fn htod_u8_async(&self, src: &[u8], dst: &impl DevAddr) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            self.bind()?;
            unsafe { cudarc::driver::result::memcpy_htod_async(dst.addr(), src, self.stream.cu_stream()) }
                .map_err(|e| anyhow!("H2D async gagal: {e:?}"))
        }
        /// Blocking device -> host copy (synchronises the stream).
        pub fn dtoh_f32(&self, src: &impl DevAddr, out: &mut [f32]) -> Result<()> {
            if out.is_empty() {
                return Ok(());
            }
            self.bind()?;
            unsafe { cudarc::driver::result::memcpy_dtoh_async(out, src.addr(), self.stream.cu_stream()) }
                .map_err(|e| anyhow!("D2H gagal: {e:?}"))?;
            self.sync()
        }
        pub fn sync(&self) -> Result<()> {
            self.stream.synchronize().map_err(|e| anyhow!("sync gagal: {e:?}"))
        }

        /// y = W x for a ggml matrix stored at `w + off` (rows x cols, type t).
        #[allow(clippy::too_many_arguments)]
        pub fn matvec(&self, w: &impl DevAddr, off: usize, t: GgmlType, rows: usize, cols: usize, x: &impl DevAddr, y: &impl DevAddr) -> Result<()> {
            let k = mv_kernel(t)?;
            let (wa, xa, ya) = (w.addr(), x.addr(), y.addr());
            let (r, c, o) = (rows as u32, cols as u32, off as u64);
            let mut b = self.stream.launch_builder(self.f(k)?);
            b.arg(&wa).arg(&xa).arg(&ya).arg(&r).arg(&c).arg(&o);
            let cfg = LaunchConfig { grid_dim: (r.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {k} gagal: {e:?}"))
        }

        /// Batched: y_t = W x_t for t < n (x_t = x + t*xs, y_t = y + t*ys floats).
        #[allow(clippy::too_many_arguments)]
        pub fn matvec_b(&self, w: &impl DevAddr, off: usize, t: GgmlType, rows: usize, cols: usize, x: &impl DevAddr, xs: usize, y: &impl DevAddr, ys: usize, n: usize) -> Result<()> {
            let k = format!("{}_b", mv_kernel(t)?);
            let (wa, xa, ya) = (w.addr(), x.addr(), y.addr());
            let (r, c, o, xs, ys) = (rows as u32, cols as u32, off as u64, xs as u32, ys as u32);
            let f = self.funcs.iter().find(|(name, _)| **name == k.as_str()).map(|(_, f)| f).ok_or_else(|| anyhow!("kernel {k}"))?;
            let mut b = self.stream.launch_builder(f);
            b.arg(&wa).arg(&xa).arg(&ya).arg(&r).arg(&c).arg(&o).arg(&xs).arg(&ys);
            let cfg = LaunchConfig { grid_dim: (r.div_ceil(4), n as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {k} gagal: {e:?}"))
        }

        /// Multi-token y_t = W x_t (t < n): like `matvec_b`, but each block serves 8 tokens so the
        /// weights are read once per 8 tokens. Falls back to `matvec` for n == 1.
        #[allow(clippy::too_many_arguments)]
        pub fn matmul(&self, w: &impl DevAddr, off: usize, t: GgmlType, rows: usize, cols: usize, x: &impl DevAddr, xs: usize, y: &impl DevAddr, ys: usize, n: usize) -> Result<()> {
            if n == 1 {
                return self.matvec(w, off, t, rows, cols, x, y);
            }
            if std::env::var_os("CMOD_DS41_NO_MM").is_some() {
                return self.matvec_b(w, off, t, rows, cols, x, xs, y, ys, n);
            }
            let k = format!("{}_m", mv_kernel(t)?);
            let (wa, xa, ya) = (w.addr(), x.addr(), y.addr());
            let (r, c, o, xs, ys, nn) = (rows as u32, cols as u32, off as u64, xs as u32, ys as u32, n as u32);
            let f = self.funcs.iter().find(|(name, _)| **name == k.as_str()).map(|(_, f)| f).ok_or_else(|| anyhow!("kernel {k}"))?;
            let mut b = self.stream.launch_builder(f);
            b.arg(&wa).arg(&xa).arg(&ya).arg(&r).arg(&c).arg(&o).arg(&xs).arg(&ys).arg(&nn);
            let cfg = LaunchConfig { grid_dim: (r.div_ceil(4), nn.div_ceil(8), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {k} gagal: {e:?}"))
        }

        pub fn gather_rows(&self, t: GgmlType, w: &impl DevAddr, off: usize, ids: &impl DevAddr, n_ids: usize, cols: usize, out: &impl DevAddr) -> Result<()> {
            let k = match t {
                GgmlType::IQ4NL => "ds_gather_iq4_nl",
                GgmlType::Q5K => "ds_gather_q5_k",
                GgmlType::Q8_0 => "ds_gather_q8_0",
                GgmlType::F32 => "ds_gather_f32",
                other => bail!("gather {other:?} belum didukung"),
            };
            let (wa, ia, oa) = (w.addr(), ids.addr(), out.addr());
            let (n, c, o) = (n_ids as u32, cols as u32, off as u64);
            let mut b = self.stream.launch_builder(self.f(k)?);
            b.arg(&wa).arg(&ia).arg(&oa).arg(&n).arg(&c).arg(&o);
            let cfg = LaunchConfig { grid_dim: (n.div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch {k} gagal: {e:?}"))
        }

        /// rows independent rmsnorms of n elements; w = None -> no weight.
        pub fn rmsnorm(&self, x: &impl DevAddr, w: Option<&CudaSlice<f32>>, y: &impl DevAddr, n: usize, rows: usize, eps: f32) -> Result<()> {
            let (xa, ya) = (x.addr(), y.addr());
            let wa = w.map(|w| w.addr()).unwrap_or(0);
            let has_w: u32 = w.is_some() as u32;
            let n32 = n as u32;
            let mut b = self.stream.launch_builder(self.f("ds_rmsnorm")?);
            b.arg(&xa).arg(&wa).arg(&ya).arg(&n32).arg(&eps).arg(&has_w);
            let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_rmsnorm gagal: {e:?}"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn rope_tail(&self, x: &impl DevAddr, n_heads: usize, dim: usize, n_rot: usize, pos: f32,
                         rp: &crate::backend::nvme_moe::deepseek41_common::RopeParams, inverse: bool) -> Result<()> {
            let corr = rp.corr_dims(n_rot);
            let xa = x.addr();
            let (nh, d, nr, inv) = (n_heads as u32, dim as u32, n_rot as u32, inverse as u32);
            let mut b = self.stream.launch_builder(self.f("ds_rope_tail")?);
            b.arg(&xa).arg(&nh).arg(&d).arg(&nr).arg(&pos).arg(&rp.base).arg(&rp.freq_scale).arg(&rp.ext_factor)
                .arg(&rp.attn_factor).arg(&corr[0]).arg(&corr[1]).arg(&inv);
            let cfg = LaunchConfig { grid_dim: (nh, 1, 1), block_dim: ((nr / 2).max(1), 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_rope_tail gagal: {e:?}"))
        }

        pub fn hc_mixes(&self, mixes: &impl DevAddr, scale: &CudaSlice<f32>, base: &CudaSlice<f32>, out: &impl DevAddr, eps: f32, iters: u32) -> Result<()> {
            let (ma, sa, ba, oa) = (mixes.addr(), scale.addr(), base.addr(), out.addr());
            let mut b = self.stream.launch_builder(self.f("ds_hc_mixes")?);
            b.arg(&ma).arg(&sa).arg(&ba).arg(&oa).arg(&eps).arg(&iters);
            let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_hc_mixes gagal: {e:?}"))
        }

        pub fn hc_pre(&self, x: &impl DevAddr, w: &impl DevAddr, out: &impl DevAddr, n: usize) -> Result<()> {
            let (xa, wa, oa, n32) = (x.addr(), w.addr(), out.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_hc_pre")?);
            b.arg(&xa).arg(&wa).arg(&oa).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_hc_pre gagal: {e:?}"))
        }

        pub fn hc_post(&self, cur: &impl DevAddr, res: &impl DevAddr, mix: &impl DevAddr, out: &impl DevAddr, n: usize) -> Result<()> {
            let (ca, ra, ma, oa, n32) = (cur.addr(), res.addr(), mix.addr(), out.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_hc_post")?);
            b.arg(&ca).arg(&ra).arg(&ma).arg(&oa).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_hc_post gagal: {e:?}"))
        }

        pub fn hc_init(&self, src: &impl DevAddr, x: &impl DevAddr, n: usize) -> Result<()> {
            let (sa, xa, n32) = (src.addr(), x.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_hc_init")?);
            b.arg(&sa).arg(&xa).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_hc_init gagal: {e:?}"))
        }

        pub fn engram(&self, x: &impl DevAddr, kv: &impl DevAddr, egate: &CudaSlice<f32>, n: usize, eps: f32) -> Result<()> {
            let (xa, ka, ga, n32) = (x.addr(), kv.addr(), egate.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_engram")?);
            b.arg(&xa).arg(&ka).arg(&ga).arg(&n32).arg(&eps);
            let cfg = LaunchConfig { grid_dim: (4, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_engram gagal: {e:?}"))
        }

        pub fn swiglu_clamp(&self, g: &impl DevAddr, u: &impl DevAddr, out: &impl DevAddr, n: usize, lim: f32) -> Result<()> {
            let (ga, ua, oa, n32) = (g.addr(), u.addr(), out.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_swiglu_clamp")?);
            b.arg(&ga).arg(&ua).arg(&oa).arg(&n32).arg(&lim);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_swiglu_clamp gagal: {e:?}"))
        }

        pub fn axpy(&self, y: &impl DevAddr, x: &impl DevAddr, a: f32, n: usize) -> Result<()> {
            let (ya, xa, n32) = (y.addr(), x.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_axpy")?);
            b.arg(&ya).arg(&xa).arg(&a).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_axpy gagal: {e:?}"))
        }

        pub fn add(&self, y: &impl DevAddr, x: &impl DevAddr, z: &impl DevAddr, n: usize) -> Result<()> {
            let (ya, xa, za, n32) = (y.addr(), x.addr(), z.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_add")?);
            b.arg(&ya).arg(&xa).arg(&za).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_add gagal: {e:?}"))
        }

        pub fn scale(&self, x: &impl DevAddr, s: f32, n: usize) -> Result<()> {
            let (xa, n32) = (x.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_scale")?);
            b.arg(&xa).arg(&s).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_scale gagal: {e:?}"))
        }

        pub fn copy(&self, dst: &impl DevAddr, src: &impl DevAddr, n: usize) -> Result<()> {
            let (da, sa, n32) = (dst.addr(), src.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_copy")?);
            b.arg(&da).arg(&sa).arg(&n32);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_copy gagal: {e:?}"))
        }

        pub fn concat2(&self, dst: &impl DevAddr, x: &impl DevAddr, a: usize, y: &impl DevAddr, bn: usize) -> Result<()> {
            let (da, xa, ya, a32, b32) = (dst.addr(), x.addr(), y.addr(), a as u32, bn as u32);
            let mut b = self.stream.launch_builder(self.f("ds_concat2")?);
            b.arg(&da).arg(&xa).arg(&a32).arg(&ya).arg(&b32);
            unsafe { b.launch(elem_cfg(a32 + b32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_concat2 gagal: {e:?}"))
        }

        pub fn compress(&self, kvs: &impl DevAddr, scores: &impl DevAddr, comp: &impl DevAddr, n: usize, r: u32) -> Result<()> {
            let (ka, sa, ca, n32) = (kvs.addr(), scores.addr(), comp.addr(), n as u32);
            let mut b = self.stream.launch_builder(self.f("ds_compress")?);
            b.arg(&ka).arg(&sa).arg(&ca).arg(&n32).arg(&r);
            unsafe { b.launch(elem_cfg(n32)) }.map(|_| ()).map_err(|e| anyhow!("launch ds_compress gagal: {e:?}"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn attn(&self, q: &impl DevAddr, win: &impl DevAddr, win_ids: &impl DevAddr, n_win: usize,
                    comp: &impl DevAddr, comp_stride: usize, comp_ids: &impl DevAddr, n_comp: usize,
                    sinks: &CudaSlice<f32>, out: &impl DevAddr, n_head: usize, d: usize, scale: f32) -> Result<()> {
            if n_win + n_comp > ATTN_MAXK {
                bail!("ds_attn: {} key > {ATTN_MAXK}", n_win + n_comp);
            }
            let (qa, wa, wia, ca, cia, sa, oa) = (q.addr(), win.addr(), win_ids.addr(), comp.addr(), comp_ids.addr(), sinks.addr(), out.addr());
            let (nw, cs, nc, d32) = (n_win as u32, comp_stride as u32, n_comp as u32, d as u32);
            let mut b = self.stream.launch_builder(self.f("ds_attn")?);
            b.arg(&qa).arg(&wa).arg(&wia).arg(&nw).arg(&ca).arg(&cs).arg(&cia).arg(&nc).arg(&sa).arg(&oa).arg(&d32).arg(&scale);
            let cfg = LaunchConfig { grid_dim: (n_head as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_attn gagal: {e:?}"))
        }

        /// deepseek4 compressor: emits `n_blocks` rows (blocks b0..) into `out` (stride d).
        #[allow(clippy::too_many_arguments)]
        pub fn comp_emit(&self, ck: &impl DevAddr, cs: &impl DevAddr, rk: &impl DevAddr, rs: &impl DevAddr, w: usize,
                         ring_n: usize, base: usize, ratio: usize, overlap: bool, d: usize, b0: usize, n_blocks: usize,
                         out: &impl DevAddr) -> Result<()> {
            if n_blocks == 0 {
                return Ok(());
            }
            let (cka, csa, rka, rsa, oa) = (ck.addr(), cs.addr(), rk.addr(), rs.addr(), out.addr());
            let (w32, rn, b32, r32, ov, d32, b0_) = (w as u32, ring_n as u32, base as u32, ratio as u32, overlap as u32, d as u32, b0 as u32);
            let mut b = self.stream.launch_builder(self.f("ds4_comp_emit")?);
            b.arg(&cka).arg(&csa).arg(&rka).arg(&rsa).arg(&w32).arg(&rn).arg(&b32).arg(&r32).arg(&ov).arg(&d32).arg(&b0_).arg(&oa);
            let cfg = LaunchConfig { grid_dim: (d32.div_ceil(128), n_blocks as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds4_comp_emit gagal: {e:?}"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn ring_store(&self, ck: &impl DevAddr, cs: &impl DevAddr, rk: &impl DevAddr, rs: &impl DevAddr, w: usize,
                          ring_n: usize, base: usize, n: usize) -> Result<()> {
            let (cka, csa, rka, rsa) = (ck.addr(), cs.addr(), rk.addr(), rs.addr());
            let (w32, rn, b32, n32) = (w as u32, ring_n as u32, base as u32, n as u32);
            let mut b = self.stream.launch_builder(self.f("ds4_ring_store")?);
            b.arg(&cka).arg(&csa).arg(&rka).arg(&rsa).arg(&w32).arg(&rn).arg(&b32).arg(&n32);
            let cfg = LaunchConfig { grid_dim: (w32.div_ceil(256), n.min(ring_n) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds4_ring_store gagal: {e:?}"))
        }

        pub fn add_ape(&self, sc: &impl DevAddr, ape: &CudaSlice<f32>, w: usize, ratio: usize, base: usize, n: usize) -> Result<()> {
            let (sa, aa) = (sc.addr(), ape.addr());
            let (w32, r32, b32) = (w as u32, ratio as u32, base as u32);
            let mut b = self.stream.launch_builder(self.f("ds4_add_ape")?);
            b.arg(&sa).arg(&aa).arg(&w32).arg(&r32).arg(&b32);
            let cfg = LaunchConfig { grid_dim: (w32.div_ceil(256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds4_add_ape gagal: {e:?}"))
        }

        /// `rows` rows (stride `row_stride`) of `n_heads` x `dim`; row r roped at pos0 + r * pos_step.
        #[allow(clippy::too_many_arguments)]
        pub fn rope_tail_b(&self, x: &impl DevAddr, rows: usize, row_stride: usize, n_heads: usize, dim: usize, n_rot: usize,
                           pos0: f32, pos_step: f32, rp: &crate::backend::nvme_moe::deepseek41_common::RopeParams, inverse: bool) -> Result<()> {
            if rows == 0 {
                return Ok(());
            }
            let corr = rp.corr_dims(n_rot);
            let xa = x.addr();
            let (nh, d, nr, rs, inv) = (n_heads as u32, dim as u32, n_rot as u32, row_stride as u32, inverse as u32);
            let mut b = self.stream.launch_builder(self.f("ds_rope_tail_b")?);
            b.arg(&xa).arg(&nh).arg(&d).arg(&nr).arg(&rs).arg(&pos0).arg(&pos_step).arg(&rp.base).arg(&rp.freq_scale)
                .arg(&rp.ext_factor).arg(&rp.attn_factor).arg(&corr[0]).arg(&corr[1]).arg(&inv);
            let cfg = LaunchConfig { grid_dim: (nh, rows as u32, 1), block_dim: ((nr / 2).max(1), 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_rope_tail_b gagal: {e:?}"))
        }

        pub fn hc_head(&self, m: &impl DevAddr, scale: &CudaSlice<f32>, base: &CudaSlice<f32>, out: &impl DevAddr, eps: f32) -> Result<()> {
            let (ma, sa, ba, oa) = (m.addr(), scale.addr(), base.addr(), out.addr());
            let mut b = self.stream.launch_builder(self.f("ds4_hc_head")?);
            b.arg(&ma).arg(&sa).arg(&ba).arg(&oa).arg(&eps);
            let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds4_hc_head gagal: {e:?}"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn idx_score(&self, iq: &impl DevAddr, iw: &impl DevAddr, comp: &impl DevAddr, stride: usize, koff: usize,
                         n_rows: usize, hi: usize, di: usize, score: &impl DevAddr) -> Result<()> {
            let (qa, wa, ca, sa) = (iq.addr(), iw.addr(), comp.addr(), score.addr());
            let (st, ko, nr, h, d) = (stride as u32, koff as u32, n_rows as u32, hi as u32, di as u32);
            let mut b = self.stream.launch_builder(self.f("ds_idx_score")?);
            b.arg(&qa).arg(&wa).arg(&ca).arg(&st).arg(&ko).arg(&nr).arg(&h).arg(&d).arg(&sa);
            let cfg = LaunchConfig { grid_dim: (nr.div_ceil(4).max(1), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.map(|_| ()).map_err(|e| anyhow!("launch ds_idx_score gagal: {e:?}"))
        }
    }

    // ============================== model ==============================

    /// A resident weight matrix (rows x cols, ggml type) on one GPU.
    pub struct DTensor {
        pub buf: CudaSlice<u8>,
        pub ty: GgmlType,
        pub cols: usize,
        pub rows: usize,
    }

    impl DTensor {
        pub(crate) fn mv(&self, g: &DsGpu, x: &impl DevAddr, y: &impl DevAddr) -> Result<()> {
            g.matvec(&self.buf, 0, self.ty, self.rows, self.cols, x, y)
        }
    }

    pub(crate) struct Loader<'a> {
        files: Vec<File>,
        by_name: HashMap<&'a str, &'a GgufTensorInfo>,
        pub(crate) bytes: u64,
    }

    impl<'a> Loader<'a> {
        pub(crate) fn new(idx: &'a GgufIndex) -> Result<Self> {
            let files = idx
                .shard_paths
                .iter()
                .map(|p| File::open(p).with_context(|| format!("buka {}", p.display())))
                .collect::<Result<Vec<_>>>()?;
            let by_name = idx.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
            Ok(Self { files, by_name, bytes: 0 })
        }
        pub(crate) fn info(&self, name: &str) -> Result<&'a GgufTensorInfo> {
            self.by_name.get(name).copied().ok_or_else(|| anyhow!("tensor {name} tidak ada di GGUF"))
        }
        #[allow(dead_code)]
        pub(crate) fn has(&self, name: &str) -> bool {
            self.by_name.contains_key(name)
        }
        pub(crate) fn read(&mut self, info: &GgufTensorInfo) -> Result<Vec<u8>> {
            let mut buf = vec![0u8; info.byte_len as usize];
            self.files[info.shard_idx as usize]
                .read_exact_at(&mut buf, info.abs_offset)
                .with_context(|| format!("baca tensor {}", info.name))?;
            self.bytes += info.byte_len;
            Ok(buf)
        }
        pub(crate) fn mat(&mut self, g: &DsGpu, name: &str) -> Result<DTensor> {
            let info = self.info(name)?;
            let cols = info.dims[0] as usize;
            let rows = info.dims[1..].iter().product::<u64>() as usize;
            let b = self.read(info)?;
            Ok(DTensor { buf: g.upload_u8(&b)?, ty: info.ggml_type, cols, rows })
        }
        pub(crate) fn host_f32(&mut self, name: &str) -> Result<Vec<f32>> {
            let info = self.info(name)?;
            let n = info.dims.iter().product::<u64>() as usize;
            let b = self.read(info)?;
            let mut out = vec![0f32; n];
            dequant_row(info.ggml_type, &b, &mut out)?;
            Ok(out)
        }
        pub(crate) fn vec_f32(&mut self, g: &DsGpu, name: &str) -> Result<CudaSlice<f32>> {
            let v = self.host_f32(name)?;
            g.upload_f32(&v)
        }
    }

    struct CompW {
        wkv: DTensor,
        wgate: Option<DTensor>,
        norm: CudaSlice<f32>,
        idx_k: DTensor,
        idx_k_norm: CudaSlice<f32>,
    }
    struct IdxW {
        q_b: DTensor,
        proj: DTensor,
    }
    struct EngW {
        kv: DTensor,
        gate: CudaSlice<f32>,
    }

    struct LayerW {
        gpu: usize,
        attn_norm: CudaSlice<f32>,
        sinks: CudaSlice<f32>,
        wq_a: DTensor,
        q_a_norm: CudaSlice<f32>,
        wq_b: DTensor,
        wkv: DTensor,
        kv_norm: CudaSlice<f32>,
        wo_a: DTensor,
        wo_b: DTensor,
        hc_attn_fn: DTensor,
        hc_attn_scale: CudaSlice<f32>,
        hc_attn_base: CudaSlice<f32>,
        hc_ffn_fn: DTensor,
        hc_ffn_scale: CudaSlice<f32>,
        hc_ffn_base: CudaSlice<f32>,
        comp: Option<CompW>,
        idx: Option<IdxW>,
        eng: Option<EngW>,
        gate_inp: DTensor,
        probs_b: Vec<f32>,
        ffn_norm: CudaSlice<f32>,
        sh_gate: DTensor,
        sh_up: DTensor,
        sh_down: DTensor,
    }

    fn load_layer(ld: &mut Loader, g: &DsGpu, hp: &Ds41Hparams, il: usize, gi: usize) -> Result<LayerW> {
        let n = |s: &str| format!("blk.{il}.{s}");
        let comp = if hp.kv_src[il] == il as i32 {
            Some(CompW {
                wkv: ld.mat(g, &n("attn_compressor_kv.weight"))?,
                wgate: if hp.compress_ratios[il] > 1 { Some(ld.mat(g, &n("attn_compressor_gate.weight"))?) } else { None },
                norm: ld.vec_f32(g, &n("attn_compressor_norm.weight"))?,
                idx_k: ld.mat(g, &n("indexer.attn_k.weight"))?,
                idx_k_norm: ld.vec_f32(g, &n("indexer.k_norm.weight"))?,
            })
        } else {
            None
        };
        let idx = if hp.topk_src[il] == il as i32 {
            Some(IdxW { q_b: ld.mat(g, &n("indexer.attn_q_b.weight"))?, proj: ld.mat(g, &n("indexer.proj.weight"))? })
        } else {
            None
        };
        let eng = if hp.engram_index(il).is_some() {
            Some(EngW { kv: ld.mat(g, &n("engram_kv.weight"))?, gate: ld.vec_f32(g, &n("engram_gate.weight"))? })
        } else {
            None
        };
        Ok(LayerW {
            gpu: gi,
            attn_norm: ld.vec_f32(g, &n("attn_norm.weight"))?,
            sinks: ld.vec_f32(g, &n("attn_sinks.weight"))?,
            wq_a: ld.mat(g, &n("attn_q_a.weight"))?,
            q_a_norm: ld.vec_f32(g, &n("attn_q_a_norm.weight"))?,
            wq_b: ld.mat(g, &n("attn_q_b.weight"))?,
            wkv: ld.mat(g, &n("attn_kv.weight"))?,
            kv_norm: ld.vec_f32(g, &n("attn_kv_a_norm.weight"))?,
            wo_a: ld.mat(g, &n("attn_output_a.weight"))?,
            wo_b: ld.mat(g, &n("attn_output_b.weight"))?,
            hc_attn_fn: ld.mat(g, &n("hc_attn_fn.weight"))?,
            hc_attn_scale: ld.vec_f32(g, &n("hc_attn_scale.weight"))?,
            hc_attn_base: ld.vec_f32(g, &n("hc_attn_base.weight"))?,
            hc_ffn_fn: ld.mat(g, &n("hc_ffn_fn.weight"))?,
            hc_ffn_scale: ld.vec_f32(g, &n("hc_ffn_scale.weight"))?,
            hc_ffn_base: ld.vec_f32(g, &n("hc_ffn_base.weight"))?,
            comp,
            idx,
            eng,
            gate_inp: ld.mat(g, &n("ffn_gate_inp.weight"))?,
            probs_b: ld.host_f32(&n("exp_probs_b.bias"))?,
            ffn_norm: ld.vec_f32(g, &n("ffn_norm.weight"))?,
            sh_gate: ld.mat(g, &n("ffn_gate_shexp.weight"))?,
            sh_up: ld.mat(g, &n("ffn_up_shexp.weight"))?,
            sh_down: ld.mat(g, &n("ffn_down_shexp.weight"))?,
        })
    }

    /// Per-GPU single-token scratch.
    struct Scratch {
        x4: CudaSlice<f32>,
        mix_f: CudaSlice<f32>,
        cur: CudaSlice<f32>,
        xn: CudaSlice<f32>,
        comp: CudaSlice<f32>,
        ik: CudaSlice<f32>,
        #[allow(dead_code)]
        row: CudaSlice<f32>,
        scores: CudaSlice<f32>,
        comp_ids: CudaSlice<u32>,
        /// 0, 1, 2, ... (compressed-row ids when every visible row is selected)
        iota: CudaSlice<u32>,
    }

    impl Scratch {
        fn new(g: &DsGpu, hp: &Ds41Hparams, max_ctx: usize) -> Result<Self> {
            let e = hp.n_embd;
            Ok(Self {
                x4: g.alloc_f32(4 * e)?,
                mix_f: g.alloc_f32(32)?,
                cur: g.alloc_f32(e)?,
                xn: g.alloc_f32(e)?,
                comp: g.alloc_f32(hp.head_dim)?,
                ik: g.alloc_f32(hp.idx_head_dim)?,
                row: g.alloc_f32(hp.head_dim + hp.idx_head_dim)?,
                scores: g.alloc_f32(max_ctx + 1)?,
                comp_ids: g.alloc_u32(ATTN_MAXK)?,
                iota: g.upload_u32(&(0..ATTN_MAXK as u32).collect::<Vec<_>>())?,
            })
        }
    }

    /// Per-GPU buffers holding the per-token state of a prefill chunk (`cap` tokens).
    struct ChunkBufs {
        x4: CudaSlice<f32>,
        mixf: CudaSlice<f32>,
        res4: CudaSlice<f32>,
        xn: CudaSlice<f32>,
        moe: CudaSlice<f32>,
        lg: CudaSlice<f32>,
        xg: CudaSlice<f32>,
        fg: CudaSlice<f32>,
        fu: CudaSlice<f32>,
        fh: CudaSlice<f32>,
        eo: CudaSlice<f32>,
        ids: CudaSlice<u32>,
        mixa: CudaSlice<f32>,
        mixes: CudaSlice<f32>,
        cur: CudaSlice<f32>,
        flat: CudaSlice<f32>,
        qa: CudaSlice<f32>,
        q: CudaSlice<f32>,
        kv: CudaSlice<f32>,
        stk: CudaSlice<f32>,
        sts: CudaSlice<f32>,
        iq: CudaSlice<f32>,
        iw: CudaSlice<f32>,
        attn: CudaSlice<f32>,
        oa: CudaSlice<f32>,
        ao: CudaSlice<f32>,
        /// window ring indices per token (n_swa each, the first min(pos+1, n_swa) used)
        winids: CudaSlice<u32>,
    }

    impl ChunkBufs {
        fn new(g: &DsGpu, hp: &Ds41Hparams, cap: usize, ff_sh: usize) -> Result<Self> {
            let e = hp.n_embd;
            let ff = ff_sh.max(hp.n_ff_exp);
            Ok(Self {
                x4: g.alloc_f32(cap * 4 * e)?,
                mixf: g.alloc_f32(cap * 32)?,
                res4: g.alloc_f32(cap * 4 * e)?,
                xn: g.alloc_f32(cap * e)?,
                moe: g.alloc_f32(cap * e)?,
                lg: g.alloc_f32(cap * hp.n_expert)?,
                xg: g.alloc_f32(cap * e)?,
                fg: g.alloc_f32(cap * ff)?,
                fu: g.alloc_f32(cap * ff)?,
                fh: g.alloc_f32(cap * ff)?,
                eo: g.alloc_f32(cap * e)?,
                ids: g.alloc_u32(cap * hp.n_expert_used + hp.n_expert)?,
                mixa: g.alloc_f32(cap * 32)?,
                mixes: g.alloc_f32(cap * 32)?,
                cur: g.alloc_f32(cap * e)?,
                flat: g.alloc_f32(cap * 4 * e)?,
                qa: g.alloc_f32(cap * hp.q_lora)?,
                q: g.alloc_f32(cap * (hp.n_head * hp.head_dim).max(5 * e))?,
                kv: g.alloc_f32(cap * hp.head_dim)?,
                stk: g.alloc_f32(cap * hp.head_dim)?,
                sts: g.alloc_f32(cap * hp.head_dim)?,
                iq: g.alloc_f32(cap * hp.idx_n_head * hp.idx_head_dim)?,
                iw: g.alloc_f32(cap * hp.idx_n_head)?,
                attn: g.alloc_f32(cap * (hp.n_head * hp.head_dim).max(hp.ple_n_cols() * hp.ple_head_dim))?,
                oa: g.alloc_f32(cap * hp.o_groups * hp.o_lora)?,
                ao: g.alloc_f32(cap * e)?,
                winids: g.alloc_u32(cap * hp.n_swa)?,
            })
        }
    }

    /// Per-GPU VRAM expert LRU (slots of `slot_bytes`, filled from the host cache).
    pub(crate) struct DevCache {
        pub(crate) slots: Vec<CudaSlice<u8>>,
        pub(crate) keys: Vec<Option<ExpertKey>>,
        pub(crate) offs: Vec<Option<SlotTensorOffsets>>,
        pub(crate) last: Vec<u64>,
        pub(crate) map: HashMap<ExpertKey, usize>,
        pub(crate) tick: u64,
        pub(crate) hits: u64,
        pub(crate) misses: u64,
    }

    impl DevCache {
        pub(crate) fn lookup(&mut self, k: ExpertKey) -> Option<usize> {
            self.tick += 1;
            let s = *self.map.get(&k)?;
            self.last[s] = self.tick;
            Some(s)
        }
        /// LRU victim not in `protect`.
        pub(crate) fn victim(&mut self, protect: &[usize]) -> usize {
            let mut best = usize::MAX;
            let mut best_t = u64::MAX;
            for i in 0..self.slots.len() {
                if protect.contains(&i) {
                    continue;
                }
                if self.keys[i].is_none() {
                    return i;
                }
                if self.last[i] < best_t {
                    best_t = self.last[i];
                    best = i;
                }
            }
            best
        }
    }

    pub struct EngineOptions {
        pub max_ctx: usize,
        /// GPU ordinals in pipeline order (first gets layers 0..split).
        pub gpus: Vec<usize>,
        /// Layers on the first GPU (None = proportional to free VRAM).
        pub split: Option<usize>,
        pub host_cache_mb: usize,
        /// Per-GPU VRAM expert cache cap in MB (None = all free VRAM minus a reserve).
        pub vram_cache_mb: Option<usize>,
        pub io_threads: usize,
    }

    #[derive(Default, Debug, Clone)]
    pub struct StepTimes {
        pub tokens: u64,
        pub expert_fetch_s: f64,
        pub expert_upload_s: f64,
        pub total_s: f64,
        pub engram_s: f64,
    }

    pub struct Ds41Engine {
        pub hp: Arc<Ds41Hparams>,
        gpus: Vec<DsGpu>,
        layers: Vec<LayerW>,
        scratch: Vec<Scratch>,
        /// window ring per layer (on the layer's GPU): n_swa x head_dim
        win: Vec<CudaSlice<f32>>,
        /// compressed row cache per (gpu, kv source layer): rows x (head_dim + idx_head_dim)
        comp_cache: Vec<HashMap<usize, CudaSlice<f32>>>,
        dcache: Vec<DevCache>,
        host_cache: Arc<NvmeExpertCache>,
        /// whether the host cache slots are page-locked (async uploads allowed)
        host_pinned: bool,
        /// background NVMe prefetch of a layer's experts into the host cache: (layer, handle)
        prefetch: Option<(usize, std::thread::JoinHandle<()>)>,
        /// kept alive alongside `host_cache` (shared plan)
        #[allow(dead_code)]
        plan: Arc<MoeModelPlan>,
        tok_embd: DTensor,
        output_norm: CudaSlice<f32>,
        output: DTensor,
        logits: CudaSlice<f32>,
        engram_table: Option<GgufTensorInfo>,
        files: Vec<File>,
        pub n_vocab: usize,
        pub max_ctx: usize,
        /// tokens of the current sequence (index = position)
        pub history: Vec<u32>,
        /// selected compressed rows per top-k source layer, per token of the current chunk
        topk: Vec<Vec<Vec<u32>>>,
        /// candidate blocks per token of the current chunk
        cand_blocks: Vec<Option<Vec<u32>>>,
        /// token index inside the current chunk
        cur_t: usize,
        /// compressor state (kv, score) per kv-source layer: 2 x head_dim each
        cst: Vec<Option<(CudaSlice<f32>, CudaSlice<f32>)>>,
        chunk: Vec<ChunkBufs>,
        pub chunk_cap: usize,
        pub times: StepTimes,
        pub layer_split: usize,
    }

    pub(crate) fn mem_free(g: &DsGpu) -> Result<(usize, usize)> {
        g.stream.context().bind_to_thread().map_err(|e| anyhow!("bind: {e:?}"))?;
        cudarc::driver::result::mem_get_info().map_err(|e| anyhow!("mem_get_info: {e:?}"))
    }

    impl Ds41Engine {
        pub fn load(model_path: &Path, opt: &EngineOptions) -> Result<Self> {
            let t0 = Instant::now();
            let idx = GgufIndex::open(model_path)?;
            let arch = idx.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
            if arch != "deepseek41" {
                bail!("arsitektur {arch} bukan deepseek41");
            }
            let hp = Ds41Hparams::from_gguf(&idx)?;
            let plan = Arc::new(idx.build_moe_plan(model_path)?);
            if opt.gpus.is_empty() || opt.gpus.len() > 2 {
                bail!("deepseek41: butuh 1 atau 2 GPU");
            }
            let gpus = opt.gpus.iter().map(|&o| DsGpu::new(o)).collect::<Result<Vec<_>>>()?;
            let n_layer = hp.n_layer;
            let split = if gpus.len() == 1 {
                n_layer
            } else if let Some(s) = opt.split {
                s.clamp(1, n_layer - 1)
            } else {
                let f0 = mem_free(&gpus[0])?.0 as f64;
                let f1 = mem_free(&gpus[1])?.0 as f64;
                ((n_layer as f64 * f0 / (f0 + f1)).round() as usize).clamp(1, n_layer - 1)
            };
            info!(split, gpus = ?opt.gpus, "deepseek41: memuat bobot resident");
            let mut ld = Loader::new(&idx)?;
            let mut layers = Vec::with_capacity(n_layer);
            for il in 0..n_layer {
                let gi = if il < split { 0 } else { 1 };
                layers.push(load_layer(&mut ld, &gpus[gi], &hp, il, gi)?);
            }
            let last = gpus.len() - 1;
            let tok_embd = ld.mat(&gpus[0], "token_embd.weight")?;
            let output_norm = ld.vec_f32(&gpus[last], "output_norm.weight")?;
            let output = ld.mat(&gpus[last], "output.weight")?;
            let n_vocab = output.rows;
            let logits = gpus[last].alloc_f32(n_vocab)?;
            let max_ctx = opt.max_ctx.max(256);
            let scratch = gpus.iter().map(|g| Scratch::new(g, &hp, max_ctx)).collect::<Result<Vec<_>>>()?;
            let chunk_cap = std::env::var("CMOD_DS41_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024).clamp(1, 8192);
            let ff_sh = layers.iter().map(|l| l.sh_gate.rows).max().unwrap_or(0);
            let chunk = gpus.iter().map(|g| ChunkBufs::new(g, &hp, chunk_cap, ff_sh)).collect::<Result<Vec<_>>>()?;
            let mut cst = Vec::with_capacity(n_layer);
            for l in &layers {
                cst.push(match l.comp {
                    Some(_) => Some((gpus[l.gpu].alloc_f32(2 * hp.head_dim)?, gpus[l.gpu].alloc_f32(2 * hp.head_dim)?)),
                    None => None,
                });
            }
            let mut win = Vec::with_capacity(n_layer);
            for l in &layers {
                win.push(gpus[l.gpu].alloc_f32(hp.n_swa * hp.head_dim)?);
            }
            let row_w = hp.head_dim + hp.idx_head_dim;
            let mut comp_cache: Vec<HashMap<usize, CudaSlice<f32>>> = (0..gpus.len()).map(|_| HashMap::new()).collect();
            for il in 0..n_layer {
                let src = hp.kv_src[il];
                if src < 0 {
                    continue;
                }
                let gi = layers[il].gpu;
                let src = src as usize;
                if let std::collections::hash_map::Entry::Vacant(v) = comp_cache[gi].entry(src) {
                    let rows = max_ctx / hp.compress_ratios[src] as usize + 1;
                    v.insert(gpus[gi].alloc_f32(rows * row_w)?);
                }
            }
            let engram_table = idx.tensors.iter().find(|t| t.name == "per_layer_token_embd.weight").cloned();
            let files = idx.shard_paths.iter().map(File::open).collect::<std::io::Result<Vec<_>>>()?;
            gpus.iter().try_for_each(|g| g.sync())?;
            info!(resident_gb = ld.bytes as f64 / 1e9, secs = t0.elapsed().as_secs_f64(), "deepseek41: bobot resident dimuat");

            let host_cache = Arc::new(NvmeExpertCache::new(plan.clone(), opt.host_cache_mb, true, opt.io_threads)?);
            // page-lock the host slots: fast, async H2D uploads to every GPU
            let mut host_pinned = std::env::var_os("CMOD_DS41_NO_PIN").is_none();
            if host_pinned {
                gpus[0].bind()?;
                for (ptr, len) in host_cache.slot_raw_regions() {
                    let r = unsafe {
                        cudarc::driver::sys::cuMemHostRegister_v2(ptr as *mut std::ffi::c_void, len, 1 /* PORTABLE */)
                    };
                    if r != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                        tracing::warn!("cuMemHostRegister gagal ({r:?}); upload expert tetap sinkron");
                        host_pinned = false;
                        break;
                    }
                }
            }
            info!(host_pinned, slots_mb = opt.host_cache_mb, "deepseek41: host expert cache");
            let slot_bytes = host_cache.slot_bytes();
            let mut dcache = Vec::new();
            for g in &gpus {
                let (free, _) = mem_free(g)?;
                let reserve = 1536usize << 20;
                let mut budget = free.saturating_sub(reserve);
                if let Some(cap) = opt.vram_cache_mb {
                    budget = budget.min(cap << 20);
                }
                let n_slots = (budget / slot_bytes).max(hp.n_expert_used * 2);
                let mut slots = Vec::with_capacity(n_slots);
                for _ in 0..n_slots {
                    slots.push(g.alloc_u8(slot_bytes)?);
                }
                info!(gpu = g.ordinal, name = %g.name, slots = n_slots, mb = n_slots * slot_bytes >> 20, "deepseek41: VRAM expert cache");
                dcache.push(DevCache {
                    keys: vec![None; n_slots],
                    offs: vec![None; n_slots],
                    last: vec![0; n_slots],
                    slots,
                    map: HashMap::new(),
                    tick: 0,
                    hits: 0,
                    misses: 0,
                });
            }
            Ok(Self {
                topk: vec![Vec::new(); n_layer],
                cur_t: 0,
                cst,
                chunk,
                chunk_cap,
                hp: Arc::new(hp),
                gpus,
                layers,
                scratch,
                win,
                comp_cache,
                dcache,
                host_cache,
                host_pinned,
                prefetch: None,
                plan,
                tok_embd,
                output_norm,
                output,
                logits,
                engram_table,
                files,
                n_vocab,
                max_ctx,
                history: Vec::new(),
                cand_blocks: Vec::new(),
                times: StepTimes::default(),
                layer_split: split,
            })
        }

        pub fn reset(&mut self) {
            self.history.clear();
            self.cand_blocks.clear();
        }

        pub fn cache_hits(&self) -> (u64, u64) {
            self.dcache.iter().fold((0, 0), |a, d| (a.0 + d.hits, a.1 + d.misses))
        }

        /// Engram rows (dequantised, n_cols x head_dim) for every Engram module, for the token
        /// at position `pos` (history must hold positions < pos).
        fn engram_rows_host(&self, tok: u32, pos: usize, par: bool) -> Result<Vec<Vec<f32>>> {
            let hp = &self.hp;
            let Some(tab) = &self.engram_table else { return Ok(Vec::new()) };
            let rb = row_bytes(tab.ggml_type, hp.ple_head_dim)?;
            let hd = hp.ple_head_dim;
            let n_prev = hp.ple_ngram.saturating_sub(1);
            let prev: Vec<Option<u32>> = (1..=n_prev).map(|s| if pos >= s { Some(self.history[pos - s]) } else { None }).collect();
            let file = &self.files[tab.shard_idx as usize];
            let read = |ids: &[u32], v: &mut [f32]| -> Result<()> {
                let mut raw = vec![0u8; rb];
                for (i, &r) in ids.iter().enumerate() {
                    file.read_exact_at(&mut raw, tab.abs_offset + r as u64 * rb as u64).context("baca baris Engram")?;
                    dequant_row(tab.ggml_type, &raw, &mut v[i * hd..(i + 1) * hd])?;
                }
                Ok(())
            };
            let mut out = Vec::new();
            let mut ids = Vec::new();
            for e in 0..hp.engram_layers.len() {
                hp.engram_rows(e, tok, &prev, &mut ids);
                let mut v = vec![0f32; ids.len() * hd];
                if par && ids.len() > 1 {
                    // random 4 KiB reads: issue them concurrently (decode latency)
                    let per = ids.len().div_ceil(8);
                    std::thread::scope(|sc| -> Result<()> {
                        let hs: Vec<_> = ids.chunks(per).zip(v.chunks_mut(per * hd)).map(|(i, o)| sc.spawn(move || read(i, o))).collect();
                        for h in hs {
                            h.join().map_err(|_| anyhow!("thread Engram panic"))??;
                        }
                        Ok(())
                    })?;
                } else {
                    read(&ids, &mut v)?;
                }
                out.push(v);
            }
            Ok(out)
        }

        /// Makes the routed experts of layer `il` resident in the VRAM cache of `gi`.
        fn ensure_experts(&mut self, gi: usize, il: usize, experts: &[usize]) -> Result<Vec<usize>> {
            let keys: Vec<ExpertKey> = experts.iter().map(|&e| ExpertKey { layer: il as u16, expert: e as u16 }).collect();
            let mut slots = vec![usize::MAX; keys.len()];
            let mut miss = Vec::new();
            {
                let dc = &mut self.dcache[gi];
                for (i, k) in keys.iter().enumerate() {
                    match dc.lookup(*k) {
                        Some(s) => {
                            slots[i] = s;
                            dc.hits += 1;
                        }
                        None => {
                            miss.push(i);
                            dc.misses += 1;
                        }
                    }
                }
            }
            if miss.is_empty() {
                return Ok(slots);
            }
            let t = Instant::now();
            let miss_keys: Vec<ExpertKey> = miss.iter().map(|&i| keys[i]).collect();
            let resolved = self.host_cache.fetch_experts_batch(&miss_keys)?;
            self.times.expert_fetch_s += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let g = &self.gpus[gi];
            for &i in &miss {
                let k = keys[i];
                let r = resolved.iter().find(|r| r.key == k).ok_or_else(|| anyhow!("expert {k:?} tidak di-resolve"))?;
                let protect: Vec<usize> = slots.iter().copied().filter(|&s| s != usize::MAX).collect();
                let dc = &mut self.dcache[gi];
                let v = dc.victim(&protect);
                if let Some(old) = dc.keys[v].take() {
                    dc.map.remove(&old);
                }
                let dst = &dc.slots[v];
                let offs = self.host_cache.with_slot_bytes(r.slot_idx, |bytes, offs| {
                    let used = match offs {
                        SlotTensorOffsets::SplitGateUp { gate_offset, gate, up_offset, up, down_offset, down } => (gate_offset
                            + gate.byte_len as usize)
                            .max(up_offset + up.byte_len as usize)
                            .max(down_offset + down.byte_len as usize),
                        SlotTensorOffsets::FusedGateUp { .. } => bail!("layout fused tidak diharapkan untuk deepseek41"),
                    };
                    if self.host_pinned {
                        g.htod_u8_async(&bytes[..used], dst)?;
                    } else {
                        g.htod_u8(&bytes[..used], dst)?;
                    }
                    Ok(offs)
                })?;
                dc.keys[v] = Some(k);
                dc.offs[v] = Some(offs);
                dc.tick += 1;
                dc.last[v] = dc.tick;
                dc.map.insert(k, v);
                slots[i] = v;
            }
            if self.host_pinned {
                // the host slots may be reused by the next fetch: finish the copies first
                g.sync()?;
            }
            self.times.expert_upload_s += t.elapsed().as_secs_f64();
            Ok(slots)
        }

        /// Starts reading every routed expert of layer `il` that is not in its GPU's VRAM cache into
        /// the host cache, in the background (used for large chunks, whose union covers ~all experts).
        fn start_prefetch(&mut self, il: usize) {
            if il >= self.hp.n_layer || self.prefetch.is_some() {
                return;
            }
            let gi = self.layers[il].gpu;
            let keys: Vec<ExpertKey> = (0..self.hp.n_expert)
                .map(|x| ExpertKey { layer: il as u16, expert: x as u16 })
                .filter(|k| !self.dcache[gi].map.contains_key(k))
                .collect();
            let hc = self.host_cache.clone();
            let h = std::thread::spawn(move || {
                for c in keys.chunks(32) {
                    if hc.fetch_experts_batch(c).is_err() {
                        break;
                    }
                }
            });
            self.prefetch = Some((il, h));
        }

        /// Waits for a running prefetch (must be done before the main thread fetches from the host cache).
        fn join_prefetch(&mut self) {
            if let Some((_, h)) = self.prefetch.take() {
                let t = Instant::now();
                let _ = h.join();
                self.times.expert_fetch_s += t.elapsed().as_secs_f64();
            }
        }

        /// Copies the chunk's residual streams (x4 + mix_f of `n` tokens) from GPU `a` to GPU `b`.
        fn hop(&self, a: usize, b: usize, n: usize) -> Result<()> {
            let e = self.hp.n_embd;
            let mut h = vec![0f32; n * 4 * e];
            self.gpus[a].dtoh_f32(&self.chunk[a].x4, &mut h)?;
            self.gpus[b].htod_f32(&h, &self.chunk[b].x4)?;
            let mut m = vec![0f32; n * 32];
            self.gpus[a].dtoh_f32(&self.chunk[a].mixf, &mut m)?;
            self.gpus[b].htod_f32(&m, &self.chunk[b].mixf)?;
            Ok(())
        }

        /// One token through the whole model. Returns the logits when `want_logits`.
        pub fn forward(&mut self, tok: u32, want_logits: bool) -> Result<Option<Vec<f32>>> {
            self.forward_chunk(&[tok], want_logits)
        }

        /// Tokens `toks` (appended to the sequence) through the whole model, layer by layer:
        /// the routed experts of each layer are loaded once for the whole chunk.
        /// Returns the logits of the last token when `want_logits`.
        pub fn forward_chunk(&mut self, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
            let t_all = Instant::now();
            let n = toks.len();
            if n == 0 {
                bail!("chunk kosong");
            }
            if n > self.chunk_cap {
                let mut out = None;
                for c in toks.chunks(self.chunk_cap) {
                    out = self.forward_chunk(c, want_logits)?;
                }
                return Ok(out);
            }
            let base = self.history.len();
            if base + n > self.max_ctx {
                bail!("konteks penuh ({} token)", self.max_ctx);
            }
            let e = self.hp.n_embd;
            self.history.extend_from_slice(toks);
            let te = Instant::now();
            // Engram rows: random small reads of a 100+ GB table -> spread the tokens over threads
            let erows: Vec<Vec<Vec<f32>>> = {
                let me = &*self;
                let nt = n.clamp(1, 16);
                let per = n.div_ceil(nt);
                std::thread::scope(|sc| -> Result<Vec<Vec<Vec<f32>>>> {
                    let hs: Vec<_> = (0..nt)
                        .map(|k| {
                            sc.spawn(move || -> Result<Vec<Vec<Vec<f32>>>> {
                                (k * per..((k + 1) * per).min(n)).map(|t| me.engram_rows_host(toks[t], base + t, n == 1)).collect()
                            })
                        })
                        .collect();
                    let mut all = Vec::with_capacity(n);
                    for h in hs {
                        all.extend(h.join().map_err(|_| anyhow!("thread Engram panic"))??);
                    }
                    Ok(all)
                })?
            };
            self.times.engram_s += te.elapsed().as_secs_f64();
            for v in self.topk.iter_mut() {
                v.clear();
                v.resize(n, Vec::new());
            }
            self.cand_blocks.clear();
            self.cand_blocks.resize(n, None);
            {
                let ns = self.hp.n_swa;
                let mut w = vec![0u32; n * ns];
                for t in 0..n {
                    let pos = base + t;
                    let p0 = (pos + 1).saturating_sub(ns);
                    for (k, p) in (p0..=pos).enumerate() {
                        w[t * ns + k] = (p % ns) as u32;
                    }
                }
                for (g, c) in self.gpus.iter().zip(&self.chunk) {
                    g.htod_u32(&w, &c.winids)?;
                }
            }
            {
                let g = &self.gpus[0];
                let c = &self.chunk[0];
                g.htod_u32(toks, &c.ids)?;
                g.gather_rows(self.tok_embd.ty, &self.tok_embd.buf, 0, &c.ids, n, e, &c.xn)?;
                for t in 0..n {
                    g.hc_init(&at(&c.xn, t * e), &at(&c.x4, t * 4 * e), e)?;
                }
            }
            let mut cur_gpu = 0usize;
            for il in 0..self.hp.n_layer {
                let gi = self.layers[il].gpu;
                if gi != cur_gpu {
                    self.hop(cur_gpu, gi, n)?;
                    cur_gpu = gi;
                }
                let ei = self.hp.engram_index(il);
                let er: Vec<Option<&[f32]>> = erows.iter().map(|r| ei.and_then(|i| r.get(i)).map(|v| v.as_slice())).collect();
                self.layer_chunk(il, base, n, &er)?;
            }
            let out = if want_logits {
                let g = &self.gpus[cur_gpu];
                let s = &self.scratch[cur_gpu];
                let c = &self.chunk[cur_gpu];
                g.copy(&s.x4, &at(&c.x4, (n - 1) * 4 * e), 4 * e)?;
                g.copy(&s.mix_f, &at(&c.mixf, (n - 1) * 32), 32)?;
                g.hc_pre(&s.x4, &s.mix_f, &s.cur, e)?;
                g.rmsnorm(&s.cur, Some(&self.output_norm), &s.xn, e, 1, self.hp.rms_eps)?;
                self.dump(cur_gpu, "result_norm", 0, &s.xn, e);
                self.output.mv(g, &s.xn, &self.logits)?;
                self.dump(cur_gpu, "result_output", 0, &self.logits, self.n_vocab);
                let mut l = vec![0f32; self.n_vocab];
                g.dtoh_f32(&self.logits, &mut l)?;
                Some(l)
            } else {
                self.gpus[cur_gpu].sync()?;
                None
            };
            self.times.tokens += n as u64;
            self.times.total_s += t_all.elapsed().as_secs_f64();
            Ok(out)
        }

        /// Debug: with env `DS41_DUMP` set, print sum / sum of squares / first values of a device buffer.
        fn dump(&self, gi: usize, name: &str, il: usize, buf: &impl DevAddr, n: usize) {
            if std::env::var_os("DS41_DUMP").is_none() {
                return;
            }
            let mut h = vec![0f32; n];
            if self.gpus[gi].dtoh_f32(buf, &mut h).is_err() {
                return;
            }
            if let Some(dir) = std::env::var_os("DS41_DUMP_DIR") {
                let fname = if name.starts_with("result_") { name.to_string() } else { format!("{name}-{il}") };
                let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{fname}.bin")), bytes);
            }
            let sum: f64 = h.iter().map(|&v| v as f64).sum();
            let ss: f64 = h.iter().map(|&v| (v as f64) * (v as f64)).sum();
            eprintln!(
                "DUMP {name}-{il} n={n} sum={sum:.6} sumsq={ss:.6} first=[{:.5}, {:.5}, {:.5}, {:.5}]",
                h[0], h[1], h[2], h[3]
            );
        }

        /// Layer `il` for the `n` tokens of the chunk (positions base..base+n).
        /// A: every projection that only depends on the layer input runs batched over the chunk;
        /// B: the attention core (window ring, compressor, indexer top-k) runs token by token;
        /// C: output projections, hyper-connection mixes and the MoE run batched again.
        fn layer_chunk(&mut self, il: usize, base: usize, n: usize, erows: &[Option<&[f32]>]) -> Result<()> {
            let hp = self.hp.clone();
            let e = hp.n_embd;
            let gi = self.layers[il].gpu;
            let (hd, nr) = (hp.head_dim, hp.rope_dim);
            let rp = hp.rope_params(il);
            let ratio = hp.compress_ratios[il] as usize;
            let nq = hp.n_head * hd;
            let (hi, di) = (hp.idx_n_head, hp.idx_head_dim);
            let eps = hp.rms_eps;
            let iters = hp.hc_sinkhorn_iters as u32;
            // large chunk: read this layer's experts from NVMe while the attention runs
            let pf_min = std::env::var("CMOD_DS41_PREFETCH_MIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
            if n >= pf_min {
                self.start_prefetch(il);
            }
            // ---------- A: batched pre-attention ----------
            {
                let g = &self.gpus[gi];
                let s = &self.scratch[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                if let Some(ew) = &l.eng {
                    if erows.iter().all(|r| r.is_some()) {
                        let w = erows[0].map(|r| r.len()).unwrap_or(0);
                        let mut host = Vec::with_capacity(n * w);
                        for r in erows.iter().flatten() {
                            host.extend_from_slice(r);
                        }
                        // c.attn / c.q are free here: Engram rows (n x w) and kv (n x 5e)
                        g.htod_f32(&host, &c.attn)?;
                        g.matmul(&ew.kv.buf, 0, ew.kv.ty, ew.kv.rows, ew.kv.cols, &c.attn, w, &c.q, 5 * e, n)?;
                        if n == 1 {
                            self.dump(gi, "engram_kv", il, &c.q, 5 * e);
                        }
                        for t in 0..n {
                            g.engram(&at(&c.x4, t * 4 * e), &at(&c.q, t * 5 * e), &ew.gate, e, eps)?;
                        }
                        if n == 1 {
                            self.dump(gi, "engram_out", il, &c.x4, 4 * e);
                        }
                    }
                }
                g.copy(&c.res4, &c.x4, n * 4 * e)?;
                g.rmsnorm(&c.x4, None, &c.flat, 4 * e, n, eps)?;
                let f = &l.hc_attn_fn;
                g.matmul(&f.buf, 0, f.ty, f.rows, f.cols, &c.flat, 4 * e, &c.mixes, 32, n)?;
                for t in 0..n {
                    g.hc_mixes(&at(&c.mixes, t * 32), &l.hc_attn_scale, &l.hc_attn_base, &at(&c.mixa, t * 32), hp.hc_eps, iters)?;
                    if il == 0 {
                        g.copy(&at(&c.cur, t * e), &at(&c.x4, t * 4 * e), e)?;
                    } else {
                        g.hc_pre(&at(&c.x4, t * 4 * e), &at(&c.mixf, t * 32), &at(&c.cur, t * e), e)?;
                    }
                }
                g.rmsnorm(&c.cur, Some(&l.attn_norm), &c.xn, e, n, eps)?;
                let w = &l.wq_a;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.xn, e, &c.qa, hp.q_lora, n)?;
                g.rmsnorm(&c.qa, Some(&l.q_a_norm), &c.qa, hp.q_lora, n, eps)?;
                let w = &l.wq_b;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.qa, hp.q_lora, &c.q, nq, n)?;
                let w = &l.wkv;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.xn, e, &c.kv, hd, n)?;
                g.rmsnorm(&c.kv, Some(&l.kv_norm), &c.kv, hd, n, eps)?;
                for t in 0..n {
                    let p = (base + t) as f32;
                    g.rope_tail(&at(&c.q, t * nq), hp.n_head, hd, nr, p, &rp, false)?;
                    g.rope_tail(&at(&c.kv, t * hd), 1, hd, nr, p, &rp, false)?;
                }
                if let Some(cw) = &l.comp {
                    g.matmul(&cw.wkv.buf, 0, cw.wkv.ty, cw.wkv.rows, cw.wkv.cols, &c.xn, e, &c.stk, hd, n)?;
                    if let Some(wg) = &cw.wgate {
                        g.matmul(&wg.buf, 0, wg.ty, wg.rows, wg.cols, &c.xn, e, &c.sts, hd, n)?;
                    }
                }
                if ratio != 0 && hp.topk_src[il] == il as i32 && base + n > hp.idx_top_k * ratio {
                    let w = self.layers[il].idx.as_ref().ok_or_else(|| anyhow!("layer {il} tanpa indexer"))?;
                    g.matmul(&w.q_b.buf, 0, w.q_b.ty, w.q_b.rows, w.q_b.cols, &c.qa, hp.q_lora, &c.iq, hi * di, n)?;
                    g.matmul(&w.proj.buf, 0, w.proj.ty, w.proj.rows, w.proj.cols, &c.xn, e, &c.iw, hi, n)?;
                    g.scale(&c.iw, 1.0 / ((di * hi) as f32).sqrt(), n * hi)?;
                    for t in 0..n {
                        g.rope_tail(&at(&c.iq, t * hi * di), hi, di, nr, (base + t) as f32, &rp, false)?;
                    }
                }
                if n == 1 {
                    let _ = s;
                    self.dump(gi, "hc_attn_pre", il, &c.cur, e);
                    self.dump(gi, "attn_norm", il, &c.xn, e);
                    self.dump(gi, "qr_norm", il, &c.qa, hp.q_lora);
                    self.dump(gi, "q", il, &c.q, nq);
                    self.dump(gi, "kv", il, &c.kv, hd);
                }
            }
            // ---------- B: sequential attention core ----------
            let row_w = hd + hp.idx_head_dim;
            let scale = 1.0 / (hd as f32).sqrt();
            for t in 0..n {
                self.cur_t = t;
                let pos = base + t;
                {
                    let g = &self.gpus[gi];
                    let c = &self.chunk[gi];
                    g.copy(&at(&self.win[il], (pos % hp.n_swa) * hd), &at(&c.kv, t * hd), hd)?;
                }
                let mut n_vis = 0usize;
                if ratio != 0 {
                    if hp.kv_src[il] as usize == il {
                        self.compressor(il, pos, t)?;
                    }
                    n_vis = (pos + 1) / ratio;
                    if hp.topk_src[il] == il as i32 {
                        self.select_topk(il, pos, n_vis)?;
                    }
                }
                let g = &self.gpus[gi];
                let s = &self.scratch[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                let n_win = (pos + 1).min(hp.n_swa);
                let q = at(&c.q, t * nq);
                let out = at(&c.attn, t * nq);
                let wids = at(&c.winids, t * hp.n_swa);
                if ratio != 0 && n_vis > 0 {
                    let sel = &self.topk[hp.topk_src[il] as usize][t];
                    let ids = if sel.len() == n_vis {
                        // every visible row, in order: the static iota list
                        at(&s.iota, 0)
                    } else {
                        g.htod_u32(sel, &s.comp_ids)?;
                        at(&s.comp_ids, 0)
                    };
                    let cb = &self.comp_cache[gi][&(hp.kv_src[il] as usize)];
                    g.attn(&q, &self.win[il], &wids, n_win, cb, row_w, &ids, sel.len(), &l.sinks, &out, hp.n_head, hd, scale)?;
                } else {
                    g.attn(&q, &self.win[il], &wids, n_win, &c.kv, row_w, &s.comp_ids, 0, &l.sinks, &out, hp.n_head, hd, scale)?;
                }
                if n == 1 {
                    self.dump(gi, "attn_raw", il, &c.attn, nq);
                }
                g.rope_tail(&out, hp.n_head, hd, nr, pos as f32, &rp, true)?;
            }
            // ---------- C: batched output projection + hyper-connections ----------
            {
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                let gw = hp.n_head / hp.o_groups * hd;
                let ol = hp.o_groups * hp.o_lora;
                let rb = row_bytes(l.wo_a.ty, l.wo_a.cols)?;
                for gr in 0..hp.o_groups {
                    g.matmul(&l.wo_a.buf, gr * hp.o_lora * rb, l.wo_a.ty, hp.o_lora, l.wo_a.cols, &at(&c.attn, gr * gw), nq, &at(&c.oa, gr * hp.o_lora), ol, n)?;
                }
                g.matmul(&l.wo_b.buf, 0, l.wo_b.ty, l.wo_b.rows, l.wo_b.cols, &c.oa, ol, &c.ao, e, n)?;
                if n == 1 {
                    self.dump(gi, "attn_out", il, &c.ao, e);
                }
                for t in 0..n {
                    g.hc_post(&at(&c.ao, t * e), &at(&c.res4, t * 4 * e), &at(&c.mixa, t * 32), &at(&c.x4, t * 4 * e), e)?;
                }
                if n == 1 {
                    self.dump(gi, "attn_res", il, &c.x4, 4 * e);
                }
                g.copy(&c.res4, &c.x4, n * 4 * e)?;
                g.rmsnorm(&c.x4, None, &c.flat, 4 * e, n, eps)?;
                let f = &l.hc_ffn_fn;
                g.matmul(&f.buf, 0, f.ty, f.rows, f.cols, &c.flat, 4 * e, &c.mixes, 32, n)?;
                for t in 0..n {
                    g.hc_mixes(&at(&c.mixes, t * 32), &l.hc_ffn_scale, &l.hc_ffn_base, &at(&c.mixf, t * 32), hp.hc_eps, iters)?;
                    g.hc_pre(&at(&c.x4, t * 4 * e), &at(&c.mixa, t * 32), &at(&c.cur, t * e), e)?;
                }
                g.rmsnorm(&c.cur, Some(&l.ffn_norm), &c.xn, e, n, eps)?;
                if n == 1 {
                    self.dump(gi, "ffn_norm", il, &c.xn, e);
                }
            }
            self.join_prefetch();
            self.moe_chunk(il, n)?;
            let g = &self.gpus[gi];
            let c = &self.chunk[gi];
            for t in 0..n {
                g.hc_post(&at(&c.moe, t * e), &at(&c.res4, t * 4 * e), &at(&c.mixf, t * 32), &at(&c.x4, t * 4 * e), e)?;
            }
            if n == 1 {
                self.dump(gi, "ffn_out", il, &c.moe, e);
                self.dump(gi, "l_out", il, &c.x4, 4 * e);
            }
            Ok(())
        }

        /// kv-source layer: feed token `t` of the chunk (position `pos`) to the compressor state and
        /// emit a compressed row when a block completes.
        fn compressor(&mut self, il: usize, pos: usize, t: usize) -> Result<()> {
            let hp = self.hp.clone();
            let gi = self.layers[il].gpu;
            let ratio = hp.compress_ratios[il] as usize;
            let hd = hp.head_dim;
            let row_w = hd + hp.idx_head_dim;
            {
                let g = &self.gpus[gi];
                let s = &self.scratch[gi];
                let ch = &self.chunk[gi];
                let c = self.layers[il].comp.as_ref().ok_or_else(|| anyhow!("layer {il} tanpa compressor"))?;
                let (stk, sts) = self.cst[il].as_ref().ok_or_else(|| anyhow!("layer {il} tanpa state compressor"))?;
                let half = if ratio == 2 { pos % 2 } else { 0 };
                g.copy(&at(stk, half * hd), &at(&ch.stk, t * hd), hd)?;
                if c.wgate.is_some() {
                    g.copy(&at(sts, half * hd), &at(&ch.sts, t * hd), hd)?;
                }
                if (pos + 1) % ratio != 0 {
                    return Ok(());
                }
                let rp = hp.rope_params(il);
                let p_row = (pos + 1 - ratio) as f32;
                g.compress(stk, sts, &s.comp, hd, ratio as u32)?;
                g.rmsnorm(&s.comp, Some(&c.norm), &s.comp, hd, 1, hp.rms_eps)?;
                c.idx_k.mv(g, &s.comp, &s.ik)?;
                g.rmsnorm(&s.ik, Some(&c.idx_k_norm), &s.ik, hp.idx_head_dim, 1, hp.rms_eps)?;
                g.rope_tail(&s.ik, 1, hp.idx_head_dim, hp.rope_dim, p_row, &rp, false)?;
                g.rope_tail(&s.comp, 1, hd, hp.rope_dim, p_row, &rp, false)?;
                let row_idx = pos / ratio;
                let dst = &self.comp_cache[gi][&il];
                g.concat2(&at(dst, row_idx * row_w), &s.comp, hd, &s.ik, hp.idx_head_dim)?;
            }
            // mirror the new row to the other GPU(s) that read this source
            let row_idx = pos / ratio;
            for gj in 0..self.gpus.len() {
                if gj == gi || !self.comp_cache[gj].contains_key(&il) {
                    continue;
                }
                let mut h = vec![0f32; row_w];
                self.gpus[gi].dtoh_f32(&at(&self.comp_cache[gi][&il], row_idx * row_w), &mut h)?;
                self.gpus[gj].htod_f32(&h, &at(&self.comp_cache[gj][&il], row_idx * row_w))?;
            }
            Ok(())
        }

        /// Top-k compressed rows for an index-source layer, token `cur_t` of the chunk
        /// (stored in self.topk[il][cur_t]); the indexer q / weights come batched from phase A.
        fn select_topk(&mut self, il: usize, pos: usize, n_vis: usize) -> Result<()> {
            let hp = self.hp.clone();
            let k = hp.idx_top_k.min(n_vis);
            let is_cand_src = hp.cand_src == il as i32;
            let use_cand = hp.cand_src >= 0 && (hp.cand_src as usize) < il;
            let t = self.cur_t;
            let _ = pos;
            if n_vis == 0 {
                self.topk[il][t].clear();
                if is_cand_src {
                    self.cand_blocks[t] = None;
                }
                return Ok(());
            }
            if n_vis <= hp.idx_top_k {
                // every visible row is selected (and every candidate block)
                self.topk[il][t] = (0..n_vis as u32).collect();
                if is_cand_src {
                    self.cand_blocks[t] = None;
                }
                return Ok(());
            }
            let gi = self.layers[il].gpu;
            let row_w = hp.head_dim + hp.idx_head_dim;
            let (hi, di) = (hp.idx_n_head, hp.idx_head_dim);
            let mut sc = vec![0f32; n_vis];
            {
                let g = &self.gpus[gi];
                let s = &self.scratch[gi];
                let c = &self.chunk[gi];
                let cb = &self.comp_cache[gi][&(hp.kv_src[il] as usize)];
                g.idx_score(&at(&c.iq, t * hi * di), &at(&c.iw, t * hi), cb, row_w, hp.head_dim, n_vis, hi, di, &s.scores)?;
                g.dtoh_f32(&s.scores, &mut sc)?;
            }
            if is_cand_src {
                let bs = hp.cand_block_size;
                let n_blk = n_vis.div_ceil(bs);
                let mut bmax: Vec<f32> = (0..n_blk).map(|b| sc[b * bs..((b + 1) * bs).min(n_vis)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
                bmax[(n_vis - 1) / bs] += 1e30;
                let kb = hp.cand_topk_blocks.min(n_blk);
                let blocks = topk_indices(&bmax, kb);
                self.cand_blocks[t] = Some(blocks);
            }
            let mut scored = sc;
            if use_cand {
                if let Some(blocks) = &self.cand_blocks[t] {
                    let bs = hp.cand_block_size;
                    let mut keep = vec![false; n_vis.div_ceil(bs)];
                    for &b in blocks {
                        if (b as usize) < keep.len() {
                            keep[b as usize] = true;
                        }
                    }
                    for (j, v) in scored.iter_mut().enumerate() {
                        if !keep[j / bs] {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            let mut sel = topk_indices(&scored, k);
            sel.sort_unstable();
            self.topk[il][t] = sel;
            Ok(())
        }

        /// MoE of layer `il` for the `n` tokens of the chunk: input chunk.xn, output chunk.moe.
        /// Every routed expert used by the chunk is made resident once and runs on all its tokens.
        fn moe_chunk(&mut self, il: usize, n: usize) -> Result<()> {
            let hp = self.hp.clone();
            let gi = self.layers[il].gpu;
            let e = hp.n_embd;
            let ff = hp.n_ff_exp;
            let ne = hp.n_expert;
            let mut lg = vec![0f32; n * ne];
            {
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                g.matmul(&l.gate_inp.buf, 0, l.gate_inp.ty, l.gate_inp.rows, l.gate_inp.cols, &c.xn, e, &c.lg, ne, n)?;
                // shared expert first: it initialises chunk.moe (routed experts accumulate onto it)
                let lim_sh = hp.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0);
                let ffs = l.sh_gate.rows;
                g.matmul(&l.sh_gate.buf, 0, l.sh_gate.ty, ffs, l.sh_gate.cols, &c.xn, e, &c.fg, ffs, n)?;
                g.matmul(&l.sh_up.buf, 0, l.sh_up.ty, ffs, l.sh_up.cols, &c.xn, e, &c.fu, ffs, n)?;
                g.swiglu_clamp(&c.fg, &c.fu, &c.fh, n * ffs, lim_sh)?;
                g.matmul(&l.sh_down.buf, 0, l.sh_down.ty, l.sh_down.rows, ffs, &c.fh, ffs, &c.moe, e, n)?;
                g.dtoh_f32(&c.lg, &mut lg)?;
            }
            // expert -> [(token, weight)]
            let mut per: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
            for t in 0..n {
                let row = &lg[t * ne..(t + 1) * ne];
                // Debug: DS41_ROUTE_FROM=<dir> forces the selection from a reference ffn_moe_probs_biased
                // dump (weights stay our own), to separate routing flips from numeric bugs.
                let forced: Option<Vec<f32>> = if n == 1 {
                    std::env::var_os("DS41_ROUTE_FROM").and_then(|d| {
                        let b = std::fs::read(std::path::Path::new(&d).join(format!("ffn_moe_probs_biased-{il}.bin"))).ok()?;
                        let pb: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        (pb.len() == row.len()).then(|| {
                            pb.iter()
                                .zip(row)
                                .map(|(&r, &l)| r - (if l > 20.0 { l } else { (1.0 + l.exp()).ln() }).sqrt())
                                .collect()
                        })
                    })
                } else {
                    None
                };
                let bias = forced.as_deref().unwrap_or(&self.layers[il].probs_b);
                let route = route_ref(row, bias, hp.n_expert_used, hp.expert_weights_norm, hp.expert_weights_scale);
                if n == 1 && std::env::var_os("DS41_DUMP").is_some() {
                    eprintln!("ROUTE {il} {:?}", route);
                    if let Some(dir) = std::env::var_os("DS41_DUMP_DIR") {
                        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("ffn_moe_logits-{il}.bin")), bytes);
                    }
                }
                for (x, w) in route {
                    per[x].push((t as u32, w));
                }
            }
            let used: Vec<usize> = (0..ne).filter(|&x| !per[x].is_empty()).collect();
            // token lists of all used experts, uploaded once: ids[off[k]..off[k]+len]
            let mut ids: Vec<u32> = Vec::with_capacity(n * hp.n_expert_used);
            let mut offs = Vec::with_capacity(used.len());
            for &x in &used {
                offs.push(ids.len());
                ids.extend(per[x].iter().map(|p| p.0));
            }
            self.gpus[gi].htod_u32(&ids, &self.chunk[gi].ids)?;
            let lim = hp.swiglu_clamp_exp.get(il).copied().unwrap_or(0.0);
            let group = (self.dcache[gi].slots.len() / 2).clamp(1, 64);
            for (gidx, grp) in used.chunks(group).enumerate() {
                let slots = self.ensure_experts(gi, il, grp)?;
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let dc = &self.dcache[gi];
                for (j, &x) in grp.iter().enumerate() {
                    let slot = slots[j];
                    let Some(SlotTensorOffsets::SplitGateUp { gate_offset, gate, up_offset, up, down_offset, down }) = dc.offs[slot] else {
                        bail!("slot {slot} tanpa offset");
                    };
                    let buf = &dc.slots[slot];
                    let toks = &per[x];
                    let m = toks.len();
                    let off = offs[gidx * group + j];
                    let xin: &CudaSlice<f32> = if n == 1 {
                        &c.xn
                    } else {
                        g.gather_rows(GgmlType::F32, &c.xn, 0, &at(&c.ids, off), m, e, &c.xg)?;
                        &c.xg
                    };
                    g.matmul(buf, gate_offset, gate.ggml_type, gate.rows as usize, gate.cols as usize, xin, e, &c.fg, ff, m)?;
                    g.matmul(buf, up_offset, up.ggml_type, up.rows as usize, up.cols as usize, xin, e, &c.fu, ff, m)?;
                    g.swiglu_clamp(&c.fg, &c.fu, &c.fh, m * ff, lim)?;
                    g.matmul(buf, down_offset, down.ggml_type, down.rows as usize, down.cols as usize, &c.fh, ff, &c.eo, e, m)?;
                    for (k, &(t, w)) in toks.iter().enumerate() {
                        g.axpy(&at(&c.moe, t as usize * e), &at(&c.eo, k * e), w, e)?;
                    }
                }
            }
            Ok(())
        }
    }

    /// Indices of the k largest values (ties -> lower index first).
    pub fn topk_indices(v: &[f32], k: usize) -> Vec<u32> {
        let mut idx: Vec<u32> = (0..v.len() as u32).collect();
        let k = k.min(v.len());
        if k == 0 {
            return Vec::new();
        }
        let cmp = |a: &u32, b: &u32| {
            v[*b as usize].partial_cmp(&v[*a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
        };
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, cmp);
            idx.truncate(k);
        }
        idx.sort_by(cmp);
        idx
    }
}
