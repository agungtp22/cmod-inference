//! DeepSeek-V4-Flash (`deepseek4`) NVMe-MoE engine for NVIDIA GPUs (CUDA).
//!
//! Shares the GPU plumbing and kernels of the deepseek41 engine (`DsGpu`, quant matvec/matmul,
//! attention, hyper-connections, expert caches). Differences (see /home/dev/deepseek-dev/DS4_DIFF.md):
//! every compressed layer owns its compressor + cache (ratio 4 = overlapping CSA with its own
//! 128-d indexer compressor, ratio 128 = HCA attended densely), per-head q RMS norm, APE score
//! bias, standard mHC with an output hc head, hash-routed MoE in the first layers.
//!
//! Prefill runs layer-major over a chunk of tokens: per-token projections and the compressor
//! emissions run batched, only the attention core runs token by token.

#[cfg(feature = "nvme-cuda")]
pub mod engine {
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{anyhow, bail, Result};
    use cudarc::driver::CudaSlice;
    use tracing::info;

    use crate::backend::nvme_moe::cache::{ExpertKey, NvmeExpertCache, SlotTensorOffsets};
    use crate::backend::nvme_moe::cuda::{at, DevAddr};
    use crate::backend::nvme_moe::deepseek41_common::{route_v4, row_bytes, Ds41Hparams};
    use crate::backend::nvme_moe::deepseek41_cuda::engine::{
        mem_free, topk_indices, DTensor, DevCache, DsGpu, EngineOptions, Loader, StepTimes, ATTN_MAXK,
    };
    use crate::backend::nvme_moe::gguf::{GgmlType, GgufIndex, MoeModelPlan};

    /// One compressor (kv + gate projections, APE score bias, output norm).
    struct CompW {
        wkv: DTensor,
        wgate: DTensor,
        ape: CudaSlice<f32>,
        norm: CudaSlice<f32>,
        /// state width (2d with overlap, d without)
        w: usize,
        /// output row width
        d: usize,
    }

    /// Compressor runtime state of one layer: ring of the last tokens' (kv, score) + emitted rows.
    struct CompState {
        rk: CudaSlice<f32>,
        rs: CudaSlice<f32>,
        ring_n: usize,
        cache: CudaSlice<f32>,
    }

    struct IdxW {
        q_b: DTensor,
        proj: DTensor,
        comp: CompW,
    }

    struct LayerW {
        gpu: usize,
        ratio: usize,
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
        gate_inp: DTensor,
        probs_b: Option<Vec<f32>>,
        /// hash routing table (n_vocab x n_expert_used)
        tid2eid: Option<Vec<u32>>,
        ffn_norm: CudaSlice<f32>,
        sh_gate: DTensor,
        sh_up: DTensor,
        sh_down: DTensor,
    }

    fn load_comp(ld: &mut Loader, g: &DsGpu, pre: &str, ratio: usize) -> Result<CompW> {
        let wkv = ld.mat(g, &format!("{pre}_kv.weight"))?;
        let wgate = ld.mat(g, &format!("{pre}_gate.weight"))?;
        let ape = ld.vec_f32(g, &format!("{pre}_ape.weight"))?;
        let norm_host = ld.host_f32(&format!("{pre}_norm.weight"))?;
        let d = norm_host.len();
        let w = wkv.rows;
        if wgate.rows != w || (w != d && w != 2 * d) {
            bail!("{pre}: dimensi compressor tidak cocok (kv {w}, gate {}, norm {d})", wgate.rows);
        }
        if (w == 2 * d) != (ratio == 4) {
            bail!("{pre}: overlap hanya untuk ratio 4 (ratio {ratio}, w {w}, d {d})");
        }
        Ok(CompW { wkv, wgate, ape, norm: g.upload_f32(&norm_host)?, w, d })
    }

    fn load_layer(ld: &mut Loader, g: &DsGpu, hp: &Ds41Hparams, il: usize, gi: usize) -> Result<LayerW> {
        let n = |s: &str| format!("blk.{il}.{s}");
        let ratio = hp.compress_ratios[il] as usize;
        let comp = if ratio != 0 { Some(load_comp(ld, g, &n("attn_compressor"), ratio)?) } else { None };
        let idx = if ratio == 4 {
            Some(IdxW {
                q_b: ld.mat(g, &n("indexer.attn_q_b.weight"))?,
                proj: ld.mat(g, &n("indexer.proj.weight"))?,
                comp: load_comp(ld, g, &n("indexer_compressor"), ratio)?,
            })
        } else {
            None
        };
        let hash = il < hp.hash_layers;
        let tid2eid = if hash {
            let info = ld.info(&n("ffn_gate_tid2eid.weight"))?;
            if info.ggml_type != GgmlType::I32 || info.dims[0] as usize != hp.n_expert_used {
                bail!("blk.{il}.ffn_gate_tid2eid: tipe/dimensi tidak didukung");
            }
            let raw = ld.read(info)?;
            Some(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect())
        } else {
            None
        };
        Ok(LayerW {
            gpu: gi,
            ratio,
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
            gate_inp: ld.mat(g, &n("ffn_gate_inp.weight"))?,
            probs_b: if hash { None } else { Some(ld.host_f32(&n("exp_probs_b.bias"))?) },
            tid2eid,
            ffn_norm: ld.vec_f32(g, &n("ffn_norm.weight"))?,
            sh_gate: ld.mat(g, &n("ffn_gate_shexp.weight"))?,
            sh_up: ld.mat(g, &n("ffn_up_shexp.weight"))?,
            sh_down: ld.mat(g, &n("ffn_down_shexp.weight"))?,
        })
    }

    /// Per-GPU single-token scratch.
    struct Scratch {
        x4: CudaSlice<f32>,
        flat: CudaSlice<f32>,
        m4: CudaSlice<f32>,
        pre4: CudaSlice<f32>,
        cur: CudaSlice<f32>,
        xn: CudaSlice<f32>,
        scores: CudaSlice<f32>,
        comp_ids: CudaSlice<u32>,
        /// 0, 1, 2, ... (every visible compressed row)
        iota: CudaSlice<u32>,
    }

    /// Per-GPU buffers for the per-token state of a chunk (`cap` tokens).
    struct ChunkBufs {
        x4: CudaSlice<f32>,
        res4: CudaSlice<f32>,
        flat: CudaSlice<f32>,
        mixes: CudaSlice<f32>,
        mixa: CudaSlice<f32>,
        mixf: CudaSlice<f32>,
        cur: CudaSlice<f32>,
        xn: CudaSlice<f32>,
        qa: CudaSlice<f32>,
        q: CudaSlice<f32>,
        kv: CudaSlice<f32>,
        ck: CudaSlice<f32>,
        cs: CudaSlice<f32>,
        lk: CudaSlice<f32>,
        ls: CudaSlice<f32>,
        iq: CudaSlice<f32>,
        iw: CudaSlice<f32>,
        attn: CudaSlice<f32>,
        oa: CudaSlice<f32>,
        ao: CudaSlice<f32>,
        moe: CudaSlice<f32>,
        lg: CudaSlice<f32>,
        xg: CudaSlice<f32>,
        fg: CudaSlice<f32>,
        fu: CudaSlice<f32>,
        fh: CudaSlice<f32>,
        eo: CudaSlice<f32>,
        ids: CudaSlice<u32>,
        winids: CudaSlice<u32>,
    }

    impl ChunkBufs {
        fn new(g: &DsGpu, hp: &Ds41Hparams, cap: usize, ff_sh: usize) -> Result<Self> {
            let e = hp.n_embd;
            let ff = ff_sh.max(hp.n_ff_exp);
            let nq = hp.n_head * hp.head_dim;
            Ok(Self {
                x4: g.alloc_f32(cap * 4 * e)?,
                res4: g.alloc_f32(cap * 4 * e)?,
                flat: g.alloc_f32(cap * 4 * e)?,
                mixes: g.alloc_f32(cap * 32)?,
                mixa: g.alloc_f32(cap * 32)?,
                mixf: g.alloc_f32(cap * 32)?,
                cur: g.alloc_f32(cap * e)?,
                xn: g.alloc_f32(cap * e)?,
                qa: g.alloc_f32(cap * hp.q_lora)?,
                q: g.alloc_f32(cap * nq)?,
                kv: g.alloc_f32(cap * hp.head_dim)?,
                ck: g.alloc_f32(cap * 2 * hp.head_dim)?,
                cs: g.alloc_f32(cap * 2 * hp.head_dim)?,
                lk: g.alloc_f32(cap * 2 * hp.idx_head_dim)?,
                ls: g.alloc_f32(cap * 2 * hp.idx_head_dim)?,
                iq: g.alloc_f32(cap * hp.idx_n_head * hp.idx_head_dim)?,
                iw: g.alloc_f32(cap * hp.idx_n_head)?,
                attn: g.alloc_f32(cap * nq)?,
                oa: g.alloc_f32(cap * hp.o_groups * hp.o_lora)?,
                ao: g.alloc_f32(cap * e)?,
                moe: g.alloc_f32(cap * e)?,
                lg: g.alloc_f32(cap * hp.n_expert)?,
                xg: g.alloc_f32(cap * e)?,
                fg: g.alloc_f32(cap * ff)?,
                fu: g.alloc_f32(cap * ff)?,
                fh: g.alloc_f32(cap * ff)?,
                eo: g.alloc_f32(cap * e)?,
                ids: g.alloc_u32(cap * hp.n_expert_used + hp.n_expert)?,
                winids: g.alloc_u32(cap * hp.n_swa)?,
            })
        }
    }

    pub struct Ds4Engine {
        pub hp: Arc<Ds41Hparams>,
        gpus: Vec<DsGpu>,
        layers: Vec<LayerW>,
        scratch: Vec<Scratch>,
        /// window ring per layer: n_swa x head_dim
        win: Vec<CudaSlice<f32>>,
        /// attention compressor state per layer (ratio != 0)
        cst: Vec<Option<CompState>>,
        /// indexer compressor state per layer (ratio 4)
        lst: Vec<Option<CompState>>,
        dcache: Vec<DevCache>,
        host_cache: Arc<NvmeExpertCache>,
        host_pinned: bool,
        prefetch: Option<(usize, std::thread::JoinHandle<()>)>,
        #[allow(dead_code)]
        plan: Arc<MoeModelPlan>,
        tok_embd: DTensor,
        output_norm: CudaSlice<f32>,
        output: DTensor,
        out_hc_fn: DTensor,
        out_hc_scale: CudaSlice<f32>,
        out_hc_base: CudaSlice<f32>,
        logits: CudaSlice<f32>,
        pub n_vocab: usize,
        pub max_ctx: usize,
        pub history: Vec<u32>,
        chunk: Vec<ChunkBufs>,
        pub chunk_cap: usize,
        pub times: StepTimes,
        pub layer_split: usize,
    }

    impl Ds4Engine {
        pub fn load(model_path: &Path, opt: &EngineOptions) -> Result<Self> {
            let t0 = Instant::now();
            let idx = GgufIndex::open(model_path)?;
            let arch = idx.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
            if arch != "deepseek4" {
                bail!("arsitektur {arch} bukan deepseek4");
            }
            let hp = Ds41Hparams::from_gguf(&idx)?;
            let plan = Arc::new(idx.build_moe_plan(model_path)?);
            if opt.gpus.is_empty() || opt.gpus.len() > 2 {
                bail!("deepseek4: butuh 1 atau 2 GPU");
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
            // HCA attends every visible compressed row: bound the context by the kernel's key limit
            let max_hca = hp.compress_ratios.iter().take(n_layer).copied().max().unwrap_or(0) as usize;
            let mut max_ctx = opt.max_ctx.max(256);
            if max_hca > 0 {
                let lim = (ATTN_MAXK - hp.n_swa) * max_hca;
                if max_ctx > lim {
                    tracing::warn!(max_ctx, lim, "deepseek4: konteks dibatasi oleh jumlah key atensi HCA");
                    max_ctx = lim;
                }
            }
            info!(split, gpus = ?opt.gpus, max_ctx, "deepseek4: memuat bobot resident");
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
            let out_hc_fn = ld.mat(&gpus[last], "output_hc_fn.weight")?;
            let out_hc_scale = ld.vec_f32(&gpus[last], "output_hc_scale.weight")?;
            let out_hc_base = ld.vec_f32(&gpus[last], "output_hc_base.weight")?;
            let n_vocab = output.rows;
            let logits = gpus[last].alloc_f32(n_vocab)?;
            let e = hp.n_embd;
            let scratch = gpus
                .iter()
                .map(|g| -> Result<Scratch> {
                    Ok(Scratch {
                        x4: g.alloc_f32(4 * e)?,
                        flat: g.alloc_f32(4 * e)?,
                        m4: g.alloc_f32(4)?,
                        pre4: g.alloc_f32(4)?,
                        cur: g.alloc_f32(e)?,
                        xn: g.alloc_f32(e)?,
                        scores: g.alloc_f32(max_ctx / 4 + 1)?,
                        comp_ids: g.alloc_u32(ATTN_MAXK)?,
                        iota: g.upload_u32(&(0..ATTN_MAXK as u32).collect::<Vec<_>>())?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let chunk_cap = std::env::var("CMOD_DS41_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512).clamp(1, 8192);
            let ff_sh = layers.iter().map(|l| l.sh_gate.rows).max().unwrap_or(0);
            let chunk = gpus.iter().map(|g| ChunkBufs::new(g, &hp, chunk_cap, ff_sh)).collect::<Result<Vec<_>>>()?;
            let mut win = Vec::with_capacity(n_layer);
            let mut cst = Vec::with_capacity(n_layer);
            let mut lst = Vec::with_capacity(n_layer);
            let new_state = |g: &DsGpu, c: &CompW, ratio: usize| -> Result<CompState> {
                let ring_n = if c.w == 2 * c.d { 2 * ratio } else { ratio };
                Ok(CompState {
                    rk: g.alloc_f32(ring_n * c.w)?,
                    rs: g.alloc_f32(ring_n * c.w)?,
                    ring_n,
                    cache: g.alloc_f32((max_ctx / ratio + 1) * c.d)?,
                })
            };
            for l in &layers {
                let g = &gpus[l.gpu];
                win.push(g.alloc_f32(hp.n_swa * hp.head_dim)?);
                cst.push(match &l.comp {
                    Some(c) => Some(new_state(g, c, l.ratio)?),
                    None => None,
                });
                lst.push(match &l.idx {
                    Some(iw) => Some(new_state(g, &iw.comp, l.ratio)?),
                    None => None,
                });
            }
            gpus.iter().try_for_each(|g| g.sync())?;
            info!(resident_gb = ld.bytes as f64 / 1e9, secs = t0.elapsed().as_secs_f64(), "deepseek4: bobot resident dimuat");

            let host_cache = Arc::new(NvmeExpertCache::new(plan.clone(), opt.host_cache_mb, true, opt.io_threads)?);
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
            info!(host_pinned, slots_mb = opt.host_cache_mb, "deepseek4: host expert cache");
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
                info!(gpu = g.ordinal, name = %g.name, slots = n_slots, mb = n_slots * slot_bytes >> 20, "deepseek4: VRAM expert cache");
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
                hp: Arc::new(hp),
                gpus,
                layers,
                scratch,
                win,
                cst,
                lst,
                dcache,
                host_cache,
                host_pinned,
                prefetch: None,
                plan,
                tok_embd,
                output_norm,
                output,
                out_hc_fn,
                out_hc_scale,
                out_hc_base,
                logits,
                n_vocab,
                max_ctx,
                history: Vec::new(),
                chunk,
                chunk_cap,
                times: StepTimes::default(),
                layer_split: split,
            })
        }

        pub fn reset(&mut self) {
            self.history.clear();
        }

        pub fn cache_hits(&self) -> (u64, u64) {
            self.dcache.iter().fold((0, 0), |a, d| (a.0 + d.hits, a.1 + d.misses))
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
                        SlotTensorOffsets::FusedGateUp { .. } => bail!("layout fused tidak diharapkan untuk deepseek4"),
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
                g.sync()?;
            }
            self.times.expert_upload_s += t.elapsed().as_secs_f64();
            Ok(slots)
        }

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

        fn join_prefetch(&mut self) {
            if let Some((_, h)) = self.prefetch.take() {
                let t = Instant::now();
                let _ = h.join();
                self.times.expert_fetch_s += t.elapsed().as_secs_f64();
            }
        }

        /// Copies the chunk's residual streams (x4 of `n` tokens) from GPU `a` to GPU `b`.
        fn hop(&self, a: usize, b: usize, n: usize) -> Result<()> {
            let e = self.hp.n_embd;
            let mut h = vec![0f32; n * 4 * e];
            self.gpus[a].dtoh_f32(&self.chunk[a].x4, &mut h)?;
            self.gpus[b].htod_f32(&h, &self.chunk[b].x4)?;
            Ok(())
        }

        pub fn forward(&mut self, tok: u32, want_logits: bool) -> Result<Option<Vec<f32>>> {
            self.forward_chunk(&[tok], want_logits)
        }

        /// Tokens `toks` (appended to the sequence) through the whole model, layer by layer.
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
            if let Some(&bad) = toks.iter().find(|&&t| t as usize >= self.n_vocab) {
                bail!("token {bad} di luar vocab");
            }
            let e = self.hp.n_embd;
            self.history.extend_from_slice(toks);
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
                self.layer_chunk(il, base, n)?;
            }
            let out = if want_logits {
                let hp = &self.hp;
                let g = &self.gpus[cur_gpu];
                let s = &self.scratch[cur_gpu];
                let c = &self.chunk[cur_gpu];
                g.copy(&s.x4, &at(&c.x4, (n - 1) * 4 * e), 4 * e)?;
                g.rmsnorm(&s.x4, None, &s.flat, 4 * e, 1, hp.rms_eps)?;
                self.out_hc_fn.mv(g, &s.flat, &s.m4)?;
                g.hc_head(&s.m4, &self.out_hc_scale, &self.out_hc_base, &s.pre4, hp.hc_eps)?;
                g.hc_pre(&s.x4, &s.pre4, &s.cur, e)?;
                self.dump(cur_gpu, "result_hc_head", 0, &s.cur, e);
                g.rmsnorm(&s.cur, Some(&self.output_norm), &s.xn, e, 1, hp.rms_eps)?;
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

        /// Debug: with env `DS41_DUMP` set, print sum / sum of squares / first values of a device buffer
        /// (and write it to `DS41_DUMP_DIR/<name>-<il>.bin`).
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

        /// Feeds the chunk's compressor inputs (x = chunk.xn) to one compressor: projections, APE,
        /// emission of every block completed inside the chunk (norm + rope at the block start), and
        /// the ring update.
        #[allow(clippy::too_many_arguments)]
        fn run_compressor(g: &DsGpu, hp: &Ds41Hparams, cw: &CompW, st: &CompState, xn: &CudaSlice<f32>, ck: &CudaSlice<f32>,
                          cs: &CudaSlice<f32>, ratio: usize, il: usize, base: usize, n: usize) -> Result<()> {
            let e = hp.n_embd;
            let (w, d) = (cw.w, cw.d);
            g.matmul(&cw.wkv.buf, 0, cw.wkv.ty, w, cw.wkv.cols, xn, e, ck, w, n)?;
            g.matmul(&cw.wgate.buf, 0, cw.wgate.ty, w, cw.wgate.cols, xn, e, cs, w, n)?;
            g.add_ape(cs, &cw.ape, w, ratio, base, n)?;
            let b0 = base / ratio;
            let nb = (base + n) / ratio - b0;
            if nb > 0 {
                let rows = at(&st.cache, b0 * d);
                g.comp_emit(ck, cs, &st.rk, &st.rs, w, st.ring_n, base, ratio, w == 2 * d, d, b0, nb, &rows)?;
                g.rmsnorm(&rows, Some(&cw.norm), &rows, d, nb, hp.rms_eps)?;
                let rp = hp.rope_params(il);
                g.rope_tail_b(&rows, nb, d, 1, d, hp.rope_dim, (b0 * ratio) as f32, ratio as f32, &rp, false)?;
            }
            g.ring_store(ck, cs, &st.rk, &st.rs, w, st.ring_n, base, n)
        }

        /// Layer `il` for the `n` tokens of the chunk (positions base..base+n).
        fn layer_chunk(&mut self, il: usize, base: usize, n: usize) -> Result<()> {
            let hp = self.hp.clone();
            let e = hp.n_embd;
            let gi = self.layers[il].gpu;
            let (hd, nr) = (hp.head_dim, hp.rope_dim);
            let rp = hp.rope_params(il);
            let ratio = self.layers[il].ratio;
            let nq = hp.n_head * hd;
            let (hi, di) = (hp.idx_n_head, hp.idx_head_dim);
            let eps = hp.rms_eps;
            let iters = hp.hc_sinkhorn_iters as u32;
            let pf_min = std::env::var("CMOD_DS41_PREFETCH_MIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
            if n >= pf_min {
                self.start_prefetch(il);
            }
            // indexer needed when some token of the chunk sees more than top_k compressed rows
            let need_idx = ratio == 4 && (base + n) / ratio > hp.idx_top_k;
            // ---------- A: batched pre-attention ----------
            {
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                g.copy(&c.res4, &c.x4, n * 4 * e)?;
                g.rmsnorm(&c.x4, None, &c.flat, 4 * e, n, eps)?;
                let f = &l.hc_attn_fn;
                g.matmul(&f.buf, 0, f.ty, f.rows, f.cols, &c.flat, 4 * e, &c.mixes, 32, n)?;
                for t in 0..n {
                    g.hc_mixes(&at(&c.mixes, t * 32), &l.hc_attn_scale, &l.hc_attn_base, &at(&c.mixa, t * 32), hp.hc_eps, iters)?;
                    g.hc_pre(&at(&c.x4, t * 4 * e), &at(&c.mixa, t * 32), &at(&c.cur, t * e), e)?;
                }
                g.rmsnorm(&c.cur, Some(&l.attn_norm), &c.xn, e, n, eps)?;
                let w = &l.wq_a;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.xn, e, &c.qa, hp.q_lora, n)?;
                g.rmsnorm(&c.qa, Some(&l.q_a_norm), &c.qa, hp.q_lora, n, eps)?;
                let w = &l.wq_b;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.qa, hp.q_lora, &c.q, nq, n)?;
                g.rmsnorm(&c.q, None, &c.q, hd, n * hp.n_head, eps)?;
                g.rope_tail_b(&c.q, n, nq, hp.n_head, hd, nr, base as f32, 1.0, &rp, false)?;
                let w = &l.wkv;
                g.matmul(&w.buf, 0, w.ty, w.rows, w.cols, &c.xn, e, &c.kv, hd, n)?;
                g.rmsnorm(&c.kv, Some(&l.kv_norm), &c.kv, hd, n, eps)?;
                g.rope_tail_b(&c.kv, n, hd, 1, hd, nr, base as f32, 1.0, &rp, false)?;
                if let (Some(cw), Some(st)) = (&l.comp, &self.cst[il]) {
                    Self::run_compressor(g, &hp, cw, st, &c.xn, &c.ck, &c.cs, ratio, il, base, n)?;
                }
                if let (Some(iw), Some(st)) = (&l.idx, &self.lst[il]) {
                    Self::run_compressor(g, &hp, &iw.comp, st, &c.xn, &c.lk, &c.ls, ratio, il, base, n)?;
                    if need_idx {
                        g.matmul(&iw.q_b.buf, 0, iw.q_b.ty, iw.q_b.rows, iw.q_b.cols, &c.qa, hp.q_lora, &c.iq, hi * di, n)?;
                        g.rope_tail_b(&c.iq, n, hi * di, hi, di, nr, base as f32, 1.0, &rp, false)?;
                        g.matmul(&iw.proj.buf, 0, iw.proj.ty, iw.proj.rows, iw.proj.cols, &c.xn, e, &c.iw, hi, n)?;
                        g.scale(&c.iw, 1.0 / ((di * hi) as f32).sqrt(), n * hi)?;
                    }
                }
                if n == 1 {
                    self.dump(gi, "hc_attn_pre", il, &c.cur, e);
                    self.dump(gi, "attn_norm", il, &c.xn, e);
                    self.dump(gi, "qr_norm", il, &c.qa, hp.q_lora);
                    self.dump(gi, "q", il, &c.q, nq);
                    self.dump(gi, "kv", il, &c.kv, hd);
                }
            }
            // ---------- B: attention core, token by token ----------
            let scale = 1.0 / (hd as f32).sqrt();
            for t in 0..n {
                let pos = base + t;
                let g = &self.gpus[gi];
                let s = &self.scratch[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                g.copy(&at(&self.win[il], (pos % hp.n_swa) * hd), &at(&c.kv, t * hd), hd)?;
                let n_win = (pos + 1).min(hp.n_swa);
                let q = at(&c.q, t * nq);
                let out = at(&c.attn, t * nq);
                let wids = at(&c.winids, t * hp.n_swa);
                let n_vis = if ratio != 0 { (pos + 1) / ratio } else { 0 };
                if n_vis == 0 {
                    g.attn(&q, &self.win[il], &wids, n_win, &c.kv, hd, &s.comp_ids, 0, &l.sinks, &out, hp.n_head, hd, scale)?;
                    continue;
                }
                let st = self.cst[il].as_ref().ok_or_else(|| anyhow!("layer {il} tanpa state compressor"))?;
                let (ids, n_comp) = if ratio == 4 && n_vis > hp.idx_top_k {
                    let lstate = self.lst[il].as_ref().ok_or_else(|| anyhow!("layer {il} tanpa indexer"))?;
                    g.idx_score(&at(&c.iq, t * hi * di), &at(&c.iw, t * hi), &lstate.cache, di, 0, n_vis, hi, di, &s.scores)?;
                    let mut sc = vec![0f32; n_vis];
                    g.dtoh_f32(&s.scores, &mut sc)?;
                    let mut sel = topk_indices(&sc, hp.idx_top_k);
                    sel.sort_unstable();
                    g.htod_u32(&sel, &s.comp_ids)?;
                    (at(&s.comp_ids, 0), sel.len())
                } else {
                    (at(&s.iota, 0), n_vis)
                };
                g.attn(&q, &self.win[il], &wids, n_win, &st.cache, hd, &ids, n_comp, &l.sinks, &out, hp.n_head, hd, scale)?;
            }
            // ---------- C: output projection, hyper-connections, MoE ----------
            {
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                if n == 1 {
                    self.dump(gi, "attn_raw", il, &c.attn, nq);
                }
                g.rope_tail_b(&c.attn, n, nq, hp.n_head, hd, nr, base as f32, 1.0, &rp, true)?;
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
                    self.dump(gi, "hc_attn_post", il, &c.x4, 4 * e);
                }
                g.copy(&c.res4, &c.x4, n * 4 * e)?;
                g.rmsnorm(&c.x4, None, &c.flat, 4 * e, n, eps)?;
                let f = &l.hc_ffn_fn;
                g.matmul(&f.buf, 0, f.ty, f.rows, f.cols, &c.flat, 4 * e, &c.mixes, 32, n)?;
                for t in 0..n {
                    g.hc_mixes(&at(&c.mixes, t * 32), &l.hc_ffn_scale, &l.hc_ffn_base, &at(&c.mixf, t * 32), hp.hc_eps, iters)?;
                    g.hc_pre(&at(&c.x4, t * 4 * e), &at(&c.mixf, t * 32), &at(&c.cur, t * e), e)?;
                }
                g.rmsnorm(&c.cur, Some(&l.ffn_norm), &c.xn, e, n, eps)?;
                if n == 1 {
                    self.dump(gi, "hc_ffn_pre", il, &c.cur, e);
                    self.dump(gi, "ffn_norm", il, &c.xn, e);
                }
            }
            self.join_prefetch();
            self.moe_chunk(il, base, n)?;
            let g = &self.gpus[gi];
            let c = &self.chunk[gi];
            for t in 0..n {
                g.hc_post(&at(&c.moe, t * e), &at(&c.res4, t * 4 * e), &at(&c.mixf, t * 32), &at(&c.x4, t * 4 * e), e)?;
            }
            if n == 1 {
                self.dump(gi, "ffn_out", il, &c.moe, e);
                self.dump(gi, "l_last", il, &c.x4, 4 * e);
            }
            Ok(())
        }

        /// MoE of layer `il` for the `n` tokens of the chunk: input chunk.xn, output chunk.moe.
        fn moe_chunk(&mut self, il: usize, base: usize, n: usize) -> Result<()> {
            let hp = self.hp.clone();
            let gi = self.layers[il].gpu;
            let e = hp.n_embd;
            let ff = hp.n_ff_exp;
            let ne = hp.n_expert;
            let k = hp.n_expert_used;
            let mut lg = vec![0f32; n * ne];
            {
                let g = &self.gpus[gi];
                let c = &self.chunk[gi];
                let l = &self.layers[il];
                g.matmul(&l.gate_inp.buf, 0, l.gate_inp.ty, l.gate_inp.rows, l.gate_inp.cols, &c.xn, e, &c.lg, ne, n)?;
                let lim_sh = hp.swiglu_clamp_shexp.get(il).copied().unwrap_or(0.0);
                let ffs = l.sh_gate.rows;
                g.matmul(&l.sh_gate.buf, 0, l.sh_gate.ty, ffs, l.sh_gate.cols, &c.xn, e, &c.fg, ffs, n)?;
                g.matmul(&l.sh_up.buf, 0, l.sh_up.ty, ffs, l.sh_up.cols, &c.xn, e, &c.fu, ffs, n)?;
                g.swiglu_clamp(&c.fg, &c.fu, &c.fh, n * ffs, lim_sh)?;
                g.matmul(&l.sh_down.buf, 0, l.sh_down.ty, l.sh_down.rows, ffs, &c.fh, ffs, &c.moe, e, n)?;
                g.dtoh_f32(&c.lg, &mut lg)?;
            }
            let mut per: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
            {
                let l = &self.layers[il];
                for t in 0..n {
                    let row = &lg[t * ne..(t + 1) * ne];
                    let hash = l.tid2eid.as_ref().map(|tab| {
                        let tok = self.history[base + t] as usize;
                        &tab[tok * k..(tok + 1) * k]
                    });
                    let route = route_v4(row, l.probs_b.as_deref(), hash, k, hp.expert_weights_scale);
                    if n == 1 && std::env::var_os("DS41_DUMP").is_some() {
                        eprintln!("ROUTE {il} {:?}", route);
                    }
                    for (x, w) in route {
                        if x >= ne {
                            bail!("layer {il}: expert {x} di luar jangkauan");
                        }
                        per[x].push((t as u32, w));
                    }
                }
            }
            let used: Vec<usize> = (0..ne).filter(|&x| !per[x].is_empty()).collect();
            let mut ids: Vec<u32> = Vec::with_capacity(n * k);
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
                    for (kk, &(t, w)) in toks.iter().enumerate() {
                        g.axpy(&at(&c.moe, t as usize * e), &at(&c.eo, kk * e), w, e)?;
                    }
                }
            }
            Ok(())
        }
    }
}
