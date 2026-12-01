use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::backend::nvme_moe::gguf::{
    ExpertStorageLayout, GgufTensorInfo, MoeModelPlan, TensorSliceRef,
};

/// 16 KiB alignment matches Apple Silicon page size (and is a 4x multiple of x86 4 KiB pages),
/// enabling zero-copy `MTLBuffer` wrapping (`newBufferWithBytesNoCopy`) and clean Direct I/O.
pub const PAGE_ALIGN: usize = 16_384;
const TENSOR_ALIGN: usize = 256;

fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

/// Page-aligned heap buffer suitable for zero-copy GPU unified memory (`StorageModeShared`)
/// and Direct I/O NVMe reads.
pub struct AlignedBuffer {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new_page_aligned(min_bytes: usize) -> Result<Self> {
        let len = align_up(min_bytes.max(PAGE_ALIGN), PAGE_ALIGN);
        let layout = Layout::from_size_align(len, PAGE_ALIGN)
            .map_err(|e| anyhow!("Invalid aligned buffer layout ({len}): {e}"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            bail!("Gagal alokasi page-aligned buffer {len} bytes");
        }
        Ok(Self { ptr, len, layout })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

#[derive(Debug, Clone, Copy)]
pub enum SlotTensorOffsets {
    FusedGateUp {
        gate_up_offset: usize,
        gate_up: TensorSliceRef,
        down_offset: usize,
        down: TensorSliceRef,
    },
    SplitGateUp {
        gate_offset: usize,
        gate: TensorSliceRef,
        up_offset: usize,
        up: TensorSliceRef,
        down_offset: usize,
        down: TensorSliceRef,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpertCacheStats {
    pub cached_experts: usize,
    pub capacity_experts: usize,
    pub slot_bytes: u64,
    pub vram_used_mb: f64,
    pub vram_budget_mb: f64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate_pct: f64,
    pub nvme_bytes_read: u64,
    pub nvme_read_mbps: f64,
    pub avg_miss_us: u64,
    pub direct_io_enabled: bool,
}

struct CacheSlot {
    key: Option<ExpertKey>,
    offsets: Option<SlotTensorOffsets>,
    last_used_tick: u64,
    use_count: u64,
    buffer: AlignedBuffer,
}

/// Direct I/O (`F_NOCACHE` on macOS) NVMe Expert Streamer backed by a fixed pool of
/// 16 KiB page-aligned slots managed by an LRU eviction policy.
///
/// Each slot holds one complete `(layer, expert)` weight bundle (`gate_up + down` or
/// `gate + up + down`) and can be wrapped zero-copy into Apple Metal `MTLBuffer`s.
pub struct NvmeExpertCache {
    files: Vec<File>,
    direct_io_enabled: bool,
    io_threads: usize,
    slot_bytes: usize,
    plan: Arc<MoeModelPlan>,
    inner: Mutex<CacheState>,
    hits: AtomicU64,
    misses: AtomicU64,
    nvme_bytes_read: AtomicU64,
    miss_total_us: AtomicU64,
    window_bytes: AtomicU64,
    window_started: Mutex<Instant>,
}

struct CacheState {
    tick: u64,
    map: HashMap<ExpertKey, usize>,
    slots: Vec<CacheSlot>,
}

#[derive(Debug, Clone, Copy)]
pub struct ResolvedExpert {
    pub key: ExpertKey,
    pub slot_idx: usize,
    pub offsets: SlotTensorOffsets,
    pub was_hit: bool,
}

impl NvmeExpertCache {
    pub fn new(
        plan: Arc<MoeModelPlan>,
        vram_budget_mb: usize,
        direct_io: bool,
        io_threads: usize,
    ) -> Result<Self> {
        let mut files = Vec::with_capacity(plan.shard_paths.len().max(1));
        let mut direct_io_enabled = direct_io;
        if plan.shard_paths.is_empty() {
            let f = open_direct_read(&plan.path, direct_io)?;
            if direct_io {
                direct_io_enabled &= enable_direct_io(&f);
            }
            files.push(f);
        } else {
            for sp in &plan.shard_paths {
                let f = open_direct_read(sp, direct_io)?;
                if direct_io {
                    direct_io_enabled &= enable_direct_io(&f);
                }
                files.push(f);
            }
        }

        // Reserve aligned room for up to 3 tensor slices inside each slot.
        let min_slot_bytes = (plan.max_single_expert_bytes as usize) + (3 * TENSOR_ALIGN);
        let slot_bytes = align_up(min_slot_bytes.max(PAGE_ALIGN), PAGE_ALIGN);

        let budget_bytes = (vram_budget_mb.max(32)) * 1024 * 1024;
        let min_slots = plan.expert_used_count.max(8);
        let capacity = (budget_bytes / slot_bytes)
            .clamp(min_slots, plan.total_experts.max(min_slots));

        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(CacheSlot {
                key: None,
                offsets: None,
                last_used_tick: 0,
                use_count: 0,
                buffer: AlignedBuffer::new_page_aligned(slot_bytes)?,
            });
        }

        Ok(Self {
            files,
            direct_io_enabled,
            io_threads: io_threads.clamp(1, 16),
            slot_bytes,
            plan,
            inner: Mutex::new(CacheState {
                tick: 0,
                map: HashMap::with_capacity(capacity),
                slots,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            nvme_bytes_read: AtomicU64::new(0),
            miss_total_us: AtomicU64::new(0),
            window_bytes: AtomicU64::new(0),
            window_started: Mutex::new(Instant::now()),
        })
    }

    /// Direct `pread` of a single row from a lazy table tensor (e.g. Qwen3.8-Flash-Next 51B
    /// `per_layer_token_embd.weight`) without loading the table into RAM.
    pub fn read_lazy_row(&self, info: &GgufTensorInfo, row_idx: u64, dst: &mut [u8]) -> Result<()> {
        let file = self
            .files
            .get(info.shard_idx as usize)
            .ok_or_else(|| anyhow!("Shard {} tidak ditemukan", info.shard_idx))?;
        let row_bytes = dst.len() as u64;
        let offset = info.abs_offset + row_idx * row_bytes;
        file.read_exact_at(dst, offset)
            .with_context(|| format!("gagal pread lazy row {} pada {}", row_idx, info.name))?;
        self.nvme_bytes_read.fetch_add(row_bytes, Ordering::Relaxed);
        self.window_bytes.fetch_add(row_bytes, Ordering::Relaxed);
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn direct_io_enabled(&self) -> bool {
        self.direct_io_enabled
    }

    /// Expose raw page-aligned pointer + length for every slot so Apple Metal can
    /// pre-wrap all cache slots with `new_buffer_with_bytes_no_copy` ONCE at startup.
    pub fn slot_raw_regions(&self) -> Vec<(*mut u8, usize)> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.slots
            .iter_mut()
            .map(|s| (s.buffer.as_mut_ptr(), s.buffer.len()))
            .collect()
    }

    /// Read-only access to a loaded slot's aligned byte buffer (for CPU verification / inspection).
    pub fn with_slot_bytes<F, R>(&self, slot_idx: usize, f: F) -> Result<R>
    where
        F: FnOnce(&[u8], SlotTensorOffsets) -> Result<R>,
    {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let slot = g
            .slots
            .get(slot_idx)
            .ok_or_else(|| anyhow!("Slot index {slot_idx} out of range"))?;
        let offsets = slot
            .offsets
            .ok_or_else(|| anyhow!("Slot {slot_idx} belum terisi"))?;
        f(slot.buffer.as_slice(), offsets)
    }

    /// Deduplicates `keys`, resolves VRAM cache hits immediately, selects LRU victim slots
    /// (never evicting any key present in this batch), and loads all cache misses from NVMe
    /// in parallel using `pread(2)` (`F_NOCACHE`).
    pub fn fetch_experts_batch(&self, keys: &[ExpertKey]) -> Result<Vec<ResolvedExpert>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }

        // Deduplicate while preserving deterministic order.
        let mut unique: Vec<ExpertKey> = Vec::with_capacity(keys.len());
        let mut seen: HashSet<ExpertKey> = HashSet::with_capacity(keys.len());
        for &k in keys {
            if seen.insert(k) {
                unique.push(k);
            }
        }

        // Phase 1: check hits & allocate victim slots under lock.
        struct PendingLoad {
            key: ExpertKey,
            slot_idx: usize,
            layout: ExpertStorageLayout,
            offsets: SlotTensorOffsets,
            dst_ptr: *mut u8,
            dst_len: usize,
        }
        unsafe impl Send for PendingLoad {}
        unsafe impl Sync for PendingLoad {}

        let mut resolved: Vec<ResolvedExpert> = Vec::with_capacity(unique.len());
        let mut pending: Vec<PendingLoad> = Vec::new();

        {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.tick += 1;
            let now_tick = g.tick;

            let mut pinned: HashSet<usize> = HashSet::with_capacity(unique.len());
            let mut misses_to_place: Vec<ExpertKey> = Vec::new();

            for &key in &unique {
                if let Some(&slot_idx) = g.map.get(&key) {
                    let slot = &mut g.slots[slot_idx];
                    slot.last_used_tick = now_tick;
                    slot.use_count += 1;
                    pinned.insert(slot_idx);
                    if let Some(offsets) = slot.offsets {
                        resolved.push(ResolvedExpert {
                            key,
                            slot_idx,
                            offsets,
                            was_hit: true,
                        });
                    }
                } else {
                    misses_to_place.push(key);
                }
            }

            if !misses_to_place.is_empty() {
                if unique.len() > g.slots.len() {
                    bail!(
                        "Batch meminta {} expert unik melebihi kapasitas VRAM cache ({} slots). Naikkan --vram-cache-mb.",
                        unique.len(),
                        g.slots.len()
                    );
                }
                for key in misses_to_place {
                    let layout = self.lookup_layout(key)?;
                    let victim_idx = select_lru_victim(&g.slots, &pinned)
                        .ok_or_else(|| anyhow!("Tidak ada slot LRU tersedia"))?;
                    pinned.insert(victim_idx);

                    if let Some(old_key) = g.slots[victim_idx].key.take() {
                        g.map.remove(&old_key);
                    }
                    let offsets = compute_slot_offsets(layout);
                    let slot = &mut g.slots[victim_idx];
                    slot.key = Some(key);
                    slot.offsets = Some(offsets);
                    slot.last_used_tick = now_tick;
                    slot.use_count = 1;
                    let dst_ptr = slot.buffer.as_mut_ptr();
                    let dst_len = slot.buffer.len();
                    g.map.insert(key, victim_idx);

                    pending.push(PendingLoad {
                        key,
                        slot_idx: victim_idx,
                        layout,
                        offsets,
                        dst_ptr,
                        dst_len,
                    });
                }
            }
        }

        let hit_count = resolved.len() as u64;
        if hit_count > 0 {
            self.hits.fetch_add(hit_count, Ordering::Relaxed);
        }

        // Phase 2: Execute NVMe `pread` misses in parallel outside the mutex!
        // Safety: each `PendingLoad` points to a distinct pinned slot's `AlignedBuffer`,
        // and the slots Vec never reallocates after construction.
        if !pending.is_empty() {
            let miss_count = pending.len() as u64;
            let t0 = Instant::now();
            let files_ref: &[File] = &self.files;
            let bytes_read_batch = AtomicU64::new(0);

            let chunk_size = pending.len().div_ceil(self.io_threads).max(1);
            let io_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

            std::thread::scope(|s| {
                for chunk in pending.chunks(chunk_size) {
                    let err_ref = &io_err;
                    let br_ref = &bytes_read_batch;
                    s.spawn(move || {
                        for job in chunk {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(job.dst_ptr, job.dst_len)
                            };
                            match read_expert_into_slot(files_ref, job.layout, job.offsets, dst) {
                                Ok(n) => {
                                    br_ref.fetch_add(n, Ordering::Relaxed);
                                }
                                Err(e) => {
                                    let mut guard = err_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                    return;
                                }
                            }
                        }
                    });
                }
            });

            if let Some(err) = io_err.into_inner().unwrap() {
                // Roll back failed slots from cache map so partial reads are never served.
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                for job in &pending {
                    g.map.remove(&job.key);
                    g.slots[job.slot_idx].key = None;
                    g.slots[job.slot_idx].offsets = None;
                }
                return Err(err);
            }

            let elapsed_us = t0.elapsed().as_micros() as u64;
            let total_bytes = bytes_read_batch.load(Ordering::Relaxed);
            self.misses.fetch_add(miss_count, Ordering::Relaxed);
            self.nvme_bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
            self.window_bytes.fetch_add(total_bytes, Ordering::Relaxed);
            self.miss_total_us.fetch_add(elapsed_us, Ordering::Relaxed);

            for job in pending {
                resolved.push(ResolvedExpert {
                    key: job.key,
                    slot_idx: job.slot_idx,
                    offsets: job.offsets,
                    was_hit: false,
                });
            }
        }

        Ok(resolved)
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let (cached_experts, capacity_experts) = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (g.map.len(), g.slots.len())
        };
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total = hits + misses;
        let hit_rate_pct = if total > 0 {
            (hits as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        let nvme_bytes_read = self.nvme_bytes_read.load(Ordering::Relaxed);
        let miss_us = self.miss_total_us.load(Ordering::Relaxed);
        let avg_miss_us = if misses > 0 { miss_us / misses } else { 0 };

        let nvme_read_mbps = {
            let mut ws = self.window_started.lock().unwrap_or_else(|e| e.into_inner());
            let dt = ws.elapsed().as_secs_f64();
            if dt >= 0.5 {
                let wb = self.window_bytes.swap(0, Ordering::Relaxed);
                *ws = Instant::now();
                (wb as f64 / 1_048_576.0) / dt
            } else {
                let wb = self.window_bytes.load(Ordering::Relaxed);
                if dt > 0.01 {
                    (wb as f64 / 1_048_576.0) / dt
                } else {
                    0.0
                }
            }
        };

        ExpertCacheStats {
            cached_experts,
            capacity_experts,
            slot_bytes: self.slot_bytes as u64,
            vram_used_mb: (cached_experts * self.slot_bytes) as f64 / 1_048_576.0,
            vram_budget_mb: (capacity_experts * self.slot_bytes) as f64 / 1_048_576.0,
            hits,
            misses,
            hit_rate_pct,
            nvme_bytes_read,
            nvme_read_mbps,
            avg_miss_us,
            direct_io_enabled: self.direct_io_enabled,
        }
    }

    fn lookup_layout(&self, key: ExpertKey) -> Result<ExpertStorageLayout> {
        let layer_idx = self
            .plan
            .layers
            .iter()
            .find(|l| l.layer == key.layer as usize)
            .ok_or_else(|| anyhow!("Layer {} tidak ditemukan pada indeks MoE", key.layer))?;
        layer_idx
            .experts
            .get(key.expert as usize)
            .copied()
            .ok_or_else(|| {
                anyhow!(
                    "Expert {} out of bounds untuk layer {} (max {})",
                    key.expert,
                    key.layer,
                    layer_idx.num_experts
                )
            })
    }
}

fn select_lru_victim(slots: &[CacheSlot], pinned: &HashSet<usize>) -> Option<usize> {
    // 1. Prefer an empty slot first.
    if let Some((idx, _)) = slots
        .iter()
        .enumerate()
        .find(|(i, s)| s.key.is_none() && !pinned.contains(i))
    {
        return Some(idx);
    }
    // 2. Otherwise evict the least-recently-used unpinned slot (tie-break by lower use_count).
    slots
        .iter()
        .enumerate()
        .filter(|(i, _)| !pinned.contains(i))
        .min_by_key(|(_, s)| (s.last_used_tick, s.use_count))
        .map(|(i, _)| i)
}

fn compute_slot_offsets(layout: ExpertStorageLayout) -> SlotTensorOffsets {
    match layout {
        ExpertStorageLayout::FusedGateUp { gate_up, down } => {
            let gate_up_offset = 0;
            let down_offset = align_up(gate_up.byte_len as usize, TENSOR_ALIGN);
            SlotTensorOffsets::FusedGateUp {
                gate_up_offset,
                gate_up,
                down_offset,
                down,
            }
        }
        ExpertStorageLayout::SplitGateUp { gate, up, down } => {
            let gate_offset = 0;
            let up_offset = align_up(gate.byte_len as usize, TENSOR_ALIGN);
            let down_offset = align_up(up_offset + up.byte_len as usize, TENSOR_ALIGN);
            SlotTensorOffsets::SplitGateUp {
                gate_offset,
                gate,
                up_offset,
                up,
                down_offset,
                down,
            }
        }
    }
}

fn read_expert_into_slot(
    files: &[File],
    layout: ExpertStorageLayout,
    offsets: SlotTensorOffsets,
    dst: &mut [u8],
) -> Result<u64> {
    let shard_file = |idx: u16| -> Result<&File> {
        files
            .get(idx as usize)
            .ok_or_else(|| anyhow!("Shard file index {idx} out of range"))
    };
    match (layout, offsets) {
        (
            ExpertStorageLayout::FusedGateUp { gate_up, down },
            SlotTensorOffsets::FusedGateUp {
                gate_up_offset,
                down_offset,
                ..
            },
        ) => {
            let gu_len = gate_up.byte_len as usize;
            let dn_len = down.byte_len as usize;
            shard_file(gate_up.shard_idx)?
                .read_exact_at(
                    &mut dst[gate_up_offset..gate_up_offset + gu_len],
                    gate_up.abs_offset,
                )
                .with_context(|| format!("pread gate_up gagal pada offset {}", gate_up.abs_offset))?;
            shard_file(down.shard_idx)?
                .read_exact_at(&mut dst[down_offset..down_offset + dn_len], down.abs_offset)
                .with_context(|| format!("pread down gagal pada offset {}", down.abs_offset))?;
            Ok((gu_len + dn_len) as u64)
        }
        (
            ExpertStorageLayout::SplitGateUp { gate, up, down },
            SlotTensorOffsets::SplitGateUp {
                gate_offset,
                up_offset,
                down_offset,
                ..
            },
        ) => {
            let g_len = gate.byte_len as usize;
            let u_len = up.byte_len as usize;
            let d_len = down.byte_len as usize;
            shard_file(gate.shard_idx)?
                .read_exact_at(&mut dst[gate_offset..gate_offset + g_len], gate.abs_offset)?;
            shard_file(up.shard_idx)?
                .read_exact_at(&mut dst[up_offset..up_offset + u_len], up.abs_offset)?;
            shard_file(down.shard_idx)?
                .read_exact_at(&mut dst[down_offset..down_offset + d_len], down.abs_offset)?;
            Ok((g_len + u_len + d_len) as u64)
        }
        _ => bail!("Mismatch antara layout dan slot offsets"),
    }
}

fn open_direct_read(path: &Path, _direct_io: bool) -> Result<File> {
    File::open(path).with_context(|| format!("gagal membuka GGUF {}", path.display()))
}

fn enable_direct_io(file: &File) -> bool {
    #[cfg(target_os = "macos")]
    {
        // Bypass macOS Unified Buffer Cache (page cache) so multi-GB NVMe expert streaming
        // never triggers macOS memory pressure or SSD swap writes!
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        rc == 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
        false
    }
}
