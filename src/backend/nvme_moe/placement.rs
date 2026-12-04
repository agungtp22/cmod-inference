//! Multi-GPU layer placement for NVMe-MoE (pipeline / layer split).
//!
//! Layers are cut into contiguous ranges, one range per GPU; a token crosses GPUs once per
//! range boundary (no NVLink / peer-to-peer needed). Each GPU keeps an expert cache only for
//! its own layers, so N cards hold ~N times the experts one card holds.
//!
//! `auto` splits layers proportionally to each card's expert-cache budget (so every card caches
//! the same fraction of its own layers) and, unless `GpuOrder::AsGiven`, orders cards by
//! compute speed so the fastest card runs last.

use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct GpuCandidate {
    pub ordinal: usize,
    pub name: String,
    pub free_bytes: usize,
    /// Relative compute speed (e.g. SM count x clock). Only used for ordering.
    pub speed: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuOrder {
    /// Slowest card first, fastest card last.
    Auto,
    AsGiven,
}

impl GpuOrder {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Ok(Self::Auto),
            "as-given" | "asgiven" => Ok(Self::AsGiven),
            other => bail!("--gpu-order tidak dikenal: '{other}' (pilihan: auto, as-given)"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerSplit {
    Auto,
    /// First layer id of GPU #2, #3, ... (N-1 strictly increasing values for N GPUs).
    Explicit(Vec<usize>),
}

impl LayerSplit {
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let mut v = Vec::new();
        for part in t.split(',') {
            v.push(
                part.trim()
                    .parse::<usize>()
                    .map_err(|_| anyhow::anyhow!("--layer-split tidak valid: '{t}' (contoh: auto atau 24,36)"))?,
            );
        }
        Ok(Self::Explicit(v))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    pub ordinal: usize,
    pub name: String,
    /// Expert-cache budget for this GPU in MB.
    pub cache_mb: usize,
    /// First layer id owned (inclusive) and last (exclusive; `usize::MAX` for the final GPU).
    pub first_layer: usize,
    pub end_layer: usize,
    pub n_layers: usize,
}

impl Assignment {
    pub fn owns(&self, layer: usize) -> bool {
        layer >= self.first_layer && layer < self.end_layer
    }
}

/// Distributes `total` items proportionally to `weights` (largest remainder), at least 1 each.
fn apportion(weights: &[f64], total: usize) -> Vec<usize> {
    let n = weights.len();
    debug_assert!(total >= n && n > 0);
    let sum: f64 = weights.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    let spare = total - n;
    let ideal: Vec<f64> = weights.iter().map(|w| w / sum * spare as f64).collect();
    let mut out: Vec<usize> = ideal.iter().map(|x| 1 + x.floor() as usize).collect();
    let mut left = total - out.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let fa = ideal[a] - ideal[a].floor();
        let fb = ideal[b] - ideal[b].floor();
        fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in order.iter().cycle() {
        if left == 0 {
            break;
        }
        out[i] += 1;
        left -= 1;
    }
    out
}

/// Places `layer_ids` (ascending MoE layer ids) over `cands`.
/// `cap_mb` is the per-GPU cache cap; `reserve_mb` is VRAM kept free for context + scratch.
/// `min_mb`: smallest expert-cache budget a card needs to host a layer range
/// (cache keeps `max(top_k, 8)` slots); cards below it are skipped in auto mode.
pub fn place(
    cands: &[GpuCandidate],
    order: GpuOrder,
    split: &LayerSplit,
    layer_ids: &[usize],
    cap_mb: usize,
    reserve_mb: usize,
    min_mb: usize,
) -> Result<Vec<Assignment>> {
    if cands.is_empty() {
        bail!("Tidak ada GPU yang dipilih");
    }
    if layer_ids.is_empty() {
        bail!("Model tidak punya layer MoE");
    }
    let min_mb = min_mb.max(1);
    let mut cards: Vec<(GpuCandidate, usize)> = cands
        .iter()
        .map(|c| {
            let free_mb = c.free_bytes / (1024 * 1024);
            (c.clone(), cap_mb.min(free_mb.saturating_sub(reserve_mb)))
        })
        .collect();

    if let LayerSplit::Explicit(bounds) = split {
        // An explicit split maps boundaries to cards in the order the user gave them,
        // so never reorder or silently drop a card.
        if bounds.len() + 1 != cards.len() {
            bail!(
                "--layer-split butuh {} nilai untuk {} GPU (layer awal GPU ke-2..), dapat {}",
                cards.len() - 1,
                cards.len(),
                bounds.len()
            );
        }
        if let Some((c, mb)) = cards.iter().find(|(_, mb)| *mb < min_mb) {
            bail!(
                "GPU {} ({}) hanya punya {mb} MB untuk cache expert (minimal {min_mb} MB, reserve {reserve_mb} MB); \
                 keluarkan dari --gpus atau naikkan --vram-cache-mb",
                c.ordinal,
                c.name
            );
        }
    } else {
        if order == GpuOrder::Auto {
            cards.sort_by(|a, b| a.0.speed.partial_cmp(&b.0.speed).unwrap_or(std::cmp::Ordering::Equal));
        }
        // Cards that cannot hold the minimal cache are skipped.
        for (c, mb) in cards.iter().filter(|(_, mb)| *mb < min_mb) {
            tracing::warn!(
                "GPU {} ({}) dilewati: {mb} MB untuk cache < minimal {min_mb} MB",
                c.ordinal,
                c.name
            );
        }
        cards.retain(|(_, mb)| *mb >= min_mb);
        if cards.is_empty() {
            bail!("Tidak ada GPU dengan VRAM bebas yang cukup (minimal {min_mb} MB + reserve {reserve_mb} MB)");
        }
        // Never use more cards than layers; drop the slowest/earliest first so the fastest stays last.
        while cards.len() > layer_ids.len() {
            cards.remove(0);
        }
    }

    let n_gpu = cards.len();
    let starts: Vec<usize> = match split {
        LayerSplit::Auto => {
            let weights: Vec<f64> = cards.iter().map(|(_, mb)| *mb as f64).collect();
            let counts = apportion(&weights, layer_ids.len());
            let mut idx = 0usize;
            counts
                .iter()
                .map(|&c| {
                    let s = idx;
                    idx += c;
                    s
                })
                .collect()
        }
        LayerSplit::Explicit(bounds) => {
            if bounds.windows(2).any(|w| w[0] >= w[1]) {
                bail!("--layer-split harus naik tegas: {bounds:?}");
            }
            let mut starts = vec![0usize];
            for &b in bounds {
                starts.push(layer_ids.partition_point(|&l| l < b));
            }
            starts
        }
    };

    let mut out = Vec::with_capacity(n_gpu);
    for (i, (c, mb)) in cards.iter().enumerate() {
        let lo = starts[i];
        let hi = if i + 1 < n_gpu { starts[i + 1] } else { layer_ids.len() };
        if hi <= lo {
            bail!("GPU {} tidak mendapat layer (split terlalu sempit)", c.ordinal);
        }
        out.push(Assignment {
            ordinal: c.ordinal,
            name: c.name.clone(),
            cache_mb: *mb,
            first_layer: layer_ids[lo],
            end_layer: if i + 1 < n_gpu { layer_ids[hi] } else { usize::MAX },
            n_layers: hi - lo,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(ordinal: usize, free_gb: usize, speed: f64) -> GpuCandidate {
        GpuCandidate {
            ordinal,
            name: format!("gpu{ordinal}"),
            free_bytes: free_gb << 30,
            speed,
        }
    }

    #[test]
    fn auto_splits_by_budget_and_puts_fastest_last() {
        // 5080: 16 GB but faster; 3090: 24 GB. Cap high enough that VRAM decides.
        let cands = [gpu(0, 16, 2.0), gpu(1, 24, 1.0)];
        let layers: Vec<usize> = (0..40).collect();
        let a = place(&cands, GpuOrder::Auto, &LayerSplit::Auto, &layers, 100_000, 1024, 1).unwrap();
        assert_eq!(a.iter().map(|x| x.ordinal).collect::<Vec<_>>(), vec![1, 0]);
        assert_eq!(a.iter().map(|x| x.n_layers).sum::<usize>(), 40);
        assert!(a[0].n_layers > a[1].n_layers); // bigger-VRAM card owns more layers
        assert_eq!(a[0].first_layer, 0);
        assert_eq!(a[0].end_layer, a[1].first_layer);
        assert_eq!(a[1].end_layer, usize::MAX);
    }

    #[test]
    fn as_given_keeps_order_and_cap_equalizes() {
        let cands = [gpu(0, 16, 2.0), gpu(1, 24, 1.0)];
        let layers: Vec<usize> = (0..40).collect();
        let a = place(&cands, GpuOrder::AsGiven, &LayerSplit::Auto, &layers, 4096, 1024, 1).unwrap();
        assert_eq!(a[0].ordinal, 0);
        assert_eq!((a[0].n_layers, a[1].n_layers), (20, 20));
    }

    #[test]
    fn explicit_split_uses_layer_ids() {
        let cands = [gpu(0, 24, 1.0), gpu(1, 24, 1.0), gpu(2, 24, 1.0)];
        let layers: Vec<usize> = (0..40).collect();
        let s = LayerSplit::parse("10,30").unwrap();
        let a = place(&cands, GpuOrder::AsGiven, &s, &layers, 4096, 1024, 1).unwrap();
        assert_eq!(a.iter().map(|x| x.n_layers).collect::<Vec<_>>(), vec![10, 20, 10]);
        assert!(a[1].owns(10) && a[1].owns(29) && !a[1].owns(30));
    }

    #[test]
    fn explicit_split_rejects_wrong_count_or_order() {
        let cands = [gpu(0, 24, 1.0), gpu(1, 24, 1.0)];
        let layers: Vec<usize> = (0..40).collect();
        assert!(place(&cands, GpuOrder::AsGiven, &LayerSplit::Explicit(vec![]), &layers, 4096, 0, 1).is_err());
        let three = [gpu(0, 24, 1.0), gpu(1, 24, 1.0), gpu(2, 24, 1.0)];
        assert!(place(&three, GpuOrder::AsGiven, &LayerSplit::Explicit(vec![20, 10]), &layers, 4096, 0, 1).is_err());
    }

    #[test]
    fn handles_sparse_layer_ids_and_more_cards_than_layers() {
        let cands = [gpu(0, 24, 1.0), gpu(1, 24, 2.0), gpu(2, 24, 3.0)];
        let a = place(&cands, GpuOrder::Auto, &LayerSplit::Auto, &[3, 5], 4096, 0, 1).unwrap();
        assert_eq!(a.len(), 2);
        assert_eq!(a.last().unwrap().ordinal, 2); // fastest stays
        assert_eq!(a.iter().map(|x| x.n_layers).sum::<usize>(), 2);
    }

    #[test]
    fn drops_cards_without_free_vram() {
        let cands = [gpu(0, 1, 1.0), gpu(1, 24, 1.0)];
        let layers: Vec<usize> = (0..10).collect();
        let a = place(&cands, GpuOrder::Auto, &LayerSplit::Auto, &layers, 4096, 2048, 1).unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].ordinal, 1);
    }

    #[test]
    fn parse_helpers() {
        assert_eq!(LayerSplit::parse("auto").unwrap(), LayerSplit::Auto);
        assert_eq!(LayerSplit::parse("24, 36").unwrap(), LayerSplit::Explicit(vec![24, 36]));
        assert!(LayerSplit::parse("x").is_err());
        assert_eq!(GpuOrder::parse("as_given").unwrap(), GpuOrder::AsGiven);
    }

    #[test]
    fn auto_skips_cards_below_min_budget() {
        // Card 0 has 3 GB free -> 1 GB after reserve, below the 1.5 GB minimum.
        let cands = [gpu(0, 3, 9.0), gpu(1, 24, 1.0)];
        let layers: Vec<usize> = (0..10).collect();
        let a = place(&cands, GpuOrder::Auto, &LayerSplit::Auto, &layers, 4096, 2048, 1536).unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].ordinal, 1);
        assert!(place(&cands[..1], GpuOrder::Auto, &LayerSplit::Auto, &layers, 4096, 2048, 1536).is_err());
    }

    #[test]
    fn explicit_split_keeps_given_order_and_never_drops() {
        // Auto order would put the faster card 1 last; an explicit split must not reorder.
        let cands = [gpu(1, 24, 9.0), gpu(0, 24, 1.0)];
        let layers: Vec<usize> = (0..40).collect();
        let s = LayerSplit::parse("25").unwrap();
        let a = place(&cands, GpuOrder::Auto, &s, &layers, 4096, 1024, 1).unwrap();
        assert_eq!(a.iter().map(|x| (x.ordinal, x.n_layers)).collect::<Vec<_>>(), vec![(1, 25), (0, 15)]);
        // A card below the minimum is an error, not a silent drop that shifts the boundaries.
        let small = [gpu(0, 2, 1.0), gpu(1, 24, 1.0)];
        assert!(place(&small, GpuOrder::AsGiven, &s, &layers, 4096, 1024, 1536).is_err());
    }

}
