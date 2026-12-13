use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
    Q2_0,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            42 => Self::Q2_0,
            other => Self::Unknown(other),
        }
    }

    /// The GGML type id (inverse of `from_u32`).
    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::IQ2XXS => 16,
            Self::IQ2XS => 17,
            Self::IQ3XXS => 18,
            Self::IQ1S => 19,
            Self::IQ4NL => 20,
            Self::IQ3S => 21,
            Self::IQ2S => 22,
            Self::IQ4XS => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::IQ1M => 29,
            Self::BF16 => 30,
            Self::TQ1_0 => 34,
            Self::TQ2_0 => 35,
            Self::MXFP4 => 39,
            Self::Q2_0 => 42,
            Self::Unknown(v) => v,
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` matching upstream `ggml.c`.
    pub fn block_geometry(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I32 => (1, 4),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 | Self::IQ4NL => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::MXFP4 => (32, 17),
            Self::Q2_0 => (32, 10),
            Self::Q2K => (256, 84),
            Self::Q3K | Self::IQ3S => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ3XXS => (256, 98),
            Self::IQ1S => (256, 50),
            Self::IQ2S => (256, 82),
            Self::IQ4XS => (256, 136),
            Self::IQ1M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::Unknown(_) => return None,
        })
    }

    pub fn byte_size_for_shape(self, dims: &[u64]) -> Result<u64> {
        if dims.is_empty() {
            return Ok(0);
        }
        let (blk_el, blk_bytes) = self
            .block_geometry()
            .ok_or_else(|| anyhow!("Unsupported GGML tensor type: {self:?}"))?;
        let ne0 = dims[0];
        if ne0 % blk_el != 0 {
            bail!(
                "Tensor innermost dim {ne0} is not divisible by block size {blk_el} for {self:?}"
            );
        }
        let row_bytes = (ne0 / blk_el) * blk_bytes;
        let outer: u64 = dims[1..].iter().copied().product::<u64>().max(1);
        Ok(row_bytes * outer)
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayU32(Vec<u32>),
    ArrayU64(Vec<u64>),
    ArrayBool(Vec<bool>),
    SkippedArray { elem_type: u32, len: u64 },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::ArrayU32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::ArrayU64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::ArrayU64(v) => Some(v.clone()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match self {
            Self::ArrayBool(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub shard_idx: u16,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorSliceRef {
    pub shard_idx: u16,
    pub abs_offset: u64,
    pub byte_len: u64,
    pub cols: u32, // ne0 (input dim)
    pub rows: u32, // ne1 (output dim)
    pub ggml_type: GgmlType,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ExpertStorageLayout {
    /// Fused `ffn_gate_up_exps.weight` + `ffn_down_exps.weight` (e.g. Gemma 4 MoE) — 2 reads/expert!
    FusedGateUp {
        gate_up: TensorSliceRef,
        down: TensorSliceRef,
    },
    /// Separate `ffn_gate_exps.weight` + `ffn_up_exps.weight` + `ffn_down_exps.weight` (e.g. Qwen3-MoE, DeepSeek, Mixtral)
    SplitGateUp {
        gate: TensorSliceRef,
        up: TensorSliceRef,
        down: TensorSliceRef,
    },
}

impl ExpertStorageLayout {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::FusedGateUp { gate_up, down } => gate_up.byte_len + down.byte_len,
            Self::SplitGateUp { gate, up, down } => gate.byte_len + up.byte_len + down.byte_len,
        }
    }

    pub fn slice_count(&self) -> usize {
        match self {
            Self::FusedGateUp { .. } => 2,
            Self::SplitGateUp { .. } => 3,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerExpertIndex {
    pub layer: usize,
    pub num_experts: usize,
    pub max_expert_bytes: u64,
    pub fused_gate_up: bool,
    pub gate_up_type: GgmlType,
    pub down_type: GgmlType,
    pub experts: Vec<ExpertStorageLayout>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MoeModelPlan {
    pub path: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    pub file_size_bytes: u64,
    pub arch: String,
    pub model_name: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub shared_ffn_length: usize,
    pub context_length: usize,
    pub data_offset: u64,
    pub resident_bytes: u64,
    pub streamable_expert_bytes: u64,
    pub lazy_table_bytes: u64,
    pub max_single_expert_bytes: u64,
    pub total_experts: usize,
    pub quant_histogram: HashMap<String, usize>,
    #[serde(skip_serializing)]
    pub tensors: HashMap<String, GgufTensorInfo>,
    #[serde(skip_serializing)]
    pub layers: Vec<LayerExpertIndex>,
}

pub struct GgufIndex {
    pub version: u32,
    pub data_offset: u64,
    pub file_size_bytes: u64,
    pub shard_paths: Vec<PathBuf>,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

/// Resolves a single GGUF file, a split GGUF shard (`*-00001-of-00004.gguf`), or a directory
/// containing split GGUF shards into an ordered list of all shard paths.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let target = if path.is_dir() {
        let mut ggufs: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("gagal membaca direktori {}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                    && !p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .starts_with("mmproj")
            })
            .collect();
        ggufs.sort();
        ggufs
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("Tidak menemukan file .gguf di {}", path.display()))?
    } else {
        path.to_path_buf()
    };

    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if let Some(stem) = fname.strip_suffix(".gguf") {
        // Match pattern `<prefix>-NNNNN-of-MMMMM`
        if let Some(of_pos) = stem.rfind("-of-") {
            let total_str = &stem[of_pos + 4..];
            let before_of = &stem[..of_pos];
            if let Some(dash_pos) = before_of.rfind('-') {
                let idx_str = &before_of[dash_pos + 1..];
                if idx_str.len() == 5
                    && total_str.len() == 5
                    && idx_str.chars().all(|c| c.is_ascii_digit())
                    && total_str.chars().all(|c| c.is_ascii_digit())
                {
                    let total: usize = total_str.parse().unwrap_or(0);
                    if total >= 2 {
                        let prefix = &before_of[..dash_pos];
                        let parent = target.parent().unwrap_or_else(|| Path::new("."));
                        let mut shards = Vec::with_capacity(total);
                        for i in 1..=total {
                            let shard_path =
                                parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
                            if !shard_path.exists() {
                                bail!(
                                    "Shard GGUF tidak lengkap: {} tidak ditemukan (total {} shard)",
                                    shard_path.display(),
                                    total
                                );
                            }
                            shards.push(shard_path);
                        }
                        return Ok(shards);
                    }
                }
            }
        }
    }

    Ok(vec![target])
}

type ShardReadResult = (u32, u64, u64, HashMap<String, GgufValue>, Vec<GgufTensorInfo>);

impl GgufIndex {
    fn read_single_shard(
        path: &Path,
        shard_idx: u16,
        keep_kv: bool,
    ) -> Result<ShardReadResult> {
        let file = File::open(path)
            .with_context(|| format!("gagal membuka file GGUF {}", path.display()))?;
        let file_size_bytes = file.metadata()?.len();
        let mut r = BufReader::with_capacity(256 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            bail!("Bukan file GGUF valid (magic mismatch): {}", path.display());
        }
        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            bail!("Versi GGUF tidak didukung: {version}");
        }
        let n_tensors = read_u64(&mut r)?;
        let n_kv = read_u64(&mut r)?;

        let mut kv = if keep_kv {
            HashMap::with_capacity(n_kv as usize)
        } else {
            HashMap::new()
        };
        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let key = read_gguf_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let val = read_gguf_value(&mut r, vtype)?;
            if key == "general.alignment" {
                if let Some(a) = val.as_u64() {
                    alignment = a.max(1);
                }
            }
            if keep_kv {
                kv.insert(key, val);
            }
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = read_gguf_string(&mut r)?;
            let ndims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?);
            let rel_offset = read_u64(&mut r)?;
            let byte_len = ggml_type.byte_size_for_shape(&dims)?;
            raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
        }

        let pos = r.stream_position()?;
        let data_offset = pos.div_ceil(alignment) * alignment;

        let mut tensors = Vec::with_capacity(raw_tensors.len());
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            let abs_offset = data_offset + rel_offset;
            if abs_offset + byte_len > file_size_bytes {
                bail!(
                    "Tensor '{name}' pada shard {shard_idx} melampaui ukuran file ({} + {} > {})",
                    abs_offset,
                    byte_len,
                    file_size_bytes
                );
            }
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                shard_idx,
                rel_offset,
                abs_offset,
                byte_len,
            });
        }

        Ok((version, data_offset, file_size_bytes, kv, tensors))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path)?;
        let (version, data_offset, mut total_bytes, kv, mut all_tensors) =
            Self::read_single_shard(&shard_paths[0], 0, true)?;

        for (idx, shard_path) in shard_paths.iter().enumerate().skip(1) {
            let (_, _, shard_bytes, _, tensors) =
                Self::read_single_shard(shard_path, idx as u16, false)?;
            total_bytes += shard_bytes;
            all_tensors.extend(tensors);
        }

        Ok(Self {
            version,
            data_offset,
            file_size_bytes: total_bytes,
            shard_paths,
            kv,
            tensors: all_tensors,
        })
    }

    pub fn build_moe_plan(&self, path: &Path) -> Result<MoeModelPlan> {
        let arch = self
            .kv
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("unknown")
            .to_string();
        let model_name = self
            .kv
            .get("general.name")
            .and_then(GgufValue::as_str)
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            });

        let get_arch_u64 = |suffix: &str| -> usize {
            self.kv
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_u64)
                .unwrap_or(0) as usize
        };

        let raw_block_count = get_arch_u64("block_count");
        let nextn_predict_layers = get_arch_u64("nextn_predict_layers");
        // Unsloth GGUFs embed the MTP block inside the main file and include it in `block_count`
        // (e.g. block_count=41, nextn_predict_layers=1 with blk.40.nextn.eh_proj.weight).
        // Keep only the true transformer layers in `plan.block_count`; the MTP loader picks up blk.40.
        let block_count = if nextn_predict_layers > 0
            && raw_block_count > nextn_predict_layers
            && self.tensors.iter().any(|t| {
                t.name
                    == format!(
                        "blk.{}.nextn.eh_proj.weight",
                        raw_block_count - nextn_predict_layers
                    )
            }) {
            raw_block_count - nextn_predict_layers
        } else {
            raw_block_count
        };
        let embedding_length = get_arch_u64("embedding_length");
        let expert_count = get_arch_u64("expert_count");
        let expert_used_count = get_arch_u64("expert_used_count");
        let expert_ffn_length = get_arch_u64("expert_feed_forward_length");
        let shared_ffn_length = get_arch_u64("feed_forward_length");
        let context_length = get_arch_u64("context_length");

        let mut tensor_map: HashMap<String, GgufTensorInfo> =
            HashMap::with_capacity(self.tensors.len());
        let mut quant_histogram: HashMap<String, usize> = HashMap::new();
        let mut resident_bytes = 0u64;
        let mut streamable_expert_bytes = 0u64;
        let mut lazy_table_bytes = 0u64;

        for t in &self.tensors {
            *quant_histogram
                .entry(format!("{:?}", t.ggml_type))
                .or_insert(0) += 1;
            if is_streamable_expert_tensor(&t.name) {
                streamable_expert_bytes += t.byte_len;
            } else if is_lazy_table_tensor(&t.name) {
                lazy_table_bytes += t.byte_len;
            } else {
                resident_bytes += t.byte_len;
            }
            tensor_map.insert(t.name.clone(), t.clone());
        }

        let mut layers = Vec::with_capacity(block_count);
        let mut max_single_expert_bytes = 0u64;
        let mut total_experts = 0usize;

        for layer in 0..block_count {
            let down_name = format!("blk.{layer}.ffn_down_exps.weight");
            let fused_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
            let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
            let up_name = format!("blk.{layer}.ffn_up_exps.weight");

            let Some(down_t) = tensor_map.get(&down_name) else {
                continue;
            };
            if down_t.dims.len() != 3 {
                continue;
            }
            let n_exp = down_t.dims[2] as usize;
            let down_per_exp = down_t.byte_len / (n_exp as u64).max(1);

            if let Some(gu_t) = tensor_map.get(&fused_name) {
                if gu_t.dims.len() != 3 || gu_t.dims[2] as usize != n_exp {
                    bail!("Mismatch dims pada {fused_name} vs {down_name}");
                }
                let gu_per_exp = gu_t.byte_len / (n_exp as u64).max(1);
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let layout = ExpertStorageLayout::FusedGateUp {
                        gate_up: TensorSliceRef {
                            shard_idx: gu_t.shard_idx,
                            abs_offset: gu_t.abs_offset + (e as u64) * gu_per_exp,
                            byte_len: gu_per_exp,
                            cols: gu_t.dims[0] as u32,
                            rows: gu_t.dims[1] as u32,
                            ggml_type: gu_t.ggml_type,
                        },
                        down: TensorSliceRef {
                            shard_idx: down_t.shard_idx,
                            abs_offset: down_t.abs_offset + (e as u64) * down_per_exp,
                            byte_len: down_per_exp,
                            cols: down_t.dims[0] as u32,
                            rows: down_t.dims[1] as u32,
                            ggml_type: down_t.ggml_type,
                        },
                    };
                    max_single_expert_bytes = max_single_expert_bytes.max(layout.total_bytes());
                    experts.push(layout);
                }
                total_experts += n_exp;
                layers.push(LayerExpertIndex {
                    layer,
                    num_experts: n_exp,
                    max_expert_bytes: gu_per_exp + down_per_exp,
                    fused_gate_up: true,
                    gate_up_type: gu_t.ggml_type,
                    down_type: down_t.ggml_type,
                    experts,
                });
            } else if let (Some(g_t), Some(u_t)) =
                (tensor_map.get(&gate_name), tensor_map.get(&up_name))
            {
                if g_t.dims.len() != 3 || u_t.dims.len() != 3 {
                    continue;
                }
                let g_per = g_t.byte_len / (n_exp as u64).max(1);
                let u_per = u_t.byte_len / (n_exp as u64).max(1);
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let layout = ExpertStorageLayout::SplitGateUp {
                        gate: TensorSliceRef {
                            shard_idx: g_t.shard_idx,
                            abs_offset: g_t.abs_offset + (e as u64) * g_per,
                            byte_len: g_per,
                            cols: g_t.dims[0] as u32,
                            rows: g_t.dims[1] as u32,
                            ggml_type: g_t.ggml_type,
                        },
                        up: TensorSliceRef {
                            shard_idx: u_t.shard_idx,
                            abs_offset: u_t.abs_offset + (e as u64) * u_per,
                            byte_len: u_per,
                            cols: u_t.dims[0] as u32,
                            rows: u_t.dims[1] as u32,
                            ggml_type: u_t.ggml_type,
                        },
                        down: TensorSliceRef {
                            shard_idx: down_t.shard_idx,
                            abs_offset: down_t.abs_offset + (e as u64) * down_per_exp,
                            byte_len: down_per_exp,
                            cols: down_t.dims[0] as u32,
                            rows: down_t.dims[1] as u32,
                            ggml_type: down_t.ggml_type,
                        },
                    };
                    max_single_expert_bytes = max_single_expert_bytes.max(layout.total_bytes());
                    experts.push(layout);
                }
                total_experts += n_exp;
                layers.push(LayerExpertIndex {
                    layer,
                    num_experts: n_exp,
                    max_expert_bytes: g_per + u_per + down_per_exp,
                    fused_gate_up: false,
                    gate_up_type: g_t.ggml_type,
                    down_type: down_t.ggml_type,
                    experts,
                });
            }
        }

        Ok(MoeModelPlan {
            path: self.shard_paths[0].clone(),
            shard_paths: self.shard_paths.clone(),
            file_size_bytes: self.file_size_bytes,
            arch,
            model_name,
            block_count,
            embedding_length,
            expert_count,
            expert_used_count,
            expert_ffn_length,
            shared_ffn_length,
            context_length,
            data_offset: self.data_offset,
            resident_bytes,
            streamable_expert_bytes,
            lazy_table_bytes,
            max_single_expert_bytes,
            total_experts,
            quant_histogram,
            tensors: tensor_map,
            layers,
        })
    }
}

pub fn is_streamable_expert_tensor(name: &str) -> bool {
    name.starts_with("blk.")
        && (name.ends_with(".ffn_gate_up_exps.weight")
            || name.ends_with(".ffn_gate_exps.weight")
            || name.ends_with(".ffn_up_exps.weight")
            || name.ends_with(".ffn_down_exps.weight"))
}

pub fn is_lazy_table_tensor(name: &str) -> bool {
    name == "per_layer_token_embd.weight"
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        bail!("GGUF string terlalu panjang: {len}");
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_value<R: Read + Seek>(r: &mut BufReader<R>, vtype: u32) -> Result<GgufValue> {
    Ok(match vtype {
        0 => GgufValue::U8(read_u8(r)?),
        1 => GgufValue::I8(read_i8(r)?),
        2 => GgufValue::U16(read_u16(r)?),
        3 => GgufValue::I16(read_i16(r)?),
        4 => GgufValue::U32(read_u32(r)?),
        5 => GgufValue::I32(read_i32(r)?),
        6 => GgufValue::F32(read_f32(r)?),
        7 => GgufValue::Bool(read_u8(r)? != 0),
        8 => GgufValue::String(read_gguf_string(r)?),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            if len <= 256 && (elem_type == 4 || elem_type == 5) {
                let mut v = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    let val = if elem_type == 4 {
                        read_u32(r)?
                    } else {
                        read_i32(r)?.max(0) as u32
                    };
                    v.push(val);
                }
                GgufValue::ArrayU32(v)
            } else if len <= 256 && (elem_type == 10 || elem_type == 11) {
                let mut v = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    let val = if elem_type == 10 {
                        read_u64(r)?
                    } else {
                        read_i64(r)?.max(0) as u64
                    };
                    v.push(val);
                }
                GgufValue::ArrayU64(v)
            } else if len <= 256 && elem_type == 7 {
                let mut v = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    v.push(read_u8(r)? != 0);
                }
                GgufValue::ArrayBool(v)
            } else {
                skip_gguf_array(r, elem_type, len)?;
                GgufValue::SkippedArray { elem_type, len }
            }
        }
        10 => GgufValue::U64(read_u64(r)?),
        11 => GgufValue::I64(read_i64(r)?),
        12 => GgufValue::F64(read_f64(r)?),
        other => bail!("Tipe nilai GGUF tidak dikenal: {other}"),
    })
}

fn skip_gguf_array<R: Read + Seek>(
    r: &mut BufReader<R>,
    elem_type: u32,
    len: u64,
) -> Result<()> {
    match elem_type {
        0 | 1 | 7 => {
            r.seek_relative(len as i64)?;
        }
        2 | 3 => {
            r.seek_relative((len * 2) as i64)?;
        }
        4..=6 => {
            r.seek_relative((len * 4) as i64)?;
        }
        10..=12 => {
            r.seek_relative((len * 8) as i64)?;
        }
        8 => {
            for _ in 0..len {
                let slen = read_u64(r)?;
                r.seek_relative(slen as i64)?;
            }
        }
        other => bail!("Tipe elemen array GGUF tidak didukung: {other}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_i32_and_bool_gguf_arrays() {
        let mut raw = Vec::new();
        // Array of I32 (elem_type = 5, len = 6): [8, 8, 8, 8, 8, 2]
        raw.extend_from_slice(&5u32.to_le_bytes());
        raw.extend_from_slice(&6u64.to_le_bytes());
        for v in [8i32, 8, 8, 8, 8, 2] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut r = BufReader::new(Cursor::new(raw));
        let val = read_gguf_value(&mut r, 9).unwrap();
        assert_eq!(val.as_u32_slice(), Some(&[8, 8, 8, 8, 8, 2][..]));

        let mut raw_b = Vec::new();
        raw_b.extend_from_slice(&7u32.to_le_bytes());
        raw_b.extend_from_slice(&3u64.to_le_bytes());
        raw_b.extend_from_slice(&[1u8, 1, 0]);
        let mut rb = BufReader::new(Cursor::new(raw_b));
        let val_b = read_gguf_value(&mut rb, 9).unwrap();
        assert_eq!(val_b.as_bool_slice(), Some(&[true, true, false][..]));

        let mut raw_u64 = Vec::new();
        raw_u64.extend_from_slice(&10u32.to_le_bytes());
        raw_u64.extend_from_slice(&2u64.to_le_bytes());
        raw_u64.extend_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
        raw_u64.extend_from_slice(&999_999_999_999u64.to_le_bytes());
        let mut ru = BufReader::new(Cursor::new(raw_u64));
        let val_u = read_gguf_value(&mut ru, 9).unwrap();
        assert_eq!(
            val_u.as_u64_slice(),
            Some(&[0x1234_5678_9abc_def0u64, 999_999_999_999u64][..])
        );
    }
}
