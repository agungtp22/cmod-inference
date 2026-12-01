#[cfg(not(target_os = "macos"))]
use anyhow::Result;
#[cfg(not(target_os = "macos"))]
use crate::backend::nvme_moe::cache::SlotTensorOffsets;
#[cfg(not(target_os = "macos"))]
use crate::backend::nvme_moe::gguf::GgmlType;

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;

    use anyhow::{anyhow, bail, Result};
    use metal::{
        Buffer, CommandBufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
        ComputePipelineState, Device, MTLResourceOptions, MTLSize,
    };

    use crate::backend::nvme_moe::cache::SlotTensorOffsets;
    use crate::backend::nvme_moe::gguf::GgmlType;
    use crate::backend::nvme_moe::quant::IQ3S_GRID;

    const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct MatvecParams {
    uint rows;
    uint cols;
    ulong weight_byte_offset;
};

struct EmbedParams {
    uint tok_id;
    uint cols;
    float scale;
};

struct RmsNormParams {
    uint len;
    float eps;
    uint has_weight;
    float scalar;
};

struct HeadNormRopeParams {
    uint n_heads;
    uint head_dim;
    uint pos;
    float rope_base;
    float eps;
    uint has_weight;
    uint has_freq_factors;
    uint apply_rope;
};

struct KvStoreParams {
    uint n_head_kv;
    uint head_dim;
    uint max_seq;
    uint slot_pos;
};

struct GqaParams {
    uint n_heads;
    uint n_head_kv;
    uint head_dim;
    uint max_seq;
    uint start_pos;
    uint seq_len;
    uint is_ring;
    uint ring_size;
    float scale;
};

struct GegluParams {
    uint half_len;
};

struct VecParams {
    uint len;
    float scalar;
};

// 1 SIMDgroup (32 threads) per output row
kernel void matvec_f32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const float* w = (device const float*)(w_raw + p.weight_byte_offset) + (ulong)row * p.cols;
    float sum = 0.0f;
    for (uint c = lane; c < p.cols; c += 32) {
        sum += w[c] * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

kernel void matvec_q8_0(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 34;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 34;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const int8_t* qs = (device const int8_t*)(blk + 2);
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 32; j++) {
            s += (float)qs[j] * xb[j];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_iq4_nl(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 18;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 18;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const uchar* qs = blk + 2;
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 16; j++) {
            uchar q = qs[j];
            float lo = (float)KVALUES_IQ4NL[q & 0x0f];
            float hi = (float)KVALUES_IQ4NL[q >> 4];
            s += lo * xb[j] + hi * xb[j + 16];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_iq3_s(
    device const uchar* w_raw    [[buffer(0)]],
    device const float* x        [[buffer(1)]],
    device float* y              [[buffer(2)]],
    constant MatvecParams& p     [[buffer(3)]],
    device const uint* iq3s_grid [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 110;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 110;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = (float)as_type<half>(d_bits);
        device const uchar* qs_all = blk + 2;
        device const uchar* qh_all = blk + 66;
        device const uchar* signs_all = blk + 74;
        device const uchar* scales = blk + 106;

        uint y_off = b * 256;
        uint qs_off = 0;
        uint qh_off = 0;
        uint signs_off = 0;

        for (uint ib32 = 0; ib32 < 8; ib32 += 2) {
            uchar sc = scales[ib32 >> 1];
            float db1 = d * (float)(1 + 2 * (int)(sc & 0x0f));
            float db2 = d * (float)(1 + 2 * (int)(sc >> 4));

            uint qh0 = (uint)qh_all[qh_off];
            for (uint l = 0; l < 4; l++) {
                uint idx1 = (uint)qs_all[qs_off + 2 * l] | ((qh0 << (8 - 2 * l)) & 256u);
                uint idx2 = (uint)qs_all[qs_off + 2 * l + 1] | ((qh0 << (7 - 2 * l)) & 256u);
                uint g1 = iq3s_grid[idx1];
                uint g2 = iq3s_grid[idx2];
                uchar s = signs_all[signs_off + l];
                float sub = 0.0f;
                for (uint j = 0; j < 4; j++) {
                    float v1 = (float)((g1 >> (j * 8)) & 0xffu) * ((s & (1u << j)) ? -1.0f : 1.0f);
                    float v2 = (float)((g2 >> (j * 8)) & 0xffu) * ((s & (1u << (j + 4))) ? -1.0f : 1.0f);
                    sub += v1 * x[y_off + j] + v2 * x[y_off + j + 4];
                }
                acc += db1 * sub;
                y_off += 8;
            }
            qs_off += 8;
            signs_off += 4;

            uint qh1 = (uint)qh_all[qh_off + 1];
            for (uint l = 0; l < 4; l++) {
                uint idx1 = (uint)qs_all[qs_off + 2 * l] | ((qh1 << (8 - 2 * l)) & 256u);
                uint idx2 = (uint)qs_all[qs_off + 2 * l + 1] | ((qh1 << (7 - 2 * l)) & 256u);
                uint g1 = iq3s_grid[idx1];
                uint g2 = iq3s_grid[idx2];
                uchar s = signs_all[signs_off + l];
                float sub = 0.0f;
                for (uint j = 0; j < 4; j++) {
                    float v1 = (float)((g1 >> (j * 8)) & 0xffu) * ((s & (1u << j)) ? -1.0f : 1.0f);
                    float v2 = (float)((g2 >> (j * 8)) & 0xffu) * ((s & (1u << (j + 4))) ? -1.0f : 1.0f);
                    sub += v1 * x[y_off + j] + v2 * x[y_off + j + 4];
                }
                acc += db2 * sub;
                y_off += 8;
            }
            qh_off += 2;
            qs_off += 8;
            signs_off += 4;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void embed_q8_0(
    device const uchar* embd_raw [[buffer(0)]],
    device float* out            [[buffer(1)]],
    constant EmbedParams& p      [[buffer(2)]],
    uint i                       [[thread_position_in_grid]]
) {
    if (i >= p.cols) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 34;
    uint b = i / 32;
    uint j = i % 32;
    device const uchar* blk = embd_raw + (ulong)p.tok_id * row_bytes + (ulong)b * 34;
    ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
    float d = (float)as_type<half>(d_bits);
    int8_t q = (int8_t)blk[2 + j];
    out[i] = d * (float)q * p.scale;
}

kernel void rmsnorm(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float* y         [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.len; i += tg_size) {
        float v = x[i];
        ss += v * v;
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sdata[0] / (float)p.len + p.eps) * p.scalar;
    for (uint i = tid; i < p.len; i += tg_size) {
        float wv = p.has_weight ? w[i] : 1.0f;
        y[i] = x[i] * inv_rms * wv;
    }
}

// Per-head RMSNorm (optional weight) + optional NEOX RoPE with optional freq_factors
// Dispatch: threadgroups = (n_heads, 1, 1), threads_per_threadgroup = (256, 1, 1)
kernel void head_norm_rope_neox(
    device float* vec                [[buffer(0)]],
    device const float* w            [[buffer(1)]],
    device const float* freq_factors [[buffer(2)]],
    constant HeadNormRopeParams& p   [[buffer(3)]],
    uint head                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    if (head >= p.n_heads) return;
    device float* h = vec + (ulong)head * p.head_dim;

    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = h[i];
        ss += v * v;
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sdata[0] / (float)p.head_dim + p.eps);
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float wv = p.has_weight ? w[i] : 1.0f;
        h[i] = h[i] * inv_rms * wv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (p.apply_rope != 0) {
        uint half_d = p.head_dim / 2;
        for (uint i = tid; i < half_d; i += tg_size) {
            float ff = p.has_freq_factors ? freq_factors[i] : 1.0f;
            float inv_freq = pow(p.rope_base, -2.0f * (float)i / (float)p.head_dim);
            float theta = ((float)p.pos) * inv_freq / ff;
            float c = cos(theta);
            float s = sin(theta);
            float x0 = h[i];
            float x1 = h[i + half_d];
            h[i]          = x0 * c - x1 * s;
            h[i + half_d] = x0 * s + x1 * c;
        }
    }
}

kernel void kv_store_f16(
    device const float* k_src [[buffer(0)]],
    device const float* v_src [[buffer(1)]],
    device half* k_cache      [[buffer(2)]],
    device half* v_cache      [[buffer(3)]],
    constant KvStoreParams& p [[buffer(4)]],
    uint idx                  [[thread_position_in_grid]]
) {
    uint total = p.n_head_kv * p.head_dim;
    if (idx >= total) return;
    uint kh = idx / p.head_dim;
    uint d  = idx % p.head_dim;
    ulong dst = ((ulong)kh * p.max_seq + (ulong)p.slot_pos) * p.head_dim + d;
    k_cache[dst] = (half)k_src[idx];
    v_cache[dst] = (half)v_src[idx];
}

// Numerically stable Online-Softmax GQA Attention over f16 KV-cache.
// Dispatch: threadgroups = (n_heads, 1, 1), threads_per_threadgroup = (256, 1, 1)
// Supports head_dim up to 512 (2 elements per thread in registers!).
kernel void gqa_attention_f16(
    device const float* q     [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant GqaParams& p     [[buffer(4)]],
    uint head                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    if (head >= p.n_heads) return;
    uint kv_ratio = p.n_heads / p.n_head_kv;
    uint kv_head = head / kv_ratio;
    device const float* qh = q + (ulong)head * p.head_dim;
    device const half* kh_base = k_cache + (ulong)kv_head * p.max_seq * p.head_dim;
    device const half* vh_base = v_cache + (ulong)kv_head * p.max_seq * p.head_dim;

    float q0 = (tid < p.head_dim) ? qh[tid] : 0.0f;
    float q1 = (tid + 256 < p.head_dim) ? qh[tid + 256] : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    threadgroup float sdata[256];

    for (uint step = 0; step < p.seq_len; step++) {
        uint abs_t = p.start_pos + step;
        uint slot = (p.is_ring != 0) ? (abs_t % p.ring_size) : abs_t;
        ulong off = (ulong)slot * p.head_dim;

        float dot = 0.0f;
        if (tid < p.head_dim) dot += q0 * (float)kh_base[off + tid];
        if (tid + 256 < p.head_dim) dot += q1 * (float)kh_base[off + tid + 256];
        sdata[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sdata[tid] += sdata[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = sdata[0] * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = (step == 0) ? score : max(m_run, score);
        float alpha = (step == 0) ? 0.0f : exp(m_run - m_new);
        float beta  = exp(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;

        if (tid < p.head_dim) {
            acc0 = acc0 * alpha + beta * (float)vh_base[off + tid];
        }
        if (tid + 256 < p.head_dim) {
            acc1 = acc1 * alpha + beta * (float)vh_base[off + tid + 256];
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device float* oh = out + (ulong)head * p.head_dim;
    if (tid < p.head_dim) oh[tid] = acc0 * inv_l;
    if (tid + 256 < p.head_dim) oh[tid + 256] = acc1 * inv_l;
}

inline float safe_tanh(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

kernel void geglu_fused(
    device const float* gate_up [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant GegluParams& p     [[buffer(2)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.half_len) return;
    float g = gate_up[i];
    float u = gate_up[p.half_len + i];
    float gelu = 0.5f * g * (1.0f + safe_tanh(0.79788456f * (g + 0.044715f * g * g * g)));
    out[i] = gelu * u;
}

kernel void geglu_separate(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant VecParams& p    [[buffer(3)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    float g = gate[i];
    float u = up[i];
    float gelu = 0.5f * g * (1.0f + safe_tanh(0.79788456f * (g + 0.044715f * g * g * g)));
    out[i] = gelu * u;
}

kernel void weighted_accum(
    device float* acc         [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant VecParams& p     [[buffer(2)]],
    uint i                    [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    acc[i] += p.scalar * delta[i];
}

kernel void add_vec(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant VecParams& p [[buffer(3)]],
    uint i                [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    out[i] = a[i] + b[i];
}

kernel void add_scale_ptr(
    device const float* a         [[buffer(0)]],
    device const float* b         [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant VecParams& p         [[buffer(4)]],
    uint i                        [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    out[i] = (a[i] + b[i]) * scale_ptr[0];
}

kernel void zero_buf(
    device float* buf     [[buffer(0)]],
    constant VecParams& p [[buffer(1)]],
    uint i                [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    buf[i] = 0.0f;
}

kernel void softcap_logits(
    device float* logits  [[buffer(0)]],
    constant VecParams& p [[buffer(1)]],
    uint i                [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    logits[i] = p.scalar * safe_tanh(logits[i] / p.scalar);
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MatvecParams {
        rows: u32,
        cols: u32,
        weight_byte_offset: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        tok_id: u32,
        cols: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        len: u32,
        eps: f32,
        has_weight: u32,
        scalar: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HeadNormRopeParams {
        n_heads: u32,
        head_dim: u32,
        pos: u32,
        rope_base: f32,
        eps: f32,
        has_weight: u32,
        has_freq_factors: u32,
        apply_rope: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KvStoreParams {
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        slot_pos: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaParams {
        n_heads: u32,
        n_head_kv: u32,
        head_dim: u32,
        max_seq: u32,
        start_pos: u32,
        seq_len: u32,
        is_ring: u32,
        ring_size: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GegluParams {
        half_len: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VecParams {
        len: u32,
        scalar: f32,
    }

    pub struct MetalMoeDevice {
        device: Device,
        device_name: String,
        queue: CommandQueue,
        pipe_f32: ComputePipelineState,
        pipe_q8_0: ComputePipelineState,
        pipe_iq4_nl: ComputePipelineState,
        pipe_iq3_s: ComputePipelineState,
        pipe_embed_q8_0: ComputePipelineState,
        pipe_rmsnorm: ComputePipelineState,
        pipe_head_norm_rope: ComputePipelineState,
        pipe_kv_store: ComputePipelineState,
        pipe_gqa: ComputePipelineState,
        pipe_geglu: ComputePipelineState,
        pipe_geglu_sep: ComputePipelineState,
        pipe_accum: ComputePipelineState,
        pipe_add: ComputePipelineState,
        pipe_add_scale_ptr: ComputePipelineState,
        pipe_zero: ComputePipelineState,
        pipe_softcap: ComputePipelineState,
        iq3s_grid_buf: Buffer,
        slot_buffers: Vec<Buffer>,
        x_buf: Buffer,
        gate_up_buf: Buffer,
        hidden_buf: Buffer,
        expert_out_buf: Buffer,
        layer_out_buf: Buffer,
        max_embd: usize,
        max_ff: usize,
    }

    unsafe impl Send for MetalMoeDevice {}
    unsafe impl Sync for MetalMoeDevice {}

    impl MetalMoeDevice {
        pub fn new_with_zero_copy_slots(
            slot_regions: &[(*mut u8, usize)],
            max_embd: usize,
            max_ff: usize,
        ) -> Result<Self> {
            let device = Device::system_default()
                .ok_or_else(|| anyhow!("Tidak menemukan perangkat Apple Metal GPU"))?;
            let device_name = device.name().to_string();
            let queue = device.new_command_queue();

            let opts = CompileOptions::new();
            let library = device
                .new_library_with_source(MSL_SOURCE, &opts)
                .map_err(|e| anyhow!("Gagal kompilasi Metal MSL shader: {e}"))?;

            let make_pipe = |name: &str| -> Result<ComputePipelineState> {
                let func = library
                    .get_function(name, None)
                    .map_err(|e| anyhow!("Metal function '{name}' tidak ditemukan: {e}"))?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| anyhow!("Gagal membuat Metal pipeline '{name}': {e}"))
            };

            let pipe_f32 = make_pipe("matvec_f32")?;
            let pipe_q8_0 = make_pipe("matvec_q8_0")?;
            let pipe_iq4_nl = make_pipe("matvec_iq4_nl")?;
            let pipe_iq3_s = make_pipe("matvec_iq3_s")?;
            let pipe_embed_q8_0 = make_pipe("embed_q8_0")?;
            let pipe_rmsnorm = make_pipe("rmsnorm")?;
            let pipe_head_norm_rope = make_pipe("head_norm_rope_neox")?;
            let pipe_kv_store = make_pipe("kv_store_f16")?;
            let pipe_gqa = make_pipe("gqa_attention_f16")?;
            let pipe_geglu = make_pipe("geglu_fused")?;
            let pipe_geglu_sep = make_pipe("geglu_separate")?;
            let pipe_accum = make_pipe("weighted_accum")?;
            let pipe_add = make_pipe("add_vec")?;
            let pipe_add_scale_ptr = make_pipe("add_scale_ptr")?;
            let pipe_zero = make_pipe("zero_buf")?;
            let pipe_softcap = make_pipe("softcap_logits")?;

            let iq3s_grid_buf = device.new_buffer_with_data(
                IQ3S_GRID.as_ptr() as *const c_void,
                (IQ3S_GRID.len() * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );

            let mut slot_buffers = Vec::with_capacity(slot_regions.len());
            for &(ptr, len) in slot_regions {
                let buf = device.new_buffer_with_bytes_no_copy(
                    ptr as *mut c_void,
                    len as u64,
                    MTLResourceOptions::StorageModeShared,
                    None,
                );
                slot_buffers.push(buf);
            }

            let make_f32_buf = |count: usize| -> Buffer {
                device.new_buffer(
                    (count.max(64) * std::mem::size_of::<f32>()) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };

            let x_buf = make_f32_buf(max_embd);
            let gate_up_buf = make_f32_buf(max_ff * 2);
            let hidden_buf = make_f32_buf(max_ff);
            let expert_out_buf = make_f32_buf(max_embd);
            let layer_out_buf = make_f32_buf(max_embd);

            Ok(Self {
                device,
                device_name,
                queue,
                pipe_f32,
                pipe_q8_0,
                pipe_iq4_nl,
                pipe_iq3_s,
                pipe_embed_q8_0,
                pipe_rmsnorm,
                pipe_head_norm_rope,
                pipe_kv_store,
                pipe_gqa,
                pipe_geglu,
                pipe_geglu_sep,
                pipe_accum,
                pipe_add,
                pipe_add_scale_ptr,
                pipe_zero,
                pipe_softcap,
                iq3s_grid_buf,
                slot_buffers,
                x_buf,
                gate_up_buf,
                hidden_buf,
                expert_out_buf,
                layer_out_buf,
                max_embd,
                max_ff,
            })
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        pub fn zero_copy_slot_count(&self) -> usize {
            self.slot_buffers.len()
        }

        pub fn alloc_shared_bytes(&self, len: usize) -> Buffer {
            self.device.new_buffer(
                len.max(64) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn alloc_shared_from_slice(&self, data: &[u8]) -> Buffer {
            self.device.new_buffer_with_data(
                data.as_ptr() as *const c_void,
                data.len().max(4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn alloc_shared_f32(&self, count: usize) -> Buffer {
            self.device.new_buffer(
                (count.max(16) * std::mem::size_of::<f32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn alloc_shared_f16(&self, count: usize) -> Buffer {
            self.device.new_buffer(
                (count.max(16) * 2) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        }

        pub fn new_command_buffer(&self) -> &CommandBufferRef {
            self.queue.new_command_buffer()
        }

        pub fn slot_buffer(&self, slot_idx: usize) -> Result<&Buffer> {
            self.slot_buffers
                .get(slot_idx)
                .ok_or_else(|| anyhow!("Metal slot buffer {slot_idx} out of range"))
        }

        fn pipeline_for_type(&self, t: GgmlType) -> Result<&ComputePipelineState> {
            Ok(match t {
                GgmlType::F32 => &self.pipe_f32,
                GgmlType::Q8_0 => &self.pipe_q8_0,
                GgmlType::IQ4NL => &self.pipe_iq4_nl,
                GgmlType::IQ3S => &self.pipe_iq3_s,
                other => bail!("Metal kernel belum mendukung tipe quant {other:?}"),
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_matvec(
            &self,
            enc: &ComputeCommandEncoderRef,
            w_buf: &Buffer,
            w_byte_offset: u64,
            ggml_type: GgmlType,
            rows: u32,
            cols: u32,
            x_buf: &Buffer,
            y_buf: &Buffer,
        ) -> Result<()> {
            let pipe = self.pipeline_for_type(ggml_type)?;
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(w_buf), 0);
            enc.set_buffer(1, Some(x_buf), 0);
            enc.set_buffer(2, Some(y_buf), 0);
            let p = MatvecParams {
                rows,
                cols,
                weight_byte_offset: w_byte_offset,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<MatvecParams>() as u64,
                &p as *const MatvecParams as *const c_void,
            );
            if matches!(ggml_type, GgmlType::IQ3S) {
                enc.set_buffer(4, Some(&self.iq3s_grid_buf), 0);
            }
            enc.dispatch_thread_groups(MTLSize::new(rows as u64, 1, 1), MTLSize::new(32, 1, 1));
            Ok(())
        }

        pub fn encode_embed_q8_0(
            &self,
            enc: &ComputeCommandEncoderRef,
            embd_buf: &Buffer,
            out_buf: &Buffer,
            tok_id: u32,
            cols: u32,
            scale: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_embed_q8_0);
            enc.set_buffer(0, Some(embd_buf), 0);
            enc.set_buffer(1, Some(out_buf), 0);
            let p = EmbedParams {
                tok_id,
                cols,
                scale,
            };
            enc.set_bytes(
                2,
                std::mem::size_of::<EmbedParams>() as u64,
                &p as *const EmbedParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((cols as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_rmsnorm(
            &self,
            enc: &ComputeCommandEncoderRef,
            x_buf: &Buffer,
            w_buf: Option<(&Buffer, u64)>,
            y_buf: &Buffer,
            len: u32,
            eps: f32,
            scalar: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_rmsnorm);
            enc.set_buffer(0, Some(x_buf), 0);
            if let Some((wb, off)) = w_buf {
                enc.set_buffer(1, Some(wb), off);
            } else {
                enc.set_buffer(1, Some(x_buf), 0);
            }
            enc.set_buffer(2, Some(y_buf), 0);
            let p = RmsNormParams {
                len,
                eps,
                has_weight: u32::from(w_buf.is_some()),
                scalar,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<RmsNormParams>() as u64,
                &p as *const RmsNormParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_head_norm_rope(
            &self,
            enc: &ComputeCommandEncoderRef,
            vec_buf: &Buffer,
            w_buf: Option<(&Buffer, u64)>,
            freq_factors: Option<(&Buffer, u64)>,
            n_heads: u32,
            head_dim: u32,
            pos: u32,
            rope_base: f32,
            eps: f32,
            apply_rope: bool,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_head_norm_rope);
            enc.set_buffer(0, Some(vec_buf), 0);
            if let Some((wb, off)) = w_buf {
                enc.set_buffer(1, Some(wb), off);
            } else {
                enc.set_buffer(1, Some(vec_buf), 0);
            }
            if let Some((fb, off)) = freq_factors {
                enc.set_buffer(2, Some(fb), off);
            } else {
                enc.set_buffer(2, Some(vec_buf), 0);
            }
            let p = HeadNormRopeParams {
                n_heads,
                head_dim,
                pos,
                rope_base,
                eps,
                has_weight: u32::from(w_buf.is_some()),
                has_freq_factors: u32::from(freq_factors.is_some()),
                apply_rope: u32::from(apply_rope),
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<HeadNormRopeParams>() as u64,
                &p as *const HeadNormRopeParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_heads as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_kv_store_f16(
            &self,
            enc: &ComputeCommandEncoderRef,
            k_src: &Buffer,
            v_src: &Buffer,
            k_cache: &Buffer,
            v_cache: &Buffer,
            n_head_kv: u32,
            head_dim: u32,
            max_seq: u32,
            slot_pos: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_kv_store);
            enc.set_buffer(0, Some(k_src), 0);
            enc.set_buffer(1, Some(v_src), 0);
            enc.set_buffer(2, Some(k_cache), 0);
            enc.set_buffer(3, Some(v_cache), 0);
            let p = KvStoreParams {
                n_head_kv,
                head_dim,
                max_seq,
                slot_pos,
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<KvStoreParams>() as u64,
                &p as *const KvStoreParams as *const c_void,
            );
            let total = (n_head_kv * head_dim) as u64;
            enc.dispatch_thread_groups(MTLSize::new(total.div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gqa_attention_f16(
            &self,
            enc: &ComputeCommandEncoderRef,
            q_buf: &Buffer,
            k_cache: &Buffer,
            v_cache: &Buffer,
            out_buf: &Buffer,
            n_heads: u32,
            n_head_kv: u32,
            head_dim: u32,
            max_seq: u32,
            start_pos: u32,
            seq_len: u32,
            is_ring: bool,
            ring_size: u32,
            scale: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gqa);
            enc.set_buffer(0, Some(q_buf), 0);
            enc.set_buffer(1, Some(k_cache), 0);
            enc.set_buffer(2, Some(v_cache), 0);
            enc.set_buffer(3, Some(out_buf), 0);
            let p = GqaParams {
                n_heads,
                n_head_kv,
                head_dim,
                max_seq,
                start_pos,
                seq_len,
                is_ring: u32::from(is_ring),
                ring_size,
                scale,
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<GqaParams>() as u64,
                &p as *const GqaParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_heads as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        pub fn encode_geglu_fused(
            &self,
            enc: &ComputeCommandEncoderRef,
            gate_up_buf: &Buffer,
            out_buf: &Buffer,
            half_len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_geglu);
            enc.set_buffer(0, Some(gate_up_buf), 0);
            enc.set_buffer(1, Some(out_buf), 0);
            let p = GegluParams { half_len };
            enc.set_bytes(
                2,
                std::mem::size_of::<GegluParams>() as u64,
                &p as *const GegluParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((half_len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_geglu_separate(
            &self,
            enc: &ComputeCommandEncoderRef,
            gate_buf: &Buffer,
            up_buf: &Buffer,
            out_buf: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_geglu_sep);
            enc.set_buffer(0, Some(gate_buf), 0);
            enc.set_buffer(1, Some(up_buf), 0);
            enc.set_buffer(2, Some(out_buf), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                3,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_weighted_accum(
            &self,
            enc: &ComputeCommandEncoderRef,
            acc_buf: &Buffer,
            delta_buf: &Buffer,
            len: u32,
            weight: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_accum);
            enc.set_buffer(0, Some(acc_buf), 0);
            enc.set_buffer(1, Some(delta_buf), 0);
            let p = VecParams { len, scalar: weight };
            enc.set_bytes(
                2,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_add(
            &self,
            enc: &ComputeCommandEncoderRef,
            a_buf: &Buffer,
            b_buf: &Buffer,
            out_buf: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_add);
            enc.set_buffer(0, Some(a_buf), 0);
            enc.set_buffer(1, Some(b_buf), 0);
            enc.set_buffer(2, Some(out_buf), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                3,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_add_scale_ptr(
            &self,
            enc: &ComputeCommandEncoderRef,
            a_buf: &Buffer,
            b_buf: &Buffer,
            scale_buf: &Buffer,
            scale_offset: u64,
            out_buf: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_add_scale_ptr);
            enc.set_buffer(0, Some(a_buf), 0);
            enc.set_buffer(1, Some(b_buf), 0);
            enc.set_buffer(2, Some(scale_buf), scale_offset);
            enc.set_buffer(3, Some(out_buf), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                4,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_zero(&self, enc: &ComputeCommandEncoderRef, buf: &Buffer, len: u32) {
            enc.set_compute_pipeline_state(&self.pipe_zero);
            enc.set_buffer(0, Some(buf), 0);
            let p = VecParams { len, scalar: 0.0 };
            enc.set_bytes(
                1,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_softcap(
            &self,
            enc: &ComputeCommandEncoderRef,
            logits_buf: &Buffer,
            len: u32,
            cap: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_softcap);
            enc.set_buffer(0, Some(logits_buf), 0);
            let p = VecParams { len, scalar: cap };
            enc.set_bytes(
                1,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        /// Encodes ALL `top-K` experts for a MoE layer directly into an active encoder
        /// using the Zero-Copy slot buffers (no CPU-GPU copy of input/output!).
        pub fn encode_moe_experts_fused(
            &self,
            enc: &ComputeCommandEncoderRef,
            moe_in_buf: &Buffer,
            experts: &[(usize, SlotTensorOffsets, f32)],
            moe_out_buf: &Buffer,
            embd: u32,
        ) -> Result<()> {
            self.encode_zero(enc, moe_out_buf, embd);
            for &(slot_idx, offsets, weight) in experts {
                let slot_buf = self.slot_buffer(slot_idx)?;
                match offsets {
                    SlotTensorOffsets::FusedGateUp {
                        gate_up_offset,
                        gate_up,
                        down_offset,
                        down,
                    } => {
                        let half_ff = gate_up.rows / 2;
                        self.encode_matvec(
                            enc,
                            slot_buf,
                            gate_up_offset as u64,
                            gate_up.ggml_type,
                            gate_up.rows,
                            gate_up.cols,
                            moe_in_buf,
                            &self.gate_up_buf,
                        )?;
                        self.encode_geglu_fused(enc, &self.gate_up_buf, &self.hidden_buf, half_ff);
                        self.encode_matvec(
                            enc,
                            slot_buf,
                            down_offset as u64,
                            down.ggml_type,
                            down.rows,
                            down.cols,
                            &self.hidden_buf,
                            &self.expert_out_buf,
                        )?;
                        self.encode_weighted_accum(
                            enc,
                            moe_out_buf,
                            &self.expert_out_buf,
                            embd,
                            weight,
                        );
                    }
                    SlotTensorOffsets::SplitGateUp { .. } => {
                        bail!("SplitGateUp belum diaktifkan pada MVP Gemma-4");
                    }
                }
            }
            Ok(())
        }

        /// Runs a single quantized `matvec` directly from a zero-copy NVMe cache slot buffer.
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
                bail!("Metal matvec dim mismatch");
            }
            let slot_buf = self.slot_buffer(slot_idx)?;

            let (in_buf, out_buf) = if cols <= self.max_embd && rows <= self.max_ff * 2 {
                (&self.x_buf, &self.gate_up_buf)
            } else if cols <= self.max_ff && rows <= self.max_embd {
                (&self.hidden_buf, &self.expert_out_buf)
            } else {
                bail!("Metal scratch buffer terlalu kecil (rows={rows}, cols={cols})");
            };

            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), in_buf.contents() as *mut f32, cols);
            }

            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            self.encode_matvec(
                enc,
                slot_buf,
                weight_byte_offset as u64,
                ggml_type,
                rows as u32,
                cols as u32,
                in_buf,
                out_buf,
            )?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();

            unsafe {
                std::ptr::copy_nonoverlapping(out_buf.contents() as *const f32, out.as_mut_ptr(), rows);
            }
            Ok(())
        }

        /// Standalone benchmark helper executing `top-K` experts from CPU slice `x` to `out`.
        pub fn exec_moe_layer_fused(
            &self,
            x: &[f32],
            experts: &[(usize, SlotTensorOffsets, f32)],
            out: &mut [f32],
        ) -> Result<()> {
            let embd = x.len();
            if out.len() != embd || embd > self.max_embd {
                bail!(
                    "exec_moe_layer_fused dim mismatch: embd={embd} max={}",
                    self.max_embd
                );
            }
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_buf.contents() as *mut f32, embd);
            }
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            self.encode_moe_experts_fused(enc, &self.x_buf, experts, &self.layer_out_buf, embd as u32)?;
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.layer_out_buf.contents() as *const f32,
                    out.as_mut_ptr(),
                    embd,
                );
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::MetalMoeDevice;

#[cfg(not(target_os = "macos"))]
pub struct MetalMoeDevice;

#[cfg(not(target_os = "macos"))]
impl MetalMoeDevice {
    pub fn new_with_zero_copy_slots(
        _slot_regions: &[(*mut u8, usize)],
        _max_embd: usize,
        _max_ff: usize,
    ) -> Result<Self> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
    pub fn device_name(&self) -> &str {
        "unavailable"
    }
    pub fn zero_copy_slot_count(&self) -> usize {
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_from_slot(
        &self,
        _slot_idx: usize,
        _weight_byte_offset: usize,
        _ggml_type: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
    pub fn exec_moe_layer_fused(
        &self,
        _x: &[f32],
        _experts: &[(usize, SlotTensorOffsets, f32)],
        _out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("MetalMoeDevice hanya tersedia di macOS Apple Silicon")
    }
}
