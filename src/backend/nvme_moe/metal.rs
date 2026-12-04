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
    uint n_rot;
};

struct GroupedNormParams {
    uint n_groups;
    uint group_len;
    float eps;
};

struct HcParams {
    uint embd;
    uint hc;
};

struct Conv1dParams {
    uint channels;
    uint kern;
    uint dil;
    uint hist_len;
    uint apply_silu;
};

struct GdnParams {
    uint num_k_heads;
    uint num_v_heads;
    uint head_dim;
    uint q_offset;
    uint k_offset;
    uint v_offset;
};

struct QsaSplitParams {
    uint n_heads;
    uint head_dim;
    uint pos;
    uint n_rot;
    float rope_base;
    float eps;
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

kernel void matvec_bf16(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    device const ushort* w = (device const ushort*)(w_raw + p.weight_byte_offset) + (ulong)row * p.cols;
    float sum = 0.0f;
    for (uint c = lane; c < p.cols; c += 32) {
        float wf = as_type<float>(((uint)w[c]) << 16);
        sum += wf * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

kernel void matvec_q5_1(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 32;
    ulong row_bytes = (ulong)nb * 24;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 24;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        ushort m_bits = (ushort)blk[2] | ((ushort)blk[3] << 8);
        float d = (float)as_type<half>(d_bits);
        float m = (float)as_type<half>(m_bits);
        uint qh = (uint)blk[4] | ((uint)blk[5] << 8) | ((uint)blk[6] << 16) | ((uint)blk[7] << 24);
        device const uchar* qs = blk + 8;
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 16; j++) {
            uint xh0 = ((qh >> j) << 4) & 0x10u;
            uint xh1 = (qh >> (j + 12)) & 0x10u;
            float x0 = (float)((qs[j] & 0x0fu) | xh0);
            float x1 = (float)((qs[j] >> 4) | xh1);
            s += (x0 * d + m) * xb[j] + (x1 * d + m) * xb[j + 16];
        }
        acc += s;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& d_out, thread uchar& m_out) {
    if (j < 4) {
        d_out = q[j] & 63;
        m_out = q[j + 4] & 63;
    } else {
        d_out = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m_out = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

kernel void matvec_q4_k(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 144;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 144;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        ushort dmin_bits = (ushort)blk[2] | ((ushort)blk[3] << 8);
        float d = (float)as_type<half>(d_bits);
        float dmin = (float)as_type<half>(dmin_bits);
        device const uchar* scales = blk + 4;
        device const uchar* qs = blk + 16;
        uint y_off = b * 256;
        uint is = 0;
        for (uint j = 0; j < 4; j++) {
            uchar sc1, m1_q, sc2, m2_q;
            get_scale_min_k4(is, scales, sc1, m1_q);
            get_scale_min_k4(is + 1, scales, sc2, m2_q);
            float d1 = d * (float)sc1;
            float m1 = dmin * (float)m1_q;
            float d2 = d * (float)sc2;
            float m2 = dmin * (float)m2_q;
            device const uchar* q = qs + j * 32;
            float s1 = 0.0f;
            float s2 = 0.0f;
            for (uint l = 0; l < 32; l++) {
                s1 += (d1 * (float)(q[l] & 0x0fu) - m1) * x[y_off + l];
                s2 += (d2 * (float)(q[l] >> 4) - m2) * x[y_off + 32 + l];
            }
            acc += s1 + s2;
            y_off += 64;
            is += 2;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_q5_k(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 176;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 176;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        ushort dmin_bits = (ushort)blk[2] | ((ushort)blk[3] << 8);
        float d = (float)as_type<half>(d_bits);
        float dmin = (float)as_type<half>(dmin_bits);
        device const uchar* scales = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        uint y_off = b * 256;
        uint is = 0;
        uchar u1 = 1;
        uchar u2 = 2;
        for (uint j = 0; j < 4; j++) {
            uchar sc1, m1_q, sc2, m2_q;
            get_scale_min_k4(is, scales, sc1, m1_q);
            get_scale_min_k4(is + 1, scales, sc2, m2_q);
            float d1 = d * (float)sc1;
            float m1 = dmin * (float)m1_q;
            float d2 = d * (float)sc2;
            float m2 = dmin * (float)m2_q;
            device const uchar* q = qs + j * 32;
            float s1 = 0.0f;
            float s2 = 0.0f;
            for (uint l = 0; l < 32; l++) {
                float v1 = (float)((q[l] & 0x0fu) + ((qh[l] & u1) ? 16u : 0u));
                float v2 = (float)((q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
                s1 += (d1 * v1 - m1) * x[y_off + l];
                s2 += (d2 * v2 - m2) * x[y_off + 32 + l];
            }
            acc += s1 + s2;
            y_off += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

kernel void matvec_q6_k(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MatvecParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 210;
    device const uchar* row_ptr = w_raw + p.weight_byte_offset + (ulong)row * row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const uchar* blk = row_ptr + (ulong)b * 210;
        device const uchar* ql_all = blk;
        device const uchar* qh_all = blk + 128;
        device const int8_t* sc_all = (device const int8_t*)(blk + 192);
        ushort d_bits = (ushort)blk[208] | ((ushort)blk[209] << 8);
        float d = (float)as_type<half>(d_bits);
        for (uint n = 0; n < 2; n++) {
            device const uchar* ql = ql_all + n * 64;
            device const uchar* qh = qh_all + n * 32;
            device const int8_t* sc = sc_all + n * 8;
            uint y_off = b * 256 + n * 128;
            float s = 0.0f;
            for (uint l = 0; l < 32; l++) {
                uint is = l >> 4;
                int q1 = (int)((ql[l] & 0x0fu) | ((qh[l] & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s += (float)sc[is] * (float)q1 * x[y_off + l];
                s += (float)sc[is + 2] * (float)q2 * x[y_off + l + 32];
                s += (float)sc[is + 4] * (float)q3 * x[y_off + l + 64];
                s += (float)sc[is + 6] * (float)q4 * x[y_off + l + 96];
            }
            acc += d * s;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = acc;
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

// Q6_K token embedding row: element i of row tok_id (cols % 256 == 0).
kernel void embed_q6_k(
    device const uchar* embd_raw [[buffer(0)]],
    device float* out            [[buffer(1)]],
    constant EmbedParams& p      [[buffer(2)]],
    uint i                       [[thread_position_in_grid]]
) {
    if (i >= p.cols) return;
    uint nb = p.cols / 256;
    ulong row_bytes = (ulong)nb * 210;
    device const uchar* blk = embd_raw + (ulong)p.tok_id * row_bytes + (ulong)(i / 256) * 210;
    uint j = i % 256;
    uint n = j / 128;
    uint r = j % 128;
    uint quarter = r / 32;
    uint l = r % 32;
    uchar ql = blk[n * 64 + l + (quarter & 1u) * 32];
    uchar qh = blk[128 + n * 32 + l];
    int8_t sc = (int8_t)blk[192 + n * 8 + l / 16 + quarter * 2];
    uint lo = (quarter >= 2) ? (uint)(ql >> 4) : (uint)(ql & 0x0fu);
    int q = (int)(lo | (((uint)(qh >> (2 * quarter)) & 3u) << 4)) - 32;
    ushort d_bits = (ushort)blk[208] | ((ushort)blk[209] << 8);
    float d = (float)as_type<half>(d_bits);
    out[i] = d * (float)sc * (float)q * p.scale;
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
        uint rot_dim = (p.n_rot > 0 && p.n_rot <= p.head_dim) ? p.n_rot : p.head_dim;
        uint half_d = rot_dim / 2;
        for (uint i = tid; i < half_d; i += tg_size) {
            float ff = p.has_freq_factors ? freq_factors[i] : 1.0f;
            float inv_freq = pow(p.rope_base, -2.0f * (float)i / (float)rot_dim);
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

// Same as gqa_attention_f16, but over the cache cells sel[0..p.seq_len) (QSA lightning-indexer
// pick). Dispatch: threadgroups = (n_heads, 1, 1), threads_per_threadgroup = (256, 1, 1).
kernel void gqa_attention_f16_sel(
    device const float* q      [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant GqaParams& p      [[buffer(4)]],
    device const uint* sel     [[buffer(5)]],
    uint head                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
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
        ulong off = (ulong)sel[step] * p.head_dim;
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
        if (tid < p.head_dim) acc0 = acc0 * alpha + beta * (float)vh_base[off + tid];
        if (tid + 256 < p.head_dim) acc1 = acc1 * alpha + beta * (float)vh_base[off + tid + 256];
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

kernel void swiglu_fused(
    device const float* gate_up [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant VecParams& p       [[buffer(2)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    float g = gate_up[i];
    float u = gate_up[p.len + i];
    float silu = g / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
    if (p.scalar > 0.0f) {
        u = clamp(u, -p.scalar, p.scalar);
        silu = min(silu, p.scalar);
    }
    out[i] = silu * u;
}

kernel void swiglu_separate(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant VecParams& p    [[buffer(3)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    float g = gate[i];
    float u = up[i];
    float silu = g / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
    if (p.scalar > 0.0f) {
        u = clamp(u, -p.scalar, p.scalar);
        silu = min(silu, p.scalar);
    }
    out[i] = silu * u;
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

// === Qwen4Exp (Qwen3.8-Flash-Next) Kernels ===

inline float safe_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -40.0f, 40.0f)));
}

inline float safe_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

kernel void hc_init_repeat(
    device const float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant HcParams& p    [[buffer(2)]],
    uint idx                [[thread_position_in_grid]]
) {
    uint total = p.embd * p.hc;
    if (idx >= total) return;
    dst[idx] = src[idx % p.embd];
}

// Grouped RMSNorm over `n_groups` contiguous vectors of length `group_len`, with per-element weight [n_groups, group_len].
kernel void rmsnorm_grouped(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant GroupedNormParams& p [[buffer(3)]],
    uint g                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (g >= p.n_groups) return;
    ulong base = (ulong)g * p.group_len;
    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.group_len; i += tg_size) {
        float v = x[base + i];
        ss += v * v;
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sdata[0] / (float)p.group_len + p.eps);
    for (uint i = tid; i < p.group_len; i += tg_size) {
        y[base + i] = x[base + i] * inv_rms * w[base + i];
    }
}

kernel void silu_scale_inplace(
    device float* buf     [[buffer(0)]],
    constant VecParams& p [[buffer(1)]],
    uint i                [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    float v = buf[i] * p.scalar;
    buf[i] = v * safe_sigmoid(v);
}

kernel void hc_mix_reduce(
    device const float* xn   [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant HcParams& p     [[buffer(3)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= p.embd) return;
    float acc = 0.0f;
    for (uint c = 0; c < p.hc; c++) {
        ulong idx = (ulong)c * p.embd + i;
        acc += xn[idx] * safe_sigmoid(gate[idx]);
    }
    out[i] = acc / (float)p.hc;
}

kernel void hc_combine_add(
    device float* res_hc       [[buffer(0)]],
    device const float* blk    [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant HcParams& p       [[buffer(3)]],
    uint idx                   [[thread_position_in_grid]]
) {
    uint total = p.embd * p.hc;
    if (idx >= total) return;
    uint c = idx / p.embd;
    uint i = idx % p.embd;
    float w = 2.0f * safe_sigmoid(inject[c] / (float)p.hc);
    res_hc[idx] += blk[i] * w;
}

// Causal depthwise conv1d (supports dilation >= 1) + optional SiLU + state shift in place.
// state layout: [channels, hist_len] where hist_len = (kern - 1) * dil.
// weight layout: [channels, kern] (GGML [kern, channels] -> row c has `kern` floats).
kernel void depthwise_conv1d_step(
    device const float* x     [[buffer(0)]],
    device float* state       [[buffer(1)]],
    device const float* w     [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant Conv1dParams& p  [[buffer(4)]],
    uint c                    [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    device float* st = state + (ulong)c * p.hist_len;
    device const float* wc = w + (ulong)c * p.kern;
    float x_cur = x[c];
    float sum = 0.0f;
    for (uint k = 0; k < p.kern; k++) {
        uint back = (p.kern - 1 - k) * p.dil;
        float val = (back == 0) ? x_cur : st[p.hist_len - back];
        sum += wc[k] * val;
    }
    // Shift history left by 1 and append x_cur
    for (uint j = 0; j + 1 < p.hist_len; j++) {
        st[j] = st[j + 1];
    }
    if (p.hist_len > 0) {
        st[p.hist_len - 1] = x_cur;
    }
    out[c] = (p.apply_silu != 0) ? (sum * safe_sigmoid(sum)) : sum;
}

kernel void gdn_l2_norm_heads(
    device float* vec             [[buffer(0)]],
    constant GroupedNormParams& p [[buffer(1)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (h >= p.n_groups) return;
    device float* ptr = vec + (ulong)h * p.group_len;
    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.group_len; i += tg_size) {
        float v = ptr[i];
        ss += v * v;
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l2 = rsqrt(sdata[0] + p.eps);
    for (uint i = tid; i < p.group_len; i += tg_size) {
        ptr[i] *= inv_l2;
    }
}

kernel void gdn_beta_gate_prep(
    device float* beta          [[buffer(0)]],
    device float* alpha         [[buffer(1)]],
    device const float* ssm_dt  [[buffer(2)]],
    device const float* ssm_a   [[buffer(3)]],
    constant VecParams& p       [[buffer(4)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    beta[i] = safe_sigmoid(beta[i]);
    alpha[i] = safe_softplus(alpha[i] + ssm_dt[i]) * ssm_a[i];
}

// Gated DeltaNet single-token recurrent step.
// Dispatch: threadgroups = (head_dim, num_v_heads, 1), threads_per_threadgroup = (32, 1, 1)
// state layout: [num_v_heads, head_dim (v_col), head_dim (k_row)] — contiguous along k_row for coalesced SIMD dot!
kernel void gdn_recurrent_step(
    device const float* qkv   [[buffer(0)]],
    device const float* beta  [[buffer(1)]],
    device const float* gate  [[buffer(2)]],
    device float* state       [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant GdnParams& p     [[buffer(5)]],
    uint3 tgpig               [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint v_col = tgpig.x;
    uint vh = tgpig.y;
    if (v_col >= p.head_dim || vh >= p.num_v_heads) return;
    uint kh = vh % p.num_k_heads;

    device const float* q = qkv + p.q_offset + (ulong)kh * p.head_dim;
    device const float* k = qkv + p.k_offset + (ulong)kh * p.head_dim;
    float v_val = qkv[p.v_offset + (ulong)vh * p.head_dim + v_col];
    float decay = exp(gate[vh]);
    float b = beta[vh];

    device float* s_row = state + ((ulong)vh * p.head_dim + v_col) * p.head_dim;

    // 1. Decay state & compute s_k = dot(S, k)
    float s_k = 0.0f;
    for (uint j = lane; j < p.head_dim; j += 32) {
        float sv = s_row[j] * decay;
        s_row[j] = sv;
        s_k += sv * k[j];
    }
    s_k = simd_sum(s_k);

    // 2. Delta update & compute y = dot(S_new, q)
    float d = (v_val - s_k) * b;
    float y = 0.0f;
    for (uint j = lane; j < p.head_dim; j += 32) {
        float sv = s_row[j] + k[j] * d;
        s_row[j] = sv;
        y += sv * q[j];
    }
    y = simd_sum(y);

    if (lane == 0) {
        out[(ulong)vh * p.head_dim + v_col] = y * rsqrt((float)p.head_dim);
    }
}

// Per-head RMSNorm with shared weight [head_dim] multiplied by sigmoid(z) (Qwen4Exp GDN output norm).
kernel void gdn_norm_gated_sigmoid(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device const float* z       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant GroupedNormParams& p [[buffer(4)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (h >= p.n_groups) return;
    ulong base = (ulong)h * p.group_len;
    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.group_len; i += tg_size) {
        float v = x[base + i];
        ss += v * v;
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sdata[0] / (float)p.group_len + p.eps);
    for (uint i = tid; i < p.group_len; i += tg_size) {
        y[base + i] = x[base + i] * inv_rms * w[i] * safe_sigmoid(z[base + i]);
    }
}

// Extracts interleaved [Q(head_dim), gate(head_dim)] from Qcur_full, applies per-head Q-norm + partial NEOX RoPE to Q.
kernel void qsa_split_q_gate_norm_rope(
    device const float* q_full [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out        [[buffer(2)]],
    device float* gate_out     [[buffer(3)]],
    constant QsaSplitParams& p [[buffer(4)]],
    uint head                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (head >= p.n_heads) return;
    device const float* src_q = q_full + (ulong)head * p.head_dim * 2;
    device const float* src_g = src_q + p.head_dim;
    device float* dst_q = q_out + (ulong)head * p.head_dim;
    device float* dst_g = gate_out + (ulong)head * p.head_dim;

    threadgroup float sdata[256];
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = src_q[i];
        ss += v * v;
        dst_g[i] = src_g[i];
    }
    sdata[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sdata[0] / (float)p.head_dim + p.eps);
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        dst_q[i] = src_q[i] * inv_rms * q_norm[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint rot_dim = (p.n_rot > 0 && p.n_rot <= p.head_dim) ? p.n_rot : p.head_dim;
    uint half_d = rot_dim / 2;
    for (uint i = tid; i < half_d; i += tg_size) {
        float inv_freq = pow(p.rope_base, -2.0f * (float)i / (float)rot_dim);
        float theta = ((float)p.pos) * inv_freq;
        float c = cos(theta);
        float s = sin(theta);
        float x0 = dst_q[i];
        float x1 = dst_q[i + half_d];
        dst_q[i]          = x0 * c - x1 * s;
        dst_q[i + half_d] = x0 * s + x1 * c;
    }
}

kernel void mul_sigmoid_gate(
    device float* x          [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant VecParams& p    [[buffer(2)]],
    uint i                   [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    x[i] *= safe_sigmoid(gate[i]);
}

kernel void add_sigmoid_scalar_mul(
    device float* acc            [[buffer(0)]],
    device const float* x        [[buffer(1)]],
    device const float* gate_ptr [[buffer(2)]],
    constant VecParams& p        [[buffer(3)]],
    uint i                       [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    acc[i] += x[i] * safe_sigmoid(gate_ptr[0]);
}

// PLE gated value: computes per-stream dot(key_n[c], query_n[c])/sqrt(embd), signed-sqrt sigmoid gate,
// and writes gated[c, i] = value[i] * gate[c].
kernel void ple_compute_gated(
    device const float* key_n   [[buffer(0)]],
    device const float* query_n [[buffer(1)]],
    device const float* value   [[buffer(2)]],
    device float* gated         [[buffer(3)]],
    constant HcParams& p        [[buffer(4)]],
    uint c                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (c >= p.hc) return;
    ulong base = (ulong)c * p.embd;
    threadgroup float sdata[256];
    float dot = 0.0f;
    for (uint i = tid; i < p.embd; i += tg_size) {
        dot += key_n[base + i] * query_n[base + i];
    }
    sdata[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = sdata[0] * rsqrt((float)p.embd);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrt(max(fabs(s), 1e-6f));
    float g = safe_sigmoid(sgn * mag);
    for (uint i = tid; i < p.embd; i += tg_size) {
        gated[base + i] = value[i] * g;
    }
}

kernel void add_three_inplace(
    device float* dst      [[buffer(0)]],
    device const float* a  [[buffer(1)]],
    device const float* b  [[buffer(2)]],
    constant VecParams& p  [[buffer(3)]],
    uint i                 [[thread_position_in_grid]]
) {
    if (i >= p.len) return;
    dst[i] += a[i] + b[i];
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
        n_rot: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GroupedNormParams {
        n_groups: u32,
        group_len: u32,
        eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HcParams {
        embd: u32,
        hc: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Conv1dParams {
        channels: u32,
        kern: u32,
        dil: u32,
        hist_len: u32,
        apply_silu: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GdnParams {
        num_k_heads: u32,
        num_v_heads: u32,
        head_dim: u32,
        q_offset: u32,
        k_offset: u32,
        v_offset: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaSplitParams {
        n_heads: u32,
        head_dim: u32,
        pos: u32,
        n_rot: u32,
        rope_base: f32,
        eps: f32,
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
        pipe_bf16: ComputePipelineState,
        pipe_q5_1: ComputePipelineState,
        pipe_q8_0: ComputePipelineState,
        pipe_q4_k: ComputePipelineState,
        pipe_q5_k: ComputePipelineState,
        pipe_q6_k: ComputePipelineState,
        pipe_iq4_nl: ComputePipelineState,
        pipe_iq3_s: ComputePipelineState,
        pipe_embed_q8_0: ComputePipelineState,
        pipe_embed_q6_k: ComputePipelineState,
        pipe_gqa_sel: ComputePipelineState,
        pipe_rmsnorm: ComputePipelineState,
        pipe_head_norm_rope: ComputePipelineState,
        pipe_kv_store: ComputePipelineState,
        pipe_gqa: ComputePipelineState,
        pipe_geglu: ComputePipelineState,
        pipe_geglu_sep: ComputePipelineState,
        pipe_swiglu: ComputePipelineState,
        pipe_swiglu_sep: ComputePipelineState,
        pipe_accum: ComputePipelineState,
        pipe_add: ComputePipelineState,
        pipe_add_scale_ptr: ComputePipelineState,
        pipe_zero: ComputePipelineState,
        pipe_softcap: ComputePipelineState,
        pipe_hc_init: ComputePipelineState,
        pipe_rmsnorm_grouped: ComputePipelineState,
        pipe_silu_scale: ComputePipelineState,
        pipe_hc_mix: ComputePipelineState,
        pipe_hc_combine: ComputePipelineState,
        pipe_conv1d: ComputePipelineState,
        pipe_gdn_l2: ComputePipelineState,
        pipe_gdn_prep: ComputePipelineState,
        pipe_gdn_step: ComputePipelineState,
        pipe_gdn_norm_gated: ComputePipelineState,
        pipe_qsa_split: ComputePipelineState,
        pipe_mul_sigmoid: ComputePipelineState,
        pipe_add_sigmoid_scalar: ComputePipelineState,
        pipe_ple_gated: ComputePipelineState,
        pipe_add_three: ComputePipelineState,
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
            let pipe_bf16 = make_pipe("matvec_bf16")?;
            let pipe_q5_1 = make_pipe("matvec_q5_1")?;
            let pipe_q8_0 = make_pipe("matvec_q8_0")?;
            let pipe_q4_k = make_pipe("matvec_q4_k")?;
            let pipe_q5_k = make_pipe("matvec_q5_k")?;
            let pipe_q6_k = make_pipe("matvec_q6_k")?;
            let pipe_iq4_nl = make_pipe("matvec_iq4_nl")?;
            let pipe_iq3_s = make_pipe("matvec_iq3_s")?;
            let pipe_embed_q8_0 = make_pipe("embed_q8_0")?;
            let pipe_embed_q6_k = make_pipe("embed_q6_k")?;
            let pipe_gqa_sel = make_pipe("gqa_attention_f16_sel")?;
            let pipe_rmsnorm = make_pipe("rmsnorm")?;
            let pipe_head_norm_rope = make_pipe("head_norm_rope_neox")?;
            let pipe_kv_store = make_pipe("kv_store_f16")?;
            let pipe_gqa = make_pipe("gqa_attention_f16")?;
            let pipe_geglu = make_pipe("geglu_fused")?;
            let pipe_geglu_sep = make_pipe("geglu_separate")?;
            let pipe_swiglu = make_pipe("swiglu_fused")?;
            let pipe_swiglu_sep = make_pipe("swiglu_separate")?;
            let pipe_accum = make_pipe("weighted_accum")?;
            let pipe_add = make_pipe("add_vec")?;
            let pipe_add_scale_ptr = make_pipe("add_scale_ptr")?;
            let pipe_zero = make_pipe("zero_buf")?;
            let pipe_softcap = make_pipe("softcap_logits")?;
            let pipe_hc_init = make_pipe("hc_init_repeat")?;
            let pipe_rmsnorm_grouped = make_pipe("rmsnorm_grouped")?;
            let pipe_silu_scale = make_pipe("silu_scale_inplace")?;
            let pipe_hc_mix = make_pipe("hc_mix_reduce")?;
            let pipe_hc_combine = make_pipe("hc_combine_add")?;
            let pipe_conv1d = make_pipe("depthwise_conv1d_step")?;
            let pipe_gdn_l2 = make_pipe("gdn_l2_norm_heads")?;
            let pipe_gdn_prep = make_pipe("gdn_beta_gate_prep")?;
            let pipe_gdn_step = make_pipe("gdn_recurrent_step")?;
            let pipe_gdn_norm_gated = make_pipe("gdn_norm_gated_sigmoid")?;
            let pipe_qsa_split = make_pipe("qsa_split_q_gate_norm_rope")?;
            let pipe_mul_sigmoid = make_pipe("mul_sigmoid_gate")?;
            let pipe_add_sigmoid_scalar = make_pipe("add_sigmoid_scalar_mul")?;
            let pipe_ple_gated = make_pipe("ple_compute_gated")?;
            let pipe_add_three = make_pipe("add_three_inplace")?;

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
                pipe_bf16,
                pipe_q5_1,
                pipe_q8_0,
                pipe_q4_k,
                pipe_q5_k,
                pipe_q6_k,
                pipe_iq4_nl,
                pipe_iq3_s,
                pipe_embed_q8_0,
                pipe_embed_q6_k,
                pipe_gqa_sel,
                pipe_rmsnorm,
                pipe_head_norm_rope,
                pipe_kv_store,
                pipe_gqa,
                pipe_geglu,
                pipe_geglu_sep,
                pipe_swiglu,
                pipe_swiglu_sep,
                pipe_accum,
                pipe_add,
                pipe_add_scale_ptr,
                pipe_zero,
                pipe_softcap,
                pipe_hc_init,
                pipe_rmsnorm_grouped,
                pipe_silu_scale,
                pipe_hc_mix,
                pipe_hc_combine,
                pipe_conv1d,
                pipe_gdn_l2,
                pipe_gdn_prep,
                pipe_gdn_step,
                pipe_gdn_norm_gated,
                pipe_qsa_split,
                pipe_mul_sigmoid,
                pipe_add_sigmoid_scalar,
                pipe_ple_gated,
                pipe_add_three,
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
                GgmlType::BF16 => &self.pipe_bf16,
                GgmlType::Q5_1 => &self.pipe_q5_1,
                GgmlType::Q8_0 => &self.pipe_q8_0,
                GgmlType::Q4K => &self.pipe_q4_k,
                GgmlType::Q5K => &self.pipe_q5_k,
                GgmlType::Q6K => &self.pipe_q6_k,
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

        /// Token embedding row for a Q8_0 or Q6_K table.
        pub fn encode_embed(
            &self,
            enc: &ComputeCommandEncoderRef,
            ty: GgmlType,
            embd_buf: &Buffer,
            out_buf: &Buffer,
            tok_id: u32,
            cols: u32,
            scale: f32,
        ) -> Result<()> {
            let pipe = match ty {
                GgmlType::Q8_0 => &self.pipe_embed_q8_0,
                GgmlType::Q6K => &self.pipe_embed_q6_k,
                other => bail!("Metal embedding belum mendukung tipe {other:?}"),
            };
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(embd_buf), 0);
            enc.set_buffer(1, Some(out_buf), 0);
            let p = EmbedParams { tok_id, cols, scale };
            enc.set_bytes(
                2,
                std::mem::size_of::<EmbedParams>() as u64,
                &p as *const EmbedParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((cols as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
            Ok(())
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
            self.encode_head_norm_rope_partial(
                enc,
                vec_buf,
                w_buf,
                freq_factors,
                n_heads,
                head_dim,
                pos,
                rope_base,
                eps,
                apply_rope,
                0,
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_head_norm_rope_partial(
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
            n_rot: u32,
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
                n_rot,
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

        /// Attention over the cache cells `sel[..n_sel]` (QSA lightning-indexer selection).
        #[allow(clippy::too_many_arguments)]
        pub fn encode_gqa_attention_f16_sel(
            &self,
            enc: &ComputeCommandEncoderRef,
            q_buf: &Buffer,
            k_cache: &Buffer,
            v_cache: &Buffer,
            out_buf: &Buffer,
            sel_buf: &Buffer,
            n_heads: u32,
            n_head_kv: u32,
            head_dim: u32,
            max_seq: u32,
            n_sel: u32,
            scale: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gqa_sel);
            enc.set_buffer(0, Some(q_buf), 0);
            enc.set_buffer(1, Some(k_cache), 0);
            enc.set_buffer(2, Some(v_cache), 0);
            enc.set_buffer(3, Some(out_buf), 0);
            let p = GqaParams {
                n_heads,
                n_head_kv,
                head_dim,
                max_seq,
                start_pos: 0,
                seq_len: n_sel,
                is_ring: 0,
                ring_size: max_seq,
                scale,
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<GqaParams>() as u64,
                &p as *const GqaParams as *const c_void,
            );
            enc.set_buffer(5, Some(sel_buf), 0);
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

        pub fn encode_swiglu_fused(
            &self,
            enc: &ComputeCommandEncoderRef,
            gate_up_buf: &Buffer,
            out_buf: &Buffer,
            half_len: u32,
            clamp_limit: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_swiglu);
            enc.set_buffer(0, Some(gate_up_buf), 0);
            enc.set_buffer(1, Some(out_buf), 0);
            let p = VecParams {
                len: half_len,
                scalar: clamp_limit,
            };
            enc.set_bytes(
                2,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((half_len as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_swiglu_separate(
            &self,
            enc: &ComputeCommandEncoderRef,
            gate_buf: &Buffer,
            up_buf: &Buffer,
            out_buf: &Buffer,
            len: u32,
            clamp_limit: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_swiglu_sep);
            enc.set_buffer(0, Some(gate_buf), 0);
            enc.set_buffer(1, Some(up_buf), 0);
            enc.set_buffer(2, Some(out_buf), 0);
            let p = VecParams {
                len,
                scalar: clamp_limit,
            };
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

        #[allow(clippy::too_many_arguments)]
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

        pub fn encode_hc_init(
            &self,
            enc: &ComputeCommandEncoderRef,
            src: &Buffer,
            dst: &Buffer,
            embd: u32,
            hc: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_hc_init);
            enc.set_buffer(0, Some(src), 0);
            enc.set_buffer(1, Some(dst), 0);
            let p = HcParams { embd, hc };
            enc.set_bytes(
                2,
                std::mem::size_of::<HcParams>() as u64,
                &p as *const HcParams as *const c_void,
            );
            let total = (embd * hc) as u64;
            enc.dispatch_thread_groups(MTLSize::new(total.div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_rmsnorm_grouped(
            &self,
            enc: &ComputeCommandEncoderRef,
            x: &Buffer,
            w: &Buffer,
            w_offset: u64,
            y: &Buffer,
            n_groups: u32,
            group_len: u32,
            eps: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_rmsnorm_grouped);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(w), w_offset);
            enc.set_buffer(2, Some(y), 0);
            let p = GroupedNormParams {
                n_groups,
                group_len,
                eps,
            };
            enc.set_bytes(
                3,
                std::mem::size_of::<GroupedNormParams>() as u64,
                &p as *const GroupedNormParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_groups as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        pub fn encode_silu_scale_inplace(
            &self,
            enc: &ComputeCommandEncoderRef,
            buf: &Buffer,
            len: u32,
            scalar: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_silu_scale);
            enc.set_buffer(0, Some(buf), 0);
            let p = VecParams { len, scalar };
            enc.set_bytes(
                1,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((len as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        pub fn encode_hc_mix(
            &self,
            enc: &ComputeCommandEncoderRef,
            xn: &Buffer,
            gate: &Buffer,
            out: &Buffer,
            embd: u32,
            hc: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_hc_mix);
            enc.set_buffer(0, Some(xn), 0);
            enc.set_buffer(1, Some(gate), 0);
            enc.set_buffer(2, Some(out), 0);
            let p = HcParams { embd, hc };
            enc.set_bytes(
                3,
                std::mem::size_of::<HcParams>() as u64,
                &p as *const HcParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((embd as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        pub fn encode_hc_combine(
            &self,
            enc: &ComputeCommandEncoderRef,
            res_hc: &Buffer,
            blk_out: &Buffer,
            inject: &Buffer,
            embd: u32,
            hc: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_hc_combine);
            enc.set_buffer(0, Some(res_hc), 0);
            enc.set_buffer(1, Some(blk_out), 0);
            enc.set_buffer(2, Some(inject), 0);
            let p = HcParams { embd, hc };
            enc.set_bytes(
                3,
                std::mem::size_of::<HcParams>() as u64,
                &p as *const HcParams as *const c_void,
            );
            let total = (embd * hc) as u64;
            enc.dispatch_thread_groups(MTLSize::new(total.div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_depthwise_conv1d_step(
            &self,
            enc: &ComputeCommandEncoderRef,
            x: &Buffer,
            state: &Buffer,
            w: &Buffer,
            w_offset: u64,
            out: &Buffer,
            channels: u32,
            kern: u32,
            dil: u32,
            hist_len: u32,
            apply_silu: bool,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_conv1d);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(state), 0);
            enc.set_buffer(2, Some(w), w_offset);
            enc.set_buffer(3, Some(out), 0);
            let p = Conv1dParams {
                channels,
                kern,
                dil,
                hist_len,
                apply_silu: u32::from(apply_silu),
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<Conv1dParams>() as u64,
                &p as *const Conv1dParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new((channels as u64).div_ceil(64), 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }

        pub fn encode_gdn_l2_norm(
            &self,
            enc: &ComputeCommandEncoderRef,
            buf: &Buffer,
            byte_offset: u64,
            n_heads: u32,
            head_dim: u32,
            eps: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gdn_l2);
            enc.set_buffer(0, Some(buf), byte_offset);
            let p = GroupedNormParams {
                n_groups: n_heads,
                group_len: head_dim,
                eps,
            };
            enc.set_bytes(
                1,
                std::mem::size_of::<GroupedNormParams>() as u64,
                &p as *const GroupedNormParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_heads as u64, 1, 1), MTLSize::new(128, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_beta_gate_prep(
            &self,
            enc: &ComputeCommandEncoderRef,
            beta: &Buffer,
            alpha: &Buffer,
            ssm_dt: &Buffer,
            ssm_dt_off: u64,
            ssm_a: &Buffer,
            ssm_a_off: u64,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gdn_prep);
            enc.set_buffer(0, Some(beta), 0);
            enc.set_buffer(1, Some(alpha), 0);
            enc.set_buffer(2, Some(ssm_dt), ssm_dt_off);
            enc.set_buffer(3, Some(ssm_a), ssm_a_off);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                4,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((len as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_recurrent_step(
            &self,
            enc: &ComputeCommandEncoderRef,
            qkv: &Buffer,
            beta: &Buffer,
            gate: &Buffer,
            state: &Buffer,
            out: &Buffer,
            num_k_heads: u32,
            num_v_heads: u32,
            head_dim: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gdn_step);
            enc.set_buffer(0, Some(qkv), 0);
            enc.set_buffer(1, Some(beta), 0);
            enc.set_buffer(2, Some(gate), 0);
            enc.set_buffer(3, Some(state), 0);
            enc.set_buffer(4, Some(out), 0);
            let k_total = num_k_heads * head_dim;
            let p = GdnParams {
                num_k_heads,
                num_v_heads,
                head_dim,
                q_offset: 0,
                k_offset: k_total,
                v_offset: k_total * 2,
            };
            enc.set_bytes(
                5,
                std::mem::size_of::<GdnParams>() as u64,
                &p as *const GdnParams as *const c_void,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(head_dim as u64, num_v_heads as u64, 1),
                MTLSize::new(32, 1, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_gdn_norm_gated_sigmoid(
            &self,
            enc: &ComputeCommandEncoderRef,
            x: &Buffer,
            w: &Buffer,
            w_offset: u64,
            z: &Buffer,
            y: &Buffer,
            n_heads: u32,
            head_dim: u32,
            eps: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_gdn_norm_gated);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(w), w_offset);
            enc.set_buffer(2, Some(z), 0);
            enc.set_buffer(3, Some(y), 0);
            let p = GroupedNormParams {
                n_groups: n_heads,
                group_len: head_dim,
                eps,
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<GroupedNormParams>() as u64,
                &p as *const GroupedNormParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_heads as u64, 1, 1), MTLSize::new(128, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_qsa_split_q_gate_norm_rope(
            &self,
            enc: &ComputeCommandEncoderRef,
            q_full: &Buffer,
            q_norm: &Buffer,
            q_norm_off: u64,
            q_out: &Buffer,
            gate_out: &Buffer,
            n_heads: u32,
            head_dim: u32,
            pos: u32,
            n_rot: u32,
            rope_base: f32,
            eps: f32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_qsa_split);
            enc.set_buffer(0, Some(q_full), 0);
            enc.set_buffer(1, Some(q_norm), q_norm_off);
            enc.set_buffer(2, Some(q_out), 0);
            enc.set_buffer(3, Some(gate_out), 0);
            let p = QsaSplitParams {
                n_heads,
                head_dim,
                pos,
                n_rot,
                rope_base,
                eps,
            };
            enc.set_bytes(
                4,
                std::mem::size_of::<QsaSplitParams>() as u64,
                &p as *const QsaSplitParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(n_heads as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        pub fn encode_mul_sigmoid_gate(
            &self,
            enc: &ComputeCommandEncoderRef,
            x: &Buffer,
            gate: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_mul_sigmoid);
            enc.set_buffer(0, Some(x), 0);
            enc.set_buffer(1, Some(gate), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                2,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((len as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        pub fn encode_add_sigmoid_scalar_mul(
            &self,
            enc: &ComputeCommandEncoderRef,
            acc: &Buffer,
            x: &Buffer,
            gate_ptr: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_add_sigmoid_scalar);
            enc.set_buffer(0, Some(acc), 0);
            enc.set_buffer(1, Some(x), 0);
            enc.set_buffer(2, Some(gate_ptr), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                3,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((len as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_ple_gated(
            &self,
            enc: &ComputeCommandEncoderRef,
            key_n: &Buffer,
            query_n: &Buffer,
            value: &Buffer,
            gated: &Buffer,
            embd: u32,
            hc: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_ple_gated);
            enc.set_buffer(0, Some(key_n), 0);
            enc.set_buffer(1, Some(query_n), 0);
            enc.set_buffer(2, Some(value), 0);
            enc.set_buffer(3, Some(gated), 0);
            let p = HcParams { embd, hc };
            enc.set_bytes(
                4,
                std::mem::size_of::<HcParams>() as u64,
                &p as *const HcParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new(hc as u64, 1, 1), MTLSize::new(256, 1, 1));
        }

        pub fn encode_add_three_inplace(
            &self,
            enc: &ComputeCommandEncoderRef,
            dst: &Buffer,
            a: &Buffer,
            b: &Buffer,
            len: u32,
        ) {
            enc.set_compute_pipeline_state(&self.pipe_add_three);
            enc.set_buffer(0, Some(dst), 0);
            enc.set_buffer(1, Some(a), 0);
            enc.set_buffer(2, Some(b), 0);
            let p = VecParams { len, scalar: 1.0 };
            enc.set_bytes(
                3,
                std::mem::size_of::<VecParams>() as u64,
                &p as *const VecParams as *const c_void,
            );
            enc.dispatch_thread_groups(MTLSize::new((len as u64).div_ceil(64), 1, 1), MTLSize::new(64, 1, 1));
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
            self.encode_moe_experts_with_act(enc, moe_in_buf, experts, moe_out_buf, embd, false, 0.0)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encode_moe_experts_with_act(
            &self,
            enc: &ComputeCommandEncoderRef,
            moe_in_buf: &Buffer,
            experts: &[(usize, SlotTensorOffsets, f32)],
            moe_out_buf: &Buffer,
            embd: u32,
            use_swiglu: bool,
            clamp_limit: f32,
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
                        if use_swiglu {
                            self.encode_swiglu_fused(
                                enc,
                                &self.gate_up_buf,
                                &self.hidden_buf,
                                half_ff,
                                clamp_limit,
                            );
                        } else {
                            self.encode_geglu_fused(enc, &self.gate_up_buf, &self.hidden_buf, half_ff);
                        }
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
                    SlotTensorOffsets::SplitGateUp {
                        gate_offset,
                        gate,
                        up_offset,
                        up,
                        down_offset,
                        down,
                    } => {
                        let ff = gate.rows;
                        self.encode_matvec(
                            enc,
                            slot_buf,
                            gate_offset as u64,
                            gate.ggml_type,
                            gate.rows,
                            gate.cols,
                            moe_in_buf,
                            &self.gate_up_buf,
                        )?;
                        // Store `up` in `hidden_buf` temporarily? No, use second half of `gate_up_buf`!
                        // `gate_up_buf` holds `max_ff * 2` f32s; encode_matvec writes at offset 0 of y_buf,
                        // so we use `expert_out_buf`? No, `expert_out_buf` has size `max_embd` which might be > or < `ff`.
                        // Simplest zero-alloc path: write `gate` to `gate_up_buf`, `up` to `hidden_buf`, then write
                        // SwiGLU/GeGLU in-place into `hidden_buf` (each thread reads gate[i] and up[i] before writing hidden_buf[i])!
                        self.encode_matvec(
                            enc,
                            slot_buf,
                            up_offset as u64,
                            up.ggml_type,
                            up.rows,
                            up.cols,
                            moe_in_buf,
                            &self.hidden_buf,
                        )?;
                        if use_swiglu {
                            self.encode_swiglu_separate(
                                enc,
                                &self.gate_up_buf,
                                &self.hidden_buf,
                                &self.hidden_buf,
                                ff,
                                clamp_limit,
                            );
                        } else {
                            self.encode_geglu_separate(
                                enc,
                                &self.gate_up_buf,
                                &self.hidden_buf,
                                &self.hidden_buf,
                                ff,
                            );
                        }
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

    #[cfg(test)]
    mod metal_quant_tests {
        use super::*;
        use crate::backend::nvme_moe::cache::AlignedBuffer;
        use crate::backend::nvme_moe::quant::matvec_cpu_ref;

        #[test]
        fn metal_matvec_matches_cpu_for_bf16_q5_1_q4k_q5k_q6k() -> Result<()> {
            let rows = 8usize;
            let cols = 512usize;
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.02)
                .collect();

            let mut slot = AlignedBuffer::new_page_aligned(64 * 1024)?;
            let regions = vec![(slot.as_mut_ptr(), slot.len())];
            let dev = MetalMoeDevice::new_with_zero_copy_slots(&regions, cols, cols)?;

            let mut rng = 0x1234_5678_9abc_def1u64;
            let mut next_u8 = || -> u8 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng & 0xff) as u8
            };

            for ggml_type in [
                GgmlType::BF16,
                GgmlType::Q5_1,
                GgmlType::Q4K,
                GgmlType::Q5K,
                GgmlType::Q6K,
            ] {
                let byte_len = ggml_type.byte_size_for_shape(&[cols as u64, rows as u64])? as usize;
                let dst = &mut slot.as_mut_slice()[..byte_len];
                // Fill with well-behaved finite f16 scales/mins & random payload bytes
                for b in dst.iter_mut() {
                    *b = next_u8();
                }
                let f16_one = half::f16::from_f32(0.125).to_le_bytes();
                let f16_min = half::f16::from_f32(0.05).to_le_bytes();
                match ggml_type {
                    GgmlType::BF16 => {
                        for chunk in dst.chunks_exact_mut(2) {
                            let v = (((next_u8() as f32) - 128.0) * 0.01).to_bits();
                            let bf = (v >> 16) as u16;
                            chunk.copy_from_slice(&bf.to_le_bytes());
                        }
                    }
                    GgmlType::Q5_1 => {
                        for blk in dst.chunks_exact_mut(24) {
                            blk[0..2].copy_from_slice(&f16_one);
                            blk[2..4].copy_from_slice(&f16_min);
                        }
                    }
                    GgmlType::Q4K => {
                        for blk in dst.chunks_exact_mut(144) {
                            blk[0..2].copy_from_slice(&f16_one);
                            blk[2..4].copy_from_slice(&f16_min);
                        }
                    }
                    GgmlType::Q5K => {
                        for blk in dst.chunks_exact_mut(176) {
                            blk[0..2].copy_from_slice(&f16_one);
                            blk[2..4].copy_from_slice(&f16_min);
                        }
                    }
                    GgmlType::Q6K => {
                        for blk in dst.chunks_exact_mut(210) {
                            blk[208..210].copy_from_slice(&f16_one);
                        }
                    }
                    _ => {}
                }

                let mut cpu_out = vec![0.0f32; rows];
                let mut gpu_out = vec![0.0f32; rows];
                matvec_cpu_ref(&slot.as_slice()[..byte_len], ggml_type, rows, cols, &x, &mut cpu_out)?;
                dev.matvec_from_slot(0, 0, ggml_type, rows, cols, &x, &mut gpu_out)?;

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut max_err = 0.0f32;
                for i in 0..rows {
                    dot += (cpu_out[i] as f64) * (gpu_out[i] as f64);
                    na += (cpu_out[i] as f64).powi(2);
                    nb += (gpu_out[i] as f64).powi(2);
                    max_err = max_err.max((cpu_out[i] - gpu_out[i]).abs());
                }
                let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
                let max_mag = cpu_out.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                let rel_err = max_err / max_mag;
                assert!(
                    cos > 0.999999 && rel_err < 1e-5,
                    "{ggml_type:?} mismatch: cos={cos:.7} rel_err={rel_err:.2e} max_err={max_err:.2e}"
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
