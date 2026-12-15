// NVMe-MoE CUDA kernels (compiled at runtime via NVRTC).
// Port of the Metal expert kernels in metal.rs. One warp computes one output row;
// a block holds 4 warps (rows blockIdx.x*4 .. +3). Quantized layouts follow ggml exactly.

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef signed char i8;

__device__ __forceinline__ float h2f(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ ushort ld_u16(const uchar* p) {
    return (ushort)p[0] | ((ushort)p[1] << 8);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

#define MV_ARGS const uchar* __restrict__ w_raw, const float* __restrict__ x, float* __restrict__ y, \
                uint rows, uint cols, ulong off
#define MV_ROW() \
    uint row = blockIdx.x * 4 + (threadIdx.x >> 5); \
    uint lane = threadIdx.x & 31; \
    if (row >= rows) return;
#define MV_FINISH() \
    acc = warp_sum(acc); \
    if (lane == 0) y[row] = acc;

__device__ __forceinline__ void matvec_f32_body(MV_ARGS) {
    MV_ROW()
    const float* w = (const float*)(w_raw + off) + (ulong)row * cols;
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32) acc += w[c] * x[c];
    MV_FINISH()
}

__device__ __forceinline__ void matvec_f16_body(MV_ARGS) {
    MV_ROW()
    const uchar* w = w_raw + off + (ulong)row * cols * 2;
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32) acc += h2f(ld_u16(w + (ulong)c * 2)) * x[c];
    MV_FINISH()
}

__device__ __forceinline__ void matvec_bf16_body(MV_ARGS) {
    MV_ROW()
    const uchar* w = w_raw + off + (ulong)row * cols * 2;
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32) {
        float wf = __uint_as_float(((uint)ld_u16(w + (ulong)c * 2)) << 16);
        acc += wf * x[c];
    }
    MV_FINISH()
}

// Q6_K block (256 weights, 210 B): ql[128] qh[64] scales[16] (i8) d (f16).
// One warp per row; the 32 lanes share each block (lane = l within a 128-wide half), so every
// load is coalesced and all lanes work even when a row has only a few blocks.
__device__ __forceinline__ void matvec_q6_k_scalar_body(MV_ARGS) {
    MV_ROW()
    uint nb = cols / 256;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 210;
    const uint l = lane, is = l >> 4;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint b = 0; b < nb; b++) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const float d = h2f(ld_u16(blk + 208));
        const float* xb = x + b * 256;
        float s = 0.0f;
        #pragma unroll
        for (uint n = 0; n < 2; n++) {
            const uchar* ql = blk + n * 64;
            const uchar qhv = blk[128 + n * 32 + l];
            const i8* sc = (const i8*)(blk + 192 + n * 8);
            const uchar a0 = ql[l], a1 = ql[l + 32];
            const int q1 = (int)((a0 & 0x0fu) | ((qhv & 3u) << 4)) - 32;
            const int q2 = (int)((a1 & 0x0fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((a0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((a1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            const float* xn = xb + n * 128 + l;
            s += (float)sc[is] * (float)q1 * xn[0];
            s += (float)sc[is + 2] * (float)q2 * xn[32];
            s += (float)sc[is + 4] * (float)q3 * xn[64];
            s += (float)sc[is + 6] * (float)q4 * xn[96];
        }
        acc += d * s;
    }
    MV_FINISH()
}

// Vectorised Q6_K (v1): each lane takes 2 consecutive weights per (half, quarter) of one block, so
// ql/qh are read as u16 and x as float2. Needs a 2-byte aligned row base and an 8-byte aligned x;
// else the scalar kernel. Used by matvec_q6_k_body when x is not 16-byte aligned.
__device__ __forceinline__ void matvec_q6_k_v1_body(MV_ARGS) {
    if ((((ulong)x) & 7u) != 0 || (((ulong)(w_raw + off)) & 1u) != 0) {
        matvec_q6_k_scalar_body(w_raw, x, y, rows, cols, off);
        return;
    }
    MV_ROW()
    const uint nb = cols / 256;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 210;
    const uint n = lane >> 4, l0 = (lane & 15) * 2;
    float acc = 0.0f;
    for (uint b = 0; b < nb; b++) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const float d = h2f(*(const ushort*)(blk + 208));
        const uint lo = *(const ushort*)(blk + n * 64 + l0);
        const uint hi = *(const ushort*)(blk + n * 64 + 32 + l0);
        const uint qh = *(const ushort*)(blk + 128 + n * 32 + l0);
        const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
        const float* xn = x + b * 256 + n * 128 + l0;
        const float2 x0 = *(const float2*)(xn), x1 = *(const float2*)(xn + 32);
        const float2 x2 = *(const float2*)(xn + 64), x3 = *(const float2*)(xn + 96);
        float s1, s2, s3, s4;
        {
            const uint a0 = lo & 0xffu, a1 = hi & 0xffu, h = qh & 0xffu;
            s1 = (float)((int)((a0 & 0xfu) | ((h & 3u) << 4)) - 32) * x0.x;
            s2 = (float)((int)((a1 & 0xfu) | (((h >> 2) & 3u) << 4)) - 32) * x1.x;
            s3 = (float)((int)((a0 >> 4) | (((h >> 4) & 3u) << 4)) - 32) * x2.x;
            s4 = (float)((int)((a1 >> 4) | (((h >> 6) & 3u) << 4)) - 32) * x3.x;
        }
        {
            const uint a0 = lo >> 8, a1 = hi >> 8, h = qh >> 8;
            s1 += (float)((int)((a0 & 0xfu) | ((h & 3u) << 4)) - 32) * x0.y;
            s2 += (float)((int)((a1 & 0xfu) | (((h >> 2) & 3u) << 4)) - 32) * x1.y;
            s3 += (float)((int)((a0 >> 4) | (((h >> 4) & 3u) << 4)) - 32) * x2.y;
            s4 += (float)((int)((a1 >> 4) | (((h >> 6) & 3u) << 4)) - 32) * x3.y;
        }
        acc += d * ((float)sc[0] * s1 + (float)sc[2] * s2 + (float)sc[4] * s3 + (float)sc[6] * s4);
    }
    MV_FINISH()
}

// Q6_K (v3), one warp per row: each half-warp takes one block per step (two blocks per warp step),
// each lane 16 weights of it: ql/qh as u32 (two u16 loads, blocks are only 2-byte aligned), x as
// float4. Four 6-bit values are assembled at once with bit ops; each becomes a float through
// PRMT into 0x4B0000qq (= 2^23 + q) and one FADD, avoiding int->float conversions (quarter rate on
// Ampere). (q - 32) is exact, so results match the scalar kernel up to summation order.
// Microbench (RTX 3090 / RTX 5080, DRAM-resident weights): routed experts 512x2048 x8
// 16.5 -> 12.8 us / 13.2 -> 9.5 us; ssm_out 2048x4096 16.2 -> 12.7 us / 9.5 -> 9.0 us.
__device__ __forceinline__ uint ld32_a2(const uchar* p) {
    return (uint)*(const ushort*)p | ((uint)*(const ushort*)(p + 2) << 16);
}
__device__ __forceinline__ float q6_to_f(uint q4, uint i) {
    return __int_as_float(__byte_perm(q4, 0x4B000000u, i | 0x7540u)) - 8388640.0f;
}
// Per-lane partial dot of one Q6_K row with x (v3 layout); warp_sum gives the row's result.
template <int UNR>
__device__ __forceinline__ float q6k_dot_v3(const uchar* __restrict__ row_ptr, const float* __restrict__ x,
                                            uint nb, uint lane) {
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    float acc = 0.0f;
    #pragma unroll UNR
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const uint lo = ld32_a2(blk + n * 64 + l0);
        const uint hi = ld32_a2(blk + n * 64 + 32 + l0);
        const uint qh = ld32_a2(blk + 128 + n * 32 + l0);
        const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
        const float d = h2f(*(const ushort*)(blk + 208));
        const float* xn = x + b * 256 + n * 128 + l0;
        const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
        const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
        const uint q1 = (lo & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u);
        const uint q2 = (hi & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u);
        const uint q3 = ((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        const uint q4 = ((hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float s1 = q6_to_f(q1, 0) * x0.x, s2 = q6_to_f(q2, 0) * x1.x;
        float s3 = q6_to_f(q3, 0) * x2.x, s4 = q6_to_f(q4, 0) * x3.x;
        s1 += q6_to_f(q1, 1) * x0.y; s2 += q6_to_f(q2, 1) * x1.y; s3 += q6_to_f(q3, 1) * x2.y; s4 += q6_to_f(q4, 1) * x3.y;
        s1 += q6_to_f(q1, 2) * x0.z; s2 += q6_to_f(q2, 2) * x1.z; s3 += q6_to_f(q3, 2) * x2.z; s4 += q6_to_f(q4, 2) * x3.z;
        s1 += q6_to_f(q1, 3) * x0.w; s2 += q6_to_f(q2, 3) * x1.w; s3 += q6_to_f(q3, 3) * x2.w; s4 += q6_to_f(q4, 3) * x3.w;
        acc += d * ((float)sc[0] * s1 + (float)sc[2] * s2 + (float)sc[4] * s3 + (float)sc[6] * s4);
    }
    return acc;
}
__device__ __forceinline__ float q6k_dot_v3_auto(const uchar* row_ptr, const float* x, uint nb, uint lane) {
    return nb >= 8 ? q6k_dot_v3<4>(row_ptr, x, nb, lane) : q6k_dot_v3<2>(row_ptr, x, nb, lane);
}

// Q6_K matvec, one warp per row (4 rows per 128-thread block). v3 needs a 16-byte aligned x and a
// 2-byte aligned row base; otherwise v1 (8-byte aligned x) or the scalar kernel.
__device__ __forceinline__ void matvec_q6_k_body(MV_ARGS) {
    if ((((ulong)(w_raw + off)) & 1u) == 0 && (((ulong)x) & 15u) == 0) {
        MV_ROW()
        const uint nb = cols / 256;
        float acc = q6k_dot_v3_auto(w_raw + off + (ulong)row * nb * 210, x, nb, lane);
        MV_FINISH()
        return;
    }
    matvec_q6_k_v1_body(w_raw, x, y, rows, cols, off);
}

// Q6_K, one row per 128-thread block: the row's 128-wide halves are spread over the 4 warps
// (better latency hiding for matrices with few rows or short rows).
__device__ __forceinline__ void matvec_q6_k_split_body(MV_ARGS) {
    __shared__ float s_part[4];
    const uint row = blockIdx.x;
    if (row >= rows) return;
    const uint warp = threadIdx.x >> 5, l = threadIdx.x & 31, is = l >> 4;
    const uint nb = cols / 256;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 210;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint u = warp; u < 2 * nb; u += 4) {
        const uint b = u >> 1, n = u & 1;
        const uchar* blk = row_ptr + (ulong)b * 210;
        const float d = h2f(ld_u16(blk + 208));
        const uchar* ql = blk + n * 64;
        const uchar qhv = blk[128 + n * 32 + l];
        const i8* sc = (const i8*)(blk + 192 + n * 8);
        const uchar a0 = ql[l], a1 = ql[l + 32];
        const int q1 = (int)((a0 & 0x0fu) | ((qhv & 3u) << 4)) - 32;
        const int q2 = (int)((a1 & 0x0fu) | (((qhv >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((a0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((a1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
        const float* xn = x + b * 256 + n * 128 + l;
        float sacc = (float)sc[is] * (float)q1 * xn[0];
        sacc += (float)sc[is + 2] * (float)q2 * xn[32];
        sacc += (float)sc[is + 4] * (float)q3 * xn[64];
        sacc += (float)sc[is + 6] * (float)q4 * xn[96];
        acc += d * sacc;
    }
    acc = warp_sum(acc);
    if (l == 0) s_part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = s_part[0] + s_part[1] + s_part[2] + s_part[3];
}

// signed byte i of `w ^ 0x80808080` (= q + 128 as u8) -> float(q), via PRMT into 2^23 + q + 128
__device__ __forceinline__ float q8_to_f(uint w, uint i) {
    return __int_as_float(__byte_perm(w, 0x4B000000u, i | 0x7540u)) - 8388736.0f;
}

// Q8_0, one warp per row: 4 lanes per block (8 weights each, read as u16 pairs: blocks are only
// 2-byte aligned), 8 blocks per warp step, x as float4. Needs a 16-byte aligned x.
__device__ __forceinline__ void matvec_q8_0_scalar_body(MV_ARGS);
__device__ __forceinline__ void matvec_q8_0_body(MV_ARGS) {
    if ((((ulong)x) & 15u) != 0 || (((ulong)(w_raw + off)) & 1u) != 0) {
        matvec_q8_0_scalar_body(w_raw, x, y, rows, cols, off);
        return;
    }
    MV_ROW()
    const uint nb = cols / 32, part = lane & 3;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 34;
    float acc = 0.0f;
    #pragma unroll 2
    for (uint b = lane >> 2; b < nb; b += 8) {
        const uchar* blk = row_ptr + (ulong)b * 34;
        const float d = h2f(*(const ushort*)blk);
        const uint w0 = ld32_a2(blk + 2 + part * 8) ^ 0x80808080u;
        const uint w1 = ld32_a2(blk + 6 + part * 8) ^ 0x80808080u;
        const float* xb = x + b * 32 + part * 8;
        const float4 xa = *(const float4*)xb, xc = *(const float4*)(xb + 4);
        float s = q8_to_f(w0, 0) * xa.x;
        s += q8_to_f(w0, 1) * xa.y; s += q8_to_f(w0, 2) * xa.z; s += q8_to_f(w0, 3) * xa.w;
        s += q8_to_f(w1, 0) * xc.x; s += q8_to_f(w1, 1) * xc.y; s += q8_to_f(w1, 2) * xc.z; s += q8_to_f(w1, 3) * xc.w;
        acc += d * s;
    }
    MV_FINISH()
}

__device__ __forceinline__ void matvec_q8_0_scalar_body(MV_ARGS) {
    MV_ROW()
    uint nb = cols / 32;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 34;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        const uchar* blk = row_ptr + (ulong)b * 34;
        float d = h2f(ld_u16(blk));
        const i8* qs = (const i8*)(blk + 2);
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint j = 0; j < 32; j++) s += (float)qs[j] * xb[j];
        acc += d * s;
    }
    MV_FINISH()
}

__device__ __forceinline__ float safe_tanh(float v) { return tanhf(fminf(fmaxf(v, -15.0f), 15.0f)); }
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + safe_tanh(0.79788456f * (g + 0.044715f * g * g * g)));
}
__device__ __forceinline__ float silu_clamped(float g) {
    return g / (1.0f + expf(-fminf(fmaxf(g, -40.0f), 40.0f)));
}

extern "C" __global__ void geglu_fused(const float* gate_up, float* out, uint half_len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half_len) return;
    out[i] = gelu_tanh(gate_up[i]) * gate_up[half_len + i];
}

extern "C" __global__ void geglu_separate(const float* gate, const float* up, float* out, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = gate[i], u = up[i];
    out[i] = gelu_tanh(g) * u;
}

// ---- vectorised dense matvec (F32 / F16 / BF16) ----
// Each thread loads 8 weights (16 B for F16/BF16, 32 B for F32) and 8 inputs per step.
// Needs cols % 8 == 0 and 16-byte aligned rows (the host falls back to the scalar kernels).
//  * _wide: one row per 256-thread block (few rows, long rows: hc down/inject, router, ...).
//  * _tall: one row per warp, 8 rows per 256-thread block (many short rows: hc up, ...).
#define DT_F32 0
#define DT_F16 1
#define DT_BF16 2
template <int DT>
__device__ __forceinline__ void load8(const uchar* row, uint c, float* o) {
    if (DT == DT_F32) {
        float4 a = *(const float4*)(row + (ulong)c * 4);
        float4 b = *(const float4*)(row + (ulong)c * 4 + 16);
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
    } else {
        uint4 v = *(const uint4*)(row + (ulong)c * 2);
        uint wv[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            if (DT == DT_BF16) {
                o[2 * q] = __uint_as_float(wv[q] << 16);
                o[2 * q + 1] = __uint_as_float(wv[q] & 0xffff0000u);
            } else {
                o[2 * q] = h2f((ushort)(wv[q] & 0xffffu));
                o[2 * q + 1] = h2f((ushort)(wv[q] >> 16));
            }
        }
    }
}

template <int DT>
__device__ __forceinline__ float dot8(const uchar* row, const float* x, uint c) {
    float w[8];
    load8<DT>(row, c, w);
    float4 xa = *(const float4*)(x + c);
    float4 xb = *(const float4*)(x + c + 4);
    return w[0] * xa.x + w[1] * xa.y + w[2] * xa.z + w[3] * xa.w
         + w[4] * xb.x + w[5] * xb.y + w[6] * xb.z + w[7] * xb.w;
}

template <int DT, int ES>
__device__ __forceinline__ void matvec_dense_wide(MV_ARGS) {
    __shared__ float s_part[8];
    const uint row = blockIdx.x;
    if (row >= rows) return;
    const uchar* wr = w_raw + off + (ulong)row * cols * ES;
    float acc = 0.0f;
    for (uint c = threadIdx.x * 8; c < cols; c += 256 * 8) acc += dot8<DT>(wr, x, c);
    acc = warp_sum(acc);
    if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) t += s_part[i];
        y[row] = t;
    }
}

template <int DT, int ES>
__device__ __forceinline__ void matvec_dense_tall(MV_ARGS) {
    const uint row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uchar* wr = w_raw + off + (ulong)row * cols * ES;
    float acc = 0.0f;
    for (uint c = lane * 8; c < cols; c += 32 * 8) acc += dot8<DT>(wr, x, c);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

extern "C" __global__ void matvec_f32_wide(MV_ARGS) { matvec_dense_wide<DT_F32, 4>(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_f16_wide(MV_ARGS) { matvec_dense_wide<DT_F16, 2>(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_bf16_wide(MV_ARGS) { matvec_dense_wide<DT_BF16, 2>(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_f32_tall(MV_ARGS) { matvec_dense_tall<DT_F32, 4>(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_f16_tall(MV_ARGS) { matvec_dense_tall<DT_F16, 2>(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_bf16_tall(MV_ARGS) { matvec_dense_tall<DT_BF16, 2>(w_raw, x, y, rows, cols, off); }

// ---- matvec entry points ----
// Single matrix: matvec_<t>(w_raw, x, y, rows, cols, off).
// Routed experts: matvec_<t>_multi runs one matvec per selected expert j = blockIdx.y; the
// expert's weights start at table[table_base + sel[j]] (device address of its cache slot, 0 when
// the expert is not resident: its output rows are then zeroed). x and y advance by
// y_stride floats per expert; x advances by x_stride every x_group experts (a batch of tokens
// with k experts each shares one input per token: x_group = k; per-expert inputs: x_group = 1).
#define MVM_ARGS const ulong* __restrict__ table, uint table_base, const uint* __restrict__ sel, \
                 const float* __restrict__ x, ulong x_stride, float* __restrict__ y, ulong y_stride, \
                 uint rows, uint cols, ulong off, uint x_group
#define MVM_SETUP() \
    const uint j = blockIdx.y; \
    const uchar* w = (const uchar*)table[table_base + sel[j]]; \
    float* yj = y + (ulong)j * y_stride; \
    if (w == 0) { \
        uint r0 = blockIdx.x * 4 + (threadIdx.x >> 5); \
        if (r0 < rows && (threadIdx.x & 31) == 0) yj[r0] = 0.0f; \
        return; \
    }
extern "C" __global__ void matvec_f32(MV_ARGS) { matvec_f32_body(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_f32_multi(MVM_ARGS) {
    MVM_SETUP()
    matvec_f32_body(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off);
}
extern "C" __global__ void matvec_f16(MV_ARGS) { matvec_f16_body(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_f16_multi(MVM_ARGS) {
    MVM_SETUP()
    matvec_f16_body(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off);
}
extern "C" __global__ void matvec_bf16(MV_ARGS) { matvec_bf16_body(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_bf16_multi(MVM_ARGS) {
    MVM_SETUP()
    matvec_bf16_body(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off);
}
extern "C" __global__ void matvec_q6_k(MV_ARGS) { matvec_q6_k_body(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_q6_k_multi(MVM_ARGS) {
    MVM_SETUP()
    matvec_q6_k_body(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off);
}
extern "C" __global__ void matvec_q8_0(MV_ARGS) { matvec_q8_0_body(w_raw, x, y, rows, cols, off); }
extern "C" __global__ void matvec_q8_0_multi(MVM_ARGS) {
    MVM_SETUP()
    matvec_q8_0_body(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off);
}
extern "C" __global__ void matvec_q6_k_split(MV_ARGS) { matvec_q6_k_split_body(w_raw, x, y, rows, cols, off); }
// MoE router on the GPU: softmax over n logits, the k largest (ties -> lower index), weights
// renormalised over the k (same as the host select_topk_softmax). One block of 256 threads,
// n <= 1024, k <= 32.
// router_topk_softmax for n <= 256: lane l keeps logits l, l+32, ... in registers instead of shared
// memory (the shared-memory version is latency-bound: ~5 us on an RTX 3090 for n = 256, k = 8).
// Same picks, tie order and summation order, so the results are bit-identical.
__device__ __forceinline__ void router_topk_softmax_reg(const float* logits, uint n, uint k, uint* out_idx,
                                                        float* out_w) {
    const uint lane = threadIdx.x;
    float v[8], orig[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const uint i = lane + 32 * r;
        orig[r] = i < n ? logits[i] : 0.0f;
        v[r] = orig[r];
    }
    float my_v = 0.0f, mx = 0.0f;
    uint my_i = 0;
    for (uint step = 0; step < k; step++) {
        float bv = -3.0e38f;
        uint bi = 0xffffffffu;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const uint i = lane + 32 * r;
            if (i < n && v[r] > bv) { bv = v[r]; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            uint oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (step == 0) mx = bv;
        if (lane == step) { my_v = bv; my_i = bi; }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            if (lane + 32 * r == bi) v[r] = -3.4e38f;  // taken
        }
    }
    float part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        if (lane + 32 * r < n) part += expf(orig[r] - mx);
    }
    const float sum_all = fmaxf(warp_sum(part), 1e-12f);
    const float p = lane < k ? expf(my_v - mx) / sum_all : 0.0f;
    const float sum_top = fmaxf(warp_sum(p), 6.1035156e-5f);
    if (lane < k) {
        out_idx[lane] = my_i;
        out_w[lane] = p / sum_top;
    }
}

extern "C" __global__ void router_topk_softmax(const float* logits, uint n, uint k, uint* out_idx, float* out_w) {
    if (n <= 256) {
        router_topk_softmax_reg(logits + (ulong)blockIdx.x * n, n, k, out_idx + (ulong)blockIdx.x * k,
                                out_w + (ulong)blockIdx.x * k);
        return;
    }
    // One warp (n <= 1024, k <= 32): no block barriers, k rounds of shuffle argmax.
    __shared__ float s_v[1024];
    __shared__ float s_sel_v[32];
    __shared__ uint s_sel_i[32];
    const uint lane = threadIdx.x;
    // Batch row = blockIdx.x.
    logits += (ulong)blockIdx.x * n; out_idx += (ulong)blockIdx.x * k; out_w += (ulong)blockIdx.x * k;
    for (uint i = lane; i < n; i += 32) s_v[i] = logits[i];
    __syncwarp();
    for (uint step = 0; step < k; step++) {
        float bv = -3.0e38f;
        uint bi = 0xffffffffu;
        for (uint i = lane; i < n; i += 32) {
            float v = s_v[i];
            if (v > bv) { bv = v; bi = i; }  // i increases, so ties keep the lower index
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            uint oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_sel_v[step] = bv;
            s_sel_i[step] = bi;
            if (bi < n) s_v[bi] = -3.4e38f;  // taken
        }
        __syncwarp();
    }
    // softmax denominator over all n (the max is the first pick)
    const float mx = s_sel_v[0];
    float part = 0.0f;
    for (uint i = lane; i < n; i += 32) part += expf(logits[i] - mx);
    const float sum_all = fmaxf(warp_sum(part), 1e-12f);
    const float p = lane < k ? expf(s_sel_v[lane] - mx) / sum_all : 0.0f;
    const float sum_top = fmaxf(warp_sum(p), 6.1035156e-5f);
    if (lane < k) {
        out_idx[lane] = s_sel_i[lane];
        out_w[lane] = p / sum_top;
    }
}

// SwiGLU over k experts with fused [gate ff | up ff] rows per expert -> out[j*ff + i].
extern "C" __global__ void swiglu_fused_multi(const float* gate_up, float* out, uint ff, uint k, float limit) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ff * k) return;
    uint j = idx / ff, i = idx % ff;
    float g = gate_up[(ulong)j * 2 * ff + i], u = gate_up[(ulong)j * 2 * ff + ff + i];
    float s = silu_clamped(g);
    if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
    out[idx] = s * u;
}

// out[i] = sum_j w[j] * down[j*embd + i]
// Batch row = blockIdx.y (down k*embd, w k, out embd).
extern "C" __global__ void moe_combine(const float* down, const float* w, uint k, uint embd, float* out) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    down += (ulong)blockIdx.y * k * embd; w += (ulong)blockIdx.y * k; out += (ulong)blockIdx.y * embd;
    float acc = 0.0f;
    for (uint j = 0; j < k; j++) acc += w[j] * down[(ulong)j * embd + i];
    out[i] = acc;
}

extern "C" __global__ void swiglu_fused(const float* gate_up, float* out, uint len, float limit) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = gate_up[i], u = gate_up[len + i];
    float s = silu_clamped(g);
    if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
    out[i] = s * u;
}

extern "C" __global__ void swiglu_separate(const float* gate, const float* up, float* out, uint len, float limit) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = gate[i], u = up[i];
    float s = silu_clamped(g);
    if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
    out[i] = s * u;
}

extern "C" __global__ void weighted_accum(float* acc, const float* delta, uint len, float scalar) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    acc[i] += scalar * delta[i];
}

extern "C" __global__ void zero_buf(float* buf, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    buf[i] = 0.0f;
}

// ===================== Engine (non-expert) kernels: qwen4exp =====================
// Ports of the Metal kernels in metal.rs. Weights live in resident byte buffers; norm / conv
// weights are F32 and addressed as (w_raw + w_off). Reductions use 256-thread blocks.

__device__ __forceinline__ ushort f2h(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float safe_sigmoid(float v) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(v, -40.0f), 40.0f)));
}

__device__ __forceinline__ float safe_softplus(float v) {
    if (v > 20.0f) return v;
    if (v < -20.0f) return expf(v);
    return logf(1.0f + expf(v));
}

// Block-wide sum over blockDim.x (power of two, <= 256) threads. All threads must call it.
__device__ __forceinline__ float block_sum(float v, float* sdata) {
    sdata[threadIdx.x] = v;
    __syncthreads();
    for (uint stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    float r = sdata[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void embed_q8_0(const uchar* embd_raw, float* out, uint tok_id, uint cols, float scale) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    uint nb = cols / 32;
    ulong row_bytes = (ulong)nb * 34;
    uint b = i / 32, j = i % 32;
    const uchar* blk = embd_raw + (ulong)tok_id * row_bytes + (ulong)b * 34;
    float d = h2f(ld_u16(blk));
    out[i] = d * (float)(i8)blk[2 + j] * scale;
}

// One element per thread of row `tok_id` of a Q6_K matrix (block: ql[128] qh[64] sc[16] d[f16]).
extern "C" __global__ void embed_q6_k(const uchar* embd_raw, float* out, uint tok_id, uint cols, float scale) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    ulong row_bytes = (ulong)(cols / 256) * 210;
    const uchar* blk = embd_raw + (ulong)tok_id * row_bytes + (ulong)(i / 256) * 210;
    uint idx = i % 256;
    uint n = idx / 128, r = idx % 128, q = r / 32, l = r % 32;
    const uchar* ql = blk + n * 64;
    const uchar* qh = blk + 128 + n * 32;
    const i8* sc = (const i8*)(blk + 192 + n * 8);
    float d = h2f(ld_u16(blk + 208));
    uint lo = (q & 1) ? ql[l + 32] : ql[l];
    lo = (q & 2) ? (lo >> 4) : (lo & 0x0fu);
    uint hi = (qh[l] >> (2 * q)) & 3u;
    int v = (int)(lo | (hi << 4)) - 32;
    out[i] = d * (float)sc[(l >> 4) + 2 * q] * (float)v * scale;
}

// Batched embed_q8_0 / embed_q6_k for `gridDim.y` rows: row r reads tok_ids[r] -> out[r * cols ..].
extern "C" __global__ void embed_q8_0_rows(const uchar* embd_raw, float* out, const uint* tok_ids, uint cols, float scale) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    uint tok_id = tok_ids[blockIdx.y];
    uint nb = cols / 32;
    ulong row_bytes = (ulong)nb * 34;
    uint b = i / 32, j = i % 32;
    const uchar* blk = embd_raw + (ulong)tok_id * row_bytes + (ulong)b * 34;
    float d = h2f(ld_u16(blk));
    out[(ulong)blockIdx.y * cols + i] = d * (float)(i8)blk[2 + j] * scale;
}

extern "C" __global__ void embed_q6_k_rows(const uchar* embd_raw, float* out, const uint* tok_ids, uint cols, float scale) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    uint tok_id = tok_ids[blockIdx.y];
    ulong row_bytes = (ulong)(cols / 256) * 210;
    const uchar* blk = embd_raw + (ulong)tok_id * row_bytes + (ulong)(i / 256) * 210;
    uint idx = i % 256;
    uint n = idx / 128, r = idx % 128, q = r / 32, l = r % 32;
    const uchar* ql = blk + n * 64;
    const uchar* qh = blk + 128 + n * 32;
    const i8* sc = (const i8*)(blk + 192 + n * 8);
    float d = h2f(ld_u16(blk + 208));
    uint lo = (q & 1) ? ql[l + 32] : ql[l];
    lo = (q & 2) ? (lo >> 4) : (lo & 0x0fu);
    uint hi = (qh[l] >> (2 * q)) & 3u;
    int v = (int)(lo | (hi << 4)) - 32;
    out[(ulong)blockIdx.y * cols + i] = d * (float)sc[(l >> 4) + 2 * q] * (float)v * scale;
}

// Batch row = blockIdx.y (src embd, dst hc*embd).
extern "C" __global__ void hc_init_repeat(const float* src, float* dst, uint embd, uint hc) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= embd * hc) return;
    src += (ulong)blockIdx.y * embd; dst += (ulong)blockIdx.y * hc * embd;
    dst[idx] = src[idx % embd];
}

// Grouped RMSNorm: n_groups contiguous vectors of group_len, weight [n_groups, group_len].
// One block per group, up to 1024 threads (a multiple of 32): warp-shuffle reduction, so a
// group of 2048 floats costs two loads per thread instead of a 256-thread tree.
// The weight has w_groups groups; group g uses weight group g % w_groups (rows of a batch).
extern "C" __global__ void rmsnorm_grouped(const float* x, const uchar* w_raw, ulong w_off, float* y,
                                           uint n_groups, uint group_len, float eps, uint w_groups) {
    __shared__ float swarp[32];
    uint g = blockIdx.x;
    if (g >= n_groups) return;
    const float* w = (const float*)(w_raw + w_off);
    ulong base = (ulong)g * group_len;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x) { float v = x[base + i]; ss += v * v; }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? swarp[threadIdx.x] : 0.0f;
    if (wid == 0) { tot = warp_sum(tot); if (threadIdx.x == 0) swarp[0] = tot; }
    __syncthreads();
    float inv_rms = rsqrtf(swarp[0] / (float)group_len + eps);
    const float* wg = w + (ulong)(g % w_groups) * group_len;
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x) y[base + i] = x[base + i] * inv_rms * wg[i];
}

extern "C" __global__ void silu_scale_inplace(float* buf, uint len, float scalar) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float v = buf[i] * scalar;
    buf[i] = v * safe_sigmoid(v);
}

// Batch row = blockIdx.y (contiguous rows: xn/gate hc*embd, out embd).
extern "C" __global__ void hc_mix_reduce(const float* xn, const float* gate, float* out, uint embd, uint hc) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    xn += (ulong)blockIdx.y * hc * embd; gate += (ulong)blockIdx.y * hc * embd; out += (ulong)blockIdx.y * embd;
    float acc = 0.0f;
    for (uint c = 0; c < hc; c++) {
        ulong idx = (ulong)c * embd + i;
        acc += xn[idx] * safe_sigmoid(gate[idx]);
    }
    out[i] = acc / (float)hc;
}

// Batch row = blockIdx.y (res hc*embd, blk embd, inject hc).
extern "C" __global__ void hc_combine_add(float* res_hc, const float* blk, const float* inject, uint embd, uint hc) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= embd * hc) return;
    res_hc += (ulong)blockIdx.y * hc * embd; blk += (ulong)blockIdx.y * embd; inject += (ulong)blockIdx.y * hc;
    uint c = idx / embd, i = idx % embd;
    float w = 2.0f * safe_sigmoid(inject[c] / (float)hc);
    res_hc[idx] += blk[i] * w;
}

// Causal depthwise conv1d (dilation >= 1) + optional SiLU + history shift from `state` into
// `state_out` (the same buffer for an in-place step: each thread owns one channel's history).
// state: [channels, hist_len], weight: [channels, kern] F32.
extern "C" __global__ void depthwise_conv1d_step(const float* x, const float* state, float* state_out,
                                                 const uchar* w_raw, ulong w_off,
                                                 float* out, uint channels, uint kern, uint dil, uint hist_len,
                                                 uint apply_silu) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* st = state + (ulong)c * hist_len;
    float* so = state_out + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + w_off) + (ulong)c * kern;
    float x_cur = x[c];
    float sum = 0.0f;
    for (uint k = 0; k < kern; k++) {
        uint back = (kern - 1 - k) * dil;
        float val = (back == 0) ? x_cur : st[hist_len - back];
        sum += wc[k] * val;
    }
    for (uint j = 0; j + 1 < hist_len; j++) so[j] = st[j + 1];
    if (hist_len > 0) so[hist_len - 1] = x_cur;
    out[c] = apply_silu ? (sum * safe_sigmoid(sum)) : sum;
}

// Batched depthwise_conv1d for a run of `n_rows` consecutive tokens of one sequence (prompt chunks):
// writes only the final history copy `state_out`, loading kernel weights once per channel.
extern "C" __global__ void depthwise_conv1d_rows(const float* __restrict__ x, ulong x_stride,
                                                 const float* __restrict__ state_in, float* __restrict__ state_out,
                                                 const uchar* __restrict__ w_raw, ulong w_off,
                                                 float* __restrict__ out, ulong out_stride,
                                                 uint channels, uint kern, uint dil, uint hist_len,
                                                 uint apply_silu, uint n_rows) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* st = state_in + (ulong)c * hist_len;
    float* so = state_out + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + w_off) + (ulong)c * kern;
    float wreg[8];
    uint k_lim = kern < 8 ? kern : 8;
    for (uint k = 0; k < k_lim; k++) wreg[k] = wc[k];
    for (uint t = 0; t < n_rows; t++) {
        float sum = 0.0f;
        for (uint k = 0; k < kern; k++) {
            uint back = (kern - 1 - k) * dil;
            float val = (back <= t) ? x[(ulong)(t - back) * x_stride + c] : st[hist_len - (back - t)];
            float wk = (k < 8) ? wreg[k] : wc[k];
            sum += wk * val;
        }
        out[(ulong)t * out_stride + c] = apply_silu ? (sum * safe_sigmoid(sum)) : sum;
    }
    for (uint j = 0; j < hist_len; j++) {
        uint age = hist_len - 1 - j;
        so[j] = (age < n_rows) ? x[(ulong)(n_rows - 1 - age) * x_stride + c] : st[j + n_rows];
    }
}

// Decode / verify rows (2..4 consecutive tokens of one sequence): one launch, writing every
// row's state copy `outs[t]` (bit-identical to `n_rows` sequential depthwise_conv1d_step calls).
struct ConvOuts4 { ulong p[4]; };
extern "C" __global__ void depthwise_conv1d_keep(const float* __restrict__ x, ulong x_stride,
                                                 const float* __restrict__ state_in, ConvOuts4 outs,
                                                 const uchar* __restrict__ w_raw, ulong w_off,
                                                 float* __restrict__ out, ulong out_stride,
                                                 uint channels, uint kern, uint dil, uint hist_len,
                                                 uint apply_silu, uint n_rows) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* st = state_in + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + w_off) + (ulong)c * kern;
    float wreg[8];
    uint k_lim = kern < 8 ? kern : 8;
    for (uint k = 0; k < k_lim; k++) wreg[k] = wc[k];
    for (uint t = 0; t < n_rows; t++) {
        float sum = 0.0f;
        for (uint k = 0; k < kern; k++) {
            uint back = (kern - 1 - k) * dil;
            float val = (back <= t) ? x[(ulong)(t - back) * x_stride + c] : st[hist_len - (back - t)];
            float wk = (k < 8) ? wreg[k] : wc[k];
            sum += wk * val;
        }
        out[(ulong)t * out_stride + c] = apply_silu ? (sum * safe_sigmoid(sum)) : sum;
        float* so = (float*)outs.p[t] + (ulong)c * hist_len;
        uint step = t + 1;
        for (uint j = 0; j < hist_len; j++) {
            uint age = hist_len - 1 - j;
            so[j] = (age < step) ? x[(ulong)(t - age) * x_stride + c] : st[j + step];
        }
    }
}

extern "C" __global__ void gdn_l2_norm_heads(float* vec, uint f_off, uint n_groups, uint group_len, float eps) {
    __shared__ float sdata[256];
    uint h = blockIdx.x;
    if (h >= n_groups) return;
    float* ptr = vec + f_off + (ulong)h * group_len;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x) { float v = ptr[i]; ss += v * v; }
    float tot = block_sum(ss, sdata);
    float inv = rsqrtf(tot + eps);
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x) ptr[i] *= inv;
}

extern "C" __global__ void gdn_beta_gate_prep(float* beta, float* alpha, const uchar* w_raw, ulong dt_off,
                                              ulong a_off, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float* ssm_dt = (const float*)(w_raw + dt_off);
    const float* ssm_a = (const float*)(w_raw + a_off);
    beta[i] = safe_sigmoid(beta[i]);
    alpha[i] = safe_softplus(alpha[i] + ssm_dt[i]) * ssm_a[i];
}

__device__ __forceinline__ float gdn_step_f4(float4& st, const float4& k4, const float4& q4,
        float v_val, float decay, float b, float inv_sqrt) {
    st.x *= decay; st.y *= decay; st.z *= decay; st.w *= decay;
    float s_k = fmaf(st.w, k4.w, fmaf(st.z, k4.z, fmaf(st.y, k4.y, st.x * k4.x)));
    s_k = warp_sum(s_k);
    const float d = (v_val - s_k) * b;
    st.x = fmaf(k4.x, d, st.x); st.y = fmaf(k4.y, d, st.y);
    st.z = fmaf(k4.z, d, st.z); st.w = fmaf(k4.w, d, st.w);
    float y = fmaf(st.w, q4.w, fmaf(st.z, q4.z, fmaf(st.y, q4.y, st.x * q4.x)));
    return warp_sum(y) * inv_sqrt;
}

// Gated DeltaNet single-token step. grid = (head_dim, num_v_heads), block = 32 (one warp).
// state: [num_v_heads, head_dim (v_col), head_dim (k_row)].
// `state` is read and the new state written to `state_out` (may be the same buffer: each warp
// owns one state row and reads every element before it writes it).
extern "C" __global__ void gdn_recurrent_step(const float* qkv, const float* beta, const float* gate,
                                              const float* state, float* state_out,
                                              float* out, uint num_k_heads, uint num_v_heads, uint head_dim,
                                              uint q_off, uint k_off, uint v_off) {
    uint v_col = blockIdx.x, vh = blockIdx.y, lane = threadIdx.x;
    if (v_col >= head_dim || vh >= num_v_heads) return;
    uint kh = vh % num_k_heads;
    const float* q = qkv + q_off + (ulong)kh * head_dim;
    const float* k = qkv + k_off + (ulong)kh * head_dim;
    float v_val = qkv[v_off + (ulong)vh * head_dim + v_col];
    float decay = expf(gate[vh]);
    float b = beta[vh];
    const float* s_in = state + ((ulong)vh * head_dim + v_col) * head_dim;
    float* s_row = state_out + ((ulong)vh * head_dim + v_col) * head_dim;
    if (head_dim == 128 && ((((ulong)s_in | (ulong)s_row | (ulong)q | (ulong)k) & 15ull) == 0ull)) {
        float4 st = *(const float4*)(s_in + lane * 4);
        const float4 k4 = *(const float4*)(k + lane * 4);
        const float4 q4 = *(const float4*)(q + lane * 4);
        const float y = gdn_step_f4(st, k4, q4, v_val, decay, b, rsqrtf(128.0f));
        if (lane == 0) out[(ulong)vh * head_dim + v_col] = y;
        *(float4*)(s_row + lane * 4) = st;
        return;
    }
    float s_k = 0.0f;
    for (uint j = lane; j < head_dim; j += 32) {
        float sv = s_in[j] * decay;
        s_row[j] = sv;
        s_k += sv * k[j];
    }
    s_k = warp_sum(s_k);
    float d = (v_val - s_k) * b;
    float y = 0.0f;
    for (uint j = lane; j < head_dim; j += 32) {
        float sv = s_row[j] + k[j] * d;
        s_row[j] = sv;
        y += sv * q[j];
    }
    y = warp_sum(y);
    if (lane == 0) out[(ulong)vh * head_dim + v_col] = y * rsqrtf((float)head_dim);
}

// gdn_recurrent_step over ntok consecutive tokens of one sequence with the state row kept in
// registers: reads `state` once, writes only the final state to `state_out`. Token t's inputs are
// at qkv + t*qkv_stride, beta/gate + t*ab_stride, its output at out + t*out_stride.
// grid = (head_dim / 4, num_v_heads), block = 128 (one warp per state row). head_dim % 32 == 0, <= 256.
template <int PL>
__device__ __forceinline__ void gdn_recurrent_multi_body(const float* qkv, uint qkv_stride, const float* beta,
        const float* gate, uint ab_stride, const float* state, float* state_out, float* out, uint out_stride,
        uint num_k_heads, uint num_v_heads, uint head_dim, uint q_off, uint k_off, uint v_off, uint ntok) {
    const uint lane = threadIdx.x & 31;
    const uint v_col = blockIdx.x * 4 + (threadIdx.x >> 5), vh = blockIdx.y;
    if (v_col >= head_dim || vh >= num_v_heads) return;
    const uint kh = vh % num_k_heads;
    const ulong srow = ((ulong)vh * head_dim + v_col) * head_dim;
    float st[PL];
    #pragma unroll
    for (int j = 0; j < PL; j++) st[j] = state[srow + lane + 32 * j];
    const float inv_sqrt = rsqrtf((float)head_dim);
    for (uint t = 0; t < ntok; t++) {
        const float* row = qkv + (ulong)t * qkv_stride;
        const float* q = row + q_off + (ulong)kh * head_dim;
        const float* k = row + k_off + (ulong)kh * head_dim;
        const float v_val = row[v_off + (ulong)vh * head_dim + v_col];
        const float decay = expf(gate[(ulong)t * ab_stride + vh]);
        const float b = beta[(ulong)t * ab_stride + vh];
        float kr[PL];
        float s_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < PL; j++) {
            kr[j] = k[lane + 32 * j];
            st[j] *= decay;
            s_k += st[j] * kr[j];
        }
        s_k = warp_sum(s_k);
        const float d = (v_val - s_k) * b;
        float y = 0.0f;
        #pragma unroll
        for (int j = 0; j < PL; j++) {
            st[j] += kr[j] * d;
            y += st[j] * q[lane + 32 * j];
        }
        y = warp_sum(y);
        if (lane == 0) out[(ulong)t * out_stride + (ulong)vh * head_dim + v_col] = y * inv_sqrt;
    }
    #pragma unroll
    for (int j = 0; j < PL; j++) state_out[srow + lane + 32 * j] = st[j];
}
#define GDN_ROWS_ARGS const float* qkv, uint qkv_stride, const float* beta, const float* gate, uint ab_stride, \
    const float* state, float* state_out, float* out, uint out_stride, uint num_k_heads, uint num_v_heads, \
    uint head_dim, uint q_off, uint k_off, uint v_off, uint ntok
#define GDN_ROWS_PASS qkv, qkv_stride, beta, gate, ab_stride, state, state_out, out, out_stride, num_k_heads, \
    head_dim, q_off, k_off, v_off, ntok
// gdn_recurrent_multi for prompt runs. A thread holds R state rows x E columns; LPR = head_dim / E
// lanes share a row group, so k and q are loaded once per R rows (with one row per thread the
// k / q reloads, 1 KB per row and token, bound the kernel on L1). grid = (head_dim / (32 / LPR * R
// * warps), num_v_heads). One reduction round per token: with a = s.k, c = s.q (s before decay)
// and kq = k.q, s_k = decay * a and y = decay * c + d * kq (= (s * decay + k d) . q). The next
// token's inputs are loaded before the current token's math. Same values as the per-token step
// up to f32 rounding.
template <int LPR, int E, int R>
__device__ __forceinline__ void gdn_recurrent_rows_body(const float* __restrict__ qkv, uint qkv_stride,
        const float* __restrict__ beta, const float* __restrict__ gate, uint ab_stride, const float* state,
        float* state_out, float* __restrict__ out, uint out_stride, uint num_k_heads, uint head_dim, uint q_off,
        uint k_off, uint v_off, uint ntok) {
    constexpr int GPW = 32 / LPR;  // row groups per warp
    const uint lane = threadIdx.x & 31, li = lane % LPR;
    const uint col0 = ((blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * GPW + lane / LPR) * R, vh = blockIdx.y;
    const uint kh = vh % num_k_heads;
    float st[R][E];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int j = 0; j < E; j += 4)
            *(float4*)&st[r][j] = *(const float4*)(state + ((ulong)vh * head_dim + col0 + r) * head_dim + li * E + j);
    }
    const float inv_sqrt = rsqrtf((float)head_dim);
    const ulong qo = q_off + (ulong)kh * head_dim + li * E, ko = k_off + (ulong)kh * head_dim + li * E;
    const ulong vo = v_off + (ulong)vh * head_dim + col0;
    float kn[E], qn[E], vn[R], gn, bn;
    auto load = [&](uint t) {
        const float* row = qkv + (ulong)t * qkv_stride;
        #pragma unroll
        for (int j = 0; j < E; j += 4) {
            *(float4*)&kn[j] = __ldg((const float4*)(row + ko + j));
            *(float4*)&qn[j] = __ldg((const float4*)(row + qo + j));
        }
        #pragma unroll
        for (int r = 0; r < R; r++) vn[r] = __ldg(row + vo + r);
        gn = __ldg(gate + (ulong)t * ab_stride + vh);
        bn = __ldg(beta + (ulong)t * ab_stride + vh);
    };
    load(0);
    for (uint t = 0; t < ntok; t++) {
        float kr[E], qr[E], vv[R];
        #pragma unroll
        for (int j = 0; j < E; j++) { kr[j] = kn[j]; qr[j] = qn[j]; }
        #pragma unroll
        for (int r = 0; r < R; r++) vv[r] = vn[r];
        const float decay = expf(gn), b = bn;
        if (t + 1 < ntok) load(t + 1);
        float a[R], c[R], kq = 0.0f;
        #pragma unroll
        for (int r = 0; r < R; r++) { a[r] = 0.0f; c[r] = 0.0f; }
        #pragma unroll
        for (int j = 0; j < E; j++) {
            kq = fmaf(kr[j], qr[j], kq);
            #pragma unroll
            for (int r = 0; r < R; r++) { a[r] = fmaf(st[r][j], kr[j], a[r]); c[r] = fmaf(st[r][j], qr[j], c[r]); }
        }
        #pragma unroll
        for (int m = 1; m < LPR; m <<= 1) {
            kq += __shfl_xor_sync(0xffffffffu, kq, m);
            #pragma unroll
            for (int r = 0; r < R; r++) {
                a[r] += __shfl_xor_sync(0xffffffffu, a[r], m);
                c[r] += __shfl_xor_sync(0xffffffffu, c[r], m);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const float d = (vv[r] - decay * a[r]) * b;
            #pragma unroll
            for (int j = 0; j < E; j++) st[r][j] = fmaf(st[r][j], decay, kr[j] * d);
            if (li == r % LPR) out[(ulong)t * out_stride + (ulong)vh * head_dim + col0 + r] = (decay * c[r] + d * kq) * inv_sqrt;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int j = 0; j < E; j += 4)
            *(float4*)(state_out + ((ulong)vh * head_dim + col0 + r) * head_dim + li * E + j) = *(const float4*)&st[r][j];
    }
}
// 8 state rows per warp, one warp per block (measured best of R 1..8, LPR 4..32, 1..4 warps)
extern "C" __global__ void __launch_bounds__(32) gdn_recurrent_rows128(GDN_ROWS_ARGS) { gdn_recurrent_rows_body<16, 8, 4>(GDN_ROWS_PASS); }
extern "C" __global__ void __launch_bounds__(32) gdn_recurrent_rows256(GDN_ROWS_ARGS) { gdn_recurrent_rows_body<16, 16, 2>(GDN_ROWS_PASS); }
// gdn_recurrent_multi for 1..4 tokens (decode / MTP verify) that also writes every token's state:
// token t's state goes to keep.p[t] (the per-row copies MTP rollback needs). Same arithmetic as
// gdn_recurrent_step per token (bit-identical); state read once, kept in registers.
struct GdnKeep { ulong p[4]; };
template <int PL>
__device__ __forceinline__ void gdn_recurrent_keep_body(const float* qkv, uint qkv_stride, const float* beta,
        const float* gate, uint ab_stride, const float* state, GdnKeep keep, float* out, uint out_stride,
        uint num_k_heads, uint num_v_heads, uint head_dim, uint q_off, uint k_off, uint v_off, uint ntok) {
    const uint lane = threadIdx.x & 31;
    const uint v_col = blockIdx.x * 4 + (threadIdx.x >> 5), vh = blockIdx.y;
    if (v_col >= head_dim || vh >= num_v_heads) return;
    const uint kh = vh % num_k_heads;
    const ulong srow = ((ulong)vh * head_dim + v_col) * head_dim;
    const float inv_sqrt = rsqrtf((float)head_dim);
    // Vectorized 128-bit float4 path for head_dim == 128 (PL == 4): 4x fewer LDG/STG ops across 30 GDN layers!
    if (PL == 4 && ((((ulong)state | (ulong)qkv) & 15ull) == 0ull) && ((qkv_stride & 3u) == 0u)) {
        float4 st = *(const float4*)(state + srow + lane * 4);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t >= (int)ntok) break;
            const float* row = qkv + (ulong)t * qkv_stride;
            const float4 k4 = *(const float4*)(row + k_off + (ulong)kh * head_dim + lane * 4);
            const float4 q4 = *(const float4*)(row + q_off + (ulong)kh * head_dim + lane * 4);
            const float v_val = row[v_off + (ulong)vh * head_dim + v_col];
            const float decay = expf(gate[(ulong)t * ab_stride + vh]);
            const float b = beta[(ulong)t * ab_stride + vh];
            const float y = gdn_step_f4(st, k4, q4, v_val, decay, b, rsqrtf(128.0f));
            if (lane == 0) out[(ulong)t * out_stride + (ulong)vh * head_dim + v_col] = y;
            *(float4*)((float*)keep.p[t] + srow + lane * 4) = st;
        }
        return;
    }
    float st[PL];
    #pragma unroll
    for (int j = 0; j < PL; j++) st[j] = state[srow + lane + 32 * j];
    #pragma unroll
    for (int t = 0; t < 4; t++) {  // constant t: keep.p[t] stays in registers
        if (t >= (int)ntok) break;
        const float* row = qkv + (ulong)t * qkv_stride;
        const float* q = row + q_off + (ulong)kh * head_dim;
        const float* k = row + k_off + (ulong)kh * head_dim;
        const float v_val = row[v_off + (ulong)vh * head_dim + v_col];
        const float decay = expf(gate[(ulong)t * ab_stride + vh]);
        const float b = beta[(ulong)t * ab_stride + vh];
        float kr[PL];
        float s_k = 0.0f;
        #pragma unroll
        for (int j = 0; j < PL; j++) {
            kr[j] = k[lane + 32 * j];
            st[j] *= decay;
            s_k += st[j] * kr[j];
        }
        s_k = warp_sum(s_k);
        const float d = (v_val - s_k) * b;
        float y = 0.0f;
        #pragma unroll
        for (int j = 0; j < PL; j++) {
            st[j] += kr[j] * d;
            y += st[j] * q[lane + 32 * j];
        }
        y = warp_sum(y);
        if (lane == 0) out[(ulong)t * out_stride + (ulong)vh * head_dim + v_col] = y * inv_sqrt;
        float* so = (float*)keep.p[t];
        #pragma unroll
        for (int j = 0; j < PL; j++) so[srow + lane + 32 * j] = st[j];
    }
}
#define GDN_KEEP_ARGS const float* qkv, uint qkv_stride, const float* beta, const float* gate, uint ab_stride, \
    const float* state, GdnKeep keep, float* out, uint out_stride, uint num_k_heads, uint num_v_heads, \
    uint head_dim, uint q_off, uint k_off, uint v_off, uint ntok
#define GDN_KEEP_PASS qkv, qkv_stride, beta, gate, ab_stride, state, keep, out, out_stride, num_k_heads, \
    num_v_heads, head_dim, q_off, k_off, v_off, ntok
extern "C" __global__ void __launch_bounds__(128) gdn_recurrent_keep4(GDN_KEEP_ARGS) { gdn_recurrent_keep_body<4>(GDN_KEEP_PASS); }
extern "C" __global__ void __launch_bounds__(128) gdn_recurrent_keep8(GDN_KEEP_ARGS) { gdn_recurrent_keep_body<8>(GDN_KEEP_PASS); }

#define GDN_MULTI_ARGS const float* qkv, uint qkv_stride, const float* beta, const float* gate, uint ab_stride, \
    const float* state, float* state_out, float* out, uint out_stride, uint num_k_heads, uint num_v_heads, \
    uint head_dim, uint q_off, uint k_off, uint v_off, uint ntok
#define GDN_MULTI_PASS qkv, qkv_stride, beta, gate, ab_stride, state, state_out, out, out_stride, num_k_heads, \
    num_v_heads, head_dim, q_off, k_off, v_off, ntok
extern "C" __global__ void __launch_bounds__(128) gdn_recurrent_multi4(GDN_MULTI_ARGS) { gdn_recurrent_multi_body<4>(GDN_MULTI_PASS); }
extern "C" __global__ void __launch_bounds__(128) gdn_recurrent_multi8(GDN_MULTI_ARGS) { gdn_recurrent_multi_body<8>(GDN_MULTI_PASS); }

extern "C" __global__ void __launch_bounds__(128) gdn_norm_gated_sigmoid_128(
        const float* __restrict__ x, const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ z, float* __restrict__ y, uint n_groups, float eps) {
    // 1 warp (32 lanes x float4 = 128 floats) per group, 4 groups per 128-thread block.
    // Zero shared memory, zero __syncthreads(), single load of x/w/z!
    const uint h = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    if (h >= n_groups) return;
    const ulong off = (ulong)h * 128 + lane * 4;
    const float4 xv = *(const float4*)(x + off);
    const float4 zv = *(const float4*)(z + off);
    const float4 wv = *(const float4*)((const float*)(w_raw + w_off) + lane * 4);
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss = warp_sum(ss);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float4 ov;
    ov.x = xv.x * inv_rms * wv.x * safe_sigmoid(zv.x);
    ov.y = xv.y * inv_rms * wv.y * safe_sigmoid(zv.y);
    ov.z = xv.z * inv_rms * wv.z * safe_sigmoid(zv.z);
    ov.w = xv.w * inv_rms * wv.w * safe_sigmoid(zv.w);
    *(float4*)(y + off) = ov;
}

extern "C" __global__ void gdn_norm_gated_sigmoid(const float* x, const uchar* w_raw, ulong w_off, const float* z,
                                                  float* y, uint n_groups, uint group_len, float eps) {
    __shared__ float sdata[256];
    uint h = blockIdx.x;
    if (h >= n_groups) return;
    const float* w = (const float*)(w_raw + w_off);
    ulong base = (ulong)h * group_len;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x) { float v = x[base + i]; ss += v * v; }
    float tot = block_sum(ss, sdata);
    float inv_rms = rsqrtf(tot / (float)group_len + eps);
    for (uint i = threadIdx.x; i < group_len; i += blockDim.x)
        y[base + i] = x[base + i] * inv_rms * w[i] * safe_sigmoid(z[base + i]);
}

// Interleaved M-RoPE (ggml IMROPE): the position rotated pair i uses. `sect` packs the t/h/w
// section sizes (s0 | s1 << 8 | s2 << 16); 0 means plain RoPE. Pair sector k = i % (s0+s1+s2):
// k % 3 == 1 (k < 3*s1) takes h, k % 3 == 2 (k < 3*s2) takes w, otherwise t. Text tokens have
// t = h = w, so for them this is plain RoPE.
__device__ __forceinline__ uint mrope_pos(uint i, uint pt, uint ph, uint pw, uint sect) {
    if (sect == 0) return pt;
    const uint s0 = sect & 0xFF, s1 = (sect >> 8) & 0xFF, s2 = (sect >> 16) & 0xFF;
    const uint k = i % (s0 + s1 + s2);
    if (k % 3 == 1 && k < 3 * s1) return ph;
    if (k % 3 == 2 && k < 3 * s2) return pw;
    return pt;
}

// NEOX rotation on the first rot_dim elements of one head (in place in global memory), at
// M-RoPE position (pt, ph, pw) (see `mrope_pos`).
__device__ __forceinline__ void rope_neox_head(float* h, uint pt, uint ph, uint pw, uint sect, uint head_dim,
                                               uint n_rot, float rope_base) {
    uint rot_dim = (n_rot > 0 && n_rot <= head_dim) ? n_rot : head_dim;
    uint half_d = rot_dim / 2;
    for (uint i = threadIdx.x; i < half_d; i += blockDim.x) {
        float inv_freq = powf(rope_base, -2.0f * (float)i / (float)rot_dim);
        float theta = (float)mrope_pos(i, pt, ph, pw, sect) * inv_freq;
        float c = cosf(theta), s = sinf(theta);
        float x0 = h[i], x1 = h[i + half_d];
        h[i] = x0 * c - x1 * s;
        h[i + half_d] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ void qsa_split_body(const float* q_full, const uchar* w_raw, ulong w_off,
                                                      float* q_out, float* gate_out, uint n_heads, uint head_dim,
                                                      uint pos, uint ph, uint pw, uint sect, uint n_rot,
                                                      float rope_base, float eps) {
    __shared__ float sdata[256];
    uint head = blockIdx.x;
    if (head >= n_heads) return;
    const float* q_norm = (const float*)(w_raw + w_off);
    const float* src_q = q_full + (ulong)head * head_dim * 2;
    const float* src_g = src_q + head_dim;
    float* dst_q = q_out + (ulong)head * head_dim;
    float* dst_g = gate_out + (ulong)head * head_dim;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = src_q[i];
        ss += v * v;
        dst_g[i] = src_g[i];
    }
    float tot = block_sum(ss, sdata);
    float inv_rms = rsqrtf(tot / (float)head_dim + eps);
    for (uint i = threadIdx.x; i < head_dim; i += blockDim.x) dst_q[i] = src_q[i] * inv_rms * q_norm[i];
    __syncthreads();
    rope_neox_head(dst_q, pos, ph, pw, sect, head_dim, n_rot, rope_base);
}

extern "C" __global__ void qsa_split_q_gate_norm_rope(const float* q_full, const uchar* w_raw, ulong w_off,
        float* q_out, float* gate_out, uint n_heads, uint head_dim, uint pos, uint ph, uint pw, uint sect, uint n_rot,
        float rope_base, float eps) {
    qsa_split_body(q_full, w_raw, w_off, q_out, gate_out, n_heads, head_dim, pos, ph, pw, sect, n_rot, rope_base, eps);
}
// Prompt rows of one text sequence: row r = blockIdx.y at plain position pos0 + r.
extern "C" __global__ void qsa_split_q_gate_norm_rope_rows(const float* q_full, ulong fs, const uchar* w_raw,
        ulong w_off, float* q_out, ulong qs, float* gate_out, ulong gs, uint n_heads, uint head_dim, uint pos0_arg,
        uint n_rot, float rope_base, float eps, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.y, pos = pos0 + r;
    qsa_split_body(q_full + r * fs, w_raw, w_off, q_out + r * qs, gate_out + r * gs, n_heads, head_dim, pos, pos, pos,
                   0, n_rot, rope_base, eps);
}

// Per-head RMSNorm (optional weight) + optional partial NEOX RoPE, in place. grid = n_heads, block = 256.
__device__ __forceinline__ void head_norm_rope_body(float* vec, const uchar* w_raw, ulong w_off, uint has_weight,
                                               uint n_heads, uint head_dim, uint pos, uint ph, uint pw, uint sect,
                                               float rope_base, float eps, uint apply_rope, uint n_rot) {
    __shared__ float sdata[256];
    uint head = blockIdx.x;
    if (head >= n_heads) return;
    const float* w = (const float*)(w_raw + w_off);
    float* h = vec + (ulong)head * head_dim;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < head_dim; i += blockDim.x) { float v = h[i]; ss += v * v; }
    float tot = block_sum(ss, sdata);
    float inv_rms = rsqrtf(tot / (float)head_dim + eps);
    for (uint i = threadIdx.x; i < head_dim; i += blockDim.x) h[i] = h[i] * inv_rms * (has_weight ? w[i] : 1.0f);
    __syncthreads();
    if (apply_rope) rope_neox_head(h, pos, ph, pw, sect, head_dim, n_rot, rope_base);
}
extern "C" __global__ void head_norm_rope_neox(float* vec, const uchar* w_raw, ulong w_off, uint has_weight,
        uint n_heads, uint head_dim, uint pos, uint ph, uint pw, uint sect, float rope_base, float eps, uint apply_rope,
        uint n_rot) {
    head_norm_rope_body(vec, w_raw, w_off, has_weight, n_heads, head_dim, pos, ph, pw, sect, rope_base, eps, apply_rope, n_rot);
}
extern "C" __global__ void head_norm_rope_neox_rows(float* vec, ulong vs, const uchar* w_raw, ulong w_off,
        uint has_weight, uint n_heads, uint head_dim, uint pos0_arg, float rope_base, float eps, uint apply_rope,
        uint n_rot, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.y, pos = pos0 + r;
    head_norm_rope_body(vec + r * vs, w_raw, w_off, has_weight, n_heads, head_dim, pos, pos, pos, 0, rope_base, eps,
                        apply_rope, n_rot);
}

// ---------------------------------------------------------------------------
// QSA lightning indexer on the GPU (mirrors the host `IndexerState`: f16 raw keys, mean-pooled
// blocks of `kpool` cells RMS-normed + roped to the block's first position, stored f16).
// Per (sequence, layer) state: `ring` = the last kpool raw keys, `pooled` = one key per block.
// ---------------------------------------------------------------------------

// Stores the raw key of token `pos` and pools the block it completes. grid = 1, block = 128.
extern "C" __global__ void idx_push(const float* k_raw, ushort* ring, ushort* pooled, const uchar* w_raw,
                                    ulong w_off, uint pos, uint bt, uint bh, uint bw, uint sect, uint kpool, uint hd,
                                    uint n_rot, float rope_base, float eps) {
    __shared__ float sdata[128];
    __shared__ float sv[512];
    const float* w = (const float*)(w_raw + w_off);
    const uint cell = pos % kpool;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) ring[(ulong)cell * hd + i] = f2h(k_raw[i]);
    if ((pos + 1) % kpool != 0) return;
    __syncthreads();
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) {
        float a = 0.0f;
        for (uint t = 0; t < kpool; t++) a += h2f(ring[(ulong)t * hd + i]);
        a /= (float)kpool;
        sv[i] = a;
        ss += a * a;
    }
    float tot = block_sum(ss, sdata);
    float inv = rsqrtf(tot / (float)hd + eps);
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) sv[i] = sv[i] * inv * w[i];
    __syncthreads();
    rope_neox_head(sv, bt, bh, bw, sect, hd, n_rot, rope_base);
    __syncthreads();
    const ulong blk = (pos + 1) / kpool - 1;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) pooled[blk * hd + i] = f2h(sv[i]);
}

// scores[j] = Σ_h relu(q_h · pooled_j) * scale for the n_vis visible blocks.
// grid = ceil(n_vis / 8), block = 256 (one warp per block j). n_head * hd <= 2048, hd <= 512.
__device__ __forceinline__ void idx_score_body(const float* q, const ushort* pooled, float* scores, uint n_vis,
                                     uint n_head, uint hd, float scale) {
    __shared__ float sq[2048];
    for (uint i = threadIdx.x; i < n_head * hd; i += blockDim.x) sq[i] = q[i];
    __syncthreads();
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint j = blockIdx.x * 8 + warp;
    if (j >= n_vis) return;
    const ushort* k = pooled + (ulong)j * hd;
    const uint per_lane = (hd + 31) / 32;
    float kr[16];
    #pragma unroll
    for (uint e = 0; e < 16; e++) {
        uint d = lane + 32 * e;
        kr[e] = (e < per_lane && d < hd) ? h2f(k[d]) : 0.0f;
    }
    float score = 0.0f;
    for (uint h = 0; h < n_head; h++) {
        const float* qh = sq + h * hd;
        float dot = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 16; e++) {
            uint d = lane + 32 * e;
            if (e < per_lane && d < hd) dot += kr[e] * qh[d];
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        score += fmaxf(dot, 0.0f) * scale;
    }
    if (lane == 0) scores[j] = score;
}
extern "C" __global__ void idx_score(const float* q, const ushort* pooled, float* scores, uint n_vis,
                                     uint n_head, uint hd, float scale) {
    idx_score_body(q, pooled, scores, n_vis, n_head, hd, scale);
}
// Rows r = blockIdx.y at positions pos0 + r (q row stride qs, scores row stride ss): row r scores
// its (pos+1)/kpool visible blocks. Rows within the indexer budget are skipped (unused).
extern "C" __global__ void idx_score_rows(const float* q, ulong qs, const ushort* pooled, float* scores, ulong ss,
                                          uint pos0_arg, uint kpool, uint n_top, uint n_head, uint hd, float scale,
                                          const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint pos = pos0 + blockIdx.y, n_vis = (pos + 1) / kpool;
    if (n_vis <= n_top || blockIdx.x * 8 >= n_vis) return;
    idx_score_body(q + blockIdx.y * qs, pooled, scores + blockIdx.y * ss, n_vis, n_head, hd, scale);
}

// idx_score_rows over tiles of 8 rows × 64 blocks: the 8 rows' q (n_head*hd <= 512 floats each)
// sit in shared memory and thread (key kk = tid & 63, row pair rg = tid >> 6) dots its pooled key
// with 2 rows × n_head heads, 8 dims per step (q reads are warp broadcasts). Same scores up to
// summation order. grid (ceil(n_vis_max / 64), ceil(rows / 8)), block 256; hd % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) idx_score_rows_t(const float* __restrict__ q, ulong qs,
        const ushort* __restrict__ pooled, float* __restrict__ scores, ulong ss, uint pos0_arg, uint rows, uint kpool,
        uint n_top, uint n_head, uint hd, float scale, const uint* d_pos) {
    __shared__ __align__(16) float sq[8 * 512];
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint qd = n_head * hd;
    const uint rb = blockIdx.y * 8;
    const uint last = min(rb + 8, rows) - 1;
    const uint nv_last = (pos0 + last + 1) / kpool;
    if (nv_last <= n_top || blockIdx.x * 64 >= nv_last) return;
    for (uint i = threadIdx.x; i < 8 * qd; i += blockDim.x) {
        const uint r = i / qd, c = i % qd;
        sq[r * qd + c] = rb + r < rows ? q[(ulong)(rb + r) * qs + c] : 0.0f;
    }
    __syncthreads();
    const uint kk = threadIdx.x & 63, rg = threadIdx.x >> 6;
    const uint j = blockIdx.x * 64 + kk;
    if (j >= nv_last) return;
    const ushort* k = pooled + (ulong)j * hd;
    const float* q0 = sq + (2 * rg) * qd;
    const float* q1 = q0 + qd;
    float dot[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (uint d = 0; d < hd; d += 8) {
        const uint4 kr = *(const uint4*)(k + d);
        float kv[8];
        const uint ku[4] = {kr.x, kr.y, kr.z, kr.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            kv[2 * i] = h2f((ushort)(ku[i] & 0xffffu));
            kv[2 * i + 1] = h2f((ushort)(ku[i] >> 16));
        }
        #pragma unroll
        for (uint h = 0; h < 4; h++) {
            if (h < n_head) {
                const float4 a0 = *(const float4*)(q0 + h * hd + d), a1 = *(const float4*)(q0 + h * hd + d + 4);
                const float4 b0 = *(const float4*)(q1 + h * hd + d), b1 = *(const float4*)(q1 + h * hd + d + 4);
                dot[0][h] += kv[0] * a0.x + kv[1] * a0.y + kv[2] * a0.z + kv[3] * a0.w
                           + kv[4] * a1.x + kv[5] * a1.y + kv[6] * a1.z + kv[7] * a1.w;
                dot[1][h] += kv[0] * b0.x + kv[1] * b0.y + kv[2] * b0.z + kv[3] * b0.w
                           + kv[4] * b1.x + kv[5] * b1.y + kv[6] * b1.z + kv[7] * b1.w;
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < 2; t++) {
        const uint r = rb + 2 * rg + t;
        if (r >= rows) continue;
        const uint n_vis = (pos0 + r + 1) / kpool;
        if (n_vis <= n_top || j >= n_vis) continue;
        float score = 0.0f;
        #pragma unroll
        for (uint h = 0; h < 4; h++) {
            if (h < n_head) score += fmaxf(dot[t][h], 0.0f) * scale;
        }
        scores[(ulong)r * ss + j] = score;
    }
}

__device__ __forceinline__ uint idx_key(float s) {
    uint u = __float_as_uint(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive block scan (blockDim = 1024); `total` gets the block sum. Uses `ws[32]`.
__device__ __forceinline__ uint idx_scan_excl(uint v, uint* ws, uint* total) {
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint x = v;
    for (int o = 1; o < 32; o <<= 1) {
        uint y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= (uint)o) x += y;
    }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint w = ws[lane];
        for (int o = 1; o < 32; o <<= 1) {
            uint y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= (uint)o) w += y;
        }
        ws[lane] = w;
    }
    __syncthreads();
    uint before = (warp ? ws[warp - 1] : 0u) + x - v;
    *total = ws[31];
    __syncthreads();
    return before;
}

// Cells token `pos` attends to, ascending: the members of the n_top best blocks (ties to the
// earlier block) then the tail cells. sel gets n_top*kpool + (pos+1)%kpool entries.
// grid = 1, block = 1024.
__device__ __forceinline__ void idx_topk_body(const float* scores, uint* sel, uint n_vis, uint n_top, uint kpool,
                                    uint pos) {
    __shared__ uint hist[256];
    __shared__ uint ws[32];
    __shared__ uint s_b, s_k;
    uint prefix = 0, mask = 0, kk = n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (uint j = threadIdx.x; j < n_vis; j += blockDim.x) {
            uint u = idx_key(scores[j]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint cum = 0, b = 0;
            for (int i = 255; i >= 0; i--) {
                if (cum + hist[i] >= kk) { b = (uint)i; break; }
                cum += hist[i];
            }
            s_b = b;
            s_k = kk - cum;
        }
        __syncthreads();
        prefix |= s_b << shift;
        mask |= 255u << shift;
        kk = s_k;
        __syncthreads();
    }
    // prefix = key of the n_top-th best score; take every greater key and the first kk equal.
    uint taken = 0, eq_seen = 0;
    for (uint base = 0; base < n_vis; base += blockDim.x) {
        const uint j = base + threadIdx.x;
        const uint u = j < n_vis ? idx_key(scores[j]) : 0u;
        const uint gt = (j < n_vis && u > prefix) ? 1u : 0u;
        const uint eq = (j < n_vis && u == prefix) ? 1u : 0u;
        uint eq_tot;
        const uint eq_rank = idx_scan_excl(eq, ws, &eq_tot);
        const uint take = gt | ((eq && eq_seen + eq_rank < kk) ? 1u : 0u);
        uint take_tot;
        const uint at = taken + idx_scan_excl(take, ws, &take_tot);
        if (take) {
            for (uint i = 0; i < kpool; i++) sel[(ulong)at * kpool + i] = j * kpool + i;
        }
        taken += take_tot;
        eq_seen += eq_tot;
    }
    const uint n_tail = (pos + 1) % kpool;
    if (threadIdx.x < n_tail) sel[(ulong)n_top * kpool + threadIdx.x] = pos + 1 - n_tail + threadIdx.x;
}
extern "C" __global__ void idx_topk(const float* scores, uint* sel, uint n_vis, uint n_top, uint kpool,
                                    uint pos) {
    idx_topk_body(scores, sel, n_vis, n_top, kpool, pos);
}
// Rows r = blockIdx.x at positions pos0 + r (scores stride ss, sel stride sls); rows within the
// budget are skipped.
extern "C" __global__ void idx_topk_rows(const float* scores, ulong ss, uint* sel, ulong sls, uint n_top, uint kpool,
                                         uint pos0_arg, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint pos = pos0 + blockIdx.x, n_vis = (pos + 1) / kpool;
    if (n_vis <= n_top) return;
    idx_topk_body(scores + blockIdx.x * ss, sel + blockIdx.x * sls, n_vis, n_top, kpool, pos);
}

// idx_push for rows r at positions pos0 + r (k_raw row stride ks), pass 1: every block the rows
// complete is pooled from its cells' raw keys (f16-rounded as in the ring): cells before pos0
// from the ring, the others from k_raw. grid = rows, block = 128. Pass 2 (idx_ring_rows) then
// stores the last kpool raw keys in the ring; nothing here writes it.
extern "C" __global__ void idx_pool_rows(const float* k_raw, ulong ks, const ushort* ring, ushort* pooled,
        const uchar* w_raw, ulong w_off, uint pos0_arg, uint kpool, uint hd, uint n_rot, float rope_base, float eps,
        const uint* d_pos) {
    __shared__ float sdata[128];
    __shared__ float sv[512];
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint pos = pos0 + blockIdx.x;
    if ((pos + 1) % kpool != 0) return;
    const float* w = (const float*)(w_raw + w_off);
    const uint first = pos + 1 - kpool;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) {
        // first % kpool == 0: ring slot t holds cell first + t; same sum order as idx_push
        float a = 0.0f;
        for (uint t = 0; t < kpool; t++) {
            const uint c = first + t;
            a += c >= pos0 ? h2f(f2h(k_raw[(ulong)(c - pos0) * ks + i])) : h2f(ring[(ulong)t * hd + i]);
        }
        a /= (float)kpool;
        sv[i] = a;
        ss += a * a;
    }
    float tot = block_sum(ss, sdata);
    float inv = rsqrtf(tot / (float)hd + eps);
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) sv[i] = sv[i] * inv * w[i];
    __syncthreads();
    rope_neox_head(sv, first, first, first, 0, hd, n_rot, rope_base);
    __syncthreads();
    const ulong blk = (pos + 1) / kpool - 1;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) pooled[blk * hd + i] = f2h(sv[i]);
}
// Pass 2: ring slot c % kpool = raw key of cell c for the last min(rows, kpool) rows.
extern "C" __global__ void idx_ring_rows(const float* k_raw, ulong ks, ushort* ring, uint pos0_arg, uint rows,
                                         uint kpool, uint hd, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.x + (rows > kpool ? rows - kpool : 0);
    if (r >= rows) return;
    const uint cell = (pos0 + r) % kpool;
    for (uint i = threadIdx.x; i < hd; i += blockDim.x) ring[(ulong)cell * hd + i] = f2h(k_raw[(ulong)r * ks + i]);
}

// Element offset of KV cell `c` of kv head `kh`. Contiguous cache (pt == 0): [n_head_kv][max_seq]
// [head_dim]. Paged cache: a pool of pages of 2^sh cells laid out [page][n_head_kv][2^sh][head_dim];
// pt maps the sequence's logical page (c >> sh) to its pool page.
__device__ __forceinline__ ulong kv_cell(uint kh, uint c, uint n_head_kv, uint max_seq, const uint* pt, uint sh) {
    if (pt) return ((((ulong)pt[c >> sh] * n_head_kv + kh) << sh) + (c & ((1u << sh) - 1u)));
    return (ulong)kh * max_seq + c;
}

extern "C" __global__ void kv_store_f16(const float* k_src, const float* v_src, ushort* k_cache, ushort* v_cache,
                                        uint n_head_kv, uint head_dim, uint max_seq, uint slot_pos,
                                        const uint* pt, uint page_shift) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_head_kv * head_dim) return;
    uint kh = idx / head_dim, d = idx % head_dim;
    ulong dst = kv_cell(kh, slot_pos, n_head_kv, max_seq, pt, page_shift) * head_dim + d;
    k_cache[dst] = f2h(k_src[idx]);
    v_cache[dst] = f2h(v_src[idx]);
}

// kv_store_f16 for rows r = blockIdx.y at cells pos0 + r (k/v row stride ks floats).
extern "C" __global__ void kv_store_f16_rows(const float* k_src, const float* v_src, ulong ks, ushort* k_cache,
        ushort* v_cache, uint n_head_kv, uint head_dim, uint max_seq, uint pos0_arg, const uint* pt, uint page_shift,
        const uint* d_pos) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_head_kv * head_dim) return;
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.y;
    uint kh = idx / head_dim, d = idx % head_dim;
    ulong dst = kv_cell(kh, pos0 + r, n_head_kv, max_seq, pt, page_shift) * head_dim + d;
    k_cache[dst] = f2h(k_src[r * ks + idx]);
    v_cache[dst] = f2h(v_src[r * ks + idx]);
}

// Q8_0 KV cache (per 32-element block: 32 i8 values + 1 f16 scale d = amax / 127).
// One warp (32 threads) per (kv_head, 32-elem block): grid = (n_head_kv * (head_dim / 32), rows), block = 32.
__device__ __forceinline__ void kv_store_q8_warp(const float* src, i8* dst_q, ushort* dst_s) {
    const uint lane = threadIdx.x & 31;
    const float v = src[lane];
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am * (1.0f / 127.0f);
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    dst_q[lane] = (i8)__float2int_rn(v * inv);
    if (lane == 0) *dst_s = f2h(d);
}

extern "C" __global__ void kv_store_q8(const float* k_src, const float* v_src, i8* k_cache, ushort* k_scale,
        i8* v_cache, ushort* v_scale, uint n_head_kv, uint head_dim, uint max_seq, uint slot_pos,
        const uint* pt, uint page_shift) {
    const uint nb = head_dim >> 5;
    const uint kh = blockIdx.x / nb, blk = blockIdx.x % nb;
    const ulong cell = kv_cell(kh, slot_pos, n_head_kv, max_seq, pt, page_shift);
    const uint off_src = kh * head_dim + blk * 32;
    kv_store_q8_warp(k_src + off_src, k_cache + cell * head_dim + blk * 32, k_scale + cell * nb + blk);
    kv_store_q8_warp(v_src + off_src, v_cache + cell * head_dim + blk * 32, v_scale + cell * nb + blk);
}

extern "C" __global__ void kv_store_q8_rows(const float* k_src, const float* v_src, ulong ks, i8* k_cache,
        ushort* k_scale, i8* v_cache, ushort* v_scale, uint n_head_kv, uint head_dim, uint max_seq, uint pos0_arg,
        const uint* pt, uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint nb = head_dim >> 5;
    const uint kh = blockIdx.x / nb, blk = blockIdx.x % nb, r = blockIdx.y;
    const ulong cell = kv_cell(kh, pos0 + r, n_head_kv, max_seq, pt, page_shift);
    const ulong off_src = (ulong)r * ks + kh * head_dim + blk * 32;
    kv_store_q8_warp(k_src + off_src, k_cache + cell * head_dim + blk * 32, k_scale + cell * nb + blk);
    kv_store_q8_warp(v_src + off_src, v_cache + cell * head_dim + blk * 32, v_scale + cell * nb + blk);
}

// Split-sequence (flash-decoding) GQA attention over an f16 KV cache, pass 1.
// grid = (n_heads, n_split), block = 128 (4 warps). Split `s` covers attended entries
// [s*per_split, min((s+1)*per_split, n_pos)); entry i is cell sel[i] when use_sel, else
// start_pos + i. Each warp takes every 4th entry: one warp-reduced dot per entry, no block syncs.
// Writes per split: m, l and the unnormalised accumulator (head_dim) into partial.
#define ATT_MAX_PER_LANE 16
#define NEG_INF_F __int_as_float(0xff800000)
extern "C" __global__ void attn_split_partial(const float* q, const ushort* k_cache, const ushort* v_cache,
                                              float* partial, uint n_heads, uint n_head_kv, uint head_dim,
                                              uint max_seq, const uint* sel, uint use_sel, uint start_pos,
                                              uint n_pos, uint per_split, float scale, const uint* pt,
                                              uint page_shift) {
    __shared__ float s_m[4], s_l[4];
    __shared__ float s_acc[4][512];
    const uint head = blockIdx.x, split = blockIdx.y;
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint kv_head = head / (n_heads / n_head_kv);
    const float* qh = q + (ulong)head * head_dim;
    const uint per_lane = (head_dim + 31) / 32;
    float qr[ATT_MAX_PER_LANE], acc[ATT_MAX_PER_LANE];
    #pragma unroll
    for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
        uint d = lane + 32 * j;
        qr[j] = (j < per_lane && d < head_dim) ? qh[d] : 0.0f;
        acc[j] = 0.0f;
    }
    float m_run = NEG_INF_F, l_run = 0.0f;
    const uint i0 = split * per_split;
    const uint i1 = min(i0 + per_split, n_pos);
    for (uint i = i0 + warp; i < i1; i += 4) {
        const ulong off = kv_cell(kv_head, use_sel ? sel[i] : start_pos + i, n_head_kv, max_seq, pt, page_shift) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
            uint d = lane + 32 * j;
            if (j < per_lane && d < head_dim) dot += qr[j] * h2f(k_cache[off + d]);
        }
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        #pragma unroll
        for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
            uint d = lane + 32 * j;
            if (j < per_lane && d < head_dim) acc[j] = acc[j] * alpha + beta * h2f(v_cache[off + d]);
        }
    }
    // merge the 4 warps
    if (lane == 0) { s_m[warp] = m_run; s_l[warp] = l_run; }
    #pragma unroll
    for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
        uint d = lane + 32 * j;
        if (j < per_lane && d < head_dim) s_acc[warp][d] = acc[j];
    }
    __syncthreads();
    float* out = partial + ((ulong)head * gridDim.y + split) * (head_dim + 2);
    float m = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w[4];
    #pragma unroll
    for (uint k = 0; k < 4; k++) w[k] = (s_m[k] == NEG_INF_F) ? 0.0f : expf(s_m[k] - m);
    for (uint d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out[2 + d] = w[0] * s_acc[0][d] + w[1] * s_acc[1][d] + w[2] * s_acc[2][d] + w[3] * s_acc[3][d];
    }
    if (threadIdx.x == 0) {
        out[0] = m;
        out[1] = w[0] * s_l[0] + w[1] * s_l[1] + w[2] * s_l[2] + w[3] * s_l[3];
    }
}

// attn_split_partial for GQA groups of 8 query heads and head_dim 256: one block per (kv head,
// split) reads each K/V cell once for all 8 heads (the per-head kernel reads it 8 times).
// 8 warps take every 8th entry; lane holds dims lane*8..+7. Same partial layout as
// attn_split_partial (head = kv_head*8 + h, gridDim.y splits), merged by attn_split_combine.
__device__ __forceinline__ void h8_to_f(uint4 u, float* f) {
    const uint w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) { f[2 * i] = h2f((ushort)(w[i] & 0xffffu)); f[2 * i + 1] = h2f((ushort)(w[i] >> 16)); }
}
__device__ __forceinline__ void attn_gqa8_body(const float* q, const ushort* k_cache,
        const ushort* v_cache, float* partial, uint n_head_kv, uint max_seq,
        const uint* sel, uint use_sel, uint start_pos, uint n_pos, uint per_split, float scale, const uint* pt,
        uint page_shift) {
    __shared__ float s_m[8][8], s_l[8][8];
    __shared__ float s_acc[8][256];
    const uint kvh = blockIdx.x, split = blockIdx.y;
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float qr[8][8], acc[8][8], m_run[8], l_run[8];
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        const float4* qp = (const float4*)(q + (ulong)(kvh * 8 + h) * 256 + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qr[h][0] = a.x * scale; qr[h][1] = a.y * scale; qr[h][2] = a.z * scale; qr[h][3] = a.w * scale;
        qr[h][4] = b.x * scale; qr[h][5] = b.y * scale; qr[h][6] = b.z * scale; qr[h][7] = b.w * scale;
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[h][j] = 0.0f;
        m_run[h] = NEG_INF_F; l_run[h] = 0.0f;
    }
    const uint i0 = split * per_split;
    const uint i1 = min(i0 + per_split, n_pos);
    for (uint i = i0 + warp; i < i1; i += 8) {
        const ulong off = kv_cell(kvh, use_sel ? sel[i] : start_pos + i, n_head_kv, max_seq, pt, page_shift) * 256 + lane * 8;
        float kf[8], vf[8];
        h8_to_f(*(const uint4*)(k_cache + off), kf);
        h8_to_f(*(const uint4*)(v_cache + off), vf);
        float sc[8];
        #pragma unroll
        for (int h = 0; h < 8; h++) {
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) d += qr[h][j] * kf[j];
            sc[h] = d;
        }
        // butterfly: after the 5 rounds every lane holds all 8 full sums
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int h = 0; h < 8; h++) sc[h] += __shfl_xor_sync(0xffffffffu, sc[h], o);
        }
        #pragma unroll
        for (int h = 0; h < 8; h++) {
            const float m_new = fmaxf(m_run[h], sc[h]);
            const float alpha = expf(m_run[h] - m_new);
            const float beta = expf(sc[h] - m_new);
            l_run[h] = l_run[h] * alpha + beta;
            m_run[h] = m_new;
            #pragma unroll
            for (int j = 0; j < 8; j++) acc[h][j] = acc[h][j] * alpha + beta * vf[j];
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 8; h++) { s_m[warp][h] = m_run[h]; s_l[warp][h] = l_run[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        __syncthreads();  // s_acc free (previous head merged), s_m/s_l visible
        #pragma unroll
        for (int j = 0; j < 8; j++) s_acc[warp][lane * 8 + j] = acc[h][j];
        __syncthreads();
        float m = NEG_INF_F;
        #pragma unroll
        for (int w = 0; w < 8; w++) m = fmaxf(m, s_m[w][h]);
        float wt[8];
        #pragma unroll
        for (int w = 0; w < 8; w++) wt[w] = (s_m[w][h] == NEG_INF_F) ? 0.0f : expf(s_m[w][h] - m);
        float* out = partial + ((ulong)(kvh * 8 + h) * gridDim.y + split) * (256 + 2);  // gridDim.y = n_split
        const uint d = threadIdx.x;
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) a += wt[w] * s_acc[w][d];
        out[2 + d] = a;
        if (threadIdx.x == 0) {
            float l = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) l += wt[w] * s_l[w][h];
            out[0] = m;
            out[1] = l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_gqa8_partial(const float* q, const ushort* k_cache,
        const ushort* v_cache, float* partial, uint n_heads, uint n_head_kv, uint head_dim, uint max_seq,
        const uint* sel, uint use_sel, uint start_pos, uint n_pos, uint per_split, float scale, const uint* pt,
        uint page_shift) {
    attn_gqa8_body(q, k_cache, v_cache, partial, n_head_kv, max_seq, sel, use_sel, start_pos, n_pos, per_split, scale,
                   pt, page_shift);
}
// Prompt rows of one sequence: row r = blockIdx.z at cell pos = pos0 + r, gridDim.y splits per row.
// Rows past the indexer budget (sel_on, (pos+1)/kp > n_top) attend their selection (sel row r,
// n_top*kp blocks + the (pos+1)%kp tail), the others cells 0..pos. Partials per row at
// partial + r * n_heads * gridDim.y * 258.
extern "C" __global__ void __launch_bounds__(256) attn_gqa8_rows_partial(const float* q, ulong qs,
        const ushort* k_cache, const ushort* v_cache, float* partial, uint n_heads, uint n_head_kv, uint max_seq,
        const uint* sel, ulong sel_stride, uint sel_on, uint kp, uint n_top, uint pos0_arg, float scale, const uint* pt,
        uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z, pos = pos0 + r;
    const bool use_sel = sel_on && kp > 0 && (pos + 1) / kp > n_top;
    const uint n_pos = use_sel ? n_top * kp + (pos + 1) % kp : pos + 1;
    const uint per_split = max(1u, (n_pos + gridDim.y - 1) / gridDim.y);
    attn_gqa8_body(q + r * qs, k_cache, v_cache, partial + (ulong)r * n_heads * gridDim.y * 258, n_head_kv, max_seq,
                   use_sel ? sel + r * sel_stride : sel, use_sel ? 1u : 0u, 0, n_pos, per_split, scale, pt, page_shift);
}

// Q8_0 KV cache versions of attn_gqa8_partial / attn_gqa8_rows_partial (head_dim 256, 8 blocks of 32).
__device__ __forceinline__ void q8x8_to_f(uint2 u, float d, float* f) {
    const uint w0 = u.x, w1 = u.y;
    f[0] = (float)(i8)(w0 & 0xffu) * d;
    f[1] = (float)(i8)((w0 >> 8) & 0xffu) * d;
    f[2] = (float)(i8)((w0 >> 16) & 0xffu) * d;
    f[3] = (float)(i8)((w0 >> 24) & 0xffu) * d;
    f[4] = (float)(i8)(w1 & 0xffu) * d;
    f[5] = (float)(i8)((w1 >> 8) & 0xffu) * d;
    f[6] = (float)(i8)((w1 >> 16) & 0xffu) * d;
    f[7] = (float)(i8)((w1 >> 24) & 0xffu) * d;
}

__device__ __forceinline__ void attn_gqa8_q8_body(const float* q, const i8* k_cache, const ushort* k_scale,
        const i8* v_cache, const ushort* v_scale, float* partial, uint n_head_kv, uint max_seq,
        const uint* sel, uint use_sel, uint start_pos, uint n_pos, uint per_split, float scale, const uint* pt,
        uint page_shift) {
    __shared__ float s_m[8][8], s_l[8][8];
    __shared__ float s_acc[8][256];
    const uint kvh = blockIdx.x, split = blockIdx.y;
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31, blk = lane >> 2;
    float qr[8][8], acc[8][8], m_run[8], l_run[8];
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        const float4* qp = (const float4*)(q + (ulong)(kvh * 8 + h) * 256 + lane * 8);
        const float4 a = qp[0], b = qp[1];
        qr[h][0] = a.x * scale; qr[h][1] = a.y * scale; qr[h][2] = a.z * scale; qr[h][3] = a.w * scale;
        qr[h][4] = b.x * scale; qr[h][5] = b.y * scale; qr[h][6] = b.z * scale; qr[h][7] = b.w * scale;
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[h][j] = 0.0f;
        m_run[h] = NEG_INF_F; l_run[h] = 0.0f;
    }
    const uint i0 = split * per_split;
    const uint i1 = min(i0 + per_split, n_pos);
    for (uint i = i0 + warp; i < i1; i += 8) {
        const ulong cell = kv_cell(kvh, use_sel ? sel[i] : start_pos + i, n_head_kv, max_seq, pt, page_shift);
        const ulong off = cell * 256 + lane * 8;
        const float kd = h2f(k_scale[cell * 8 + blk]);
        const float vd = h2f(v_scale[cell * 8 + blk]);
        float kf[8], vf[8];
        q8x8_to_f(*(const uint2*)(k_cache + off), kd, kf);
        q8x8_to_f(*(const uint2*)(v_cache + off), vd, vf);
        float sc[8];
        #pragma unroll
        for (int h = 0; h < 8; h++) {
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) d += qr[h][j] * kf[j];
            sc[h] = d;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int h = 0; h < 8; h++) sc[h] += __shfl_xor_sync(0xffffffffu, sc[h], o);
        }
        #pragma unroll
        for (int h = 0; h < 8; h++) {
            const float m_new = fmaxf(m_run[h], sc[h]);
            const float alpha = expf(m_run[h] - m_new);
            const float beta = expf(sc[h] - m_new);
            l_run[h] = l_run[h] * alpha + beta;
            m_run[h] = m_new;
            #pragma unroll
            for (int j = 0; j < 8; j++) acc[h][j] = acc[h][j] * alpha + beta * vf[j];
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 8; h++) { s_m[warp][h] = m_run[h]; s_l[warp][h] = l_run[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; j++) s_acc[warp][lane * 8 + j] = acc[h][j];
        __syncthreads();
        float m = NEG_INF_F;
        #pragma unroll
        for (int w = 0; w < 8; w++) m = fmaxf(m, s_m[w][h]);
        float wt[8];
        #pragma unroll
        for (int w = 0; w < 8; w++) wt[w] = (s_m[w][h] == NEG_INF_F) ? 0.0f : expf(s_m[w][h] - m);
        float* out = partial + ((ulong)(kvh * 8 + h) * gridDim.y + split) * (256 + 2);
        const uint d = threadIdx.x;
        float a = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) a += wt[w] * s_acc[w][d];
        out[2 + d] = a;
        if (threadIdx.x == 0) {
            float l = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) l += wt[w] * s_l[w][h];
            out[0] = m;
            out[1] = l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_gqa8_q8_partial(const float* q, const i8* k_cache,
        const ushort* k_scale, const i8* v_cache, const ushort* v_scale, float* partial, uint n_heads,
        uint n_head_kv, uint head_dim, uint max_seq, const uint* sel, uint use_sel, uint start_pos, uint n_pos,
        uint per_split, float scale, const uint* pt, uint page_shift) {
    attn_gqa8_q8_body(q, k_cache, k_scale, v_cache, v_scale, partial, n_head_kv, max_seq, sel, use_sel,
                      start_pos, n_pos, per_split, scale, pt, page_shift);
}

extern "C" __global__ void __launch_bounds__(256) attn_gqa8_q8_rows_partial(const float* q, ulong qs,
        const i8* k_cache, const ushort* k_scale, const i8* v_cache, const ushort* v_scale, float* partial,
        uint n_heads, uint n_head_kv, uint max_seq, const uint* sel, ulong sel_stride, uint sel_on, uint kp,
        uint n_top, uint pos0_arg, float scale, const uint* pt, uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z, pos = pos0 + r;
    const bool use_sel = sel_on && kp > 0 && (pos + 1) / kp > n_top;
    const uint n_pos = use_sel ? n_top * kp + (pos + 1) % kp : pos + 1;
    const uint per_split = max(1u, (n_pos + gridDim.y - 1) / gridDim.y);
    attn_gqa8_q8_body(q + r * qs, k_cache, k_scale, v_cache, v_scale,
                      partial + (ulong)r * n_heads * gridDim.y * 258, n_head_kv, max_seq,
                      use_sel ? sel + r * sel_stride : sel, use_sel ? 1u : 0u, 0, n_pos, per_split, scale, pt,
                      page_shift);
}

extern "C" __global__ void attn_split_q8_partial(const float* q, const i8* k_cache, const ushort* k_scale,
        const i8* v_cache, const ushort* v_scale, float* partial, uint n_heads, uint n_head_kv, uint head_dim,
        uint max_seq, const uint* sel, uint use_sel, uint start_pos, uint n_pos, uint per_split, float scale,
        const uint* pt, uint page_shift) {
    __shared__ float s_m[4], s_l[4];
    __shared__ float s_acc[4][512];
    const uint head = blockIdx.x, split = blockIdx.y;
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint kv_head = head / (n_heads / n_head_kv);
    const float* qh = q + (ulong)head * head_dim;
    const uint per_lane = (head_dim + 31) / 32;
    const uint nb = head_dim >> 5;
    float qr[ATT_MAX_PER_LANE], acc[ATT_MAX_PER_LANE];
    #pragma unroll
    for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
        uint d = lane + 32 * j;
        qr[j] = (j < per_lane && d < head_dim) ? qh[d] : 0.0f;
        acc[j] = 0.0f;
    }
    float m_run = NEG_INF_F, l_run = 0.0f;
    const uint i0 = split * per_split;
    const uint i1 = min(i0 + per_split, n_pos);
    for (uint i = i0 + warp; i < i1; i += 4) {
        const ulong cell = kv_cell(kv_head, use_sel ? sel[i] : start_pos + i, n_head_kv, max_seq, pt, page_shift);
        const ulong off = cell * head_dim;
        const ulong soff = cell * nb;
        float dot = 0.0f;
        #pragma unroll
        for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
            uint d = lane + 32 * j;
            if (j < per_lane && d < head_dim) dot += qr[j] * ((float)k_cache[off + d] * h2f(k_scale[soff + j]));
        }
        const float score = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        #pragma unroll
        for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
            uint d = lane + 32 * j;
            if (j < per_lane && d < head_dim) acc[j] = acc[j] * alpha + beta * ((float)v_cache[off + d] * h2f(v_scale[soff + j]));
        }
    }
    if (lane == 0) { s_m[warp] = m_run; s_l[warp] = l_run; }
    #pragma unroll
    for (uint j = 0; j < ATT_MAX_PER_LANE; j++) {
        uint d = lane + 32 * j;
        if (j < per_lane && d < head_dim) s_acc[warp][d] = acc[j];
    }
    __syncthreads();
    float* out = partial + ((ulong)head * gridDim.y + split) * (head_dim + 2);
    float m = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w[4];
    #pragma unroll
    for (uint k = 0; k < 4; k++) w[k] = (s_m[k] == NEG_INF_F) ? 0.0f : expf(s_m[k] - m);
    for (uint d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out[2 + d] = w[0] * s_acc[0][d] + w[1] * s_acc[1][d] + w[2] * s_acc[2][d] + w[3] * s_acc[3][d];
    }
    if (threadIdx.x == 0) {
        out[0] = m;
        out[1] = w[0] * s_l[0] + w[1] * s_l[1] + w[2] * s_l[2] + w[3] * s_l[3];
    }
}

// Pass 2: merges the n_split partials of each head. grid = n_heads, block = 256.
__device__ __forceinline__ void attn_combine_body(const float* partial, float* out, uint head_dim, uint n_split) {
    const uint head = blockIdx.x;
    const float* ph = partial + (ulong)head * n_split * (head_dim + 2);
    float m = NEG_INF_F;
    for (uint s = 0; s < n_split; s++) m = fmaxf(m, ph[s * (head_dim + 2)]);
    float l = 0.0f;
    for (uint s = 0; s < n_split; s++) {
        const float ms = ph[s * (head_dim + 2)];
        if (ms != NEG_INF_F) l += ph[s * (head_dim + 2) + 1] * expf(ms - m);
    }
    const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
    for (uint d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float a = 0.0f;
        for (uint s = 0; s < n_split; s++) {
            const float ms = ph[s * (head_dim + 2)];
            if (ms != NEG_INF_F) a += ph[s * (head_dim + 2) + 2 + d] * expf(ms - m);
        }
        out[(ulong)head * head_dim + d] = a * inv_l;
    }
}
extern "C" __global__ void attn_split_combine(const float* partial, float* out, uint head_dim, uint n_split) {
    attn_combine_body(partial, out, head_dim, n_split);
}
// Rows r = blockIdx.y: partials of row r at partial + r * gridDim.x * n_split * (head_dim + 2).
extern "C" __global__ void attn_split_combine_rows(const float* partial, float* out, ulong os, uint head_dim,
                                                   uint n_split) {
    const uint r = blockIdx.y;
    attn_combine_body(partial + (ulong)r * gridDim.x * n_split * (head_dim + 2), out + r * os, head_dim, n_split);
}

extern "C" __global__ void mul_sigmoid_gate(float* x, const float* gate, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    x[i] *= safe_sigmoid(gate[i]);
}

// Batch row = blockIdx.y (acc/x len, one gate scalar per row).
extern "C" __global__ void add_sigmoid_scalar_mul(float* acc, const float* x, const float* gate_ptr, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    acc += (ulong)blockIdx.y * len; x += (ulong)blockIdx.y * len; gate_ptr += blockIdx.y;
    acc[i] += x[i] * safe_sigmoid(gate_ptr[0]);
}

extern "C" __global__ void ple_compute_gated(const float* key_n, const float* query_n, const float* value,
                                             float* gated, uint embd, uint hc) {
    __shared__ float sdata[256];
    uint c = blockIdx.x;
    if (c >= hc) return;
    // Batch row = blockIdx.y (key/query/gated hc*embd, value embd).
    const ulong rb = (ulong)blockIdx.y * hc * embd;
    key_n += rb; query_n += rb; gated += rb; value += (ulong)blockIdx.y * embd;
    ulong base = (ulong)c * embd;
    float dot = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) dot += key_n[base + i] * query_n[base + i];
    float s = block_sum(dot, sdata) * rsqrtf((float)embd);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = safe_sigmoid(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) gated[base + i] = value[i] * g;
}

extern "C" __global__ void add_three_inplace(float* dst, const float* a, const float* b, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    dst[i] += a[i] + b[i];
}

// Fused PLE norm(key) + norm(query) + gated + norm(gated) in one launch (grid=(hc, rows), block=256).
// Uses the algebraic identity: dot(norm(k), norm(q)) = inv_k * inv_q * dot(k * wk, q * wq)
// and sum((value * g)^2) = g^2 * sum(value^2), eliminating 3 launches and intermediate buffers.
extern "C" __global__ void __launch_bounds__(256) ple_norm_gate_norm(
        const float* __restrict__ key, const float* __restrict__ query, const float* __restrict__ value,
        const uchar* __restrict__ w_raw, ulong wk_off, ulong wq_off, ulong wc_off,
        float* __restrict__ gated, float* __restrict__ normed, uint embd, uint hc, float eps) {
    __shared__ float sk[8], sq[8], sd[8], sv[8];
    const uint c = blockIdx.x, r = blockIdx.y;
    if (c >= hc) return;
    const ulong base = ((ulong)r * hc + c) * embd;
    const float* kp = key + base;
    const float* qp = query + base;
    const float* vp = value + (ulong)r * embd;
    const float* wk = (const float*)(w_raw + wk_off) + (ulong)c * embd;
    const float* wq = (const float*)(w_raw + wq_off) + (ulong)c * embd;
    const float* wc = (const float*)(w_raw + wc_off) + (ulong)c * embd;

    float lsk = 0.0f, lsq = 0.0f, lsd = 0.0f, lsv = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        const float kv = kp[i];
        const float qv = qp[i];
        const float vv = vp[i];
        lsk += kv * kv;
        lsq += qv * qv;
        lsd += (kv * wk[i]) * (qv * wq[i]);
        lsv += vv * vv;
    }
    lsk = warp_sum(lsk);
    lsq = warp_sum(lsq);
    lsd = warp_sum(lsd);
    lsv = warp_sum(lsv);
    const uint wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sk[wid] = lsk; sq[wid] = lsq; sd[wid] = lsd; sv[wid] = lsv;
    }
    __syncthreads();
    if (wid == 0) {
        float rk = (threadIdx.x < 8) ? sk[threadIdx.x] : 0.0f;
        float rq = (threadIdx.x < 8) ? sq[threadIdx.x] : 0.0f;
        float rd = (threadIdx.x < 8) ? sd[threadIdx.x] : 0.0f;
        float rv = (threadIdx.x < 8) ? sv[threadIdx.x] : 0.0f;
        rk = warp_sum(rk); rq = warp_sum(rq); rd = warp_sum(rd); rv = warp_sum(rv);
        if (threadIdx.x == 0) {
            sk[0] = rk; sq[0] = rq; sd[0] = rd; sv[0] = rv;
        }
    }
    __syncthreads();
    const float inv_embd = 1.0f / (float)embd;
    const float inv_k = rsqrtf(sk[0] * inv_embd + eps);
    const float inv_q = rsqrtf(sq[0] * inv_embd + eps);
    const float s = (sd[0] * inv_k * inv_q) * rsqrtf((float)embd);
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = safe_sigmoid(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    const float inv_g = rsqrtf((g * g * sv[0]) * inv_embd + eps);
    float* gp = gated + base;
    float* np = normed + base;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        const float gv = vp[i] * g;
        gp[i] = gv;
        np[i] = gv * inv_g * wc[i];
    }
}

// Fused res_hc += a + b followed by pre-attention rmsnorm (grid=(hc, rows), block=256).
extern "C" __global__ void __launch_bounds__(256) add_three_rmsnorm(
        float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
        uint embd, uint hc, const uchar* __restrict__ w_raw, ulong w_off,
        float* __restrict__ y, float eps) {
    __shared__ float swarp[8];
    const uint c = blockIdx.x, r = blockIdx.y;
    if (c >= hc) return;
    const ulong base = ((ulong)r * hc + c) * embd;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        const float v = dst[base + i] + a[base + i] + b[base + i];
        dst[base + i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (threadIdx.x < 8) ? swarp[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) swarp[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(swarp[0] / (float)embd + eps);
    const float* wg = (const float*)(w_raw + w_off) + (ulong)c * embd;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        y[base + i] = dst[base + i] * inv_rms * wg[i];
    }
}

// ---- Logits top-k for sampling (replaces copying all n_vocab logits to the host) ----
// One pass: block b takes [b*chunk, min(n, (b+1)*chunk)) and writes its TOPK_N best (value desc,
// index asc on ties) to out_v/out_i[b*TOPK_N..]. Non-finite values count as -inf. Run it twice:
// over the logits (idx_in = 0, so the index is the position), then over the candidates in one
// block. chunk <= TOPK_CHUNK.
#define TOPK_N 20
#define TOPK_CHUNK 4096
// Exact single-pass float4 top-k per chunk (blockDim.x = 256, grid = (ceil(n/4096), n_rows)):
// Each thread scans 16 elements once into registers and finds its local max tmax. Warp 0 computes
// the 20th largest tmax across the 256 threads as a mathematically exact lower bound `thresh`:
// at most 19*16 = 304 elements can satisfy v > thresh, so collecting v > thresh into a 512-entry
// shared buffer never overflows. Ties at v == thresh are collected when count <= 512, with an
// exact register min-index fallback if > 512 elements equal thresh. 100% bit-exact (value desc,
// index asc on ties; non-finite = -inf).
extern "C" __global__ void topk_pass(const float* __restrict__ v_in, const uint* __restrict__ idx_in, uint n,
                                     ulong in_stride, uint chunk, float* __restrict__ out_v,
                                     uint* __restrict__ out_i, ulong out_stride) {
    __shared__ float s_tmax[256];
    __shared__ float cv[512];
    __shared__ uint ci[512];
    __shared__ float s_thresh;
    __shared__ uint s_cnt, s_eq_cnt;
    __shared__ uint s_min_i[8];
    const uint row = blockIdx.y;
    v_in += (ulong)row * in_stride;
    if (idx_in) idx_in += (ulong)row * in_stride;
    out_v += (ulong)row * out_stride;
    out_i += (ulong)row * out_stride;
    const uint tid = threadIdx.x;
    const uint base = blockIdx.x * chunk;
    const uint len = base < n ? min(chunk, n - base) : 0u;
    float rv[16];
    uint ri[16];
    float tmax = NEG_INF_F;
    if (idx_in == 0 && len == 4096u && (((ulong)(v_in + base)) & 15ull) == 0ull) {
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            const uint off = j * 1024u + tid * 4u;
            const float4 q = *(const float4*)(v_in + base + off);
            const float v0 = isfinite(q.x) ? q.x : NEG_INF_F;
            const float v1 = isfinite(q.y) ? q.y : NEG_INF_F;
            const float v2 = isfinite(q.z) ? q.z : NEG_INF_F;
            const float v3 = isfinite(q.w) ? q.w : NEG_INF_F;
            rv[j * 4 + 0] = v0; ri[j * 4 + 0] = base + off + 0u;
            rv[j * 4 + 1] = v1; ri[j * 4 + 1] = base + off + 1u;
            rv[j * 4 + 2] = v2; ri[j * 4 + 2] = base + off + 2u;
            rv[j * 4 + 3] = v3; ri[j * 4 + 3] = base + off + 3u;
            tmax = fmaxf(tmax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            const uint pos = j * 256u + tid;
            if (pos < len) {
                const float v = v_in[base + pos];
                const float fv = isfinite(v) ? v : NEG_INF_F;
                rv[j] = fv;
                ri[j] = idx_in ? idx_in[base + pos] : (base + pos);
                if (fv > tmax) tmax = fv;
            } else {
                rv[j] = NEG_INF_F;
                ri[j] = 0xffffffffu;
            }
        }
    }
    s_tmax[tid] = tmax;
    if (tid == 0) { s_cnt = 0u; s_eq_cnt = 0u; }
    __syncthreads();
    if (tid < 32u) {
        float tv[8];
        #pragma unroll
        for (uint j = 0; j < 8; j++) tv[j] = s_tmax[j * 32u + tid];
        float th = NEG_INF_F;
        for (uint k = 0; k < TOPK_N; k++) {
            float bv = NEG_INF_F;
            uint bj = 0u;
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                if (tv[j] > bv) { bv = tv[j]; bj = j; }
            }
            float wv = bv;
            uint wl = tid;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
                const uint ol = __shfl_xor_sync(0xffffffffu, wl, o);
                if (ov > wv || (ov == wv && ol < wl)) { wv = ov; wl = ol; }
            }
            if (tid == wl) tv[bj] = NEG_INF_F;
            th = wv;
        }
        if (tid == 0) s_thresh = th;
    }
    __syncthreads();
    const float thresh = s_thresh;
    if (tmax > thresh) {
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (rv[j] > thresh) {
                const uint p = atomicAdd(&s_cnt, 1u);
                cv[p] = rv[j];
                ci[p] = ri[j];
            }
        }
    }
    __syncthreads();
    const uint n_gt = s_cnt;
    if (n_gt < TOPK_N && isfinite(thresh) && tmax >= thresh) {
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (rv[j] == thresh && ri[j] != 0xffffffffu) {
                const uint p = atomicAdd(&s_eq_cnt, 1u);
                if (n_gt + p < 512u) {
                    cv[n_gt + p] = rv[j];
                    ci[n_gt + p] = ri[j];
                }
            }
        }
    }
    __syncthreads();
    const uint n_eq = s_eq_cnt;
    const bool overflow = (n_gt < TOPK_N) && (n_gt + n_eq > 512u);
    const uint total = overflow ? n_gt : (n_gt + n_eq);
    const uint n_sel = overflow ? n_gt : TOPK_N;
    if (tid < 32u) {
        for (uint k = 0; k < n_sel; k++) {
            float bv = NEG_INF_F;
            uint bi = 0xffffffffu, bp = 0xffffffffu;
            for (uint i = tid; i < total; i += 32u) {
                const float v = cv[i];
                const uint ix = ci[i];
                if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; bp = i; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const uint oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const uint op = __shfl_xor_sync(0xffffffffu, bp, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (tid == 0) {
                out_v[blockIdx.x * TOPK_N + k] = bv;
                out_i[blockIdx.x * TOPK_N + k] = bi;
                if (bp < total) { cv[bp] = NEG_INF_F; ci[bp] = 0xffffffffu; }
            }
            __syncwarp();
        }
    }
    if (overflow) {
        const uint lane = tid & 31u, wid = tid >> 5;
        for (uint k = n_gt; k < TOPK_N; k++) {
            uint bi = 0xffffffffu;
            #pragma unroll
            for (uint j = 0; j < 16; j++) {
                if (rv[j] == thresh && ri[j] < bi) bi = ri[j];
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi < bi) bi = oi;
            }
            if (lane == 0) s_min_i[wid] = bi;
            __syncthreads();
            uint winner = 0xffffffffu;
            if (wid == 0) {
                uint wi = lane < 8u ? s_min_i[lane] : 0xffffffffu;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    const uint oi = __shfl_xor_sync(0xffffffffu, wi, o);
                    if (oi < wi) wi = oi;
                }
                if (lane == 0) {
                    s_min_i[0] = wi;
                    out_v[blockIdx.x * TOPK_N + k] = wi != 0xffffffffu ? thresh : NEG_INF_F;
                    out_i[blockIdx.x * TOPK_N + k] = wi;
                }
            }
            __syncthreads();
            winner = s_min_i[0];
            if (winner == 0xffffffffu) break;
            #pragma unroll
            for (uint j = 0; j < 16; j++) {
                if (ri[j] == winner) ri[j] = 0xffffffffu;
            }
        }
    }
}

// ---- Batched matvec: y_t = W x_t for NB tokens (t < NB), reading W once ----
// x_t = x + t*xs, y_t = y + t*ys (floats). Same row mapping as the single-token kernels.
// v3 layout for NB tokens: each block's 16 weights per lane are decoded once (PRMT, as in
// q6k_dot_v3) and dotted with every token's x. Per token the arithmetic is q6k_dot_v3's, in the
// same order, so each y_t is bit-identical to the single-token kernel's.
template <int NB>
__device__ __forceinline__ void q6k_dot_v3_batch(const uchar* __restrict__ row_ptr, const float* __restrict__ x,
                                                 ulong xs, uint nb, uint lane, float* acc) {
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const uint lo = ld32_a2(blk + n * 64 + l0);
        const uint hi = ld32_a2(blk + n * 64 + 32 + l0);
        const uint qh = ld32_a2(blk + 128 + n * 32 + l0);
        const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
        const float d = h2f(*(const ushort*)(blk + 208));
        const uint q1 = (lo & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u);
        const uint q2 = (hi & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u);
        const uint q3 = ((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
        const uint q4 = ((hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
        float w1[4], w2[4], w3[4], w4[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            w1[i] = q6_to_f(q1, i); w2[i] = q6_to_f(q2, i); w3[i] = q6_to_f(q3, i); w4[i] = q6_to_f(q4, i);
        }
        const float c1 = (float)sc[0], c2 = (float)sc[2], c3 = (float)sc[4], c4 = (float)sc[6];
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = x + t * xs + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            float s1 = w1[0] * x0.x, s2 = w2[0] * x1.x, s3 = w3[0] * x2.x, s4 = w4[0] * x3.x;
            s1 += w1[1] * x0.y; s2 += w2[1] * x1.y; s3 += w3[1] * x2.y; s4 += w4[1] * x3.y;
            s1 += w1[2] * x0.z; s2 += w2[2] * x1.z; s3 += w3[2] * x2.z; s4 += w4[2] * x3.z;
            s1 += w1[3] * x0.w; s2 += w2[3] * x1.w; s3 += w3[3] * x2.w; s4 += w4[3] * x3.w;
            acc[t] += d * (c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4);
        }
    }
}

template <int NB>
__device__ __forceinline__ void matvec_q6_k_batch_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    if ((((ulong)(w_raw + off)) & 1u) == 0 && (((ulong)x) & 15u) == 0 && (xs & 3u) == 0) {
        MV_ROW()
        const uint nb = cols / 256;
        float acc[NB];
        #pragma unroll
        for (int t = 0; t < NB; t++) acc[t] = 0.0f;
        q6k_dot_v3_batch<NB>(w_raw + off + (ulong)row * nb * 210, x, xs, nb, lane, acc);
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[t * ys + row] = v;
        }
        return;
    }
    if ((((ulong)x) & 7u) != 0 || (xs & 1u) != 0 || (((ulong)(w_raw + off)) & 1u) != 0) {
        for (int t = 0; t < NB; t++) matvec_q6_k_scalar_body(w_raw, x + t * xs, y + t * ys, rows, cols, off);
        return;
    }
    MV_ROW()
    const uint nb = cols / 256;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb * 210;
    const uint n = lane >> 4, l0 = (lane & 15) * 2;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    for (uint b = 0; b < nb; b++) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const float d = h2f(*(const ushort*)(blk + 208));
        const uint lo = *(const ushort*)(blk + n * 64 + l0);
        const uint hi = *(const ushort*)(blk + n * 64 + 32 + l0);
        const uint qh = *(const ushort*)(blk + 128 + n * 32 + l0);
        const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
        const float d0 = d * (float)sc[0], d1 = d * (float)sc[2], d2 = d * (float)sc[4], d3 = d * (float)sc[6];
        float w[4][2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint a0 = (lo >> (8 * i)) & 0xffu, a1 = (hi >> (8 * i)) & 0xffu, h = (qh >> (8 * i)) & 0xffu;
            w[0][i] = d0 * (float)((int)((a0 & 0xfu) | ((h & 3u) << 4)) - 32);
            w[1][i] = d1 * (float)((int)((a1 & 0xfu) | (((h >> 2) & 3u) << 4)) - 32);
            w[2][i] = d2 * (float)((int)((a0 >> 4) | (((h >> 4) & 3u) << 4)) - 32);
            w[3][i] = d3 * (float)((int)((a1 >> 4) | (((h >> 6) & 3u) << 4)) - 32);
        }
        const ulong xo = (ulong)b * 256 + n * 128 + l0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = x + t * xs + xo;
            const float2 x0 = *(const float2*)xn, x1 = *(const float2*)(xn + 32);
            const float2 x2 = *(const float2*)(xn + 64), x3 = *(const float2*)(xn + 96);
            acc[t] += w[0][0] * x0.x + w[0][1] * x0.y + w[1][0] * x1.x + w[1][1] * x1.y
                    + w[2][0] * x2.x + w[2][1] * x2.y + w[3][0] * x3.x + w[3][1] * x3.y;
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[t * ys + row] = v;
    }
}

template <int DT, int ES, int NB>
__device__ __forceinline__ void dot8_batch(const uchar* row, const float* x, ulong xs, uint c, float* acc) {
    float w[8];
    load8<DT>(row, c, w);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float4 xa = *(const float4*)(x + t * xs + c);
        const float4 xb = *(const float4*)(x + t * xs + c + 4);
        acc[t] += w[0] * xa.x + w[1] * xa.y + w[2] * xa.z + w[3] * xa.w
                + w[4] * xb.x + w[5] * xb.y + w[6] * xb.z + w[7] * xb.w;
    }
}

template <int DT, int ES, int NB>
__device__ __forceinline__ void matvec_dense_wide_batch(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    __shared__ float s_part[8][NB];
    const uint row = blockIdx.x;
    if (row >= rows) return;
    const uchar* wr = w_raw + off + (ulong)row * cols * ES;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    for (uint c = threadIdx.x * 8; c < cols; c += 256 * 8) dot8_batch<DT, ES, NB>(wr, x, xs, c, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < NB) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) tot += s_part[i][threadIdx.x];
        y[threadIdx.x * ys + row] = tot;
    }
}

template <int DT, int ES, int NB>
__device__ __forceinline__ void matvec_dense_tall_batch(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uchar* wr = w_raw + off + (ulong)row * cols * ES;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    for (uint c = lane * 8; c < cols; c += 32 * 8) dot8_batch<DT, ES, NB>(wr, x, xs, c, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[t * ys + row] = v;
    }
}

#define MVB_ARGS const uchar* __restrict__ w_raw, const float* __restrict__ x, ulong xs, float* __restrict__ y, \
                 ulong ys, uint rows, uint cols, ulong off
#define MVB_ALL(N) \
    extern "C" __global__ void matvec_q6_k_b##N(MVB_ARGS) { matvec_q6_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_f32_wide_b##N(MVB_ARGS) { matvec_dense_wide_batch<DT_F32, 4, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_f16_wide_b##N(MVB_ARGS) { matvec_dense_wide_batch<DT_F16, 2, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_bf16_wide_b##N(MVB_ARGS) { matvec_dense_wide_batch<DT_BF16, 2, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_f32_tall_b##N(MVB_ARGS) { matvec_dense_tall_batch<DT_F32, 4, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_f16_tall_b##N(MVB_ARGS) { matvec_dense_tall_batch<DT_F16, 2, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
    extern "C" __global__ void matvec_bf16_tall_b##N(MVB_ARGS) { matvec_dense_tall_batch<DT_BF16, 2, N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_ALL(2)
MVB_ALL(3)
MVB_ALL(4)
MVB_ALL(5)
MVB_ALL(6)
MVB_ALL(7)
MVB_ALL(8)
MVB_ALL(16)
MVB_ALL(32)


// ---- segmented matvec (decode, one token) ----
// One launch over up to 4 matrices stored back to back (same type and cols) that share x: rows
// [end[i-1], end[i]) are written to y[i] (from index 0). Saves launches and gives the small
// matrices a larger grid. Unused entries have end = 0xffffffff.
struct MvSegs { ulong y[4]; uint end[4]; };
// Constant indices only: dynamic indexing would put the struct in local memory (seen as a
// ~50% slowdown of large Q6_K launches on an RTX 3090).
__device__ __forceinline__ float* seg_y(const MvSegs& s, uint row) {
    if (row < s.end[0]) return (float*)s.y[0];
    if (row < s.end[1]) return (float*)s.y[1] - s.end[0];
    if (row < s.end[2]) return (float*)s.y[2] - s.end[1];
    return (float*)s.y[3] - s.end[2];
}
#define MVS_ARGS const uchar* __restrict__ w_raw, const float* __restrict__ x, MvSegs segs, \
                 uint rows, uint cols, ulong off
extern "C" __global__ void matvec_q6_k_seg(MVS_ARGS) {
    const uint row = min(blockIdx.x * 4 + (threadIdx.x >> 5), rows - 1);
    matvec_q6_k_body(w_raw, x, seg_y(segs, row), rows, cols, off);
}
#define MVS_DENSE(T, DT, ES) \
extern "C" __global__ void matvec_##T##_wide_seg(MVS_ARGS) { \
    matvec_dense_wide<DT, ES>(w_raw, x, seg_y(segs, min(blockIdx.x, rows - 1)), rows, cols, off); } \
extern "C" __global__ void matvec_##T##_tall_seg(MVS_ARGS) { \
    const uint row = min(blockIdx.x * 8 + (threadIdx.x >> 5), rows - 1); \
    matvec_dense_tall<DT, ES>(w_raw, x, seg_y(segs, row), rows, cols, off); }
MVS_DENSE(f32, DT_F32, 4)
MVS_DENSE(f16, DT_F16, 2)
MVS_DENSE(bf16, DT_BF16, 2)

// Segmented matvec for NB tokens (decode with draft rows): the segments as above, token t's x at
// x + t*xs and its y at seg_y + t*ys[i] (each segment has its own row stride). Each row runs the
// batched body (matvec_*_b<NB>), so results are bit-identical to one batched launch per matrix.
struct MvSegsB { ulong y[4]; uint end[4]; uint ys[4]; };
__device__ __forceinline__ float* segb_y(const MvSegsB& s, uint row, ulong& ys) {
    if (row < s.end[0]) { ys = s.ys[0]; return (float*)s.y[0]; }
    if (row < s.end[1]) { ys = s.ys[1]; return (float*)s.y[1] - s.end[0]; }
    if (row < s.end[2]) { ys = s.ys[2]; return (float*)s.y[2] - s.end[1]; }
    ys = s.ys[3];
    return (float*)s.y[3] - s.end[2];
}
#define MVSB_ARGS const uchar* __restrict__ w_raw, const float* __restrict__ x, ulong xs, MvSegsB segs, \
                  uint rows, uint cols, ulong off
#define MVSB_DENSE(T, DT, ES, N) \
extern "C" __global__ void matvec_##T##_wide_seg_b##N(MVSB_ARGS) { \
    ulong ys; float* y = segb_y(segs, blockIdx.x, ys); \
    matvec_dense_wide_batch<DT, ES, N>(w_raw, x, xs, y, ys, rows, cols, off); } \
extern "C" __global__ void matvec_##T##_tall_seg_b##N(MVSB_ARGS) { \
    ulong ys; float* y = segb_y(segs, blockIdx.x * 8 + (threadIdx.x >> 5), ys); \
    matvec_dense_tall_batch<DT, ES, N>(w_raw, x, xs, y, ys, rows, cols, off); }
#define MVSB_ALL(N) \
extern "C" __global__ void matvec_q6_k_seg_b##N(MVSB_ARGS) { \
    ulong ys; float* y = segb_y(segs, blockIdx.x * 4 + (threadIdx.x >> 5), ys); \
    matvec_q6_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); } \
MVSB_DENSE(f32, DT_F32, 4, N) \
MVSB_DENSE(f16, DT_F16, 2, N) \
MVSB_DENSE(bf16, DT_BF16, 2, N)
MVSB_ALL(2)
MVSB_ALL(3)
MVSB_ALL(4)

// ---- Q6_K matvec for 2-4 tokens, two rows per warp ----
// Warp p computes rows 2p and 2p+1 and reads each x float4 once for both: x costs 4 bytes per
// token for every 0.82-byte weight, so its L1 traffic, not DRAM, bounds the one-row kernel on
// the RTX 3090 from two tokens on. Per row the arithmetic is q6k_dot_v3_batch's, in the same
// order, so results equal matvec_q6_k_b<NB> bit for bit. Needs the aligned path (w_raw + off
// even, x 16-byte aligned, xs % 4 == 0): the launcher checks. 8 rows per 128-thread block.
template <int NB>
__device__ __forceinline__ void q6k_dot_v3_batch2(const uchar* __restrict__ r0, const uchar* __restrict__ r1,
        const float* __restrict__ x, ulong xs, uint nb, uint lane, float* acc0, float* acc1) {
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        float w[2][16], dd[2], c[2][4];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const uchar* blk = (r == 0 ? r0 : r1) + (ulong)b * 210;
            const uint lo = ld32_a2(blk + n * 64 + l0);
            const uint hi = ld32_a2(blk + n * 64 + 32 + l0);
            const uint qh = ld32_a2(blk + 128 + n * 32 + l0);
            const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
            dd[r] = h2f(*(const ushort*)(blk + 208));
            const uint q1 = (lo & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u);
            const uint q2 = (hi & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u);
            const uint q3 = ((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
            const uint q4 = ((hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                w[r][i] = q6_to_f(q1, i); w[r][4 + i] = q6_to_f(q2, i);
                w[r][8 + i] = q6_to_f(q3, i); w[r][12 + i] = q6_to_f(q4, i);
            }
            c[r][0] = (float)sc[0]; c[r][1] = (float)sc[2]; c[r][2] = (float)sc[4]; c[r][3] = (float)sc[6];
        }
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = x + t * xs + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const float* wr = w[r];
                float s1 = wr[0] * x0.x, s2 = wr[4] * x1.x, s3 = wr[8] * x2.x, s4 = wr[12] * x3.x;
                s1 += wr[1] * x0.y; s2 += wr[5] * x1.y; s3 += wr[9] * x2.y; s4 += wr[13] * x3.y;
                s1 += wr[2] * x0.z; s2 += wr[6] * x1.z; s3 += wr[10] * x2.z; s4 += wr[14] * x3.z;
                s1 += wr[3] * x0.w; s2 += wr[7] * x1.w; s3 += wr[11] * x2.w; s4 += wr[15] * x3.w;
                float* acc = r == 0 ? acc0 : acc1;
                acc[t] += dd[r] * (c[r][0] * s1 + c[r][1] * s2 + c[r][2] * s3 + c[r][3] * s4);
            }
        }
    }
}
// Rows ra and rb (rb == ra when ra is the last row: computed twice, written once).
template <int NB>
__device__ __forceinline__ void matvec_q6_k_r2_rows(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, uint ra, uint rb, uint cols, ulong off, float* ya, ulong ysa, float* yb, ulong ysb, bool write_b) {
    const uint lane = threadIdx.x & 31;
    const uint nb = cols / 256;
    float a0[NB], a1[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { a0[t] = 0.0f; a1[t] = 0.0f; }
    q6k_dot_v3_batch2<NB>(w_raw + off + (ulong)ra * nb * 210, w_raw + off + (ulong)rb * nb * 210, x, xs, nb, lane, a0, a1);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float va = warp_sum(a0[t]);
        const float vb = warp_sum(a1[t]);
        if (lane == 0) {
            ya[t * ysa + ra] = va;
            if (write_b) yb[t * ysb + rb] = vb;
        }
    }
}
#define MVR2_ALL(N) \
extern "C" __global__ void matvec_q6_k_r2_b##N(MVB_ARGS) { \
    const uint ra = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2; \
    if (ra >= rows) return; \
    const bool has_b = ra + 1 < rows; \
    matvec_q6_k_r2_rows<N>(w_raw, x, xs, ra, has_b ? ra + 1 : ra, cols, off, y, ys, y, ys, has_b); } \
extern "C" __global__ void matvec_q6_k_seg_r2_b##N(MVSB_ARGS) { \
    const uint ra = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2; \
    if (ra >= rows) return; \
    const bool has_b = ra + 1 < rows; \
    const uint rb = has_b ? ra + 1 : ra; \
    ulong ysa, ysb; float* ya = segb_y(segs, ra, ysa); float* yb = segb_y(segs, rb, ysb); \
    matvec_q6_k_r2_rows<N>(w_raw, x, xs, ra, rb, cols, off, ya, ysa, yb, ysb, has_b); }
MVR2_ALL(2)
MVR2_ALL(3)
MVR2_ALL(4)

// Indexed 2-rows-per-warp Q6_K matvec for script-filtered lm_head / MTP head: computes only the
// rows listed in `row_ids[0..n_ids]` into `y[t * ys + i]`, skipping non-Latin vocab rows.
#define MV_IDX_ARGS const uchar* w_raw, const float* x, ulong xs, float* y, ulong ys, \
                    const uint* row_ids, uint n_ids, uint cols, ulong off
template <int NB>
__device__ __forceinline__ void matvec_q6_k_idx_r2_body(MV_IDX_ARGS) {
    const uint ia = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (ia >= n_ids) return;
    const bool has_b = ia + 1 < n_ids;
    const uint ra = row_ids[ia];
    const uint rb = has_b ? row_ids[ia + 1] : ra;
    const uint nb = cols / 256, lane = threadIdx.x & 31;
    float a0[NB], a1[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { a0[t] = 0.0f; a1[t] = 0.0f; }
    q6k_dot_v3_batch2<NB>(w_raw + off + (ulong)ra * nb * 210, w_raw + off + (ulong)rb * nb * 210, x, xs, nb, lane, a0, a1);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float va = warp_sum(a0[t]);
        const float vb = warp_sum(a1[t]);
        if (lane == 0) {
            y[t * ys + ia] = va;
            if (has_b) y[t * ys + ia + 1] = vb;
        }
    }
}
#define MVIDX_ALL(N) \
extern "C" __global__ void matvec_q6_k_idx_r2_b##N(MV_IDX_ARGS) { \
    matvec_q6_k_idx_r2_body<N>(w_raw, x, xs, y, ys, row_ids, n_ids, cols, off); }
MVIDX_ALL(1)
MVIDX_ALL(2)
MVIDX_ALL(3)
MVIDX_ALL(4)

// Indexed 1-row-per-warp Q6_K matvec (faster on large-L2/Blackwell GPUs like RTX 5080).
template <int NB>
__device__ __forceinline__ void matvec_q6_k_idx_body(MV_IDX_ARGS) {
    const uint ia = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (ia >= n_ids) return;
    const uint ra = row_ids[ia];
    const uint nb = cols / 256, lane = threadIdx.x & 31;
    float a0[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) a0[t] = 0.0f;
    q6k_dot_v3_batch<NB>(w_raw + off + (ulong)ra * nb * 210, x, xs, nb, lane, a0);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float va = warp_sum(a0[t]);
        if (lane == 0) y[t * ys + ia] = va;
    }
}
#define MVIDX1_ALL(N) \
extern "C" __global__ void matvec_q6_k_idx_b##N(MV_IDX_ARGS) { \
    matvec_q6_k_idx_body<N>(w_raw, x, xs, y, ys, row_ids, n_ids, cols, off); }
MVIDX1_ALL(1)
MVIDX1_ALL(2)
MVIDX1_ALL(3)
MVIDX1_ALL(4)

// ---- fused hyper-connection / MoE-tail kernels (decode and small batches) ----
// Each does the work of 2-3 of the kernels above in one launch, with the same arithmetic in the
// same order, so results are bit-identical to the separate kernels.

// out[i] = (1/hc) Σ_c xn[c*embd+i] · σ(up[c*embd+i] · a), a = silu(lo·scale): silu_scale_inplace
// on `lo`, the up matvec (dense tall layout, dot8 per lane) and hc_mix_reduce in one launch.
// One warp per i (8 per 256-thread block), blockIdx.y = token row. Needs cols % 8 == 0,
// cols <= 1024 and a 16-byte aligned weight offset.
template <int DT, int ES>
__device__ __forceinline__ void hc_up_mix_body(const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ lo, float lo_scale, uint cols, const float* __restrict__ xn,
        float* __restrict__ out, uint embd, uint hc) {
    __shared__ __align__(16) float s_a[1024];
    lo += (ulong)blockIdx.y * cols; xn += (ulong)blockIdx.y * hc * embd; out += (ulong)blockIdx.y * embd;
    for (uint k = threadIdx.x; k < cols; k += blockDim.x) {
        const float v = lo[k] * lo_scale;
        s_a[k] = v * safe_sigmoid(v);
    }
    __syncthreads();
    const uint i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= embd) return;
    float acc = 0.0f;
    for (uint c = 0; c < hc; c++) {
        const ulong row = (ulong)c * embd + i;
        const uchar* wr = w_raw + w_off + row * cols * ES;
        float d = 0.0f;
        for (uint k = lane * 8; k < cols; k += 32 * 8) d += dot8<DT>(wr, s_a, k);
        d = warp_sum(d);
        acc += xn[row] * safe_sigmoid(d);
    }
    if (lane == 0) out[i] = acc / (float)hc;
}
#define HC_UP_MIX_ARGS const uchar* __restrict__ w_raw, ulong w_off, const float* __restrict__ lo, \
    float lo_scale, uint cols, const float* __restrict__ xn, float* __restrict__ out, uint embd, uint hc
extern "C" __global__ void hc_up_mix_f32(HC_UP_MIX_ARGS) { hc_up_mix_body<DT_F32, 4>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
extern "C" __global__ void hc_up_mix_f16(HC_UP_MIX_ARGS) { hc_up_mix_body<DT_F16, 2>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
extern "C" __global__ void hc_up_mix_bf16(HC_UP_MIX_ARGS) { hc_up_mix_body<DT_BF16, 2>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }

// hc_up_mix for NR (2..4) token rows in one launch: every weight row is read from memory once for
// all NR tokens (MTP verify steps). Per token the arithmetic is that of hc_up_mix_body (bit-identical).
// Fast path for hc == 4 && cols == 256 (Qwen4): loads s_a once and pipelines all 4 stream weight
// loads before warp reductions (4x MLP on global loads, 4x fewer shared reads).
template <int DT, int ES, int NR>
__device__ __forceinline__ void hc_up_mix_rows_body(const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ lo, float lo_scale, uint cols, const float* __restrict__ xn,
        float* __restrict__ out, uint embd, uint hc) {
    __shared__ __align__(16) float s_a[NR][1024];
    for (uint r = 0; r < NR; r++)
        for (uint k = threadIdx.x; k < cols; k += blockDim.x) {
            const float v = lo[(ulong)r * cols + k] * lo_scale;
            s_a[r][k] = v * safe_sigmoid(v);
        }
    __syncthreads();
    const uint i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= embd) return;
    if (hc == 4 && cols == 256) {
        const uint k = lane * 8;
        float4 xa[NR], xb[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            xa[r] = *(const float4*)(s_a[r] + k);
            xb[r] = *(const float4*)(s_a[r] + k + 4);
        }
        const ulong stride = (ulong)embd * 256 * ES;
        const uchar* w0 = w_raw + w_off + (ulong)i * 256 * ES;
        float wv0[8], wv1[8], wv2[8], wv3[8];
        load8<DT>(w0, k, wv0);
        load8<DT>(w0 + stride, k, wv1);
        load8<DT>(w0 + 2 * stride, k, wv2);
        load8<DT>(w0 + 3 * stride, k, wv3);
        float d[4][NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            d[0][r] = wv0[0] * xa[r].x + wv0[1] * xa[r].y + wv0[2] * xa[r].z + wv0[3] * xa[r].w
                    + wv0[4] * xb[r].x + wv0[5] * xb[r].y + wv0[6] * xb[r].z + wv0[7] * xb[r].w;
            d[1][r] = wv1[0] * xa[r].x + wv1[1] * xa[r].y + wv1[2] * xa[r].z + wv1[3] * xa[r].w
                    + wv1[4] * xb[r].x + wv1[5] * xb[r].y + wv1[6] * xb[r].z + wv1[7] * xb[r].w;
            d[2][r] = wv2[0] * xa[r].x + wv2[1] * xa[r].y + wv2[2] * xa[r].z + wv2[3] * xa[r].w
                    + wv2[4] * xb[r].x + wv2[5] * xb[r].y + wv2[6] * xb[r].z + wv2[7] * xb[r].w;
            d[3][r] = wv3[0] * xa[r].x + wv3[1] * xa[r].y + wv3[2] * xa[r].z + wv3[3] * xa[r].w
                    + wv3[4] * xb[r].x + wv3[5] * xb[r].y + wv3[6] * xb[r].z + wv3[7] * xb[r].w;
        }
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const ulong row = (ulong)c * embd + i;
            #pragma unroll
            for (int r = 0; r < NR; r++) {
                const float dr = warp_sum(d[c][r]);
                acc[r] += xn[(ulong)r * 4 * embd + row] * safe_sigmoid(dr);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < NR; r++) out[(ulong)r * embd + i] = acc[r] * 0.25f;
        }
        return;
    }
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    for (uint c = 0; c < hc; c++) {
        const ulong row = (ulong)c * embd + i;
        const uchar* wr = w_raw + w_off + row * cols * ES;
        float d[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) d[r] = 0.0f;
        for (uint k = lane * 8; k < cols; k += 32 * 8) {
            float wv[8];
            load8<DT>(wr, k, wv);
            #pragma unroll
            for (int r = 0; r < NR; r++) {
                // same expression as dot8, so each token's sum is bit-identical to hc_up_mix_body
                const float4 xa = *(const float4*)(s_a[r] + k);
                const float4 xb = *(const float4*)(s_a[r] + k + 4);
                d[r] += wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w
                      + wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const float dr = warp_sum(d[r]);
            acc[r] += xn[(ulong)r * hc * embd + row] * safe_sigmoid(dr);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < NR; r++) out[(ulong)r * embd + i] = acc[r] / (float)hc;
    }
}
#define HC_UP_MIX_ROWS(N) \
    extern "C" __global__ void hc_up_mix_bf16_r##N(HC_UP_MIX_ARGS) { hc_up_mix_rows_body<DT_BF16, 2, N>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); } \
    extern "C" __global__ void hc_up_mix_f16_r##N(HC_UP_MIX_ARGS) { hc_up_mix_rows_body<DT_F16, 2, N>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); } \
    extern "C" __global__ void hc_up_mix_f32_r##N(HC_UP_MIX_ARGS) { hc_up_mix_rows_body<DT_F32, 4, N>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
HC_UP_MIX_ROWS(2)
HC_UP_MIX_ROWS(3)
HC_UP_MIX_ROWS(4)

// Fused hc_up_mix for Q8_0 weights (used by Unsloth UD-Q4_K_M, UD-Q5_K_XL, Q8_0 models):
// cols % 32 == 0, cols <= 1024, w_off % 2 == 0.
__device__ __forceinline__ void load8_q8_0(const uchar* wr, uint k, float* v) {
    const uchar* blk = wr + (ulong)(k >> 5) * 34;
    const float d = h2f(*(const ushort*)blk);
    const uint q0 = ld32_a2(blk + 2 + (k & 31));
    const uint q1 = ld32_a2(blk + 6 + (k & 31));
    v[0] = (float)(i8)(q0 & 0xFFu) * d;
    v[1] = (float)(i8)((q0 >> 8) & 0xFFu) * d;
    v[2] = (float)(i8)((q0 >> 16) & 0xFFu) * d;
    v[3] = (float)(i8)(q0 >> 24) * d;
    v[4] = (float)(i8)(q1 & 0xFFu) * d;
    v[5] = (float)(i8)((q1 >> 8) & 0xFFu) * d;
    v[6] = (float)(i8)((q1 >> 16) & 0xFFu) * d;
    v[7] = (float)(i8)(q1 >> 24) * d;
}
template <int NR>
__device__ __forceinline__ void hc_up_mix_q8_0_rows_body(const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ lo, float lo_scale, uint cols, const float* __restrict__ xn,
        float* __restrict__ out, uint embd, uint hc) {
    __shared__ __align__(16) float s_a[NR][1024];
    if (NR == 1) {
        lo += (ulong)blockIdx.y * cols; xn += (ulong)blockIdx.y * hc * embd; out += (ulong)blockIdx.y * embd;
    }
    for (uint r = 0; r < NR; r++)
        for (uint k = threadIdx.x; k < cols; k += blockDim.x) {
            const float v = lo[(ulong)r * cols + k] * lo_scale;
            s_a[r][k] = v * safe_sigmoid(v);
        }
    __syncthreads();
    const uint i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= embd) return;
    const ulong row_bytes = (ulong)(cols >> 5) * 34;
    if (hc == 4 && cols == 256) {
        const uint k = lane * 8;
        float4 xa[NR], xb[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            xa[r] = *(const float4*)(s_a[r] + k);
            xb[r] = *(const float4*)(s_a[r] + k + 4);
        }
        const ulong stride = (ulong)embd * row_bytes;
        const uchar* w0 = w_raw + w_off + (ulong)i * row_bytes + (ulong)(k >> 5) * 34;
        const uint qoff = 2u + (k & 31u);
        // Issue all 4 stream Q8_0 block loads into compact uint+ushort regs (12 regs instead of 32 floats)
        // so DRAM latency overlaps while keeping register pressure low for high SM occupancy.
        const float d0 = h2f(*(const ushort*)(w0));
        const uint q0a = ld32_a2(w0 + qoff), q0b = ld32_a2(w0 + qoff + 4);
        const float d1 = h2f(*(const ushort*)(w0 + stride));
        const uint q1a = ld32_a2(w0 + stride + qoff), q1b = ld32_a2(w0 + stride + qoff + 4);
        const float d2 = h2f(*(const ushort*)(w0 + 2 * stride));
        const uint q2a = ld32_a2(w0 + 2 * stride + qoff), q2b = ld32_a2(w0 + 2 * stride + qoff + 4);
        const float d3 = h2f(*(const ushort*)(w0 + 3 * stride));
        const uint q3a = ld32_a2(w0 + 3 * stride + qoff), q3b = ld32_a2(w0 + 3 * stride + qoff + 4);
        const float ds[4] = {d0, d1, d2, d3};
        const uint qa[4] = {q0a, q1a, q2a, q3a};
        const uint qb[4] = {q0b, q1b, q2b, q3b};
        float acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) acc[r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const float w0f = (float)(i8)(qa[c] & 0xFFu), w1f = (float)(i8)((qa[c] >> 8) & 0xFFu);
            const float w2f = (float)(i8)((qa[c] >> 16) & 0xFFu), w3f = (float)(i8)(qa[c] >> 24);
            const float w4f = (float)(i8)(qb[c] & 0xFFu), w5f = (float)(i8)((qb[c] >> 8) & 0xFFu);
            const float w6f = (float)(i8)((qb[c] >> 16) & 0xFFu), w7f = (float)(i8)(qb[c] >> 24);
            const ulong row = (ulong)c * embd + i;
            #pragma unroll
            for (int r = 0; r < NR; r++) {
                const float dot = ds[c] * (w0f * xa[r].x + w1f * xa[r].y + w2f * xa[r].z + w3f * xa[r].w
                                         + w4f * xb[r].x + w5f * xb[r].y + w6f * xb[r].z + w7f * xb[r].w);
                const float dr = warp_sum(dot);
                acc[r] += xn[(ulong)r * 4 * embd + row] * safe_sigmoid(dr);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < NR; r++) out[(ulong)r * embd + i] = acc[r] * 0.25f;
        }
        return;
    }
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++) acc[r] = 0.0f;
    for (uint c = 0; c < hc; c++) {
        const ulong row = (ulong)c * embd + i;
        const uchar* wr = w_raw + w_off + row * row_bytes;
        float d[NR];
        #pragma unroll
        for (int r = 0; r < NR; r++) d[r] = 0.0f;
        for (uint k = lane * 8; k < cols; k += 32 * 8) {
            float wv[8];
            load8_q8_0(wr, k, wv);
            #pragma unroll
            for (int r = 0; r < NR; r++) {
                const float4 xa = *(const float4*)(s_a[r] + k);
                const float4 xb = *(const float4*)(s_a[r] + k + 4);
                d[r] += wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w
                      + wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < NR; r++) {
            const float dr = warp_sum(d[r]);
            acc[r] += xn[(ulong)r * hc * embd + row] * safe_sigmoid(dr);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < NR; r++) out[(ulong)r * embd + i] = acc[r] / (float)hc;
    }
}
extern "C" __global__ void hc_up_mix_q8_0(HC_UP_MIX_ARGS) { hc_up_mix_q8_0_rows_body<1>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
extern "C" __global__ void hc_up_mix_q8_0_r2(HC_UP_MIX_ARGS) { hc_up_mix_q8_0_rows_body<2>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
extern "C" __global__ void hc_up_mix_q8_0_r3(HC_UP_MIX_ARGS) { hc_up_mix_q8_0_rows_body<3>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }
extern "C" __global__ void hc_up_mix_q8_0_r4(HC_UP_MIX_ARGS) { hc_up_mix_q8_0_rows_body<4>(w_raw, w_off, lo, lo_scale, cols, xn, out, embd, hc); }

// hc_combine_add followed by rmsnorm_grouped of the updated res_hc: block (c, row) updates
// stream c of token `row` (res += blk · 2σ(inject[c]/hc)) and writes its RMS-normed copy to y
// (weight group c). Launch with the block size rmsnorm_rows picks for group_len = embd.
extern "C" __global__ void hc_combine_rmsnorm(float* res_hc, const float* blk, const float* inject, uint embd,
                                              uint hc, const uchar* w_raw, ulong w_off, float* y, float eps) {
    __shared__ float swarp[32];
    const uint c = blockIdx.x, r = blockIdx.y;
    const ulong base = ((ulong)r * hc + c) * embd;
    blk += (ulong)r * embd;
    const float wc = 2.0f * safe_sigmoid(inject[(ulong)r * hc + c] / (float)hc);
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) {
        const float v = res_hc[base + i] + blk[i] * wc;
        res_hc[base + i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? swarp[threadIdx.x] : 0.0f;
    if (wid == 0) { tot = warp_sum(tot); if (threadIdx.x == 0) swarp[0] = tot; }
    __syncthreads();
    const float inv_rms = rsqrtf(swarp[0] / (float)embd + eps);
    const float* wg = (const float*)(w_raw + w_off) + (ulong)c * embd;
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) y[base + i] = res_hc[base + i] * inv_rms * wg[i];
}

// MoE tail of a token row (blockIdx.y): moe_out = Σ_j w_j down_j (+ ep_remote when != 0)
// (+ sh_down · σ(sh_scalar) when sh_down != 0), then res_hc[c] += moe_out · 2σ(inject[c]/hc)
// for every stream c: moe_combine, ep_add, add_sigmoid_scalar_mul and hc_combine_add in one launch.
extern "C" __global__ void moe_tail_hc(const float* down, const float* w, uint k, uint embd,
                                       const float* sh_down, const float* sh_scalar, float* moe_out,
                                       float* res_hc, const float* inject, uint hc, const float* ep_remote) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    const uint r = blockIdx.y;
    down += (ulong)r * k * embd; w += (ulong)r * k;
    float acc = 0.0f;
    for (uint j = 0; j < k; j++) acc += w[j] * down[(ulong)j * embd + i];
    if (ep_remote != 0) acc += ep_remote[(ulong)r * embd + i];
    if (sh_down != 0) acc += sh_down[(ulong)r * embd + i] * safe_sigmoid(sh_scalar[r]);
    moe_out[(ulong)r * embd + i] = acc;
    res_hc += (ulong)r * hc * embd; inject += (ulong)r * hc;
    for (uint c = 0; c < hc; c++) {
        const float wc = 2.0f * safe_sigmoid(inject[c] / (float)hc);
        res_hc[(ulong)c * embd + i] += acc * wc;
    }
}

// Fused moe_tail_hc + next-layer hc_attn rmsnorm (or output hc_head rmsnorm): grid (hc, n_rows).
// Each block handles one HC stream c of row r, accumulating down*w (+ ep_remote + shared expert),
// updating res_hc[c], and RMS-normalising res_hc[c] into y[c] without a second res_hc read.
extern "C" __global__ void moe_tail_hc_rmsnorm(const float* down, const float* w, uint k, uint embd,
                                               const float* sh_down, const float* sh_scalar,
                                               float* res_hc, const float* inject, uint hc,
                                               const uchar* norm_w, ulong norm_off, float* y, float eps,
                                               const float* ep_remote) {
    __shared__ float swarp[32];
    const uint c = blockIdx.x, r = blockIdx.y;
    const ulong base = ((ulong)r * hc + c) * embd;
    down += (ulong)r * k * embd;
    w += (ulong)r * k;
    const float sh_g = (sh_down != 0) ? safe_sigmoid(sh_scalar[r]) : 0.0f;
    const float wc = 2.0f * safe_sigmoid(inject[(ulong)r * hc + c] / (float)hc);
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) {
        float acc = 0.0f;
        for (uint j = 0; j < k; j++) acc += w[j] * down[(ulong)j * embd + i];
        if (ep_remote != 0) acc += ep_remote[(ulong)r * embd + i];
        if (sh_down != 0) acc += sh_down[(ulong)r * embd + i] * sh_g;
        const float v = res_hc[base + i] + acc * wc;
        res_hc[base + i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    float tot = (threadIdx.x < nw) ? swarp[threadIdx.x] : 0.0f;
    if (wid == 0) { tot = warp_sum(tot); if (threadIdx.x == 0) swarp[0] = tot; }
    __syncthreads();
    const float inv_rms = rsqrtf(swarp[0] / (float)embd + eps);
    const float* wg = (const float*)(norm_w + norm_off) + (ulong)c * embd;
    for (uint i = threadIdx.x; i < embd; i += blockDim.x) y[base + i] = res_hc[base + i] * inv_rms * wg[i];
}

// ---- fused Gated DeltaNet input prep (one token) ----
// Block b: depthwise_conv1d_step (+SiLU, dilation 1) of the head_dim channels of head b of
// [Q | K | V], then for Q and K heads (b < 2*n_qk_heads) the head's L2 norm (gdn_l2_norm_heads);
// block 0 also does gdn_beta_gate_prep. Launch qkv_ch / head_dim blocks of head_dim threads
// (a power of two <= 256, >= dt_len). Same arithmetic order as the separate kernels.
// (Fusing gdn_recurrent_step with gdn_norm_gated_sigmoid as one block per v-head was tried and
// dropped: 32 blocks use only 32 SMs, no faster on the 3090 and slower on the 5080.)
extern "C" __global__ void gdn_prep_conv_l2(const float* x, const float* state, float* state_out,
        const uchar* w_raw, ulong conv_off,
        float* out, uint kern, uint hist_len, uint n_qk_heads, float eps,
        float* beta, float* alpha, ulong dt_off, ulong a_off, uint dt_len) {
    __shared__ float sdata[256];
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x < dt_len) {
        const uint i = threadIdx.x;
        const float* ssm_dt = (const float*)(w_raw + dt_off);
        const float* ssm_a = (const float*)(w_raw + a_off);
        beta[i] = safe_sigmoid(beta[i]);
        alpha[i] = safe_softplus(alpha[i] + ssm_dt[i]) * ssm_a[i];
    }
    const float* st = state + (ulong)c * hist_len;
    float* so = state_out + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + conv_off) + (ulong)c * kern;
    const float x_cur = x[c];
    float sum = 0.0f;
    for (uint k = 0; k < kern; k++) {
        const uint back = kern - 1 - k;
        const float val = (back == 0) ? x_cur : st[hist_len - back];
        sum += wc[k] * val;
    }
    for (uint j = 0; j + 1 < hist_len; j++) so[j] = st[j + 1];
    if (hist_len > 0) so[hist_len - 1] = x_cur;
    float v = sum * safe_sigmoid(sum);
    if (blockIdx.x < 2 * n_qk_heads) {
        const float tot = block_sum(v * v, sdata);
        v *= rsqrtf(tot + eps);
    }
    out[c] = v;
}

// gdn_prep_conv_l2 for `gridDim.y` consecutive prompt rows of one sequence (row r = blockIdx.y,
// x / out row strides xs / os, beta / alpha row stride abs): row r's conv window takes the rows
// before it, then the state for cells before the run. The state is not written here (rows may
// read it while it would be replaced): gdn_conv_state_rows does that afterwards.
extern "C" __global__ void gdn_prep_conv_l2_rows(const float* x, ulong xs, const float* state,
        const uchar* w_raw, ulong conv_off, float* out, ulong os, uint kern, uint hist_len, uint n_qk_heads, float eps,
        float* beta, float* alpha, ulong abs, ulong dt_off, ulong a_off, uint dt_len) {
    __shared__ float sdata[256];
    const uint r = blockIdx.y;
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x < dt_len) {
        const uint i = threadIdx.x;
        const float* ssm_dt = (const float*)(w_raw + dt_off);
        const float* ssm_a = (const float*)(w_raw + a_off);
        float* br = beta + r * abs;
        float* ar = alpha + r * abs;
        br[i] = safe_sigmoid(br[i]);
        ar[i] = safe_softplus(ar[i] + ssm_dt[i]) * ssm_a[i];
    }
    const float* st = state + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + conv_off) + (ulong)c * kern;
    float sum = 0.0f;
    for (uint k = 0; k < kern; k++) {
        const uint back = kern - 1 - k;
        const float val = back <= r ? x[(ulong)(r - back) * xs + c] : st[hist_len - (back - r)];
        sum += wc[k] * val;
    }
    float v = sum * safe_sigmoid(sum);
    if (blockIdx.x < 2 * n_qk_heads) {
        const float tot = block_sum(v * v, sdata);
        v *= rsqrtf(tot + eps);
    }
    out[(ulong)r * os + c] = v;
}
// gdn_prep_conv_l2_rows for 2-4 decode / verify rows of one sequence that each keep their own
// conv state copy: row r also writes, to so.p[r], the state after its input (the hist_len inputs
// up to and including row r: the old state's tail, then rows 0..=r). Results equal one
// gdn_prep_conv_l2 per row with the state chained. No copy may alias `state`.
struct GdnStateOuts { ulong p[4]; };
extern "C" __global__ void gdn_prep_conv_l2_keep(const float* x, ulong xs, const float* state, GdnStateOuts so,
        const uchar* w_raw, ulong conv_off, float* out, ulong os, uint kern, uint hist_len, uint n_qk_heads, float eps,
        float* beta, float* alpha, ulong abs, ulong dt_off, ulong a_off, uint dt_len) {
    __shared__ float sdata[256];
    const uint r = blockIdx.y;
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x < dt_len) {
        const uint i = threadIdx.x;
        const float* ssm_dt = (const float*)(w_raw + dt_off);
        const float* ssm_a = (const float*)(w_raw + a_off);
        float* br = beta + r * abs;
        float* ar = alpha + r * abs;
        br[i] = safe_sigmoid(br[i]);
        ar[i] = safe_softplus(ar[i] + ssm_dt[i]) * ssm_a[i];
    }
    const float* st = state + (ulong)c * hist_len;
    const float* wc = (const float*)(w_raw + conv_off) + (ulong)c * kern;
    float sum = 0.0f;
    for (uint k = 0; k < kern; k++) {
        const uint back = kern - 1 - k;
        const float val = back <= r ? x[(ulong)(r - back) * xs + c] : st[hist_len - (back - r)];
        sum += wc[k] * val;
    }
    float* sr = (float*)(r == 0 ? so.p[0] : r == 1 ? so.p[1] : r == 2 ? so.p[2] : so.p[3]) + (ulong)c * hist_len;
    for (uint j = 0; j < hist_len; j++) {
        const uint idx = r + 1 + j;
        sr[j] = idx < hist_len ? st[idx] : x[(ulong)(idx - hist_len) * xs + c];
    }
    float v = sum * safe_sigmoid(sum);
    if (blockIdx.x < 2 * n_qk_heads) {
        const float tot = block_sum(v * v, sdata);
        v *= rsqrtf(tot + eps);
    }
    out[(ulong)r * os + c] = v;
}
// Conv state after `rows` >= hist_len rows: the last hist_len inputs of each channel.
extern "C" __global__ void gdn_conv_state_rows(const float* x, ulong xs, float* state_out, uint rows, uint hist_len,
                                               uint channels) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (uint j = 0; j < hist_len; j++) state_out[(ulong)c * hist_len + j] = x[(ulong)(rows - hist_len + j) * xs + c];
}

// MTP input rows: out[t][s] = [e[t] ; h[t][s]] for each of the `hc` streams of row t
// (e: [rows, embd], h: [rows, hc, embd], out: [rows, hc, 2*embd]).
extern "C" __global__ void mtp_concat_rows(const float* e, const float* h, float* out, uint embd, uint hc,
                                           uint rows) {
    const ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    const ulong per_row = (ulong)hc * 2 * embd;
    if (i >= per_row * rows) return;
    const ulong t = i / per_row, r = i % per_row;
    const uint s = (uint)(r / (2 * embd)), j = (uint)(r % (2 * embd));
    out[i] = j < embd ? e[t * embd + j] : h[(t * hc + s) * embd + (j - embd)];
}

// Routed experts of a few rows with experts shared between rows read once. A row picks distinct
// experts, so an expert has at most one pick per row: with ≤ 4 rows, ≤ 4 picks. Block (x, j)
// leaves expert sel[j] to the block of its first pick; that block computes the rows of every pick
// with one pass over the weights. Per pick the arithmetic is q6k_dot_v3's, so results equal
// matvec_q6_k_multi's (aligned path) bit for bit. Needs gridDim.y (rows × k) ≤ 32.
// One Q6_K block (half-warp lane `sub`) of a row against the NB x vectors: acc[t] += its part.
template <int NB>
__device__ __forceinline__ void q6k_dd_blk(const uchar* __restrict__ blk, const float* const* xs, uint b, uint n,
                                           uint l0, float* acc) {
    const uint lo = ld32_a2(blk + n * 64 + l0);
    const uint hi = ld32_a2(blk + n * 64 + 32 + l0);
    const uint qh = ld32_a2(blk + 128 + n * 32 + l0);
    const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
    const float d = h2f(*(const ushort*)(blk + 208));
    const uint q1 = (lo & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u);
    const uint q2 = (hi & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u);
    const uint q3 = ((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    const uint q4 = ((hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u);
    float w1[4], w2[4], w3[4], w4[4];
    #pragma unroll
    for (uint i = 0; i < 4; i++) {
        w1[i] = q6_to_f(q1, i); w2[i] = q6_to_f(q2, i); w3[i] = q6_to_f(q3, i); w4[i] = q6_to_f(q4, i);
    }
    const float c1 = (float)sc[0], c2 = (float)sc[2], c3 = (float)sc[4], c4 = (float)sc[6];
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float* xn = xs[t] + b * 256 + n * 128 + l0;
        const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
        const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
        float s1 = w1[0] * x0.x, s2 = w2[0] * x1.x, s3 = w3[0] * x2.x, s4 = w4[0] * x3.x;
        s1 += w1[1] * x0.y; s2 += w2[1] * x1.y; s3 += w3[1] * x2.y; s4 += w4[1] * x3.y;
        s1 += w1[2] * x0.z; s2 += w2[2] * x1.z; s3 += w3[2] * x2.z; s4 += w4[2] * x3.z;
        s1 += w1[3] * x0.w; s2 += w2[3] * x1.w; s3 += w3[3] * x2.w; s4 += w4[3] * x3.w;
        acc[t] += d * (c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4);
    }
}

template <int NB>
__device__ __forceinline__ void q6k_dd_picks(uint mask, const float* x, ulong x_stride, uint x_group, uint* js,
                                             const float** xs) {
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        js[t] = __ffs(mask) - 1;
        mask &= mask - 1;
        xs[t] = x + (ulong)(js[t] / x_group) * x_stride;
    }
}

template <int NB>
__device__ __forceinline__ void q6k_dd_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint rows, uint cols, ulong off,
        uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    const uchar* row_ptr = w + off + (ulong)row * nb * 210;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) q6k_dd_blk<NB>(row_ptr + (ulong)b * 210, xs, b, n, l0, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)js[t] * y_stride + row] = v;
    }
}

// Gate and up rows of the same picks in one pass, then swiglu_separate's math into hidden:
// hidden[j*ff + row] for each pick j. Issues both gate and up block loads together and reads
// each x vector once for both (2x MLP on weights, 2x fewer L1 loads on x); bit-identical to q6k_dd_rows.
template <int NB>
__device__ __forceinline__ void q6k_dd_gu_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off,
        float limit, uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    const uchar* g_ptr = w + g_off + (ulong)row * nb * 210;
    const uchar* u_ptr = w + u_off + (ulong)row * nb * 210;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    float ag[NB], au[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* gb = g_ptr + (ulong)b * 210;
        const uchar* ub = u_ptr + (ulong)b * 210;
        // Issue both gate and up weight loads before unpacking so DRAM latency overlaps.
        const uint glo = ld32_a2(gb + n * 64 + l0), ghi = ld32_a2(gb + n * 64 + 32 + l0);
        const uint gqh = ld32_a2(gb + 128 + n * 32 + l0);
        const i8* gsc = (const i8*)(gb + 192 + n * 8 + (l0 >> 4));
        const float gd = h2f(*(const ushort*)(gb + 208));
        const uint ulo = ld32_a2(ub + n * 64 + l0), uhi = ld32_a2(ub + n * 64 + 32 + l0);
        const uint uqh = ld32_a2(ub + 128 + n * 32 + l0);
        const i8* usc = (const i8*)(ub + 192 + n * 8 + (l0 >> 4));
        const float ud = h2f(*(const ushort*)(ub + 208));

        const uint gq1 = (glo & 0x0F0F0F0Fu) | ((gqh << 4) & 0x30303030u);
        const uint gq2 = (ghi & 0x0F0F0F0Fu) | ((gqh << 2) & 0x30303030u);
        const uint gq3 = ((glo >> 4) & 0x0F0F0F0Fu) | (gqh & 0x30303030u);
        const uint gq4 = ((ghi >> 4) & 0x0F0F0F0Fu) | ((gqh >> 2) & 0x30303030u);
        const uint uq1 = (ulo & 0x0F0F0F0Fu) | ((uqh << 4) & 0x30303030u);
        const uint uq2 = (uhi & 0x0F0F0F0Fu) | ((uqh << 2) & 0x30303030u);
        const uint uq3 = ((ulo >> 4) & 0x0F0F0F0Fu) | (uqh & 0x30303030u);
        const uint uq4 = ((uhi >> 4) & 0x0F0F0F0Fu) | ((uqh >> 2) & 0x30303030u);

        const float gc1 = (float)gsc[0], gc2 = (float)gsc[2], gc3 = (float)gsc[4], gc4 = (float)gsc[6];
        const float uc1 = (float)usc[0], uc2 = (float)usc[2], uc3 = (float)usc[4], uc4 = (float)usc[6];
        // Unpack 4 weights at a time instead of materializing float gw[16] + uw[16] (saves ~28 regs/thread!).
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            float gs1 = q6_to_f(gq1, 0) * x0.x + q6_to_f(gq1, 1) * x0.y + q6_to_f(gq1, 2) * x0.z + q6_to_f(gq1, 3) * x0.w;
            float gs2 = q6_to_f(gq2, 0) * x1.x + q6_to_f(gq2, 1) * x1.y + q6_to_f(gq2, 2) * x1.z + q6_to_f(gq2, 3) * x1.w;
            float gs3 = q6_to_f(gq3, 0) * x2.x + q6_to_f(gq3, 1) * x2.y + q6_to_f(gq3, 2) * x2.z + q6_to_f(gq3, 3) * x2.w;
            float gs4 = q6_to_f(gq4, 0) * x3.x + q6_to_f(gq4, 1) * x3.y + q6_to_f(gq4, 2) * x3.z + q6_to_f(gq4, 3) * x3.w;
            ag[t] += gd * (gc1 * gs1 + gc2 * gs2 + gc3 * gs3 + gc4 * gs4);

            float us1 = q6_to_f(uq1, 0) * x0.x + q6_to_f(uq1, 1) * x0.y + q6_to_f(uq1, 2) * x0.z + q6_to_f(uq1, 3) * x0.w;
            float us2 = q6_to_f(uq2, 0) * x1.x + q6_to_f(uq2, 1) * x1.y + q6_to_f(uq2, 2) * x1.z + q6_to_f(uq2, 3) * x1.w;
            float us3 = q6_to_f(uq3, 0) * x2.x + q6_to_f(uq3, 1) * x2.y + q6_to_f(uq3, 2) * x2.z + q6_to_f(uq3, 3) * x2.w;
            float us4 = q6_to_f(uq4, 0) * x3.x + q6_to_f(uq4, 1) * x3.y + q6_to_f(uq4, 2) * x3.z + q6_to_f(uq4, 3) * x3.w;
            au[t] += ud * (uc1 * us1 + uc2 * us2 + uc3 * us3 + uc4 * us4);
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            float s = silu_clamped(g);
            if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
            hidden[(ulong)js[t] * ff + row] = s * u;
        }
    }
}

__device__ __noinline__ void q6k_dd_fallback(const uchar* w, const float* x, ulong x_stride, uint x_group,
        float* y, ulong y_stride, uint rows, uint cols, ulong off, uint mask) {
    for (; mask; mask &= mask - 1) {
        const uint j = __ffs(mask) - 1;
        matvec_q6_k_body(w, x + (ulong)(j / x_group) * x_stride, y + (ulong)j * y_stride, rows, cols, off);
    }
}

// Shared expert riding along a routed launch: the last blockIdx.y slice runs it for every row
// t < n_rows with x_t = x + t*x_stride, y_t = y + t*y_stride (sum order as for a routed pick).
struct DdShared { ulong w; ulong off; ulong x; ulong y; ulong x_stride; ulong y_stride; uint n_rows; };

template <int MAXU>
__device__ __forceinline__ void q6k_multi_dd_body(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        const uchar* sw = (const uchar*)sh->w;
        const float* sx = (const float*)sh->x;
        float* sy = (float*)sh->y;
        if (sh->n_rows == 1) q6k_dd_rows<1>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else if (MAXU == 2 || sh->n_rows == 2) q6k_dd_rows<2>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else if (sh->n_rows == 3) q6k_dd_rows<MAXU == 2 ? 2 : 3>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else q6k_dd_rows<MAXU>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        return;
    }
    // One load per lane, then the pick mask of this block's expert by ballot.
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) y[(ulong)(__ffs(mask) - 1) * y_stride + row] = 0.0f;
        return;
    }
    bool aligned = (((ulong)(w + off)) & 1u) == 0 && (((ulong)x) & 15u) == 0 && (x_stride & 3u) == 0;
    if (!aligned) {
        q6k_dd_fallback(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask);
        return;
    }
    const uint m = __popc(mask);
    if (m == 1) q6k_dd_rows<1>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else if (MAXU == 2 || m == 2) q6k_dd_rows<2>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else if (m == 3) q6k_dd_rows<MAXU == 2 ? 2 : 3>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else q6k_dd_rows<MAXU>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
}

// 2 rows (MTP verify with one draft): at most 2 picks per expert, fewer registers.
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2(MVM_ARGS) {
    q6k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group);
}

extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd(MVM_ARGS) {
    q6k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group);
}

// 2-rows-per-warp down projection for few-row MoE (cols=512, nb=2): issues both rows' weight
// loads back-to-back (2x DRAM MLP) and reads each x vector once for both rows.
template <int NB>
__device__ __forceinline__ void q6k_dd_rows_r2(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint rows, uint cols, ulong off,
        uint mask, uint row0, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    const ulong row_bytes = (ulong)nb * 210;
    const bool has1 = (row0 + 1) < rows;
    const uchar* p0 = w + off + (ulong)row0 * row_bytes;
    const uchar* p1 = has1 ? (p0 + row_bytes) : p0;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    float a0[NB], a1[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { a0[t] = 0.0f; a1[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* b0 = p0 + (ulong)b * 210;
        const uchar* b1 = p1 + (ulong)b * 210;
        // Issue both rows' weight loads together to double DRAM MLP on short-K (cols=512, nb=2).
        const uint lo0 = ld32_a2(b0 + n * 64 + l0), hi0 = ld32_a2(b0 + n * 64 + 32 + l0);
        const uint qh0 = ld32_a2(b0 + 128 + n * 32 + l0);
        const i8* sc0 = (const i8*)(b0 + 192 + n * 8 + (l0 >> 4));
        const float d0 = h2f(*(const ushort*)(b0 + 208));
        const uint lo1 = ld32_a2(b1 + n * 64 + l0), hi1 = ld32_a2(b1 + n * 64 + 32 + l0);
        const uint qh1 = ld32_a2(b1 + 128 + n * 32 + l0);
        const i8* sc1 = (const i8*)(b1 + 192 + n * 8 + (l0 >> 4));
        const float d1 = h2f(*(const ushort*)(b1 + 208));

        const uint q0_1 = (lo0 & 0x0F0F0F0Fu) | ((qh0 << 4) & 0x30303030u);
        const uint q0_2 = (hi0 & 0x0F0F0F0Fu) | ((qh0 << 2) & 0x30303030u);
        const uint q0_3 = ((lo0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u);
        const uint q0_4 = ((hi0 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> 2) & 0x30303030u);
        const uint q1_1 = (lo1 & 0x0F0F0F0Fu) | ((qh1 << 4) & 0x30303030u);
        const uint q1_2 = (hi1 & 0x0F0F0F0Fu) | ((qh1 << 2) & 0x30303030u);
        const uint q1_3 = ((lo1 >> 4) & 0x0F0F0F0Fu) | (qh1 & 0x30303030u);
        const uint q1_4 = ((hi1 >> 4) & 0x0F0F0F0Fu) | ((qh1 >> 2) & 0x30303030u);
        const float c0_1 = (float)sc0[0], c0_2 = (float)sc0[2], c0_3 = (float)sc0[4], c0_4 = (float)sc0[6];
        const float c1_1 = (float)sc1[0], c1_2 = (float)sc1[2], c1_3 = (float)sc1[4], c1_4 = (float)sc1[6];
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            float s1 = q6_to_f(q0_1, 0) * x0.x + q6_to_f(q0_1, 1) * x0.y + q6_to_f(q0_1, 2) * x0.z + q6_to_f(q0_1, 3) * x0.w;
            float s2 = q6_to_f(q0_2, 0) * x1.x + q6_to_f(q0_2, 1) * x1.y + q6_to_f(q0_2, 2) * x1.z + q6_to_f(q0_2, 3) * x1.w;
            float s3 = q6_to_f(q0_3, 0) * x2.x + q6_to_f(q0_3, 1) * x2.y + q6_to_f(q0_3, 2) * x2.z + q6_to_f(q0_3, 3) * x2.w;
            float s4 = q6_to_f(q0_4, 0) * x3.x + q6_to_f(q0_4, 1) * x3.y + q6_to_f(q0_4, 2) * x3.z + q6_to_f(q0_4, 3) * x3.w;
            a0[t] += d0 * (c0_1 * s1 + c0_2 * s2 + c0_3 * s3 + c0_4 * s4);

            float t1 = q6_to_f(q1_1, 0) * x0.x + q6_to_f(q1_1, 1) * x0.y + q6_to_f(q1_1, 2) * x0.z + q6_to_f(q1_1, 3) * x0.w;
            float t2 = q6_to_f(q1_2, 0) * x1.x + q6_to_f(q1_2, 1) * x1.y + q6_to_f(q1_2, 2) * x1.z + q6_to_f(q1_2, 3) * x1.w;
            float t3 = q6_to_f(q1_3, 0) * x2.x + q6_to_f(q1_3, 1) * x2.y + q6_to_f(q1_3, 2) * x2.z + q6_to_f(q1_3, 3) * x2.w;
            float t4 = q6_to_f(q1_4, 0) * x3.x + q6_to_f(q1_4, 1) * x3.y + q6_to_f(q1_4, 2) * x3.z + q6_to_f(q1_4, 3) * x3.w;
            a1[t] += d1 * (c1_1 * t1 + c1_2 * t2 + c1_3 * t3 + c1_4 * t4);
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v0 = warp_sum(a0[t]);
        const float v1 = warp_sum(a1[t]);
        if (lane == 0) {
            y[(ulong)js[t] * y_stride + row0] = v0;
            if (has1) y[(ulong)js[t] * y_stride + row0 + 1] = v1;
        }
    }
}

template <int MAXU>
__device__ __forceinline__ void q6k_multi_dd_body_r2(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        const uchar* sw = (const uchar*)sh->w;
        const float* sx = (const float*)sh->x;
        float* sy = (float*)sh->y;
        if (sh->n_rows == 1) q6k_dd_rows_r2<1>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else if (MAXU == 2 || sh->n_rows == 2) q6k_dd_rows_r2<2>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else if (sh->n_rows == 3) q6k_dd_rows_r2<MAXU == 2 ? 2 : 3>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        else q6k_dd_rows_r2<MAXU>(sw, sx, sh->x_stride, 1, sy, sh->y_stride, rows, cols, sh->off, m, row, lane);
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) {
            const ulong base_y = (ulong)(__ffs(mask) - 1) * y_stride + row;
            y[base_y] = 0.0f;
            if (row + 1 < rows) y[base_y + 1] = 0.0f;
        }
        return;
    }
    const uint m = __popc(mask);
    if (m == 1) q6k_dd_rows_r2<1>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else if (MAXU == 2 || m == 2) q6k_dd_rows_r2<2>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else if (m == 3) q6k_dd_rows_r2<MAXU == 2 ? 2 : 3>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
    else q6k_dd_rows_r2<MAXU>(w, x, x_stride, x_group, y, y_stride, rows, cols, off, mask, row, lane);
}

// Down projections with the shared expert's as an extra blockIdx.y slice (aligned only).
#define DD_SH_ARGS ulong sh_w, ulong sh_off, ulong sh_x, ulong sh_y, ulong sh_xs, ulong sh_ys, uint sh_n
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q6k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2_sh_r2(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q6k_multi_dd_body_r2<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2_r2(MVM_ARGS) {
    q6k_multi_dd_body_r2<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q6k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}

// Shared expert's gate/up (+ swiglu, no clamp) as the last blockIdx.y slice of the gu launch:
// mid[t*ff + row] for each row t < n_rows (x_t = x + t*x_stride).
struct DdGuShared { ulong w; ulong g_off; ulong u_off; ulong mid; uint n_rows; };

// Split gate/up experts + swiglu_separate in one launch (2..MAXU rows, aligned weights and x only:
// the host checks x and the offsets, slots are separate allocations). Grid (ff/4, rows*k).
template <int MAXU>
__device__ __forceinline__ void q6k_multi_dd_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const float* __restrict__ x, ulong x_stride, uint x_group,
        float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        const DdGuShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= ff) return;
        const uint m = (1u << sh->n_rows) - 1u, n = sh->n_rows;
        const uchar* sw = (const uchar*)sh->w;
        float* sm = (float*)sh->mid;
        if (n == 1) q6k_dd_gu_rows<1>(sw, x, x_stride, 1, sm, ff, cols, sh->g_off, sh->u_off, 0.0f, m, row, lane);
        else if (MAXU == 2 || n == 2) q6k_dd_gu_rows<2>(sw, x, x_stride, 1, sm, ff, cols, sh->g_off, sh->u_off, 0.0f, m, row, lane);
        else if (n == 3) q6k_dd_gu_rows<MAXU == 2 ? 2 : 3>(sw, x, x_stride, 1, sm, ff, cols, sh->g_off, sh->u_off, 0.0f, m, row, lane);
        else q6k_dd_gu_rows<MAXU>(sw, x, x_stride, 1, sm, ff, cols, sh->g_off, sh->u_off, 0.0f, m, row, lane);
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= ff) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) hidden[(ulong)(__ffs(mask) - 1) * ff + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    if (m == 1) q6k_dd_gu_rows<1>(w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane);
    else if (MAXU == 2 || m == 2) q6k_dd_gu_rows<2>(w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane);
    else if (m == 3) q6k_dd_gu_rows<MAXU == 2 ? 2 : 3>(w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane);
    else q6k_dd_gu_rows<MAXU>(w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane);
}

#define DD_GU_ARGS const ulong* __restrict__ table, uint table_base, const uint* __restrict__ sel, \
    const float* __restrict__ x, ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, \
    ulong g_off, ulong u_off, float limit
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2_gu(DD_GU_ARGS) {
    q6k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd_gu(DD_GU_ARGS) {
    q6k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit);
}
#define DD_GU_SH_ARGS ulong sh_w, ulong sh_g, ulong sh_u, ulong sh_mid, uint sh_n
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd2_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q6k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q6_k_multi_dd_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q6k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}

// ---- Q4_K: the Q6_K v3 lane layout for 144-byte blocks (d, dmin, 12 scale bytes, 128 qs) ----
// Half-warp lane `sub` (n = sub >> 3, l0 = (sub & 7) * 4) takes the 16 weights at
// n*128 + l0 + {0..3} + {0, 32, 64, 96} of a 256-block, as the Q6_K kernels do: qs bytes
// 16 + 2n*32 + l0 (low nibbles: +0, high: +32) and 16 + (2n+1)*32 + l0 (+64, +96), sub-blocks
// 4n..4n+3. Weights are decoded once to f32 (d*sc*q - dmin*m) and dotted with every x vector.
// Needs a 2-byte aligned row base, a 16-byte aligned x and cols % 256 == 0 (the host checks).
__device__ __forceinline__ float q4_to_f(uint q, uint i) {
    return __int_as_float(__byte_perm(q, 0x4B000000u, i | 0x7540u)) - 8388608.0f;
}
// The 16 weights of lane (n, l0) in block `blk`: w[g*4 + i] for groups g = 0..3 (x offsets +0, +32, +64, +96).
__device__ __forceinline__ void q4k_dec(const uchar* __restrict__ blk, uint n, uint l0, float* w) {
    const float d = h2f(*(const ushort*)blk), dmin = h2f(*(const ushort*)(blk + 2));
    const uint s0 = ld32_a2(blk + 4), s1 = ld32_a2(blk + 8), s2 = ld32_a2(blk + 12);
    // get_scale_min_k4 for sub-blocks 4n + k (k = 0..3), all four lanes of a byte word at once.
    const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
    const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
    const uint a = ld32_a2(blk + 16 + n * 64 + l0), b = ld32_a2(blk + 16 + n * 64 + 32 + l0);
    const uint q[4] = {a & 0x0F0F0F0Fu, (a >> 4) & 0x0F0F0F0Fu, b & 0x0F0F0F0Fu, (b >> 4) & 0x0F0F0F0Fu};
    #pragma unroll
    for (uint g = 0; g < 4; g++) {
        const float dl = d * (float)((sc >> (8 * g)) & 0xFFu), ml = dmin * (float)((mn >> (8 * g)) & 0xFFu);
        #pragma unroll
        for (uint i = 0; i < 4; i++) w[g * 4 + i] = fmaf(dl, q4_to_f(q[g], i), -ml);
    }
}
template <int NB>
__device__ __forceinline__ void q4k_dot_blk(const float* w, const float* const* xs, uint off, float* acc) {
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float* xn = xs[t] + off;
        const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
        const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
        float s1 = w[0] * x0.x, s2 = w[4] * x1.x, s3 = w[8] * x2.x, s4 = w[12] * x3.x;
        s1 = fmaf(w[1], x0.y, s1); s2 = fmaf(w[5], x1.y, s2); s3 = fmaf(w[9], x2.y, s3); s4 = fmaf(w[13], x3.y, s4);
        s1 = fmaf(w[2], x0.z, s1); s2 = fmaf(w[6], x1.z, s2); s3 = fmaf(w[10], x2.z, s3); s4 = fmaf(w[14], x3.z, s4);
        s1 = fmaf(w[3], x0.w, s1); s2 = fmaf(w[7], x1.w, s2); s3 = fmaf(w[11], x2.w, s3); s4 = fmaf(w[15], x3.w, s4);
        acc[t] += (s1 + s2) + (s3 + s4);
    }
}
// Per-lane partial dots of one Q4_K row with NB x vectors (factored d/dmin, no w[16] array).
template <int NB>
__device__ __forceinline__ void q4k_row(const uchar* __restrict__ row_ptr, const float* const* xs, uint nb,
                                        uint lane, float* acc) {
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* blk = row_ptr + (ulong)b * 144;
        const float d = h2f(*(const ushort*)blk), dmin = h2f(*(const ushort*)(blk + 2));
        const uint s0 = ld32_a2(blk + 4), s1 = ld32_a2(blk + 8), s2 = ld32_a2(blk + 12);
        const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
        const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
        const uint a = ld32_a2(blk + 16 + n * 64 + l0), c = ld32_a2(blk + 16 + n * 64 + 32 + l0);
        const uint q0 = a & 0x0F0F0F0Fu, q1 = (a >> 4) & 0x0F0F0F0Fu;
        const uint q2 = c & 0x0F0F0F0Fu, q3 = (c >> 4) & 0x0F0F0F0Fu;
        const float sc0 = q4_to_f(sc, 0), sc1 = q4_to_f(sc, 1), sc2 = q4_to_f(sc, 2), sc3 = q4_to_f(sc, 3);
        const float mn0 = q4_to_f(mn, 0), mn1 = q4_to_f(mn, 1), mn2 = q4_to_f(mn, 2), mn3 = q4_to_f(mn, 3);
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            const float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
            const float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
            const float sx2 = (x2.x + x2.y) + (x2.z + x2.w);
            const float sx3 = (x3.x + x3.y) + (x3.z + x3.w);
            float p0 = q4_to_f(q0, 0) * x0.x + q4_to_f(q0, 1) * x0.y + q4_to_f(q0, 2) * x0.z + q4_to_f(q0, 3) * x0.w;
            float p1 = q4_to_f(q1, 0) * x1.x + q4_to_f(q1, 1) * x1.y + q4_to_f(q1, 2) * x1.z + q4_to_f(q1, 3) * x1.w;
            float p2 = q4_to_f(q2, 0) * x2.x + q4_to_f(q2, 1) * x2.y + q4_to_f(q2, 2) * x2.z + q4_to_f(q2, 3) * x2.w;
            float p3 = q4_to_f(q3, 0) * x3.x + q4_to_f(q3, 1) * x3.y + q4_to_f(q3, 2) * x3.z + q4_to_f(q3, 3) * x3.w;
            const float pos = sc0 * p0 + sc1 * p1 + sc2 * p2 + sc3 * p3;
            const float neg = mn0 * sx0 + mn1 * sx1 + mn2 * sx2 + mn3 * sx3;
            acc[t] += fmaf(d, pos, -dmin * neg);
        }
    }
}

extern "C" __global__ void matvec_q4_k(MV_ARGS) {
    MV_ROW()
    const uint nb = cols / 256;
    const float* xs[1] = {x};
    float a[1] = {0.0f};
    q4k_row<1>(w_raw + off + (ulong)row * nb * 144, xs, nb, lane, a);
    float acc = a[0];
    MV_FINISH()
}
extern "C" __global__ void matvec_q4_k_seg(MVS_ARGS) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb = cols / 256;
    const float* xs[1] = {x};
    float a[1] = {0.0f};
    q4k_row<1>(w_raw + off + (ulong)row * nb * 144, xs, nb, lane, a);
    const float v = warp_sum(a[0]);
    if (lane == 0) seg_y(segs, row)[row] = v;
}
template <int NB>
__device__ __forceinline__ void matvec_q4_k_batch_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    MV_ROW()
    const uint nb = cols / 256;
    const float* xv[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xv[t] = x + t * xs; acc[t] = 0.0f; }
    q4k_row<NB>(w_raw + off + (ulong)row * nb * 144, xv, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[t * ys + row] = v;
    }
}
#define MVB_Q4K(N) \
    extern "C" __global__ void matvec_q4_k_b##N(MVB_ARGS) { matvec_q4_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_Q4K(2)
MVB_Q4K(3)
MVB_Q4K(4)
MVB_Q4K(5)
MVB_Q4K(6)
MVB_Q4K(7)
MVB_Q4K(8)
MVB_Q4K(16)
MVB_Q4K(32)
template <int NB>
__device__ __forceinline__ void matvec_q4_k_idx_body(MV_IDX_ARGS) {
    const uint ia = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (ia >= n_ids) return;
    const uint ra = row_ids[ia];
    const uint nb = cols / 256, lane = threadIdx.x & 31;
    const float* xv[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xv[t] = x + (ulong)t * xs; acc[t] = 0.0f; }
    q4k_row<NB>(w_raw + off + (ulong)ra * nb * 144, xv, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)t * ys + ia] = v;
    }
}
#define MVIDX_Q4K(N) \
    extern "C" __global__ void matvec_q4_k_idx_b##N(MV_IDX_ARGS) { matvec_q4_k_idx_body<N>(w_raw, x, xs, y, ys, row_ids, n_ids, cols, off); }
MVIDX_Q4K(1) MVIDX_Q4K(2) MVIDX_Q4K(3) MVIDX_Q4K(4)
#define MVSB_Q4K(N) \
    extern "C" __global__ void matvec_q4_k_seg_b##N(MVSB_ARGS) { \
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5); \
        ulong ys; float* y = segb_y(segs, min(row, rows - 1), ys); \
        matvec_q4_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVSB_Q4K(2)
MVSB_Q4K(3)
MVSB_Q4K(4)

// Routed Q4_K experts, few rows, each expert read once for all its picks (as q6k_multi_dd_body).
template <int NB>
__device__ __forceinline__ void q4k_dd_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint cols, ulong off,
        uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    q4k_row<NB>(w + off + (ulong)row * nb * 144, xs, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)js[t] * y_stride + row] = v;
    }
}
template <int NB>
__device__ __forceinline__ void q4k_dd_gu_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off,
        float limit, uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    const uchar* g_ptr = w + g_off + (ulong)row * nb * 144;
    const uchar* u_ptr = w + u_off + (ulong)row * nb * 144;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    float ag[NB], au[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* gb = g_ptr + (ulong)b * 144;
        const uchar* ub = u_ptr + (ulong)b * 144;
        // Issue both gate and up weight loads back-to-back to overlap DRAM latency.
        const float gd = h2f(*(const ushort*)gb), gdmin = h2f(*(const ushort*)(gb + 2));
        const uint gs0 = ld32_a2(gb + 4), gs1 = ld32_a2(gb + 8), gs2 = ld32_a2(gb + 12);
        const uint ga = ld32_a2(gb + 16 + n * 64 + l0), gc = ld32_a2(gb + 16 + n * 64 + 32 + l0);
        const float ud = h2f(*(const ushort*)ub), udmin = h2f(*(const ushort*)(ub + 2));
        const uint us0 = ld32_a2(ub + 4), us1 = ld32_a2(ub + 8), us2 = ld32_a2(ub + 12);
        const uint ua = ld32_a2(ub + 16 + n * 64 + l0), uc = ld32_a2(ub + 16 + n * 64 + 32 + l0);

        const uint gsc = n == 0 ? (gs0 & 0x3F3F3F3Fu) : ((gs2 & 0x0F0F0F0Fu) | ((gs0 >> 2) & 0x30303030u));
        const uint gmn = n == 0 ? (gs1 & 0x3F3F3F3Fu) : (((gs2 >> 4) & 0x0F0F0F0Fu) | ((gs1 >> 2) & 0x30303030u));
        const uint usc = n == 0 ? (us0 & 0x3F3F3F3Fu) : ((us2 & 0x0F0F0F0Fu) | ((us0 >> 2) & 0x30303030u));
        const uint umn = n == 0 ? (us1 & 0x3F3F3F3Fu) : (((us2 >> 4) & 0x0F0F0F0Fu) | ((us1 >> 2) & 0x30303030u));

        const uint gq0 = ga & 0x0F0F0F0Fu, gq1 = (ga >> 4) & 0x0F0F0F0Fu;
        const uint gq2 = gc & 0x0F0F0F0Fu, gq3 = (gc >> 4) & 0x0F0F0F0Fu;
        const uint uq0 = ua & 0x0F0F0F0Fu, uq1 = (ua >> 4) & 0x0F0F0F0Fu;
        const uint uq2 = uc & 0x0F0F0F0Fu, uq3 = (uc >> 4) & 0x0F0F0F0Fu;

        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            const float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
            const float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
            const float sx2 = (x2.x + x2.y) + (x2.z + x2.w);
            const float sx3 = (x3.x + x3.y) + (x3.z + x3.w);

            float gp0 = q4_to_f(gq0, 0) * x0.x + q4_to_f(gq0, 1) * x0.y + q4_to_f(gq0, 2) * x0.z + q4_to_f(gq0, 3) * x0.w;
            float gp1 = q4_to_f(gq1, 0) * x1.x + q4_to_f(gq1, 1) * x1.y + q4_to_f(gq1, 2) * x1.z + q4_to_f(gq1, 3) * x1.w;
            float gp2 = q4_to_f(gq2, 0) * x2.x + q4_to_f(gq2, 1) * x2.y + q4_to_f(gq2, 2) * x2.z + q4_to_f(gq2, 3) * x2.w;
            float gp3 = q4_to_f(gq3, 0) * x3.x + q4_to_f(gq3, 1) * x3.y + q4_to_f(gq3, 2) * x3.z + q4_to_f(gq3, 3) * x3.w;
            ag[t] += fmaf(gd, q4_to_f(gsc, 0) * gp0 + q4_to_f(gsc, 1) * gp1 + q4_to_f(gsc, 2) * gp2 + q4_to_f(gsc, 3) * gp3,
                          -gdmin * (q4_to_f(gmn, 0) * sx0 + q4_to_f(gmn, 1) * sx1 + q4_to_f(gmn, 2) * sx2 + q4_to_f(gmn, 3) * sx3));

            float up0 = q4_to_f(uq0, 0) * x0.x + q4_to_f(uq0, 1) * x0.y + q4_to_f(uq0, 2) * x0.z + q4_to_f(uq0, 3) * x0.w;
            float up1 = q4_to_f(uq1, 0) * x1.x + q4_to_f(uq1, 1) * x1.y + q4_to_f(uq1, 2) * x1.z + q4_to_f(uq1, 3) * x1.w;
            float up2 = q4_to_f(uq2, 0) * x2.x + q4_to_f(uq2, 1) * x2.y + q4_to_f(uq2, 2) * x2.z + q4_to_f(uq2, 3) * x2.w;
            float up3 = q4_to_f(uq3, 0) * x3.x + q4_to_f(uq3, 1) * x3.y + q4_to_f(uq3, 2) * x3.z + q4_to_f(uq3, 3) * x3.w;
            au[t] += fmaf(ud, q4_to_f(usc, 0) * up0 + q4_to_f(usc, 1) * up1 + q4_to_f(usc, 2) * up2 + q4_to_f(usc, 3) * up3,
                          -udmin * (q4_to_f(umn, 0) * sx0 + q4_to_f(umn, 1) * sx1 + q4_to_f(umn, 2) * sx2 + q4_to_f(umn, 3) * sx3));
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            float s = silu_clamped(g);
            if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
            hidden[(ulong)js[t] * ff + row] = s * u;
        }
    }
}

#define Q4K_DISPATCH(FN, M, ...) \
    if ((M) == 1) FN<1>(__VA_ARGS__); \
    else if (MAXU == 2 || (M) == 2) FN<2>(__VA_ARGS__); \
    else if ((M) == 3) FN<MAXU == 2 ? 2 : 3>(__VA_ARGS__); \
    else FN<MAXU>(__VA_ARGS__);

template <int MAXU>
__device__ __forceinline__ void q4k_multi_dd_body(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q4k_dd_rows, sh->n_rows, (const uchar*)sh->w, (const float*)sh->x, sh->x_stride, 1,
                     (float*)sh->y, sh->y_stride, cols, sh->off, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) y[(ulong)(__ffs(mask) - 1) * y_stride + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q4k_dd_rows, m, w, x, x_stride, x_group, y, y_stride, cols, off, mask, row, lane)
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd2(MVM_ARGS) {
    q4k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd(MVM_ARGS) {
    q4k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd2_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q4k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q4k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}

template <int MAXU>
__device__ __forceinline__ void q4k_multi_dd_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const float* __restrict__ x, ulong x_stride, uint x_group,
        float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        const DdGuShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= ff) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q4k_dd_gu_rows, sh->n_rows, (const uchar*)sh->w, x, x_stride, 1, (float*)sh->mid, ff, cols,
                     sh->g_off, sh->u_off, 0.0f, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= ff) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) hidden[(ulong)(__ffs(mask) - 1) * ff + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q4k_dd_gu_rows, m, w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane)
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd2_gu(DD_GU_ARGS) {
    q4k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd_gu(DD_GU_ARGS) {
    q4k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd2_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q4k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_multi_dd_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q4k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}

// ---- Q5_K tuned decode / batched / segmented / fused routed-expert kernels (176 B / 256) ----
__device__ __forceinline__ void q5k_dec(const uchar* __restrict__ blk, uint n, uint l0, float* w) {
    const float d = h2f(*(const ushort*)blk), dmin = h2f(*(const ushort*)(blk + 2));
    const uint s0 = ld32_a2(blk + 4), s1 = ld32_a2(blk + 8), s2 = ld32_a2(blk + 12);
    const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
    const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
    const uint h = ld32_a2(blk + 16 + l0);
    const uint a = ld32_a2(blk + 48 + n * 64 + l0), b = ld32_a2(blk + 48 + n * 64 + 32 + l0);
    const uint base_j = 4 * n;
    const uint q[4] = {
        (a & 0x0F0F0F0Fu) | (((h >> (base_j + 0)) & 0x01010101u) << 4),
        ((a >> 4) & 0x0F0F0F0Fu) | (((h >> (base_j + 1)) & 0x01010101u) << 4),
        (b & 0x0F0F0F0Fu) | (((h >> (base_j + 2)) & 0x01010101u) << 4),
        ((b >> 4) & 0x0F0F0F0Fu) | (((h >> (base_j + 3)) & 0x01010101u) << 4),
    };
    #pragma unroll
    for (uint g = 0; g < 4; g++) {
        const float dl = d * (float)((sc >> (8 * g)) & 0xFFu), ml = dmin * (float)((mn >> (8 * g)) & 0xFFu);
        #pragma unroll
        for (uint i = 0; i < 4; i++) w[g * 4 + i] = fmaf(dl, q4_to_f(q[g], i), -ml);
    }
}
// Per-lane partial dots of one Q5_K row with NB x vectors (factored d/dmin, no w[16] array).
template <int NB>
__device__ __forceinline__ void q5k_row(const uchar* __restrict__ row_ptr, const float* const* xs, uint nb,
                                        uint lane, float* acc) {
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    const uint base_j = 4 * n;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* blk = row_ptr + (ulong)b * 176;
        const float d = h2f(*(const ushort*)blk), dmin = h2f(*(const ushort*)(blk + 2));
        const uint s0 = ld32_a2(blk + 4), s1 = ld32_a2(blk + 8), s2 = ld32_a2(blk + 12);
        const uint h = ld32_a2(blk + 16 + l0);
        const uint a = ld32_a2(blk + 48 + n * 64 + l0), c = ld32_a2(blk + 48 + n * 64 + 32 + l0);
        const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
        const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
        const uint q0 = (a & 0x0F0F0F0Fu) | (((h >> (base_j + 0)) & 0x01010101u) << 4);
        const uint q1 = ((a >> 4) & 0x0F0F0F0Fu) | (((h >> (base_j + 1)) & 0x01010101u) << 4);
        const uint q2 = (c & 0x0F0F0F0Fu) | (((h >> (base_j + 2)) & 0x01010101u) << 4);
        const uint q3 = ((c >> 4) & 0x0F0F0F0Fu) | (((h >> (base_j + 3)) & 0x01010101u) << 4);
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + b * 256 + n * 128 + l0;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            const float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
            const float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
            const float sx2 = (x2.x + x2.y) + (x2.z + x2.w);
            const float sx3 = (x3.x + x3.y) + (x3.z + x3.w);
            float p0 = q4_to_f(q0, 0) * x0.x + q4_to_f(q0, 1) * x0.y + q4_to_f(q0, 2) * x0.z + q4_to_f(q0, 3) * x0.w;
            float p1 = q4_to_f(q1, 0) * x1.x + q4_to_f(q1, 1) * x1.y + q4_to_f(q1, 2) * x1.z + q4_to_f(q1, 3) * x1.w;
            float p2 = q4_to_f(q2, 0) * x2.x + q4_to_f(q2, 1) * x2.y + q4_to_f(q2, 2) * x2.z + q4_to_f(q2, 3) * x2.w;
            float p3 = q4_to_f(q3, 0) * x3.x + q4_to_f(q3, 1) * x3.y + q4_to_f(q3, 2) * x3.z + q4_to_f(q3, 3) * x3.w;
            const float pos = q4_to_f(sc, 0) * p0 + q4_to_f(sc, 1) * p1 + q4_to_f(sc, 2) * p2 + q4_to_f(sc, 3) * p3;
            const float neg = q4_to_f(mn, 0) * sx0 + q4_to_f(mn, 1) * sx1 + q4_to_f(mn, 2) * sx2 + q4_to_f(mn, 3) * sx3;
            acc[t] += fmaf(d, pos, -dmin * neg);
        }
    }
}
extern "C" __global__ void matvec_q5_k(MV_ARGS) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb = cols / 256;
    const float* xp[1] = {x};
    float acc[1] = {0.0f};
    q5k_row<1>(w_raw + off + (ulong)row * nb * 176, xp, nb, lane, acc);
    const float v = warp_sum(acc[0]);
    if (lane == 0) y[row] = v;
}
extern "C" __global__ void matvec_q5_k_seg(MVS_ARGS) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb = cols / 256;
    const float* xp[1] = {x};
    float acc[1] = {0.0f};
    q5k_row<1>(w_raw + off + (ulong)row * nb * 176, xp, nb, lane, acc);
    const float v = warp_sum(acc[0]);
    if (lane == 0) seg_y(segs, row)[row] = v;
}
template <int NB>
__device__ __forceinline__ void matvec_q5_k_batch_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb = cols / 256;
    const float* xp[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xp[t] = x + (ulong)t * xs; acc[t] = 0.0f; }
    q5k_row<NB>(w_raw + off + (ulong)row * nb * 176, xp, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)t * ys + row] = v;
    }
}
#define MVB_Q5K(N) \
    extern "C" __global__ void matvec_q5_k_b##N(MVB_ARGS) { matvec_q5_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_Q5K(2) MVB_Q5K(3) MVB_Q5K(4) MVB_Q5K(5) MVB_Q5K(6) MVB_Q5K(7) MVB_Q5K(8) MVB_Q5K(16) MVB_Q5K(32)
template <int NB>
__device__ __forceinline__ void matvec_q5_k_idx_body(MV_IDX_ARGS) {
    const uint ia = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (ia >= n_ids) return;
    const uint ra = row_ids[ia];
    const uint nb = cols / 256, lane = threadIdx.x & 31;
    const float* xp[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xp[t] = x + (ulong)t * xs; acc[t] = 0.0f; }
    q5k_row<NB>(w_raw + off + (ulong)ra * nb * 176, xp, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)t * ys + ia] = v;
    }
}
#define MVIDX_Q5K(N) \
    extern "C" __global__ void matvec_q5_k_idx_b##N(MV_IDX_ARGS) { matvec_q5_k_idx_body<N>(w_raw, x, xs, y, ys, row_ids, n_ids, cols, off); }
MVIDX_Q5K(1) MVIDX_Q5K(2) MVIDX_Q5K(3) MVIDX_Q5K(4)
#define MVSB_Q5K(N) \
    extern "C" __global__ void matvec_q5_k_seg_b##N(MVSB_ARGS) { \
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5); \
        ulong ys; float* y = segb_y(segs, min(row, rows - 1), ys); \
        matvec_q5_k_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVSB_Q5K(2) MVSB_Q5K(3) MVSB_Q5K(4)

template <int NB>
__device__ __forceinline__ void q5k_dd_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint cols, ulong off,
        uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    q5k_row<NB>(w + off + (ulong)row * nb * 176, xs, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)js[t] * y_stride + row] = v;
    }
}
template <int NB>
__device__ __forceinline__ void q5k_dd_gu_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off,
        float limit, uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    const uchar* gp = w + g_off + (ulong)row * nb * 176;
    const uchar* up = w + u_off + (ulong)row * nb * 176;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    const uint base_j = 4 * n;
    float ag[NB], au[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        const uchar* gb = gp + (ulong)b * 176;
        const uchar* ub = up + (ulong)b * 176;
        // Issue both gate and up weight loads back-to-back to overlap DRAM latency.
        const float gd = h2f(*(const ushort*)gb), gdmin = h2f(*(const ushort*)(gb + 2));
        const uint gs0 = ld32_a2(gb + 4), gs1 = ld32_a2(gb + 8), gs2 = ld32_a2(gb + 12);
        const uint gh = ld32_a2(gb + 16 + l0);
        const uint ga = ld32_a2(gb + 48 + n * 64 + l0), gc = ld32_a2(gb + 48 + n * 64 + 32 + l0);
        const float ud = h2f(*(const ushort*)ub), udmin = h2f(*(const ushort*)(ub + 2));
        const uint us0 = ld32_a2(ub + 4), us1 = ld32_a2(ub + 8), us2 = ld32_a2(ub + 12);
        const uint uh = ld32_a2(ub + 16 + l0);
        const uint ua = ld32_a2(ub + 48 + n * 64 + l0), uc = ld32_a2(ub + 48 + n * 64 + 32 + l0);

        const uint gsc = n == 0 ? (gs0 & 0x3F3F3F3Fu) : ((gs2 & 0x0F0F0F0Fu) | ((gs0 >> 2) & 0x30303030u));
        const uint gmn = n == 0 ? (gs1 & 0x3F3F3F3Fu) : (((gs2 >> 4) & 0x0F0F0F0Fu) | ((gs1 >> 2) & 0x30303030u));
        const uint usc = n == 0 ? (us0 & 0x3F3F3F3Fu) : ((us2 & 0x0F0F0F0Fu) | ((us0 >> 2) & 0x30303030u));
        const uint umn = n == 0 ? (us1 & 0x3F3F3F3Fu) : (((us2 >> 4) & 0x0F0F0F0Fu) | ((us1 >> 2) & 0x30303030u));

        const uint gq0 = (ga & 0x0F0F0F0Fu) | (((gh >> (base_j + 0)) & 0x01010101u) << 4);
        const uint gq1 = ((ga >> 4) & 0x0F0F0F0Fu) | (((gh >> (base_j + 1)) & 0x01010101u) << 4);
        const uint gq2 = (gc & 0x0F0F0F0Fu) | (((gh >> (base_j + 2)) & 0x01010101u) << 4);
        const uint gq3 = ((gc >> 4) & 0x0F0F0F0Fu) | (((gh >> (base_j + 3)) & 0x01010101u) << 4);
        const uint uq0 = (ua & 0x0F0F0F0Fu) | (((uh >> (base_j + 0)) & 0x01010101u) << 4);
        const uint uq1 = ((ua >> 4) & 0x0F0F0F0Fu) | (((uh >> (base_j + 1)) & 0x01010101u) << 4);
        const uint uq2 = (uc & 0x0F0F0F0Fu) | (((uh >> (base_j + 2)) & 0x01010101u) << 4);
        const uint uq3 = ((uc >> 4) & 0x0F0F0F0Fu) | (((uh >> (base_j + 3)) & 0x01010101u) << 4);

        const uint offx = b * 256 + n * 128 + l0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float* xn = xs[t] + offx;
            const float4 x0 = *(const float4*)(xn), x1 = *(const float4*)(xn + 32);
            const float4 x2 = *(const float4*)(xn + 64), x3 = *(const float4*)(xn + 96);
            const float sx0 = (x0.x + x0.y) + (x0.z + x0.w);
            const float sx1 = (x1.x + x1.y) + (x1.z + x1.w);
            const float sx2 = (x2.x + x2.y) + (x2.z + x2.w);
            const float sx3 = (x3.x + x3.y) + (x3.z + x3.w);

            float gp0 = q4_to_f(gq0, 0) * x0.x + q4_to_f(gq0, 1) * x0.y + q4_to_f(gq0, 2) * x0.z + q4_to_f(gq0, 3) * x0.w;
            float gp1 = q4_to_f(gq1, 0) * x1.x + q4_to_f(gq1, 1) * x1.y + q4_to_f(gq1, 2) * x1.z + q4_to_f(gq1, 3) * x1.w;
            float gp2 = q4_to_f(gq2, 0) * x2.x + q4_to_f(gq2, 1) * x2.y + q4_to_f(gq2, 2) * x2.z + q4_to_f(gq2, 3) * x2.w;
            float gp3 = q4_to_f(gq3, 0) * x3.x + q4_to_f(gq3, 1) * x3.y + q4_to_f(gq3, 2) * x3.z + q4_to_f(gq3, 3) * x3.w;
            ag[t] += fmaf(gd, q4_to_f(gsc, 0) * gp0 + q4_to_f(gsc, 1) * gp1 + q4_to_f(gsc, 2) * gp2 + q4_to_f(gsc, 3) * gp3,
                          -gdmin * (q4_to_f(gmn, 0) * sx0 + q4_to_f(gmn, 1) * sx1 + q4_to_f(gmn, 2) * sx2 + q4_to_f(gmn, 3) * sx3));

            float up0 = q4_to_f(uq0, 0) * x0.x + q4_to_f(uq0, 1) * x0.y + q4_to_f(uq0, 2) * x0.z + q4_to_f(uq0, 3) * x0.w;
            float up1 = q4_to_f(uq1, 0) * x1.x + q4_to_f(uq1, 1) * x1.y + q4_to_f(uq1, 2) * x1.z + q4_to_f(uq1, 3) * x1.w;
            float up2 = q4_to_f(uq2, 0) * x2.x + q4_to_f(uq2, 1) * x2.y + q4_to_f(uq2, 2) * x2.z + q4_to_f(uq2, 3) * x2.w;
            float up3 = q4_to_f(uq3, 0) * x3.x + q4_to_f(uq3, 1) * x3.y + q4_to_f(uq3, 2) * x3.z + q4_to_f(uq3, 3) * x3.w;
            au[t] += fmaf(ud, q4_to_f(usc, 0) * up0 + q4_to_f(usc, 1) * up1 + q4_to_f(usc, 2) * up2 + q4_to_f(usc, 3) * up3,
                          -udmin * (q4_to_f(umn, 0) * sx0 + q4_to_f(umn, 1) * sx1 + q4_to_f(umn, 2) * sx2 + q4_to_f(umn, 3) * sx3));
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            float s = silu_clamped(g);
            if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
            hidden[(ulong)js[t] * ff + row] = s * u;
        }
    }
}
template <int MAXU>
__device__ __forceinline__ void q5k_multi_dd_body(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q5k_dd_rows, sh->n_rows, (const uchar*)sh->w, (const float*)sh->x, sh->x_stride, 1,
                     (float*)sh->y, sh->y_stride, cols, sh->off, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) y[(ulong)(__ffs(mask) - 1) * y_stride + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q5k_dd_rows, m, w, x, x_stride, x_group, y, y_stride, cols, off, mask, row, lane)
}
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd2(MVM_ARGS) { q5k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd(MVM_ARGS) { q5k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd2_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q5k_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q5k_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
template <int MAXU>
__device__ __forceinline__ void q5k_multi_dd_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const float* __restrict__ x, ulong x_stride, uint x_group,
        float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        const DdGuShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= ff) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q5k_dd_gu_rows, sh->n_rows, (const uchar*)sh->w, x, x_stride, 1, (float*)sh->mid, ff, cols,
                     sh->g_off, sh->u_off, 0.0f, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= ff) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) hidden[(ulong)(__ffs(mask) - 1) * ff + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q5k_dd_gu_rows, m, w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane)
}
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd2_gu(DD_GU_ARGS) { q5k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd_gu(DD_GU_ARGS) { q5k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd2_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q5k_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}
extern "C" __global__ void __launch_bounds__(128) matvec_q5_k_multi_dd_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q5k_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}

// ---- Q8_0 tuned batched / segmented / fused routed-expert kernels (34 B / 32, cols % 128 == 0) ----
// 4 Q8_0 blocks (128 elements) per warp step: lane group g = lane >> 3 takes block b = g + 4k,
// sub-lane l0 = (lane & 7) * 4 reads 4 contiguous int8 via ld32_a2 + float4 x.
template <int NB>
__device__ __forceinline__ void q8_0_row(const uchar* __restrict__ row_ptr, const float* const* xs, uint nb32,
                                         uint lane, float* acc) {
    const uint g = lane >> 3, l0 = (lane & 7) * 4;
    #pragma unroll 2
    for (uint b = g; b < nb32; b += 4) {
        const uchar* blk = row_ptr + (ulong)b * 34;
        const float d = h2f(*(const ushort*)blk);
        const uint q = ld32_a2(blk + 2 + l0);
        const float w0 = (float)(i8)(q & 0xFFu);
        const float w1 = (float)(i8)((q >> 8) & 0xFFu);
        const float w2 = (float)(i8)((q >> 16) & 0xFFu);
        const float w3 = (float)(i8)(q >> 24);
        const uint xoff = b * 32 + l0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4 xv = *(const float4*)(xs[t] + xoff);
            acc[t] = fmaf(d, w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w, acc[t]);
        }
    }
}
extern "C" __global__ void matvec_q8_0_seg(MVS_ARGS) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb32 = cols >> 5;
    const float* xp[1] = {x};
    float acc[1] = {0.0f};
    q8_0_row<1>(w_raw + off + (ulong)row * nb32 * 34, xp, nb32, lane, acc);
    const float v = warp_sum(acc[0]);
    if (lane == 0) seg_y(segs, row)[row] = v;
}
template <int NB>
__device__ __forceinline__ void matvec_q8_0_batch_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb32 = cols >> 5;
    const float* xp[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xp[t] = x + (ulong)t * xs; acc[t] = 0.0f; }
    q8_0_row<NB>(w_raw + off + (ulong)row * nb32 * 34, xp, nb32, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)t * ys + row] = v;
    }
}
#define MVB_Q8_0(N) \
    extern "C" __global__ void matvec_q8_0_b##N(MVB_ARGS) { matvec_q8_0_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_Q8_0(2) MVB_Q8_0(3) MVB_Q8_0(4) MVB_Q8_0(5) MVB_Q8_0(6) MVB_Q8_0(7) MVB_Q8_0(8) MVB_Q8_0(16) MVB_Q8_0(32)
template <int NB>
__device__ __forceinline__ void matvec_q8_0_idx_body(MV_IDX_ARGS) {
    const uint ia = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (ia >= n_ids) return;
    const uint ra = row_ids[ia];
    const uint nb32 = cols >> 5, lane = threadIdx.x & 31;
    const float* xp[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xp[t] = x + (ulong)t * xs; acc[t] = 0.0f; }
    q8_0_row<NB>(w_raw + off + (ulong)ra * nb32 * 34, xp, nb32, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)t * ys + ia] = v;
    }
}
#define MVIDX_Q8_0(N) \
    extern "C" __global__ void matvec_q8_0_idx_b##N(MV_IDX_ARGS) { matvec_q8_0_idx_body<N>(w_raw, x, xs, y, ys, row_ids, n_ids, cols, off); }
MVIDX_Q8_0(1) MVIDX_Q8_0(2) MVIDX_Q8_0(3) MVIDX_Q8_0(4)
#define MVSB_Q8_0(N) \
    extern "C" __global__ void matvec_q8_0_seg_b##N(MVSB_ARGS) { \
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5); \
        ulong ys; float* y = segb_y(segs, min(row, rows - 1), ys); \
        matvec_q8_0_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVSB_Q8_0(2) MVSB_Q8_0(3) MVSB_Q8_0(4)

// Wide Q8_0 matvec: 1 block (256 threads = 8 warps) per output row for small-row/wide-col
// matrices (e.g. hc_*_down_inject 260x8192, router 256x2048). 32 Q8_0 blocks (1024 elems) per step.
template <int NB>
__device__ __forceinline__ void matvec_q8_0_wide_batch_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    __shared__ float s_part[8][NB];
    const uint row = blockIdx.x;
    if (row >= rows) return;
    const uint nb32 = cols >> 5;
    const uchar* row_ptr = w_raw + off + (ulong)row * nb32 * 34;
    const uint tid = threadIdx.x, b0 = tid >> 3, l0 = (tid & 7) * 4;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    #pragma unroll 2
    for (uint b = b0; b < nb32; b += 32) {
        const uchar* blk = row_ptr + (ulong)b * 34;
        const float d = h2f(*(const ushort*)blk);
        const uint q = ld32_a2(blk + 2 + l0);
        const float w0 = (float)(i8)(q & 0xFFu);
        const float w1 = (float)(i8)((q >> 8) & 0xFFu);
        const float w2 = (float)(i8)((q >> 16) & 0xFFu);
        const float w3 = (float)(i8)(q >> 24);
        const uint xoff = b * 32 + l0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4 xv = *(const float4*)(x + (ulong)t * xs + xoff);
            acc[t] = fmaf(d, w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if ((tid & 31) == 0) s_part[tid >> 5][t] = v;
    }
    __syncthreads();
    if (tid < NB) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) tot += s_part[i][tid];
        y[(ulong)tid * ys + row] = tot;
    }
}
extern "C" __global__ void matvec_q8_0_wide(MV_ARGS) {
    matvec_q8_0_wide_batch_body<1>(w_raw, x, 0, y, 0, rows, cols, off);
}
extern "C" __global__ void matvec_q8_0_wide_seg(MVS_ARGS) {
    const uint row = blockIdx.x;
    if (row >= rows) return;
    matvec_q8_0_wide_batch_body<1>(w_raw, x, 0, seg_y(segs, row), 0, rows, cols, off);
}
#define MVB_Q8_0_WIDE(N) \
    extern "C" __global__ void matvec_q8_0_wide_b##N(MVB_ARGS) { matvec_q8_0_wide_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_Q8_0_WIDE(2) MVB_Q8_0_WIDE(3) MVB_Q8_0_WIDE(4) MVB_Q8_0_WIDE(5) MVB_Q8_0_WIDE(6) MVB_Q8_0_WIDE(7) MVB_Q8_0_WIDE(8) MVB_Q8_0_WIDE(16) MVB_Q8_0_WIDE(32)
#define MVSB_Q8_0_WIDE(N) \
    extern "C" __global__ void matvec_q8_0_wide_seg_b##N(MVSB_ARGS) { \
        const uint row = blockIdx.x; \
        if (row >= rows) return; \
        ulong ys; float* y = segb_y(segs, row, ys); \
        matvec_q8_0_wide_batch_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVSB_Q8_0_WIDE(2) MVSB_Q8_0_WIDE(3) MVSB_Q8_0_WIDE(4)

template <int NB>
__device__ __forceinline__ void q8_0_dd_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint cols, ulong off,
        uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb32 = cols >> 5;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    q8_0_row<NB>(w + off + (ulong)row * nb32 * 34, xs, nb32, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)js[t] * y_stride + row] = v;
    }
}
template <int NB>
__device__ __forceinline__ void q8_0_dd_gu_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off,
        float limit, uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb32 = cols >> 5;
    const uchar* gp = w + g_off + (ulong)row * nb32 * 34;
    const uchar* up = w + u_off + (ulong)row * nb32 * 34;
    const uint g = lane >> 3, l0 = (lane & 7) * 4;
    float ag[NB], au[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = g; b < nb32; b += 4) {
        const uchar* gb = gp + (ulong)b * 34;
        const uchar* ub = up + (ulong)b * 34;
        const float gd = h2f(*(const ushort*)gb), ud = h2f(*(const ushort*)ub);
        const uint gq = ld32_a2(gb + 2 + l0), uq = ld32_a2(ub + 2 + l0);
        const float gw0 = (float)(i8)(gq & 0xFFu), gw1 = (float)(i8)((gq >> 8) & 0xFFu);
        const float gw2 = (float)(i8)((gq >> 16) & 0xFFu), gw3 = (float)(i8)(gq >> 24);
        const float uw0 = (float)(i8)(uq & 0xFFu), uw1 = (float)(i8)((uq >> 8) & 0xFFu);
        const float uw2 = (float)(i8)((uq >> 16) & 0xFFu), uw3 = (float)(i8)(uq >> 24);
        const uint xoff = b * 32 + l0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4 xv = *(const float4*)(xs[t] + xoff);
            ag[t] = fmaf(gd, gw0 * xv.x + gw1 * xv.y + gw2 * xv.z + gw3 * xv.w, ag[t]);
            au[t] = fmaf(ud, uw0 * xv.x + uw1 * xv.y + uw2 * xv.z + uw3 * xv.w, au[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float gv = warp_sum(ag[t]);
        float uv = warp_sum(au[t]);
        if (lane == 0) {
            float s = silu_clamped(gv);
            if (limit > 0.0f) { uv = fminf(fmaxf(uv, -limit), limit); s = fminf(s, limit); }
            hidden[(ulong)js[t] * ff + row] = s * uv;
        }
    }
}
template <int MAXU>
__device__ __forceinline__ void q8_0_multi_dd_body(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q8_0_dd_rows, sh->n_rows, (const uchar*)sh->w, (const float*)sh->x, sh->x_stride, 1,
                     (float*)sh->y, sh->y_stride, cols, sh->off, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) y[(ulong)(__ffs(mask) - 1) * y_stride + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q8_0_dd_rows, m, w, x, x_stride, x_group, y, y_stride, cols, off, mask, row, lane)
}
extern "C" __global__ void matvec_q8_0_multi_dd2(MVM_ARGS) { q8_0_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void matvec_q8_0_multi_dd(MVM_ARGS) { q8_0_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void matvec_q8_0_multi_dd2_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q8_0_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void matvec_q8_0_multi_dd_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    q8_0_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
template <int MAXU>
__device__ __forceinline__ void q8_0_multi_dd_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const float* __restrict__ x, ulong x_stride, uint x_group,
        float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        const DdGuShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= ff) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(q8_0_dd_gu_rows, sh->n_rows, (const uchar*)sh->w, x, x_stride, 1, (float*)sh->mid, ff, cols,
                     sh->g_off, sh->u_off, 0.0f, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= ff) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) hidden[(ulong)(__ffs(mask) - 1) * ff + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(q8_0_dd_gu_rows, m, w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane)
}
extern "C" __global__ void matvec_q8_0_multi_dd2_gu(DD_GU_ARGS) { q8_0_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void matvec_q8_0_multi_dd_gu(DD_GU_ARGS) { q8_0_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void matvec_q8_0_multi_dd2_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q8_0_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}
extern "C" __global__ void matvec_q8_0_multi_dd_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    q8_0_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}

// Q4_K matrices of one 256-block per row (cols == 256, e.g. hc_*_up [8192 x 256]): a half-warp
// per row, 8 rows per 128-thread block. Lane sub of the half-warp takes the same 16 weights as
// in q4k_row, so per x vector the arithmetic equals the warp kernels' up to the final sum order.
template <int NB>
__device__ __forceinline__ void matvec_q4_k_hw_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, ulong off) {
    const uint row = blockIdx.x * 8 + (threadIdx.x >> 4), sub = threadIdx.x & 15;
    const uint n = sub >> 3, l0 = (sub & 7) * 4;
    const bool live = row < rows;
    const float* xv[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xv[t] = x + t * xs; acc[t] = 0.0f; }
    if (live) {
        float w[16];
        q4k_dec(w_raw + off + (ulong)row * 144, n, l0, w);
        q4k_dot_blk<NB>(w, xv, n * 128 + l0, acc);
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        float v = acc[t];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (live && sub == 0) y[t * ys + row] = v;
    }
}

// Q4_K matrices with few, long rows (e.g. hc_*_down_inject [260 x 8192]): one row per 256-thread
// block, its 256-blocks spread over the 8 warps (two per warp step), block-wide sum.
template <int NB>
__device__ __forceinline__ void matvec_q4_k_split_body(const uchar* __restrict__ w_raw, const float* __restrict__ x,
        ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    __shared__ float part[8][NB];
    const uint row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint nb = cols / 256, sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    const uchar* rp = w_raw + off + (ulong)row * nb * 144;
    const float* xv[NB];
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xv[t] = x + t * xs; acc[t] = 0.0f; }
    #pragma unroll 2
    for (uint b = warp * 2 + (lane >> 4); b < nb; b += 16) {
        float w[16];
        q4k_dec(rp + (ulong)b * 144, n, l0, w);
        q4k_dot_blk<NB>(w, xv, b * 256 + n * 128 + l0, acc);
    }
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < NB) {
        const uint t = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) s += part[k][t];
        y[t * ys + row] = s;
    }
}
#define MVB_Q4K_SHAPES(N) \
    extern "C" __global__ void __launch_bounds__(128) matvec_q4_k_hw_b##N(MVB_ARGS) { \
        matvec_q4_k_hw_body<N>(w_raw, x, xs, y, ys, rows, off); } \
    extern "C" __global__ void __launch_bounds__(256) matvec_q4_k_split_b##N(MVB_ARGS) { \
        matvec_q4_k_split_body<N>(w_raw, x, xs, y, ys, rows, cols, off); }
MVB_Q4K_SHAPES(1)
MVB_Q4K_SHAPES(2)
MVB_Q4K_SHAPES(3)
MVB_Q4K_SHAPES(4)
MVB_Q4K_SHAPES(5)
MVB_Q4K_SHAPES(6)
MVB_Q4K_SHAPES(7)
MVB_Q4K_SHAPES(8)
MVB_Q4K_SHAPES(16)
MVB_Q4K_SHAPES(32)


// FP32 GEMM for prompt batches (router / shared-expert gate, kept full FP32 precision):
// y[t*ys + r] = sum_k w[r][k] * x[t*xs + k]. Tile 32 rows x 32 tokens x 32 k, 128 threads, each
// 4 rows x 2 tokens; every output adds k in order. Needs cols % 4 == 0, 16-byte aligned w/x rows.
extern "C" __global__ void __launch_bounds__(128) mm_f32_simt(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    __shared__ float Ws[32][33];
    __shared__ float Xs[32][33];
    const float* w = (const float*)(w_raw + off);
    const uint tid = threadIdx.x, r0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    const uint tx = tid & 7, ty = tid >> 3;
    float acc[4][2] = {};
    for (uint kb = 0; kb < cols; kb += 32) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint i = tid + h * 128, lr = i >> 3, kq = (i & 7) * 4;
            const uint r = r0 + lr, t = t0 + lr, k = kb + kq;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
            if (r < rows && k < cols) a = *(const float4*)(w + (ulong)r * cols + k);
            if (t < ntok && k < cols) b = *(const float4*)(x + (ulong)t * xs + k);
            Ws[kq][lr] = a.x; Ws[kq + 1][lr] = a.y; Ws[kq + 2][lr] = a.z; Ws[kq + 3][lr] = a.w;
            Xs[kq][lr] = b.x; Xs[kq + 1][lr] = b.y; Xs[kq + 2][lr] = b.z; Xs[kq + 3][lr] = b.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float wv[4], xv[2];
            #pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = Ws[k][tx * 4 + i];
            xv[0] = Xs[k][ty * 2]; xv[1] = Xs[k][ty * 2 + 1];
            #pragma unroll
            for (int i = 0; i < 4; i++) { acc[i][0] = fmaf(wv[i], xv[0], acc[i][0]); acc[i][1] = fmaf(wv[i], xv[1], acc[i][1]); }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        const uint t = t0 + ty * 2 + j;
        if (t >= ntok) continue;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint r = r0 + tx * 4 + i;
            if (r < rows) y[(ulong)t * ys + r] = acc[i][j];
        }
    }
}

// Larger exact FP32 GEMM (64 rows x 64 tokens, BK = 16, 256 threads = 16x16, 4x4 register tile):
// conflict-free stride-1 shared loads, float4 prefetch, exact k-order accumulation.
extern "C" __global__ void __launch_bounds__(256) mm_f32_simt_64x64(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    __shared__ float Ws[16][65];
    __shared__ float Xs[16][65];
    const float* w = (const float*)(w_raw + off);
    const uint tid = threadIdx.x, r0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
    const uint tx = tid & 15, ty = tid >> 4;
    const uint lr = tid >> 2, kq = (tid & 3) * 4;
    const uint gr = r0 + lr, gt = t0 + lr;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    float4 a = (gr < rows && kq < cols) ? *(const float4*)(w + (ulong)gr * cols + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b = (gt < ntok && kq < cols) ? *(const float4*)(x + (ulong)gt * xs + kq) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += 16) {
        Ws[kq][lr] = a.x; Ws[kq + 1][lr] = a.y; Ws[kq + 2][lr] = a.z; Ws[kq + 3][lr] = a.w;
        Xs[kq][lr] = b.x; Xs[kq + 1][lr] = b.y; Xs[kq + 2][lr] = b.z; Xs[kq + 3][lr] = b.w;
        __syncthreads();
        if (kb + 16 < cols) {
            const uint kn = kb + 16 + kq;
            a = (gr < rows && kn < cols) ? *(const float4*)(w + (ulong)gr * cols + kn) : make_float4(0.f, 0.f, 0.f, 0.f);
            b = (gt < ntok && kn < cols) ? *(const float4*)(x + (ulong)gt * xs + kn) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            float wv[4], xv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) wv[i] = Ws[k][tx + i * 16];
            #pragma unroll
            for (int j = 0; j < 4; j++) xv[j] = Xs[k][ty + j * 16];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(wv[i], xv[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint t = t0 + ty + j * 16;
        if (t >= ntok) continue;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint r = r0 + tx + i * 16;
            if (r < rows) y[(ulong)t * ys + r] = acc[i][j];
        }
    }
}

// Fast exact FP32 matmul for thin weight matrices (rows <= 8, e.g. shared-expert gate_inp rows=1):
// one 128-thread block per (tok_group=4, row) so all SMs stay busy even at rows=1.
extern "C" __global__ void __launch_bounds__(128) mm_f32_simt_thin(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    const uint r = blockIdx.y;
    const uint t = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    if (r >= rows || t >= ntok) return;
    const float* wr = (const float*)(w_raw + off) + (ulong)r * cols;
    const float* xr = x + (ulong)t * xs;
    float acc = 0.0f;
    for (uint k = lane * 4; k < cols; k += 128) {
        const float4 wv = *(const float4*)(wr + k);
        const float4 xv = *(const float4*)(xr + k);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(ulong)t * ys + r] = acc;
}

// ---- IQ4_XS fused multi-expert deduplicated decode kernels ----
__device__ const signed char iq4xs_kvalues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <int NB>
__device__ __forceinline__ void iq4xs_row(const uchar* __restrict__ row_ptr, const float* const* xs,
                                          uint nb, uint lane, float* acc) {
    const uint ib = lane >> 2;          // sub-block 0..7 (32 elems each)
    const uint r0 = (lane & 3) * 4;     // 0, 4, 8, 12 within the 16-byte sub-block
    const uint sh_l = 4u * (ib & 1u);
    const uint sh_h = 2u * ib;
    const uint sl_off = 4u + (ib >> 1);
    const uint qs_off = 8u + 16u * ib + r0;
    for (uint b = 0; b < nb; b++) {
        const uchar* blk = row_ptr + (ulong)b * 136;
        const float d = h2f(*(const ushort*)blk);
        const uint scales_h = (uint)(*(const ushort*)(blk + 2));
        const uint ls = (((uint)blk[sl_off] >> sh_l) & 15u) | (((scales_h >> sh_h) & 3u) << 4);
        const float dl = d * (float)((int)ls - 32);
        const uint q = ld32_a2(blk + qs_off);
        const float wl0 = (float)iq4xs_kvalues[q & 15u];
        const float wl1 = (float)iq4xs_kvalues[(q >> 8) & 15u];
        const float wl2 = (float)iq4xs_kvalues[(q >> 16) & 15u];
        const float wl3 = (float)iq4xs_kvalues[(q >> 24) & 15u];
        const float wh0 = (float)iq4xs_kvalues[(q >> 4) & 15u];
        const float wh1 = (float)iq4xs_kvalues[(q >> 12) & 15u];
        const float wh2 = (float)iq4xs_kvalues[(q >> 20) & 15u];
        const float wh3 = (float)iq4xs_kvalues[(q >> 28) & 15u];
        const uint base_k = b * 256u + ib * 32u + r0;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4 xl = *(const float4*)(xs[t] + base_k);
            const float4 xh = *(const float4*)(xs[t] + base_k + 16u);
            const float s = wl0 * xl.x + wl1 * xl.y + wl2 * xl.z + wl3 * xl.w
                          + wh0 * xh.x + wh1 * xh.y + wh2 * xh.z + wh3 * xh.w;
            acc[t] = fmaf(dl, s, acc[t]);
        }
    }
}

template <int NB>
__device__ __forceinline__ void iq4xs_dd_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ y, ulong y_stride, uint cols, ulong off,
        uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0.0f;
    iq4xs_row<NB>(w + off + (ulong)row * nb * 136, xs, nb, lane, acc);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(ulong)js[t] * y_stride + row] = v;
    }
}

template <int NB>
__device__ __forceinline__ void iq4xs_dd_gu_rows(const uchar* __restrict__ w, const float* __restrict__ x,
        ulong x_stride, uint x_group, float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off,
        float limit, uint mask, uint row, uint lane) {
    uint js[NB];
    const float* xs[NB];
    q6k_dd_picks<NB>(mask, x, x_stride, x_group, js, xs);
    const uint nb = cols / 256;
    float ag[NB], au[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    iq4xs_row<NB>(w + g_off + (ulong)row * nb * 136, xs, nb, lane, ag);
    iq4xs_row<NB>(w + u_off + (ulong)row * nb * 136, xs, nb, lane, au);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float g = warp_sum(ag[t]);
        float u = warp_sum(au[t]);
        if (lane == 0) {
            float s = silu_clamped(g);
            if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
            hidden[(ulong)js[t] * ff + row] = s * u;
        }
    }
}

template <int MAXU>
__device__ __forceinline__ void iq4xs_multi_dd_body(MVM_ARGS, const DdShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(iq4xs_dd_rows, sh->n_rows, (const uchar*)sh->w, (const float*)sh->x, sh->x_stride, 1,
                     (float*)sh->y, sh->y_stride, cols, sh->off, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) y[(ulong)(__ffs(mask) - 1) * y_stride + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(iq4xs_dd_rows, m, w, x, x_stride, x_group, y, y_stride, cols, off, mask, row, lane)
}
extern "C" __global__ void matvec_iq4_xs_multi_dd2(MVM_ARGS) { iq4xs_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void matvec_iq4_xs_multi_dd(MVM_ARGS) { iq4xs_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group); }
extern "C" __global__ void matvec_iq4_xs_multi_dd2_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    iq4xs_multi_dd_body<2>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}
extern "C" __global__ void matvec_iq4_xs_multi_dd_sh(MVM_ARGS, DD_SH_ARGS) {
    const DdShared sh = {sh_w, sh_off, sh_x, sh_y, sh_xs, sh_ys, sh_n};
    iq4xs_multi_dd_body<4>(table, table_base, sel, x, x_stride, y, y_stride, rows, cols, off, x_group, &sh);
}

template <int MAXU>
__device__ __forceinline__ void iq4xs_multi_dd_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const float* __restrict__ x, ulong x_stride, uint x_group,
        float* __restrict__ hidden, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        const DdGuShared* sh = nullptr) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (sh ? 1u : 0u);
    if (sh && j == pairs) {
        const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= ff) return;
        const uint m = (1u << sh->n_rows) - 1u;
        Q4K_DISPATCH(iq4xs_dd_gu_rows, sh->n_rows, (const uchar*)sh->w, x, x_stride, 1, (float*)sh->mid, ff, cols,
                     sh->g_off, sh->u_off, 0.0f, m, row, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= ff) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) for (; mask; mask &= mask - 1) hidden[(ulong)(__ffs(mask) - 1) * ff + row] = 0.0f;
        return;
    }
    const uint m = __popc(mask);
    Q4K_DISPATCH(iq4xs_dd_gu_rows, m, w, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, mask, row, lane)
}
extern "C" __global__ void matvec_iq4_xs_multi_dd2_gu(DD_GU_ARGS) { iq4xs_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void matvec_iq4_xs_multi_dd_gu(DD_GU_ARGS) { iq4xs_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit); }
extern "C" __global__ void matvec_iq4_xs_multi_dd2_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    iq4xs_multi_dd_gu_body<2>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}
extern "C" __global__ void matvec_iq4_xs_multi_dd_gu_sh(DD_GU_ARGS, DD_GU_SH_ARGS) {
    const DdGuShared sh = {sh_w, sh_g, sh_u, sh_mid, sh_n};
    iq4xs_multi_dd_gu_body<4>(table, table_base, sel, x, x_stride, x_group, hidden, ff, cols, g_off, u_off, limit, &sh);
}

// ============================================================================
// Gemma 4 MoE (26B-A4B) CUDA kernels
// ============================================================================

extern "C" __global__ void geglu_fused_multi(const float* gate_up, float* out, uint half_len, uint pairs) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint total = half_len * pairs;
    if (idx >= total) return;
    uint j = idx / half_len;
    uint i = idx - j * half_len;
    float g = gate_up[(ulong)j * 2 * half_len + i];
    float u = gate_up[(ulong)j * 2 * half_len + half_len + i];
    out[idx] = gelu_tanh(g) * u;
}

extern "C" __global__ void router_topk_softmax_scale(const float* logits, const float* scale, uint n, uint k,
                                                     uint* out_idx, float* out_w) {
    const float* row = logits + (ulong)blockIdx.x * n;
    uint* oi = out_idx + (ulong)blockIdx.x * k;
    float* ow = out_w + (ulong)blockIdx.x * k;
    router_topk_softmax_reg(row, n, k, oi, ow);
    if (threadIdx.x < k && scale != 0) {
        ow[threadIdx.x] *= scale[oi[threadIdx.x]];
    }
}

extern "C" __global__ void __launch_bounds__(256) gemma4_rmsnorm_scaled(
        const float* __restrict__ x, const uchar* __restrict__ w_raw, ulong w_off,
        float* __restrict__ y, uint len, float eps, float scale) {
    __shared__ float swarp[8];
    const uint r = blockIdx.x;
    const float* xr = x + (ulong)r * len;
    float* yr = y + (ulong)r * len;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < len; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (threadIdx.x < 8) ? swarp[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) swarp[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(swarp[0] / (float)len + eps) * scale;
    const float* w = (w_raw != 0) ? (const float*)(w_raw + w_off) : (const float*)0;
    for (uint i = threadIdx.x; i < len; i += 256) {
        yr[i] = xr[i] * inv_rms * (w ? w[i] : 1.0f);
    }
}

extern "C" __global__ void __launch_bounds__(256) gemma4_head_norm_rope(
        float* __restrict__ vec, const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ freq_factors, uint n_heads, uint head_dim,
        uint pos0_arg, const uint* __restrict__ d_pos, float rope_base, float eps, uint apply_rope) {
    __shared__ float swarp[8];
    const uint h = blockIdx.x;
    const uint r = blockIdx.y;
    if (h >= n_heads) return;
    const uint pos0 = (d_pos != 0) ? *d_pos : pos0_arg;
    float* hp = vec + ((ulong)r * n_heads + h) * head_dim;
    float ss = 0.0f;
    for (uint i = threadIdx.x; i < head_dim; i += 256) {
        const float v = hp[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    const uint wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (threadIdx.x < 8) ? swarp[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) swarp[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(swarp[0] / (float)head_dim + eps);
    const float* w = (w_raw != 0) ? (const float*)(w_raw + w_off) : (const float*)0;
    for (uint i = threadIdx.x; i < head_dim; i += 256) {
        hp[i] = hp[i] * inv_rms * (w ? w[i] : 1.0f);
    }
    if (apply_rope != 0) {
        __syncthreads();
        const uint half_d = head_dim >> 1;
        const float pos = (float)(pos0 + r);
        for (uint i = threadIdx.x; i < half_d; i += 256) {
            const float ff = (freq_factors != 0) ? freq_factors[i] : 1.0f;
            const float inv_freq = powf(rope_base, -2.0f * (float)i / (float)head_dim);
            const float theta = pos * inv_freq / ff;
            float s, c;
            __sincosf(theta, &s, &c);
            const float x0 = hp[i];
            const float x1 = hp[i + half_d];
            hp[i]          = x0 * c - x1 * s;
            hp[i + half_d] = x0 * s + x1 * c;
        }
    }
}

extern "C" __global__ void gemma4_kv_store_f16(
        const float* __restrict__ k_src, const float* __restrict__ v_src,
        ushort* __restrict__ k_cache, ushort* __restrict__ v_cache,
        uint n_head_kv, uint head_dim, uint max_seq, uint pos0_arg, const uint* __restrict__ d_pos,
        uint is_ring, uint rows) {
    const uint total = n_head_kv * head_dim;
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint r = blockIdx.y;
    if (idx >= total || r >= rows) return;
    const uint pos0 = (d_pos != 0) ? *d_pos : pos0_arg;
    const uint kh = idx / head_dim;
    const uint d  = idx - kh * head_dim;
    const uint pos = pos0 + r;
    const uint slot = is_ring ? (pos % max_seq) : pos;
    const ulong src = (ulong)r * total + idx;
    const ulong dst = ((ulong)kh * max_seq + slot) * head_dim + d;
    k_cache[dst] = f2h(k_src[src]);
    v_cache[dst] = f2h(v_src[src]);
}

// Fast register-resident Split-K FlashDecoding attention for Gemma 4 (head_dim <= 512, zero __syncthreads!).
// GQA-grouped, uint4-vectorized, 4-step shared-memory-tiled FlashDecoding / Prefill Attention.
// 1 block = `group` warps (32 * group threads) per (kv_head, split, row):
//   grid = (n_head_kv, n_splits, rows), block = 32 * group (64 for SWA group=2, 256 for Global group=8).
// Cooperative uint4 (8x f16) loads cut KV VRAM traffic by `group`x (8x on Global, 2x on SWA)
// and memory instructions by 8x. Requires head_dim == 256 or 512 and group <= 8.
__device__ __forceinline__ float gemma4_dot_u4(uint4 v, const float* rq) {
    float d = 0.0f;
    d = fmaf(rq[0], h2f((ushort)(v.x & 0xFFFFu)), d);
    d = fmaf(rq[1], h2f((ushort)(v.x >> 16)), d);
    d = fmaf(rq[2], h2f((ushort)(v.y & 0xFFFFu)), d);
    d = fmaf(rq[3], h2f((ushort)(v.y >> 16)), d);
    d = fmaf(rq[4], h2f((ushort)(v.z & 0xFFFFu)), d);
    d = fmaf(rq[5], h2f((ushort)(v.z >> 16)), d);
    d = fmaf(rq[6], h2f((ushort)(v.w & 0xFFFFu)), d);
    d = fmaf(rq[7], h2f((ushort)(v.w >> 16)), d);
    return d;
}
__device__ __forceinline__ void gemma4_acc_u4(uint4 v, float alpha, float w, float* ro) {
    ro[0] = fmaf(w, h2f((ushort)(v.x & 0xFFFFu)), ro[0] * alpha);
    ro[1] = fmaf(w, h2f((ushort)(v.x >> 16)), ro[1] * alpha);
    ro[2] = fmaf(w, h2f((ushort)(v.y & 0xFFFFu)), ro[2] * alpha);
    ro[3] = fmaf(w, h2f((ushort)(v.y >> 16)), ro[3] * alpha);
    ro[4] = fmaf(w, h2f((ushort)(v.z & 0xFFFFu)), ro[4] * alpha);
    ro[5] = fmaf(w, h2f((ushort)(v.z >> 16)), ro[5] * alpha);
    ro[6] = fmaf(w, h2f((ushort)(v.w & 0xFFFFu)), ro[6] * alpha);
    ro[7] = fmaf(w, h2f((ushort)(v.w >> 16)), ro[7] * alpha);
}

extern "C" __global__ void __launch_bounds__(256) gemma4_gqa_attn_f16_splitk(
        const float* __restrict__ q, const ushort* __restrict__ k_cache, const ushort* __restrict__ v_cache,
        float* __restrict__ out, float* __restrict__ part,
        uint n_head, uint n_head_kv, uint head_dim,
        uint max_seq, uint pos0_arg, const uint* __restrict__ d_pos,
        uint is_ring, uint swa_window, float attn_scale, uint n_splits) {
    __shared__ uint4 sK[4][64];
    __shared__ uint4 sV[4][64];

    const uint kh = blockIdx.x;
    const uint sp = blockIdx.y;
    const uint r = blockIdx.z;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31;
    const uint group = n_head / n_head_kv;
    const uint h = kh * group + warp;
    if (kh >= n_head_kv || sp >= n_splits || h >= n_head) return;

    const uint pos0 = (d_pos != 0) ? *d_pos : pos0_arg;
    const uint pos = pos0 + r;
    const uint total = pos + 1;
    const uint seq_len = (is_ring != 0 && total > swa_window) ? swa_window : total;
    const uint start_pos = total - seq_len;

    const uint chunk = (seq_len + n_splits - 1) / n_splits;
    const uint t0 = sp * chunk;
    const uint t1 = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    const bool is_hd512 = (head_dim == 512);
    const uint vecs_per_step = head_dim >> 3; // 32 for hd=256, 64 for hd=512
    const uint n_threads = blockDim.x;

    float rq[16];
    float ro[16];
    const float* qp = q + ((ulong)r * n_head + h) * head_dim;
    const float4 q0 = *(const float4*)(qp + lane * 8);
    const float4 q1 = *(const float4*)(qp + lane * 8 + 4);
    rq[0] = q0.x; rq[1] = q0.y; rq[2] = q0.z; rq[3] = q0.w;
    rq[4] = q1.x; rq[5] = q1.y; rq[6] = q1.z; rq[7] = q1.w;
    if (is_hd512) {
        const float4 q2 = *(const float4*)(qp + 256 + lane * 8);
        const float4 q3 = *(const float4*)(qp + 256 + lane * 8 + 4);
        rq[8]  = q2.x; rq[9]  = q2.y; rq[10] = q2.z; rq[11] = q2.w;
        rq[12] = q3.x; rq[13] = q3.y; rq[14] = q3.z; rq[15] = q3.w;
    }
    #pragma unroll
    for (uint j = 0; j < 16; j++) ro[j] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const ushort* kc = k_cache + (ulong)kh * max_seq * head_dim;
    const ushort* vc = v_cache + (ulong)kh * max_seq * head_dim;

    for (uint tb = t0; tb < t1; tb += 4) {
        const uint cur_k = (tb + 4 <= t1) ? 4u : (t1 - tb);
        const uint total_vecs = cur_k * vecs_per_step;
        for (uint idx = tid; idx < total_vecs; idx += n_threads) {
            const uint kstep = idx / vecs_per_step;
            const uint voff = idx - kstep * vecs_per_step;
            const uint p = start_pos + tb + kstep;
            const uint slot = (is_ring != 0) ? (p % max_seq) : p;
            sK[kstep][voff] = ((const uint4*)(kc + (ulong)slot * head_dim))[voff];
            sV[kstep][voff] = ((const uint4*)(vc + (ulong)slot * head_dim))[voff];
        }
        __syncthreads();

        #pragma unroll
        for (uint ks = 0; ks < 4; ks++) {
            if (ks < cur_k) {
                float dot = gemma4_dot_u4(sK[ks][lane], &rq[0]);
                if (is_hd512) dot += gemma4_dot_u4(sK[ks][lane + 32], &rq[8]);
                dot = warp_sum(dot) * attn_scale;
                const float new_max = fmaxf(m_max, dot);
                const float alpha = expf(m_max - new_max);
                const float w = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                gemma4_acc_u4(sV[ks][lane], alpha, w, &ro[0]);
                if (is_hd512) gemma4_acc_u4(sV[ks][lane + 32], alpha, w, &ro[8]);
            }
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
        float* op = out + ((ulong)r * n_head + h) * head_dim;
        *(float4*)(op + lane * 8)     = make_float4(ro[0]*inv_l, ro[1]*inv_l, ro[2]*inv_l, ro[3]*inv_l);
        *(float4*)(op + lane * 8 + 4) = make_float4(ro[4]*inv_l, ro[5]*inv_l, ro[6]*inv_l, ro[7]*inv_l);
        if (is_hd512) {
            *(float4*)(op + 256 + lane * 8)     = make_float4(ro[8]*inv_l,  ro[9]*inv_l,  ro[10]*inv_l, ro[11]*inv_l);
            *(float4*)(op + 256 + lane * 8 + 4) = make_float4(ro[12]*inv_l, ro[13]*inv_l, ro[14]*inv_l, ro[15]*inv_l);
        }
    } else {
        const ulong stride = (ulong)head_dim + 4;
        float* pp = part + (((ulong)r * n_head + h) * n_splits + sp) * stride;
        *(float4*)(pp + lane * 8)     = make_float4(ro[0], ro[1], ro[2], ro[3]);
        *(float4*)(pp + lane * 8 + 4) = make_float4(ro[4], ro[5], ro[6], ro[7]);
        if (is_hd512) {
            *(float4*)(pp + 256 + lane * 8)     = make_float4(ro[8],  ro[9],  ro[10], ro[11]);
            *(float4*)(pp + 256 + lane * 8 + 4) = make_float4(ro[12], ro[13], ro[14], ro[15]);
        }
        if (lane == 0) {
            pp[head_dim] = m_max;
            pp[head_dim + 1] = l_sum;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) gemma4_gqa_attn_f16_reduce(
        const float* __restrict__ part, float* __restrict__ out,
        uint n_head, uint head_dim, uint n_splits) {
    const uint h = blockIdx.x;
    const uint r = blockIdx.y;
    if (h >= n_head) return;
    const ulong stride = (ulong)head_dim + 4;
    const float* base = part + ((ulong)r * n_head + h) * n_splits * stride;
    float m_max = -1e30f;
    for (uint sp = 0; sp < n_splits; sp++) {
        const float m = base[sp * stride + head_dim];
        if (m > m_max) m_max = m;
    }
    float l_sum = 0.0f;
    for (uint sp = 0; sp < n_splits; sp++) {
        const float l = base[sp * stride + head_dim + 1];
        if (l > 0.0f) {
            l_sum += l * expf(base[sp * stride + head_dim] - m_max);
        }
    }
    const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    float* op = out + ((ulong)r * n_head + h) * head_dim;
    for (uint i = threadIdx.x; i < head_dim; i += 256) {
        float acc = 0.0f;
        for (uint sp = 0; sp < n_splits; sp++) {
            const float l = base[sp * stride + head_dim + 1];
            if (l > 0.0f) {
                acc += base[sp * stride + i] * expf(base[sp * stride + head_dim] - m_max);
            }
        }
        op[i] = acc * inv_l;
    }
}

// Fused post-MoE: moe_out = rmsnorm(moe_raw, post2); ffn_post = rmsnorm(mlp_out + moe_out, post_ffw);
// x_out = (attn_out + ffn_post) * layer_out_scale[0]
extern "C" __global__ void __launch_bounds__(256) gemma4_post_moe(
        const float* __restrict__ attn_out, const float* __restrict__ mlp_out,
        const float* __restrict__ moe_raw, const uchar* __restrict__ w_raw,
        ulong post2_off, ulong post_ffw_off, ulong out_scale_off,
        float* __restrict__ x_out, uint embd, float eps) {
    __shared__ float swarp[8];
    const uint r = blockIdx.x;
    const ulong base = (ulong)r * embd;
    const float* mr = moe_raw + base;
    const float* mo = mlp_out + base;
    const float* ao = attn_out + base;
    float* xo = x_out + base;
    const float* w2 = (const float*)(w_raw + post2_off);
    const float* wf = (const float*)(w_raw + post_ffw_off);
    const float lscale = *(const float*)(w_raw + out_scale_off);
    const uint wid = threadIdx.x >> 5;

    // 1. rmsnorm(moe_raw, w2)
    float ss1 = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        const float v = mr[i];
        ss1 += v * v;
    }
    ss1 = warp_sum(ss1);
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float tot = (threadIdx.x < 8) ? swarp[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) swarp[0] = tot;
    }
    __syncthreads();
    const float inv1 = rsqrtf(swarp[0] / (float)embd + eps);

    // 2. sum = mlp_out + moe_raw * inv1 * w2, and accumulate ss2 for post_ffw_norm
    float ss2 = 0.0f;
    for (uint i = threadIdx.x; i < embd; i += 256) {
        const float s = mo[i] + mr[i] * inv1 * w2[i];
        xo[i] = s;
        ss2 += s * s;
    }
    ss2 = warp_sum(ss2);
    if ((threadIdx.x & 31) == 0) swarp[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        float tot = (threadIdx.x < 8) ? swarp[threadIdx.x] : 0.0f;
        tot = warp_sum(tot);
        if (threadIdx.x == 0) swarp[0] = tot;
    }
    __syncthreads();
    const float inv2 = rsqrtf(swarp[0] / (float)embd + eps);

    // 3. x_out = (attn_out + sum * inv2 * wf) * lscale
    for (uint i = threadIdx.x; i < embd; i += 256) {
        xo[i] = (ao[i] + xo[i] * inv2 * wf[i]) * lscale;
    }
}

extern "C" __global__ void gemma4_add(const float* a, const float* b, float* out, uint len) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) out[i] = a[i] + b[i];
}

extern "C" __global__ void gemma4_softcap(float* logits, uint len, float cap) {
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) logits[i] = cap * tanhf(logits[i] / cap);
}
