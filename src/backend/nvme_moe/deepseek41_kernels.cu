// DeepSeek-V4.1 (deepseek41) CUDA kernels, compiled at runtime via NVRTC.
// The grid tables (deepseek41_tables.cuh) are prepended by the host code.
// Matvec convention: y[row] = sum_c W[row, c] * x[c]; W row-major in ggml block layout,
// starting at byte offset `off`. One warp per output row, 4 rows per 128-thread block.
// Lanes split a row into 32-element chunks (ggml sub-blocks), so short rows still use the
// whole warp.

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef signed char i8;

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float h2f(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ ushort ld_u16(const uchar* p) { return (ushort)p[0] | ((ushort)p[1] << 8); }
__device__ __forceinline__ uint ld_u32(const uchar* p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
__device__ __forceinline__ float bf2f(ushort h) { return __uint_as_float(((uint)h) << 16); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__constant__ i8 KVALUES_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---- per-chunk dot products: 32 weights of sub-block `c` (global chunk index within the row)
// against x[32*c .. 32*c+31]. `row_ptr` points at the row's first byte.

__device__ __forceinline__ float dot32(const float* xb, const float* v) {
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; j++) s += v[j] * xb[j];
    return s;
}

__device__ __forceinline__ float chunk_f32(const uchar* row_ptr, uint c, const float* x) {
    const float4* w = (const float4*)(row_ptr) + c * 8;
    const float4* xv = (const float4*)(x) + c * 8;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; j++) { float4 a = w[j], b = xv[j]; s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
    return s;
}

__device__ __forceinline__ float chunk_bf16(const uchar* row_ptr, uint c, const float* x) {
    const uint4* w = (const uint4*)(row_ptr + (ulong)c * 64);
    const float4* xv = (const float4*)(x) + c * 8;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint4 q = w[j];
        float4 a = xv[2 * j], b = xv[2 * j + 1];
        s += __uint_as_float(q.x << 16) * a.x + __uint_as_float(q.x & 0xffff0000u) * a.y;
        s += __uint_as_float(q.y << 16) * a.z + __uint_as_float(q.y & 0xffff0000u) * a.w;
        s += __uint_as_float(q.z << 16) * b.x + __uint_as_float(q.z & 0xffff0000u) * b.y;
        s += __uint_as_float(q.w << 16) * b.z + __uint_as_float(q.w & 0xffff0000u) * b.w;
    }
    return s;
}

__device__ __forceinline__ float chunk_f16(const uchar* row_ptr, uint c, const float* x) {
    const uchar* w = row_ptr + (ulong)c * 64;
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; j++) s += h2f(ld_u16(w + 2 * j)) * xb[j];
    return s;
}

__device__ __forceinline__ float chunk_q8_0(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)c * 34;
    const float d = h2f(ld_u16(blk));
    const i8* qs = (const i8*)(blk + 2);
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 32; j++) s += (float)qs[j] * xb[j];
    return d * s;
}

__device__ __forceinline__ float chunk_iq4_nl(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)c * 18;
    const float d = h2f(ld_u16(blk));
    const uchar* qs = blk + 2;
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        const uchar q = qs[j];
        s += (float)KVALUES_IQ4NL[q & 0x0f] * xb[j] + (float)KVALUES_IQ4NL[q >> 4] * xb[j + 16];
    }
    return d * s;
}

__device__ __forceinline__ void q5k_scale_min(uint j, const uchar* q, float& sc, float& m) {
    if (j < 4) { sc = (float)(q[j] & 63); m = (float)(q[j + 4] & 63); }
    else {
        sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Q5_K: 176 B / 256: d, dmin (f16), scales[12], qh[32], qs[128]
__device__ __forceinline__ float chunk_q5_k(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 176;
    const uint s = c & 7;
    const float d = h2f(ld_u16(blk)), dmin = h2f(ld_u16(blk + 2));
    float sc, m;
    q5k_scale_min(s, blk + 4, sc, m);
    const uchar* qh = blk + 16;
    const uchar* ql = blk + 48 + 32 * (s >> 1);
    const uint hi = s & 1;
    const float* xb = x + c * 32;
    float acc = 0.f, xs = 0.f;
    #pragma unroll
    for (int l = 0; l < 32; l++) {
        const uint q = (hi ? (ql[l] >> 4) : (ql[l] & 0xF)) | (((qh[l] >> s) & 1u) << 4);
        acc += (float)q * xb[l];
        xs += xb[l];
    }
    return d * sc * acc - dmin * m * xs;
}

// IQ2_XXS: 66 B / 256: d (f16), qs u16[32]; sub-block ib32 uses qs[4*ib32 .. +4]
__device__ __forceinline__ float chunk_iq2_xxs(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 66;
    const uint ib = c & 7;
    const float d = h2f(ld_u16(blk));
    const uchar* q = blk + 2 + 8 * ib;
    const uint a1 = ld_u32(q + 4);
    const float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const ulong g = iq2xxs_grid[q[l]];
        const uint signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = (float)((g >> (8 * j)) & 0xff);
            s += ((signs >> j) & 1 ? -v : v) * xb[8 * l + j];
        }
    }
    return db * s;
}

// IQ2_XS: 74 B / 256: d (f16), qs u16[32], scales u8[8]
__device__ __forceinline__ float chunk_iq2_xs(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 74;
    const uint ib = c & 7;
    const float d = h2f(ld_u16(blk));
    const uchar sc = blk[66 + ib];
    const float db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const uchar* q = blk + 2 + 8 * ib;
    const float* xb = x + c * 32;
    float s0 = 0.f, s1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint qv = ld_u16(q + 2 * l);
        const ulong g = iq2xs_grid[qv & 511];
        const uint signs = ksigns_iq2xs[qv >> 9];
        float t = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = (float)((g >> (8 * j)) & 0xff);
            t += ((signs >> j) & 1 ? -v : v) * xb[8 * l + j];
        }
        if (l < 2) s0 += t; else s1 += t;
    }
    return db0 * s0 + db1 * s1;
}

// IQ1_M: 56 B / 256: qs u8[32], qh u8[16], scales u8[8] (the f16 super-scale is spread over
// the top nibbles of the 4 u16 scale words)
__device__ __forceinline__ float chunk_iq1_m(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 56;
    const uint ib = c & 7;
    const uchar* scb = blk + 48;
    const uint sc0 = ld_u16(scb), sc1 = ld_u16(scb + 2), sc2 = ld_u16(scb + 4), sc3 = ld_u16(scb + 6);
    const ushort su = (ushort)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
    const float d = h2f(su);
    const uint scw = ld_u16(scb + 2 * (ib >> 1));
    const float dl1 = d * (float)(2 * ((scw >> (6 * (ib & 1) + 0)) & 0x7) + 1);
    const float dl2 = d * (float)(2 * ((scw >> (6 * (ib & 1) + 3)) & 0x7) + 1);
    const uchar* qs = blk + 4 * ib;
    const uchar* qh = blk + 32 + 2 * ib;
    uint idx[4];
    float delta[4];
    idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
    idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
    idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
    idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
    delta[0] = qh[0] & 0x08 ? -0.125f : 0.125f;
    delta[1] = qh[0] & 0x80 ? -0.125f : 0.125f;
    delta[2] = qh[1] & 0x08 ? -0.125f : 0.125f;
    delta[3] = qh[1] & 0x80 ? -0.125f : 0.125f;
    const float* xb = x + c * 32;
    float s1 = 0.f, s2 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const ulong g = iq1s_grid[idx[l]];
        float t = 0.f, xs = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float xv = xb[8 * l + j];
            t += (float)(i8)((g >> (8 * j)) & 0xff) * xv;
            xs += xv;
        }
        t += delta[l] * xs;
        if (l < 2) s1 += t; else s2 += t;
    }
    return dl1 * s1 + dl2 * s2;
}

// ---- deepseek4 types ----
// Q4_K: 144 B / 256: d, dmin (f16), scales[12], qs[128]
__device__ __forceinline__ float chunk_q4_k(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 144;
    const uint s = c & 7;
    const float d = h2f(ld_u16(blk)), dmin = h2f(ld_u16(blk + 2));
    float sc, m;
    q5k_scale_min(s, blk + 4, sc, m);
    const uchar* q = blk + 16 + 32 * (s >> 1);
    const uint hi = s & 1;
    const float* xb = x + c * 32;
    float acc = 0.f, xs = 0.f;
    #pragma unroll
    for (int l = 0; l < 32; l++) {
        const uint v = hi ? (q[l] >> 4) : (q[l] & 0xF);
        acc += (float)v * xb[l];
        xs += xb[l];
    }
    return d * sc * acc - dmin * m * xs;
}

// Q6_K: 210 B / 256: ql[128], qh[64], scales i8[16], d (f16) at 208
__device__ __forceinline__ float chunk_q6_k(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 210;
    const uint s = c & 7;
    const uint half = s >> 2, k = s & 3;
    const float d = h2f(ld_u16(blk + 208));
    const uchar* ql = blk + 64 * half + ((k & 1) ? 32 : 0);
    const uchar* qh = blk + 128 + 32 * half;
    const signed char* sc = (const signed char*)(blk + 192) + 8 * half + 2 * k;
    const uint qsh = 2 * k;
    const float* xb = x + c * 32;
    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 32; l++) {
        const uint lo = (k >= 2) ? (ql[l] >> 4) : (ql[l] & 0xF);
        const int q = (int)(lo | (((qh[l] >> qsh) & 3u) << 4)) - 32;
        if (l < 16) a0 += (float)q * xb[l]; else a1 += (float)q * xb[l];
    }
    return d * ((float)sc[0] * a0 + (float)sc[1] * a1);
}

// IQ3_XXS: 98 B / 256: d (f16), qs[64] grid indices, then u32[8] scales+signs
__device__ __forceinline__ float chunk_iq3_xxs(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 98;
    const uint ib = c & 7;
    const float d = h2f(ld_u16(blk));
    const uchar* q = blk + 2 + 8 * ib;
    const uint aux = ld_u32(blk + 2 + 64 + 4 * ib);
    const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint g1 = iq3xxs_grid[q[2 * l]], g2 = iq3xxs_grid[q[2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float v1 = (float)((g1 >> (8 * j)) & 0xff), v2 = (float)((g2 >> (8 * j)) & 0xff);
            s += ((signs >> j) & 1 ? -v1 : v1) * xb[8 * l + j];
            s += ((signs >> (j + 4)) & 1 ? -v2 : v2) * xb[8 * l + 4 + j];
        }
    }
    return db * s;
}

// IQ2_S: 82 B / 256: d (f16), qs[32] grid lo, signs[32], qh[8], scales[8]
__device__ __forceinline__ float chunk_iq2_s(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 82;
    const uint ib = c & 7;
    const float d = h2f(ld_u16(blk));
    const uchar* qs = blk + 2 + 4 * ib;
    const uchar* sg = blk + 2 + 32 + 4 * ib;
    const uint qh = blk[66 + ib];
    const uchar sc = blk[74 + ib];
    const float db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
    const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    const float* xb = x + c * 32;
    float s0 = 0.f, s1 = 0.f;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const ulong g = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
        const uint signs = sg[l];
        float t = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const float v = (float)((g >> (8 * j)) & 0xff);
            t += ((signs >> j) & 1 ? -v : v) * xb[8 * l + j];
        }
        if (l < 2) s0 += t; else s1 += t;
    }
    return db0 * s0 + db1 * s1;
}

// MXFP4: 17 B / 32: e (E8M0), qs[16] (low nibble -> j, high nibble -> j + 16)
__device__ __forceinline__ float e8m0_half(uint e) {
    return e < 2 ? __int_as_float(0x00200000 << e) : __int_as_float((int)((e - 1) << 23));
}
__device__ __forceinline__ float chunk_mxfp4(const uchar* row_ptr, uint c, const float* x) {
    const uchar* blk = row_ptr + (ulong)c * 17;
    const float d = e8m0_half(blk[0]);
    const float* xb = x + c * 32;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        const uchar q = blk[1 + j];
        s += (float)kvalues_fp4[q & 0xf] * xb[j] + (float)kvalues_fp4[q >> 4] * xb[j + 16];
    }
    return d * s;
}

// bytes per 32-element chunk, scaled by 8 to keep integers (Q5_K etc. are 256-blocks)
#define DEFINE_MATVEC(NAME, CHUNK, ROW_BYTES)                                                     \
extern "C" __global__ void NAME(const uchar* __restrict__ w_raw, const float* __restrict__ x,     \
                                float* __restrict__ y, uint rows, uint cols, ulong off) {          \
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);                                         \
    const uint lane = threadIdx.x & 31;                                                            \
    if (row >= rows) return;                                                                       \
    const uchar* row_ptr = w_raw + off + (ulong)row * (ROW_BYTES);                                 \
    const uint nc = cols >> 5;                                                                     \
    float acc = 0.f;                                                                               \
    for (uint c = lane; c < nc; c += 32) acc += CHUNK(row_ptr, c, x);                              \
    acc = warp_sum(acc);                                                                           \
    if (lane == 0) y[row] = acc;                                                                   \
}                                                                                                  \
/* batched: n vectors x_t = x + t*xs, y_t = y + t*ys; grid.y = token */                            \
extern "C" __global__ void NAME##_b(const uchar* __restrict__ w_raw, const float* __restrict__ x, \
                                    float* __restrict__ y, uint rows, uint cols, ulong off,        \
                                    uint xs, uint ys) {                                             \
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);                                         \
    const uint lane = threadIdx.x & 31;                                                            \
    if (row >= rows) return;                                                                       \
    const float* xt = x + (ulong)blockIdx.y * xs;                                                  \
    const uchar* row_ptr = w_raw + off + (ulong)row * (ROW_BYTES);                                 \
    const uint nc = cols >> 5;                                                                     \
    float acc = 0.f;                                                                               \
    for (uint c = lane; c < nc; c += 32) acc += CHUNK(row_ptr, c, xt);                             \
    acc = warp_sum(acc);                                                                           \
    if (lane == 0) y[(ulong)blockIdx.y * ys + row] = acc;                                          \
}

/* multi-token: one warp per row, up to 8 tokens per block (grid.y = token tile); the row's bytes
   are fetched from DRAM once and re-read from L1 for the other tokens of the tile */
#define DEFINE_MATMUL(NAME, CHUNK, ROW_BYTES)                                                     \
extern "C" __global__ void NAME##_m(const uchar* __restrict__ w_raw, const float* __restrict__ x, \
                                    float* __restrict__ y, uint rows, uint cols, ulong off,        \
                                    uint xs, uint ys, uint n) {                                     \
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5);                                         \
    const uint lane = threadIdx.x & 31;                                                            \
    if (row >= rows) return;                                                                       \
    const uint t0 = blockIdx.y * 8;                                                                \
    const uint nt = min(8u, n - t0);                                                               \
    const uchar* row_ptr = w_raw + off + (ulong)row * (ROW_BYTES);                                 \
    const uint nc = cols >> 5;                                                                     \
    float acc[8];                                                                                  \
    _Pragma("unroll") for (int t = 0; t < 8; t++) acc[t] = 0.f;                                    \
    for (uint c = lane; c < nc; c += 32) {                                                         \
        _Pragma("unroll") for (int t = 0; t < 8; t++)                                              \
            if (t < nt) acc[t] += CHUNK(row_ptr, c, x + (ulong)(t0 + t) * xs);                     \
    }                                                                                              \
    _Pragma("unroll") for (int t = 0; t < 8; t++) {                                                \
        float v = warp_sum(acc[t]);                                                                \
        if (lane == 0 && t < nt) y[(ulong)(t0 + t) * ys + row] = v;                                \
    }                                                                                              \
}

DEFINE_MATMUL(ds_mv_f32, chunk_f32, (ulong)cols * 4)
DEFINE_MATMUL(ds_mv_f16, chunk_f16, (ulong)cols * 2)
DEFINE_MATMUL(ds_mv_bf16, chunk_bf16, (ulong)cols * 2)
DEFINE_MATMUL(ds_mv_q8_0, chunk_q8_0, (ulong)(cols / 32) * 34)
DEFINE_MATMUL(ds_mv_iq4_nl, chunk_iq4_nl, (ulong)(cols / 32) * 18)
DEFINE_MATMUL(ds_mv_q5_k, chunk_q5_k, (ulong)(cols / 256) * 176)
DEFINE_MATMUL(ds_mv_iq2_xxs, chunk_iq2_xxs, (ulong)(cols / 256) * 66)
DEFINE_MATMUL(ds_mv_iq2_xs, chunk_iq2_xs, (ulong)(cols / 256) * 74)
DEFINE_MATMUL(ds_mv_iq1_m, chunk_iq1_m, (ulong)(cols / 256) * 56)
DEFINE_MATMUL(ds_mv_q4_k, chunk_q4_k, (ulong)(cols / 256) * 144)
DEFINE_MATMUL(ds_mv_q6_k, chunk_q6_k, (ulong)(cols / 256) * 210)
DEFINE_MATMUL(ds_mv_iq3_xxs, chunk_iq3_xxs, (ulong)(cols / 256) * 98)
DEFINE_MATMUL(ds_mv_iq2_s, chunk_iq2_s, (ulong)(cols / 256) * 82)
DEFINE_MATMUL(ds_mv_mxfp4, chunk_mxfp4, (ulong)(cols / 32) * 17)

DEFINE_MATVEC(ds_mv_f32, chunk_f32, (ulong)cols * 4)
DEFINE_MATVEC(ds_mv_f16, chunk_f16, (ulong)cols * 2)
DEFINE_MATVEC(ds_mv_bf16, chunk_bf16, (ulong)cols * 2)
DEFINE_MATVEC(ds_mv_q8_0, chunk_q8_0, (ulong)(cols / 32) * 34)
DEFINE_MATVEC(ds_mv_iq4_nl, chunk_iq4_nl, (ulong)(cols / 32) * 18)
DEFINE_MATVEC(ds_mv_q5_k, chunk_q5_k, (ulong)(cols / 256) * 176)
DEFINE_MATVEC(ds_mv_iq2_xxs, chunk_iq2_xxs, (ulong)(cols / 256) * 66)
DEFINE_MATVEC(ds_mv_iq2_xs, chunk_iq2_xs, (ulong)(cols / 256) * 74)
DEFINE_MATVEC(ds_mv_iq1_m, chunk_iq1_m, (ulong)(cols / 256) * 56)
DEFINE_MATVEC(ds_mv_q4_k, chunk_q4_k, (ulong)(cols / 256) * 144)
DEFINE_MATVEC(ds_mv_q6_k, chunk_q6_k, (ulong)(cols / 256) * 210)
DEFINE_MATVEC(ds_mv_iq3_xxs, chunk_iq3_xxs, (ulong)(cols / 256) * 98)
DEFINE_MATVEC(ds_mv_iq2_s, chunk_iq2_s, (ulong)(cols / 256) * 82)
DEFINE_MATVEC(ds_mv_mxfp4, chunk_mxfp4, (ulong)(cols / 32) * 17)

// Dequantize one row (cols elements) of a quantized matrix into f32 (used for the Engram table
// gather and embeddings). One warp per row; rows given by an index list.
#define DEFINE_GATHER(NAME, CHUNK_DEQ, ROW_BYTES)                                                 \
extern "C" __global__ void NAME(const uchar* __restrict__ w_raw, const uint* __restrict__ ids,     \
                                float* __restrict__ out, uint n_ids, uint cols, ulong off) {       \
    const uint i = blockIdx.x * 4 + (threadIdx.x >> 5);                                           \
    const uint lane = threadIdx.x & 31;                                                            \
    if (i >= n_ids) return;                                                                        \
    const uchar* row_ptr = w_raw + off + (ulong)ids[i] * (ROW_BYTES);                              \
    float* o = out + (ulong)i * cols;                                                              \
    for (uint c = lane; c < (cols >> 5); c += 32) CHUNK_DEQ(row_ptr, c, o + c * 32);               \
}

__device__ __forceinline__ void deq_iq4_nl(const uchar* row_ptr, uint c, float* o) {
    const uchar* blk = row_ptr + (ulong)c * 18;
    const float d = h2f(ld_u16(blk));
    for (int j = 0; j < 16; j++) {
        const uchar q = blk[2 + j];
        o[j] = d * (float)KVALUES_IQ4NL[q & 0x0f];
        o[j + 16] = d * (float)KVALUES_IQ4NL[q >> 4];
    }
}
__device__ __forceinline__ void deq_q5_k(const uchar* row_ptr, uint c, float* o) {
    const uchar* blk = row_ptr + (ulong)(c >> 3) * 176;
    const uint s = c & 7;
    const float d = h2f(ld_u16(blk)), dmin = h2f(ld_u16(blk + 2));
    float sc, m;
    q5k_scale_min(s, blk + 4, sc, m);
    const uchar* qh = blk + 16;
    const uchar* ql = blk + 48 + 32 * (s >> 1);
    const uint hi = s & 1;
    for (int l = 0; l < 32; l++) {
        const uint q = (hi ? (ql[l] >> 4) : (ql[l] & 0xF)) | (((qh[l] >> s) & 1u) << 4);
        o[l] = d * sc * (float)q - dmin * m;
    }
}
__device__ __forceinline__ void deq_q8_0(const uchar* row_ptr, uint c, float* o) {
    const uchar* blk = row_ptr + (ulong)c * 34;
    const float d = h2f(ld_u16(blk));
    for (int j = 0; j < 32; j++) o[j] = d * (float)((const i8*)(blk + 2))[j];
}
__device__ __forceinline__ void deq_f32(const uchar* row_ptr, uint c, float* o) {
    for (int j = 0; j < 32; j++) o[j] = ((const float*)row_ptr)[c * 32 + j];
}
DEFINE_GATHER(ds_gather_iq4_nl, deq_iq4_nl, (ulong)(cols / 32) * 18)
DEFINE_GATHER(ds_gather_q5_k, deq_q5_k, (ulong)(cols / 256) * 176)
DEFINE_GATHER(ds_gather_q8_0, deq_q8_0, (ulong)(cols / 32) * 34)
DEFINE_GATHER(ds_gather_f32, deq_f32, (ulong)cols * 4)

// ======================= elementwise / small ops =======================

__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const uint w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    v = warp_max(v);
    const uint w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : NEG_INF;
    if (w == 0) t = warp_max(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}

// y = x / sqrt(mean(x^2) + eps) * (w ? w : 1); one block per row (row stride = n)
extern "C" __global__ void ds_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ y, uint n, float eps, uint has_w) {
    __shared__ float sh[32];
    const float* xr = x + (ulong)blockIdx.x * n;
    float* yr = y + (ulong)blockIdx.x * n;
    float s = 0.f;
    for (uint i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float)n + eps);
    for (uint i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (has_w ? w[i] : 1.f);
}

// NORM rope (adjacent pairs) on the last n_rot dims of each of n_heads `dim`-wide heads.
// Matches ggml rope_yarn (theta via repeated multiplication like the CPU kernel).
// inverse != 0: rotate by -theta (ggml_rope_ext_back).
extern "C" __global__ void ds_rope_tail(float* __restrict__ x, uint n_heads, uint dim, uint n_rot, float pos,
                                        float freq_base, float freq_scale, float ext_factor, float attn_factor,
                                        float corr0, float corr1, uint inverse) {
    const uint h = blockIdx.x;
    const uint i = threadIdx.x;  // pair index
    if (h >= n_heads || i >= n_rot / 2) return;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    const float theta_extrap = pos * powf(theta_scale, (float)i);
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp, mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float y = ((float)(2 * i) / 2.0f - corr0) / fmaxf(0.001f, corr1 - corr0);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const float rm = ramp * ext_factor;
        theta = theta_interp * (1.0f - rm) + theta_extrap * rm;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const float c = cosf(theta) * mscale;
    float s = sinf(theta) * mscale;
    if (inverse) s = -s;
    float* p = x + (ulong)h * dim + (dim - n_rot) + 2 * i;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
}

// Hyper-connection mixes for one token: mixes[24] -> pre[4], post[4], comb[16] (comb[dst + 4*src]).
// out layout: [pre 4 | post 4 | comb 16]. Single thread (tiny).
extern "C" __global__ void ds_hc_mixes(const float* __restrict__ mixes, const float* __restrict__ scale,
                                       const float* __restrict__ base, float* __restrict__ out,
                                       float eps, uint iters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int hc = 4;
    for (int i = 0; i < hc; i++) {
        out[i] = 1.f / (1.f + expf(-(mixes[i] * scale[0] + base[i]))) + eps;
        out[hc + i] = 2.f / (1.f + expf(-(mixes[hc + i] * scale[1] + base[hc + i])));
    }
    float c[16];
    for (int i = 0; i < 16; i++) c[i] = mixes[2 * hc + i] * scale[2] + base[2 * hc + i];
    for (int src = 0; src < hc; src++) {
        float m = NEG_INF;
        for (int d = 0; d < hc; d++) m = fmaxf(m, c[d + hc * src]);
        float s = 0.f;
        for (int d = 0; d < hc; d++) { c[d + hc * src] = expf(c[d + hc * src] - m); s += c[d + hc * src]; }
        for (int d = 0; d < hc; d++) c[d + hc * src] = c[d + hc * src] / s + eps;
    }
    for (uint it = 0; it < iters; it++) {
        if (it > 0) {  // rows: sum over dst for each src
            for (int src = 0; src < hc; src++) {
                float s = eps;
                for (int d = 0; d < hc; d++) s += c[d + hc * src];
                for (int d = 0; d < hc; d++) c[d + hc * src] /= s;
            }
        }
        for (int d = 0; d < hc; d++) {  // cols: sum over src for each dst
            float s = eps;
            for (int src = 0; src < hc; src++) s += c[d + hc * src];
            for (int src = 0; src < hc; src++) c[d + hc * src] /= s;
        }
    }
    for (int i = 0; i < 16; i++) out[2 * hc + i] = c[i];
}

// out[e] = sum_h x[h*n + e] * w[h]  (hc_pre; w = pre weights)
extern "C" __global__ void ds_hc_pre(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out, uint n) {
    const uint e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    out[e] = x[e] * w[0] + x[n + e] * w[1] + x[2 * n + e] * w[2] + x[3 * n + e] * w[3];
}

// out[dst*n + e] = cur[e]*post[dst] + sum_src res[src*n + e] * comb[dst + 4*src]  (hc_post)
// mix = [pre 4 | post 4 | comb 16]
extern "C" __global__ void ds_hc_post(const float* __restrict__ cur, const float* __restrict__ res,
                                      const float* __restrict__ mix, float* __restrict__ out, uint n) {
    const uint e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const float* post = mix + 4;
    const float* comb = mix + 8;
    const float c = cur[e];
    const float r0 = res[e], r1 = res[n + e], r2 = res[2 * n + e], r3 = res[3 * n + e];
    #pragma unroll
    for (int d = 0; d < 4; d++)
        out[d * n + e] = c * post[d] + r0 * comb[d] + r1 * comb[d + 4] + r2 * comb[d + 8] + r3 * comb[d + 12];
}

// x[h*n + e] = src[e] for h < 4
extern "C" __global__ void ds_hc_init(const float* __restrict__ src, float* __restrict__ x, uint n) {
    const uint e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const float v = src[e];
    x[e] = v; x[n + e] = v; x[2 * n + e] = v; x[3 * n + e] = v;
}

// Engram: x[h] (n each, 4 copies), kv = [key_0..key_3 | value] (5n), egate[e*4 + h] (ggml {n, 4}: ne0 = n
// -> element (e, h) at e + n*h). One block per h.
extern "C" __global__ void ds_engram(float* __restrict__ x, const float* __restrict__ kv,
                                     const float* __restrict__ egate, uint n, float eps) {
    __shared__ float sh[32];
    const uint h = blockIdx.x;
    float* xh = x + (ulong)h * n;
    const float* key = kv + (ulong)h * n;
    const float* val = kv + 4ul * n;
    float sx = 0.f, sk = 0.f;
    for (uint i = threadIdx.x; i < n; i += blockDim.x) { sx += xh[i] * xh[i]; sk += key[i] * key[i]; }
    sx = block_sum(sx, sh);
    sk = block_sum(sk, sh);
    const float rx = rsqrtf(sx / (float)n + eps), rk = rsqrtf(sk / (float)n + eps);
    float dot = 0.f;
    for (uint i = threadIdx.x; i < n; i += blockDim.x) dot += xh[i] * rx * key[i] * rk * egate[(ulong)h * n + i];
    dot = block_sum(dot, sh) / sqrtf((float)n);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float sgn = dot < 0.f ? -1.f : 1.f;
    const float g = 1.f / (1.f + expf(-mag * sgn));
    for (uint i = threadIdx.x; i < n; i += blockDim.x) xh[i] += val[i] * g;
}

// out = silu(min(g, lim)) * clamp(u, -lim, lim)   (lim <= 0: plain swiglu)
extern "C" __global__ void ds_swiglu_clamp(const float* __restrict__ g, const float* __restrict__ u,
                                           float* __restrict__ out, uint n, float lim) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 1e-6f) { gv = fminf(gv, lim); uv = fminf(fmaxf(uv, -lim), lim); }
    out[i] = gv / (1.f + expf(-gv)) * uv;
}

// y += a * x
extern "C" __global__ void ds_axpy(float* __restrict__ y, const float* __restrict__ x, float a, uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
// y = x + z
extern "C" __global__ void ds_add(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ z, uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + z[i];
}

// Compressor for one block of r rows (r = 1 or 2): comp[d] = sum_j kv_j[d] softmax_j(score_j[d]).
// kvs/scores: r rows of n. r == 1 -> comp = kv.
extern "C" __global__ void ds_compress(const float* __restrict__ kvs, const float* __restrict__ scores,
                                       float* __restrict__ comp, uint n, uint r) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    if (r == 1) { comp[d] = kvs[d]; return; }
    float m = NEG_INF;
    for (uint j = 0; j < r; j++) m = fmaxf(m, scores[j * n + d]);
    float s = 0.f, acc = 0.f;
    for (uint j = 0; j < r; j++) { const float e = expf(scores[j * n + d] - m); s += e; acc += e * kvs[j * n + d]; }
    comp[d] = acc / s;
}

// Attention for one token: q [H x D], keys = n_win window rows (win + slot*D, slots listed in win_ids)
// followed by n_comp compressed rows (comp + id*comp_stride, ids in comp_ids). V = K (first D dims).
// sinks[H] join the softmax denominator. One block per head, blockDim 256, keys <= MAXK.
#define DS_ATTN_MAXK 4096
extern "C" __global__ void ds_attn(const float* __restrict__ q, const float* __restrict__ win,
                                   const uint* __restrict__ win_ids, uint n_win,
                                   const float* __restrict__ comp, uint comp_stride,
                                   const uint* __restrict__ comp_ids, uint n_comp,
                                   const float* __restrict__ sinks, float* __restrict__ out,
                                   uint D, float scale) {
    __shared__ float sc[DS_ATTN_MAXK];
    __shared__ float sh[32];
    const uint h = blockIdx.x;
    const float* qh = q + (ulong)h * D;
    const uint nk = n_win + n_comp;
    const uint warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (uint k = warp; k < nk; k += nw) {
        const float* kr = k < n_win ? win + (ulong)win_ids[k] * D : comp + (ulong)comp_ids[k - n_win] * comp_stride;
        float s = 0.f;
        for (uint d = lane; d < D; d += 32) s += qh[d] * kr[d];
        s = warp_sum(s);
        if (lane == 0) sc[k] = s * scale;
    }
    __syncthreads();
    float m = sinks[h];
    for (uint k = threadIdx.x; k < nk; k += blockDim.x) m = fmaxf(m, sc[k]);
    m = block_max(m, sh);
    float l = 0.f;
    for (uint k = threadIdx.x; k < nk; k += blockDim.x) { const float e = expf(sc[k] - m); sc[k] = e; l += e; }
    l = block_sum(l, sh);
    l += expf(sinks[h] - m);
    const float inv = 1.f / l;
    for (uint d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (uint k = 0; k < nk; k++) {
            const float* kr = k < n_win ? win + (ulong)win_ids[k] * D : comp + (ulong)comp_ids[k - n_win] * comp_stride;
            acc += sc[k] * kr[d];
        }
        out[(ulong)h * D + d] = acc * inv;
    }
}

// Indexer scores: score[j] = sum_h relu(iq_h . ik_j) * iw[h], ik_j = comp + j*stride + koff (dim Di).
// One warp per row j; iq [Hi x Di].
extern "C" __global__ void ds_idx_score(const float* __restrict__ iq, const float* __restrict__ iw,
                                        const float* __restrict__ comp, uint stride, uint koff,
                                        uint n_rows, uint Hi, uint Di, float* __restrict__ score) {
    const uint j = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint lane = threadIdx.x & 31;
    if (j >= n_rows) return;
    const float* k = comp + (ulong)j * stride + koff;
    float kv[4];
    for (uint t = 0; t < 4; t++) kv[t] = (lane + 32 * t < Di) ? k[lane + 32 * t] : 0.f;
    float total = 0.f;
    for (uint h = 0; h < Hi; h++) {
        const float* qh = iq + (ulong)h * Di;
        float s = 0.f;
        for (uint t = 0; t < 4; t++) if (lane + 32 * t < Di) s += qh[lane + 32 * t] * kv[t];
        s = warp_sum(s);
        total += fmaxf(s, 0.f) * iw[h];
    }
    if (lane == 0) score[j] = total;
}

// copy n floats
extern "C" __global__ void ds_copy(float* __restrict__ dst, const float* __restrict__ src, uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
// dst[0..a) = x, dst[a..a+b) = y   (concat into a row)
extern "C" __global__ void ds_concat2(float* __restrict__ dst, const float* __restrict__ x, uint a,
                                      const float* __restrict__ y, uint b) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a) dst[i] = x[i];
    else if (i < a + b) dst[i] = y[i - a];
}
// x *= s
extern "C" __global__ void ds_scale(float* __restrict__ x, float s, uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// ======================= deepseek4 (DeepSeek-V4-Flash) =======================

// Compressor state row of absolute position p: tokens of the current chunk (p >= base) come from
// the chunk buffer, older tokens from the per-layer ring (ring_n rows).
__device__ __forceinline__ const float* ds4_row(const float* chunk, const float* ring, uint w, uint ring_n,
                                                uint base, uint p) {
    return p >= base ? chunk + (ulong)(p - base) * w : ring + (ulong)(p % ring_n) * w;
}

// Emits compressed rows for blocks b0 .. b0+gridDim.y-1 into out[b * d]:
// per dim i, softmax over the block's entries of score, weighted sum of kv.
// overlap (ratio 4, state width w = 2d): previous block's tokens (first half) + current block's
// tokens (second half); block 0 has no previous entries. No overlap (w = d): the ratio tokens.
extern "C" __global__ void ds4_comp_emit(const float* __restrict__ ck, const float* __restrict__ cs,
                                         const float* __restrict__ rk, const float* __restrict__ rs,
                                         uint w, uint ring_n, uint base, uint ratio, uint overlap, uint d,
                                         uint b0, float* __restrict__ out) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint b = b0 + blockIdx.y;
    if (i >= d) return;
    float m = NEG_INF, s = 0.f, acc = 0.f;
    const uint n_prev = (overlap && b > 0) ? ratio : 0;
    for (uint j = 0; j < n_prev + ratio; j++) {
        uint p, col;
        if (j < n_prev) { p = ratio * (b - 1) + j; col = i; }
        else { p = ratio * b + (j - n_prev); col = overlap ? d + i : i; }
        const float sc = ds4_row(cs, rs, w, ring_n, base, p)[col];
        const float v = ds4_row(ck, rk, w, ring_n, base, p)[col];
        const float mn = fmaxf(m, sc);
        const float f = expf(m - mn);
        const float e = expf(sc - mn);
        s = s * f + e;
        acc = acc * f + e * v;
        m = mn;
    }
    out[(ulong)blockIdx.y * d + i] = acc / s;
}

// Keeps the last min(n, ring_n) chunk tokens (positions base..base+n) in the ring.
extern "C" __global__ void ds4_ring_store(const float* __restrict__ ck, const float* __restrict__ cs,
                                          float* __restrict__ rk, float* __restrict__ rs,
                                          uint w, uint ring_n, uint base, uint n) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t0 = n > ring_n ? n - ring_n : 0;
    const uint t = t0 + blockIdx.y;
    if (i >= w || t >= n) return;
    const ulong dst = (ulong)((base + t) % ring_n) * w + i;
    rk[dst] = ck[(ulong)t * w + i];
    rs[dst] = cs[(ulong)t * w + i];
}

// score[t] += ape[:, (base + t) % ratio]   (ape: ratio rows of w)
extern "C" __global__ void ds4_add_ape(float* __restrict__ sc, const float* __restrict__ ape, uint w,
                                       uint ratio, uint base) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (i >= w) return;
    sc[(ulong)t * w + i] += ape[(ulong)((base + t) % ratio) * w + i];
}

// Batched ds_rope_tail: row r (blockIdx.y, stride row_stride) is roped at pos0 + r * pos_step.
extern "C" __global__ void ds_rope_tail_b(float* __restrict__ x, uint n_heads, uint dim, uint n_rot,
                                          uint row_stride, float pos0, float pos_step,
                                          float freq_base, float freq_scale, float ext_factor, float attn_factor,
                                          float corr0, float corr1, uint inverse) {
    const uint h = blockIdx.x;
    const uint i = threadIdx.x;
    if (h >= n_heads || i >= n_rot / 2) return;
    const float pos = pos0 + (float)blockIdx.y * pos_step;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    const float theta_extrap = pos * powf(theta_scale, (float)i);
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp, mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float y = ((float)(2 * i) / 2.0f - corr0) / fmaxf(0.001f, corr1 - corr0);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const float rm = ramp * ext_factor;
        theta = theta_interp * (1.0f - rm) + theta_extrap * rm;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    const float c = cosf(theta) * mscale;
    float s = sinf(theta) * mscale;
    if (inverse) s = -s;
    float* p = x + (ulong)blockIdx.y * row_stride + (ulong)h * dim + (dim - n_rot) + 2 * i;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
}

// Final hyper-connection head: pre[h] = sigmoid(m[h] * scale + base[h]) + eps.
extern "C" __global__ void ds4_hc_head(const float* __restrict__ m, const float* __restrict__ scale,
                                       const float* __restrict__ base, float* __restrict__ out, float eps) {
    const uint h = threadIdx.x;
    if (h >= 4) return;
    out[h] = 1.f / (1.f + expf(-(m[h] * scale[0] + base[h]))) + eps;
}
