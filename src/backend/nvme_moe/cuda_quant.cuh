// Generic GGML dequantizers for the CUDA engine: `deq8<QT>(row, k, v)` writes the 8 weights
// k..k+7 (k a multiple of 8) of a row stored in GGML block format `QT` (the GGML type id) to v.
// Ports of ggml-quants.c `dequantize_row_*` (same arithmetic, so results match ggml's to_float),
// used by the generic matvec / embedding kernels (cuda_quant.cu) and the tensor-core GEMM
// (cuda_mma.cu). Needs quant_grids.cuh (generated from ggml-common.h) before it.
//
// Rows of every quantised type start at arbitrary byte offsets (block sizes like 210 or 17 B),
// so all multi-byte fields are read with byte or 16-bit loads.

#ifndef CMOD_CUDA_QUANT_CUH
#define CMOD_CUDA_QUANT_CUH

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef signed char i8;

#define QT_F32 0
#define QT_F16 1
#define QT_Q4_0 2
#define QT_Q4_1 3
#define QT_Q5_0 6
#define QT_Q5_1 7
#define QT_Q8_0 8
#define QT_Q2_K 10
#define QT_Q3_K 11
#define QT_Q4_K 12
#define QT_Q5_K 13
#define QT_Q6_K 14
#define QT_IQ2_XXS 16
#define QT_IQ2_XS 17
#define QT_IQ3_XXS 18
#define QT_IQ1_S 19
#define QT_IQ4_NL 20
#define QT_IQ3_S 21
#define QT_IQ2_S 22
#define QT_IQ4_XS 23
#define QT_IQ1_M 29
#define QT_BF16 30
#define QT_MXFP4 39

// (elements, bytes) per block
template <int QT> struct QtGeom;
#define QT_GEOM(T, QK, BS) template <> struct QtGeom<T> { static constexpr uint qk = QK; static constexpr uint bs = BS; };
QT_GEOM(QT_F32, 1, 4)
QT_GEOM(QT_F16, 1, 2)
QT_GEOM(QT_BF16, 1, 2)
QT_GEOM(QT_Q4_0, 32, 18)
QT_GEOM(QT_Q4_1, 32, 20)
QT_GEOM(QT_Q5_0, 32, 22)
QT_GEOM(QT_Q5_1, 32, 24)
QT_GEOM(QT_Q8_0, 32, 34)
QT_GEOM(QT_MXFP4, 32, 17)
QT_GEOM(QT_Q2_K, 256, 84)
QT_GEOM(QT_Q3_K, 256, 110)
QT_GEOM(QT_Q4_K, 256, 144)
QT_GEOM(QT_Q5_K, 256, 176)
QT_GEOM(QT_Q6_K, 256, 210)
QT_GEOM(QT_IQ2_XXS, 256, 66)
QT_GEOM(QT_IQ2_XS, 256, 74)
QT_GEOM(QT_IQ2_S, 256, 82)
QT_GEOM(QT_IQ3_XXS, 256, 98)
QT_GEOM(QT_IQ3_S, 256, 110)
QT_GEOM(QT_IQ1_S, 256, 50)
QT_GEOM(QT_IQ1_M, 256, 56)
QT_GEOM(QT_IQ4_NL, 32, 18)
QT_GEOM(QT_IQ4_XS, 256, 136)

template <int QT>
__device__ __forceinline__ ulong qt_row_bytes(uint cols) {
    return (ulong)(cols / QtGeom<QT>::qk) * QtGeom<QT>::bs;
}

__device__ __forceinline__ float qt_h2f(ushort h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ uint qt_u16(const uchar* p) { return (uint)p[0] | ((uint)p[1] << 8); }
__device__ __forceinline__ uint qt_u32(const uchar* p) {
    return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
}
__device__ __forceinline__ float qt_f16(const uchar* p) { return qt_h2f((ushort)qt_u16(p)); }
// 8 bytes of a grid entry (uint64 tables), byte j
__device__ __forceinline__ uint qt_b64(unsigned long long g, uint j) { return (uint)(g >> (8 * j)) & 0xffu; }

// K-quant 6-bit scale/min pair j of the 12 packed scale bytes (ggml get_scale_min_k4)
__device__ __forceinline__ void qt_scale_min_k4(uint j, const uchar* q, uint& d, uint& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xfu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int QT>
__device__ __forceinline__ void deq8(const uchar* __restrict__ row, uint k, float* v);

template <> __device__ __forceinline__ void deq8<QT_F32>(const uchar* row, uint k, float* v) {
    const float* p = (const float*)row + k;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = p[j];
}
template <> __device__ __forceinline__ void deq8<QT_F16>(const uchar* row, uint k, float* v) {
    const ushort* p = (const ushort*)row + k;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = qt_h2f(p[j]);
}
template <> __device__ __forceinline__ void deq8<QT_BF16>(const uchar* row, uint k, float* v) {
    const ushort* p = (const ushort*)row + k;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __uint_as_float((uint)p[j] << 16);
}

// 32-element blocks: i = position in block (multiple of 8)
template <> __device__ __forceinline__ void deq8<QT_Q4_0>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 18;
    const uint i = k & 31;
    const float d = qt_f16(b);
    const uchar* qs = b + 2 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)((int)((qs[j] >> sh) & 15u) - 8) * d;
}
template <> __device__ __forceinline__ void deq8<QT_Q4_1>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 20;
    const uint i = k & 31;
    const float d = qt_f16(b), m = qt_f16(b + 2);
    const uchar* qs = b + 4 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)((qs[j] >> sh) & 15u) * d + m;
}
template <> __device__ __forceinline__ void deq8<QT_Q5_0>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 22;
    const uint i = k & 31;
    const float d = qt_f16(b);
    const uint qh = qt_u32(b + 2);
    const uchar* qs = b + 6 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint q = ((qs[j] >> sh) & 15u) | (((qh >> (i + j)) & 1u) << 4);
        v[j] = (float)((int)q - 16) * d;
    }
}
template <> __device__ __forceinline__ void deq8<QT_Q5_1>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 24;
    const uint i = k & 31;
    const float d = qt_f16(b), m = qt_f16(b + 2);
    const uint qh = qt_u32(b + 4);
    const uchar* qs = b + 8 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint q = ((qs[j] >> sh) & 15u) | (((qh >> (i + j)) & 1u) << 4);
        v[j] = (float)q * d + m;
    }
}
template <> __device__ __forceinline__ void deq8<QT_Q8_0>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 34;
    const float d = qt_f16(b);
    const i8* qs = (const i8*)(b + 2 + (k & 31));
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)qs[j] * d;
}
template <> __device__ __forceinline__ void deq8<QT_MXFP4>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 17;
    const uint i = k & 31;
    const uint e = b[0];
    const float d = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));  // ggml_e8m0_to_fp32_half
    const uchar* qs = b + 1 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)qg_kvalues_mxfp4[(qs[j] >> sh) & 15u] * d;
}
template <> __device__ __forceinline__ void deq8<QT_IQ4_NL>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 5) * 18;
    const uint i = k & 31;
    const float d = qt_f16(b);
    const uchar* qs = b + 2 + (i & 15);
    const uint sh = i >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = (float)qg_kvalues_iq4nl[(qs[j] >> sh) & 15u] * d;
}

// 256-element super-blocks: i = position in block (multiple of 8)
template <> __device__ __forceinline__ void deq8<QT_Q2_K>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 84;
    const uint i = k & 255;
    const uint n = i >> 7, r = i & 127, jj = r >> 5, sub = (r >> 4) & 1, l = r & 15;
    const float d = qt_f16(b + 80), dmin = qt_f16(b + 82);
    const uint sc = b[n * 8 + jj * 2 + sub];
    const float dl = d * (float)(sc & 15u), ml = dmin * (float)(sc >> 4);
    const uchar* q = b + 16 + n * 32 + sub * 16 + l;
    const uint sh = 2 * jj;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dl * (float)((q[j] >> sh) & 3u) - ml;
}
template <> __device__ __forceinline__ void deq8<QT_Q3_K>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 110;
    const uint i = k & 255;
    const uint n = i >> 7, r = i & 127, jj = r >> 5, sub = (r >> 4) & 1, l = r & 15;
    const float d_all = qt_f16(b + 108);
    const uchar* s = b + 96;
    const uint is = n * 8 + jj * 2 + sub;
    const uint lo = is < 8 ? (s[is] & 15u) : (s[is - 8] >> 4);
    const uint hi = (s[8 + (is & 3)] >> (2 * (is >> 2))) & 3u;
    const float dl = d_all * (float)((int)(lo | (hi << 4)) - 32);
    const uchar* q = b + 32 + n * 32 + sub * 16 + l;
    const uchar* hm = b + sub * 16 + l;
    const uint m = 1u << (n * 4 + jj), sh = 2 * jj;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dl * (float)((int)((q[j] >> sh) & 3u) - ((hm[j] & m) ? 0 : 4));
}
template <> __device__ __forceinline__ void deq8<QT_Q4_K>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 144;
    const uint i = k & 255;
    const uint j64 = i >> 6, hi = (i >> 5) & 1, l = i & 31;
    uint sc, m;
    qt_scale_min_k4(2 * j64 + hi, b + 4, sc, m);
    const float d = qt_f16(b) * (float)sc, mn = qt_f16(b + 2) * (float)m;
    const uchar* q = b + 16 + j64 * 32 + l;
    const uint sh = hi ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = d * (float)((q[j] >> sh) & 15u) - mn;
}
template <> __device__ __forceinline__ void deq8<QT_Q5_K>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 176;
    const uint i = k & 255;
    const uint j64 = i >> 6, hi = (i >> 5) & 1, l = i & 31;
    uint sc, m;
    qt_scale_min_k4(2 * j64 + hi, b + 4, sc, m);
    const float d = qt_f16(b) * (float)sc, mn = qt_f16(b + 2) * (float)m;
    const uchar* ql = b + 48 + j64 * 32 + l;
    const uchar* qh = b + 16 + l;
    const uint sh = hi ? 4 : 0, u = 1u << (2 * j64 + hi);
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = d * (float)(((ql[j] >> sh) & 15u) + ((qh[j] & u) ? 16u : 0u)) - mn;
}
template <> __device__ __forceinline__ void deq8<QT_Q6_K>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 210;
    const uint i = k & 255;
    const uint n = i >> 7, r = i & 127, qq = r >> 5, l = r & 31;
    const float d = qt_f16(b + 208) * (float)(i8)b[192 + n * 8 + (l >> 4) + 2 * qq];
    const uchar* ql = b + n * 64 + (qq & 1) * 32 + l;
    const uchar* qh = b + 128 + n * 32 + l;
    const uint sh = (qq & 2) ? 4 : 0, hs = 2 * qq;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int q = (int)(((ql[j] >> sh) & 15u) | (((qh[j] >> hs) & 3u) << 4)) - 32;
        v[j] = d * (float)q;
    }
}
template <> __device__ __forceinline__ void deq8<QT_IQ2_XXS>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 66;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uchar* q = b + 2 + 8 * ib;
    const uint a1 = qt_u32(q + 4);
    const float db = qt_f16(b) * (0.5f + (float)(a1 >> 28)) * 0.25f;
    const unsigned long long g = qg_iq2xxs_grid[q[l]];
    const uint signs = qg_ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = db * (float)qt_b64(g, j) * ((signs >> j) & 1u ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<QT_IQ2_XS>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 74;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uint sc = b[66 + ib];
    const float db = qt_f16(b) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15u)) * 0.25f;
    const uint q16 = qt_u16(b + 2 + 2 * (4 * ib + l));
    const unsigned long long g = qg_iq2xs_grid[q16 & 511u];
    const uint signs = qg_ksigns_iq2xs[q16 >> 9];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = db * (float)qt_b64(g, j) * ((signs >> j) & 1u ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<QT_IQ2_S>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 82;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uint sc = b[74 + ib];
    const float db = qt_f16(b) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15u)) * 0.25f;
    const uint idx = (uint)b[2 + 4 * ib + l] | (((uint)b[66 + ib] << (8 - 2 * l)) & 0x300u);
    const unsigned long long g = qg_iq2s_grid[idx];
    const uint signs = b[2 + 32 + 4 * ib + l];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = db * (float)qt_b64(g, j) * ((signs >> j) & 1u ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<QT_IQ3_XXS>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 98;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uint aux = qt_u32(b + 2 + 64 + 4 * ib);
    const float db = qt_f16(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint signs = qg_ksigns_iq2xs[(aux >> (7 * l)) & 127u];
    const uchar* qs = b + 2 + 8 * ib + 2 * l;
    const uint g1 = qg_iq3xxs_grid[qs[0]], g2 = qg_iq3xxs_grid[qs[1]];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = db * (float)((g1 >> (8 * j)) & 0xffu) * ((signs >> j) & 1u ? -1.f : 1.f);
        v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xffu) * ((signs >> (j + 4)) & 1u ? -1.f : 1.f);
    }
}
template <> __device__ __forceinline__ void deq8<QT_IQ3_S>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 110;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const float db = qt_f16(b) * (float)(1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u));
    const uchar* qs = b + 2 + 8 * ib + 2 * l;
    const uint qh = b[66 + ib];
    const uint g1 = qg_iq3s_grid[(uint)qs[0] | ((qh << (8 - 2 * l)) & 256u)];
    const uint g2 = qg_iq3s_grid[(uint)qs[1] | ((qh << (7 - 2 * l)) & 256u)];
    const uint signs = b[74 + 4 * ib + l];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = db * (float)((g1 >> (8 * j)) & 0xffu) * ((signs >> j) & 1u ? -1.f : 1.f);
        v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xffu) * ((signs >> (j + 4)) & 1u ? -1.f : 1.f);
    }
}
template <> __device__ __forceinline__ void deq8<QT_IQ1_S>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 50;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uint qh = qt_u16(b + 34 + 2 * ib);
    const float dl = qt_f16(b) * (float)(2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? -QG_IQ1S_DELTA : QG_IQ1S_DELTA;
    const unsigned long long g = qg_iq1s_grid[(uint)b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8)];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dl * ((float)(i8)qt_b64(g, j) + delta);
}
template <> __device__ __forceinline__ void deq8<QT_IQ1_M>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 56;
    const uint i = k & 255, ib = i >> 5, l = (i >> 3) & 3;
    const uchar* scp = b + 48;
    const uint s0 = qt_u16(scp), s1 = qt_u16(scp + 2), s2 = qt_u16(scp + 4), s3 = qt_u16(scp + 6);
    const uint su = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
    const float d = qt_h2f((ushort)su);
    const uint sc = qt_u16(scp + 2 * (ib >> 1));
    const float dl = d * (float)(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7u) + 1);
    const uint qh = b[32 + 2 * ib + (l >> 1)];
    const uint idx = (uint)b[4 * ib + l] | ((qh << ((l & 1) ? 4 : 8)) & 0x700u);
    const float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -QG_IQ1S_DELTA : QG_IQ1S_DELTA;
    const unsigned long long g = qg_iq1s_grid[idx];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dl * ((float)(i8)qt_b64(g, j) + delta);
}
template <> __device__ __forceinline__ void deq8<QT_IQ4_XS>(const uchar* row, uint k, float* v) {
    const uchar* b = row + (ulong)(k >> 8) * 136;
    const uint i = k & 255, ib = i >> 5, r = i & 31;
    const uint ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((qt_u16(b + 2) >> (2 * ib)) & 3u) << 4);
    const float dl = qt_f16(b) * (float)((int)ls - 32);
    const uchar* qs = b + 8 + 16 * ib + (r & 15);
    const uint sh = r >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = dl * (float)qg_kvalues_iq4nl[(qs[j] >> sh) & 15u];
}

// X(name, QT) for every type with a generic kernel (cuda_quant.cu, cuda_mma.cu)
#define QT_FOR_EACH(X) \
    X(f32, QT_F32) X(f16, QT_F16) X(bf16, QT_BF16) X(q4_0, QT_Q4_0) X(q4_1, QT_Q4_1) X(q5_0, QT_Q5_0) \
    X(q5_1, QT_Q5_1) X(q8_0, QT_Q8_0) X(mxfp4, QT_MXFP4) X(q2_k, QT_Q2_K) X(q3_k, QT_Q3_K) X(q4_k, QT_Q4_K) \
    X(q5_k, QT_Q5_K) X(q6_k, QT_Q6_K) X(iq2_xxs, QT_IQ2_XXS) X(iq2_xs, QT_IQ2_XS) X(iq2_s, QT_IQ2_S) \
    X(iq3_xxs, QT_IQ3_XXS) X(iq3_s, QT_IQ3_S) X(iq1_s, QT_IQ1_S) X(iq1_m, QT_IQ1_M) X(iq4_nl, QT_IQ4_NL) \
    X(iq4_xs, QT_IQ4_XS)

// Types with a generic tensor-core GEMM (cuda_mma.cu); Q6_K and BF16 have their own.
#define QT_FOR_EACH_MMA(X) \
    X(f16, QT_F16) X(q4_0, QT_Q4_0) X(q4_1, QT_Q4_1) X(q5_0, QT_Q5_0) X(q5_1, QT_Q5_1) X(q8_0, QT_Q8_0) \
    X(mxfp4, QT_MXFP4) X(q2_k, QT_Q2_K) X(q3_k, QT_Q3_K) X(q4_k, QT_Q4_K) X(q5_k, QT_Q5_K) \
    X(iq2_xxs, QT_IQ2_XXS) X(iq2_xs, QT_IQ2_XS) X(iq2_s, QT_IQ2_S) X(iq3_xxs, QT_IQ3_XXS) X(iq3_s, QT_IQ3_S) \
    X(iq1_s, QT_IQ1_S) X(iq1_m, QT_IQ1_M) X(iq4_nl, QT_IQ4_NL) X(iq4_xs, QT_IQ4_XS)

#endif
