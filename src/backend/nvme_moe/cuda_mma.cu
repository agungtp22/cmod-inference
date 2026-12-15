// Tensor-core (mma.sync m16n8k16, f16 in / f32 accumulate) GEMMs for prefill-sized batches.
// Compiled separately from cuda_kernels.cu with arch compute_80 (sm_80+ PTX).
//
// Tile: 64 weight rows x 32 tokens per block, K step 64, 8 warps (4 along rows x 2 along tokens).
// Q6_K weights are dequantized into shared memory as f16, activations converted f32 -> f16
// (clamped to the f16 range). Results are not bit-identical to the f32 matvec kernels: these are
// only used for wide (prefill) batches.

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
typedef signed char i8;

#define MM_BM 64
#define MM_BN 32
#define MM_BK 128  // one half of a Q6_K block (n = 0 or 1)
#define MM_LDS 68  // words per shared row (64 data + 4 pad: conflict-free fragment loads, 16 B aligned)

__device__ __forceinline__ float mm_h2f(ushort h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint mm_pack(float lo, float hi) {
    lo = fminf(fmaxf(lo, -65504.0f), 65504.0f);
    hi = fminf(fmaxf(hi, -65504.0f), 65504.0f);
    uint r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint mm_pack_bf16(float lo, float hi) {
    uint r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void mm_mma(float* c, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mm_mma_bf16(float* c, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// y[yrow(t)*ys + r] = sum_c W[r, c] * x[xrow(t)*xs + c] for r < rows, t < ntok.
// W: Q6_K rows of `cols` (multiple of 256) starting at `w` (2-byte aligned). idx == 0: xrow = yrow = t;
// otherwise xrow = idx[t] / x_group, yrow = idx[t]. x 16-byte aligned, xs % 4 == 0.
__device__ __forceinline__ uint mm_ld32(const uchar* p) {  // 2-byte aligned 32-bit load
    return (uint)*(const ushort*)p | ((uint)*(const ushort*)(p + 2) << 16);
}

struct MmRaw {
    uint qa0, qa1, qb0, qb1, qh0, qh1, sc;
    ushort d;
};

__device__ __forceinline__ void mm_load_raw(MmRaw& r, const uchar* wrow, uint kb, uint l0) {
    const uchar* blk = wrow + (ulong)(kb >> 8) * 210;
    const uint n = (kb >> 7) & 1;
    const uchar* qa = blk + n * 64 + l0;
    const uchar* qh = blk + 128 + n * 32 + l0;
    // Warp-uniform alignment fast path: when cols % 512 == 0 and base is 4B-aligned, every thread in
    // the warp has (blk & 3) == 0 on even super-blocks ((kb >> 8) & 1 == 0) -> zero divergence!
    if (((ulong)blk & 3ull) == 0ull) {
        r.qa0 = *(const uint*)qa; r.qa1 = *(const uint*)(qa + 4);
        r.qb0 = *(const uint*)(qa + 32); r.qb1 = *(const uint*)(qa + 36);
        r.qh0 = *(const uint*)qh; r.qh1 = *(const uint*)(qh + 4);
        const uint s0 = *(const uint*)(blk + 192 + n * 8);
        const uint s1 = *(const uint*)(blk + 196 + n * 8);
        r.sc = __byte_perm(s0, s1, (l0 & 16u) ? 0x7531u : 0x6420u);
    } else {
        r.qa0 = mm_ld32(qa); r.qa1 = mm_ld32(qa + 4);
        r.qb0 = mm_ld32(qa + 32); r.qb1 = mm_ld32(qa + 36);
        r.qh0 = mm_ld32(qh); r.qh1 = mm_ld32(qh + 4);
        const uchar* sp = blk + 192 + n * 8 + (l0 >> 4);
        r.sc = (uint)sp[0] | ((uint)sp[2] << 8) | ((uint)sp[4] << 16) | ((uint)sp[6] << 24);
    }
    r.d = *(const ushort*)(blk + 208);
}

__device__ __forceinline__ void mm_store_w(const MmRaw& r, uint* dst /* Ws[row] + p*4 */) {
    const float d = mm_h2f(r.d);
    #pragma unroll
    for (uint g = 0; g < 4; g++) {
        const float dsc = d * (float)(i8)((r.sc >> (8 * g)) & 0xffu);
        const uint qa0 = (g & 1) ? r.qb0 : r.qa0, qa1 = (g & 1) ? r.qb1 : r.qa1;
        const uint sh = (g >> 1) * 4, hs = 2 * g;
        uint w[4];
        #pragma unroll
        for (uint j = 0; j < 8; j += 2) {
            const uint q = j < 4 ? qa0 : qa1, h = j < 4 ? r.qh0 : r.qh1;
            const uint b0 = (j & 3) * 8, b1 = b0 + 8;
            const int v0 = (int)((((q >> b0) >> sh) & 15u) | ((((h >> b0) >> hs) & 3u) << 4)) - 32;
            const int v1 = (int)((((q >> b1) >> sh) & 15u) | ((((h >> b1) >> hs) & 3u) << 4)) - 32;
            w[j >> 1] = mm_pack(dsc * (float)v0, dsc * (float)v1);
        }
        *(uint4*)(dst + g * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__device__ __forceinline__ float mm_sigmoid(float v) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(v, -40.0f), 40.0f)));
}

struct MmBf16Raw {
    uint4 v[4];
};

// 32 bf16 weights at `p` (16-byte aligned) -> 16 f16x2 words
__device__ __forceinline__ void mm_load_bf16(MmBf16Raw& r, const uchar* p) {
    const uint4* q = (const uint4*)p;
    r.v[0] = q[0]; r.v[1] = q[1]; r.v[2] = q[2]; r.v[3] = q[3];
}
__device__ __forceinline__ uint mm_bf2_to_h2(uint u) {
    return mm_pack(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ void mm_store_bf16(const MmBf16Raw& r, uint* dst) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint4 v = r.v[i];
        *(uint4*)(dst + 4 * i) = make_uint4(mm_bf2_to_h2(v.x), mm_bf2_to_h2(v.y), mm_bf2_to_h2(v.z), mm_bf2_to_h2(v.w));
    }
}

// Epilogues: EPI_STORE writes y[yrow(t)*ys + r]. EPI_HCMIX (block rows = 4 streams x 16 outputs i,
// row c*embd + i): out[t*embd + i] = (1/4) sum_c xn[t*4*embd + c*embd + i] * sigmoid(acc).
#define EPI_STORE 0
#define EPI_HCMIX 1
#define WT_Q6K 0
#define WT_BF16 1
#define WT_GEN 2  // any GGML type through deq8<QT> (cuda_quant.cuh); cols % 128 == 0
#define WT_F16 3  // F16 rows, as BF16 (no conversion)

// acc[r, t] = sum_c W[r, c] * X[t, c]. W: Q6_K rows of `cols` (multiple of 256, 2-byte aligned) or
// BF16 rows (cols multiple of 128, 16-byte aligned). X row t: x + xrow(t)*xs, xrow = t (idx == 0) or
// idx[t] / x_group; xsilu: X = silu(x * xscale). x 16-byte aligned, xs % 4 == 0.
template <int WT, int EPI, int QT = 0>
__device__ __forceinline__ void mm_body(const uchar* __restrict__ w, const float* __restrict__ x, ulong xs,
        float* __restrict__ y, ulong ys, uint rows, uint cols, uint ntok, uint t0,
        const uint* __restrict__ idx, uint x_group, float xscale, uint xsilu,
        const float* __restrict__ xn, uint embd, uint k0 = 0, uint k1 = 0xFFFFFFFFu) {
    // K range [k0, kend) (split-K: multiples of MM_BK; Q6_K needs k0 % 256 == 0)
    const uint kend = min(k1, cols);
    __shared__ __align__(16) uint Ws[MM_BM][MM_LDS];
    __shared__ __align__(16) uint Xs[MM_BN][MM_LDS];
    __shared__ float Xsc[MM_BN];  // per-token power-of-2 scale of this K chunk (f16 range guard)
    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint wm = warp >> 1, wn = warp & 1;
    const uint g4 = lane >> 2, t4 = lane & 3;

    // global weight row of local row lr
    const uint lr = tid >> 2, p = tid & 3;
    uint grow;
    if (EPI == EPI_HCMIX) grow = (lr >> 4) * embd + min(blockIdx.x * 16 + (lr & 15), embd - 1);
    else grow = min(blockIdx.x * MM_BM + lr, rows - 1);
    const uchar* wrow = WT == WT_Q6K ? w + (ulong)grow * (cols / 256) * 210
                      : WT == WT_GEN ? w + (ulong)grow * qt_row_bytes<QT>(cols)
                                     : w + (ulong)grow * cols * 2;

    const uint xt = tid >> 3, xc = (tid & 7) * 16;
    const bool xv = t0 + xt < ntok;
    const float* xrow = x;
    if (xv) {
        const ulong xr = idx ? (ulong)(idx[t0 + xt] / x_group) : (ulong)(t0 + xt);
        xrow = x + xr * xs + xc;
    }

    float c[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) { c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f; }

    MmRaw raw;
    MmBf16Raw rawb;
    float4 xr4[4];
    if (WT == WT_Q6K) mm_load_raw(raw, wrow, k0, p * 8);
    else if (WT == WT_BF16 || WT == WT_F16) mm_load_bf16(rawb, wrow + (ulong)k0 * 2 + p * 64);
    #pragma unroll
    for (int i = 0; i < 4; i++) xr4[i] = xv ? *(const float4*)(xrow + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = k0; kb < kend; kb += MM_BK) {
        if (WT == WT_Q6K) mm_store_w(raw, &Ws[lr][p * 4]);
        else if (WT == WT_BF16 || WT == WT_F16) {
            #pragma unroll
            for (int i = 0; i < 4; i++) *(uint4*)(&Ws[lr][p * 16] + 4 * i) = rawb.v[i];
        }
        else {
            // weights kb + p*32 .. +31 of row lr, as 16 f16x2 words (same layout as BF16)
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                float v[8];
                deq8<QT>(wrow, kb + p * 32 + q * 8, v);
                *(uint4*)&Ws[lr][p * 16 + q * 4] =
                    make_uint4(mm_pack(v[0], v[1]), mm_pack(v[2], v[3]), mm_pack(v[4], v[5]), mm_pack(v[6], v[7]));
            }
        }
        {
            if (xsilu) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 v = xr4[i];
                    v.x *= xscale; v.y *= xscale; v.z *= xscale; v.w *= xscale;
                    v.x *= mm_sigmoid(v.x); v.y *= mm_sigmoid(v.y); v.z *= mm_sigmoid(v.z); v.w *= mm_sigmoid(v.w);
                    xr4[i] = v;
                }
            }
            if (WT == WT_BF16) {
                // Native BF16 has FP32 exponent range: no dynamic Xsc scaling needed.
                uint v[8];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    v[2 * i] = mm_pack_bf16(xr4[i].x, xr4[i].y);
                    v[2 * i + 1] = mm_pack_bf16(xr4[i].z, xr4[i].w);
                }
                uint* d = &Xs[xt][xc >> 1];
                *(uint4*)d = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)(d + 4) = make_uint4(v[4], v[5], v[6], v[7]);
            } else {
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(xr4[i].x), fabsf(xr4[i].y)), fmaxf(fabsf(xr4[i].z), fabsf(xr4[i].w))));
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                // exact power of two: values stay below 2^14 in f16, scaled back in f32
                const float sc = am > 16384.0f ? exp2f(ceilf(log2f(am * (1.0f / 16384.0f)))) : 1.0f;
                const float inv = 1.0f / sc;
                uint v[8];
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    v[2 * i] = mm_pack(xr4[i].x * inv, xr4[i].y * inv);
                    v[2 * i + 1] = mm_pack(xr4[i].z * inv, xr4[i].w * inv);
                }
                uint* d = &Xs[xt][xc >> 1];
                *(uint4*)d = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)(d + 4) = make_uint4(v[4], v[5], v[6], v[7]);
                if ((tid & 7) == 0) Xsc[xt] = sc;
            }
        }
        __syncthreads();
        if (kb + MM_BK < kend) {  // prefetch the next chunk while the tensor cores work
            if (WT == WT_Q6K) mm_load_raw(raw, wrow, kb + MM_BK, p * 8);
            else if (WT == WT_BF16 || WT == WT_F16) mm_load_bf16(rawb, wrow + (ulong)(kb + MM_BK) * 2 + p * 64);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                xr4[i] = xv ? *(const float4*)(xrow + kb + MM_BK + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (WT == WT_BF16) {
            #pragma unroll
            for (uint k16 = 0; k16 < MM_BK / 16; k16++) {
                const uint kw = k16 * 8 + t4;
                const uint ra = wm * 16 + g4;
                const uint a0 = Ws[ra][kw], a1 = Ws[ra + 8][kw], a2 = Ws[ra][kw + 4], a3 = Ws[ra + 8][kw + 4];
                #pragma unroll
                for (uint nt = 0; nt < 2; nt++) {
                    const uint tk = wn * 16 + nt * 8 + g4;
                    mm_mma_bf16(c[nt], a0, a1, a2, a3, Xs[tk][kw], Xs[tk][kw + 4]);
                }
            }
        } else {
            float ct[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) { ct[i][0] = ct[i][1] = ct[i][2] = ct[i][3] = 0.0f; }
            #pragma unroll
            for (uint k16 = 0; k16 < MM_BK / 16; k16++) {
                const uint kw = k16 * 8 + t4;
                const uint ra = wm * 16 + g4;
                const uint a0 = Ws[ra][kw], a1 = Ws[ra + 8][kw], a2 = Ws[ra][kw + 4], a3 = Ws[ra + 8][kw + 4];
                #pragma unroll
                for (uint nt = 0; nt < 2; nt++) {
                    const uint tk = wn * 16 + nt * 8 + g4;
                    mm_mma(ct[nt], a0, a1, a2, a3, Xs[tk][kw], Xs[tk][kw + 4]);
                }
            }
            #pragma unroll
            for (uint nt = 0; nt < 2; nt++) {
                const float s0 = Xsc[wn * 16 + nt * 8 + 2 * t4], s1 = Xsc[wn * 16 + nt * 8 + 2 * t4 + 1];
                c[nt][0] += ct[nt][0] * s0; c[nt][1] += ct[nt][1] * s1;
                c[nt][2] += ct[nt][2] * s0; c[nt][3] += ct[nt][3] * s1;
            }
        }
        __syncthreads();
    }
    if (EPI == EPI_STORE) {
        const uint r0 = blockIdx.x * MM_BM;
        #pragma unroll
        for (uint nt = 0; nt < 2; nt++) {
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                const uint row = r0 + wm * 16 + g4 + (q >> 1) * 8;
                const uint tk = t0 + wn * 16 + nt * 8 + 2 * t4 + (q & 1);
                if (row < rows && tk < ntok) {
                    const ulong yr = idx ? (ulong)idx[tk] : (ulong)tk;
                    y[yr * ys + row] = c[nt][q];
                }
            }
        }
    } else {
        // warp row block wm = stream c; reduce the 4 streams through shared memory (reuses Ws)
        float* red = (float*)&Ws[0][0];  // [4][16][32]
        const uint i0 = blockIdx.x * 16;
        #pragma unroll
        for (uint nt = 0; nt < 2; nt++) {
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                const uint il = g4 + (q >> 1) * 8, tl = wn * 16 + nt * 8 + 2 * t4 + (q & 1);
                const uint i = i0 + il, tk = t0 + tl;
                float v = 0.0f;
                if (i < embd && tk < ntok) v = xn[(ulong)tk * 4 * embd + wm * embd + i] * mm_sigmoid(c[nt][q]);
                red[(wm * 16 + il) * 32 + tl] = v;
            }
        }
        __syncthreads();
        for (uint e = tid; e < 16 * 32; e += blockDim.x) {
            const uint il = e >> 5, tl = e & 31;
            const uint i = i0 + il, tk = t0 + tl;
            if (i < embd && tk < ntok) {
                const float s = red[il * 32 + tl] + red[(16 + il) * 32 + tl] + red[(32 + il) * 32 + tl] + red[(48 + il) * 32 + tl];
                y[(ulong)tk * ys + i] = s * 0.25f;
            }
        }
    }
}

// Dense: grid (ceil(rows/64), ceil(ntok/32)), block 256.
extern "C" __global__ void __launch_bounds__(256) mm_q6_k_tc(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    mm_body<WT_Q6K, EPI_STORE>(w_raw + off, x, xs, y, ys, rows, cols, ntok, blockIdx.y * MM_BN, 0, 1, 1.0f, 0, 0, 0);
}

// Dense BF16 (cols % 128 == 0, 16-byte aligned rows): grid (ceil(rows/64), ceil(ntok/32)), block 256.
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    mm_body<WT_BF16, EPI_STORE>(w_raw + off, x, xs, y, ys, rows, cols, ntok, blockIdx.y * MM_BN, 0, 1, 1.0f, 0, 0, 0);
}

// Dense F16 (the MTP block's Q8_0 widened on upload), layout as mm_bf16_tc.
extern "C" __global__ void __launch_bounds__(256) mm_f16_tc(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        uint ntok) {
    mm_body<WT_F16, EPI_STORE>(w_raw + off, x, xs, y, ys, rows, cols, ntok, blockIdx.y * MM_BN, 0, 1, 1.0f, 0, 0, 0);
}

// Split-K BF16 for matrices with few rows and long rows (hc_*_down, inject, ssm_beta_alpha):
// grid (ceil(rows/64), ceil(ntok/32), nsplit); split s covers K [s*kc, (s+1)*kc) and writes its
// partial to part + s*ntok*rows ([t][r]); mm_splitk_sum adds the splits in order (deterministic).
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc_splitk(const uchar* __restrict__ w_raw,
        const float* __restrict__ x, ulong xs, float* __restrict__ part, uint rows, uint cols, ulong off,
        uint ntok, uint kc) {
    const uint s = blockIdx.z;
    mm_body<WT_BF16, EPI_STORE>(w_raw + off, x, xs, part + (ulong)s * ntok * rows, rows, rows, cols, ntok,
                                blockIdx.y * MM_BN, 0, 1, 1.0f, 0, 0, 0, s * kc, (s + 1) * kc);
}
extern "C" __global__ void mm_splitk_sum(const float* __restrict__ part, float* __restrict__ y, ulong ys, uint rows,
                                         uint ntok, uint nsplit) {
    const ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (ulong)rows * ntok) return;
    const uint t = (uint)(i / rows), r = (uint)(i % rows);
    float a = 0.0f;
    for (uint s = 0; s < nsplit; s++) a += part[(ulong)s * ntok * rows + i];
    y[(ulong)t * ys + r] = a;
}

// hc_up_mix for hc == 4 and BF16 up weights [4*embd, cols]: out[t*embd + i] =
// (1/4) sum_c xn[t][c*embd+i] * sigmoid(W[c*embd+i] . silu(lo[t] * scale)).
// grid (ceil(embd/16), ceil(ntok/32)), block 256.
extern "C" __global__ void __launch_bounds__(256) mm_hc_up_mix_bf16(const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ lo, float lo_scale, uint cols, const float* __restrict__ xn,
        float* __restrict__ out, uint embd, uint ntok) {
    mm_body<WT_BF16, EPI_HCMIX>(w_raw + w_off, lo, cols, out, embd, 4 * embd, cols, ntok, blockIdx.y * MM_BN, 0, 1,
                                lo_scale, 1, xn, embd);
}

// mm_hc_up_mix_bf16 with F16 up weights (the MTP block).
extern "C" __global__ void __launch_bounds__(256) mm_hc_up_mix_f16(const uchar* __restrict__ w_raw, ulong w_off,
        const float* __restrict__ lo, float lo_scale, uint cols, const float* __restrict__ xn,
        float* __restrict__ out, uint embd, uint ntok) {
    mm_body<WT_F16, EPI_HCMIX>(w_raw + w_off, lo, cols, out, embd, 4 * embd, cols, ntok, blockIdx.y * MM_BN, 0, 1,
                               lo_scale, 1, xn, embd);
}

// Routed experts grouped by expert. tiles[i] = (expert, start, count) with count <= 32 over
// perm (pair ids sorted by expert); count 0 = padding. Pair p reads x row p / x_group and
// writes y row p. Weights at table[table_base + expert] + off (0 = not resident: rows zeroed).
// grid (ceil(rows/64), max_tiles), block 256.
extern "C" __global__ void __launch_bounds__(256) mmg_q6_k_tc(const ulong* __restrict__ table, uint table_base,
        const uint4* __restrict__ tiles, const uint* __restrict__ perm, const float* __restrict__ x, ulong xs,
        uint x_group, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint4 tl = tiles[blockIdx.y];
    if (tl.z == 0) return;
    const uchar* w = (const uchar*)table[table_base + tl.x];
    const uint* idx = perm + tl.y;
    if (w == 0) {
        const uint r0 = blockIdx.x * MM_BM;
        for (uint i = threadIdx.x; i < MM_BM * tl.z; i += blockDim.x) {
            const uint r = r0 + i % MM_BM, t = i / MM_BM;
            if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f;
        }
        return;
    }
    mm_body<WT_Q6K, EPI_STORE>(w + off, x, xs, y, ys, rows, cols, tl.z, 0, idx, x_group, 1.0f, 0, 0, 0);
}

// ---- int8 MMQ for Q6_K ------------------------------------------------------------------------
// Activations are quantized once per GEMM by quant_q8_32: xq[r][cols] int8, xd[r][cols/32] f32
// (x ~= xd * xq per block of 32). Weights are unpacked to int8 (q - 32) with bit operations and
// multiplied with mma.sync m16n8k16 s8; each 16-weight Q6_K scale is applied in int32, the x scale
// per 32 and the block scale d in f32. Same tiles and launch shapes as mm_q6_k_tc / mmg_q6_k_tc.

// One warp per block of 32 values of row r (stride xs floats): xd = amax / 127, xq = round(x / xd),
// and (when xsum != 0) xsum = xd * sum(xq) (Q8_1 sum for asymmetric K-quants Q4_K / Q5_K).
extern "C" __global__ void quant_q8_32(const float* __restrict__ x, ulong xs, signed char* __restrict__ xq,
                                       float* __restrict__ xd, float* __restrict__ xsum, uint nrows, uint cols) {
    const ulong gw = ((ulong)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint lane = threadIdx.x & 31, nb = cols >> 5;
    if (gw >= (ulong)nrows * nb) return;
    const uint r = (uint)(gw / nb), b = (uint)(gw % nb);
    const float v = x[(ulong)r * xs + b * 32 + lane];
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float id = am > 0.0f ? 127.0f / am : 0.0f;
    const int q = __float2int_rn(v * id);
    xq[(ulong)r * cols + b * 32 + lane] = (signed char)q;
    if (xsum) {
        float vs = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, o);
        if (lane == 0) {
            xd[(ulong)r * nb + b] = am * (1.0f / 127.0f);
            xsum[(ulong)r * nb + b] = vs;
        }
    } else if (lane == 0) {
        xd[(ulong)r * nb + b] = am * (1.0f / 127.0f);
    }
}

__device__ __forceinline__ void mmq_mma(int* c, uint a0, uint a1, uint b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ void mmq_mma_acc(int* c, uint a0, uint a1, uint b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// 2x INT8 Tensor Core throughput on sm_80+ (Ampere RTX 3090 / Blackwell RTX 5080): full 32-element K block in 1 MMA.
__device__ __forceinline__ void mmq_mma_k32(int* c, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    mmq_mma(c, a0, a1, b0);
    mmq_mma_acc(c, a2, a3, b1);
#endif
}

// Fused SwiGLU + Q8_1 quantization for MoE prefill: reads gate/up directly into (xq, xd, xsum),
// eliminating intermediate r.hidden DRAM round-trip (16 MB/layer) and 1 kernel launch/layer.
extern "C" __global__ void swiglu_to_q8_32(const float* __restrict__ gate, const float* __restrict__ up,
        signed char* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xsum,
        uint rows, uint cols, float limit) {
    const ulong gw = ((ulong)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint lane = threadIdx.x & 31, nb = cols >> 5;
    if (gw >= (ulong)rows * nb) return;
    const uint r = (uint)(gw / nb), b = (uint)(gw % nb);
    const ulong idx = (ulong)r * cols + b * 32 + lane;
    const float g = gate[idx];
    float u = up[idx];
    const float z = fminf(fmaxf(g, -80.0f), 80.0f);
    float s = g / (1.0f + __expf(-z));
    if (limit > 0.0f) {
        s = fminf(s, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float v = s * u;
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float id = am > 0.0f ? 127.0f / am : 0.0f;
    xq[idx] = (signed char)__float2int_rn(v * id);
    if (xsum) {
        float vs = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, o);
        if (lane == 0) {
            xd[(ulong)r * nb + b] = am * (1.0f / 127.0f);
            xsum[(ulong)r * nb + b] = vs;
        }
    } else if (lane == 0) {
        xd[(ulong)r * nb + b] = am * (1.0f / 127.0f);
    }
}

// The 32 weights (l0..l0+7) + 32g, g = 0..3, of a thread's row in one Q6_K half block as int8 words:
// word 8g + 2p (+1) of the row (l0 = 8p), i.e. element order of the half block.
__device__ __forceinline__ void mmq_store_w(const MmRaw& r, uint* dst, uint p) {
    #pragma unroll
    for (uint g = 0; g < 4; g++) {
        const uint q0 = (g & 1) ? r.qb0 : r.qa0, q1 = (g & 1) ? r.qb1 : r.qa1;
        const uint sh = (g >> 1) * 4, hs = 2 * g;
        const uint v0 = __vsub4(((q0 >> sh) & 0x0F0F0F0Fu) | (((r.qh0 >> hs) & 0x03030303u) << 4), 0x20202020u);
        const uint v1 = __vsub4(((q1 >> sh) & 0x0F0F0F0Fu) | (((r.qh1 >> hs) & 0x03030303u) << 4), 0x20202020u);
        *(uint2*)(dst + 8 * g + 2 * p) = make_uint2(v0, v1);
    }
}

// y[yrow(t)*ys + r] = sum_c W[r, c] * x[xrow(t), c] (x from quant_q8_32 rows), as mm_body EPI_STORE.
__device__ __forceinline__ void mmq_q6_body(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows, uint cols, uint ntok, uint t0,
        const uint* __restrict__ idx, uint x_group) {
    __shared__ __align__(16) uint Wq[MM_BM][36];  // 128 int8 per row + pad: conflict-free fragments
    __shared__ __align__(16) uint Xq[MM_BN][36];
    __shared__ int Wsc[MM_BM][9];
    __shared__ float Wd[MM_BM];
    __shared__ __align__(16) float Xd[MM_BN][4];
    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint wm = warp >> 1, wn = warp & 1, g4 = lane >> 2, t4 = lane & 3;
    const uint lr = tid >> 2, p = tid & 3;
    const uint grow = min(blockIdx.x * MM_BM + lr, rows - 1);
    const uchar* wrow = w + (ulong)grow * (cols / 256) * 210;
    const uint nb32 = cols >> 5;
    const uint xt = tid >> 3, xc = (tid & 7) * 16;
    const bool xv = t0 + xt < ntok;
    const ulong xr = xv ? (idx ? (ulong)(idx[t0 + xt] / x_group) : (ulong)(t0 + xt)) : 0;
    const signed char* xqrow = xq + xr * cols + xc;
    const float* xdrow = xd + xr * nb32;
    const bool xdl = xv && (tid & 7) == 0;

    float c[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++) { c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f; }
    MmRaw raw;
    mm_load_raw(raw, wrow, 0, p * 8);
    uint4 xv16 = xv ? *(const uint4*)xqrow : make_uint4(0, 0, 0, 0);
    float4 xd4 = xdl ? *(const float4*)xdrow : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += MM_BK) {
        mmq_store_w(raw, &Wq[lr][0], p);
        if (p == 0 || p == 2) {  // p 0: scales 0,2,4,6 of the half block; p 2: 1,3,5,7
            const uint o = p >> 1;
            #pragma unroll
            for (uint g = 0; g < 4; g++) Wsc[lr][2 * g + o] = (int)(signed char)((raw.sc >> (8 * g)) & 0xffu);
        }
        if (p == 0) Wd[lr] = mm_h2f(raw.d);
        *(uint4*)&Xq[xt][xc >> 2] = xv16;
        if ((tid & 7) == 0) *(float4*)&Xd[xt][0] = xd4;
        __syncthreads();
        if (kb + MM_BK < cols) {  // prefetch the next chunk while the tensor cores work
            mm_load_raw(raw, wrow, kb + MM_BK, p * 8);
            xv16 = xv ? *(const uint4*)(xqrow + kb + MM_BK) : make_uint4(0, 0, 0, 0);
            xd4 = xdl ? *(const float4*)(xdrow + (kb + MM_BK) / 32) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const uint ra = wm * 16 + g4;
        float ct[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++) { ct[i][0] = ct[i][1] = ct[i][2] = ct[i][3] = 0.0f; }
        #pragma unroll
        for (uint kp = 0; kp < 4; kp++) {  // 32 values: one x scale
            int is[2][4];
            #pragma unroll
            for (int i = 0; i < 2; i++) { is[i][0] = is[i][1] = is[i][2] = is[i][3] = 0; }
            #pragma unroll
            for (uint h = 0; h < 2; h++) {  // 16 values: one weight scale
                const uint kk = 2 * kp + h, kw = kk * 4 + t4;
                const uint a0 = Wq[ra][kw], a1 = Wq[ra + 8][kw];
                const int s0 = Wsc[ra][kk], s1 = Wsc[ra + 8][kk];
                #pragma unroll
                for (uint nt = 0; nt < 2; nt++) {
                    int d4[4];
                    mmq_mma(d4, a0, a1, Xq[wn * 16 + nt * 8 + g4][kw]);
                    is[nt][0] += d4[0] * s0; is[nt][1] += d4[1] * s0;
                    is[nt][2] += d4[2] * s1; is[nt][3] += d4[3] * s1;
                }
            }
            #pragma unroll
            for (uint nt = 0; nt < 2; nt++) {
                const uint tc = wn * 16 + nt * 8 + 2 * t4;
                const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                ct[nt][0] += (float)is[nt][0] * x0; ct[nt][1] += (float)is[nt][1] * x1;
                ct[nt][2] += (float)is[nt][2] * x0; ct[nt][3] += (float)is[nt][3] * x1;
            }
        }
        const float d0 = Wd[ra], d1 = Wd[ra + 8];
        #pragma unroll
        for (uint nt = 0; nt < 2; nt++) {
            c[nt][0] += ct[nt][0] * d0; c[nt][1] += ct[nt][1] * d0;
            c[nt][2] += ct[nt][2] * d1; c[nt][3] += ct[nt][3] * d1;
        }
        __syncthreads();
    }
    const uint r0 = blockIdx.x * MM_BM;
    #pragma unroll
    for (uint nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            const uint row = r0 + wm * 16 + g4 + (q >> 1) * 8;
            const uint tk = t0 + wn * 16 + nt * 8 + 2 * t4 + (q & 1);
            if (row < rows && tk < ntok) {
                const ulong yr = idx ? (ulong)idx[tk] : (ulong)tk;
                y[yr * ys + row] = c[nt][q];
            }
        }
    }
}

// Dense: grid (ceil(rows/64), ceil(ntok/32)), block 256 (x quantized: ntok rows).
extern "C" __global__ void __launch_bounds__(256) mmq8_q6_k(const uchar* __restrict__ w_raw,
        const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows,
        uint cols, ulong off, uint ntok) {
    mmq_q6_body(w_raw + off, xq, xd, y, ys, rows, cols, ntok, blockIdx.y * MM_BN, 0, 1);
}

// Grouped routed experts, as mmg_q6_k_tc (x quantized: one row per pair / x_group).
extern "C" __global__ void __launch_bounds__(256) mmgq8_q6_k(const ulong* __restrict__ table, uint table_base,
        const uint4* __restrict__ tiles, const uint* __restrict__ perm, const signed char* __restrict__ xq,
        const float* __restrict__ xd, uint x_group, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint4 tl = tiles[blockIdx.y];
    if (tl.z == 0) return;
    const uchar* w = (const uchar*)table[table_base + tl.x];
    const uint* idx = perm + tl.y;
    if (w == 0) {
        const uint r0 = blockIdx.x * MM_BM;
        for (uint i = threadIdx.x; i < MM_BM * tl.z; i += blockDim.x) {
            const uint r = r0 + i % MM_BM, t = i / MM_BM;
            if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f;
        }
        return;
    }
    mmq_q6_body(w + off, xq, xd, y, ys, rows, cols, tl.z, 0, idx, x_group);
}

// Larger-tile int8 MMQ for Q6_K: 128 weight rows x BN (64 dense, 32 grouped) tokens per 256-thread block.
// Each warp computes 32 M-rows (2 x 16) x (BN/2) N-cols (4 or 2 x 8), halving global weight/X reads
// and Q6_K unpack work relative to the 64x32 tile. Same arithmetic order per K-32 block.
template <uint BN>
__device__ __forceinline__ void mmq_q6_body_128(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows, uint cols, uint ntok, uint t0,
        const uint* __restrict__ idx, uint x_group) {
    constexpr uint NT = BN / 16;  // 4 for BN=64, 2 for BN=32
    __shared__ __align__(16) uint Wq[128][36];
    __shared__ __align__(16) uint Xq[BN][36];
    __shared__ signed char Wsc[128][12];
    __shared__ float Wd[128];
    __shared__ __align__(16) float Xd[BN][4];

    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool narrow = (BN == 32 && ntok <= 16);
    const uint wm = narrow ? warp : (warp >> 1);
    const uint wn = narrow ? 0u : (warp & 1);
    const uint g4 = lane >> 2, t4 = lane & 3;
    const uint lr0 = tid >> 2, lr1 = lr0 + 64, p = tid & 3;
    const uint grow0 = min(blockIdx.x * 128 + lr0, rows - 1);
    const uint grow1 = min(blockIdx.x * 128 + lr1, rows - 1);
    const ulong row_bytes = (ulong)(cols / 256) * 210;
    const uchar* wrow0 = w + (ulong)grow0 * row_bytes;
    const uchar* wrow1 = w + (ulong)grow1 * row_bytes;
    const uint nb32 = cols >> 5;

    // X load: BN=64 -> 4 threads/row (32 B/thread = 2x uint4); BN=32 -> 8 threads/row (16 B/thread = 1x uint4)
    const uint xt = BN == 64 ? (tid >> 2) : (tid >> 3);
    const uint xc = BN == 64 ? ((tid & 3) * 32) : ((tid & 7) * 16);
    const bool xv = t0 + xt < ntok;
    const ulong xr = xv ? (idx ? (ulong)(idx[t0 + xt] / x_group) : (ulong)(t0 + xt)) : 0;
    const signed char* xqrow = xq + xr * cols + xc;
    const float* xdrow = xd + xr * nb32;
    const bool xdl = xv && (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0));

    float c[2][NT][4];
    #pragma unroll
    for (uint mt = 0; mt < 2; mt++)
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) { c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.0f; }

    MmRaw raw0, raw1;
    mm_load_raw(raw0, wrow0, 0, p * 8);
    mm_load_raw(raw1, wrow1, 0, p * 8);
    uint4 xv0 = xv ? *(const uint4*)xqrow : make_uint4(0, 0, 0, 0);
    uint4 xv1 = (BN == 64 && xv) ? *(const uint4*)(xqrow + 16) : make_uint4(0, 0, 0, 0);
    float4 xd4 = xdl ? *(const float4*)xdrow : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += MM_BK) {
        mmq_store_w(raw0, &Wq[lr0][0], p);
        mmq_store_w(raw1, &Wq[lr1][0], p);
        if (p == 0 || p == 2) {
            const uint o = p >> 1;
            #pragma unroll
            for (uint g = 0; g < 4; g++) {
                Wsc[lr0][2 * g + o] = (signed char)((raw0.sc >> (8 * g)) & 0xffu);
                Wsc[lr1][2 * g + o] = (signed char)((raw1.sc >> (8 * g)) & 0xffu);
            }
        }
        if (p == 0) {
            Wd[lr0] = mm_h2f(raw0.d);
            Wd[lr1] = mm_h2f(raw1.d);
        }
        *(uint4*)&Xq[xt][xc >> 2] = xv0;
        if (BN == 64) *(uint4*)&Xq[xt][(xc >> 2) + 4] = xv1;
        if (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0)) *(float4*)&Xd[xt][0] = xd4;
        __syncthreads();

        if (kb + MM_BK < cols) {
            mm_load_raw(raw0, wrow0, kb + MM_BK, p * 8);
            mm_load_raw(raw1, wrow1, kb + MM_BK, p * 8);
            xv0 = xv ? *(const uint4*)(xqrow + kb + MM_BK) : make_uint4(0, 0, 0, 0);
            if (BN == 64) xv1 = xv ? *(const uint4*)(xqrow + kb + MM_BK + 16) : make_uint4(0, 0, 0, 0);
            xd4 = xdl ? *(const float4*)(xdrow + (kb + MM_BK) / 32) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        if (narrow) {
            const uint ra = wm * 16 + g4;
            const float d0 = Wd[ra], d1 = Wd[ra + 8];
            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int is[NT][4];
                #pragma unroll
                for (uint h = 0; h < 2; h++) {
                    const uint kk = 2 * kp + h, kw = kk * 4 + t4;
                    const uint a0 = Wq[ra][kw], a1 = Wq[ra + 8][kw];
                    const int s0 = (int)Wsc[ra][kk], s1 = (int)Wsc[ra + 8][kk];
                    #pragma unroll
                    for (uint nt = 0; nt < NT; nt++) {
                        int d4[4];
                        mmq_mma(d4, a0, a1, Xq[nt * 8 + g4][kw]);
                        if (h == 0) {
                            is[nt][0] = d4[0] * s0; is[nt][1] = d4[1] * s0;
                            is[nt][2] = d4[2] * s1; is[nt][3] = d4[3] * s1;
                        } else {
                            is[nt][0] += d4[0] * s0; is[nt][1] += d4[1] * s0;
                            is[nt][2] += d4[2] * s1; is[nt][3] += d4[3] * s1;
                        }
                    }
                }
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    c[0][nt][0] = fmaf((float)is[nt][0], d0 * x0, c[0][nt][0]);
                    c[0][nt][1] = fmaf((float)is[nt][1], d0 * x1, c[0][nt][1]);
                    c[0][nt][2] = fmaf((float)is[nt][2], d1 * x0, c[0][nt][2]);
                    c[0][nt][3] = fmaf((float)is[nt][3], d1 * x1, c[0][nt][3]);
                }
            }
        } else {
            float d0[2], d1[2];
            #pragma unroll
            for (uint mt = 0; mt < 2; mt++) {
                const uint ra = wm * 32 + mt * 16 + g4;
                d0[mt] = Wd[ra];
                d1[mt] = Wd[ra + 8];
            }

            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int is[2][NT][4];
                #pragma unroll
                for (uint h = 0; h < 2; h++) {
                    const uint kk = 2 * kp + h, kw = kk * 4 + t4;
                    uint b[NT];
                    #pragma unroll
                    for (uint nt = 0; nt < NT; nt++) b[nt] = Xq[wn * (BN / 2) + nt * 8 + g4][kw];
                    #pragma unroll
                    for (uint mt = 0; mt < 2; mt++) {
                        const uint ra = wm * 32 + mt * 16 + g4;
                        const uint a0 = Wq[ra][kw], a1 = Wq[ra + 8][kw];
                        const int s0 = (int)Wsc[ra][kk], s1 = (int)Wsc[ra + 8][kk];
                        #pragma unroll
                        for (uint nt = 0; nt < NT; nt++) {
                            int d4[4];
                            mmq_mma(d4, a0, a1, b[nt]);
                            if (h == 0) {
                                is[mt][nt][0] = d4[0] * s0; is[mt][nt][1] = d4[1] * s0;
                                is[mt][nt][2] = d4[2] * s1; is[mt][nt][3] = d4[3] * s1;
                            } else {
                                is[mt][nt][0] += d4[0] * s0; is[mt][nt][1] += d4[1] * s0;
                                is[mt][nt][2] += d4[2] * s1; is[mt][nt][3] += d4[3] * s1;
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = wn * (BN / 2) + nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    #pragma unroll
                    for (uint mt = 0; mt < 2; mt++) {
                        c[mt][nt][0] = fmaf((float)is[mt][nt][0], d0[mt] * x0, c[mt][nt][0]);
                        c[mt][nt][1] = fmaf((float)is[mt][nt][1], d0[mt] * x1, c[mt][nt][1]);
                        c[mt][nt][2] = fmaf((float)is[mt][nt][2], d1[mt] * x0, c[mt][nt][2]);
                        c[mt][nt][3] = fmaf((float)is[mt][nt][3], d1[mt] * x1, c[mt][nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint r0 = blockIdx.x * 128;
    const uint nmt = narrow ? 1u : 2u;
    const uint r_base = narrow ? (wm * 16) : (wm * 32);
    for (uint mt = 0; mt < nmt; mt++) {
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) {
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                const uint row = r0 + r_base + mt * 16 + g4 + (q >> 1) * 8;
                const uint tk = t0 + wn * (BN / 2) + nt * 8 + 2 * t4 + (q & 1);
                if (row < rows && tk < ntok) {
                    const ulong yr = idx ? (ulong)idx[tk] : (ulong)tk;
                    y[yr * ys + row] = c[mt][nt][q];
                }
            }
        }
    }
}

// Dense 128x64: grid (ceil(rows/128), ceil(ntok/64)), block 256.
extern "C" __global__ void __launch_bounds__(256) mmq8_q6_k_128x64(const uchar* __restrict__ w_raw,
        const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows,
        uint cols, ulong off, uint ntok) {
    mmq_q6_body_128<64>(w_raw + off, xq, xd, y, ys, rows, cols, ntok, blockIdx.y * 64, 0, 1);
}

// Grouped routed experts 128x32: grid (ceil(rows/128), max_tiles), block 256.
extern "C" __global__ void __launch_bounds__(256) mmgq8_q6_k_128x32(const ulong* __restrict__ table, uint table_base,
        const uint4* __restrict__ tiles, const uint* __restrict__ perm, const signed char* __restrict__ xq,
        const float* __restrict__ xd, uint x_group, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint4 tl = tiles[blockIdx.y];
    if (tl.z == 0) return;
    const uchar* w = (const uchar*)table[table_base + tl.x];
    const uint* idx = perm + tl.y;
    if (w == 0) {
        const uint r0 = blockIdx.x * 128;
        for (uint i = threadIdx.x; i < 128 * tl.z; i += blockDim.x) {
            const uint r = r0 + i % 128, t = i / 128;
            if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f;
        }
        return;
    }
    mmq_q6_body_128<32>(w + off, xq, xd, y, ys, rows, cols, tl.z, 0, idx, x_group);
}

// ---- Multi-quant int8 MMQ (Q8_0, Q4_K, Q5_K): 128x64 dense & 128x32 dynamic-warp grouped ------
// Q8_0: block of 32 int8 + f16 scale (34 B). One 128-elem K-step = 4 blocks; thread (lr, p) loads
// block p directly into Wq[lr][8p..8p+7] and Wd[lr][p]. Zero bit unpacking, direct s8 MMA accum.
struct Q8Raw {
    uint q[8];
    ushort d;
};
__device__ __forceinline__ void mmq_load_q8(Q8Raw& r, const uchar* wrow, uint kb, uint p, uint nb32) {
    const uint b = (kb >> 5) + p;
    if (b >= nb32) {
        r.d = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) r.q[i] = 0;
        return;
    }
    const uchar* blk = wrow + (ulong)b * 34;
    r.d = *(const ushort*)blk;
    const uchar* qs = blk + 2;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.q[i] = mm_ld32(qs + 4 * i);
}
__device__ __forceinline__ float4 mmq_load_xd4(const float* xdrow, uint b0, uint nb32) {
    if (b0 + 4 <= nb32 && (((ulong)(xdrow + b0)) & 15ull) == 0ull) {
        return *(const float4*)(xdrow + b0);
    }
    return make_float4(
        b0     < nb32 ? xdrow[b0]     : 0.0f,
        b0 + 1 < nb32 ? xdrow[b0 + 1] : 0.0f,
        b0 + 2 < nb32 ? xdrow[b0 + 2] : 0.0f,
        b0 + 3 < nb32 ? xdrow[b0 + 3] : 0.0f);
}

template <uint BN>
__device__ __forceinline__ void mmq_q8_body_128(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows, uint cols, uint ntok, uint t0,
        const uint* __restrict__ idx, uint x_group) {
    constexpr uint NT = BN / 16;
    __shared__ __align__(16) uint Wq[128][36];
    __shared__ __align__(16) uint Xq[BN][36];
    __shared__ __align__(16) float Wd[128][4];
    __shared__ __align__(16) float Xd[BN][4];

    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool narrow = (BN == 32 && ntok <= 16);
    const uint wm = narrow ? warp : (warp >> 1);
    const uint wn = narrow ? 0u : (warp & 1);
    const uint g4 = lane >> 2, t4 = lane & 3;
    const uint lr0 = tid >> 2, lr1 = lr0 + 64, p = tid & 3;
    const uint grow0 = min(blockIdx.x * 128 + lr0, rows - 1);
    const uint grow1 = min(blockIdx.x * 128 + lr1, rows - 1);
    const ulong row_bytes = (ulong)(cols >> 5) * 34;
    const uchar* wrow0 = w + (ulong)grow0 * row_bytes;
    const uchar* wrow1 = w + (ulong)grow1 * row_bytes;
    const uint nb32 = cols >> 5;

    const uint xt = BN == 64 ? (tid >> 2) : (tid >> 3);
    const uint xc = BN == 64 ? ((tid & 3) * 32) : ((tid & 7) * 16);
    const bool xv = t0 + xt < ntok;
    const ulong xr = xv ? (idx ? (ulong)(idx[t0 + xt] / x_group) : (ulong)(t0 + xt)) : 0;
    const signed char* xqrow = xq + xr * cols + xc;
    const float* xdrow = xd + xr * nb32;
    const bool xdl = xv && (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0));

    float c[2][NT][4];
    #pragma unroll
    for (uint mt = 0; mt < 2; mt++)
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) { c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.0f; }

    Q8Raw raw0, raw1;
    mmq_load_q8(raw0, wrow0, 0, p, nb32);
    mmq_load_q8(raw1, wrow1, 0, p, nb32);
    uint4 xv0 = (xv && xc < cols) ? *(const uint4*)xqrow : make_uint4(0, 0, 0, 0);
    uint4 xv1 = (BN == 64 && xv && xc + 16 < cols) ? *(const uint4*)(xqrow + 16) : make_uint4(0, 0, 0, 0);
    float4 xd4 = xdl ? mmq_load_xd4(xdrow, 0, nb32) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += MM_BK) {
        *(uint4*)&Wq[lr0][p * 8] = make_uint4(raw0.q[0], raw0.q[1], raw0.q[2], raw0.q[3]);
        *(uint4*)&Wq[lr0][p * 8 + 4] = make_uint4(raw0.q[4], raw0.q[5], raw0.q[6], raw0.q[7]);
        *(uint4*)&Wq[lr1][p * 8] = make_uint4(raw1.q[0], raw1.q[1], raw1.q[2], raw1.q[3]);
        *(uint4*)&Wq[lr1][p * 8 + 4] = make_uint4(raw1.q[4], raw1.q[5], raw1.q[6], raw1.q[7]);
        Wd[lr0][p] = mm_h2f(raw0.d);
        Wd[lr1][p] = mm_h2f(raw1.d);
        *(uint4*)&Xq[xt][xc >> 2] = xv0;
        if (BN == 64) *(uint4*)&Xq[xt][(xc >> 2) + 4] = xv1;
        if (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0)) *(float4*)&Xd[xt][0] = xd4;
        __syncthreads();

        if (kb + MM_BK < cols) {
            const uint kbn = kb + MM_BK;
            mmq_load_q8(raw0, wrow0, kbn, p, nb32);
            mmq_load_q8(raw1, wrow1, kbn, p, nb32);
            xv0 = (xv && kbn + xc < cols) ? *(const uint4*)(xqrow + kbn) : make_uint4(0, 0, 0, 0);
            if (BN == 64) xv1 = (xv && kbn + xc + 16 < cols) ? *(const uint4*)(xqrow + kbn + 16) : make_uint4(0, 0, 0, 0);
            xd4 = xdl ? mmq_load_xd4(xdrow, kbn >> 5, nb32) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        if (narrow) {
            const uint ra = wm * 16 + g4;
            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int acc[NT][4];
                const uint kw0 = kp * 8 + t4, kw1 = kw0 + 4;
                const uint a00 = Wq[ra][kw0], a10 = Wq[ra + 8][kw0];
                const uint a01 = Wq[ra][kw1], a11 = Wq[ra + 8][kw1];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    mmq_mma_k32(acc[nt], a00, a10, a01, a11, Xq[nt * 8 + g4][kw0], Xq[nt * 8 + g4][kw1]);
                }
                const float d0 = Wd[ra][kp], d1 = Wd[ra + 8][kp];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    c[0][nt][0] = fmaf((float)acc[nt][0], d0 * x0, c[0][nt][0]);
                    c[0][nt][1] = fmaf((float)acc[nt][1], d0 * x1, c[0][nt][1]);
                    c[0][nt][2] = fmaf((float)acc[nt][2], d1 * x0, c[0][nt][2]);
                    c[0][nt][3] = fmaf((float)acc[nt][3], d1 * x1, c[0][nt][3]);
                }
            }
        } else {
            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int acc[2][NT][4];
                const uint kw0 = kp * 8 + t4, kw1 = kw0 + 4;
                uint b0[NT], b1[NT];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    b0[nt] = Xq[wn * (BN / 2) + nt * 8 + g4][kw0];
                    b1[nt] = Xq[wn * (BN / 2) + nt * 8 + g4][kw1];
                }
                #pragma unroll
                for (uint mt = 0; mt < 2; mt++) {
                    const uint ra = wm * 32 + mt * 16 + g4;
                    const uint a00 = Wq[ra][kw0], a10 = Wq[ra + 8][kw0];
                    const uint a01 = Wq[ra][kw1], a11 = Wq[ra + 8][kw1];
                    #pragma unroll
                    for (uint nt = 0; nt < NT; nt++) {
                        mmq_mma_k32(acc[mt][nt], a00, a10, a01, a11, b0[nt], b1[nt]);
                    }
                }
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = wn * (BN / 2) + nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    #pragma unroll
                    for (uint mt = 0; mt < 2; mt++) {
                        const uint ra = wm * 32 + mt * 16 + g4;
                        const float d0 = Wd[ra][kp], d1 = Wd[ra + 8][kp];
                        c[mt][nt][0] = fmaf((float)acc[mt][nt][0], d0 * x0, c[mt][nt][0]);
                        c[mt][nt][1] = fmaf((float)acc[mt][nt][1], d0 * x1, c[mt][nt][1]);
                        c[mt][nt][2] = fmaf((float)acc[mt][nt][2], d1 * x0, c[mt][nt][2]);
                        c[mt][nt][3] = fmaf((float)acc[mt][nt][3], d1 * x1, c[mt][nt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint r0 = blockIdx.x * 128;
    const uint nmt = narrow ? 1u : 2u;
    const uint r_base = narrow ? (wm * 16) : (wm * 32);
    for (uint mt = 0; mt < nmt; mt++) {
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) {
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                const uint row = r0 + r_base + mt * 16 + g4 + (q >> 1) * 8;
                const uint tk = t0 + wn * (BN / 2) + nt * 8 + 2 * t4 + (q & 1);
                if (row < rows && tk < ntok) {
                    const ulong yr = idx ? (ulong)idx[tk] : (ulong)tk;
                    y[yr * ys + row] = c[mt][nt][q];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) mmq8_q8_0_128x64(const uchar* __restrict__ w_raw,
        const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows,
        uint cols, ulong off, uint ntok) {
    mmq_q8_body_128<64>(w_raw + off, xq, xd, y, ys, rows, cols, ntok, blockIdx.y * 64, 0, 1);
}
extern "C" __global__ void __launch_bounds__(256) mmq8_q8_0_128x32(const uchar* __restrict__ w_raw,
        const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows,
        uint cols, ulong off, uint ntok) {
    mmq_q8_body_128<32>(w_raw + off, xq, xd, y, ys, rows, cols, ntok, blockIdx.y * 32, 0, 1);
}
// Small-M (rows <= 512) Q8_0 int8 Tensor Core GEMM (64x32 tile, 256 threads = 4x2 warps, each 16x16):
// doubles grid parallelism on wide shapes like hc_*_down_inject (260x8192, n=512 -> 80 blocks vs 24).
extern "C" __global__ void __launch_bounds__(256) mmq8_q8_0_64x32(const uchar* __restrict__ w_raw,
        const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, ulong ys, uint rows,
        uint cols, ulong off, uint ntok) {
    const uchar* w = w_raw + off;
    const uint t0 = blockIdx.y * 32;
    __shared__ __align__(16) uint Wq[64][36];
    __shared__ __align__(16) uint Xq[32][36];
    __shared__ __align__(16) float Wd[64][4];
    __shared__ __align__(16) float Xd[32][4];

    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint wm = warp >> 1, wn = warp & 1;
    const uint g4 = lane >> 2, t4 = lane & 3;
    const uint lr0 = tid >> 2, p = tid & 3;
    const uint grow0 = min(blockIdx.x * 64 + lr0, rows - 1);
    const ulong row_bytes = (ulong)(cols >> 5) * 34;
    const uchar* wrow0 = w + (ulong)grow0 * row_bytes;
    const uint nb32 = cols >> 5;

    const uint xt = tid >> 3, xc = (tid & 7) * 16;
    const bool xv = t0 + xt < ntok;
    const signed char* xqrow = xq + (ulong)(xv ? (t0 + xt) : 0) * cols + xc;
    const float* xdrow = xd + (ulong)(xv ? (t0 + xt) : 0) * nb32;
    const bool xdl = xv && ((tid & 7) == 0);

    float c[2][4];
    #pragma unroll
    for (uint nt = 0; nt < 2; nt++) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;

    Q8Raw raw0;
    mmq_load_q8(raw0, wrow0, 0, p, nb32);
    uint4 xv0 = (xv && xc < cols) ? *(const uint4*)xqrow : make_uint4(0, 0, 0, 0);
    float4 xd4 = xdl ? mmq_load_xd4(xdrow, 0, nb32) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += MM_BK) {
        *(uint4*)&Wq[lr0][p * 8] = make_uint4(raw0.q[0], raw0.q[1], raw0.q[2], raw0.q[3]);
        *(uint4*)&Wq[lr0][p * 8 + 4] = make_uint4(raw0.q[4], raw0.q[5], raw0.q[6], raw0.q[7]);
        Wd[lr0][p] = mm_h2f(raw0.d);
        *(uint4*)&Xq[xt][xc >> 2] = xv0;
        if ((tid & 7) == 0) *(float4*)&Xd[xt][0] = xd4;
        __syncthreads();

        if (kb + MM_BK < cols) {
            const uint kbn = kb + MM_BK;
            mmq_load_q8(raw0, wrow0, kbn, p, nb32);
            xv0 = (xv && kbn + xc < cols) ? *(const uint4*)(xqrow + kbn) : make_uint4(0, 0, 0, 0);
            xd4 = xdl ? mmq_load_xd4(xdrow, kbn >> 5, nb32) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        const uint ra = wm * 16 + g4;
        #pragma unroll
        for (uint kp = 0; kp < 4; kp++) {
            int acc[2][4];
            const uint kw0 = kp * 8 + t4, kw1 = kw0 + 4;
            const uint a00 = Wq[ra][kw0], a10 = Wq[ra + 8][kw0];
            const uint a01 = Wq[ra][kw1], a11 = Wq[ra + 8][kw1];
            #pragma unroll
            for (uint nt = 0; nt < 2; nt++) {
                const uint rb = wn * 16 + nt * 8 + g4;
                mmq_mma_k32(acc[nt], a00, a10, a01, a11, Xq[rb][kw0], Xq[rb][kw1]);
            }
            const float d0 = Wd[ra][kp], d1 = Wd[ra + 8][kp];
            #pragma unroll
            for (uint nt = 0; nt < 2; nt++) {
                const uint tc = wn * 16 + nt * 8 + 2 * t4;
                const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                c[nt][0] = fmaf((float)acc[nt][0], d0 * x0, c[nt][0]);
                c[nt][1] = fmaf((float)acc[nt][1], d0 * x1, c[nt][1]);
                c[nt][2] = fmaf((float)acc[nt][2], d1 * x0, c[nt][2]);
                c[nt][3] = fmaf((float)acc[nt][3], d1 * x1, c[nt][3]);
            }
        }
        __syncthreads();
    }

    const uint r0 = blockIdx.x * 64 + wm * 16 + g4;
    #pragma unroll
    for (uint nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            const uint row = r0 + (q >> 1) * 8;
            const uint tk = t0 + wn * 16 + nt * 8 + 2 * t4 + (q & 1);
            if (row < rows && tk < ntok) {
                y[(ulong)tk * ys + row] = c[nt][q];
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) mmgq8_q8_0_128x32(const ulong* __restrict__ table, uint table_base,
        const uint4* __restrict__ tiles, const uint* __restrict__ perm, const signed char* __restrict__ xq,
        const float* __restrict__ xd, uint x_group, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint4 tl = tiles[blockIdx.y];
    if (tl.z == 0) return;
    const uchar* w = (const uchar*)table[table_base + tl.x];
    const uint* idx = perm + tl.y;
    if (w == 0) {
        const uint r0 = blockIdx.x * 128;
        for (uint i = threadIdx.x; i < 128 * tl.z; i += blockDim.x) {
            const uint r = r0 + i % 128, t = i / 128;
            if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f;
        }
        return;
    }
    mmq_q8_body_128<32>(w + off, xq, xd, y, ys, rows, cols, tl.z, 0, idx, x_group);
}

// Q4_K (144 B / 256) & Q5_K (176 B / 256) int8 MMQ: unsigned q in [0..15] or [0..31] fits in s8.
// Uses Q8_1 activations (xd = scale, xsum = scale * sum(xq)) for the asymmetric -dmin*m*sum(x) term.
template <bool IS_Q5>
struct K45Raw {
    uint q[4];
    uint qh[4];  // only used when IS_Q5
    ushort d, dmin;
    uint sc0, sc1, sc2;
};
template <bool IS_Q5>
__device__ __forceinline__ void mmq_load_k45(K45Raw<IS_Q5>& r, const uchar* wrow, uint kb, uint p) {
    constexpr ulong BS = IS_Q5 ? 176 : 144;
    constexpr uint QS_OFF = IS_Q5 ? 48 : 16;
    const uchar* blk = wrow + (ulong)(kb >> 8) * BS;
    const uint half = (kb >> 7) & 1;
    const uint sub2 = p >> 1, o16 = (p & 1) * 16;
    const uchar* qs = blk + QS_OFF + half * 64 + sub2 * 32 + o16;
    if (((ulong)blk & 15ull) == 0ull) {
        const uint4 v = *(const uint4*)qs;
        r.q[0] = v.x; r.q[1] = v.y; r.q[2] = v.z; r.q[3] = v.w;
        if (IS_Q5) {
            const uint4 vh = *(const uint4*)(blk + 16 + o16);
            r.qh[0] = vh.x; r.qh[1] = vh.y; r.qh[2] = vh.z; r.qh[3] = vh.w;
        }
        if (p == 0) {
            const uint4 hdr = *(const uint4*)blk;
            r.d = (ushort)(hdr.x & 0xFFFFu);
            r.dmin = (ushort)(hdr.x >> 16);
            r.sc0 = hdr.y; r.sc1 = hdr.z; r.sc2 = hdr.w;
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) r.q[i] = mm_ld32(qs + 4 * i);
    if (IS_Q5) {
        const uchar* qh = blk + 16 + o16;
        #pragma unroll
        for (int i = 0; i < 4; i++) r.qh[i] = mm_ld32(qh + 4 * i);
    }
    if (p == 0) {
        r.d = *(const ushort*)blk;
        r.dmin = *(const ushort*)(blk + 2);
        r.sc0 = mm_ld32(blk + 4);
        r.sc1 = mm_ld32(blk + 8);
        r.sc2 = mm_ld32(blk + 12);
    }
}
template <bool IS_Q5>
__device__ __forceinline__ void mmq_store_k45(const K45Raw<IS_Q5>& r, uint* wq_row, float* wd_row, float* wm_row, uint kb, uint p) {
    const uint half = (kb >> 7) & 1;
    const uint sub2 = p >> 1, o4 = (p & 1) * 4;
    const uint j_lo = half * 4 + sub2 * 2;
    const uint j_hi = j_lo + 1;
    constexpr uint BIAS4 = IS_Q5 ? 0x10101010u : 0x08080808u;
    constexpr float BIAS_F = IS_Q5 ? 16.0f : 8.0f;
    uint lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint v_lo = r.q[i] & 0x0F0F0F0Fu;
        uint v_hi = (r.q[i] >> 4) & 0x0F0F0F0Fu;
        if (IS_Q5) {
            v_lo |= ((r.qh[i] >> j_lo) & 0x01010101u) << 4;
            v_hi |= ((r.qh[i] >> j_hi) & 0x01010101u) << 4;
        }
        // Center q around 0 (-8..7 for Q4_K, -16..15 for Q5_K) and fold BIAS_F*d*sc into the
        // exact FP32 xsum term: cuts int8 activation quantization noise ~2x on heavy-tailed SwiGLU.
        lo[i] = __vsub4(v_lo, BIAS4);
        hi[i] = __vsub4(v_hi, BIAS4);
    }
    *(uint4*)(wq_row + sub2 * 16 + o4) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *(uint4*)(wq_row + sub2 * 16 + 8 + o4) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    if (p == 0) {
        const float d = mm_h2f(r.d), dmin = mm_h2f(r.dmin);
        const uint s0 = r.sc0, s1 = r.sc1, s2 = r.sc2;
        if (half == 0) {
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                const uint sc = (s0 >> (8 * j)) & 63u;
                const uint m = (s1 >> (8 * j)) & 63u;
                const float dsc = d * (float)sc;
                wd_row[j] = dsc;
                wm_row[j] = dmin * (float)m - BIAS_F * dsc;
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                const uint b2 = (s2 >> (8 * j)) & 0xffu;
                const uint sc = (b2 & 0xfu) | ((((s0 >> (8 * j)) >> 6) & 3u) << 4);
                const uint m = (b2 >> 4) | ((((s1 >> (8 * j)) >> 6) & 3u) << 4);
                const float dsc = d * (float)sc;
                wd_row[j] = dsc;
                wm_row[j] = dmin * (float)m - BIAS_F * dsc;
            }
        }
    }
}

template <bool IS_Q5, uint BN>
__device__ __forceinline__ void mmq_k45_body_128(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, const float* __restrict__ xsum, float* __restrict__ y, ulong ys, uint rows,
        uint cols, uint ntok, uint t0, const uint* __restrict__ idx, uint x_group) {
    constexpr uint NT = BN / 16;
    constexpr ulong BS = IS_Q5 ? 176 : 144;
    __shared__ __align__(16) uint Wq[128][36];
    __shared__ __align__(16) uint Xq[BN][36];
    __shared__ __align__(16) float Wd[128][4];
    __shared__ __align__(16) float Wm[128][4];
    __shared__ __align__(16) float Xd[BN][4];
    __shared__ __align__(16) float Xs[BN][4];

    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool narrow = (BN == 32 && ntok <= 16);
    const uint wm = narrow ? warp : (warp >> 1);
    const uint wn = narrow ? 0u : (warp & 1);
    const uint g4 = lane >> 2, t4 = lane & 3;
    const uint lr0 = tid >> 2, lr1 = lr0 + 64, p = tid & 3;
    const uint grow0 = min(blockIdx.x * 128 + lr0, rows - 1);
    const uint grow1 = min(blockIdx.x * 128 + lr1, rows - 1);
    const ulong row_bytes = (ulong)(cols >> 8) * BS;
    const uchar* wrow0 = w + (ulong)grow0 * row_bytes;
    const uchar* wrow1 = w + (ulong)grow1 * row_bytes;
    const uint nb32 = cols >> 5;

    const uint xt = BN == 64 ? (tid >> 2) : (tid >> 3);
    const uint xc = BN == 64 ? ((tid & 3) * 32) : ((tid & 7) * 16);
    const bool xv = t0 + xt < ntok;
    const ulong xr = xv ? (idx ? (ulong)(idx[t0 + xt] / x_group) : (ulong)(t0 + xt)) : 0;
    const signed char* xqrow = xq + xr * cols + xc;
    const float* xdrow = xd + xr * nb32;
    const float* xsrow = xsum + xr * nb32;
    const bool xdl = xv && (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0));

    float c[2][NT][4];
    #pragma unroll
    for (uint mt = 0; mt < 2; mt++)
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) { c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.0f; }

    K45Raw<IS_Q5> raw0, raw1;
    mmq_load_k45<IS_Q5>(raw0, wrow0, 0, p);
    mmq_load_k45<IS_Q5>(raw1, wrow1, 0, p);
    uint4 xv0 = xv ? *(const uint4*)xqrow : make_uint4(0, 0, 0, 0);
    uint4 xv1 = (BN == 64 && xv) ? *(const uint4*)(xqrow + 16) : make_uint4(0, 0, 0, 0);
    float4 xd4 = xdl ? *(const float4*)xdrow : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xs4 = xdl ? *(const float4*)xsrow : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = 0; kb < cols; kb += MM_BK) {
        mmq_store_k45<IS_Q5>(raw0, &Wq[lr0][0], &Wd[lr0][0], &Wm[lr0][0], kb, p);
        mmq_store_k45<IS_Q5>(raw1, &Wq[lr1][0], &Wd[lr1][0], &Wm[lr1][0], kb, p);
        *(uint4*)&Xq[xt][xc >> 2] = xv0;
        if (BN == 64) *(uint4*)&Xq[xt][(xc >> 2) + 4] = xv1;
        if (BN == 64 ? ((tid & 3) == 0) : ((tid & 7) == 0)) {
            *(float4*)&Xd[xt][0] = xd4;
            *(float4*)&Xs[xt][0] = xs4;
        }
        __syncthreads();

        if (kb + MM_BK < cols) {
            mmq_load_k45<IS_Q5>(raw0, wrow0, kb + MM_BK, p);
            mmq_load_k45<IS_Q5>(raw1, wrow1, kb + MM_BK, p);
            xv0 = xv ? *(const uint4*)(xqrow + kb + MM_BK) : make_uint4(0, 0, 0, 0);
            if (BN == 64) xv1 = xv ? *(const uint4*)(xqrow + kb + MM_BK + 16) : make_uint4(0, 0, 0, 0);
            xd4 = xdl ? *(const float4*)(xdrow + (kb + MM_BK) / 32) : make_float4(0.f, 0.f, 0.f, 0.f);
            xs4 = xdl ? *(const float4*)(xsrow + (kb + MM_BK) / 32) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        if (narrow) {
            const uint ra = wm * 16 + g4;
            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int acc[NT][4];
                const uint kw0 = kp * 8 + t4, kw1 = kw0 + 4;
                const uint a00 = Wq[ra][kw0], a10 = Wq[ra + 8][kw0];
                const uint a01 = Wq[ra][kw1], a11 = Wq[ra + 8][kw1];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    mmq_mma_k32(acc[nt], a00, a10, a01, a11, Xq[nt * 8 + g4][kw0], Xq[nt * 8 + g4][kw1]);
                }
                const float d0 = Wd[ra][kp], d1 = Wd[ra + 8][kp];
                const float m0 = Wm[ra][kp], m1 = Wm[ra + 8][kp];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    const float s0 = Xs[tc][kp], s1 = Xs[tc + 1][kp];
                    c[0][nt][0] = fmaf((float)acc[nt][0], d0 * x0, fmaf(-m0, s0, c[0][nt][0]));
                    c[0][nt][1] = fmaf((float)acc[nt][1], d0 * x1, fmaf(-m0, s1, c[0][nt][1]));
                    c[0][nt][2] = fmaf((float)acc[nt][2], d1 * x0, fmaf(-m1, s0, c[0][nt][2]));
                    c[0][nt][3] = fmaf((float)acc[nt][3], d1 * x1, fmaf(-m1, s1, c[0][nt][3]));
                }
            }
        } else {
            #pragma unroll
            for (uint kp = 0; kp < 4; kp++) {
                int acc[2][NT][4];
                const uint kw0 = kp * 8 + t4, kw1 = kw0 + 4;
                uint b0[NT], b1[NT];
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    b0[nt] = Xq[wn * (BN / 2) + nt * 8 + g4][kw0];
                    b1[nt] = Xq[wn * (BN / 2) + nt * 8 + g4][kw1];
                }
                #pragma unroll
                for (uint mt = 0; mt < 2; mt++) {
                    const uint ra = wm * 32 + mt * 16 + g4;
                    const uint a00 = Wq[ra][kw0], a10 = Wq[ra + 8][kw0];
                    const uint a01 = Wq[ra][kw1], a11 = Wq[ra + 8][kw1];
                    #pragma unroll
                    for (uint nt = 0; nt < NT; nt++) {
                        mmq_mma_k32(acc[mt][nt], a00, a10, a01, a11, b0[nt], b1[nt]);
                    }
                }
                #pragma unroll
                for (uint nt = 0; nt < NT; nt++) {
                    const uint tc = wn * (BN / 2) + nt * 8 + 2 * t4;
                    const float x0 = Xd[tc][kp], x1 = Xd[tc + 1][kp];
                    const float s0 = Xs[tc][kp], s1 = Xs[tc + 1][kp];
                    #pragma unroll
                    for (uint mt = 0; mt < 2; mt++) {
                        const uint ra = wm * 32 + mt * 16 + g4;
                        const float d0 = Wd[ra][kp], d1 = Wd[ra + 8][kp];
                        const float m0 = Wm[ra][kp], m1 = Wm[ra + 8][kp];
                        c[mt][nt][0] = fmaf((float)acc[mt][nt][0], d0 * x0, fmaf(-m0, s0, c[mt][nt][0]));
                        c[mt][nt][1] = fmaf((float)acc[mt][nt][1], d0 * x1, fmaf(-m0, s1, c[mt][nt][1]));
                        c[mt][nt][2] = fmaf((float)acc[mt][nt][2], d1 * x0, fmaf(-m1, s0, c[mt][nt][2]));
                        c[mt][nt][3] = fmaf((float)acc[mt][nt][3], d1 * x1, fmaf(-m1, s1, c[mt][nt][3]));
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint r0 = blockIdx.x * 128;
    const uint nmt = narrow ? 1u : 2u;
    const uint r_base = narrow ? (wm * 16) : (wm * 32);
    for (uint mt = 0; mt < nmt; mt++) {
        #pragma unroll
        for (uint nt = 0; nt < NT; nt++) {
            #pragma unroll
            for (uint q = 0; q < 4; q++) {
                const uint row = r0 + r_base + mt * 16 + g4 + (q >> 1) * 8;
                const uint tk = t0 + wn * (BN / 2) + nt * 8 + 2 * t4 + (q & 1);
                if (row < rows && tk < ntok) {
                    const ulong yr = idx ? (ulong)idx[tk] : (ulong)tk;
                    y[yr * ys + row] = c[mt][nt][q];
                }
            }
        }
    }
}

#define MMQ8_K45_KERNELS(NAME, IS_Q5) \
extern "C" __global__ void __launch_bounds__(256) mmq8_##NAME##_128x64(const uchar* __restrict__ w_raw, \
        const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum, \
        float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off, uint ntok) { \
    mmq_k45_body_128<IS_Q5, 64>(w_raw + off, xq, xd, xsum, y, ys, rows, cols, ntok, blockIdx.y * 64, 0, 1); \
} \
extern "C" __global__ void __launch_bounds__(256) mmq8_##NAME##_128x32(const uchar* __restrict__ w_raw, \
        const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum, \
        float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off, uint ntok) { \
    mmq_k45_body_128<IS_Q5, 32>(w_raw + off, xq, xd, xsum, y, ys, rows, cols, ntok, blockIdx.y * 32, 0, 1); \
} \
extern "C" __global__ void __launch_bounds__(256) mmgq8_##NAME##_128x32(const ulong* __restrict__ table, uint table_base, \
        const uint4* __restrict__ tiles, const uint* __restrict__ perm, const signed char* __restrict__ xq, \
        const float* __restrict__ xd, const float* __restrict__ xsum, uint x_group, float* __restrict__ y, \
        ulong ys, uint rows, uint cols, ulong off) { \
    const uint4 tl = tiles[blockIdx.y]; \
    if (tl.z == 0) return; \
    const uchar* w = (const uchar*)table[table_base + tl.x]; \
    const uint* idx = perm + tl.y; \
    if (w == 0) { \
        const uint r0 = blockIdx.x * 128; \
        for (uint i = threadIdx.x; i < 128 * tl.z; i += blockDim.x) { \
            const uint r = r0 + i % 128, t = i / 128; \
            if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f; \
        } \
        return; \
    } \
    mmq_k45_body_128<IS_Q5, 32>(w + off, xq, xd, xsum, y, ys, rows, cols, tl.z, 0, idx, x_group); \
}
MMQ8_K45_KERNELS(q4_k, false)
MMQ8_K45_KERNELS(q5_k, true)

// ---- Prompt attention on tensor cores (GQA groups of 8 heads, head_dim 256) --------------------
// Same work and partial layout as attn_gqa8_rows_partial (cuda_kernels.cu), merged by
// attn_split_combine_rows. One block of 4 warps per (kv head, split, row); each warp takes chunks
// of 16 cells. The 8 query heads are the M rows 0..7 of mma m16n8k16 (rows 8..15 zero):
// S = Q K^T (16 dims per step), online softmax per head in f32, then O += P V with P packed to
// f16 straight from S's accumulator layout. K / V (f16 in the cache) go through shared memory and
// ldmatrix (.trans for V).

__device__ __forceinline__ ulong at_kv_cell(uint kh, uint c, uint n_head_kv, uint max_seq, const uint* pt, uint sh) {
    if (pt) return ((((ulong)pt[c >> sh] * n_head_kv + kh) << sh) + (c & ((1u << sh) - 1u)));
    return (ulong)kh * max_seq + c;
}

__device__ __forceinline__ void at_ldsm_x4(uint& r0, uint& r1, uint& r2, uint& r3, const void* p) {
    const uint a = (uint)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void at_ldsm_x4_t(uint& r0, uint& r1, uint& r2, uint& r3, const void* p) {
    const uint a = (uint)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

#define AT_LDS 264  // halves per shared row: 256 + 8 pad (528 B: conflict-free ldmatrix rows)
#define AT_NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ uint4 at_q8x8_to_h8(uint2 u, float d) {
    const uint w0 = u.x, w1 = u.y;
    return make_uint4(
        mm_pack((float)(i8)(w0 & 0xffu) * d, (float)(i8)((w0 >> 8) & 0xffu) * d),
        mm_pack((float)(i8)((w0 >> 16) & 0xffu) * d, (float)(i8)((w0 >> 24) & 0xffu) * d),
        mm_pack((float)(i8)(w1 & 0xffu) * d, (float)(i8)((w1 >> 8) & 0xffu) * d),
        mm_pack((float)(i8)((w1 >> 16) & 0xffu) * d, (float)(i8)((w1 >> 24) & 0xffu) * d));
}

template <bool Q8>
__device__ __forceinline__ void attn_gqa8_tc_body(const float* __restrict__ q, const void* __restrict__ k_cache,
        const ushort* __restrict__ k_scale, const void* __restrict__ v_cache, const ushort* __restrict__ v_scale,
        float* __restrict__ partial, uint n_head_kv, uint max_seq,
        const uint* __restrict__ sel, uint use_sel, uint start_pos, uint n_pos, uint per_split, float scale,
        const uint* __restrict__ pt, uint page_shift) {
    __shared__ __align__(16) ushort kv_s[4][16][AT_LDS];  // per warp: K tile, then V tile; at the end O
    __shared__ float s_m[4][8], s_l[4][8];
    const uint kvh = blockIdx.x, split = blockIdx.y;
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const ushort* k16 = (const ushort*)k_cache;
    const ushort* v16 = (const ushort*)v_cache;
    const i8* k8 = (const i8*)k_cache;
    const i8* v8 = (const i8*)v_cache;

    // Q fragments (A, row = head g4; rows 8..15 zero): dims ks*16 + 2t4 (+1) and +8
    uint qa[16][2];
    {
        const float* qh = q + (ulong)(kvh * 8 + g4) * 256;
        #pragma unroll
        for (uint ks = 0; ks < 16; ks++) {
            const float2 lo = *(const float2*)(qh + ks * 16 + 2 * t4), hi = *(const float2*)(qh + ks * 16 + 8 + 2 * t4);
            qa[ks][0] = mm_pack(lo.x * scale, lo.y * scale);
            qa[ks][1] = mm_pack(hi.x * scale, hi.y * scale);
        }
    }
    float o[32][4];
    #pragma unroll
    for (uint i = 0; i < 32; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float m_run = AT_NEG_INF, l_run = 0.0f;  // head g4 (l: this lane's cells only)

    const uint i0 = split * per_split, i1 = min(i0 + per_split, n_pos);
    ushort (*tile)[AT_LDS] = kv_s[warp];
    for (uint c0 = i0 + warp * 16; c0 < i1; c0 += 64) {
        const uint nc = min(16u, i1 - c0);
        // this lane copies 16 B (dims lane*8..+7) of every cell row
        ulong cells[16];
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            const uint i = c0 + min(j, nc - 1);  // past the end: repeat the last cell (masked below)
            cells[j] = at_kv_cell(kvh, use_sel ? sel[i] : start_pos + i, n_head_kv, max_seq, pt, page_shift);
        }
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (Q8) {
                const float kd = mm_h2f(k_scale[cells[j] * 8 + g4]);
                *(uint4*)&tile[j][lane * 8] = at_q8x8_to_h8(*(const uint2*)(k8 + cells[j] * 256 + lane * 8), kd);
            } else {
                *(uint4*)&tile[j][lane * 8] = *(const uint4*)(k16 + cells[j] * 256 + lane * 8);
            }
        }
        __syncwarp();
        // S (head g4 x cells 2t4, 2t4+1 of n-tile 0 / 1)
        float sc[2][4];
        #pragma unroll
        for (uint i = 0; i < 2; i++) { sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f; }
        #pragma unroll
        for (uint ks = 0; ks < 16; ks++) {
            uint b00, b01, b10, b11;  // (n-tile, reg)
            at_ldsm_x4(b00, b01, b10, b11,
                       &tile[(lane & 7) + ((lane >> 4) & 1) * 8][ks * 16 + ((lane >> 3) & 1) * 8]);
            mm_mma(sc[0], qa[ks][0], 0u, qa[ks][1], 0u, b00, b01);
            mm_mma(sc[1], qa[ks][0], 0u, qa[ks][1], 0u, b10, b11);
        }
        float p[4] = {sc[0][0], sc[0][1], sc[1][0], sc[1][1]};  // cells 2t4, 2t4+1, 8+2t4, 9+2t4
        const uint cid[4] = {2 * t4, 2 * t4 + 1, 8 + 2 * t4, 9 + 2 * t4};
        float mx = AT_NEG_INF;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (cid[i] >= nc) p[i] = AT_NEG_INF;
            mx = fmaxf(mx, p[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run, mx);  // finite: cell 0 of the chunk is valid
        const float alpha = __expf(m_run - m_new);
        float ps = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) { p[i] = __expf(p[i] - m_new); ps += p[i]; }
        l_run = l_run * alpha + ps;
        m_run = m_new;
        #pragma unroll
        for (uint i = 0; i < 32; i++) { o[i][0] *= alpha; o[i][1] *= alpha; }
        const uint pa0 = mm_pack(p[0], p[1]), pa2 = mm_pack(p[2], p[3]);
        __syncwarp();
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (Q8) {
                const float vd = mm_h2f(v_scale[cells[j] * 8 + g4]);
                *(uint4*)&tile[j][lane * 8] = at_q8x8_to_h8(*(const uint2*)(v8 + cells[j] * 256 + lane * 8), vd);
            } else {
                *(uint4*)&tile[j][lane * 8] = *(const uint4*)(v16 + cells[j] * 256 + lane * 8);
            }
        }
        __syncwarp();
        // O (head g4 x dims nt*8 + 2t4, +1) += P V
        #pragma unroll
        for (uint np = 0; np < 16; np++) {
            uint b00, b01, b10, b11;
            at_ldsm_x4_t(b00, b01, b10, b11, &tile[(lane & 7) + ((lane >> 3) & 1) * 8][np * 16 + (lane >> 4) * 8]);
            mm_mma(o[2 * np], pa0, 0u, pa2, 0u, b00, b01);
            mm_mma(o[2 * np + 1], pa0, 0u, pa2, 0u, b10, b11);
        }
        __syncwarp();
    }
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    if (t4 == 0) { s_m[warp][g4] = m_run; s_l[warp][g4] = l_run; }
    __syncthreads();
    // merge the 4 warps: O of warp w at (float*)kv_s + w*2048 + head*256 + dim
    float* os = (float*)&kv_s[0][0][0];
    #pragma unroll
    for (uint i = 0; i < 32; i++) *(float2*)&os[warp * 2048 + g4 * 256 + i * 8 + 2 * t4] = make_float2(o[i][0], o[i][1]);
    __syncthreads();
    for (uint e = tid; e < 2048; e += blockDim.x) {
        const uint h = e >> 8, d = e & 255;
        float m = AT_NEG_INF;
        #pragma unroll
        for (uint w = 0; w < 4; w++) m = fmaxf(m, s_m[w][h]);
        float a = 0.0f, l = 0.0f;
        #pragma unroll
        for (uint w = 0; w < 4; w++) {
            const float wt = s_m[w][h] == AT_NEG_INF ? 0.0f : __expf(s_m[w][h] - m);
            a += wt * os[w * 2048 + e];
            l += wt * s_l[w][h];
        }
        float* out = partial + ((ulong)(kvh * 8 + h) * gridDim.y + split) * 258;
        out[2 + d] = a;
        if (d == 0) { out[0] = m; out[1] = l; }
    }
}

// Prompt rows of one sequence, as attn_gqa8_rows_partial: grid (n_head_kv, n_split, rows), block 128.
extern "C" __global__ void __launch_bounds__(128) attn_gqa8_tc_rows_partial(const float* q, ulong qs,
        const ushort* k_cache, const ushort* v_cache, float* partial, uint n_heads, uint n_head_kv, uint max_seq,
        const uint* sel, ulong sel_stride, uint sel_on, uint kp, uint n_top, uint pos0_arg, float scale, const uint* pt,
        uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z, pos = pos0 + r;
    const bool use_sel = sel_on && kp > 0 && (pos + 1) / kp > n_top;
    const uint n_pos = use_sel ? n_top * kp + (pos + 1) % kp : pos + 1;
    const uint per_split = max(1u, (n_pos + gridDim.y - 1) / gridDim.y);
    attn_gqa8_tc_body<false>(q + r * qs, k_cache, 0, v_cache, 0, partial + (ulong)r * n_heads * gridDim.y * 258,
                             n_head_kv, max_seq, use_sel ? sel + r * sel_stride : sel, use_sel ? 1u : 0u, 0, n_pos,
                             per_split, scale, pt, page_shift);
}

extern "C" __global__ void __launch_bounds__(128) attn_gqa8_tc_q8_rows_partial(const float* q, ulong qs,
        const i8* k_cache, const ushort* k_scale, const i8* v_cache, const ushort* v_scale, float* partial,
        uint n_heads, uint n_head_kv, uint max_seq, const uint* sel, ulong sel_stride, uint sel_on, uint kp,
        uint n_top, uint pos0_arg, float scale, const uint* pt, uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z, pos = pos0 + r;
    const bool use_sel = sel_on && kp > 0 && (pos + 1) / kp > n_top;
    const uint n_pos = use_sel ? n_top * kp + (pos + 1) % kp : pos + 1;
    const uint per_split = max(1u, (n_pos + gridDim.y - 1) / gridDim.y);
    attn_gqa8_tc_body<true>(q + r * qs, k_cache, k_scale, v_cache, v_scale,
                            partial + (ulong)r * n_heads * gridDim.y * 258, n_head_kv, max_seq,
                            use_sel ? sel + r * sel_stride : sel, use_sel ? 1u : 0u, 0, n_pos, per_split, scale, pt,
                            page_shift);
}

// Packed 2-row GQA-8 Tensor Core attention (dense causal, head_dim 256):
// Packs row 2*b (pos = pos0 + 2*b, n_pos0 = pos + 1) into MMA rows 0..7 and
// row 2*b + 1 (pos = pos0 + 2*b + 1, n_pos1 = pos + 2) into MMA rows 8..15.
// Uses all 16 rows of m16n8k16 with ZERO extra KV cache reads and ZERO extra MMAs:
// halves KV bandwidth and MMA count for both MTP b=2 decode and multi-row prefill!
template <bool Q8>
__device__ __forceinline__ void attn_gqa8_tc_body2(const float* __restrict__ q0, const float* __restrict__ q1,
        const void* __restrict__ k_cache, const ushort* __restrict__ k_scale, const void* __restrict__ v_cache,
        const ushort* __restrict__ v_scale, float* __restrict__ partial0, float* __restrict__ partial1,
        uint n_head_kv, uint max_seq, uint n_pos0, uint n_pos1, uint per_split, float scale,
        const uint* __restrict__ pt, uint page_shift) {
    __shared__ __align__(16) ushort kv_s[4][16][AT_LDS];
    __shared__ float s_m[4][8], s_l[4][8];
    const uint kvh = blockIdx.x, split = blockIdx.y;
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g4 = lane >> 2, t4 = lane & 3;
    const ushort* k16 = (const ushort*)k_cache;
    const ushort* v16 = (const ushort*)v_cache;
    const i8* k8 = (const i8*)k_cache;
    const i8* v8 = (const i8*)v_cache;

    uint qa0[16][2], qa1[16][2];
    {
        const float* qh0 = q0 + (ulong)(kvh * 8 + g4) * 256;
        const float* qh1 = q1 + (ulong)(kvh * 8 + g4) * 256;
        #pragma unroll
        for (uint ks = 0; ks < 16; ks++) {
            const float2 lo0 = *(const float2*)(qh0 + ks * 16 + 2 * t4), hi0 = *(const float2*)(qh0 + ks * 16 + 8 + 2 * t4);
            const float2 lo1 = *(const float2*)(qh1 + ks * 16 + 2 * t4), hi1 = *(const float2*)(qh1 + ks * 16 + 8 + 2 * t4);
            qa0[ks][0] = mm_pack(lo0.x * scale, lo0.y * scale);
            qa0[ks][1] = mm_pack(hi0.x * scale, hi0.y * scale);
            qa1[ks][0] = mm_pack(lo1.x * scale, lo1.y * scale);
            qa1[ks][1] = mm_pack(hi1.x * scale, hi1.y * scale);
        }
    }
    float o[32][4];
    #pragma unroll
    for (uint i = 0; i < 32; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float m_run0 = AT_NEG_INF, l_run0 = 0.0f;
    float m_run1 = AT_NEG_INF, l_run1 = 0.0f;

    const uint i0 = split * per_split;
    const uint i1 = min(i0 + per_split, n_pos1);
    const uint i1_0 = min(i1, n_pos0);
    ushort (*tile)[AT_LDS] = kv_s[warp];
    for (uint c0 = i0 + warp * 16; c0 < i1; c0 += 64) {
        const uint nc1 = min(16u, i1 - c0);
        const uint nc0 = (c0 < i1_0) ? min(16u, i1_0 - c0) : 0u;
        ulong cells[16];
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            const uint i = c0 + min(j, nc1 - 1);
            cells[j] = at_kv_cell(kvh, i, n_head_kv, max_seq, pt, page_shift);
        }
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (Q8) {
                const float kd = mm_h2f(k_scale[cells[j] * 8 + g4]);
                *(uint4*)&tile[j][lane * 8] = at_q8x8_to_h8(*(const uint2*)(k8 + cells[j] * 256 + lane * 8), kd);
            } else {
                *(uint4*)&tile[j][lane * 8] = *(const uint4*)(k16 + cells[j] * 256 + lane * 8);
            }
        }
        __syncwarp();
        float sc[2][4];
        #pragma unroll
        for (uint i = 0; i < 2; i++) { sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f; }
        #pragma unroll
        for (uint ks = 0; ks < 16; ks++) {
            uint b00, b01, b10, b11;
            at_ldsm_x4(b00, b01, b10, b11,
                       &tile[(lane & 7) + ((lane >> 4) & 1) * 8][ks * 16 + ((lane >> 3) & 1) * 8]);
            mm_mma(sc[0], qa0[ks][0], qa1[ks][0], qa0[ks][1], qa1[ks][1], b00, b01);
            mm_mma(sc[1], qa0[ks][0], qa1[ks][0], qa0[ks][1], qa1[ks][1], b10, b11);
        }
        const uint cid[4] = {2 * t4, 2 * t4 + 1, 8 + 2 * t4, 9 + 2 * t4};
        // Row 0 online softmax
        float p0[4] = {sc[0][0], sc[0][1], sc[1][0], sc[1][1]};
        float mx0 = AT_NEG_INF;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (cid[i] >= nc0) p0[i] = AT_NEG_INF;
            mx0 = fmaxf(mx0, p0[i]);
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        const float m_new0 = fmaxf(m_run0, mx0);
        const float alpha0 = (m_new0 == AT_NEG_INF || m_run0 == AT_NEG_INF) ? 0.0f : __expf(m_run0 - m_new0);
        float ps0 = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            p0[i] = (p0[i] == AT_NEG_INF) ? 0.0f : __expf(p0[i] - m_new0);
            ps0 += p0[i];
        }
        l_run0 = l_run0 * alpha0 + ps0;
        m_run0 = m_new0;

        // Row 1 online softmax
        float p1[4] = {sc[0][2], sc[0][3], sc[1][2], sc[1][3]};
        float mx1 = AT_NEG_INF;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (cid[i] >= nc1) p1[i] = AT_NEG_INF;
            mx1 = fmaxf(mx1, p1[i]);
        }
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float m_new1 = fmaxf(m_run1, mx1);
        const float alpha1 = (m_new1 == AT_NEG_INF || m_run1 == AT_NEG_INF) ? 0.0f : __expf(m_run1 - m_new1);
        float ps1 = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            p1[i] = (p1[i] == AT_NEG_INF) ? 0.0f : __expf(p1[i] - m_new1);
            ps1 += p1[i];
        }
        l_run1 = l_run1 * alpha1 + ps1;
        m_run1 = m_new1;

        #pragma unroll
        for (uint i = 0; i < 32; i++) {
            o[i][0] *= alpha0; o[i][1] *= alpha0;
            o[i][2] *= alpha1; o[i][3] *= alpha1;
        }
        const uint pa0_0 = mm_pack(p0[0], p0[1]), pa2_0 = mm_pack(p0[2], p0[3]);
        const uint pa0_1 = mm_pack(p1[0], p1[1]), pa2_1 = mm_pack(p1[2], p1[3]);
        __syncwarp();
        #pragma unroll
        for (uint j = 0; j < 16; j++) {
            if (Q8) {
                const float vd = mm_h2f(v_scale[cells[j] * 8 + g4]);
                *(uint4*)&tile[j][lane * 8] = at_q8x8_to_h8(*(const uint2*)(v8 + cells[j] * 256 + lane * 8), vd);
            } else {
                *(uint4*)&tile[j][lane * 8] = *(const uint4*)(v16 + cells[j] * 256 + lane * 8);
            }
        }
        __syncwarp();
        #pragma unroll
        for (uint np = 0; np < 16; np++) {
            uint b00, b01, b10, b11;
            at_ldsm_x4_t(b00, b01, b10, b11, &tile[(lane & 7) + ((lane >> 3) & 1) * 8][np * 16 + (lane >> 4) * 8]);
            mm_mma(o[2 * np], pa0_0, pa0_1, pa2_0, pa2_1, b00, b01);
            mm_mma(o[2 * np + 1], pa0_0, pa0_1, pa2_0, pa2_1, b10, b11);
        }
        __syncwarp();
    }

    float* os = (float*)&kv_s[0][0][0];
    // Warp merge pass 0 -> partial0
    l_run0 += __shfl_xor_sync(0xffffffffu, l_run0, 1);
    l_run0 += __shfl_xor_sync(0xffffffffu, l_run0, 2);
    if (t4 == 0) { s_m[warp][g4] = m_run0; s_l[warp][g4] = l_run0; }
    __syncthreads();
    #pragma unroll
    for (uint i = 0; i < 32; i++) *(float2*)&os[warp * 2048 + g4 * 256 + i * 8 + 2 * t4] = make_float2(o[i][0], o[i][1]);
    __syncthreads();
    for (uint e = tid; e < 2048; e += blockDim.x) {
        const uint h = e >> 8, d = e & 255;
        float m = AT_NEG_INF;
        #pragma unroll
        for (uint w = 0; w < 4; w++) m = fmaxf(m, s_m[w][h]);
        float a = 0.0f, l = 0.0f;
        #pragma unroll
        for (uint w = 0; w < 4; w++) {
            const float wt = s_m[w][h] == AT_NEG_INF ? 0.0f : __expf(s_m[w][h] - m);
            a += wt * os[w * 2048 + e];
            l += wt * s_l[w][h];
        }
        float* out = partial0 + ((ulong)(kvh * 8 + h) * gridDim.y + split) * 258;
        out[2 + d] = a;
        if (d == 0) { out[0] = m; out[1] = l; }
    }

    // Warp merge pass 1 -> partial1
    __syncthreads();
    l_run1 += __shfl_xor_sync(0xffffffffu, l_run1, 1);
    l_run1 += __shfl_xor_sync(0xffffffffu, l_run1, 2);
    if (t4 == 0) { s_m[warp][g4] = m_run1; s_l[warp][g4] = l_run1; }
    __syncthreads();
    #pragma unroll
    for (uint i = 0; i < 32; i++) *(float2*)&os[warp * 2048 + g4 * 256 + i * 8 + 2 * t4] = make_float2(o[i][2], o[i][3]);
    __syncthreads();
    for (uint e = tid; e < 2048; e += blockDim.x) {
        const uint h = e >> 8, d = e & 255;
        float m = AT_NEG_INF;
        #pragma unroll
        for (uint w = 0; w < 4; w++) m = fmaxf(m, s_m[w][h]);
        float a = 0.0f, l = 0.0f;
        #pragma unroll
        for (uint w = 0; w < 4; w++) {
            const float wt = s_m[w][h] == AT_NEG_INF ? 0.0f : __expf(s_m[w][h] - m);
            a += wt * os[w * 2048 + e];
            l += wt * s_l[w][h];
        }
        float* out = partial1 + ((ulong)(kvh * 8 + h) * gridDim.y + split) * 258;
        out[2 + d] = a;
        if (d == 0) { out[0] = m; out[1] = l; }
    }
}

// Packed 2-row dense causal kernels: grid (n_head_kv, n_split, pairs), block 128.
extern "C" __global__ void __launch_bounds__(128) attn_gqa8_tc_rows2_partial(const float* q, ulong qs,
        const ushort* k_cache, const ushort* v_cache, float* partial, uint n_heads, uint n_head_kv, uint max_seq,
        uint pos0_arg, float scale, const uint* pt, uint page_shift, const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z * 2, n_pos0 = pos0 + r + 1, n_pos1 = n_pos0 + 1;
    const uint per_split = max(1u, (n_pos1 + gridDim.y - 1) / gridDim.y);
    const ulong p_stride = (ulong)n_heads * gridDim.y * 258;
    attn_gqa8_tc_body2<false>(q + (ulong)r * qs, q + (ulong)(r + 1) * qs, k_cache, 0, v_cache, 0,
                              partial + (ulong)r * p_stride, partial + (ulong)(r + 1) * p_stride,
                              n_head_kv, max_seq, n_pos0, n_pos1, per_split, scale, pt, page_shift);
}

extern "C" __global__ void __launch_bounds__(128) attn_gqa8_tc_q8_rows2_partial(const float* q, ulong qs,
        const i8* k_cache, const ushort* k_scale, const i8* v_cache, const ushort* v_scale, float* partial,
        uint n_heads, uint n_head_kv, uint max_seq, uint pos0_arg, float scale, const uint* pt, uint page_shift,
        const uint* d_pos) {
    const uint pos0 = d_pos ? *d_pos : pos0_arg;
    const uint r = blockIdx.z * 2, n_pos0 = pos0 + r + 1, n_pos1 = n_pos0 + 1;
    const uint per_split = max(1u, (n_pos1 + gridDim.y - 1) / gridDim.y);
    const ulong p_stride = (ulong)n_heads * gridDim.y * 258;
    attn_gqa8_tc_body2<true>(q + (ulong)r * qs, q + (ulong)(r + 1) * qs, k_cache, k_scale, v_cache, v_scale,
                             partial + (ulong)r * p_stride, partial + (ulong)(r + 1) * p_stride,
                             n_head_kv, max_seq, n_pos0, n_pos1, per_split, scale, pt, page_shift);
}

// Generic types (cuda_quant.cuh), cols % 128 == 0: dense mmq_<t>_tc and grouped mmgq_<t>_tc,
// same launch shapes and arguments as mm_q6_k_tc / mmg_q6_k_tc.
#define QT_MMA_KERNELS(name, QT) \
    extern "C" __global__ void __launch_bounds__(256) mmq_##name##_tc(const uchar* __restrict__ w_raw, \
            const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off, \
            uint ntok) { \
        mm_body<WT_GEN, EPI_STORE, QT>(w_raw + off, x, xs, y, ys, rows, cols, ntok, blockIdx.y * MM_BN, 0, 1, 1.0f, \
                                       0, 0, 0); \
    } \
    extern "C" __global__ void __launch_bounds__(256) mmgq_##name##_tc(const ulong* __restrict__ table, \
            uint table_base, const uint4* __restrict__ tiles, const uint* __restrict__ perm, \
            const float* __restrict__ x, ulong xs, uint x_group, float* __restrict__ y, ulong ys, uint rows, \
            uint cols, ulong off) { \
        const uint4 tl = tiles[blockIdx.y]; \
        if (tl.z == 0) return; \
        const uchar* w = (const uchar*)table[table_base + tl.x]; \
        const uint* idx = perm + tl.y; \
        if (w == 0) { \
            const uint r0 = blockIdx.x * MM_BM; \
            for (uint i = threadIdx.x; i < MM_BM * tl.z; i += blockDim.x) { \
                const uint r = r0 + i % MM_BM, t = i / MM_BM; \
                if (r < rows) y[(ulong)idx[t] * ys + r] = 0.0f; \
            } \
            return; \
        } \
        mm_body<WT_GEN, EPI_STORE, QT>(w + off, x, xs, y, ys, rows, cols, tl.z, 0, idx, x_group, 1.0f, 0, 0, 0); \
    }
QT_FOR_EACH_MMA(QT_MMA_KERNELS)

// Sorts the n pair ids by expert sel[p] (< n_expert <= 1024) into perm and cuts each expert's run
// into tiles of <= 32: tiles[0..max_tiles) = (expert, start, count), unused ones count 0.
// One block of 256 threads. Order within an expert is arbitrary (each pair's row is independent).
extern "C" __global__ void __launch_bounds__(256) moe_group_pairs(const uint* __restrict__ sel, uint n,
        uint n_expert, uint* __restrict__ perm, uint4* __restrict__ tiles, uint max_tiles) {
    __shared__ uint cnt[1024];
    __shared__ uint start[1024];
    for (uint e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (uint p = threadIdx.x; p < n; p += blockDim.x) atomicAdd(&cnt[sel[p]], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint s = 0, nt = 0;
        for (uint e = 0; e < n_expert; e++) {
            const uint ce = cnt[e];
            start[e] = s;
            for (uint o = 0; o < ce && nt < max_tiles; o += MM_BN) {
                tiles[nt++] = make_uint4(e, s + o, min(ce - o, (uint)MM_BN), 0);
            }
            s += ce;
            cnt[e] = 0;
        }
        for (; nt < max_tiles; nt++) tiles[nt] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    for (uint p = threadIdx.x; p < n; p += blockDim.x) {
        const uint e = sel[p];
        perm[start[e] + atomicAdd(&cnt[e], 1u)] = p;
    }
}

// ═════════════ DP4A (int8 x int8 -> int32) decode matvec & MoE kernels (Q6_K, Q4_K, Q5_K, Q8_0) ═════════════
// Reuses quant_q8_32's (xq, xd, xsum) layout: cuts ALU ops ~4x, L1 activation traffic 4x, and drops
// register pressure from 92-112 regs -> ~44-56 regs (boosts occupancy & DRAM BW on sm_86 / sm_120).

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ uint dp_ld32_a2(const uchar* p) {
    return (uint)*(const ushort*)p | ((uint)*(const ushort*)(p + 2) << 16);
}
__device__ __forceinline__ int dp_q6_s8(uint q) {
    // q bytes are in 0..63 (bits 6,7 == 0): +0x60 has no carry, ^0x80 gives exact signed (q - 32).
    return (int)((q + 0x60606060u) ^ 0x80808080u);
}
__device__ __forceinline__ float dp_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float dp_silu(float x) {
    float z = fminf(fmaxf(x, -80.0f), 80.0f);
    return x / (1.0f + __expf(-z));
}

// Quantize two row tables a[na x cols] and b[nb x cols] into one contiguous Q8_1 buffer (rows 0..na+nb).
extern "C" __global__ void quant_q8_32_pair(const float* __restrict__ a, ulong as, uint na,
        const float* __restrict__ b, ulong bs, uint nb_rows, signed char* __restrict__ xq,
        float* __restrict__ xd, float* __restrict__ xsum, uint cols) {
    const ulong gw = ((ulong)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint lane = threadIdx.x & 31, nb = cols >> 5;
    const uint total = na + nb_rows;
    if (gw >= (ulong)total * nb) return;
    const uint r = (uint)(gw / nb), blk = (uint)(gw % nb);
    const float v = r < na ? a[(ulong)r * as + blk * 32 + lane] : b[(ulong)(r - na) * bs + blk * 32 + lane];
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float id = am > 0.0f ? 127.0f / am : 0.0f;
    xq[(ulong)r * cols + blk * 32 + lane] = (signed char)__float2int_rn(v * id);
    if (xsum) {
        float vs = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, o);
        if (lane == 0) { xd[(ulong)r * nb + blk] = am * (1.0f / 127.0f); xsum[(ulong)r * nb + blk] = vs; }
    } else if (lane == 0) {
        xd[(ulong)r * nb + blk] = am * (1.0f / 127.0f);
    }
}

enum DpQuant { DP_Q6K = 0, DP_Q4K = 1, DP_Q5K = 2, DP_Q8_0 = 3 };

template <int QT>
__device__ __forceinline__ ulong dp_row_bytes(uint cols) {
    if (QT == DP_Q6K) return (ulong)(cols >> 8) * 210;
    if (QT == DP_Q4K) return (ulong)(cols >> 8) * 144;
    if (QT == DP_Q5K) return (ulong)(cols >> 8) * 176;
    return (ulong)(cols >> 5) * 34;
}

// Helper: unpack one super-block (256 elems, or 32 elems for Q8_0) for one row at lane's sub-position
// and accumulate into acc[0..NB-1] using already-loaded xq/xd/xsum.
template <int QT>
__device__ __forceinline__ void dp_load_w_256(const uchar* __restrict__ row_ptr, uint b, uint n, uint l0,
        int& w1, int& w2, int& w3, int& w4,
        float& c1, float& c2, float& c3, float& c4,
        float& m1, float& m2, float& m3, float& m4) {
    if (QT == DP_Q6K) {
        const uchar* blk = row_ptr + (ulong)b * 210;
        const uint lo = dp_ld32_a2(blk + n * 64 + l0);
        const uint hi = dp_ld32_a2(blk + n * 64 + 32 + l0);
        const uint qh = dp_ld32_a2(blk + 128 + n * 32 + l0);
        const i8* sc = (const i8*)(blk + 192 + n * 8 + (l0 >> 4));
        const float d = mm_h2f(*(const ushort*)(blk + 208));
        w1 = dp_q6_s8((lo & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
        w2 = dp_q6_s8((hi & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u));
        w3 = dp_q6_s8(((lo >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u));
        w4 = dp_q6_s8(((hi >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u));
        c1 = d * (float)sc[0]; c2 = d * (float)sc[2]; c3 = d * (float)sc[4]; c4 = d * (float)sc[6];
        m1 = m2 = m3 = m4 = 0.0f;
    } else if (QT == DP_Q4K) {
        // Q4_K block is 144 B (16-byte aligned when base is 4-byte aligned): use aligned 32-bit loads!
        const uchar* blk = row_ptr + (ulong)b * 144;
        const uint dd = *(const uint*)blk;
        const float d = mm_h2f((ushort)(dd & 0xFFFFu)), dmin = mm_h2f((ushort)(dd >> 16));
        const uint s0 = *(const uint*)(blk + 4), s1 = *(const uint*)(blk + 8), s2 = *(const uint*)(blk + 12);
        const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
        const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
        const uint qa = *(const uint*)(blk + 16 + n * 64 + l0), qb = *(const uint*)(blk + 16 + n * 64 + 32 + l0);
        w1 = (int)(qa & 0x0F0F0F0Fu); w2 = (int)((qa >> 4) & 0x0F0F0F0Fu);
        w3 = (int)(qb & 0x0F0F0F0Fu); w4 = (int)((qb >> 4) & 0x0F0F0F0Fu);
        c1 = d * (float)(sc & 0xFFu); c2 = d * (float)((sc >> 8) & 0xFFu);
        c3 = d * (float)((sc >> 16) & 0xFFu); c4 = d * (float)((sc >> 24) & 0xFFu);
        m1 = dmin * (float)(mn & 0xFFu); m2 = dmin * (float)((mn >> 8) & 0xFFu);
        m3 = dmin * (float)((mn >> 16) & 0xFFu); m4 = dmin * (float)((mn >> 24) & 0xFFu);
    } else { // DP_Q5K: 176 B (16-byte aligned)
        const uchar* blk = row_ptr + (ulong)b * 176;
        const uint dd = *(const uint*)blk;
        const float d = mm_h2f((ushort)(dd & 0xFFFFu)), dmin = mm_h2f((ushort)(dd >> 16));
        const uint s0 = *(const uint*)(blk + 4), s1 = *(const uint*)(blk + 8), s2 = *(const uint*)(blk + 12);
        const uint sc = n == 0 ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
        const uint mn = n == 0 ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
        const uint h = *(const uint*)(blk + 16 + l0);
        const uint qa = *(const uint*)(blk + 48 + n * 64 + l0), qb = *(const uint*)(blk + 48 + n * 64 + 32 + l0);
        const uint bj = 4 * n;
        w1 = (int)((qa & 0x0F0F0F0Fu) | (((h >> bj) & 0x01010101u) << 4));
        w2 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (((h >> (bj + 1)) & 0x01010101u) << 4));
        w3 = (int)((qb & 0x0F0F0F0Fu) | (((h >> (bj + 2)) & 0x01010101u) << 4));
        w4 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | (((h >> (bj + 3)) & 0x01010101u) << 4));
        c1 = d * (float)(sc & 0xFFu); c2 = d * (float)((sc >> 8) & 0xFFu);
        c3 = d * (float)((sc >> 16) & 0xFFu); c4 = d * (float)((sc >> 24) & 0xFFu);
        m1 = dmin * (float)(mn & 0xFFu); m2 = dmin * (float)((mn >> 8) & 0xFFu);
        m3 = dmin * (float)((mn >> 16) & 0xFFu); m4 = dmin * (float)((mn >> 24) & 0xFFu);
    }
}

// Two-row-per-warp (r2) DP4A dot product: reads xq/xd/xsum ONCE and accumulates 2 weight rows
// simultaneously (doubles DRAM MLP and halves activation L1 reads, critical for cols=512 & dense b=1..4).
template <int QT, int NB>
__device__ __forceinline__ void dp_blk_accum_r2(const uchar* __restrict__ rp0, const uchar* __restrict__ rp1,
        bool has1, const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum,
        const uint* xr, uint cols, uint lane, float* acc0, float* acc1) {
    const uint nb32 = cols >> 5;
    if (QT == DP_Q8_0) {
        const uint nb = nb32;
        const uint l0 = (lane & 7) * 4;
        #pragma unroll 2
        for (uint b = lane >> 3; b < nb; b += 4) {
            const uchar* b0 = rp0 + (ulong)b * 34;
            const float d0 = mm_h2f(*(const ushort*)b0);
            const int w0 = (int)dp_ld32_a2(b0 + 2 + l0);
            float d1 = 0.0f; int w1 = 0;
            if (has1) {
                const uchar* b1 = rp1 + (ulong)b * 34;
                d1 = mm_h2f(*(const ushort*)b1);
                w1 = (int)dp_ld32_a2(b1 + 2 + l0);
            }
            #pragma unroll
            for (int t = 0; t < NB; t++) {
                const uint r = xr[t];
                const int x4 = *(const int*)(xq + (ulong)r * cols + b * 32 + l0);
                const float xdv = xd[(ulong)r * nb32 + b];
                acc0[t] += d0 * xdv * (float)dp4a_s32(w0, x4, 0);
                if (has1) acc1[t] += d1 * xdv * (float)dp4a_s32(w1, x4, 0);
            }
        }
        return;
    }
    const uint nb = cols >> 8;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        int a1, a2, a3, a4, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
        float ca1, ca2, ca3, ca4, ma1, ma2, ma3, ma4;
        float cb1 = 0.f, cb2 = 0.f, cb3 = 0.f, cb4 = 0.f, mb1 = 0.f, mb2 = 0.f, mb3 = 0.f, mb4 = 0.f;
        dp_load_w_256<QT>(rp0, b, n, l0, a1, a2, a3, a4, ca1, ca2, ca3, ca4, ma1, ma2, ma3, ma4);
        if (has1) dp_load_w_256<QT>(rp1, b, n, l0, b1, b2, b3, b4, cb1, cb2, cb3, cb4, mb1, mb2, mb3, mb4);
        const ulong x_off = (ulong)b * 256 + n * 128 + l0;
        const uint d_off = b * 8 + n * 4;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const uint r = xr[t];
            const signed char* xb = xq + (ulong)r * cols + x_off;
            const int x0 = *(const int*)(xb), x1 = *(const int*)(xb + 32);
            const int x2 = *(const int*)(xb + 64), x3 = *(const int*)(xb + 96);
            const float4 xd4 = *(const float4*)(xd + (ulong)r * nb32 + d_off);
            float v0 = ca1 * xd4.x * (float)dp4a_s32(a1, x0, 0)
                     + ca2 * xd4.y * (float)dp4a_s32(a2, x1, 0)
                     + ca3 * xd4.z * (float)dp4a_s32(a3, x2, 0)
                     + ca4 * xd4.w * (float)dp4a_s32(a4, x3, 0);
            float v1 = 0.0f;
            if (has1) {
                v1 = cb1 * xd4.x * (float)dp4a_s32(b1, x0, 0)
                   + cb2 * xd4.y * (float)dp4a_s32(b2, x1, 0)
                   + cb3 * xd4.z * (float)dp4a_s32(b3, x2, 0)
                   + cb4 * xd4.w * (float)dp4a_s32(b4, x3, 0);
            }
            if ((QT == DP_Q4K || QT == DP_Q5K) && l0 == 0) {
                const float4 xs4 = *(const float4*)(xsum + (ulong)r * nb32 + d_off);
                v0 -= ma1 * xs4.x + ma2 * xs4.y + ma3 * xs4.z + ma4 * xs4.w;
                if (has1) v1 -= mb1 * xs4.x + mb2 * xs4.y + mb3 * xs4.z + mb4 * xs4.w;
            }
            acc0[t] += v0;
            if (has1) acc1[t] += v1;
        }
    }
}

// Dense DP4A matvec (2 rows/warp = 8 rows/block) for NB in 1..4 rows.
template <int QT, int NB>
__device__ __forceinline__ void dp_dense_body(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, const float* __restrict__ xsum, float* __restrict__ y, ulong ys,
        uint rows, uint cols, ulong off) {
    const uint row0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2, lane = threadIdx.x & 31;
    if (row0 >= rows) return;
    const bool has1 = (row0 + 1) < rows;
    uint xr[NB];
    float acc0[NB], acc1[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) { xr[t] = (uint)t; acc0[t] = 0.0f; acc1[t] = 0.0f; }
    const ulong rb = dp_row_bytes<QT>(cols);
    const uchar* rp0 = w + off + (ulong)row0 * rb;
    dp_blk_accum_r2<QT, NB>(rp0, rp0 + rb, has1, xq, xd, xsum, xr, cols, lane, acc0, acc1);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v0 = dp_warp_sum(acc0[t]);
        if (lane == 0) y[(ulong)t * ys + row0] = v0;
        if (has1) {
            const float v1 = dp_warp_sum(acc1[t]);
            if (lane == 0) y[(ulong)t * ys + row0 + 1] = v1;
        }
    }
}

// Low-register (1 row/warp, ~44-52 regs = full occupancy on sm_86) DP4A dot product.
template <int QT, int NB>
__device__ __forceinline__ void dp_blk_accum_r1(const uchar* __restrict__ rp0,
        const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum,
        const uint* xr, uint cols, uint lane, float* acc0) {
    const uint nb32 = cols >> 5;
    if (QT == DP_Q8_0) {
        const uint l0 = (lane & 7) * 4;
        #pragma unroll 2
        for (uint b = lane >> 3; b < nb32; b += 4) {
            const uchar* b0 = rp0 + (ulong)b * 34;
            const float d0 = mm_h2f(*(const ushort*)b0);
            const int w0 = (int)dp_ld32_a2(b0 + 2 + l0);
            #pragma unroll
            for (int t = 0; t < NB; t++) {
                const uint r = xr[t];
                const int x4 = *(const int*)(xq + (ulong)r * cols + b * 32 + l0);
                acc0[t] += d0 * xd[(ulong)r * nb32 + b] * (float)dp4a_s32(w0, x4, 0);
            }
        }
        return;
    }
    const uint nb = cols >> 8;
    const uint sub = lane & 15, n = sub >> 3, l0 = (sub & 7) * 4;
    #pragma unroll 2
    for (uint b = lane >> 4; b < nb; b += 2) {
        int a1, a2, a3, a4;
        float ca1, ca2, ca3, ca4, ma1, ma2, ma3, ma4;
        dp_load_w_256<QT>(rp0, b, n, l0, a1, a2, a3, a4, ca1, ca2, ca3, ca4, ma1, ma2, ma3, ma4);
        const ulong x_off = (ulong)b * 256 + n * 128 + l0;
        const uint d_off = b * 8 + n * 4;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const uint r = xr[t];
            const signed char* xb = xq + (ulong)r * cols + x_off;
            const int x0 = *(const int*)(xb), x1 = *(const int*)(xb + 32);
            const int x2 = *(const int*)(xb + 64), x3 = *(const int*)(xb + 96);
            const float4 xd4 = *(const float4*)(xd + (ulong)r * nb32 + d_off);
            float v0 = ca1 * xd4.x * (float)dp4a_s32(a1, x0, 0)
                     + ca2 * xd4.y * (float)dp4a_s32(a2, x1, 0)
                     + ca3 * xd4.z * (float)dp4a_s32(a3, x2, 0)
                     + ca4 * xd4.w * (float)dp4a_s32(a4, x3, 0);
            if ((QT == DP_Q4K || QT == DP_Q5K) && l0 == 0) {
                const float4 xs4 = *(const float4*)(xsum + (ulong)r * nb32 + d_off);
                v0 -= ma1 * xs4.x + ma2 * xs4.y + ma3 * xs4.z + ma4 * xs4.w;
            }
            acc0[t] += v0;
        }
    }
}

// MoE deduplicated DP4A down-projection (1 row/warp = 4 rows/block, low regs for max occupancy on sm_86).
template <int QT, int NB>
__device__ __forceinline__ void dp_moe_down_rows(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, const float* __restrict__ xsum, uint x_base, uint x_group,
        float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off, uint mask, uint row0, uint lane) {
    uint js[NB], xr[NB];
    float acc0[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        js[t] = __ffs(mask) - 1;
        mask &= mask - 1;
        xr[t] = x_base + js[t] / x_group;
        acc0[t] = 0.0f;
    }
    const ulong rb = dp_row_bytes<QT>(cols);
    dp_blk_accum_r1<QT, NB>(w + off + (ulong)row0 * rb, xq, xd, xsum, xr, cols, lane, acc0);
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v0 = dp_warp_sum(acc0[t]);
        if (lane == 0) y[(ulong)js[t] * ys + row0] = v0;
    }
}

// MoE deduplicated DP4A fused gate+up+SwiGLU + direct Q8_1 quantization output!
// Block = 256 threads (8 warps) computing 32 consecutive ff rows (4 passes x 8 warps = 1 Q8_1 block).
// Separate gate/up passes keep register count ~46 (<64 = full occupancy on sm_86!) while reusing
// xq/xd from L1 and quantizing the 32 SwiGLU outputs directly to (hq, hd, hsum) in shared memory.
template <int QT, int NB>
__device__ __forceinline__ void dp_moe_gu_q8_rows(const uchar* __restrict__ w, const signed char* __restrict__ xq,
        const float* __restrict__ xd, const float* __restrict__ xsum, uint x_group,
        signed char* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hsum,
        uint out_base, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        uint mask, uint r_base, uint warp, uint lane, float sh_h[4][32]) {
    uint js[NB], xr[NB];
    #pragma unroll
    for (int t = 0; t < NB; t++) {
        js[t] = __ffs(mask) - 1;
        mask &= mask - 1;
        xr[t] = js[t] / x_group;
    }
    const ulong rb = dp_row_bytes<QT>(cols);
    for (uint pass = 0; pass < 4; pass++) {
        const uint r_loc = pass * 8 + warp;
        const uint row = r_base + r_loc;
        float ag[NB], au[NB];
        #pragma unroll
        for (int t = 0; t < NB; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
        const ulong ro = (ulong)row * rb;
        dp_blk_accum_r2<QT, NB>(w + g_off + ro, w + u_off + ro, true, xq, xd, xsum, xr, cols, lane, ag, au);
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float g = dp_warp_sum(ag[t]);
            float u = dp_warp_sum(au[t]);
            if (lane == 0) {
                float s = dp_silu(g);
                if (limit > 0.0f) { u = fminf(fmaxf(u, -limit), limit); s = fminf(s, limit); }
                sh_h[t][r_loc] = s * u;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const uint nb32 = ff >> 5;
        const uint b_out = r_base >> 5;
        #pragma unroll
        for (int t = 0; t < NB; t++) {
            const float v = sh_h[t][lane];
            float am = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float id = am > 0.0f ? 127.0f / am : 0.0f;
            const ulong orow = (ulong)(out_base + js[t]);
            hq[orow * ff + r_base + lane] = (signed char)__float2int_rn(v * id);
            if (hsum) {
                float vs = v;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, o);
                if (lane == 0) { hd[orow * nb32 + b_out] = am * (1.0f / 127.0f); hsum[orow * nb32 + b_out] = vs; }
            } else if (lane == 0) {
                hd[orow * nb32 + b_out] = am * (1.0f / 127.0f);
            }
        }
    }
}

#define DP_DISPATCH(FN, M, ...) \
    if ((M) == 1) FN<QT, 1>(__VA_ARGS__); \
    else if (MAXU == 2 || (M) == 2) FN<QT, 2>(__VA_ARGS__); \
    else if ((M) == 3) FN<QT, MAXU == 2 ? 2 : 3>(__VA_ARGS__); \
    else FN<QT, MAXU>(__VA_ARGS__);

template <int QT, int MAXU, bool HAS_SH>
__device__ __forceinline__ void dp_moe_gu_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const signed char* __restrict__ xq, const float* __restrict__ xd,
        const float* __restrict__ xsum, uint x_group, signed char* __restrict__ hq, float* __restrict__ hd,
        float* __restrict__ hsum, uint ff, uint cols, ulong g_off, ulong u_off, float limit,
        ulong sh_w, ulong sh_g, ulong sh_u, uint sh_n) {
    __shared__ float sh_h[4][32];
    const uint j = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (HAS_SH ? 1u : 0u);
    const uint r_base = blockIdx.x * 32;
    if (r_base >= ff) return;
    if (HAS_SH && j == pairs) {
        const uint m = (1u << sh_n) - 1u;
        DP_DISPATCH(dp_moe_gu_q8_rows, sh_n, (const uchar*)sh_w, xq, xd, xsum, 1, hq, hd, hsum, pairs, ff, cols, sh_g, sh_u, 0.0f, m, r_base, warp, lane, sh_h)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (warp == 0) {
            const uint nb32 = ff >> 5, b_out = r_base >> 5;
            for (; mask; mask &= mask - 1) {
                const ulong orow = (ulong)(__ffs(mask) - 1);
                hq[orow * ff + r_base + lane] = 0;
                if (lane == 0) { hd[orow * nb32 + b_out] = 0.0f; if (hsum) hsum[orow * nb32 + b_out] = 0.0f; }
            }
        }
        return;
    }
    const uint m = __popc(mask);
    DP_DISPATCH(dp_moe_gu_q8_rows, m, w, xq, xd, xsum, x_group, hq, hd, hsum, 0, ff, cols, g_off, u_off, limit, mask, r_base, warp, lane, sh_h)
}

template <int QT, int MAXU, bool HAS_SH>
__device__ __forceinline__ void dp_moe_down_body(const ulong* __restrict__ table, uint table_base,
        const uint* __restrict__ sel, const signed char* __restrict__ xq, const float* __restrict__ xd,
        const float* __restrict__ xsum, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off,
        ulong sh_w, ulong sh_off, ulong sh_y, ulong sh_ys, uint sh_n) {
    const uint j = blockIdx.y, lane = threadIdx.x & 31;
    const uint pairs = gridDim.y - (HAS_SH ? 1u : 0u);
    const uint row0 = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (HAS_SH && j == pairs) {
        if (row0 >= rows) return;
        const uint m = (1u << sh_n) - 1u;
        DP_DISPATCH(dp_moe_down_rows, sh_n, (const uchar*)sh_w, xq, xd, xsum, pairs, 1, (float*)sh_y, sh_ys, rows, cols, sh_off, m, row0, lane)
        return;
    }
    const uint s = lane < pairs ? sel[lane] : 0xFFFFFFFFu;
    const uint e = __shfl_sync(0xFFFFFFFFu, s, j);
    uint mask = __ballot_sync(0xFFFFFFFFu, s == e);
    if (mask & ((1u << j) - 1u)) return;
    if (row0 >= rows) return;
    const uchar* w = (const uchar*)table[table_base + e];
    if (w == 0) {
        if (lane == 0) {
            for (; mask; mask &= mask - 1) {
                const ulong jr = (ulong)(__ffs(mask) - 1);
                y[jr * ys + row0] = 0.0f;
            }
        }
        return;
    }
    const uint m = __popc(mask);
    DP_DISPATCH(dp_moe_down_rows, m, w, xq, xd, xsum, 0, 1, y, ys, rows, cols, off, mask, row0, lane)
}

#define DP_DENSE_ARGS const uchar* __restrict__ w, const signed char* __restrict__ xq, \
    const float* __restrict__ xd, const float* __restrict__ xsum, float* __restrict__ y, ulong ys, \
    uint rows, uint cols, ulong off
#define DP_GU_ARGS const ulong* __restrict__ table, uint table_base, const uint* __restrict__ sel, \
    const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum, \
    uint x_group, signed char* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hsum, \
    uint ff, uint cols, ulong g_off, ulong u_off, float limit
#define DP_GU_SH_ARGS ulong sh_w, ulong sh_g, ulong sh_u, uint sh_n
#define DP_DN_ARGS const ulong* __restrict__ table, uint table_base, const uint* __restrict__ sel, \
    const signed char* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum, \
    float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off
#define DP_DN_SH_ARGS ulong sh_w, ulong sh_off, ulong sh_y, ulong sh_ys, uint sh_n

#define DP_QUANT_KERNELS(QNAME, QT) \
    extern "C" __global__ void __launch_bounds__(128) mvq_dp4a_##QNAME##_b1(DP_DENSE_ARGS) { dp_dense_body<QT, 1>(w, xq, xd, xsum, y, ys, rows, cols, off); } \
    extern "C" __global__ void __launch_bounds__(128) mvq_dp4a_##QNAME##_b2(DP_DENSE_ARGS) { dp_dense_body<QT, 2>(w, xq, xd, xsum, y, ys, rows, cols, off); } \
    extern "C" __global__ void __launch_bounds__(128) mvq_dp4a_##QNAME##_b3(DP_DENSE_ARGS) { dp_dense_body<QT, 3>(w, xq, xd, xsum, y, ys, rows, cols, off); } \
    extern "C" __global__ void __launch_bounds__(128) mvq_dp4a_##QNAME##_b4(DP_DENSE_ARGS) { dp_dense_body<QT, 4>(w, xq, xd, xsum, y, ys, rows, cols, off); } \
    extern "C" __global__ void __launch_bounds__(256) moe_dp4a_##QNAME##_dd2_gu(DP_GU_ARGS) { dp_moe_gu_body<QT, 2, false>(table, table_base, sel, xq, xd, xsum, x_group, hq, hd, hsum, ff, cols, g_off, u_off, limit, 0, 0, 0, 0); } \
    extern "C" __global__ void __launch_bounds__(256) moe_dp4a_##QNAME##_dd2_gu_sh(DP_GU_ARGS, DP_GU_SH_ARGS) { dp_moe_gu_body<QT, 2, true>(table, table_base, sel, xq, xd, xsum, x_group, hq, hd, hsum, ff, cols, g_off, u_off, limit, sh_w, sh_g, sh_u, sh_n); } \
    extern "C" __global__ void __launch_bounds__(256) moe_dp4a_##QNAME##_dd_gu(DP_GU_ARGS) { dp_moe_gu_body<QT, 4, false>(table, table_base, sel, xq, xd, xsum, x_group, hq, hd, hsum, ff, cols, g_off, u_off, limit, 0, 0, 0, 0); } \
    extern "C" __global__ void __launch_bounds__(256) moe_dp4a_##QNAME##_dd_gu_sh(DP_GU_ARGS, DP_GU_SH_ARGS) { dp_moe_gu_body<QT, 4, true>(table, table_base, sel, xq, xd, xsum, x_group, hq, hd, hsum, ff, cols, g_off, u_off, limit, sh_w, sh_g, sh_u, sh_n); } \
    extern "C" __global__ void __launch_bounds__(128) moe_dp4a_##QNAME##_dd2_dn(DP_DN_ARGS) { dp_moe_down_body<QT, 2, false>(table, table_base, sel, xq, xd, xsum, y, ys, rows, cols, off, 0, 0, 0, 0, 0); } \
    extern "C" __global__ void __launch_bounds__(128) moe_dp4a_##QNAME##_dd2_dn_sh(DP_DN_ARGS, DP_DN_SH_ARGS) { dp_moe_down_body<QT, 2, true>(table, table_base, sel, xq, xd, xsum, y, ys, rows, cols, off, sh_w, sh_off, sh_y, sh_ys, sh_n); } \
    extern "C" __global__ void __launch_bounds__(128) moe_dp4a_##QNAME##_dd_dn(DP_DN_ARGS) { dp_moe_down_body<QT, 4, false>(table, table_base, sel, xq, xd, xsum, y, ys, rows, cols, off, 0, 0, 0, 0, 0); } \
    extern "C" __global__ void __launch_bounds__(128) moe_dp4a_##QNAME##_dd_dn_sh(DP_DN_ARGS, DP_DN_SH_ARGS) { dp_moe_down_body<QT, 4, true>(table, table_base, sel, xq, xd, xsum, y, ys, rows, cols, off, sh_w, sh_off, sh_y, sh_ys, sh_n); }

DP_QUANT_KERNELS(q6_k, DP_Q6K)
DP_QUANT_KERNELS(q4_k, DP_Q4K)
DP_QUANT_KERNELS(q5_k, DP_Q5K)
DP_QUANT_KERNELS(q8_0, DP_Q8_0)
