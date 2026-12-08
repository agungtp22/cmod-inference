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

__device__ __forceinline__ void mm_mma(float* c, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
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
    r.qa0 = mm_ld32(qa); r.qa1 = mm_ld32(qa + 4);
    r.qb0 = mm_ld32(qa + 32); r.qb1 = mm_ld32(qa + 36);
    const uchar* qh = blk + 128 + n * 32 + l0;
    r.qh0 = mm_ld32(qh); r.qh1 = mm_ld32(qh + 4);
    // scales of (g, l0) for g = 0..3: bytes 192 + n*8 + 2g + (l0 >> 4)
    const uchar* sp = blk + 192 + n * 8 + (l0 >> 4);
    r.sc = (uint)sp[0] | ((uint)sp[2] << 8) | ((uint)sp[4] << 16) | ((uint)sp[6] << 24);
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
    else if (WT == WT_BF16) mm_load_bf16(rawb, wrow + (ulong)k0 * 2 + p * 64);
    #pragma unroll
    for (int i = 0; i < 4; i++) xr4[i] = xv ? *(const float4*)(xrow + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);

    for (uint kb = k0; kb < kend; kb += MM_BK) {
        if (WT == WT_Q6K) mm_store_w(raw, &Ws[lr][p * 4]);
        else if (WT == WT_BF16) mm_store_bf16(rawb, &Ws[lr][p * 16]);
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
        __syncthreads();
        if (kb + MM_BK < kend) {  // prefetch the next chunk while the tensor cores work
            if (WT == WT_Q6K) mm_load_raw(raw, wrow, kb + MM_BK, p * 8);
            else if (WT == WT_BF16) mm_load_bf16(rawb, wrow + (ulong)(kb + MM_BK) * 2 + p * 64);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                xr4[i] = xv ? *(const float4*)(xrow + kb + MM_BK + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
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

// One warp per block of 32 values of row r (stride xs floats): xd = amax / 127, xq = round(x / xd).
extern "C" __global__ void quant_q8_32(const float* __restrict__ x, ulong xs, signed char* __restrict__ xq,
                                       float* __restrict__ xd, uint nrows, uint cols) {
    const ulong gw = ((ulong)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint lane = threadIdx.x & 31, nb = cols >> 5;
    if (gw >= (ulong)nrows * nb) return;
    const uint r = (uint)(gw / nb), b = (uint)(gw % nb);
    const float v = x[(ulong)r * xs + b * 32 + lane];
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float id = am > 0.0f ? 127.0f / am : 0.0f;
    xq[(ulong)r * cols + b * 32 + lane] = (signed char)__float2int_rn(v * id);
    if (lane == 0) xd[(ulong)r * nb + b] = am * (1.0f / 127.0f);
}

__device__ __forceinline__ void mmq_mma(int* c, uint a0, uint a1, uint b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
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
