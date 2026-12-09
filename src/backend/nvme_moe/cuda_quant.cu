// Generic kernels for every GGML weight type (see cuda_quant.cuh): matvec, routed-expert matvec
// and embedding rows. Compiled as its own NVRTC module, after quant_grids.cuh + cuda_quant.cuh.
// Exact f32 arithmetic (same results as dequantizing with ggml, then an f32 dot product).

// One warp per row, 4 rows per block (128 threads); lane l handles the 8-weight chunks l, l+32, ...
// Needs cols % 8 == 0 and cols % block size == 0.
template <int QT>
__device__ __forceinline__ void mvq_body(const uchar* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, uint rows, uint cols, ulong off) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uchar* rp = w + off + (ulong)row * qt_row_bytes<QT>(cols);
    const uint nc = cols >> 3;
    float acc = 0.0f;
    for (uint c = lane; c < nc; c += 32) {
        float v[8];
        deq8<QT>(rp, c << 3, v);
        const float* xp = x + (c << 3);
        #pragma unroll
        for (int j = 0; j < 8; j++) acc = fmaf(v[j], xp[j], acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// 2-token batched generic matvec: reads each weight row once for 2 tokens (MTP draft-1 decode).
template <int QT>
__device__ __forceinline__ void mvq_body_b2(const uchar* __restrict__ w, const float* __restrict__ x, ulong xs,
        float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) {
    const uint row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uchar* rp = w + off + (ulong)row * qt_row_bytes<QT>(cols);
    const uint nc = cols >> 3;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < nc; c += 32) {
        float v[8];
        deq8<QT>(rp, c << 3, v);
        const float* x0 = x + (c << 3);
        const float* x1 = x0 + xs;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            a0 = fmaf(v[j], x0[j], a0);
            a1 = fmaf(v[j], x1[j], a1);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    }
    if (lane == 0) { y[row] = a0; y[ys + row] = a1; }
}

// Row tok_id of an embedding matrix, times `scale`: one thread per 8 values.
template <int QT>
__device__ __forceinline__ void embq_body(const uchar* __restrict__ e, float* __restrict__ out, uint tok_id,
        uint cols, float scale) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (cols >> 3)) return;
    float v[8];
    deq8<QT>(e + (ulong)tok_id * qt_row_bytes<QT>(cols), c << 3, v);
    #pragma unroll
    for (int j = 0; j < 8; j++) out[(c << 3) + j] = v[j] * scale;
}

// Dequantizes rows [r0, r0 + nrows) of a matrix to f32 (tests / host fallbacks): one thread per 8.
template <int QT>
__device__ __forceinline__ void deqq_body(const uchar* __restrict__ w, float* __restrict__ out, uint cols,
        uint nrows) {
    const ulong c = (ulong)blockIdx.x * blockDim.x + threadIdx.x;
    const uint per = cols >> 3;
    if (c >= (ulong)per * nrows) return;
    const uint r = (uint)(c / per), k = (uint)(c % per) << 3;
    float v[8];
    deq8<QT>(w + (ulong)r * qt_row_bytes<QT>(cols), k, v);
    #pragma unroll
    for (int j = 0; j < 8; j++) out[(ulong)r * cols + k + j] = v[j];
}

// Routed experts: pair j = blockIdx.y reads weights at table[table_base + sel[j]] (0 = not
// resident: zero rows), x row j / x_group, writes y row j. Same arguments as matvec_*_multi.
#define QMV_MULTI_ARGS const ulong* __restrict__ table, uint table_base, const uint* __restrict__ sel, \
    const float* __restrict__ x, ulong x_stride, float* __restrict__ y, ulong y_stride, \
    uint rows, uint cols, ulong off, uint x_group

#define QT_KERNELS(name, QT) \
    extern "C" __global__ void __launch_bounds__(128) mvq_##name(const uchar* __restrict__ w_raw, \
            const float* __restrict__ x, float* __restrict__ y, uint rows, uint cols, ulong off) { \
        mvq_body<QT>(w_raw, x, y, rows, cols, off); \
    } \
    extern "C" __global__ void __launch_bounds__(128) mvq_##name##_b2(const uchar* __restrict__ w_raw, \
            const float* __restrict__ x, ulong xs, float* __restrict__ y, ulong ys, uint rows, uint cols, ulong off) { \
        mvq_body_b2<QT>(w_raw, x, xs, y, ys, rows, cols, off); \
    } \
    extern "C" __global__ void __launch_bounds__(128) mvq_##name##_multi(QMV_MULTI_ARGS) { \
        const uint j = blockIdx.y; \
        const uchar* w = (const uchar*)table[table_base + sel[j]]; \
        float* yj = y + (ulong)j * y_stride; \
        if (w == 0) { \
            const uint r0 = blockIdx.x * 4 + (threadIdx.x >> 5); \
            if (r0 < rows && (threadIdx.x & 31) == 0) yj[r0] = 0.0f; \
            return; \
        } \
        mvq_body<QT>(w, x + (ulong)(j / x_group) * x_stride, yj, rows, cols, off); \
    } \
    extern "C" __global__ void embq_##name(const uchar* __restrict__ e, float* __restrict__ out, uint tok_id, \
            uint cols, float scale) { \
        embq_body<QT>(e, out, tok_id, cols, scale); \
    } \
    extern "C" __global__ void embq_##name##_rows(const uchar* __restrict__ e, float* __restrict__ out, \
            const uint* __restrict__ tok_ids, uint cols, float scale) { \
        embq_body<QT>(e, out + (ulong)blockIdx.y * cols, tok_ids[blockIdx.y], cols, scale); \
    } \
    extern "C" __global__ void deqq_##name(const uchar* __restrict__ w, float* __restrict__ out, uint cols, \
            uint nrows) { \
        deqq_body<QT>(w, out, cols, nrows); \
    }

QT_FOR_EACH(QT_KERNELS)
