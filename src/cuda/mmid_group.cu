// Grouped expert matmuls of a step that ggml-cuda runs through its per-expert host loop (#1369):
// `mul_mat_id` of Q4_K, Q5_K and Q6_K expert stacks on a V100 for steps of 64+ tokens, each
// expert's outputs with the bits ggml's loop gives them. Kernel bodies only: the host side (the
// ids read once per op, the plan, the launches through `legion_mmid_group_kernels` and the
// cuBLAS calls for the experts with 64+ tokens) is in src/model/core/mmid_group.rs.
//
// ggml-cuda (ggml-cuda.cu's ggml_cuda_mul_mat_id fallback, MIT) copies the ids to the host, sorts
// the (token, slot) pairs by expert and runs ggml_cuda_mul_mat on each expert's c pairs. On a V100
// that is (ggml_cuda_should_use_mmvq / _mmq):
// - c up to 5 (Q4_K), 6 (Q5_K), 7 (Q6_K): quantize_q8_1 + mul_mat_vec_q with c columns: G = 4
//   warps a CTA for c of 2-4, else 2 (mmvq.cu's TURING table, which sm_70 takes); virtual thread t of the CTA's 32 G sums vec_dot_<type>_q8_1
//   of blocks t / (qi / vdr), + 32 G vdr / qi, ... into its own F32 from 0, warp 0 adds warps
//   1 .. G-1's sums lane by lane in that order, warp_reduce_sum gives the output (mmvq.cu).
//   `mmvq<T, G>` computes that chain per output for a list of experts at once.
// - c up to 63: quantize_mmq_q8_1 + mul_mat_q (MMQ, dp4a path on a V100), one tile column
//   (J_best >= c), 128-row tiles, stream-k over min(SMs, tiles) CTAs with a fixup: the tile's K
//   blocks are split at the CTAs' starts (kbc0 = b T / grid of T = tiles x blocks a row), each
//   piece summed from 0 in K order (four impl_mmq calls per 256 values, mmq-vec-dot.cuh), the
//   last piece stored and the earlier ones added to it as the fixup kernel does: sum = 0, then
//   the pieces from the last but one back to the first, then dst += sum (mmq.cuh).
//   `mmq<T>` computes that chain, a thread per weight row.
// - c >= 64: dequantize to F16 + cublasGemmEx: the Rust side runs those with ggml's own calls'
//   arguments; `dequant`, `gather_f16` and `scatter` are its kernels.
//
// The arithmetic is ggml's own device functions (vecdotq.cuh, dequantize.cuh, MIT) on the same
// values, built with ggml-cuda's flags, so each output has ggml's bits.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/dequantize.cuh"

#include <cstdint>

extern "C" {
struct legion_mmid_group {
    const char *  w;        // expert 0; expert e at w + e * w_nb2, rows w_nb1 bytes apart
    int64_t       w_nb1, w_nb2;
    const float * x;        // [n_tok][n_x][k]: x_nb1 bytes per slot, x_nb2 per token
    int64_t       x_nb1, x_nb2;
    int32_t       n_x;      // 1 (gate, up: shared by the slots) or n_used (down)
    float *       dst;      // [n_tok][n_used][rows]
    int64_t       dst_nb1, dst_nb2;
    int32_t       k, rows, n_used, n_tok;
    // Scratch (device): the rows quantized as quantize_q8_1 does (block_q8_1 [R][k/32]), as
    // quantize_mmq_q8_1 does (int8 [R][k] at qm, a half2 (d, sum) or float d per 32 values at
    // qm_d), R = n_x n_tok.
    char *        qv;
    char *        qm;
    char *        qm_d;
    // The plan (device ints): pairs (token * n_used + slot) grouped by expert; items of
    // (expert, first pair, pairs) per kernel.
    const int *   pairs;
    const int *   items;
    int32_t       n_items;
    // mmq: stream-k CTAs of ggml's launch for one expert (min(SMs, tiles) or tiles), K blocks a row.
    int32_t       sk_grid;
    // gather_f16 / scatter: the F16 activation rows and F32 outputs of the cuBLAS experts.
    half *        b16;
    float *       c32;
    int32_t       n_big;    // pairs of those experts (pairs[big0 ..])
    int32_t       big0;
    // dequant: an expert's weights as F16 [rows][k].
    half *        a16;
    int32_t       expert;
};
}

namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
#define LEGION_MMG_BODY 1
#endif

constexpr int MMQ_ROWS = 128;  // threads (rows) of an `mmq` CTA: ggml's MMQ tile height
constexpr int NTT      = 4;    // tokens an `mmq` thread sums at once
constexpr int MAX_BPR  = 16;   // K blocks a row (k <= 4096)

__device__ __forceinline__ const float * x_row(const legion_mmid_group & p, const int r) {
    const int t = r / p.n_x;
    const int j = r % p.n_x;
    return (const float *) ((const char *) p.x + t * p.x_nb2 + j * p.x_nb1);
}

// Both quantizations of every activation row: grid (ceil(k / 128), R), 128 threads.
// - ggml's quantize_q8_1 (quantize.cu, MIT): a warp per 32 values, one value a lane.
// - ggml's quantize_mmq_q8_1 (quantize.cu, MIT): 4 values a thread, 8 threads per 32 values;
//   DS4 (half2 d, sum) for Q4_K / Q5_K (`ds4` != 0), D4 (float d) for Q6_K.
__global__ void __launch_bounds__(128) quantize(const legion_mmid_group p, const int ds4) {
#ifdef LEGION_MMG_BODY
    const int r = blockIdx.y;
    const float * x = x_row(p, r);
    {
        // quantize_q8_1: values [128 blockIdx.x + 4 w + ...]: one value per thread over 4 passes
        // of 32-value blocks, each its own warp-wide max and sum.
        const int64_t i0 = (int64_t) 128 * blockIdx.x + threadIdx.x;
        if (i0 < p.k) {
            const float xi = x[i0];
            float amax = fabsf(xi);
            float sum  = xi;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
            block_q8_1 * y = (block_q8_1 *) p.qv + (int64_t) r * (p.k / QK8_1);
            const int64_t ib  = i0 / QK8_1;
            const int64_t iqs = i0 % QK8_1;
            y[ib].qs[iqs] = q;
            if (iqs == 0) {
                y[ib].ds = make_half2(d, sum);
            }
        }
    }
    {
        // quantize_mmq_q8_1: threads 0..31 take values [512 blockIdx.x .. + 128) 4 at a time.
        // Run by every thread over 4 groups of 32 threads: group g = threadIdx.x / 32 takes values
        // 128 (4 blockIdx.x + g) + 4 lane.
        const int64_t i0 = ((int64_t) 128 * blockIdx.x + threadIdx.x) * 4;
        if (i0 >= p.k) {
            return;
        }
        const float4 xi = ((const float4 *) x)[i0 / 4];
        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = 32/8; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }
        float sum = 0.0f;
        if (ds4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = 32/8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
            }
        }
        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = roundf(xi.x*d_inv);
        q.y = roundf(xi.y*d_inv);
        q.z = roundf(xi.z*d_inv);
        q.w = roundf(xi.w*d_inv);
        const float d = 1.0f / d_inv;
        char4 * qs = (char4 *) (p.qm + (int64_t) r * p.k);
        qs[i0 / 4] = q;
        if (i0 % 32 == 0) {
            if (ds4) {
                ((half2 *) p.qm_d)[(int64_t) r * (p.k / 32) + i0 / 32] = make_half2(d, sum);
            } else {
                ((float *) p.qm_d)[(int64_t) r * (p.k / 32) + i0 / 32] = d;
            }
        }
    }
#else
    __trap();
#endif
}

// mmvq.cu's get_vec_dot_q_cuda / get_vdr_mmvq for the types the op takes.
template <ggml_type T> struct mv_type;
template <> struct mv_type<GGML_TYPE_Q4_K> {
    static constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) {
        return vec_dot_q4_K_q8_1(vbq, bq8_1, kbx, iqs);
    }
};
template <> struct mv_type<GGML_TYPE_Q5_K> {
    static constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) {
        return vec_dot_q5_K_q8_1(vbq, bq8_1, kbx, iqs);
    }
};
template <> struct mv_type<GGML_TYPE_Q6_K> {
    static constexpr int vdr = VDR_Q6_K_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * vbq, const block_q8_1 * bq8_1, const int & kbx, const int & iqs) {
        return vec_dot_q6_K_q8_1(vbq, bq8_1, kbx, iqs);
    }
};

constexpr int MV_RPB  = 2;  // rows a CTA (ggml's for 2-8 columns; the sums do not depend on it)
constexpr int MV_COLS = 8;  // columns a CTA at most (ggml's MMVQ_MAX_BATCH_SIZE)

// grid (ceil(rows / MV_RPB), items), block (32, G): item i = (expert, first pair, c <= 8 pairs)
// of p.items, ggml's mul_mat_vec_q<T, c> CTA layout (G = 4 for c of 2-4, else 2).
template <ggml_type T, int G>
__global__ void __launch_bounds__(G * WARP_SIZE) mmvq(const legion_mmid_group p) {
#ifdef LEGION_MMG_BODY
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = mv_type<T>::vdr;
    constexpr int blocks_per_iter = vdr * G * WARP_SIZE / qi;

    const int * item = p.items + 3 * blockIdx.y;
    const int e   = item[0];
    const int beg = item[1];
    const int nc  = item[2];

    const int tid  = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int row0 = MV_RPB * blockIdx.x;
    const int nb   = p.k / qk;
    const int kqs  = vdr * (tid % (qi / vdr));
    const int ys   = p.k / QK8_1;

    const char * w[MV_RPB];
#pragma unroll
    for (int r = 0; r < MV_RPB; ++r) {
        const int row = min(row0 + r, p.rows - 1);
        w[r] = p.w + e * p.w_nb2 + (int64_t) row * p.w_nb1;
    }
    const block_q8_1 * y[MV_COLS];
    int pr[MV_COLS];
#pragma unroll
    for (int j = 0; j < MV_COLS; ++j) {
        pr[j] = j < nc ? p.pairs[beg + j] : 0;
        const int xr = p.n_x == 1 ? pr[j] / p.n_used : pr[j];
        y[j] = (const block_q8_1 *) p.qv + (int64_t) xr * ys;
    }

    float tmp[MV_COLS][MV_RPB] = {{0.0f}};
    for (int kbx = tid / (qi / vdr); kbx < nb; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
#pragma unroll
        for (int j = 0; j < MV_COLS; ++j) {
            if (j < nc) {
#pragma unroll
                for (int r = 0; r < MV_RPB; ++r) {
                    tmp[j][r] += mv_type<T>::dot(w[r], &y[j][kby], kbx, kqs);
                }
            }
        }
    }

    __shared__ float tmp_shared[G - 1][MV_COLS][MV_RPB][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < MV_COLS; ++j) {
#pragma unroll
            for (int r = 0; r < MV_RPB; ++r) {
                tmp_shared[threadIdx.y - 1][j][r][threadIdx.x] = tmp[j][r];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < MV_COLS; ++j) {
        if (j < nc) {
#pragma unroll
            for (int r = 0; r < MV_RPB; ++r) {
#pragma unroll
                for (int l = 0; l < G - 1; ++l) {
                    tmp[j][r] += tmp_shared[l][j][r][threadIdx.x];
                }
                tmp[j][r] = warp_reduce_sum<WARP_SIZE>(tmp[j][r]);
                if (threadIdx.x == r && row0 + r < p.rows) {
                    const int i = pr[j];
                    float * out = (float *) ((char *) p.dst + (i / p.n_used) * p.dst_nb2 + (i % p.n_used) * p.dst_nb1);
                    out[row0 + r] = tmp[j][r];
                }
            }
        }
    }
#else
    __trap();
#endif
}

// ggml-cuda/mmq-load-tiles.cuh (MIT): a Q4_K / Q5_K block's 6-bit scales, four per int.
__device__ __forceinline__ int unpack_scales_q45_K(const int * scales, const int ksc) {
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) |
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);
}

// One 256-value block of a weight row as MMQ's dp4a tile loader leaves it, and its chain of four
// 64-value impl_mmq calls per token into `sum` (vec_dot_<type>_q8_1_dp4a, mmq-vec-dot.cuh).
// `kb`: the block's index in the row; u / d: the token rows' quantized values and scales.
template <ggml_type T> struct mq_block;

template <> struct mq_block<GGML_TYPE_Q4_K> {
    static constexpr int BYTES = sizeof(block_q4_K);
    int q[32];      // the raw nibbles (x_qs: the loader copies the qs ints)
    half2 dm;       // x_dm: the raw (d, dmin)
    int sc[4];      // x_sc: scales of sub-blocks 0-7, then their mins
    __device__ __forceinline__ void load(const char * b) {
        const block_q4_K * bq = (const block_q4_K *) b;
        dm = bq->dm;
        const int * scales = (const int *) bq->scales;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = unpack_scales_q45_K(scales, i);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            q[i] = get_int_b4(bq->qs, i);
        }
    }
    __device__ __forceinline__ float dot(const int h, const int * u, const void * d) const {
        const uint8_t * sc8 = (const uint8_t *) sc;
        return vec_dot_q4_K_q8_1_impl_mmq(q + 8*h, u, sc8 + 2*h, sc8 + 8 + 2*h, dm, (const half2 *) d + 2*h);
    }
};

template <> struct mq_block<GGML_TYPE_Q5_K> {
    static constexpr int BYTES = sizeof(block_q5_K);
    int q[64];      // x_qs: 5-bit values in K order, 4 per int
    half2 dm;
    int sc[4];
    __device__ __forceinline__ void load(const char * b) {
        const block_q5_K * bq = (const block_q5_K *) b;
        dm = bq->dm;
        const int * scales = (const int *) bq->scales;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = unpack_scales_q45_K(scales, i);
        }
        // ggml_cuda_mmq_load_tiles_q5_K, dp4a layout, txi = 0 .. 31.
#pragma unroll
        for (int txi = 0; txi < 32; ++txi) {
            const int ky = QR5_K*txi;
            const int ql = get_int_b4(bq->qs, txi);
            const int ql0 = (ql >> 0) & 0x0F0F0F0F;
            const int ql1 = (ql >> 4) & 0x0F0F0F0F;
            const int qh = get_int_b4(bq->qh, txi % (QI5_K/4));
            const int qh0 = ((qh >> (2 * (txi / (QI5_K/4)) + 0)) << 4) & 0x10101010;
            const int qh1 = ((qh >> (2 * (txi / (QI5_K/4)) + 1)) << 4) & 0x10101010;
            const int kq0 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + 0;
            const int kq1 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + QI5_K/4;
            q[kq0] = ql0 | qh0;
            q[kq1] = ql1 | qh1;
        }
    }
    __device__ __forceinline__ float dot(const int h, const int * u, const void * d) const {
        const uint8_t * sc8 = (const uint8_t *) sc;
        return vec_dot_q5_K_q8_1_impl_mmq(q + 16*h, u, sc8 + 2*h, sc8 + 8 + 2*h, dm, (const half2 *) d + 2*h);
    }
};

template <> struct mq_block<GGML_TYPE_Q6_K> {
    static constexpr int BYTES = sizeof(block_q6_K);
    int q[64];      // x_qs: 6-bit values - 32 in K order, 4 per int
    float df;       // x_df: d
    int sc[4];      // x_sc: the 16 int8 scales
    __device__ __forceinline__ void load(const char * b) {
        const block_q6_K * bq = (const block_q6_K *) b;
        df = bq->d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = get_int_b2(bq->scales, i);
        }
        // ggml_cuda_mmq_load_tiles_q6_K, dp4a layout, txi = 0 .. 31.
#pragma unroll
        for (int txi = 0; txi < 32; ++txi) {
            const int ql = get_int_b2(bq->ql, txi);
            const int ql0 = (ql >> 0) & 0x0F0F0F0F;
            const int ql1 = (ql >> 4) & 0x0F0F0F0F;
            const int qh = get_int_b2(bq->qh, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));
            const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
            const int qh1 =  (qh >> ((txi & 0x08) >> 2))       & 0x30303030;
            const int kq0 = 2*txi - txi % (QI6_K/2) + 0;
            const int kq1 = 2*txi - txi % (QI6_K/2) + QI6_K/2;
            q[kq0] = __vsub4(ql0 | qh0, 0x20202020);
            q[kq1] = __vsub4(ql1 | qh1, 0x20202020);
        }
    }
    __device__ __forceinline__ float dot(const int h, const int * u, const void * d) const {
        return vec_dot_q6_K_q8_1_impl_mmq(q + 16*h, u, (const int8_t *) (sc + h), df, (const float *) d + 2*h);
    }
};

// Whether a stream-k CTA of ggml's launch starts at continuous K block `kbc` (of `total`, over
// `grid` CTAs): kbc0 = b total / grid for some b (blocks_per_iter = 1 for the K-quants).
__device__ __forceinline__ bool cta_starts(const int kbc, const int total, const int grid) {
    const int64_t b = ((int64_t) kbc * grid + total - 1) / total;  // the first b with b total / grid >= kbc
    return b < grid && (int64_t) b * total / grid == kbc;
}

// grid (rows / MMQ_ROWS, items), MMQ_ROWS threads, a thread per weight row: item i = (expert,
// first pair, c pairs) of p.items, MMQ's stream-k chain (see the file comment).
template <ggml_type T>
__global__ void __launch_bounds__(MMQ_ROWS) mmq(const legion_mmid_group p) {
#ifdef LEGION_MMG_BODY
    const int * item = p.items + 3 * blockIdx.y;
    const int e   = item[0];
    const int beg = item[1];
    const int end = beg + item[2];

    const int r   = blockIdx.x * MMQ_ROWS + threadIdx.x;
    const int bpr = p.k / QK_K;
    const int it  = r / MMQ_ROWS;                   // the tile (one tile column: J_best >= c)
    const int total = (p.rows / MMQ_ROWS) * bpr;    // ggml's continuous K blocks of the launch
    const char * wrow = p.w + e * p.w_nb2 + (int64_t) r * p.w_nb1;
    const int ds_per_row = p.k / 32;

    for (int g = beg; g < end; g += NTT) {
        const int nt = min(NTT, end - g);
        int xr[NTT];
#pragma unroll
        for (int jj = 0; jj < NTT; ++jj) {
            const int i = jj < nt ? p.pairs[g + jj] : p.pairs[g];
            xr[jj] = p.n_x == 1 ? i / p.n_used : i;
        }
        float sum[NTT];
        float piece[NTT][MAX_BPR];
        int npiece = 0;
#pragma unroll
        for (int jj = 0; jj < NTT; ++jj) {
            sum[jj] = 0.0f;
        }
        for (int kb = 0; kb < bpr; ++kb) {
            if (kb > 0 && cta_starts(it * bpr + kb, total, p.sk_grid)) {
#pragma unroll
                for (int jj = 0; jj < NTT; ++jj) {
                    piece[jj][npiece] = sum[jj];
                    sum[jj] = 0.0f;
                }
                ++npiece;
            }
            mq_block<T> blk;
            blk.load(wrow + kb * mq_block<T>::BYTES);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
#pragma unroll
                for (int jj = 0; jj < NTT; ++jj) {
                    if (jj < nt) {
                        const int * u = (const int *) (p.qm + (int64_t) xr[jj] * p.k + QK_K*kb + 64*h);
                        const char * d = p.qm_d + ((int64_t) xr[jj] * ds_per_row + 8*kb) * 4;
                        sum[jj] += blk.dot(h, u, d);
                    }
                }
            }
        }
#pragma unroll
        for (int jj = 0; jj < NTT; ++jj) {
            if (jj < nt) {
                float out = sum[jj];
                if (npiece > 0) {
                    // mul_mat_q_stream_k_fixup: sum = 0, the earlier pieces from the last back.
                    float f = 0.0f;
                    for (int s = npiece - 1; s >= 0; --s) {
                        f += piece[jj][s];
                    }
                    out += f;
                }
                const int i = p.pairs[g + jj];
                float * o = (float *) ((char *) p.dst + (i / p.n_used) * p.dst_nb2 + (i % p.n_used) * p.dst_nb1);
                o[r] = out;
            }
        }
    }
#else
    __trap();
#endif
}

// ggml's dequantize_row_<type>_cuda to F16 of expert p.expert (dequantize.cuh): grid (rows k /
// 256), 32 threads (Q4_K) or 64.
template <ggml_type T>
__global__ void dequant(const legion_mmid_group p) {
#ifdef LEGION_MMG_BODY
    const int64_t i = blockIdx.x;
    const char * vx = p.w + p.expert * p.w_nb2;
    half * yy = p.a16 + i * QK_K;
    if constexpr (T == GGML_TYPE_Q4_K) {
        dequantize_q4_K(vx, i, yy, threadIdx.x);
    } else if constexpr (T == GGML_TYPE_Q5_K) {
        dequantize_q5_K(vx, i, yy, threadIdx.x);
    } else {
        dequantize_q6_K(vx, i, yy, threadIdx.x);
    }
#else
    __trap();
#endif
}

// The cuBLAS experts' activation rows as F16 (ggml's F32 -> F16 convert: __float2half):
// grid (ceil(k / 256), n_big), 256 threads; row b = pair pairs[big0 + b].
__global__ void __launch_bounds__(256) gather_f16(const legion_mmid_group p) {
#ifdef LEGION_MMG_BODY
    const int b = blockIdx.y;
    const int64_t i0 = (int64_t) 256 * blockIdx.x + threadIdx.x;
    if (i0 >= p.k) {
        return;
    }
    const int i = p.pairs[p.big0 + b];
    const float * x = x_row(p, p.n_x == 1 ? i / p.n_used : i);
    p.b16[(int64_t) b * p.k + i0] = ggml_cuda_cast<half>(x[i0]);
#else
    __trap();
#endif
}

// The cuBLAS experts' outputs (c32 [n_big][rows]) to their pairs' rows of dst: grid
// (ceil(rows / 256), n_big), 256 threads.
__global__ void __launch_bounds__(256) scatter(const legion_mmid_group p) {
#ifdef LEGION_MMG_BODY
    const int b = blockIdx.y;
    const int r = 256 * blockIdx.x + threadIdx.x;
    if (r >= p.rows) {
        return;
    }
    const int i = p.pairs[p.big0 + b];
    float * o = (float *) ((char *) p.dst + (i / p.n_used) * p.dst_nb2 + (i % p.n_used) * p.dst_nb1);
    o[r] = p.c32[(int64_t) b * p.rows + r];
#else
    __trap();
#endif
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel:
// 0 quantize, 1 gather_f16, 2 scatter, then per type (Q4_K, Q5_K, Q6_K: the Rust side's TYPES)
// at 3 + 5 t: mmvq G = 4, mmvq G = 2, mmq, dequant, (unused).
#define LEGION_MMG_T(T)                                          \
    reinterpret_cast<const void *>(&mmvq<T, 4>),                 \
    reinterpret_cast<const void *>(&mmvq<T, 2>),                 \
    reinterpret_cast<const void *>(&mmq<T>),                     \
    reinterpret_cast<const void *>(&dequant<T>),                 \
    nullptr

extern "C" const void * const legion_mmid_group_kernels[3 + 3 * 5] = {
    reinterpret_cast<const void *>(&quantize),
    reinterpret_cast<const void *>(&gather_f16),
    reinterpret_cast<const void *>(&scatter),
    LEGION_MMG_T(GGML_TYPE_Q4_K),
    LEGION_MMG_T(GGML_TYPE_Q5_K),
    LEGION_MMG_T(GGML_TYPE_Q6_K),
};
