// qwen4exp hyper-connection mixer, one-token steps with Q8_0 mixer weights (Qwen4-35B-A3B's GGUF,
// #1228): the down projection (with a GGUF's merged inject rows) and the up projection with the
// gated mix, as Legion kernels with the bits of ggml-cuda's ops they replace. The host side, the
// shapes, when it runs and the CPU references are in src/model/qwen4/hc_mv1.rs.
//
// - `down_mv1<NW>`: ggml's mul_mat_vec_q<GGML_TYPE_Q8_0, 1> (mmvq.cu, MIT) for one column: a CTA
//   of NW warps per row (ggml's calc_nwarps: 4, or 8 where its GB10 table halves the K loop),
//   ggml's K loop, vec_dot_q8_0_q8_1 (vecdotq.cuh) on the Q8_1 blocks ggml's quantize_q8_1 wrote
//   (q8_group's quantize op), the cross-warp sums in shared memory in ggml's order and
//   warp_reduce_sum: the same products added in the same order. Every K step's weights are loaded
//   before the first product (more loads in flight than ggml's loop; the sums do not move). Rows
//   below `rank` (the low-rank gate's) get the mixer's scale and SiLU (hc_lo_act.cuh, the kernel
//   ggml's two ops become in hc_chain.cu) before the store, in place of a launch of their own.
// - `up_mix_mv1<HC>`: ggml's quantize_q8_1 of the gate `lo` (rank <= 256 values, every CTA its
//   own copy in shared memory, the same arithmetic), then for each of the CTA's values i the up
//   rows c * e + i of the HC streams as ggml's one-column mmvq sums them at this width (its
//   small-K variant: 4 warps of which only the first has K steps, so a row is one warp's
//   warp_reduce_sum of one vec_dot a lane), then ggml's gated hc_pre of those HC gate values and
//   xn (dsv4_hc_pre_f32<true>, as hc_mix16.cu: scale * sum_c xn[c] * sigmoid(gate[c])). The
//   gates stay in registers instead of being written and read back, and two launches go.
//
// - `down_mvn<NC, NW>`: the same at 2-8 tokens (MTP verify groups, a few users), ggml's
//   mul_mat_vec_q<GGML_TYPE_Q8_0, NC>: two rows a CTA, its generic table's warps (4 up to 4
//   columns, 2 above), its K loop with every column's sums of a row in the thread's registers,
//   the cross-warp sums in shared memory and warp_reduce_sum, the same epilogue.
// - `up_mix_mv1` takes 1-8 tokens: each CTA quantizes every token's `lo` (a column `lo_ld`
//   floats after the last, a view of the down node's rows) and runs its rows for each token; at
//   2-8 columns ggml's up mmvq leaves its small-K variant but sums a row the same way (the rank's
//   8 blocks are one K step of the first warp, the other warps add zeros), so the same bits.
//
// Built with the same --use_fast_math as ggml-cuda, the same expressions, so the same bits.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cstdint>

#include "hc_lo_act.cuh"

extern "C" {

struct legion_hc_mv1 {
    const void *  w;      // Q8_0 rows of k values, w_nb1 bytes apart
    int64_t       w_nb1;
    const void *  xq;     // down: block_q8_1 [n][k / 32], ggml's quantize_q8_1 of xn; up: null,
                          // or where the mix's Q8_1 blocks go ([n][e / 32], #1371)
    const float * lo;     // up: F32 [n][lo_ld], the activated low-rank gate (k values a token)
    const float * xn;     // up: F32 [n][hc][e], the normed streams
    float *       dst;    // down: F32 [n][rows]; up: F32 [n][e]
    int32_t       k;      // values per weight row, a multiple of 32
    int32_t       rows;   // down: weight rows (the grid)
    int32_t       rank;   // down: rows that get the scale and SiLU (the first ones)
    int32_t       nw;     // down: warps per CTA, 4 or 8
    int32_t       e;      // up: values per stream
    int32_t       hc;     // up: streams
    float         scale;  // down: the SiLU's input scale (1 / hc); up: the mix's scale
    float         bias;   // down: ggml_scale's bias (0)
    int32_t       n;      // tokens (columns), 1-8
    int32_t       lo_ld;  // up: floats from one token's lo to the next
};

// Launch the kernels on `stream`; return a cudaError_t.
int legion_hc_mv1_down_launch(const legion_hc_mv1 * p, void * stream);
int legion_hc_mv1_up_mix_launch(const legion_hc_mv1 * p, void * stream);

}  // extern "C"

namespace {

// Most K steps a thread of down_mv1 holds in registers.
constexpr int MAX_IT = 8;

// up_mix_mv1: warps per CTA and values per warp (32 warps of one value when it writes the mix's
// Q8_1 blocks: a CTA then holds one block's 32 values), most Q8_1 blocks of `lo`.
constexpr int UP_WARPS    = 8;
constexpr int UP_EPW      = 2;
constexpr int UP_WARPS_Q8 = 32;
constexpr int UP_EPW_Q8   = 1;
constexpr int UP_BLOCKS = 8;

// Most tokens (ggml's MMVQ_MAX_BATCH_SIZE).
constexpr int MAX_TOK = 8;

template <int NW>
__global__ void __launch_bounds__(NW * WARP_SIZE, 1) down_mv1(const legion_hc_mv1 p) {
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr * NW * WARP_SIZE / qi;

    const int row = blockIdx.x;
    const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int blocks_per_row_x = p.k / QK8_0;
    const block_q8_0 * w = (const block_q8_0 *) ((const char *) p.w + (int64_t) row * p.w_nb1);
    const block_q8_1 * y = (const block_q8_1 *) p.xq;

    const int kb0 = tid / (qi / vdr);
    // x block quant index when casting the quants to int
    const int kqs = vdr * (tid % (qi / vdr));

    // The weights of every K step first.
    int   v[MAX_IT][vdr];
    float dw[MAX_IT];
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int kbx = kb0 + it * blocks_per_iter;
        if (kbx < blocks_per_row_x) {
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                v[it][i] = get_int_b2(w[kbx].qs, kqs + i);
            }
            dw[it] = __half2float(w[kbx].d);
        }
    }

    // The input's blocks of every K step too (from L2: every CTA reads them).
    int   u[MAX_IT][vdr];
    float dy[MAX_IT];
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int kbx = kb0 + it * blocks_per_iter;
        if (kbx < blocks_per_row_x) {
#pragma unroll
            for (int i = 0; i < vdr; ++i) {
                u[it][i] = get_int_b4(y[kbx].qs, kqs + i);
            }
            dy[it] = __low2float(y[kbx].ds);
        }
    }

    // partial sum for each thread, ggml's K loop
    float tmp = 0.0f;
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int kbx = kb0 + it * blocks_per_iter;
        if (kbx < blocks_per_row_x) {
            tmp += vec_dot_q8_0_q8_1_impl<float, vdr>(v[it], u[it], dw[it], dy[it]);
        }
    }

    __shared__ float tmp_shared[NW - 1][WARP_SIZE];
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int l = 0; l < NW - 1; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
    }
    tmp = warp_reduce_sum<WARP_SIZE>(tmp);

    if (threadIdx.x == 0) {
        p.dst[row] = row < p.rank ? legion_hc_lo_act(tmp, p.scale, p.bias) : tmp;
    }
}

// ggml's mul_mat_vec_q<GGML_TYPE_Q8_0, NC> (NC = 2-8 columns): rows_per_cuda_block 2, NW warps.
template <int NC, int NW>
__global__ void __launch_bounds__(NW * WARP_SIZE, 1) down_mvn(const legion_hc_mv1 p) {
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int rpb = 2;
    constexpr int blocks_per_iter = vdr * NW * WARP_SIZE / qi;

    const int tid  = WARP_SIZE * threadIdx.y + threadIdx.x;
    const int row0 = rpb * blockIdx.x;
    const int blocks_per_row_x = p.k / QK8_0;
    const int stride_col_y     = p.k / QK8_1;
    const block_q8_1 * y = (const block_q8_1 *) p.xq;

    // partial sum for each thread
    float tmp[NC][rpb] = {{0.0f}};

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi / vdr));

        // The K step's weights of both rows first (read once for every column).
        int   v[rpb][vdr];
        float dw[rpb];
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            const block_q8_0 * w = (const block_q8_0 *) ((const char *) p.w + (int64_t) (row0 + i) * p.w_nb1) + kbx;
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                v[i][l] = get_int_b2(w->qs, kqs + l);
            }
            dw[i] = __half2float(w->d);
        }

#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const block_q8_1 * yb = &y[j * stride_col_y + kbx];
            int u[vdr];
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                u[l] = get_int_b4(yb->qs, kqs + l);
            }
            const float dy = __low2float(yb->ds);
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                tmp[j][i] += vec_dot_q8_0_q8_1_impl<float, vdr>(v[i], u, dw[i], dy);
            }
        }
    }

    __shared__ float tmp_shared[NW - 1][NC][rpb][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum<WARP_SIZE>(tmp[j][i]);

            const int row = row0 + i;
            if (threadIdx.x == i && row < p.rows) {
                const float r = tmp[j][i];
                p.dst[(int64_t) j * p.rows + row] = row < p.rank ? legion_hc_lo_act(r, p.scale, p.bias) : r;
            }
        }
    }
}

template <int HC, int WARPS, int UP_EPW, bool Q8>
__global__ void __launch_bounds__(WARPS * WARP_SIZE, 1) up_mix_mv1(const legion_hc_mv1 p) {
    constexpr int qi  = QI8_0;
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;

    const int warp = threadIdx.y, lane = threadIdx.x;
    const int blocks_per_row_x = p.k / QK8_0;
    const int i0  = (blockIdx.x * WARPS + warp) * UP_EPW;
    const int kbx = lane / (qi / vdr);
    const int kqs = vdr * (lane % (qi / vdr));
    const bool active = kbx < blocks_per_row_x;

    // The weights of the warp's rows first.
    int   v[UP_EPW][HC][vdr];
    float dw[UP_EPW][HC];
#pragma unroll
    for (int j = 0; j < UP_EPW; ++j) {
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = i0 + j;
            if (active && i < p.e) {
                const block_q8_0 * w =
                    (const block_q8_0 *) ((const char *) p.w + (int64_t) (c * p.e + i) * p.w_nb1) + kbx;
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    v[j][c][l] = get_int_b2(w->qs, kqs + l);
                }
                dw[j][c] = __half2float(w->d);
            }
        }
    }

    // ggml's quantize_q8_1 of every token's lo, a warp per block (one value a lane).
    __shared__ __align__(16) int8_t sqs[MAX_TOK][UP_BLOCKS * QK8_1];
    __shared__ float sd[MAX_TOK][UP_BLOCKS];
    // Q8: the CTA's outputs (one Q8_1 block of each token).
    __shared__ float smix[Q8 ? MAX_TOK : 1][QK8_1];
    for (int tb = warp; tb < p.n * blocks_per_row_x; tb += WARPS) {
        const int t = tb / blocks_per_row_x, b = tb % blocks_per_row_x;
        const float xi = p.lo[(int64_t) t * p.lo_ld + b * QK8_1 + lane];
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        sqs[t][b * QK8_1 + lane] = q;
        if (lane == 0) {
            // the scale as the block stores it (make_half2's F16) and the dot reads it back
            sd[t][b] = __half2float(__float2half(d));
        }
    }
    __syncthreads();

    for (int t = 0; t < p.n; ++t) {
#pragma unroll
        for (int j = 0; j < UP_EPW; ++j) {
            const int i = i0 + j;
            if (i >= p.e) {
                break;
            }
            float g[HC];
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float s = 0.0f;
                if (active) {
                    const int * uq = (const int *) (sqs[t] + kbx * QK8_1);
                    int u[vdr];
#pragma unroll
                    for (int l = 0; l < vdr; ++l) {
                        u[l] = uq[kqs + l];
                    }
                    s += vec_dot_q8_0_q8_1_impl<float, vdr>(v[j][c], u, dw[j][c], sd[t][kbx]);
                }
                g[c] = warp_reduce_sum<WARP_SIZE>(s);
            }
            if (lane == 0) {
                const float * xn = p.xn + (int64_t) t * HC * p.e;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float xv = xn[c * p.e + i];
                    const float wv = 1.0f / (1.0f + expf(-g[c]));
                    sum += xv * wv;
                }
                const float out = p.scale * sum;
                p.dst[(int64_t) t * p.e + i] = out;
                if constexpr (Q8) {
                    smix[t][i - blockIdx.x * QK8_1] = out;
                }
            }
        }
    }
    if constexpr (Q8) {
        // ggml's quantize_q8_1 of the CTA's block of every token (one value a lane, a warp a
        // token, as quantize.cu: the same reductions, rounding and F16 scale and sum).
        __syncthreads();
        if (warp < p.n) {
            const float xi   = smix[warp][lane];
            float       amax = fabsf(xi);
            float       sum  = xi;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
            block_q8_1 * y = (block_q8_1 *) p.xq + (int64_t) warp * (p.e / QK8_1) + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) {
                y->ds = make_half2(d, sum);
            }
        }
    }
}

}  // namespace

extern "C" int legion_hc_mv1_down_launch(const legion_hc_mv1 * p, void * stream) {
    const int bpr = p->k / QK8_0;
    const int bpi = VDR_Q8_0_Q8_1_MMVQ * p->nw * WARP_SIZE / QI8_0;
    if (p->k < QK8_0 || p->k % QK8_0 != 0 || p->rows < 1 || p->rank < 0 || p->rank > p->rows ||
        p->w_nb1 % 2 != 0 || p->n < 1 || p->n > MAX_TOK) {
        return (int) cudaErrorInvalidValue;
    }
    const auto st = (cudaStream_t) stream;
    if (p->n > 1) {
        // ggml's generic table at 2-8 columns: 4 warps up to 4, 2 above; two rows a CTA.
        if (p->rows % 2 != 0 || p->nw != (p->n <= 4 ? 4 : 2)) {
            return (int) cudaErrorInvalidValue;
        }
        const unsigned grid = p->rows / 2;
        switch (p->n) {
            case 2: down_mvn<2, 4><<<grid, dim3(WARP_SIZE, 4), 0, st>>>(*p); break;
            case 3: down_mvn<3, 4><<<grid, dim3(WARP_SIZE, 4), 0, st>>>(*p); break;
            case 4: down_mvn<4, 4><<<grid, dim3(WARP_SIZE, 4), 0, st>>>(*p); break;
            case 5: down_mvn<5, 2><<<grid, dim3(WARP_SIZE, 2), 0, st>>>(*p); break;
            case 6: down_mvn<6, 2><<<grid, dim3(WARP_SIZE, 2), 0, st>>>(*p); break;
            case 7: down_mvn<7, 2><<<grid, dim3(WARP_SIZE, 2), 0, st>>>(*p); break;
            default: down_mvn<8, 2><<<grid, dim3(WARP_SIZE, 2), 0, st>>>(*p); break;
        }
        return (int) cudaGetLastError();
    }
    if ((p->nw != 4 && p->nw != 8) || bpr > MAX_IT * bpi) {
        return (int) cudaErrorInvalidValue;
    }
    if (p->nw == 8) {
        down_mv1<8><<<p->rows, dim3(WARP_SIZE, 8), 0, st>>>(*p);
    } else {
        down_mv1<4><<<p->rows, dim3(WARP_SIZE, 4), 0, st>>>(*p);
    }
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_mv1_up_mix_launch(const legion_hc_mv1 * p, void * stream) {
    if (p->hc != 4 || p->k < QK8_0 || p->k % QK8_0 != 0 || p->k / QK8_0 > UP_BLOCKS || p->e < 1 ||
        p->w_nb1 % 2 != 0 || p->n < 1 || p->n > MAX_TOK || p->lo_ld < p->k) {
        return (int) cudaErrorInvalidValue;
    }
    const auto st = (cudaStream_t) stream;
    if (p->xq != nullptr) {
        // One CTA a Q8_1 block of the mix: 32 warps of one value.
        static_assert(UP_WARPS_Q8 * UP_EPW_Q8 == QK8_1, "a CTA is one block");
        if (p->e % QK8_1 != 0) {
            return (int) cudaErrorInvalidValue;
        }
        up_mix_mv1<4, UP_WARPS_Q8, UP_EPW_Q8, true><<<p->e / QK8_1, dim3(WARP_SIZE, UP_WARPS_Q8), 0, st>>>(*p);
        return (int) cudaGetLastError();
    }
    const int per  = UP_WARPS * UP_EPW;
    const int grid = (p->e + per - 1) / per;
    up_mix_mv1<4, UP_WARPS, UP_EPW, false><<<grid, dim3(WARP_SIZE, UP_WARPS), 0, st>>>(*p);
    return (int) cudaGetLastError();
}
