// qwen4exp hyper-connection mixer after its norm, steps of 1-8 tokens, from FP8 E4M3 copies of the
// low-rank down and up matrices (one F32 scale per row; `legion serve --hc-fp8`, #1375). The host
// side, the shapes, when it runs and the CPU reference are in src/model/qwen4/hc_fp8.rs.
//
// - `hc_fp8_down<N>`: lo[t][r] = silu(lo_scale * s_r * sum_j w[r][j] * xn[t][j]) for the rank's
//   rows r, DOWN_ROWS rows a CTA of DOWN_THREADS threads: each thread takes 16-byte chunks of the
//   rows (one 128-bit load a row per K step, all rows' loads before the products), decodes them to
//   F32 (E4M3 -> half is exact) and multiplies them with the tokens' xn (read through the cache:
//   every CTA reads the same xn); warp sums, then the CTA's warps in order.
// - `hc_fp8_up_mix<N>`: for the value i of a warp, the up rows c * e + i of the HC streams (rank
//   bytes each, 8 a lane per chunk, loaded before anything else), each dotted with every token's
//   lo (read through the cache), times its scale: the gates g_c, summed over the warp and kept in
//   registers; lane t then writes ggml's gated hc_pre of token t:
//   scale * sum_c xn[t][c * e + i] * sigmoid(g_c).
//
// F32 activations and sums: the copies' rounding is the only one added to the BF16 path's.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "hc_lo_act.cuh"

extern "C" {

struct legion_hc_fp8 {
    const uint8_t * down;    // E4M3 [rank][k]
    const float *   down_s;  // [rank]
    const uint8_t * up;      // E4M3 [hc * e][rank]
    const float *   up_s;    // [hc * e]
    const float *   xn;      // F32 [n][hc][e], the normed streams (k = hc * e values a token)
    float *         lo;      // F32 [n][rank], the activated low-rank gate (the node's tail)
    float *         dst;     // F32 [n][e]
    int32_t         k;       // hc * e, a multiple of 16
    int32_t         rank;    // a multiple of 8, at most UP_IT * 256
    int32_t         e;
    int32_t         n;       // tokens, 1-8
    float           lo_scale;  // the SiLU's input scale (1 / hc)
    float           scale;     // the mix's scale (1 / hc)
};

// Launch both kernels on `stream`; return a cudaError_t.
int legion_hc_fp8_mix_launch(const legion_hc_fp8 * p, void * stream);

}  // extern "C"

namespace {

constexpr int HC           = 4;
constexpr int MAX_TOK      = 8;
constexpr int DOWN_ROWS    = 4;
constexpr int DOWN_THREADS = 256;
constexpr int DOWN_WARPS   = DOWN_THREADS / 32;
constexpr int UP_WARPS     = 8;
// Chunks of 8 values a lane takes of an up row (rank <= UP_IT * 256).
constexpr int UP_IT        = 4;

__device__ __forceinline__ float2 e4m3x2(uint16_t two) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) two, __NV_E4M3);
    return __half22float2(*(const __half2 *) &h);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

template <int N>
__global__ void __launch_bounds__(DOWN_THREADS) hc_fp8_down(const legion_hc_fp8 p) {
    const int r0 = blockIdx.x * DOWN_ROWS;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    float acc[DOWN_ROWS][N];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            acc[r][t] = 0.0f;
        }
    for (int k0 = tid * 16; k0 < p.k; k0 += DOWN_THREADS * 16) {
        uint4 raw[DOWN_ROWS];
#pragma unroll
        for (int r = 0; r < DOWN_ROWS; ++r) {
            raw[r] = __ldg((const uint4 *) (p.down + (int64_t) (r0 + r) * p.k + k0));
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float4 * xv = (const float4 *) (p.xn + (int64_t) t * p.k + k0);
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = __ldg(xv + i);
            }
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint16_t * pairs = (const uint16_t *) &raw[r];
                float s = acc[r][t];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 a = e4m3x2(pairs[2 * i]);
                    const float2 b = e4m3x2(pairs[2 * i + 1]);
                    s += a.x * x[i].x + a.y * x[i].y + b.x * x[i].z + b.y * x[i].w;
                }
                acc[r][t] = s;
            }
        }
    }
    __shared__ float part[DOWN_WARPS][DOWN_ROWS * N];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float s = warp_sum(acc[r][t]);
            if (lane == 0) {
                part[warp][r * N + t] = s;
            }
        }
    __syncthreads();
    if (tid < DOWN_ROWS * N) {
        const int r = tid / N, t = tid % N;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < DOWN_WARPS; ++w) {
            s += part[w][tid];
        }
        const int row = r0 + r;
        p.lo[(int64_t) t * p.rank + row] = legion_hc_lo_act(s * p.down_s[row], p.lo_scale, 0.0f);
    }
}

template <int N>
__global__ void __launch_bounds__(UP_WARPS * 32) hc_fp8_up_mix(const legion_hc_fp8 p) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = blockIdx.x * UP_WARPS + warp;
    if (i >= p.e) {
        return;
    }
    // The warp's rows first.
    uint2 w[HC][UP_IT];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int it = 0; it < UP_IT; ++it) {
            const int k0 = lane * 8 + it * 256;
            w[c][it] = k0 < p.rank ? __ldg((const uint2 *) (p.up + (int64_t) (c * p.e + i) * p.rank + k0))
                                   : make_uint2(0, 0);
        }
    float g[HC][N];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int t = 0; t < N; ++t) {
            g[c][t] = 0.0f;
        }
#pragma unroll
    for (int it = 0; it < UP_IT; ++it) {
        const int k0 = lane * 8 + it * 256;
        if (k0 >= p.rank) {
            break;
        }
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float4 * lv = (const float4 *) (p.lo + (int64_t) t * p.rank + k0);
            const float4 l0 = __ldg(lv), l1 = __ldg(lv + 1);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint16_t * pairs = (const uint16_t *) &w[c][it];
                const float2 a = e4m3x2(pairs[0]), b = e4m3x2(pairs[1]);
                const float2 d = e4m3x2(pairs[2]), f = e4m3x2(pairs[3]);
                g[c][t] += a.x * l0.x + a.y * l0.y + b.x * l0.z + b.y * l0.w + d.x * l1.x + d.y * l1.y +
                           f.x * l1.z + f.y * l1.w;
            }
        }
    }
    float sc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        sc[c] = p.up_s[c * p.e + i];
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float gate[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            gate[c] = warp_sum(g[c][t]) * sc[c];
        }
        if (lane == t) {
            const float * xn = p.xn + (int64_t) t * p.k;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                sum += xn[c * p.e + i] * (1.0f / (1.0f + expf(-gate[c])));
            }
            p.dst[(int64_t) t * p.e + i] = p.scale * sum;
        }
    }
}

template <int N>
void launch(const legion_hc_fp8 & p, cudaStream_t st) {
    hc_fp8_down<N><<<p.rank / DOWN_ROWS, DOWN_THREADS, 0, st>>>(p);
    hc_fp8_up_mix<N><<<(p.e + UP_WARPS - 1) / UP_WARPS, UP_WARPS * 32, 0, st>>>(p);
}

}  // namespace

extern "C" int legion_hc_fp8_mix_launch(const legion_hc_fp8 * p, void * stream) {
    if (p->k < 16 || p->k % 16 != 0 || p->k != HC * p->e || p->rank < 8 || p->rank % 8 != 0 ||
        p->rank > UP_IT * 256 || p->rank % DOWN_ROWS != 0 || p->n < 1 || p->n > MAX_TOK) {
        return (int) cudaErrorInvalidValue;
    }
    const auto st = (cudaStream_t) stream;
    switch (p->n) {
        case 1: launch<1>(*p, st); break;
        case 2: launch<2>(*p, st); break;
        case 3: launch<3>(*p, st); break;
        case 4: launch<4>(*p, st); break;
        case 5: launch<5>(*p, st); break;
        case 6: launch<6>(*p, st); break;
        case 7: launch<7>(*p, st); break;
        default: launch<8>(*p, st); break;
    }
    return (int) cudaGetLastError();
}
