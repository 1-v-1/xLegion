// qwen4exp (Qwen3.8-Flash-Next) hyper-connection mixer: the elementwise ggml-cuda ops of the
// chain that runs where neither the small-step op nor the fused combine-and-norm takes a step
// (decode and verify steps of BF16 mixers without --hc-mix-bf16, the MTP head), and the low-rank
// gate's scale and SiLU in every mixer's tail (#836: all compute in Legion kernels). The host
// side, when each runs and the CPU references are in src/model/qwen4/hc_chain.rs.
//
// Each kernel is ggml-cuda's own expressions in ggml's order, compiled with the same
// --use_fast_math, so it gives ggml's bits:
//
//   lo_act:   y = silu(scale * x + bias)            ggml_scale (scale.cu), then ggml_silu
//                                                   (unary.cuh: x / (1 + expf(-x)))
//   combine:  w = 2 * sigmoid(inj * (1/hc))         ggml_scale, ggml_sigmoid (unary.cu), ggml_scale
//             r' = out * w + r                      ggml's dsv4_hc_post_f32<false> (dsv4-hc.cu)
//   rms_mul:  y = rsqrt(mean(x^2) + eps) * x * g    ggml's rms_norm_f32 (norm.cu) with its fused
//                                                   multiply: the same per-thread sums over the
//                                                   same block size, the same warp and block
//                                                   reduction, then (scale * x) * g; with `xq`
//                                                   also y's Q8_1 blocks as ggml's quantize_q8_1
//                                                   (quantize.cu) writes them for its mmvq, a
//                                                   warp per block of 32 values (#1228)
//
// Adapted from ggml (MIT): ggml/src/ggml-cuda/{scale.cu,unary.cu,unary.cuh,dsv4-hc.cu,norm.cu,
// mmvf.cu,quantize.cu,common.cuh}.

#include "ggml-cuda/common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

#include "hc_lo_act.cuh"

extern "C" {

struct legion_hc_chain {
    const float * x;    // lo_act: F32 [n] (rows of e, x1 apart); combine: out [e, n]; rms_mul: x [e, hc, n]
    const float * res;  // combine: the streams [e, hc, n]
    const float * inj;  // combine: the block's inject weights [hc, n]
    const float * g;    // rms_mul: gamma [e, hc] contiguous
    float *       dst;  // F32, contiguous ([n], [e, hc, n])
    int64_t       e, hc, n;
    // Strides in floats: x (combine: out's row; rms_mul: x's stream and token), res's stream and
    // token, inj's token.
    int64_t x1, x2, r1, r2, i1;
    float   scale, bias;  // lo_act: ggml_scale's; combine: the inject scale (1/hc); rms_mul: eps
    float   scale2;       // combine: the second ggml_scale (2)
    float   eps;          // combine_rms: the norm's eps
    void *  xq;           // rms_mul: y's Q8_1 blocks ([n][hc * e / 32]), or null (e % 32 == 0)
    // combine_rms: null, or weights the mixer reads next, prefetched into L2 (#1371)
    const void * pf[2];
    int64_t      pf_bytes[2];
    int32_t      pf_ctas;  // combine_rms: CTAs after the streams' that only prefetch (0: none)
};

int legion_hc_lo_act_launch(const legion_hc_chain * p, void * stream);
int legion_hc_combine_launch(const legion_hc_chain * p, void * stream);
int legion_hc_rms_mul_launch(const legion_hc_chain * p, void * stream);
int legion_hc_combine_rms_launch(const legion_hc_chain * p, void * stream);
int legion_hc_inject_mv_launch(const legion_hc_chain * p, void * stream);

}  // extern "C"

namespace {

constexpr int WARP = 32;

// ggml's scale_f32 then ggml_cuda_op_silu_single (legion_hc_lo_act, hc_lo_act.cuh), one value a
// thread (in place: x may be dst). Rows of `e` values `x1` floats apart (x1 == e: contiguous;
// x1 > e: the rows of a merged down + inject matmul's down part, #1228).
__global__ void lo_act_kernel(const float * x, float * dst, const float scale, const float bias,
                              const int64_t n, const int64_t e, const int64_t x1) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t at = (i / e) * x1 + i % e;
    dst[at] = legion_hc_lo_act(x[at], scale, bias);
}

// ggml's scale, sigmoid and scale of the inject weights (each a kernel writing F32 there, the
// same values here in registers), then dsv4_hc_post_f32<false>: one value a thread in ggml's
// order (i0 fastest, then the stream, then the token).
__global__ void combine_kernel(const legion_hc_chain p, const float bias) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= p.e * p.hc * p.n) {
        return;
    }
    const int64_t i0   = ir % p.e;
    const int64_t idst = (ir / p.e) % p.hc;
    const int64_t it   = ir / (p.e * p.hc);
    const float   a    = p.scale * p.inj[idst + it * p.i1] + bias;
    const float   sg   = 1.0f / (1.0f + expf(-a));
    const float   post = p.scale2 * sg + bias;

    float sum = p.x[i0 + it * p.x1] * post;
    sum += p.res[i0 + idst * p.r1 + it * p.r2];

    p.dst[i0 + idst * p.e + it * p.e * p.hc] = sum;
}

// ggml's warp_reduce_sum (common.cuh).
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

// ggml's rms_norm_f32<block_size, do_multiply> for one row (stream `blockIdx.x` of token
// `blockIdx.y`), dst contiguous.
template <int block_size>
__global__ void __launch_bounds__(block_size) rms_mul_kernel(const legion_hc_chain p) {
    __shared__ float s_sum[WARP];
    const int     tid   = threadIdx.x;
    const int     ncols = (int) p.e;
    const int64_t row   = blockIdx.x;
    const int64_t tok   = blockIdx.y;
    const float * xc    = p.x + tok * p.x2 + row * p.x1;
    const float * mulc  = p.g + row * p.e;
    float *       dstc  = p.dst + (tok * p.hc + row) * p.e;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = xc[col];
        tmp += xi * xi;
    }
    // ggml's block_reduce<SUM, block_size>.
    tmp = warp_sum(tmp);
    if constexpr (block_size > WARP) {
        const int warp_id = tid / WARP;
        const int lane_id = tid % WARP;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = 0.0f;
        if (lane_id < block_size / WARP) {
            tmp = s_sum[lane_id];
        }
        tmp = warp_sum(tmp);
    }

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + p.scale);

    if (p.xq == nullptr) {
        for (int col = tid; col < ncols; col += block_size) {
            dstc[col] = scale * xc[col] * mulc[col];
        }
        return;
    }
    // ggml's quantize_q8_1 of the values just written (one value a lane, a warp a block: e is a
    // multiple of 32, so every warp's columns are one whole block).
    block_q8_1 * y = (block_q8_1 *) p.xq + (tok * p.hc + row) * (p.e / QK8_1);
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = scale * xc[col] * mulc[col];
        dstc[col] = xi;
        float amax = fabsf(xi);
        float sum  = xi;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int    ib = col / QK8_1, iqs = col % QK8_1;
        y[ib].qs[iqs] = q;
        if (iqs == 0) {
            y[ib].ds = make_half2(d, sum);
        }
    }
}

// combine_rms's prefetch of the mixer weights the matvecs after it read (#1371 round 12): on an
// RTX 40 the Q8_0 mixer matvecs are short kernels bound by DRAM latency, and this kernel (a CTA
// a stream) leaves DRAM idle; prefetched here, their rows are in the (72 MB) L2. The CTAs past
// the streams' (their own SMs) only issue the prefetches, one 128-byte line a thread at a time;
// no value moves.
__device__ __forceinline__ void prefetch_mixer(const legion_hc_chain & p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (blockIdx.y != 0) {
        return;
    }
    const int64_t threads = (int64_t) (gridDim.x - p.hc) * blockDim.x;
    const int64_t tid     = (int64_t) (blockIdx.x - p.hc) * blockDim.x + threadIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (p.pf[i] != nullptr) {
            for (int64_t off = tid * 128; off < p.pf_bytes[i]; off += threads * 128) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"((const char *) p.pf[i] + off));
            }
        }
    }
#else
    (void) p;
#endif
}

// combine_kernel then rms_mul_kernel<block_size> in one launch (decode steps, #1375): the block
// of stream `blockIdx.x` of token `blockIdx.y` makes that row of the new streams with
// combine_kernel's expressions, writes it (dst, [e, hc, n]) and sums its squares as rms_mul_kernel
// sums the row it reads (the same columns per thread, the same reduction), then writes the normed
// row (dst + e * hc * n) from the values it wrote. So both outputs have the two kernels' bits.
template <int block_size>
__global__ void __launch_bounds__(block_size) combine_rms_kernel(const legion_hc_chain p, const float bias) {
    __shared__ float s_sum[WARP];
    if (blockIdx.x >= p.hc) {
        prefetch_mixer(p);
        return;
    }
    const int     tid   = threadIdx.x;
    const int     ncols = (int) p.e;
    const int64_t row   = blockIdx.x;
    const int64_t tok   = blockIdx.y;
    const float   a     = p.scale * p.inj[row + tok * p.i1] + bias;
    const float   sg    = 1.0f / (1.0f + expf(-a));
    const float   post  = p.scale2 * sg + bias;
    const float * outc  = p.x + tok * p.x1;
    const float * resc  = p.res + row * p.r1 + tok * p.r2;
    const float * mulc  = p.g + row * p.e;
    float *       rc    = p.dst + (tok * p.hc + row) * p.e;
    float *       dstc  = rc + p.e * p.hc * p.n;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float sum = outc[col] * post;
        sum += resc[col];
        rc[col] = sum;
        const float xi = sum;
        tmp += xi * xi;
    }
    tmp = warp_sum(tmp);
    if constexpr (block_size > WARP) {
        const int warp_id = tid / WARP;
        const int lane_id = tid % WARP;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        __syncthreads();
        tmp = 0.0f;
        if (lane_id < block_size / WARP) {
            tmp = s_sum[lane_id];
        }
        tmp = warp_sum(tmp);
    }

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + p.eps);

    // (Each thread reads back only the values it wrote.)
    if (p.xq == nullptr) {
        for (int col = tid; col < ncols; col += block_size) {
            dstc[col] = scale * rc[col] * mulc[col];
        }
        return;
    }
    // With `xq`: rms_mul_kernel's Q8_1 blocks of the normed row too (#1371), the same code.
    block_q8_1 * y = (block_q8_1 *) p.xq + (tok * p.hc + row) * (p.e / QK8_1);
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = scale * rc[col] * mulc[col];
        dstc[col] = xi;
        float amax = fabsf(xi);
        float sum  = xi;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        const int    ib = col / QK8_1, iqs = col % QK8_1;
        y[ib].qs[iqs] = q;
        if (iqs == 0) {
            y[ib].ds = make_half2(d, sum);
        }
    }
}

// The inject matmul of decode steps (`--hc-inject-mv`, #1375): F32 weights w (p.x, `p.hc` rows of
// `p.e` values, p.x1 apart) times the normed streams (p.res, `p.n` columns, p.r2 apart) into
// dst [hc, n]. One block of 256 threads per output, with ggml's mul_mat_vec_f<float, float>
// arithmetic for one output (its per-thread float2 sums, then its warp and block reductions), so
// every output has the bits ggml-cuda's mmvf gives it at 1-3 tokens; from 4 tokens ggml-cuda runs
// cuBLAS (TF32 split-K) instead, so there the bits move. The loads of 8 pairs are issued ahead.
__global__ void __launch_bounds__(256) inject_mv_kernel(const legion_hc_chain p) {
    __shared__ float buf_iw[WARP];
    const int     tid  = threadIdx.x;
    const int64_t row  = blockIdx.x;
    const int64_t tok  = blockIdx.y;
    const float2 * x2  = (const float2 *) (p.x + row * p.x1);
    const float2 * y2  = (const float2 *) (p.res + tok * p.r2);
    const int     ncols2 = (int) (p.e / 2);
    if (tid < WARP) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    float sumf = 0.0f;
#pragma unroll 8
    for (int col2 = tid; col2 < ncols2; col2 += 256) {
        const float2 tmpx = __ldg(x2 + col2);
        const float2 tmpy = y2[col2];
        sumf += tmpx.x * tmpy.x;
        sumf += tmpx.y * tmpy.y;
    }
    sumf = warp_sum(sumf);
    buf_iw[tid / WARP] = sumf;
    __syncthreads();
    if (tid < WARP) {
        sumf = buf_iw[tid];
        sumf = warp_sum(sumf);
    }
    if (tid == 0) {
        p.dst[tok * p.hc + row] = sumf;
    }
}

}  // namespace

extern "C" int legion_hc_inject_mv_launch(const legion_hc_chain * p, void * stream) {
    if (p->e < 2 || p->e % 2 != 0 || p->x1 % 2 != 0 || p->r2 % 2 != 0 || p->hc < 1 || p->hc > 65535 ||
        p->n < 1 || p->n > 65535) {
        return (int) cudaErrorInvalidValue;
    }
    const dim3 grid((unsigned) p->hc, (unsigned) p->n, 1);
    inject_mv_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_lo_act_launch(const legion_hc_chain * p, void * stream) {
    if (p->n < 1) {
        return (int) cudaErrorInvalidValue;
    }
    // e and x1 unset (0): n contiguous values.
    const int64_t e  = p->e > 0 ? p->e : p->n;
    const int64_t x1 = p->x1 > 0 ? p->x1 : e;
    if (x1 < e) {
        return (int) cudaErrorInvalidValue;
    }
    constexpr int threads = 256;
    const int64_t blocks = (p->n + threads - 1) / threads;
    lo_act_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(p->x, p->dst, p->scale,
                                                                            p->bias, p->n, e, x1);
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_combine_launch(const legion_hc_chain * p, void * stream) {
    if (p->e < 1 || p->hc < 1 || p->n < 1) {
        return (int) cudaErrorInvalidValue;
    }
    constexpr int threads = 256;
    const int64_t blocks = (p->e * p->hc * p->n + threads - 1) / threads;
    combine_kernel<<<(unsigned) blocks, threads, 0, (cudaStream_t) stream>>>(*p, p->bias);
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_rms_mul_launch(const legion_hc_chain * p, void * stream) {
    if (p->e < 1 || p->hc < 1 || p->n < 1 || p->hc > 65535 || p->n > 65535 ||
        (p->xq != nullptr && p->e % QK8_1 != 0)) {
        return (int) cudaErrorInvalidValue;
    }
    const dim3 grid((unsigned) p->hc, (unsigned) p->n, 1);
    const auto st = (cudaStream_t) stream;
    // ggml's choice (rms_norm_f32_cuda / rms_norm_mul_f32_cuda): 256 threads under 1024 columns.
    if (p->e < 1024) {
        rms_mul_kernel<256><<<grid, 256, 0, st>>>(*p);
    } else {
        rms_mul_kernel<1024><<<grid, 1024, 0, st>>>(*p);
    }
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_combine_rms_launch(const legion_hc_chain * p, void * stream) {
    if (p->e < 1 || p->hc < 1 || p->n < 1 || p->hc > 65535 || p->n > 65535 ||
        (p->xq != nullptr && p->e % QK8_1 != 0) || p->pf_ctas < 0 || p->pf_ctas > 64) {
        return (int) cudaErrorInvalidValue;
    }
    // The streams' CTAs, then those that only prefetch (counted on the Rust side).
    const dim3 grid((unsigned) (p->hc + p->pf_ctas), (unsigned) p->n, 1);
    const auto st = (cudaStream_t) stream;
    // rms_mul's block size.
    if (p->e < 1024) {
        combine_rms_kernel<256><<<grid, 256, 0, st>>>(*p, p->bias);
    } else {
        combine_rms_kernel<1024><<<grid, 1024, 0, st>>>(*p, p->bias);
    }
    return (int) cudaGetLastError();
}
