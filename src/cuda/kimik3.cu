// Kimi-K3's own ops (src/model/kimik3/ops.rs, whose CPU references define them): the situ
// activation, the attention residuals' mix over the block sums and the causal MLA attention over the 576-wide latent cache (latent | shared rotary key, no
// RoPE). Kernel bodies only: the Rust side (src/model/kimik3/ops/cuda.rs) launches them with
// cudaLaunchKernel, each node described generically (data, shape, byte strides, type) as in
// legion_kimi_args.
//
// Correctness first (plain SIMT, sm_70 and up); sums run in another order than the CPU's, so
// values match it to rounding, not bit for bit.

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

extern "C" {

struct legion_kimi_args {
    void *       dst;
    int64_t      ne[4];
    int64_t      nb[4];
    const void * src[10];
    int64_t      src_ne[10][4];
    int64_t      src_nb[10][4];
    int32_t      src_type[10];
    int32_t      n_src;
    int32_t      params[8];
};

}  // extern "C"

namespace {

using A = legion_kimi_args;

__device__ __forceinline__ const char * src(const A & a, int s) {
    return (const char *) a.src[s];
}

__device__ __forceinline__ float pf(int32_t p) {
    return __int_as_float(p);
}

__device__ __forceinline__ int64_t elements(const A & a) {
    return a.ne[0] * a.ne[1] * a.ne[2] * a.ne[3];
}

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets it.
__device__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, nw = blockDim.x / 32;
    __syncthreads();
    if (l == 0) {
        sh[w] = v;
    }
    __syncthreads();
    v = l < nw ? sh[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// situ(g) · lbeta·tanh(u / lbeta), situ(g) = beta·tanh(g / beta)·sigmoid(g); params beta, lbeta.
__global__ void situ_kernel(const A a) {
    const float * g = (const float *) src(a, 0);
    const float * u = (const float *) src(a, 1);
    float *       o = (float *) a.dst;
    const float   beta = pf(a.params[0]), lbeta = pf(a.params[1]);
    const int64_t n = elements(a);
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const float x = g[i];
        o[i]          = beta * tanhf(x / beta) * sigm(x) * (lbeta * tanhf(u[i] / lbeta));
    }
}

constexpr int MIX_MAX = 16;

// Value v of the attention residuals' mix of token t: source 1 (the prefix sum, [e, n] F32)
// for v == 0, else block v - 1 of the stack in source 2 ([e, n, blocks] F32).
__device__ __forceinline__ const float * mix_src(const A & a, int v, int64_t t) {
    if (v == 0) {
        return (const float *) (src(a, 1) + t * a.src_nb[1][1]);
    }
    return (const float *) (src(a, 2) + t * a.src_nb[2][1] + (v - 1) * a.src_nb[2][2]);
}

// The attention residuals' mix of one token (block): the blocks of the stack (source 2, if
// any) and the prefix sum (source 1), weighted by w (source 0, F32 [e]); params eps.
// score_v = Σ w · x_v / rms(x_v), softmax over the values, out = Σ p_v · x_v.
__global__ void res_mix_kernel(const A a) {
    __shared__ float sh[32];
    __shared__ float score[MIX_MAX];
    const int64_t    t   = blockIdx.x;
    const int64_t    e   = a.ne[0];
    const int        nv  = 1 + (a.n_src > 2 ? (int) a.src_ne[2][2] : 0);
    const float      eps = pf(a.params[0]);
    const float *    w   = (const float *) src(a, 0);
    for (int v = 0; v < nv; v++) {
        const float * x  = mix_src(a, v, t);
        float         sq = 0.f, d = 0.f;
        for (int64_t i = threadIdx.x; i < e; i += blockDim.x) {
            sq += x[i] * x[i];
            d += x[i] * w[i];
        }
        sq = block_sum(sq, sh);
        d  = block_sum(d, sh);
        if (threadIdx.x == 0) {
            score[v] = d * rsqrtf(sq / (float) e + eps);
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int v = 0; v < nv; v++) {
        m = fmaxf(m, score[v]);
    }
    float sum = 0.f;
    for (int v = 0; v < nv; v++) {
        sum += expf(score[v] - m);
    }
    float * o = (float *) ((char *) a.dst + t * a.nb[1]);
    for (int64_t i = threadIdx.x; i < e; i += blockDim.x) {
        float acc = 0.f;
        for (int v = 0; v < nv; v++) {
            acc += expf(score[v] - m) / sum * mix_src(a, v, t)[i];
        }
        o[i] = acc;
    }
}

// The block stack with one more block: the stack in source 1 ([e, n, k] F32, if any), then
// source 0 ([e, n] F32). dst [e, n, k + 1], contiguous.
__global__ void res_push_kernel(const A a) {
    const int64_t e = a.ne[0], n = a.ne[1], k = a.ne[2];
    const int64_t total = e * n * k;
    float *       o     = (float *) a.dst;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t c = i % e, t = (i / e) % n, b = i / (e * n);
        const float * x = b == k - 1 ? (const float *) (src(a, 0) + t * a.src_nb[0][1]) :
                                       (const float *) (src(a, 1) + t * a.src_nb[1][1] +
                                                        b * a.src_nb[1][2]);
        o[i] = x[c];
    }
}

constexpr int ATTN_THREADS = 128;
constexpr int ATTN_CHUNK   = 64;
constexpr int ATTN_MAX_D   = 1024;
constexpr int ATTN_PER     = 8;  // values per thread: dv up to 1024

// Causal MLA attention of one token and head (block (token, head)): q (source 0, F32 [d, h, n]),
// cache (source 1, F16 [d, cells]), block table (source 2, I32 [width, n_seqs]), positions
// (source 3, I32 [n]); params n_tok, scale, block, dv. Token t of sequence t / n_tok at
// position p reads the keys of positions 0..=p (rows of d values) and their first dv values.
// Positions past the table's width and table entries outside the cache are skipped, never read
// (no key left: zeros). Online softmax over chunks of keys.
__global__ void attn_kernel(const A a) {
    __shared__ float   qs[ATTN_MAX_D];
    __shared__ float   sc[ATTN_CHUNK];
    __shared__ int64_t cells[ATTN_CHUNK];
    const int64_t      d = a.src_ne[0][0];
    const int64_t      t = blockIdx.x, hd = blockIdx.y;
    const int          n_tok = a.params[0];
    const float        scale = pf(a.params[1]);
    const int          block = a.params[2];
    const int64_t      dv    = a.params[3];
    const int64_t      s     = t / n_tok;
    const int64_t      p     = ((const int32_t *) src(a, 3))[t];
    const float *      q     = (const float *) (src(a, 0) + hd * a.src_nb[0][1] + t * a.src_nb[0][2]);
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        qs[i] = q[i];
    }
    const int32_t * table = (const int32_t *) (src(a, 2) + s * a.src_nb[2][1]);
    const int64_t   nb1   = a.src_nb[1][1];
    const int64_t   width = a.src_ne[2][0], n_cells = a.src_ne[1][1];
    const int       lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    float           acc[ATTN_PER];
    for (int i = 0; i < ATTN_PER; i++) {
        acc[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    __syncthreads();
    for (int64_t j0 = 0; j0 <= p; j0 += ATTN_CHUNK) {
        const int nk = (int) min((int64_t) ATTN_CHUNK, p + 1 - j0);
        for (int k = threadIdx.x; k < nk; k += blockDim.x) {
            const int64_t pos  = j0 + k;
            const int64_t page = pos / block < width ? (int64_t) table[pos / block] : -1;
            const int64_t c    = page * block + pos % block;
            cells[k]           = page >= 0 && c < n_cells ? c : -1;
        }
        __syncthreads();
        for (int k = warp; k < nk; k += nw) {
            if (cells[k] < 0) {
                if (lane == 0) {
                    sc[k] = -INFINITY;
                }
                continue;
            }
            const __half * row = (const __half *) (src(a, 1) + cells[k] * nb1);
            float          dot = 0.f;
            for (int64_t i = lane; i < d; i += 32) {
                dot += qs[i] * __half2float(row[i]);
            }
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            }
            if (lane == 0) {
                sc[k] = dot * scale;
            }
        }
        __syncthreads();
        float cm = m;
        for (int k = 0; k < nk; k++) {
            cm = fmaxf(cm, sc[k]);
        }
        const float corr = cm == -INFINITY ? 1.f : expf(m - cm);
        l *= corr;
        for (int i = 0; i < ATTN_PER; i++) {
            acc[i] *= corr;
        }
        for (int k = 0; k < nk; k++) {
            if (cells[k] < 0) {
                continue;
            }
            const float    w   = expf(sc[k] - cm);
            const __half * row = (const __half *) (src(a, 1) + cells[k] * nb1);
            l += w;
            for (int i = 0; i < ATTN_PER; i++) {
                const int64_t c = threadIdx.x + (int64_t) i * blockDim.x;
                if (c < dv) {
                    acc[i] += w * __half2float(row[c]);
                }
            }
        }
        m = cm;
        __syncthreads();
    }
    float * o = (float *) ((char *) a.dst + hd * a.nb[1] + t * a.nb[2]);
    for (int i = 0; i < ATTN_PER; i++) {
        const int64_t c = threadIdx.x + (int64_t) i * blockDim.x;
        if (c < dv) {
            o[c] = l > 0.f ? acc[i] / l : 0.f;
        }
    }
}

}  // namespace

extern "C" const void * const legion_kimi_kernels[4] = {
    reinterpret_cast<const void *>(&situ_kernel),
    reinterpret_cast<const void *>(&res_mix_kernel),
    reinterpret_cast<const void *>(&res_push_kernel),
    reinterpret_cast<const void *>(&attn_kernel),
};
