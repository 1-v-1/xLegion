// qwen4exp (Qwen3.8-Flash-Next) hyper-connection mixer, prompt steps: the up matmul and the
// gated mix in one kernel, instead of ggml's mul_mat (MMQ, which writes the gate: hc * n_embd
// F32 values per token) and dsv4_hc_pre (which reads the gate and xn back). The host side, the
// shapes, when it runs and the CPU reference are in src/model/qwen4/hc_up_mix.rs:
//
//   lq, ld = lo quantized as ggml-cuda's quantize_mmq_q8_1 does for a Q8_0 weight
//   gate   = up . lo                          up: Q8_0 [rank -> hc * n_embd], MMQ's sums
//   mixed  = scale * sum_c xn[c] * sigmoid(gate[c])
//
// xn is read, or rebuilt as (res * norm scale) * gamma from the streams and scales hc_post_norm
// writes in its place (up_mix_mma<true>, #526; up_mix_bf16<true> for BF16 up weights).
//
// Two kernels:
// - `quantize_lo`: a warp per (token, group of 32): ggml's expressions (127 / amax, roundf, the
//   scale as 1 / d_inv), into [group][token][32] quants and [group][token] scales.
// - `up_mix_mma` (sm80/hc_up_mix.cuh): the matmul on int8 MMA with MMQ's float sums, then the
//   mix.
// BF16 up weights (the NVFP4 checkpoints, #836) take `lo_bf16` and `up_mix_bf16` instead
// (sm80/hc_up_mix_bf16.cuh, on by default): the BF16 GEMM's m16n8k16 products in K order, then
// the same mix, cuBLAS's sums at the mixer's shape. At rank 320 (or 256, #1375) and 512 tokens
// or more `up_mix_bf16_reg` (#1183) runs in its place: the same instructions per output, the up
// rows held in registers and lo shared by the CTA's warps, so the mix streams its bytes near the
// memory's rate.
//
// The same bits as ggml's two ops wherever ggml's MMQ computes each output tile in one CTA
// (no stream-k split, whose fixup adds the partial sums in another order); the Rust side takes
// this op only there.

#include "device_cache.cuh"
#include "ggml-cuda/common.cuh"

#include <atomic>
#include <cstdint>

extern "C" {

struct legion_hc_up_mix {
    const char *  up;      // Q8_0 [hc * e rows][rank], up_nb1 bytes per row
    int64_t       up_nb1;
    const float * lo;      // F32 [n][rank], rows contiguous
    const float * xn;      // F32 [n][hc][e], contiguous
    float *       mixed;   // F32 [n][e]
    int8_t *      lq;      // scratch: lo's quants, [rank / 32][n][32]
    float *       ld;      // scratch: lo's scales, [rank / 32][n]
    int32_t       e, hc, rank, n;
    float         scale;
    // Null (xn is read), or xn is rebuilt from what hc_post_norm wrote instead of it (fused.cu,
    // scale_at): res F32 [n][hc][e] (the new streams), sc F32 [n][hc] (each stream's norm
    // scale) and g F32 [hc][e] (gamma), xn = (res * sc) * g with the norm kernels' two rounded
    // multiplies, so the same bits.
    const float * res;
    const float * sc;
    const float * g;
    // Nonzero: res holds BF16 values ([n][hc][e] __nv_bfloat16, hc_post_norm's BF16 streams,
    // #826 `legion serve --hc-streams-bf16`, #1183 `--hc-bf16` for BF16 up rows), each widened
    // to F32 before the rebuild.
    int32_t       res_bf16;
    // Nonzero: up holds BF16 rows ([hc * e rows][rank] __nv_bfloat16, the NVFP4 checkpoints'
    // mixers, #836) and the matmul is a BF16 MMA GEMM (sm80/hc_up_mix_bf16.cuh): lo is
    // rounded into lob, lq / ld are unused, and xn is read or rebuilt from the streams (res,
    // sc, g; F32, or BF16 with res_bf16: `legion serve --hc-bf16`, #1183).
    int32_t       up_bf16;
    void *        lob;     // scratch: lo as BF16, [n][rank]
    // Nonzero: lob already holds lo as BF16 (written by legion_hc_up_lob_launch in a node of
    // its own, the place ggml's gate takes, #836), so the launch does not round lo again.
    int32_t       lob_ready;
    // BF16 up only (#1183, the node fusion's mix cast): null, or mixed rounded to BF16 as
    // ggml-cuda's F32 -> BF16 copy rounds it (__float2bfloat16), [n][e] __nv_bfloat16, written
    // beside mixed; with skip_f32 nonzero mixed itself is not written (nothing reads it).
    void *        mixedb;
    int32_t       skip_f32;
    // BF16 up only (#1183, `legion hc-up-mix-bench`): 0 the default kernel for the shape, 1
    // up_mix_bf16, 2 up_mix_bf16_reg at any token count (2 + 100 R: runs of R tiles a CTA).
    // Plus 1000 (#1176 r43, LEGION_DEBUG_HC_UP_MIX_L1=0): up_mix_bf16_reg copies lo through L2
    // only (cp.async.cg) instead of through L1 (compute capability 12.x; L2 only elsewhere);
    // plus 2000 (#1213 r30, LEGION_DEBUG_HC_UP_MIX_L1=1): through L1 on any GPU. The same bits.
    int32_t       kernel;
    // BF16 up with F32 streams only (#1183, lazy streams, src/model/core/node_fuse/fold.rs):
    // null, or res holds the streams before the attention block's combine, which is made
    // first per value as the norm (fused.cu, hc_post_norm_v70_kernel) made it: res' = pre_out *
    // w + res, w = 2 sigmoid(pre_inj / hc) per stream, the same expressions, so the same bits.
    // pre_out F32 [n][e] (token t at pre_out + t * pre_out_ld), pre_inj F32 [n][hc] (token t
    // at pre_inj + t * pre_inj_ld).
    const float * pre_out;
    int64_t       pre_out_ld;
    const float * pre_inj;
    int64_t       pre_inj_ld;
    // BF16 up, up_mix_bf16_reg only (#1183): its options, the REG_* bits below (the same bits
    // with any of them): REG_PD2 streams prefetched two tiles ahead instead of one, REG_XS the
    // mix's operands staged in shared memory during the matmul, REG_LD lo's B fragments by
    // ldmatrix.x4, REG_CROSS the prefetch going on into the next run's tiles.
    int32_t       reg_opts;
};

// Launches the kernels on `stream`; returns a cudaError_t (cudaErrorInvalidValue for shapes the
// kernel does not take, cudaErrorNoKernelImageForDevice without sm_80+ code for the device).
int legion_hc_up_mix_launch(const legion_hc_up_mix * p, void * stream);

// Only lo_bf16: lo (F32 [n][rank]) rounded to BF16 into lob, for a BF16 up_mix node whose
// lob_ready is set.
int legion_hc_up_lob_launch(const legion_hc_up_mix * p, void * stream);

// The BF16 up-mix kernel the last launch ran, as p->kernel numbers it (1 up_mix_bf16, 2
// up_mix_bf16_reg), for `legion hc-up-mix-bench`.
int legion_hc_up_mix_last_kernel(void);

// The up_mix_bf16_reg options (reg_opts bits) the last launch ran with (REG_XS dropped where the
// operands are not 16-byte aligned or two CTAs an SM do not fit with it; 0 after an up_mix_bf16
// launch), for `legion hc-up-mix-bench`.
int legion_hc_up_mix_last_opts(void);

}  // extern "C"

namespace {

constexpr int HC     = 4;    // streams
constexpr int ROWS   = 16;   // mixed columns per CTA: one m16 tile per stream
constexpr int WARPS  = 4;
constexpr int NT     = 4;    // n8 token tiles per warp tile: 32 tokens
constexpr int CHUNK  = 128;  // tokens per CTA: a warp tile per warp
constexpr int PAD    = 16;   // bytes after each staged up row
constexpr int MAX_KB = 16;   // rank up to 512
constexpr int MAX_RANK_BF16 = 368;  // BF16 up rows staged in 48 KiB of shared memory

__global__ void quantize_lo(const legion_hc_up_mix p) {
    const int     nkb  = p.rank / 32;
    const int64_t w    = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // t * nkb + kb
    const int     lane = threadIdx.x % 32;
    if (w >= (int64_t) p.n * nkb) {
        return;
    }
    const int64_t t = w / nkb;
    const int     kb = (int) (w % nkb);
    const float   x  = p.lo[w * 32 + lane];
    // fmaxf is exact, so the butterfly gives ggml's amax.
    float amax = fabsf(x);
#pragma unroll
    for (int m = 16; m >= 1; m /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    const float       d_inv = 127.0f / amax;
    const signed char qv    = roundf(x * d_inv);
    const int64_t     at    = (int64_t) kb * p.n + t;
    p.lq[at * 32 + lane]    = qv;
    if (lane == 0) {
        p.ld[at] = 1.0f / d_inv;
    }
}

#include "sm80/hc_up_mix.cuh"
#include "sm80/hc_up_mix_bf16.cuh"

// Whether this binary has sm_80+ code for up_mix_mma on the current device.
bool mma_code() {
    static std::atomic<int8_t> state[GGML_CUDA_MAX_DEVICES];  // 0 not yet, 1 yes, 2 no
    const int dev = legion_device::current();
    if (dev < 0) {
        return false;
    }
    int8_t st = state[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t before = cudaPeekAtLastError();
        const bool code = cudaFuncGetAttributes(&fa, up_mix_mma<false>) == cudaSuccess && fa.binaryVersion >= 80 &&
                          fa.ptxVersion >= 80;
        if (!code) {
            legion_device::clear_own_error(before);
        }
        st = code ? 1 : 2;
        state[dev].store(st, std::memory_order_relaxed);
    }
    return st == 1;
}

// up_mix_bf16_reg's form, tuned on a GB10 (#1183): rank 320 (20 K steps), 2 column groups (32
// columns, 8 warps) and 16 tokens a tile, 2 CTAs an SM, the streams prefetched a tile ahead.
// A CTA takes a short run of tiles, 64 tokens of F32 streams or 128 of BF16 ones: long runs
// (each CTA's up rows loaded once) and single tiles were both slower. Below REG_MIN_N tokens
// up_mix_bf16 is faster (the up rows are most of the bytes) and the default keeps it.
constexpr int REG_KS     = 20;
constexpr int REG_KS2    = 16;  // rank 256 (Qwen4-35B-A3B, #1375), the same form
constexpr int REG_CG     = 2;
constexpr int REG_TT     = 16;
constexpr int REG_MINB   = 2;
constexpr int REG_PD     = 1;
constexpr int REG_RUN    = 4;  // tiles a CTA, F32 streams
constexpr int REG_RUN_16 = 8;  // tiles a CTA, BF16 streams
constexpr int REG_MIN_N  = 512;

// up_mix_bf16_reg's options (legion_hc_up_mix::reg_opts, #1183; the same bits with any).
constexpr int REG_PD2   = 1;  // the streams prefetched into L2 two tiles ahead (REG_PD: one)
constexpr int REG_XS    = 2;  // the mix's operands staged in shared memory while the matmul runs
constexpr int REG_LD    = 4;  // lo's B fragments by ldmatrix.x4
constexpr int REG_CROSS = 8;  // the prefetch goes on into the next run's first tiles
constexpr int REG_ALL   = REG_PD2 | REG_XS | REG_LD | REG_CROSS;

// The kernel the last BF16 launch ran (legion_hc_up_mix_last_kernel) and its options
// (legion_hc_up_mix_last_opts).
std::atomic<int> last_kernel{ 0 };
std::atomic<int> last_opts{ 0 };

// XS's forms (34.5-41 KB of shared memory a CTA) fit two CTAs an SM only in a carveout above
// 64 KB (a GB10's next is 100 KB): ask for all of the SM's shared memory as shared memory, then
// whether two CTAs fit (once per device, `state` as smem_opt_in's). False: launch without XS.
template <typename Kernel> bool xs_pair(std::atomic<int8_t> * state, Kernel kernel, int threads, int smem) {
    const int dev = legion_device::current();
    if (dev < 0) {
        return false;
    }
    int8_t st = state[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        const cudaError_t before = cudaPeekAtLastError();
        int               per_sm = 0;
        const bool        two =
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) ==
                cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem) == cudaSuccess &&
            per_sm >= REG_MINB;
        if (!two) {
            legion_device::clear_own_error(before);
        }
        st = two ? 1 : -1;
        state[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
}

// One up_mix_bf16_reg launch of the form L1 / XS / LD: e / 32 column blocks times runs of `run`
// tiles. False (nothing launched) when the kernel cannot have its shared memory.
template <int KS, bool RB, bool S16, bool PRE, bool L1, bool XS, bool LD>
bool launch_reg_form(const legion_hc_up_mix & p, cudaStream_t s, int run, int opts) {
    constexpr int THREADS = REG_CG * HC * 32;
    constexpr int COLS    = REG_CG * ROWS;
    constexpr int SMEM    = up_mix_bf16_reg_smem<KS, REG_CG, REG_TT, RB, S16, PRE, XS>();
    const auto    kernel  = up_mix_bf16_reg<KS, REG_CG, REG_TT, REG_MINB, RB, S16, PRE, L1, XS, LD>;
    static std::atomic<int8_t> opt[GGML_CUDA_MAX_DEVICES];
    if (!legion_device::smem_opt_in(opt, kernel, SMEM)) {
        return false;
    }
    if constexpr (XS) {
        static std::atomic<int8_t> pair[GGML_CUDA_MAX_DEVICES];
        if (!xs_pair(pair, kernel, THREADS, SMEM)) {
            return false;
        }
    }
    const int  chunk = run * REG_TT;
    const dim3 grid((unsigned) (p.e / COLS), (unsigned) ((p.n + chunk - 1) / chunk));
    kernel<<<grid, THREADS, SMEM, s>>>(p, chunk, (opts & REG_PD2) != 0 ? 2 : REG_PD, (opts & REG_CROSS) != 0);
    last_opts.store(opts, std::memory_order_relaxed);
    return true;
}

template <int KS, bool RB, bool S16, bool PRE, bool L1>
bool launch_reg_l1(const legion_hc_up_mix & p, cudaStream_t s, int run, int opts) {
    switch (opts & (REG_XS | REG_LD)) {
        // XS where two CTAs an SM fit with it (xs_pair), else the same form without it.
        case REG_XS | REG_LD:
            return launch_reg_form<KS, RB, S16, PRE, L1, true, true>(p, s, run, opts) ||
                   launch_reg_form<KS, RB, S16, PRE, L1, false, true>(p, s, run, opts & ~REG_XS);
        case REG_XS:
            return launch_reg_form<KS, RB, S16, PRE, L1, true, false>(p, s, run, opts) ||
                   launch_reg_form<KS, RB, S16, PRE, L1, false, false>(p, s, run, opts & ~REG_XS);
        case REG_LD:
            return launch_reg_form<KS, RB, S16, PRE, L1, false, true>(p, s, run, opts);
        default:
            return launch_reg_form<KS, RB, S16, PRE, L1, false, false>(p, s, run, opts);
    }
}

// Whether XS's 16-byte copies of the streams (and PRE's attention block outputs) are aligned.
bool xs_aligned(const legion_hc_up_mix & p) {
    const void * xs = p.res != nullptr ? (const void *) p.res : (const void *) p.xn;
    return (uintptr_t) xs % 16 == 0 &&
           (p.pre_out == nullptr || ((uintptr_t) p.pre_out % 16 == 0 && p.pre_out_ld % 4 == 0));
}

// One up_mix_bf16_reg launch with p.reg_opts. False (nothing launched) when the kernel cannot
// have its shared memory.
template <int KS, bool RB, bool S16, bool PRE = false>
bool launch_reg(const legion_hc_up_mix & p, cudaStream_t s, int run) {
    // lo's copies through L1 on compute capability 12.x (#1176 r43: measured on the GB10 only)
    // unless p.kernel says L2 only (1000 to 1999), or on any GPU where it says L1 (2000 and up).
    const bool ca =
        p.kernel >= 2000 ||
        (p.kernel < 1000 && legion_device::sm12x_device(up_mix_bf16_reg<KS, REG_CG, REG_TT, REG_MINB, RB, S16, PRE>));
    int opts = p.reg_opts & REG_ALL;
    if ((opts & REG_XS) != 0 && !xs_aligned(p)) {
        opts &= ~REG_XS;
    }
    return ca ? launch_reg_l1<KS, RB, S16, PRE, true>(p, s, run, opts) :
                launch_reg_l1<KS, RB, S16, PRE, false>(p, s, run, opts);
}

// The BF16 up-mix by p.kernel (see legion_hc_up_mix): up_mix_bf16_reg where the default or
// kernel 2 takes it; false when up_mix_bf16 should run. Kernel 2 + 100 R: runs of R tiles
// (`legion hc-up-mix-bench`). Ranks REG_KS * 16 (320, Qwen3.8-Flash-Next) and REG_KS2 * 16
// (256, Qwen4-35B-A3B, #1375).
template <int KS> bool launch_bf16_reg_ks(const legion_hc_up_mix & p, cudaStream_t s, int r) {
    const bool rb = p.res != nullptr, s16 = rb && p.res_bf16 != 0;
    return s16                  ? launch_reg<KS, true, true>(p, s, r) :
           p.pre_out != nullptr ? launch_reg<KS, true, false, true>(p, s, r) :
           rb                   ? launch_reg<KS, true, false>(p, s, r) :
                                  launch_reg<KS, false, false>(p, s, r);
}

bool launch_bf16_reg(const legion_hc_up_mix & p, cudaStream_t s) {
    const int k = p.kernel % 1000;  // 1000 / 2000 and up: the same kernel, lo through L2 / L1
    const bool ranked = p.rank == REG_KS * 16 || p.rank == REG_KS2 * 16;
    if (k == 1 || !ranked || p.e % (REG_CG * ROWS) != 0 || (k == 0 && p.n < REG_MIN_N)) {
        return false;
    }
    const bool s16 = p.res != nullptr && p.res_bf16 != 0;
    const int  r   = k / 100 > 0 ? k / 100 : s16 ? REG_RUN_16 : REG_RUN;
    const bool ok  = p.rank == REG_KS * 16 ? launch_bf16_reg_ks<REG_KS>(p, s, r) : launch_bf16_reg_ks<REG_KS2>(p, s, r);
    if (ok) {
        last_kernel.store((k % 100 == 2 ? k : 2) + p.kernel / 1000 * 1000, std::memory_order_relaxed);
    }
    return ok;
}

}  // namespace

extern "C" int legion_hc_up_mix_launch(const legion_hc_up_mix * p, void * stream) {
    auto s = (cudaStream_t) stream;
    if (p->up_bf16 != 0) {
        const bool aligned = (uintptr_t) p->up % 16 == 0 && p->up_nb1 % 16 == 0 && (uintptr_t) p->lob % 16 == 0;
        if (p->hc != HC || p->rank % 16 != 0 || p->rank < 16 || p->rank > MAX_RANK_BF16 || p->e % ROWS != 0 ||
            p->n < 1 || (p->res == nullptr && p->res_bf16 != 0) || !aligned ||
            (p->pre_out != nullptr && (p->res == nullptr || p->res_bf16 != 0 || p->pre_inj == nullptr))) {
            return cudaErrorInvalidValue;
        }
        if (!mma_code()) {
            return cudaErrorNoKernelImageForDevice;
        }
        if (p->lob_ready == 0) {
            const int64_t pairs = (int64_t) p->n * p->rank / 2;
            lo_bf16<<<(unsigned) ((pairs + 255) / 256), 256, 0, s>>>(*p);
        }
        if (launch_bf16_reg(*p, s)) {
            return (int) cudaGetLastError();
        }
        const int  smem = HC * ROWS * (p->rank / 2 + PAD / 4) * (int) sizeof(uint32_t);
        const dim3 grid(p->e / ROWS, (p->n + CHUNK - 1) / CHUNK);
        if (p->res != nullptr && p->res_bf16 != 0) {
            up_mix_bf16<true, true><<<grid, WARPS * 32, smem, s>>>(*p);
        } else if (p->pre_out != nullptr) {
            up_mix_bf16<true, false, true><<<grid, WARPS * 32, smem, s>>>(*p);
        } else if (p->res != nullptr) {
            up_mix_bf16<true><<<grid, WARPS * 32, smem, s>>>(*p);
        } else {
            up_mix_bf16<false><<<grid, WARPS * 32, smem, s>>>(*p);
        }
        last_kernel.store(1, std::memory_order_relaxed);
        last_opts.store(0, std::memory_order_relaxed);
        return (int) cudaGetLastError();
    }
    // (The BF16 copy of mixed and the lazy streams are the BF16 kernels' only.)
    if (p->mixedb != nullptr || p->skip_f32 != 0 || p->pre_out != nullptr) {
        return cudaErrorInvalidValue;
    }
    if (p->hc != HC || p->rank % 32 != 0 || p->rank < 32 || p->rank > 32 * MAX_KB || p->e % ROWS != 0 || p->n < 1) {
        return cudaErrorInvalidValue;
    }
    if (!mma_code()) {
        return cudaErrorNoKernelImageForDevice;
    }
    const int     nkb    = p->rank / 32;
    const int64_t groups = (int64_t) p->n * nkb;
    quantize_lo<<<(unsigned) ((groups + 7) / 8), 8 * 32, 0, s>>>(*p);
    const int smem = HC * ROWS * (p->rank + PAD) + HC * ROWS * nkb * (int) sizeof(float);
    const dim3 grid(p->e / ROWS, (p->n + CHUNK - 1) / CHUNK);
    if (p->res != nullptr && p->res_bf16 != 0) {
        up_mix_mma<true, true><<<grid, WARPS * 32, smem, s>>>(*p);
    } else if (p->res != nullptr) {
        up_mix_mma<true><<<grid, WARPS * 32, smem, s>>>(*p);
    } else {
        up_mix_mma<false><<<grid, WARPS * 32, smem, s>>>(*p);
    }
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_up_lob_launch(const legion_hc_up_mix * p, void * stream) {
    if (p->rank % 16 != 0 || p->rank < 16 || p->n < 1 || (uintptr_t) p->lob % 16 != 0) {
        return cudaErrorInvalidValue;
    }
    const int64_t pairs = (int64_t) p->n * p->rank / 2;
    lo_bf16<<<(unsigned) ((pairs + 255) / 256), 256, 0, (cudaStream_t) stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_hc_up_mix_last_kernel(void) {
    return last_kernel.load(std::memory_order_relaxed);
}

extern "C" int legion_hc_up_mix_last_opts(void) {
    return last_opts.load(std::memory_order_relaxed);
}
