// input_pack: a step's small inputs, written by the host into pinned memory, copied into their
// graph tensors by one kernel instead of one cudaMemcpyAsync each (src/ggml/pinned_io/pack.rs,
// #814). The kernel reads the pinned memory over the host link (the device address of a
// cudaMallocHost buffer). Each thread block copies one piece of at most PACK_CHUNK bytes, each
// thread 16 bytes of it; the bytes are the same as the copies'. Kernel only: Rust launches it with
// cudaLaunchKernel through `legion_input_pack_kernel`.

#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int PACK_THREADS = 256;
// Bytes a piece holds at most (pack::CHUNK): 16 per thread.
constexpr uint32_t PACK_CHUNK = PACK_THREADS * 16;
// Pieces one launch takes (pack::MAX_PIECES): the arguments stay under 4 KB.
constexpr int PACK_MAX = 200;

// pack::Piece: `len` bytes from offset `src` of the pinned buffer into device address `dst`.
struct Piece {
    uint8_t * dst;
    uint32_t src;
    uint32_t len;
};

// pack::Args.
struct Args {
    const uint8_t * base;
    Piece pieces[PACK_MAX];
};

static_assert(PACK_CHUNK == 4096, "pack::CHUNK");
static_assert(sizeof(Piece) == 16, "pack::Piece");
static_assert(sizeof(Args) == 8 + 16 * PACK_MAX, "pack::Args");

__global__ void __launch_bounds__(PACK_THREADS) input_pack_kernel(const Args a) {
    const Piece p = a.pieces[blockIdx.x];
    const uint32_t at = threadIdx.x * 16u;
    if (at >= p.len) {
        return;
    }
    const uint8_t * s = a.base + p.src + at;
    uint8_t * d = p.dst + at;
    if (at + 16u <= p.len && (((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
        *(uint4 *) d = *(const uint4 *) s;
        return;
    }
    const uint32_t n = min(16u, p.len - at);
    for (uint32_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

// qsa_pool_tables: a sparse-attention group's listed-pool tables from the sequences' block tables
// in the pinned buffer (src/ggml/pinned_io/pools.rs, #1247). One thread a listed pool j: in
// sequence s's range, pool b = j - first: cells[j] = the cell of position b * kpool + kpool - 1,
// idxs[j * kpool + k] = b * kpool + k, bias[j] = (float) b * 1e-30f; past every sequence's pools
// the padding (pad, sentinel, 0). The same integer math as the host's `pools::host`, and the bias
// one multiply rounded to nearest as the host's, so the same bytes.
constexpr int POOL_THREADS = 256;
// pools::MAX_SEQS.
constexpr int POOL_MAX_SEQS = 256;

// pools::SeqDesc.
struct SeqDesc {
    uint32_t first;
    uint32_t count;
    uint32_t blocks;  // pinned offset of the block table (u32 entries)
    uint32_t pad_;
};

// pools::Gen, after the pinned base (cuda::Args).
struct PoolArgs {
    const uint8_t * base;
    int32_t * cells;
    int32_t * idxs;
    float * bias;
    uint32_t seqs;  // pinned offset of n_seqs SeqDescs
    uint32_t n_seqs;
    uint32_t n_pool;
    uint32_t kpool;
    uint32_t block;
    int32_t sentinel;
    int32_t pad;
    uint32_t pad_;
};

static_assert(sizeof(SeqDesc) == 16, "pools::SeqDesc");
static_assert(sizeof(PoolArgs) == 64, "pools::cuda::Args");

__global__ void __launch_bounds__(POOL_THREADS) qsa_pool_tables_kernel(const PoolArgs a) {
    __shared__ SeqDesc sd[POOL_MAX_SEQS];
    const SeqDesc * gd = (const SeqDesc *) (a.base + a.seqs);
    for (uint32_t i = threadIdx.x; i < a.n_seqs; i += blockDim.x) {
        sd[i] = gd[i];
    }
    __syncthreads();
    const uint32_t j = blockIdx.x * POOL_THREADS + threadIdx.x;
    if (j >= a.n_pool) {
        return;
    }
    int32_t cell = a.pad;
    float bias = 0.0f;
    bool real = false;
    uint64_t first_pos = 0;
    for (uint32_t s = 0; s < a.n_seqs; ++s) {
        const SeqDesc d = sd[s];
        if (j >= d.first && j - d.first < d.count) {
            const uint64_t b = j - d.first;
            const uint64_t last = b * a.kpool + a.kpool - 1;
            const uint32_t * blocks = (const uint32_t *) (a.base + d.blocks);
            cell = (int32_t) ((uint64_t) blocks[last / a.block] * a.block + last % a.block);
            bias = __fmul_rn((float) (uint32_t) b, 1e-30f);
            first_pos = b * a.kpool;
            real = true;
            break;
        }
    }
    a.cells[j] = cell;
    a.bias[j] = bias;
    int32_t * idx = a.idxs + (uint64_t) j * a.kpool;
    for (uint32_t k = 0; k < a.kpool; ++k) {
        idx[k] = real ? (int32_t) (first_pos + k) : a.sentinel;
    }
}

}  // namespace

// The kernel as the CUDA runtime knows it (its host stub), for Rust's cudaLaunchKernel. It sits in
// an anonymous namespace: with relocatable device code the device link left extern "C" kernels out
// of the linked image (as deepseek41.cu's table).
extern "C" const void * const legion_input_pack_kernel = reinterpret_cast<const void *>(&input_pack_kernel);
extern "C" const void * const legion_qsa_pool_tables_kernel = reinterpret_cast<const void *>(&qsa_pool_tables_kernel);
