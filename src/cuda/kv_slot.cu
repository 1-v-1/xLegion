// src/cuda/kv_slot.cu - the VRAM hot-slot region's resolve, copy and cells map
// (docs/kv-slot-cache.md §4.4-4.5; Strata's src/kernels/cuda/kv_stream.cu, ported).
//
// The map's block<->slot arrays are +1-biased (0 = none, else the value + 1), so the pools'
// zero-initialisation at allocation is already the empty state and no init kernel runs:
// Strata's -1 emptiness becomes 0 here, and a claimed-but-unplaced block goes back to 0.
//
// resolve_kernel: one block of 1,024 threads (Strata's RT): this call's epoch stamps the
// resident blocks the selections name and sets their clock bit; a missing block is claimed
// once (0 -> CLAIMED) into a miss list; a CLOCK (second-chance) sweep from the hand picks one
// victim per miss — never a slot this call uses, a referenced one loses its bit as the hand
// passes it — and the table is re-pointed. copy_kernel then reads the missed blocks from the
// authoritative pools (VRAM or the host tier, through the same pointers) into their slots.
//
// Capturable: every address is a pool tensor's, fixed for the pool's life; the epoch and the
// clock hand live in the map's ctl array, updated in place.
//
// Layouts (ggml order, dim 0 fastest):
// - sel:   I32 [1 + cap, tokens]: each token's count, then its positions ascending, -1 ends
// - table: I32 [table_width, n_seqs]: each sequence's block ids in order
// - map:   I32 [1, 2 × n_blocks + 6 × n_slots + 16] (MapLayout's offsets; the block<->slot
//          pair is +1-biased, and the per-block `blk_dirty` array follows `slot_of_block`)
// - K, V:  the pools' and the slots' tensors, [row, cells], bytes per cell from nb[1];
//          a block is 64 cells, so a block's bytes are 64 × nb[1] — always a multiple of 16

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

extern "C" {

// The resolve kernel's refusal: distinct from cudaErrorInvalidValue (which is also 1), so
// the Rust side can tell "the pool is below the floor" from "the launch itself failed".
#define LEGION_KV_SLOT_TOO_FEW_SLOTS 100

constexpr int BLK = 64;   // positions per KV block
constexpr int SHIFT = 6;  // BLK is a power of two: the block division is a shift
constexpr int RT = 1024;  // the resolve block (Strata's)

struct legion_qsa_slot_resolve {
    // The residency map's arrays (all in `slot_map-{il}`, fixed addresses).
    int32_t *ctl;           // [0] epoch [1] hand [2] misses [3] overflow; u64 misses/lookups/
                            // calls/stale/evicted at [4]/[6]/[8]/[10]/[12]
    int32_t *slot_of_block; // [n_blocks]  block -> slot + 1, 0 not resident, CLAIMED mid-resolve
    int32_t *slot_block;    // [n_slots]   slot -> block + 1, 0 free
    int32_t *slot_stamp;    // [n_slots]   the resolve epoch that last used the slot
    int32_t *slot_ref;      // [n_slots]   the clock's reference bit
    int32_t *slot_gen;      // [n_slots]   the load generation (docs §4.7-3)
    int32_t *miss_block;    // [n_slots]
    int32_t *miss_slot;     // [n_slots]
    int32_t n_blocks;
    int32_t n_slots;
    // The step's selections and block tables.
    const int32_t *sel;
    int32_t sel_row;  // the selection tensor's row length, in elements
    const int32_t *table;
    int32_t table_width;
    int32_t n_tok;  // tokens per sequence (row tt belongs to sequence tt / n_tok)
    int32_t tokens; // n_tok × n_seqs
    int32_t k_only; // the layer keeps K only: copy no V run
    int32_t clear;  // the bypass just stood down: unclaim every block first
    // The authoritative pools and the slots (bytes per cell from the tensors' nb[1]).
    const char *k;
    int64_t k_nb1;
    const char *v;
    int64_t v_nb1;
    char *ks;
    char *vs;  // == ks when k_only
    int64_t ks_nb1;
    int64_t vs_nb1;
};

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over
// the block. (Strata's, verbatim.)
__device__ int slot_block_scan(int v, int *warp_sums, int &total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o)
            x += y;
    }
    if (lane == 31)
        warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o)
                t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// One selected block: stamp and reference a resident hit (skipping the rewrite when this
// call's stamp is already in place — a block named by two queries' selections), claim a
// missing one exactly once into the miss list.
__device__ __forceinline__ void probe_block(
    const legion_qsa_slot_resolve &p, const int32_t *tab, int b, int epoch, int claimed, int &s_nmiss) {
    const int sl_raw = p.slot_of_block[b];
    if (sl_raw >= 1 && sl_raw <= p.n_slots) {
        const int sl = sl_raw - 1;
        if (p.slot_block[sl] == b + 1) {
            if (p.slot_stamp[sl] != epoch) {
                p.slot_stamp[sl] = epoch;
                p.slot_ref[sl] = 1;
            }
        } else if (atomicCAS(&p.slot_of_block[b], sl_raw, 0) == sl_raw) {
            // Stale (docs §4.7-3): the slot holds cells of an earlier life under this block
            // number, or another block's number is in it. Give the slot back and take the
            // block as a miss — the copy refills every cell. The CAS on the read value keeps
            // two threads of one call (a verify step's rows sharing a block) from claiming
            // it twice.
            p.slot_block[sl] = 0;
            if (atomicCAS(&p.slot_of_block[b], 0, claimed) == 0) {
                p.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    } else if (sl_raw == 0 && atomicCAS(&p.slot_of_block[b], 0, claimed) == 0) {
        p.miss_block[atomicAdd(&s_nmiss, 1)] = b;
    }
}

__device__ __forceinline__ void resolve_body(legion_qsa_slot_resolve p) {
    __shared__ int s_nmiss, s_cut, s_evicted;
    __shared__ int warp_sums[32];
    if (p.clear) {
        // The bypass just stood down (docs §4.6): the slots hold pre-bypass copies nobody
        // refreshed — unclaim every block and free every slot before this step resolves.
        // Freeing a slot clears its whole per-slot bookkeeping, so no slot keeps a
        // pre-bypass epoch or reference bit.
        for (int i = threadIdx.x; i < p.n_blocks; i += blockDim.x) p.slot_of_block[i] = 0;
        for (int i = threadIdx.x; i < p.n_slots; i += blockDim.x) {
            p.slot_block[i] = 0;
            p.slot_stamp[i] = 0;
            p.slot_ref[i] = 0;
        }
        __syncthreads();
    }
    const int epoch = p.ctl[0] + 1;
    const int claimed = p.n_slots + 1;
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_evicted = 0;
    }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once.
    // The positions load 128 bits at a time with per-row alignment peeling (Strata's
    // resolve_body_fast): one load per four positions, the head and tail scalar, the dedup
    // chain carried across vectors by `prev_b`. A negative position is a pad: it never looks
    // up and arms the chain with a sentinel, exactly as the scalar form's `continue` did.
    int lookups = 0;
    for (int tt = 0; tt < p.tokens; ++tt) {
        const int32_t *row = p.sel + (int64_t) tt * p.sel_row;
        const int count = row[0];
        const int32_t *tab = p.table + (int64_t) (tt / p.n_tok) * p.table_width;
        const int32_t *qi = row + 1;
        const int head = (int) ((-(reinterpret_cast<uintptr_t>(qi) >> 2)) & 3u);
        const int stride4 = (count + 3) >> 2;
        int prev_b = -1;
        // The head peel is fewer than four elements: one thread walks it in order, so the
        // chain enters the body vectors intact (the body recomputes its chain head from
        // memory either way).
        if (threadIdx.x == 0) {
            // No std::min in device code: nvcc rejects constexpr host functions there
            // without --expt-relaxed-constexpr, and a ternary is the same three tokens.
            const int lim = head < count ? head : count;
            for (int i = 0; i < lim; ++i) {
                const int raw = qi[i];
                if (raw < 0) {
                    prev_b = -2;
                    continue;
                }
                const int b = raw >> SHIFT;
                if (b != prev_b) {
                    ++lookups;
                    probe_block(p, tab, b, epoch, claimed, s_nmiss);
                }
                prev_b = b;
            }
        }
        for (int j = threadIdx.x; j < stride4; j += RT) {
            const int base = head + (j << 2);
            if (base + 3 < count) {
                const int4 v = *reinterpret_cast<const int4 *>(qi + base);
                const int raw[4] = {v.x, v.y, v.z, v.w};
                int pb = (base > 0) ? (qi[base - 1] >> SHIFT) : -1;
                for (int k = 0; k < 4; ++k) {
                    if (raw[k] < 0) {
                        pb = -2;
                        continue;
                    }
                    const int b = raw[k] >> SHIFT;
                    if (b != pb) {
                        ++lookups;
                        probe_block(p, tab, b, epoch, claimed, s_nmiss);
                    }
                    pb = b;
                }
                prev_b = pb;
            } else {
                int pb = (base > 0) ? (qi[base - 1] >> SHIFT) : -1;
                for (int i = base; i < count; ++i) {
                    const int raw = qi[i];
                    if (raw < 0) {
                        pb = -2;
                        continue;
                    }
                    const int b = raw >> SHIFT;
                    if (b != pb) {
                        ++lookups;
                        probe_block(p, tab, b, epoch, claimed, s_nmiss);
                    }
                    pb = b;
                }
                prev_b = pb;
            }
        }
    }
    // The lookups sum goes through warp reductions, no shared atomic (Strata's fast path):
    // every thread's count is exact, and the total is the same number either way.
    for (int o = 16; o > 0; o >>= 1)
        lookups += __shfl_down_sync(0xffffffffu, lookups, o);
    if ((threadIdx.x & 31) == 0)
        warp_sums[threadIdx.x >> 5] = lookups;
    __syncthreads();
    int total_lookups = 0;
    if (threadIdx.x < 32) {
        int v = warp_sums[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
        total_lookups = v;
    }
    // block_scan reuses warp_sums below: fence the read above before it is overwritten.
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp ==
    // epoch) is never taken; a referenced one loses its bit as the hand passes it and is taken
    // on the next pass. (Strata's, verbatim, on the +1-biased arrays.)
    const int need = s_nmiss, n = (int) p.n_slots;
    int hand = p.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = p.slot_stamp[j] == epoch;
        const bool cand = !mine && (p.slot_block[j] == 0 || p.slot_ref[j] == 0);
        int total = 0;
        const int rank = slot_block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0)
            s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1)
            s_cut = threadIdx.x + 1;  // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            p.miss_slot[got + rank] = j;
            p.slot_stamp[j] = epoch;  // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            p.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = p.miss_block[k];
        if (k >= placed) {
            p.slot_of_block[b] = 0;  // overflow: the claim goes back, the readers fall through
            continue;
        }
        const int sl = p.miss_slot[k];
        const int old = p.slot_block[sl];
        if (old > 0) {
            p.slot_of_block[old - 1] = 0;
            atomicAdd(&s_evicted, 1);
        }
        p.slot_block[sl] = b + 1;
        p.slot_stamp[sl] = epoch;
        p.slot_ref[sl] = 1;
        p.slot_gen[sl] += 1;
        p.slot_of_block[b] = sl + 1;
    }
    if (threadIdx.x == 0) {
        p.ctl[0] = epoch;
        p.ctl[1] = hand;
        p.ctl[2] = placed;
        if (placed < need)
            p.ctl[3] = 1;
        unsigned long long *c = reinterpret_cast<unsigned long long *>(p.ctl + 4);
        c[0] += (unsigned long long) placed;   // misses (loads)
        c[1] += (unsigned long long) total_lookups;
        c[2] += 1ull;                          // calls
        c[4] += (unsigned long long) s_evicted; // the slots the loads took over
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(legion_qsa_slot_resolve p) {
    resolve_body(p);
}

// One block per missed block (grid-stride): copy the block's K and V runs from the
// authoritative pools into the slot. A block is 64 cells, so each run's length is a multiple
// of 16 and both ends are 16 B aligned (the tensors' bases are): uint4 throughout.
// Strata's FAST path (docs §10 item 4), in the shapes that apply to a fixed two-run copy:
// both runs' loads are in flight before the first store (one wave), and the loads and the
// stores are cache-streaming — the pools' bytes are read once per load, and a GiB of slot
// rows outlive the L2 anyway. Strata's two other entries are already ours: the run count is
// compile-time (two unrolled runs, no runtime-indexed array to spill), and BLK is a
// constexpr, so the block division compiles to shifts.
__device__ __forceinline__ void copy_body(
    const legion_qsa_slot_resolve &p, unsigned x, unsigned gx) {
    const int need = p.ctl[2];
    const int64_t kbytes = (int64_t) BLK * p.k_nb1;
    const int64_t vbytes = (int64_t) BLK * p.v_nb1;
    const int nk = (int) (kbytes / 16);
    const int nv = p.k_only ? 0 : (int) (vbytes / 16);
    // Strata's two-path copy (kv_stream.cu copy_flat_body): when both runs fit one wave the
    // whole block's loads go into registers before the first store — every link round-trip of
    // a missed block in flight at once; otherwise the paired unrolled loop below.
    const bool one_wave = nk <= (int) blockDim.x && nv <= (int) blockDim.x;
    for (int k = x; k < need; k += gx) {
        const int64_t b = p.miss_block[k], sl = p.miss_slot[k];
        const uint4 *ks = reinterpret_cast<const uint4 *>(p.k + b * kbytes);
        uint4 *kd = reinterpret_cast<uint4 *>(p.ks + sl * kbytes);
        const uint4 *vs = reinterpret_cast<const uint4 *>(p.v + b * vbytes);
        uint4 *vd = reinterpret_cast<uint4 *>(p.vs + sl * vbytes);
        if (one_wave) {
            const uint4 ka = threadIdx.x < (unsigned) nk ? __ldcs(ks + threadIdx.x) : make_uint4(0, 0, 0, 0);
            const uint4 va = threadIdx.x < (unsigned) nv ? __ldcs(vs + threadIdx.x) : make_uint4(0, 0, 0, 0);
            if (threadIdx.x < (unsigned) nk)
                __stcs(kd + threadIdx.x, ka);
            if (threadIdx.x < (unsigned) nv)
                __stcs(vd + threadIdx.x, va);
            continue;
        }
        for (int i = (int) threadIdx.x; i < nk; i += blockDim.x) {
            const uint4 ka = __ldcs(ks + i);
            const uint4 va = i < nv ? __ldcs(vs + i) : make_uint4(0, 0, 0, 0);
            __stcs(kd + i, ka);
            if (i < nv)
                __stcs(vd + i, va);
        }
    }
}

// The copy grid scales with the device's SM count (Strata's FAST path): 96 the floor, the
// historical grid on a small device, 256 the cap; a grouped copy splits it per group the
// way Strata does. Cached per calling thread: each stage has its own worker thread and its
// own device.
// The copy block follows the widest run, as Strata's launch_copy_fast does: 128 while a run
// is at most 128 uint4s, 256 above (k_len is bytes per block; / BLK gives bytes per cell, / 16
// gives the run's uint4 count — the same quantity here, since both runs share the row width).
static unsigned copy_block(int64_t k_len, int64_t v_len) {
    const int64_t n16 = std::max(k_len, v_len) / 16;
    return n16 <= 128 ? 128u : 256u;
}

static int copy_grid_x(unsigned ng) {
    static thread_local int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0)
            sms = 96;
    }
    if (ng <= 1)
        return std::min(std::max(sms, 96), 256);
    return std::min(std::max(64, sms / (int) ng), 128);
}

// The block is templated, not fixed: the launcher picks 128 or 256 by the widest run
// (Strata's copy_fast_kernel shape), and __launch_bounds__ must match the launched block
// or the launch is an invalid configuration — the box's "copy launch failed: invalid
// argument (grid 96 blk 256)" was exactly that mismatch.
// Templates carry C++ linkage; inside the file's extern "C" block they need their own
// escape hatch or nvcc rejects them ("this declaration may not have extern \"C\"
// linkage").
extern "C++" {
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) copy_kernel(legion_qsa_slot_resolve p) {
    copy_body(p, blockIdx.x, gridDim.x);
}
}  // extern "C++"

// The grouped resolve (docs §10 item 1, Strata's kv_stream_resolve_groups): one CTA per
// group, each group its own residency map and selection row; one grouped copy afterwards,
// the x-axis per group. The per-group tensors arrive through a pointer table (a ggml node
// caps at ten sources), filled from the host once per step.
struct legion_qsa_slot_resolve_groups {
    const int64_t *ptr; // [ng][7]: map, sk, sv, k, v, sel, table
    int ng;
    int n_blocks;
    int n_slots;
    int k_only_bits; // bit g: group g's layer keeps K only
    int clear;       // the bypass just stood down: every group unclaims first
    int sel_row;     // the selection row length, in elements (uniform)
    int table_width; // the block table's width (uniform)
    int n_seqs;      // sequences; n_tok = tokens / n_seqs
    int tokens;      // n_tok × n_seqs
    int k_len;       // bytes per block of K and of V (uniform: same types and dims)
};

__device__ __forceinline__ legion_qsa_slot_resolve group_struct(
    const legion_qsa_slot_resolve_groups &p, int g) {
    const int64_t *row = p.ptr + (int64_t) g * 7;
    int32_t *map = (int32_t *) row[0];
    const int nb = p.n_blocks, ns = p.n_slots;
    legion_qsa_slot_resolve q{};
    q.ctl = map + 2 * nb + 4 * ns;
    q.slot_of_block = map;
    q.slot_block = map + 2 * nb;
    q.slot_stamp = map + 2 * nb + ns;
    q.slot_ref = map + 2 * nb + 2 * ns;
    q.slot_gen = map + 2 * nb + 3 * ns;
    q.miss_block = q.ctl + 16;
    q.miss_slot = q.ctl + 16 + ns;
    q.n_blocks = nb;
    q.n_slots = ns;
    q.sel = (const int32_t *) row[5];
    q.sel_row = p.sel_row;
    q.table = (const int32_t *) row[6];
    q.table_width = p.table_width;
    q.n_tok = p.tokens / (p.n_seqs > 0 ? p.n_seqs : 1);
    q.tokens = p.tokens;
    q.k_only = (p.k_only_bits >> g) & 1;
    q.clear = p.clear;
    q.k = (const char *) row[3];
    q.k_nb1 = p.k_len / BLK;
    q.v = (const char *) row[4];
    q.v_nb1 = p.k_len / BLK;
    q.ks = (char *) row[1];
    q.ks_nb1 = p.k_len / BLK;
    q.vs = (char *) row[2];
    q.vs_nb1 = p.k_len / BLK;
    return q;
}

__global__ void __launch_bounds__(RT) resolve_groups_kernel(legion_qsa_slot_resolve_groups p) {
    if (blockIdx.x >= (unsigned) p.ng)
        return;
    resolve_body(group_struct(p, (int) blockIdx.x));
}

extern "C++" {
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) copy_groups_kernel(legion_qsa_slot_resolve_groups p) {
    const int g = (int) blockIdx.y;
    if (g >= p.ng)
        return;
    copy_body(group_struct(p, g), blockIdx.x, gridDim.x);
}
}  // extern "C++"

int32_t legion_qsa_slot_resolve_groups_launch(const legion_qsa_slot_resolve_groups *p,
                                              cudaStream_t stream) {
    if (p->n_slots < RT || p->ng <= 0 || p->ng > 16) {
        std::fprintf(stderr,
                     "kv_slot: resolve groups refused: n_slots %d, ng %d (floor %d, max 16)\n",
                     p->n_slots, p->ng, RT);
        return LEGION_KV_SLOT_TOO_FEW_SLOTS;
    }
    resolve_groups_kernel<<<(unsigned) p->ng, RT, 0, stream>>>(*p);
    if (cudaGetLastError() != cudaSuccess)
        return cudaGetLastError();
    const unsigned blk = copy_block(p->k_len, p->k_len);
    if (blk <= 128) {
        copy_groups_kernel<128>
            <<<dim3((unsigned) copy_grid_x((unsigned) p->ng), (unsigned) p->ng), 128, 0, stream>>>(
                *p);
    } else {
        copy_groups_kernel<256>
            <<<dim3((unsigned) copy_grid_x((unsigned) p->ng), (unsigned) p->ng), 256, 0, stream>>>(
                *p);
    }
    return cudaGetLastError();
}

// The write-through as one launch (docs §10 item 5): every cell of the step lands in its
// block's slot row, quantized exactly as ggml's set_rows would (the destination type's
// from_float: q8_0 per 32-value block — amax, d = amax/127 stored fp16, qs = roundf(x·id) —
// or a plain fp32→fp16 cast), and into the pad row when the block is not resident. One CTA

// The fused write-through (docs §10 item 5): one launch writes the step's rows to the pool
// and, quantized once, to the resident blocks' slot rows — the writer knows the residency,
// so the slots are fresh at write time and the map's dirty bit (and with it the read-side
// heal) retires. Non-resident cells land in the pad row, as the mirror did.
struct legion_qsa_slot_append {
    const char *k; // the step's K rows
    const char *v; // the step's V rows (== k when K-only)
    const int32_t *cells; // [n] the step's cell ids
    const int32_t *map;   // the layer's residency map base
    char *pk;             // the pool's K tensor
    char *pv;             // the pool's V tensor (== pk when K-only)
    char *sk;             // the K slot tensor
    char *sv;             // the V slot tensor (== sk when K-only)
    int n_blocks;
    int n_slots;
    int row;       // values per cell row
    int k_type;    // ggml type of the sources (F32 or F16)
    int n;         // cells
    int row_bytes; // bytes per row in the caches (pool and slots alike)
};

__global__ void append_kernel(legion_qsa_slot_append p) {
    const int c = (int) blockIdx.x;
    if (c >= p.n)
        return;
    const int cell = p.cells[c];
    const int b = cell / BLK;
    const int sl = p.map[b];
    const int off = cell % BLK;
    const int64_t slot_row =
        (sl >= 1 && sl <= p.n_slots) ? (int64_t) (sl - 1) * BLK + off : (int64_t) p.n_slots * BLK;
    const int vals = p.row;
    // ggml's GGML_TYPE_F32 is 0 (30 is BF16); the CPU reference compares against the
    // enum constant, and the kernel must agree byte for byte or it reads an f32 source
    // as f16 and quantizes garbage.
    const bool f32src = p.k_type == 0;
    const int64_t src = (int64_t) c * vals * (f32src ? 4 : 2);
    char *pk = p.pk + (int64_t) cell * p.row_bytes;
    char *sk = p.sk + slot_row * p.row_bytes;
    const bool q8 = p.row_bytes == (vals / 32) * 34;
    if (q8) {
        const int nq = vals / 32;
        for (int g = (int) threadIdx.x >> 5; g < nq; g += (int) blockDim.x >> 5) {
            const int lane = (int) threadIdx.x & 31;
            const float kv = f32src
                ? ((const float *) (p.k + src))[g * 32 + lane]
                : __half2float(((const unsigned short *) (p.k + src))[g * 32 + lane]);
            const float vv = p.v == p.k
                ? kv
                : (f32src
                    ? ((const float *) (p.v + src))[g * 32 + lane]
                    : __half2float(((const unsigned short *) (p.v + src))[g * 32 + lane]));
            // K and V quantize separately, row for row — ggml's set_rows runs from_float
            // once per row, and the parity test holds the fused writer to exactly that.
            float amax_k = fabsf(kv);
            for (int o = 16; o > 0; o >>= 1)
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, o));
            const float d_k = amax_k / 127.0f;
            const float id_k = d_k ? 1.0f / d_k : 0.0f;
            const unsigned short h = __half_as_ushort(__float2half(d_k));
            const char qs = (char) roundf(kv * id_k);
            const float amax_v = p.v == p.k ? amax_k : fabsf(vv);
            float amax_r = amax_v;
            for (int o = 16; o > 0; o >>= 1)
                amax_r = fmaxf(amax_r, __shfl_xor_sync(0xffffffffu, amax_r, o));
            const float d_v = amax_r / 127.0f;
            const float id_v = d_v ? 1.0f / d_v : 0.0f;
            const unsigned short hv = p.v == p.k ? h : __half_as_ushort(__float2half(d_v));
            const char vs = p.v == p.k ? qs : (char) roundf(vv * id_v);
            pk[g * 34] = (char) (h & 0xff);
            pk[g * 34 + 1] = (char) (h >> 8);
            pk[g * 34 + 2 + lane] = qs;
            sk[g * 34] = (char) (h & 0xff);
            sk[g * 34 + 1] = (char) (h >> 8);
            sk[g * 34 + 2 + lane] = qs;
            if (p.sv != p.sk) {
                p.pv[g * 34] = (char) (hv & 0xff);
                p.pv[g * 34 + 1] = (char) (hv >> 8);
                p.pv[g * 34 + 2 + lane] = vs;
                p.sv[g * 34] = (char) (hv & 0xff);
                p.sv[g * 34 + 1] = (char) (hv >> 8);
                p.sv[g * 34 + 2 + lane] = vs;
            }
        }
    } else if (p.row_bytes == vals * 2) {
        for (int i = (int) threadIdx.x; i < vals; i += (int) blockDim.x) {
            const float kv = f32src
                ? ((const float *) (p.k + src))[i]
                : __half2float(((const unsigned short *) (p.k + src))[i]);
            const unsigned short h = __half_as_ushort(__float2half(kv));
            pk[i * 2] = (char) (h & 0xff);
            pk[i * 2 + 1] = (char) (h >> 8);
            sk[i * 2] = (char) (h & 0xff);
            sk[i * 2 + 1] = (char) (h >> 8);
            if (p.sv != p.sk) {
                const float vv = f32src
                    ? ((const float *) (p.v + src))[i]
                    : __half2float(((const unsigned short *) (p.v + src))[i]);
                const unsigned short hv = __half_as_ushort(__float2half(vv));
                p.pv[i * 2] = (char) (hv & 0xff);
                p.pv[i * 2 + 1] = (char) (hv >> 8);
                p.sv[i * 2] = (char) (hv & 0xff);
                p.sv[i * 2 + 1] = (char) (hv >> 8);
            }
        }
    } else {
        // An F32 destination: the source row copied through, as set_rows' from_float does.
        for (int i = (int) threadIdx.x; i < vals; i += (int) blockDim.x) {
            const float kv = f32src
                ? ((const float *) (p.k + src))[i]
                : __half2float(((const unsigned short *) (p.k + src))[i]);
            ((float *) pk)[i] = kv;
            ((float *) sk)[i] = kv;
            if (p.sv != p.sk) {
                const float vv = f32src
                    ? ((const float *) (p.v + src))[i]
                    : __half2float(((const unsigned short *) (p.v + src))[i]);
                ((float *) p.pv)[i] = vv;
                ((float *) p.sv)[i] = vv;
            }
        }
    }
}

int32_t legion_qsa_slot_append_launch(const legion_qsa_slot_append *p, cudaStream_t stream) {
    if (p->n <= 0)
        return 0;
    // Clear any stale async error first: cudaGetLastError reports the last error of any
    // earlier op on this thread, and without the clear a failing launch here would be
    // blamed on whichever op polls next.
    cudaGetLastError();
    append_kernel<<<(unsigned) p->n, 256, 0, stream>>>(*p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr,
                     "kv_slot: append launch failed: %s (n %d row %d k_type %d row_bytes %d "
                     "n_blocks %d n_slots %d)\n",
                     cudaGetErrorString(e), p->n, p->row, p->k_type, p->row_bytes, p->n_blocks,
                     p->n_slots);
        return 400 + (int) e;
    }
    return 0;
}

int32_t legion_qsa_slot_resolve_launch(const legion_qsa_slot_resolve *p, cudaStream_t stream) {
    // The clock sweep looks at RT consecutive slots per step: fewer slots than threads and two
    // threads would see the same one (Strata's guard; the engine's minimum is 1,024 slots).
    if (p->n_slots < RT) {
        std::fprintf(stderr,
                     "kv_slot: resolve refused: n_slots %d below the %d-slot floor "
                     "(n_blocks %d, tokens %d)\n",
                     p->n_slots, RT, p->n_blocks, p->tokens);
        return LEGION_KV_SLOT_TOO_FEW_SLOTS;
    }
    cudaGetLastError();
    resolve_kernel<<<1, RT, 0, stream>>>(*p);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr,
                     "kv_slot: resolve launch failed: %s (nb %d ns %d tokens %d n_tok %d "
                     "clear %d k_only %d sel_row %d table_width %d)\n",
                     cudaGetErrorString(e), p->n_blocks, p->n_slots, p->tokens, p->n_tok,
                     p->clear, p->k_only, p->sel_row, p->table_width);
        return 200 + (int) e;
    }
    // The copy reads ctl[2] on the device: no miss, no work (a launch is cheaper than a sync).
    const unsigned blk = copy_block(p->k_nb1 * BLK, p->v_nb1 * BLK);
    if (blk <= 128) {
        copy_kernel<128><<<(unsigned) copy_grid_x(1), 128, 0, stream>>>(*p);
    } else {
        copy_kernel<256><<<(unsigned) copy_grid_x(1), 256, 0, stream>>>(*p);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_slot: copy launch failed: %s (grid %u blk %u ns %d)\n",
                     cudaGetErrorString(e), (unsigned) copy_grid_x(1), blk, p->n_slots);
        return 300 + (int) e;
    }
    return 0;
}


}  // extern "C"