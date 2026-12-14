// src/cuda/kv_slots.cu - the KV slot cache on the GPU (the CUDA body of
// src/model/qwen4/slot_cache.rs; the design: docs/kv-streaming-porting-notes.md §4.10, the
// measured basis: §5.3).
//
// On a pool with a host tier, the pool's first `w` blocks are the slot window (reserved out
// of allocation, so no sequence is ever handed an id that a mapping could name). Before an
// attention launch, `legion_kv_slots_graph` runs the model's resolve as two captured,
// synchronization-free kernels on the step's stream:
//   resolve_kernel - one block, phases with barriers, the model's walk step for step:
//     drain the released ids, mark the step's write spans (refreshing one that is resident:
//     the write-through, §4.10.1), walk the selections (a resident block is served from its
//     slot, and both it and any slot just filled are off-limits to the clock; anything with
//     no slot claims once - a block below the tier boundary excepted, since paging bytes that
//     never crossed the link buys nothing), then the second-chance clock picks its victims.
//   copy_kernel - fixed grid, exits on the device count: each entry copies its block's K and
//     V rows authority -> slot, per segment (the registered pool bases). Same tiered virtual
//     range on both sides, so a copy is a plain device copy. The destination is the slot pool,
//     a separate allocation (§4.10.22): no pool id is reserved for the cache, so every id
//     stays a canonical block's.
//   verify_kernel - the sampled hits, compared against their authority and any mapping that
//     no longer matches retired. Its own launch on purpose: CTAs of one kernel carry no
//     order between them, and a check that ran beside the copies could compare a slot before
//     its copy CTA had written it - `kind 6, age 0` on a pair this very call refreshed is
//     that race, not wrong bytes (§4.10.21). The kernel boundary is the barrier.
//
// `residency` (block -> slot, -1: read the authority) is the only truth, and it is read by
// the attention itself. **The block table is never written**, so no other reader of it -
// another layer, another pool, a future path - can be affected by this one. That also means
// a slot taken from a block needs no fixing anywhere else: `residency` clears in the same
// breath, and the next reader falls back to the authority.
//
// The state is per pool, reached by the base address of its cache tensors: a device holds more
// than one pool (the MTP head's cache lives on the last stage's device), and reading the
// target's map for the drafter's blocks would answer "resident" for slots that never held
// them. It is built at pool-build time and read by every later launch and capture.
// The release ring is pinned: the engine writes freed ids between steps (one writer: the
// worker that owns the pool), and every resolve drains it before walking.

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace {

/// One (kind, layer) copy segment: the pool tensor's base and one block's bytes in it.
struct Seg {
    uintptr_t base;
    long long bytes;
};

/// The pinned release ring plus its cursors (host produces, the kernel consumes; the host
/// reads `consumed` only to watch for drops).
struct ReleaseRing {
    volatile unsigned long long produce;
    volatile unsigned long long consumed;
    volatile unsigned long long ctl_mirror[7]; // = N_CTL, mirrored by the resolve kernel
    volatile unsigned long long drops;         // host-side: a full ring forced a flush
    volatile int flush_all;                    // set by the producer, drained by the resolve
    volatile int bypass;                       // host-set: the resolve keeps the window, pages nothing
    volatile int local_only;                   // host-set: every block in use fits the device range (§4.10.23)
    volatile unsigned long long hot_mirror;    // the live hot-block count (every DECAY_EVERY calls)
    // The first broken invariant, with the ids, for the reporter to print once. 1: an entry
    // in a selection names a slot nobody claimed (a foreign state rewrote this table). 2: an
    // entry resolves outside the pool. 3: a resident mapping points past the window. 4: a
    // victim took a slot the walk had already read this call. 5: a copy did not land. 6: a
    // slot a hit read does not hold its block's bytes - the mapping went stale somewhere.
    volatile int bad_kind;
    // [0] block, [1] slot, [2] how many times a stale read has been caught at all, [3] the
    // segment of the first one (layer = index/2, K when even), [4] the steps between that
    // slot's bytes being written and the read that found them stale.
    volatile long long bad[8];
    static const int R = 1 << 16;
    volatile int ids[R];
};

/// The ctl counters. `C_PROTECTED` counts only a written block that lives in the host range
/// (a link read the window could not serve); `C_PROT_LOCAL` is the same situation on a block
/// already in device memory, which costs nothing and must not be mixed into the miss side.
enum { C_HITS = 0, C_MISSES = 1, C_PROTECTED = 2, C_EVICTS = 3, C_OVERFLOW = 4, C_DROPS = 5,
       C_PROT_LOCAL = 6 };
constexpr int N_CTL = 7;

// The reuse heat's period and bar (§4.10.19): one add per served selection, halved every
// DECAY_EVERY calls; a block above HOT_BAR is "hot", and the count above the bar is what
// the auto-sizing reads. The numbers are an estimate's furniture, not a correctness one.
constexpr long long DECAY_EVERY = 4096;
constexpr int HOT_BAR = 8;

/// The registration's segment table, host-side: `acquire` rebuilds the slot pool's
/// segment bases from it after a release freed the old pool (§4.10.28).
struct HostSegs {
    std::vector<Seg> segs;
};
static std::map<int, HostSegs> g_host_segs;

struct Slots {
    int dev = -1;
    long long w = 0, n_blocks = 0;
    long long hbm = 0;        // blocks resident in the device range: paging one buys nothing
    int32_t* residency = nullptr;   // block -> slot, -1: not resident
    uint32_t* slot_block = nullptr; // slot -> block + 1, 0: never claimed (kept past eviction)
    uint8_t* slot_ref = nullptr;    // the clock's second-chance bit
    unsigned long long* ctl = nullptr;
    int32_t* claim_list = nullptr;  // (copy_max) this call's claims (block ids)
    int2* copy_list = nullptr;      // (copy_max) (block, slot) per claimed copy
    int32_t* copy_count = nullptr;  // device count the copy kernel reads
    int32_t* refresh_count = nullptr; // the write-through copies, queued first, never dropped
    int32_t* protected_mark = nullptr; // (n_blocks) the step's write spans (int: atomicExch)
    int32_t* claimed_mark = nullptr;   // (n_blocks) claim dedup (int: atomicExch)
    int32_t* span_list = nullptr;      // (copy_max) this call's write-span blocks
    int32_t* span_count = nullptr;
    int3* verify_list = nullptr;       // (copy_max) sampled hits: (block, slot, segment)
    int32_t* verify_count = nullptr;
    int32_t* ref_epoch = nullptr;      // (w) the resolve epoch that last read each slot
    int32_t* slot_set = nullptr;       // (w) the resolve epoch that last wrote each slot's bytes
    int32_t* meta = nullptr;           // [0] the clock hand, [1] the epoch: device-persistent
    int32_t* pin_epoch = nullptr;      // (w) the epoch that last wrote each slot's block's bytes by a write
    int32_t* written_epoch = nullptr;  // (n_blocks) the epoch that last wrote each block's bytes (§4.10.20)
    int32_t* refreshed_mark = nullptr; // (n_blocks) lazy-refresh dedup (int: atomicExch)
    int2* lazy_list = nullptr;         // (copy_max) this call's lazy refreshes (§4.10.20)
    int32_t* lazy_count = nullptr;
    int32_t* heat = nullptr;           // (n_blocks) per-block reuse heat (§4.10.19)
    Seg* segs = nullptr;               // (n_segs) the copy targets
    Seg* slot_segs = nullptr;          // (n_segs) the slot pool's destination bases (§4.10.22)
    void* slot_pool = nullptr;         // the one device allocation the slot pool lives in
    int32_t* mirror_count = nullptr;   // the write-time mirror's entries (§4.10.26)
    int32_t* mirror_list = nullptr;    // (copy_max) (block, slot) pairs to mirror
    u32* seg_layer = nullptr;          // (n_segs/2) the global layer id of each K/V pair
    int seg_from = 0;                  // the copy kernel's segment window, set per launch
    int seg_to = 0;
    int dormant = 0;                   // §4.10.28: the pool's VRAM is released; every kernel idles
    int force = 0;                     // §4.10.30: the migration's copies run even when dormant
    int n_segs = 0;
    int copy_max = 0;          // the claim list's cap (the caller bounds it per graph)
    long long copy_stride = 0; // bytes one copy CTA moves per segment
    int copy_chunks = 0;       // grid.x of the copy kernel
    // The clock hand lives in `meta` on the device: `Slots` goes into the kernel by value,
    // so a host-side hand would restart every call at slot 0 and the clock would degrade to
    // "always scan from the front".
    ReleaseRing* ring = nullptr; // pinned, host-visible
};

/// Record the first broken invariant, with the numbers behind it.
__device__ __forceinline__ void bad(Slots& s, int kind, long long a, long long b) {
    if (s.ring->bad_kind == 0) {
        s.ring->bad[0] = a;
        s.ring->bad[1] = b;
        s.ring->bad_kind = kind;
    }
}

/// Drop a pool's device state. `register` runs again on every `resize_kv` (the ids moved),
/// so a rebuild is not a rare path: everything the build allocated goes here.
void free_state(Slots& s) {
    cudaFree(s.residency);   cudaFree(s.slot_block); cudaFree(s.slot_ref);
    cudaFree(s.ctl);         cudaFree(s.claim_list); cudaFree(s.copy_list);
    cudaFree(s.copy_count);  cudaFree(s.refresh_count); cudaFree(s.protected_mark);
    cudaFree(s.claimed_mark); cudaFree(s.ref_epoch); cudaFree(s.slot_set);
    cudaFree(s.pin_epoch);  cudaFree(s.heat);
    cudaFree(s.mirror_count); cudaFree(s.mirror_list); cudaFree(s.seg_layer);
    cudaFree(s.slot_segs);  cudaFree(s.slot_pool);
    cudaFree(s.written_epoch); cudaFree(s.refreshed_mark);
    cudaFree(s.lazy_list);  cudaFree(s.lazy_count);
    cudaFree(s.span_list); cudaFree(s.span_count);
    cudaFree(s.verify_list); cudaFree(s.verify_count);
    cudaFree(s.meta);        cudaFree(s.segs);
    if (s.ring) cudaFreeHost(s.ring);
    s = Slots{};
}

std::map<int, Slots> g_slots;

/// Every cache tensor of every pool with a state, to the state that covers it. Keyed by
/// tensor because a GPU holds more than one pool: the MTP head's cache lives on the last
/// stage's device, and reading the target's remap for its blocks would answer "resident" for
/// a slot that never held them.
std::map<uintptr_t, Slots*> g_by_base;

/// The lock over the two registries. `ensure` inserts (on the thread building graphs, and on
/// every `resize_kv`), `release` runs on the allocator's thread, `read` on the reporter's,
/// `graph` on a worker's: a map insert beside those finds is undefined, not merely racy.
///
/// It guards the containers, not the lifetimes: `graph` looks the state up under it and then
/// launches outside, so a rebuild still has to wait for nothing to be executing (what
/// `resize_kv` does by dropping the graphs first). That part is not solvable here.
std::mutex g_mu;

constexpr int RT = 1024;
constexpr long long COPY_STRIDE = 64 * 1024;

__global__ void resolve_kernel(int32_t* __restrict__ sel, long long sel_nb1, int32_t* __restrict__ tab,
                               long long tab_nb1, const int* __restrict__ pos, int rows, int n_tok,
                               int seqs, Slots s) {
    if (s.dormant != 0) return;  // §4.10.28: the pool is released; nothing to resolve
    const int tid = threadIdx.x;
    const int nt = max(n_tok, 1);
    const int n_seqs = max(seqs, 1);
    __shared__ int sh_epoch;
    __shared__ int sh_flush;
    __shared__ int sh_claims;   // step 3's claim count: copy_count ends up including refreshes
    __shared__ int sh_bypass;   // the host's auto-bypass flag, read once per call (§4.10.19)
    __shared__ int sh_local;    // local-only: every block in use fits the device range (§4.10.23)
    __shared__ int sh_decay;    // this call halves the reuse heat and re-mirrors the hot count
    __shared__ unsigned sh_hot; // the hot-block count being gathered

    // 0. Drain the released ids (§4.10.6) and open this call's epoch. One thread; releases
    // are rare and few. The epoch is what makes "a slot this step reads" cheap to stamp:
    // the layers that call this need no array cleared between them (§4.10.5).
    if (tid == 0) {
        sh_flush = s.ring->flush_all;
        sh_bypass = s.ring->bypass != 0;
        sh_local = s.ring->local_only != 0;
        unsigned long long produce = s.ring->produce;
        while (s.ring->consumed < produce) {
            int id = s.ring->ids[(s.ring->consumed++) % ReleaseRing::R];
            if (id >= 0 && id < s.n_blocks) s.residency[id] = -1;  // another pool's id: skip
        }
        if (sh_flush) s.ring->consumed = produce;  // what never got queued: covered below
        *s.refresh_count = 0;
        *s.span_count = 0;
        *s.verify_count = 0;
        sh_epoch = ++s.meta[1];
        sh_decay = (sh_epoch % DECAY_EVERY) == 0;
        sh_hot = 0;
    }
    __syncthreads();
    if (sh_flush) {
        // The window goes entirely: an id we could not queue may already have been handed
        // out again, and a slot for it would answer with the previous owner's bytes.
        for (long long i = tid; i < s.n_blocks; i += RT) s.residency[i] = -1;
        if (tid == 0) s.ring->flush_all = 0;
    }
    __syncthreads();
    // §4.10.23: local-only mode - every block in use lives in the device range, so the
    // cache has nothing to claim and the walk, the marks and the clock all idle. The
    // first call of the mode retires the stale mappings: a slot copy of a block that is
    // device-backed now would otherwise answer with the bytes of an earlier write.
    if (sh_local && s.meta[2] == 0) {
        for (long long i = tid; i < s.n_blocks; i += RT) s.residency[i] = -1;
    }
    if (tid == 0) s.meta[2] = sh_local ? 1 : 0;
    __syncthreads();
    const int epoch = sh_epoch;

    // Decay the reuse heat and re-mirror the hot-block count every DECAY_EVERY calls
    // (§4.10.19): a block hit steadily keeps its heat above the bar, one hit long ago
    // halves away. sh_decay is uniform, so the barriers inside are legal.
    if (sh_decay) {
        for (long long i = tid; i < s.n_blocks; i += RT) s.heat[i] >>= 1;
        __syncthreads();
        unsigned cnt = 0;
        for (long long i = tid; i < s.n_blocks; i += RT)
            cnt += s.heat[i] >= HOT_BAR ? 1u : 0u;
        if (cnt != 0) atomicAdd(&sh_hot, cnt);
        __syncthreads();
        if (tid == 0) s.ring->hot_mirror = sh_hot;
    }

    // 1. Mark the blocks this step's tokens write: each stamps its write epoch (§4.10.20's
    // lazy write-through) - the copy that refreshes a resident one is queued where the block
    // is read again (step 2), not here. The eager form (G4) put a whole-block, all-layer copy
    // on every written block of every prompt step, on the bandwidth-bound phase; a prompt
    // step's dozens of written blocks cost nothing now. Bypassed, no walk runs to refresh
    // them and the attention still reads through the mapping, so the eager refresh stays.
    // The table is never written, so a span entry is a block id and needs no indirection.
    for (int i = tid; i < (sh_local ? 0 : n_seqs * nt); i += RT) {
        int p = pos[i / nt] + i % nt;
        if (p < 0 || p / 64 >= tab_nb1) continue;
        long long cell = (long long)(i / nt) * tab_nb1 + p / 64;
        long long b = tab[cell];  // a block id: the table is never rewritten
        if (b < 0 || b >= s.n_blocks) continue;
        if (atomicExch(&s.protected_mark[b], 1) != 0) continue;  // the first touch records it
        int at = atomicAdd(s.span_count, 1);
        if (at < s.copy_max) s.span_list[at] = (int32_t)b;
        // §4.10.26: no write-time refresh here any more - the write-time mirror (a walk
        // over the writer's own cells, after the write op) keeps the slot copies equal to
        // the authority, so this phase only records which blocks the step writes.
    }
    __syncthreads();

    // 2. Walk the selections: mark hits, claim each miss's block once, and mark the table
    // cells the walk names for re-pointing.
    if (tid == 0) {
        *s.copy_count = 0;
        *s.lazy_count = 0;
    }
    __syncthreads();
    // A prompt step does not page. It is the phase that streams weights across the same link
    // the copy would use (`prefill_link_gb_s` is near the whole of it), it selects blocks
    // once and consumes them inside this prompt, and a 3072-token stride would rewrite the
    // window with rows the decode steps never ask for again. Strata does the same thing for
    // the same reason (§1.6). The write-through in step 1 still runs - a resident slot must
    // still be refreshed or the next step reads old bytes - and skipping the walk also keeps
    // the reported shares describing decode, which is the traffic this feature can act on.
    // `n_tok` is what a step writes per sequence: 1 decoding, k+1 verifying (far under this),
    // hundreds or thousands in a prompt. Getting the side wrong only means one step is not
    // optimised; nothing here depends on it for correctness.
    constexpr int PROMPT_TOKENS = 16;
    // The auto-bypass (§4.10.19) skips the walk too: the window keeps what it holds, and
    // the probe intervals - the only ones that run with it live - supply the numbers to
    // judge by.
    const long long walk_rows =
        n_tok > PROMPT_TOKENS || sh_bypass || sh_local ? 0 : (long long)rows;
    const int cap = (int)sel_nb1 - 1;
    for (int i = tid; i < walk_rows * cap; i += RT) {
        int row = i / cap, slot = i % cap;
        const int32_t* r = sel + (long long)row * sel_nb1;
        if (slot >= (r[0] < 0 ? 0 : r[0])) continue;
        int p = r[1 + slot];
        if (p < 0) continue;
        // Same-block cells concentrate: positions ascend, the previous cell says it.
        if (slot > 0 && r[slot] / 64 == p / 64) continue;
        int seq = min(row / nt, n_seqs - 1);
        long long cell = (long long)seq * tab_nb1 + p / 64;
        // The table is never rewritten: an entry is a block id, and the reader maps it
        // through `residency` itself. So there is nothing to resolve here but the block.
        long long b = tab[cell];
        if (b < 0) continue;  // a padded row
        if (b >= s.n_blocks) {
            bad(s, 2, b, cell);
            continue;
        }
        int32_t v = s.residency[b];
        if (v >= s.w) bad(s, 3, b, v);
        if (v >= 0) {
            // Served from the slot. The write-time mirror (§4.10.26) keeps a resident
            // slot's bytes equal to the authority's, so a hit needs no freshness test:
            // the verify kernel's job is now to prove the mirror landed, not to catch a
            // protocol that can miss a write.
            s.slot_ref[v] = 1;
            s.ref_epoch[v] = epoch;
            if (s.heat[b] < 4095) atomicAdd(&s.heat[b], 1);  // reuse heat (§4.10.19)
            atomicAdd(&s.ctl[C_HITS], 1ULL);
            // Sample a fraction of the hits for the check in the verify kernel. This is the
            // one property the whole design rests on - a slot's bytes are its block's bytes
            // - and a stale slot is a wrong read that no counter shows. The hash spreads the
            // samples across blocks and across steps, so a write that fails to refresh is
            // caught within a few hundred reads of happening.
            unsigned h = ((unsigned)b * 2654435761u) ^ ((unsigned)epoch * 40503u);
            if ((h & 1023u) == 0u) {
                int at = atomicAdd(s.verify_count, 1);
                // One segment per check, rotated by the same hash. A block has rows in every
                // layer's K and V; comparing all of them would put a megabyte-scale compare
                // on a single CTA - the very cost this feature exists to avoid paying. The
                // rotation covers every segment across steps instead.
                if (at < s.copy_max)
                    s.verify_list[at] = make_int3((int)b, (int)v,
                                                  (int)((h >> 10) % (unsigned)s.n_segs));
            }
            continue;
        }
        if (s.protected_mark[b]) {
            if (b < s.hbm) {
                atomicAdd(&s.ctl[C_PROT_LOCAL], 1ULL);  // device memory: no link crossed
                continue;
            }
            // No slot, host-backed, and this step is writing it. That read crosses the link
            // now and on every step until the block goes cold, which made it the largest
            // remaining share of the traffic - so claim it like any other miss. The copy is
            // ordered after this step's writes on the same stream, so the slot receives
            // exactly the bytes this step produced, and the attention reads those.
        }
        // Reaching here means no slot: a block below the tier boundary is device memory
        // already, and claiming one spends a window slot and a full copy on bytes that never
        // crossed the link, evicting a host block that would have.
        if (b < s.hbm) continue;
        if (atomicExch(&s.claimed_mark[b], 1) == 0) {
            int at = atomicAdd(s.copy_count, 1);
            if (at < s.copy_max)
                s.claim_list[at] = (int32_t)b;
            else {
                s.claimed_mark[b] = 0; // the list is full: read it from the authority
                // Kept apart: `overflow` says the window is too small for the step's working
                // set, `protected` says the step's own writes are outgrowing it.
                atomicAdd(&s.ctl[s.protected_mark[b] ? C_PROTECTED : C_OVERFLOW], 1ULL);
            }
        }
    }
    __syncthreads();

    // 3. Victims and re-pointing targets, one thread's clock (the model's step 4): never a
    // slot the live table points at, never one this call handed out. The walk's claims are
    // few (a warm step has none), and the first cold step pays one thread over the window.
    if (tid == 0 && !sh_local) {
        int n_claims = min(*s.copy_count, s.copy_max);
        if (sh_bypass) {
            // Bypassed (§4.10.19): the window keeps what it holds, nothing is claimed and
            // the clock does not move.
            *s.copy_count = 0;
            sh_claims = 0;
        } else {
            // Nothing to clear and no table to scan: the walk already stamped every slot
            // this step reads with the epoch. The hand is the device's, so the clock
            // actually moves between calls.
            long long hand = s.meta[0];
            int out = 0;
            for (int i = 0; i < n_claims; i++) {
                long long b = s.claim_list[i];
                long long taken = -1;
                for (int tries = 0; tries < 2 * (int)s.w; tries++) {
                    long long v = hand;
                    hand = (hand + 1) % max((int)s.w, 1);
                    if (s.slot_ref[v]) {
                        s.slot_ref[v] = 0;
                        continue;
                    }
                    // Held back on purpose: the walk, the refresh or the live table reads it.
                    if (s.ref_epoch[v] == epoch) continue;
                    unsigned long long old = s.slot_block[v];
                    if (old != 0 && s.residency[old - 1] == (int32_t)v) {
                        s.residency[old - 1] = -1;
                        s.ctl[C_EVICTS]++;
                    }
                    taken = v;
                    break;
                }
                if (taken < 0 || out >= s.copy_max) {
                    s.claimed_mark[b] = 0;  // give the mark back: else never cached again
                    atomicAdd(&s.ctl[s.protected_mark[b] ? C_PROTECTED : C_OVERFLOW], 1ULL);
                    continue;
                }
                s.residency[b] = (int32_t)taken;
                s.slot_block[taken] = (uint32_t)(b + 1);
                s.slot_ref[taken] = 1;
                s.ref_epoch[taken] = epoch;
                s.slot_set[taken] = epoch;  // its bytes are being written this call
                if (s.protected_mark[b])
                    s.pin_epoch[taken] = epoch;  // a growing block: out of the clock's reach
                s.copy_list[out++] = make_int2((int)b, (int)taken);
                atomicAdd(&s.ctl[C_MISSES], 1ULL);
            }
            s.meta[0] = (int32_t)hand;
            sh_claims = n_claims;
            *s.copy_count = out;
        }
    }
    __syncthreads();

    // 4. Clear this step's marks. Nothing needs undoing in the table - this kernel never
    // writes it; the readers map blocks through `residency`, which is already correct.
    // The marks go by the ids recorded above, not by reading anything back: this kernel
    // writes no table, and a slot's owner may have changed underneath it.
    for (int i = tid, n = min(*s.span_count, s.copy_max); i < n; i++) {
        int b = s.span_list[i];
        if (b >= 0 && b < s.n_blocks) s.protected_mark[b] = 0;
    }
    for (int i = tid, n = sh_claims; i < n; i++) {
        int b = s.claim_list[i];
        if (b >= 0 && b < s.n_blocks) s.claimed_mark[b] = 0;
    }
    for (int i = tid, n = min(*s.lazy_count, s.copy_max); i < n; i++) {
        int b = s.lazy_list[i].x;
        if (b >= 0 && b < s.n_blocks) s.refreshed_mark[b] = 0;
    }
    // Mirror the counters for the host's stats poll (see ReleaseRing::ctl_mirror).
    if (tid == 0)
        for (int i = 0; i < N_CTL; i++) s.ring->ctl_mirror[i] = s.ctl[i];
}

/// Bytes compared at each end of one sampled (block, slot) pair, within one segment. A slot
/// that went stale because a write never reached it differs at its tail - the cells a step
/// writes are the newest ones, and at most a step's worth of them land in one block - while a
/// slot answering for the wrong block differs everywhere. Both ends therefore cover the
/// practical cases; a block smaller than the two ends is compared whole (§seg_differs).
constexpr long long CHECK_ENDS = 16 * 1024;

/// Whether this thread's slice of one segment differs between block `a` and slot `b`.
__device__ __forceinline__ bool seg_differs(const Seg& sg, long long a, long long b) {
    const unsigned char* pa = (const unsigned char*)sg.base + a * sg.bytes;
    const unsigned char* pb = (const unsigned char*)sg.base + b * sg.bytes;
    const long long head = min(CHECK_ENDS, sg.bytes);
    const long long tail = min(CHECK_ENDS, sg.bytes - head);  // never the same bytes twice
    for (long long i = (long long)threadIdx.x * 16; i < head + tail;
         i += (long long)blockDim.x * 16) {
        const long long o = i < head ? i : sg.bytes - tail + (i - head);
        const uint4 x = *(const uint4*)(pa + o);
        const uint4 y = *(const uint4*)(pb + o);
        if (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) return true;
    }
    return false;
}

/// One CTA moves `copy_stride` bytes of one claimed block across all segments (a loop: the
/// segment count is a few dozen at most), then checks the sampled hits. Exits on the device
/// counts, so the fixed grid is free on a warm step.
/// One CTA per (copy entry, chunk): copies one entry's bytes across the segment window
/// `[seg_from, seg_to)` - the resolve's whole pool, or the write-time mirror's one
/// layer's K and V (§4.10.26). `count` and `list` name the queue this launch serves.
__global__ void copy_kernel(Slots s, const int32_t* __restrict__ count,
                            const int2* __restrict__ list) {
    // §4.10.28 idles the copy with the pool; §4.10.30's migration copies block to block
    // inside the pool and runs even while the slot pool is released.
    if (s.dormant != 0 && s.force == 0) return;
    const int c = blockIdx.y;
    const int nc = *count;
    if (c < nc) {
        int2 w = list[c];
        long long off = (long long)blockIdx.x * s.copy_stride;
        for (int g = s.seg_from; g < s.seg_to; g++) {
            const Seg& sg = s.segs[g];
            const Seg& sd = s.slot_segs[g];
            if (off >= sg.bytes) continue;
            long long n = min(s.copy_stride, sg.bytes - off);
            const uint4* src = (const uint4*)(sg.base + (long long)w.x * sg.bytes + off);
            uint4* dst = (uint4*)(sd.base + (long long)w.y * sd.bytes + off);
            for (long long i = threadIdx.x; i * 16 < n; i += blockDim.x) {
                const uint4 v = src[i];
                dst[i] = v;
                // Only that the write landed: reading back what was just stored cannot show
                // a wrong source. The check of the mapping itself is below, where a hit is
                // compared with its authority.
                uint4 back = dst[i];
                if (back.x != v.x || back.y != v.y || back.z != v.z || back.w != v.w) {
                    if (s.ring->bad_kind == 0) {
                        s.ring->bad[0] = w.x;
                        s.ring->bad[1] = w.y;
                        s.ring->bad_kind = 5;
                    }
                }
            }
        }
        return;
    }
}

/// The check a hit asked for: does the slot still hold its block's bytes? One CTA per pair,
/// on the one segment that hit chose. If it does not, the mapping is retired on the spot -
/// every later read of that block falls back to the authority - and the first such pair is
/// reported. So a stale slot costs one wrong read at most, and the run says whether it
/// happened at all. A separate launch after the copy kernel, on the same stream: the check
/// must not run beside the copies it checks (§4.10.21).
__global__ void verify_kernel(Slots s) {
    if (s.dormant != 0) return;  // §4.10.28
    const int vi = blockIdx.y;
    if (vi >= *s.verify_count) return;
    int3 p = s.verify_list[vi];
    if (p.z < 0 || p.z >= s.n_segs) return;
    // The sample was taken during the walk. If that mapping is not there any more, the slot
    // changed hands after the sample, and comparing would compare the wrong pair. The assert
    // is about a mapping that still stands.
    if (s.residency[p.x] != p.y) return;
    __shared__ int sh_diff;
    if (threadIdx.x == 0) sh_diff = 0;
    __syncthreads();
    if (seg_differs(s.segs[p.z], p.x, p.y)) atomicOr(&sh_diff, 1);
    __syncthreads();
    if (sh_diff != 0) {
        s.residency[p.x] = -1;
        // Count them: one event and a standing mechanism are different answers, and only the
        // first one's details are kept.
        s.ring->bad[2]++;
        if (s.ring->bad_kind == 0) {
            s.ring->bad[0] = p.x;
            s.ring->bad[1] = p.y;
            s.ring->bad[3] = p.z;
            // Age 0 means the slot's bytes were written by this very call, so the copy itself
            // is wrong. Age > 0 means the authority changed after the slot was written: a
            // write no refresh covered, or an id recycled underneath the mapping.
            s.ring->bad[4] = (long long)(s.meta[1] - s.slot_set[p.y]);
            s.ring->bad_kind = 6;
        }
    }
}

}  // namespace

extern "C" {

/// Builds device `dev`'s slot state over a pool of `n_blocks` with a `w`-block window, the
/// copy segments (`segs`, `n_segs`: every tiered attention layer's K and V) and the
/// claim-list cap. A CUDA error code, 0 for good.
int legion_kv_slots_ensure(int dev, long long w, long long n_blocks, long long hbm,
                           long long cell_space, const Seg* segs, int n_segs, int copy_max,
                           const unsigned* layers, int n_pairs) {
    // The copy and the hit check both move `uint4`: a block whose bytes are not a whole
    // number of vectors, a base that is not vector-aligned, or a window wider than the pool
    // would read out of step rather than fail. Refuse the build; the caller logs it.
    if (w <= 0 || n_blocks <= 0 || w > n_blocks || n_segs <= 0 || copy_max <= 0) return 4;
    for (int i = 0; i < n_segs; i++)
        if (segs[i].base % 16 || segs[i].bytes % 16) return 4;
    Slots s;
    s.dev = dev;
    s.w = w;
    s.n_blocks = n_blocks;
    s.hbm = hbm;
    s.n_segs = n_segs;
    s.copy_max = copy_max;
    long long max_bytes = 1;
    for (int i = 0; i < n_segs; i++)
        if (segs[i].bytes > max_bytes) max_bytes = segs[i].bytes;
    s.copy_stride = COPY_STRIDE;
    s.copy_chunks = (int)((max_bytes + COPY_STRIDE - 1) / COPY_STRIDE);
    int prev;
    cudaGetDevice(&prev);
    cudaSetDevice(dev);
    bool ok = cudaMalloc((void**)&s.residency, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.slot_block, w * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.slot_ref, w) == cudaSuccess &&
              cudaMalloc((void**)&s.ctl, N_CTL * 8) == cudaSuccess &&
              cudaMalloc((void**)&s.claim_list, copy_max * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.copy_list, copy_max * sizeof(int2)) == cudaSuccess &&
              cudaMalloc((void**)&s.copy_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.refresh_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.protected_mark, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.claimed_mark, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.span_list, copy_max * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.span_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.verify_list, copy_max * sizeof(int3)) == cudaSuccess &&
              cudaMalloc((void**)&s.verify_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.ref_epoch, w * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.slot_set, w * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.pin_epoch, w * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.written_epoch, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.refreshed_mark, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.lazy_list, copy_max * sizeof(int2)) == cudaSuccess &&
              cudaMalloc((void**)&s.lazy_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.mirror_count, 4) == cudaSuccess &&
              cudaMalloc((void**)&s.seg_layer, (n_pairs > 0 ? n_pairs : 1) * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.mirror_list, copy_max * sizeof(int2)) == cudaSuccess &&
              cudaMalloc((void**)&s.heat, n_blocks * 4) == cudaSuccess &&
              cudaMalloc((void**)&s.meta, 12) == cudaSuccess &&
              cudaMalloc((void**)&s.segs, n_segs * sizeof(Seg)) == cudaSuccess &&
              cudaHostAlloc((void**)&s.ring, sizeof(ReleaseRing), cudaHostAllocMapped) == cudaSuccess;
    ok = ok && cudaMemset(s.residency, 0xff, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.slot_block, 0, w * 4) == cudaSuccess &&
         cudaMemset(s.slot_ref, 0, w) == cudaSuccess &&
         cudaMemset(s.ctl, 0, N_CTL * 8) == cudaSuccess &&
         cudaMemset(s.copy_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.refresh_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.protected_mark, 0, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.claimed_mark, 0, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.span_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.verify_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.ref_epoch, 0, w * 4) == cudaSuccess &&
         cudaMemset(s.slot_set, 0, w * 4) == cudaSuccess &&
         cudaMemset(s.pin_epoch, 0, w * 4) == cudaSuccess &&
         cudaMemset(s.written_epoch, 0, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.refreshed_mark, 0, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.lazy_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.mirror_count, 0, 4) == cudaSuccess &&
         cudaMemset(s.heat, 0, n_blocks * 4) == cudaSuccess &&
         cudaMemset(s.meta, 0, 12) == cudaSuccess;
    if (ok) {
        s.ring->produce = 0;
        s.ring->consumed = 0;
        s.ring->bypass = 0;
        s.ring->hot_mirror = 0;
        // §4.10.22: the slot pool is a separate allocation - one contiguous device range
        // holding w blocks of every segment, with per-segment bases - so the pool's ids
        // stay canonical blocks and nothing is reserved for the cache.
        unsigned long long total = 0;
        for (int i = 0; i < n_segs; i++) total += (unsigned long long) w * segs[i].bytes;
        cudaMalloc(&s.slot_pool, total);
        std::vector<Seg> sd(n_segs);
        unsigned long long off = 0;
        for (int i = 0; i < n_segs; i++) {
            sd[i].base = (uintptr_t)s.slot_pool + off;
            sd[i].bytes = segs[i].bytes;
            off += (unsigned long long) w * segs[i].bytes;
        }
        cudaMalloc((void**)&s.slot_segs, n_segs * sizeof(Seg));
        cudaMemcpy(s.slot_segs, sd.data(), n_segs * sizeof(Seg), cudaMemcpyHostToDevice);
        ok = s.slot_pool != nullptr && s.slot_segs != nullptr;
        cudaMemcpy(s.segs, segs, n_segs * sizeof(Seg), cudaMemcpyHostToDevice);
        if (n_pairs > 0)
            cudaMemcpy(s.seg_layer, layers, n_pairs * 4, cudaMemcpyHostToDevice);
        g_host_segs[dev].segs.assign(segs, segs + n_segs);
        std::lock_guard<std::mutex> lock(g_mu);
        Slots& into = g_slots[dev];
        // Drop the previous pool's entries by owner, not by re-reading its segments: `segs`
        // in the state is the device copy, and indexing it here would fault on the host.
        for (auto b = g_by_base.begin(); b != g_by_base.end();)
            b = (b->second == &into) ? g_by_base.erase(b) : std::next(b);
        if (into.residency) free_state(into);  // a rebuild: the ids moved
        into = s;
        // Index from the caller's host array - the only copy of the bases readable here.
        for (int i = 0; i < n_segs; i++) g_by_base[(uintptr_t)segs[i].base] = &into;
    } else {
        free_state(s);  // a partial build: nothing is registered, so nothing holds these
    }
    cudaSetDevice(prev);
    return ok ? 0 : 1;
}

/// The engine's release hook: a freed block's slot dies (the id may be re-used). The one
/// writer is the worker that owns the pool; a full ring (a stalled drain over 64K frees)
/// drops and counts - the walk would then read a stale slot for a re-used id, which the
/// count makes visible where it matters.
void legion_kv_slots_release(int id) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : g_slots) {
        ReleaseRing* r = kv.second.ring;
        unsigned long long p = r->produce;
        if (p - r->consumed >= (unsigned long long)ReleaseRing::R) {
            r->drops++;  // pinned: `ctl` is device memory, and a full ring is not a crash
            r->flush_all = 1;  // flush the window rather than lose the release
            continue;
        }
        r->ids[p % ReleaseRing::R] = id;
        __atomic_store_n(&r->produce, p + 1, __ATOMIC_RELEASE);
    }
}

/// The captured-graph hook: resolve, then the copy, on `stream`. Called from the
/// `qsa_kv_slots` op with the attention node's own operands.
void legion_kv_slots_graph(const int* sel, long long sel_nb1, int* tab, long long tab_nb1,
                           const int* pos, int rows, int n_tok, int seqs, int dev,
                           void* stream) {
    Slots* state = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto it = g_slots.find(dev);
        if (it != g_slots.end()) state = &it->second;
    }
    if (!state) return;
    Slots& s = *state;
    resolve_kernel<<<1, RT, 0, (cudaStream_t)stream>>>(
        (int32_t*)sel, sel_nb1, tab, tab_nb1, pos, rows, n_tok, seqs, s);
    dim3 grid(s.copy_chunks, s.copy_max);
    s.seg_from = 0;
    s.seg_to = s.n_segs;
    copy_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(s, s.copy_count, s.copy_list);
    // After the copies, on the same stream: the kernel boundary is the barrier the check
    // needs (§4.10.21). One extra launch per layer per step, empty when nothing was sampled.
    verify_kernel<<<dim3(1, s.copy_max), 128, 0, (cudaStream_t)stream>>>(s);
}

/// The residency map of the pool whose cache tensor is `base` - what a reader maps a block
/// id through. Null when that pool has no window (and for the drafter's cache), which is the
/// reader's "off": no branch, no extra load.
const int* legion_kv_slots_remap_for(unsigned long long base) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_by_base.find((uintptr_t)base);
    return it == g_by_base.end() ? nullptr : it->second->residency;
}

/// Copies the counters out (the reporter's readback): N_CTL u64. 3: no state.
int legion_kv_slots_read(int dev, unsigned long long* ctl) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_slots.find(dev);
    if (it == g_slots.end()) return 3;
    // The kernel-mirrored copy: plain memory, no CUDA sync (safe on any thread).
    const volatile unsigned long long* m = it->second.ring->ctl_mirror;
    for (int i = 0; i < N_CTL; i++) ctl[i] = m[i];
    ctl[C_DROPS] = it->second.ring->drops;  // counted host-side, so read it from the ring
    const volatile ReleaseRing* r = it->second.ring;
    ctl[7] = (unsigned long long)r->bad_kind;  // the first broken invariant, if any
    for (int i = 0; i < 6; i++) ctl[8 + i] = (unsigned long long)r->bad[i];
    return 0;
}

/// The auto-bypass flag: a pinned write to every state's ring; the next resolve launch
/// reads it (§4.10.19). No CUDA call, safe on the stats thread.
void legion_kv_slots_set_bypass(int on) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : g_slots) kv.second.ring->bypass = on ? 1 : 0;
}

/// §4.10.30: the migration's block-to-block copies - every segment, over the whole pool -
/// queued from a host pair list while the worker holds the pool between steps.
void legion_kv_slots_copy_pairs(int dev, const int2* pairs, int n, void* stream) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_slots.find(dev);
    if (it == g_slots.end()) return;
    Slots& s = it->second;
    if (n <= 0 || n > s.copy_max) return;
    s.seg_from = 0;
    s.seg_to = s.n_segs;
    s.force = 1;
    cudaMemcpy(s.mirror_list, pairs, n * sizeof(int2), cudaMemcpyHostToDevice);
    cudaMemcpy(s.mirror_count, &n, 4, cudaMemcpyHostToDevice);
    copy_kernel<<<dim3(s.copy_chunks, n), 128, 0, (cudaStream_t)stream>>>(
        s, s.mirror_count, s.mirror_list);
    s.force = 0;
}

/// §4.10.28: release the slot pool's VRAM while a long prefill runs and the cache would
/// sit idle - free the physical buffer, retire every mapping, mark the state dormant so
/// every kernel idles. `all` releases every registered device.
void legion_kv_slots_release(int all) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : g_slots) {
        Slots& s = kv.second;
        if (s.dormant) continue;
        cudaFree(s.slot_pool);
        s.slot_pool = nullptr;
        cudaMemset(s.residency, 0xff, s.n_blocks * 4);
        cudaMemset(s.refreshed_mark, 0, s.n_blocks * 4);
        s.dormant = 1;
    }
}

/// §4.10.28: take the slot pool's VRAM back when decode returns - re-allocate it, rebuild
/// the segment bases from the registration's host-side table, wake the kernels.
void legion_kv_slots_acquire(int all) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : g_slots) {
        Slots& s = kv.second;
        if (!s.dormant) continue;
        auto it = g_host_segs.find(kv.first);
        if (it == g_host_segs.end()) continue;
        const std::vector<Seg>& hs = it->second.segs;
        unsigned long long total = 0;
        for (size_t i = 0; i < hs.size(); i++)
            total += (unsigned long long) s.w * hs[i].bytes;
        cudaMalloc(&s.slot_pool, total);
        std::vector<Seg> sd(hs.size());
        unsigned long long off = 0;
        for (size_t i = 0; i < hs.size(); i++) {
            sd[i].base = (uintptr_t)s.slot_pool + off;
            sd[i].bytes = hs[i].bytes;
            off += (unsigned long long) s.w * hs[i].bytes;
        }
        cudaMemcpy(s.slot_segs, sd.data(), sd.size() * sizeof(Seg), cudaMemcpyHostToDevice);
        cudaMemset(s.residency, 0xff, s.n_blocks * 4);
        s.dormant = 0;
    }
}

/// Local-only mode (§4.10.23): a pinned write to every state's ring; the next resolve
/// launch reads it and idles the walk, the marks and the clock while it holds.
void legion_kv_slots_set_local_only(int on) {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : g_slots) kv.second.ring->local_only = on ? 1 : 0;
}

/// The write-time mirror's walk (§4.10.26): the writer's own cells, so the set of blocks
/// mirrored is exactly the set the step wrote - a walk over positions could miss a writer
/// the derivation does not cover, and that miss was the 700K kind=6. One block: clear the
/// previous call's marks, then list every resident written block once; the copy launch
/// that follows moves the bytes over the one layer's K and V segments.
__global__ void mirror_walk_kernel(Slots s, const int32_t* __restrict__ cells,
                                   long long cells_nb1, int n_seqs, int n_tok) {
    if (s.dormant != 0) return;  // §4.10.28
    const int tid = threadIdx.x;
    for (int i = tid; i < *s.mirror_count; i += blockDim.x) {
        int32_t b = s.mirror_list[i].x;
        if (b >= 0 && b < s.n_blocks) s.refreshed_mark[b] = 0;
    }
    __syncthreads();
    if (tid == 0) *s.mirror_count = 0;
    for (int i = tid; i < n_seqs * n_tok; i += blockDim.x) {
        int32_t b = cells[(i / n_tok) * cells_nb1 + (i % n_tok)];
        if (b < 0 || b >= s.n_blocks) continue;
        int32_t v = s.residency[b];
        if (v < 0) continue;
        if (atomicExch(&s.refreshed_mark[b], 1) != 0) continue;
        int at = atomicAdd(s.mirror_count, 1);
        if (at < s.copy_max) s.mirror_list[at] = make_int2(b, v);
        else s.refreshed_mark[b] = 0;
    }
}

/// The write-time mirror for one layer (§4.10.26): walk the writer's cells, then copy the
/// resident written blocks' bytes from the canonical pool into the slot pool, over this
/// layer's K and V segments only. No state, no host sync, stream-ordered after the write.
void legion_kv_slots_mirror(int dev, int layer, const int32_t* cells, long long cells_nb1,
                            int n_seqs, int n_tok, void* stream) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_slots.find(dev);
    if (it == g_slots.end()) return;
    Slots& s = it->second;
    int g0 = -1;
    for (int i = 0; i < s.n_segs / 2; i++)
        if (s.seg_layer[i] == (unsigned)layer) {
            g0 = 2 * i;
            break;
        }
    if (g0 < 0) return;  // a layer the window does not cover
    s.seg_from = g0;
    s.seg_to = g0 + 2;
    mirror_walk_kernel<<<1, RT, 0, (cudaStream_t)stream>>>(s, cells, cells_nb1, n_seqs, n_tok);
    copy_kernel<<<dim3(s.copy_chunks, s.copy_max), 128, 0, (cudaStream_t)stream>>>(
        s, s.mirror_count, s.mirror_list);
}

/// A device's live hot-block count (the resolve's decayed per-block heat, mirrored every
/// decay period). Pinned read, no CUDA call.
unsigned long long legion_kv_slots_hot(int dev) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_slots.find(dev);
    return it == g_slots.end() ? 0ull : it->second.ring->hot_mirror;
}

}  // extern "C"
