//! The VRAM hot-slot region of `--kv-slot-cache` (docs/kv-slot-cache.md): per
//! sparse-attention layer, a plan for a slot pool (`slot_k-{il}` / `slot_v-{il}`, `n_slots`
//! blocks of the layer's K and V) and a residency map (`slot_map-{il}`), allocated beside the
//! KV pools in the pools' device memory.
//!
//! The block pool stays the authority for every cell (Strata's host copy, here in two segments,
//! device and host tier); the slots are the VRAM copy the resolve step keeps hot (Strata's
//! `kv_stream`, `src/kernels/cuda/kv_stream.cu`). P1 sizes, allocates and reports; the resolve
//! kernel that reads and writes them lands in P2.

use super::{Hparams, KV_BLOCK, KvTypes};

/// Resident tokens per layer the cache is never sized below. Two floors, the larger wins:
/// Strata's `qsa_kv_resident_min` (20,480 cells) and its resolve kernel's clock-sweep guard (one
/// sweep step looks at 1,024 consecutive slots and two threads must not see the same one). A
/// Legion slot is a whole `KV_BLOCK`-position block where Strata's page is 4 cells, so the
/// kernel's floor scales up with it: 1,024 × 64 tokens.
pub const KV_SLOT_CACHE_MIN_TOKENS: usize = 1024 * KV_BLOCK;

/// The residency map's control ints (Strata's `kKvCtlInts`: epoch, hand, misses of the last
/// call, overflow, then the u64 misses/lookups/calls counters at [4]/[6]/[8]).
pub const MAP_CTL_INTS: usize = 16;

/// Where a layer's `slot_map-{il}` arrays start and how long the tensor is (i32 elements):
/// the block → slot map over the pool's blocks, then five arrays per slot, the control ints,
/// and the two miss lists — Strata's `KvStreamMap` plus the `slot_gen` array of the design's
/// block-reuse check (docs §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapLayout {
    /// `n_blocks`: block → slot + 1, 0 not resident, `n_slots + 1` claimed by the running
    /// resolve (+1-biased: 0 is the empty state, so the pools' zero-initialisation at
    /// allocation is already correct and no init kernel runs).
    pub slot_of_block: usize,
    /// `n_blocks`: the block's write-through dirty bit (docs §4.7-3): 1 since the mirror last
    /// wrote the block, 0 since the resolve last loaded it — a resident block with the bit set
    /// may hold cells of an earlier life under the same block number, and the resolve takes it
    /// as a miss (a full-block reload) instead of a hit.
    pub blk_dirty: usize,
    /// `n_slots`: slot → block + 1, 0 free.
    pub slot_block: usize,
    /// `n_slots`: the resolve epoch that last used the slot.
    pub slot_stamp: usize,
    /// `n_slots`: the clock's reference bit.
    pub slot_ref: usize,
    /// `n_slots`: the load generation, incremented by every load (observability and the
    /// resolve's own bookkeeping).
    pub slot_gen: usize,
    /// [`MAP_CTL_INTS`].
    pub ctl: usize,
    /// `n_slots`: the running resolve's missed blocks.
    pub miss_block: usize,
    /// `n_slots`: the running resolve's victim slots.
    pub miss_slot: usize,
}

impl MapLayout {
    pub fn new(n_blocks: usize, n_slots: usize) -> Self {
        MapLayout {
            slot_of_block: 0,
            blk_dirty: n_blocks,
            slot_block: 2 * n_blocks,
            slot_stamp: 2 * n_blocks + n_slots,
            slot_ref: 2 * n_blocks + 2 * n_slots,
            slot_gen: 2 * n_blocks + 3 * n_slots,
            ctl: 2 * n_blocks + 4 * n_slots,
            miss_block: 2 * n_blocks + 4 * n_slots + MAP_CTL_INTS,
            miss_slot: 2 * n_blocks + 5 * n_slots + MAP_CTL_INTS,
        }
    }

    /// The `slot_map-{il}` tensor's length in i32 elements for `n_blocks` blocks and
    /// `n_slots` slots: the two per-block arrays, the four per-slot arrays, the control
    /// ints and the two miss lists — exactly [`Self::new`]'s offsets' end.
    pub fn len_with(n_blocks: usize, n_slots: usize) -> usize {
        2 * n_blocks + 6 * n_slots + MAP_CTL_INTS
    }

    /// The inverse of [`Self::len_with`]'s block term: the pool's block count from a map
    /// tensor's length and the slots' count (both known at every use: the slots from the
    /// slot tensor's cells, the length from the map tensor). The two block-sized arrays
    /// (`slot_of_block` and `blk_dirty`) are what the length has to be divided back through.
    pub fn blocks_of_len(map_len: usize, n_slots: usize) -> usize {
        map_len.saturating_sub(6 * n_slots + MAP_CTL_INTS) / 2
    }
}

/// The runtime bypass (docs §4.6, Strata's "a context of N cells or fewer is not
/// streamed"): while the pool's blocks in use fit the slot count, the cache machinery
/// (resolve, mirror) stands down and the attention reads the pools directly — a context
/// the region covers whole pays no mechanism tax at all. Hysteresis keeps a workload
/// sitting on the boundary from flapping: in at or under 90% of the slots for three
/// consecutive polls, out at or over 95% for three more.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct BypassState {
    in_streak: u32,
    out_streak: u32,
    on: bool,
}

impl BypassState {
    /// One stats poll's observation (`blocks_in_use` against `slots`): `true` while the
    /// bypass stands. A transition to `false` (back to streaming) is the caller's cue to
    /// invalidate the slots — they hold pre-bypass copies nobody refreshed.
    pub fn step(&mut self, blocks_in_use: usize, slots: usize) -> bool {
        if slots == 0 {
            return self.on;
        }
        if self.on {
            self.in_streak = 0;
            // Strictly over 95% counts toward standing down: exactly 95% still holds the
            // bypass (the tests pin this edge; the design doc's "≥95%" is ambiguous here).
            if blocks_in_use.saturating_mul(100) > slots.saturating_mul(95) {
                self.out_streak += 1;
            } else {
                self.out_streak = 0;
            }
            if self.out_streak >= 3 {
                self.on = false;
                self.out_streak = 0;
            }
        } else {
            self.out_streak = 0;
            if blocks_in_use.saturating_mul(10) <= slots.saturating_mul(9) {
                self.in_streak += 1;
            } else {
                self.in_streak = 0;
            }
            if self.in_streak >= 3 {
                self.on = true;
                self.in_streak = 0;
            }
        }
        self.on
    }

    /// Whether the bypass stands now.
    pub fn on(&self) -> bool {
        self.on
    }
}

/// What a pool's slot region holds: `n_slots` blocks per layer of `layers` (docs §4.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotCachePlan {
    /// Blocks (of `KV_BLOCK` positions) per layer — the slots.
    pub n_slots: usize,
    /// The layers with a slot region: the model's sparse-attention (indexer) layers this pool
    /// holds, none of them a ring or a compact cache.
    pub layers: Vec<usize>,
    /// Resident tokens per layer as sized (`n_slots × KV_BLOCK`, at least
    /// [`KV_SLOT_CACHE_MIN_TOKENS`]).
    pub tokens: usize,
}

/// The plan `--kv-slot-cache tokens` asks for over `n_layer` layers, `indexed(il)` saying which
/// are the sparse-attention ones that get slots. `None` for 0 (off) or a model with no indexed
/// layer; below [`KV_SLOT_CACHE_MIN_TOKENS`] the plan is raised to the minimum (the load path
/// logs the raise).
pub fn plan(
    tokens: usize,
    n_layer: usize,
    indexed: impl Fn(usize) -> bool,
) -> Option<SlotCachePlan> {
    if tokens == 0 {
        return None;
    }
    let layers: Vec<usize> = (0..n_layer).filter(|&il| indexed(il)).collect();
    if layers.is_empty() {
        return None;
    }
    let n_slots = tokens.max(KV_SLOT_CACHE_MIN_TOKENS) / KV_BLOCK;
    Some(SlotCachePlan {
        n_slots,
        layers,
        tokens: n_slots * KV_BLOCK,
    })
}

/// Bytes the plan's slot region takes over `hp`'s layers: one block of K and V per slot (no
/// indexer keys — those stay in VRAM with the pool, as Strata's indexer rows do), per layer.
/// Strata's sizing guard (kv_stream.hpp:86-87): `n_slots` must hold the distinct blocks of
/// one call, `n_q × (cap / page_size + 2)` — a call that cannot fit would overflow (the
/// claim goes back, the readers fall through to the pools). Our widest call is a verify
/// step: `spec_k + 1` tokens per sequence over `max_seqs` sequences, each selecting up to
/// `top_k` cells, so at most `tokens × (top_k / block + 2)` blocks. `top_k = 0`: no sparse
/// attention, no guard.
pub fn guard_tokens(tokens_per_step: usize, top_k: usize) -> usize {
    if top_k == 0 {
        return 0;
    }
    let blocks_per_token = top_k.div_ceil(KV_BLOCK) + 2;
    tokens_per_step
        .saturating_mul(blocks_per_token)
        .saturating_mul(KV_BLOCK)
}

pub fn slot_bytes(hp: &Hparams, types: KvTypes, plan: &SlotCachePlan) -> usize {
    // One block's bytes per layer — times the layers' slot count: every layer holds
    // `n_slots` blocks of the region, not one (the 696320 that read as 0.0 GiB was a
    // single block's worth over the ten layers).
    plan.layers
        .iter()
        .map(|&il| hp.kv_cell_bytes(il, types) * KV_BLOCK)
        .sum::<usize>()
        * plan.n_slots
}

/// How many of the fit's blocks ( [`block_bytes` `exec.kv_block_bytes()`-sized, over all the
/// layers a pool holds) the slot region's bytes are worth: the device segment gives up this many
/// blocks, and with them the host tier takes the same number (docs §4.2), so the pool still
/// holds every cell.
pub fn slot_blocks(block_bytes: usize, slot_bytes: usize) -> usize {
    slot_bytes.div_ceil(block_bytes.max(1))
}

#[cfg(test)]
mod tests;
