//! The bounded host expert tier (#37): routed experts of a plain GGUF on a discrete GPU whose
//! machine has less RAM than the experts take (a gaming PC).
//!
//! Without it every expert not in a VRAM slot sits in pinned host memory
//! ([`super::experts::ExpertResidency`]: `[VRAM slots | all the experts]`), which a 32 or 64 GB
//! machine cannot hold. With it a layer's tiered tensor is
//!
//! ```text
//! [ S VRAM slots | R pinned RAM slots | gap | staging: two sets of places ]
//! ```
//!
//! - The **RAM slots** hold the experts used last (least recently used out first,
//!   [`SlotCache`]); `R` comes from the memory the machine has ([`size`]). An expert a VRAM
//!   slot drops goes to a RAM slot, and the RAM copy of one a VRAM slot takes is dropped
//!   ([`HostTier::swap`]): the two tiers hold different experts.
//! - The **staging** part is one buffer a kind (up, gate, down) that every layer maps, also
//!   layers whose experts are of another size: a step that routes to more experts than the
//!   RAM slots hold (a prompt chunk) reads the rest into its places ([`stage_sets`]). The
//!   layers take its two sets in turn, so a big step reads the next layer's experts (those
//!   its last big step read) while this layer computes; [`stage_layout`] says where each
//!   layer's second set starts so that no layer's first set reaches another's second.
//! - Experts in neither are read from the GGUF, around the page cache (`O_DIRECT` through the
//!   SSD tier's readers, [`super::ssd_experts::io`]), as the step routes to them.
//!
//! The graph keeps the VRAM cache's lookup (`slot`, or `S + expert` for a miss) and its route
//! log; a fetch op ([`FETCH`]) after it turns every miss into the index of the RAM slot or
//! staging place that holds the expert, reading it first where needed. On CUDA the op copies
//! the ids to pinned memory, runs as a host function on the backend's stream (so the layer
//! before is done with the staging buffer and the matmuls after it see the bytes) and copies
//! the new ids back.
//!
//! The VRAM cache's own copies (its first fill and its swaps) take their bytes from a RAM slot
//! or, read first, from the expert's staging place ([`HostTier::sources`]).
//!
//! A long prompt lends the VRAM cache as without the tier; its big steps skip the fetch and
//! stage every layer's experts in VRAM from the RAM slots and, through the staging places,
//! from the checkpoint, read layers ahead ([`passes`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use crate::ggml::{BufferType, Context, ExternalOp, Tensor, external_params, ffi, types};
use crate::gguf::{FileRange, GgufFile};

use super::lookup_table::MemInfo;
use super::ssd_experts::KINDS;
use super::ssd_experts::cache::SlotCache;
use super::ssd_experts::io::{Group, Job, Pool, raw_pieces};

mod passes;
pub use passes::{PassGate, PassHook, PassRoute, PassSrc, release_arg, slot_learn, wait_arg};
mod refill;
pub use refill::{dup_refill, swap_overlap};

#[cfg(test)]
mod tests;

/// Experts' worth of room between the RAM slots and the staging part: the RAM slots' arena
/// piece ends on a mapping granule (2 MiB) past its tensor's padded end, and the staging
/// places start at the next whole expert after that.
pub const GAP: usize = 4;

/// Reader threads (an NVMe drive's queue; a decode step misses a few experts per layer).
const READERS: usize = 8;

/// Bytes a read of a small step takes at most ([`raw_pieces`]): an expert's three tensors
/// (about 1 MiB each) as twelve reads over the eight readers instead of three.
const READ_PIECE: u64 = 256 << 10;

/// [`READ_PIECE`], or `LEGION_DEBUG_TIER_READ_PIECE_KIB` (0: every tensor in one read, the way
/// before), for A/B runs.
fn read_piece() -> u64 {
    static PIECE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PIECE.get_or_init(|| {
        std::env::var("LEGION_DEBUG_TIER_READ_PIECE_KIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(READ_PIECE, |kib| kib << 10)
    })
}

/// Fewest RAM slots per layer worth running with: a full decode batch's experts of a few
/// sequences.
pub const MIN_SLOTS: usize = 32;

/// Staging places kept beyond the experts the RAM slots cannot hold: RAM slots that VRAM
/// swaps under way keep from a step.
const SPARE_PLACES: usize = 16;

/// Experts of a layer its VRAM slots hold at least, where the staging has two sets: a set
/// need not hold those. A layer with fewer runs its big steps without reads ahead.
const AHEAD_IN_VRAM: usize = 64;

/// A step of at least this many routed (token, expert) pairs per expert of a layer is a big
/// one (a prompt chunk): it routes to about every expert of every layer, and the next
/// layer's are read ahead.
const AHEAD_PAIRS_PER_EXPERT: usize = 8;

/// The staging part for `slots` RAM slots: `(places per set, sets)`. A step needs at most a
/// place for every expert the RAM slots cannot hold. Two sets, which the layers take in turn
/// so that a big step reads the next layer's experts while this one computes: each as big as
/// a big step's layer needs with its VRAM slots, together at least what any step needs and
/// at most a place per expert (a layer that needs more than its set takes the other too, and
/// the next layer is not read ahead).
pub(crate) fn stage_sets(n_expert: usize, slots: usize) -> (usize, usize) {
    let need = (n_expert.saturating_sub(slots) + SPARE_PLACES).min(n_expert);
    let places = need
        .saturating_sub(AHEAD_IN_VRAM)
        .min(n_expert / 2)
        .max(need.div_ceil(2))
        .max(1);
    (places, 2)
}

/// The staging buffers of layers whose experts differ in size (a mixed quantization): one
/// buffer per kind, which every layer maps behind its RAM slots and indexes with its own
/// expert size. `layers`: one expert's bytes per layer and kind; `places` a set, two sets.
/// Returns per layer the place index its second set starts at, and the buffers' bytes.
///
/// Layer A computes on one set while layer B's experts are read into the other, so no
/// layer's first set may share bytes with any layer's second: every first set starts within
/// [`GAP`] experts of the buffer's start (the layer's RAM slots end in the gap), or one
/// expert later ([`LayerMem::first`]), and a matmul of several tokens reads a little past the
/// last expert it multiplies ([`super::policy::expert_pad`]), into the place behind it. So a
/// second set starts past `GAP + 1 + places + 1` experts of every other size, and two places
/// past the first set's end among layers of one size: the place behind a set holds no layer's
/// experts, and [`Inner::zero_pads`] can zero its start. A model of one size has the two sets
/// back to back, as it always had: there the bytes behind an expert are another expert of the
/// same layout, or memory nothing wrote.
pub(crate) fn stage_layout(layers: &[[u64; 3]], places: usize) -> (Vec<usize>, [u64; 3]) {
    let room = if mixed(layers) { MIXED_ROOM } else { 0 };
    let second: Vec<usize> = layers
        .iter()
        .map(|l| {
            (0..3)
                .map(|k| {
                    let other = layers
                        .iter()
                        .map(|o| o[k])
                        .filter(|&b| b != l[k])
                        .max()
                        .unwrap_or(0);
                    (((GAP + places + room) as u64 * other).div_ceil(l[k].max(1)) as usize)
                        .max(places + room)
                })
                .max()
                .unwrap_or(places)
        })
        .collect();
    // A place past the last one stays inside the buffer (a matmul's reads past an expert).
    let bytes = [0, 1, 2].map(|k| {
        layers
            .iter()
            .zip(&second)
            .map(|(l, &s)| (GAP + s + places + 1) as u64 * l[k])
            .max()
            .unwrap_or(0)
    });
    (second, bytes)
}

/// Whether the layers' experts differ in size in some kind (a mixed quantization): then one
/// layer's staging places hold other layers' bytes between its steps.
pub(crate) fn mixed(layers: &[[u64; 3]]) -> bool {
    layers.windows(2).any(|w| w[0] != w[1])
}

/// The places [`stage_layout`] leaves free in a mixed model: one a first set may start later
/// ([`LayerMem::first`]) and the one behind it.
const MIXED_ROOM: usize = 2;

/// Fetches between two reports.
const REPORT_EVERY: u64 = 48 * 256;

/// Host memory kept free beside the tier: at least this much ...
const MARGIN_MIN: u64 = 8 << 30;
/// ... or a tenth of the machine's, if more.
const MARGIN_SHARE: u64 = 10;
/// A machine too small for [`MARGIN_MIN`] to be a sixth of its memory (under 48 GiB) keeps
/// that sixth free instead, and never less than this.
const MARGIN_SMALL_SHARE: u64 = 6;
const MARGIN_FLOOR: u64 = 4 << 30;

/// The host memory kept free beside the tier on a machine with `total` bytes: what is
/// available when the tier is sized already leaves out what the desktop holds, so this is
/// only room to grow into, and the tier's memory is pinned and cannot give way. A 32 GiB
/// machine keeps 5.3 GiB (2.7 GiB more for RAM slots than with 8: about 19 slots a layer of
/// Qwen3.8-Flash-Next, a quarter more), a 24 GiB one 4 GiB, from 48 GiB on it is 8 GiB as
/// before and a tenth of the memory past 80 GiB.
pub(crate) fn margin(total: u64) -> u64 {
    (total / MARGIN_SMALL_SHARE)
        .clamp(MARGIN_FLOOR, MARGIN_MIN)
        .max(total / MARGIN_SHARE)
}

/// The direct n-gram tier's row cache at most ([`super::lookup_table`]'s default cap).
const TABLE_CACHE: u64 = 4 << 30;

/// The direct n-gram tier's row cache beside a bounded tier: the RAM slots are worth more. With
/// one RTX 4090 at 32 GB (#37) 1 GiB instead of [`TABLE_CACHE`] gave 22 more slots a layer and
/// +10% decode, +6-8% prefill; the table's cache hit rate did not change (83%).
const BOUNDED_TABLE_CACHE: u64 = 1 << 30;

/// The direct n-gram tier's row cache beside a bounded tier ([`Table::cache`]):
/// [`BOUNDED_TABLE_CACHE`], or `LEGION_DEBUG_TIER_NGRAM_MIB` (A/B runs, `docs/debug-env.md`).
pub fn bounded_table_cache() -> u64 {
    std::env::var("LEGION_DEBUG_TIER_NGRAM_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(BOUNDED_TABLE_CACHE, |mib| mib << 20)
}

/// The n-gram table beside the experts, for [`size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table {
    pub bytes: u64,
    /// The row cache a direct table keeps beside a bounded tier ([`bounded_table_cache`]);
    /// whether the experts fit whole is decided with [`TABLE_CACHE`] all the same.
    pub cache: u64,
    /// `--ngram-io ram` or `mmap`: the table is in RAM whole whatever the experts get.
    pub in_ram: bool,
    /// `--ngram-io direct`: never in RAM whole.
    pub direct: bool,
}

/// What [`size`] decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sizing {
    /// Every expert fits in host memory: no tier, the load is as without this module.
    Whole,
    /// The tier with this many RAM slots per layer.
    Bounded(Plan),
    /// Not even [`MIN_SLOTS`] per layer fit.
    TooSmall(Plan),
}

/// The tier's memory, as planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// RAM slots per layer.
    pub slots: usize,
    /// Staging places per set, and the sets ([`stage_sets`]).
    pub places: usize,
    pub sets: usize,
    /// Their bytes over all layers.
    pub slot_bytes: u64,
    /// The staging buffer's bytes.
    pub stage_bytes: u64,
    /// What was kept free: the margin, the n-gram table's share and the KV spill.
    pub margin: u64,
    pub table: u64,
    pub kv_spill: u64,
    /// The memory the plan was made against.
    pub available: u64,
}

/// The pinned host memory the routed experts get on a machine with `mem`: what is available
/// less a margin ([`margin`]), the n-gram table's share and
/// `kv_spill` (host memory the KV cache may take). `layers`: one expert's bytes per layer and
/// kind ([`expert_bytes`]; the layers' types may differ), the experts whole taking `n_expert`
/// of each; the staging buffers are [`stage_layout`]'s.
///
/// The table and the experts are decided together: when both fit whole, or the experts fit
/// beside the table's direct tier (its row cache), nothing changes ([`Sizing::Whole`]: the
/// table's own `auto` then picks ram or direct as before). Otherwise the table reads direct and
/// the experts get RAM slots from what is left.
pub fn size(
    mem: MemInfo,
    layers: &[[u64; 3]],
    n_expert: usize,
    table: Option<Table>,
    kv_spill: u64,
) -> Sizing {
    let per_slot: u64 = layers.iter().flatten().sum();
    let margin = margin(mem.total);
    let room = mem.available.saturating_sub(margin + kv_spill);
    let all = per_slot * n_expert as u64;
    // What the table takes at least: all of it when asked for in RAM, else its row cache.
    let table_min = table.map_or(0, |t| {
        if t.in_ram {
            t.bytes
        } else {
            TABLE_CACHE.min(t.bytes)
        }
    });
    if room >= all + table_min {
        return Sizing::Whole;
    }
    // Beside a bounded tier a direct table keeps the row cache it is given ([`Table::cache`]).
    let table_min = table.map_or(0, |t| {
        if t.in_ram {
            t.bytes
        } else {
            t.cache.min(t.bytes)
        }
    });
    // The most slots that fit with the staging they leave to do ([`stage_sets`]).
    let left = room.saturating_sub(table_min);
    let stage = |slots: usize| {
        let (places, _) = stage_sets(n_expert, slots);
        stage_layout(layers, places).1.iter().sum::<u64>()
    };
    let mut slots = ((left / per_slot.max(1)) as usize).min(n_expert);
    while slots > 0 && slots as u64 * per_slot + stage(slots) > left {
        slots -= 1;
    }
    let stage_bytes = stage(slots);
    let (places, sets) = stage_sets(n_expert, slots);
    let plan = Plan {
        slots,
        places,
        sets,
        slot_bytes: slots as u64 * per_slot,
        stage_bytes,
        margin,
        table: table_min,
        kv_spill,
        available: mem.available,
    };
    if slots < MIN_SLOTS {
        Sizing::TooSmall(plan)
    } else {
        Sizing::Bounded(plan)
    }
}

/// A debug cap for emulating a smaller machine (`LEGION_DEBUG_HOST_MEM_GIB`, see
/// `docs/debug-env.md`): the tier is sized as on a machine with that much memory, all of it
/// available, or as `total:available` says (a 32 GB machine has some 27 GiB available: "32:27"
/// gives it its own margin, "27" the smaller one of a 27 GiB machine). Not a tuning knob: real
/// machines are sized from `/proc/meminfo` within the process's cgroup limit and cpuset
/// ([`MemInfo::read`]). The cap stands in for both: it is taken against the machine's
/// available memory alone (a cap with a cgroup limit as tight sizes as it did before).
pub fn mem_info() -> MemInfo {
    match std::env::var("LEGION_DEBUG_HOST_MEM_GIB")
        .ok()
        .and_then(|v| debug_mem(&v))
    {
        Some((total, available)) => MemInfo {
            total,
            available: available.min(MemInfo::read_host().available.max(1)),
        },
        None => MemInfo::read(),
    }
}

/// [`mem_info`]'s debug value as `(total, available)` bytes: `"<GiB>"` (both) or
/// `"<total GiB>:<available GiB>"`; `None` when it is neither (or not positive, or more is
/// available than there is).
pub(crate) fn debug_mem(v: &str) -> Option<(u64, u64)> {
    let gib = |s: &str| {
        s.trim()
            .parse::<f64>()
            .ok()
            .filter(|g| *g > 0.0 && g.is_finite())
            .map(|g| (g * (1u64 << 30) as f64) as u64)
    };
    match v.split_once(':') {
        Some((t, a)) => gib(t).zip(gib(a)).filter(|(t, a)| a <= t),
        None => gib(v).map(|b| (b, b)),
    }
}

/// The routed expert tensors of layers `0..n_layer`, when every one is a plain range of the
/// GGUF with `n_expert` experts last (no per-expert scales): `[up, gate, down]` per layer.
pub fn sources(
    gguf: &GgufFile,
    n_layer: usize,
    n_expert: usize,
) -> Option<Vec<[crate::gguf::TensorInfo; 3]>> {
    (0..n_layer)
        .map(|il| {
            let one = |k: &str| {
                let name = format!("blk.{il}.{k}.weight");
                let scale = format!("blk.{il}.{k}.scale");
                let t = gguf.tensor(&name)?;
                (gguf.recipe(&name).is_none()
                    && gguf.tensor(&scale).is_none()
                    && t.shape.len() == 3
                    && t.shape[2] == n_expert as u64
                    && t.size.is_multiple_of(n_expert as u64))
                .then_some(t)
            };
            Some([one(KINDS[0])?, one(KINDS[1])?, one(KINDS[2])?])
        })
        .collect()
}

/// The bytes of layer `il`'s routed experts in `gguf` (0 when it has none): an MTP head's
/// layer, past the `n_layer` layers of [`sources`]. The tier does not hold it: its experts
/// load whole into the pinned host arena beside the tier's memory, so the memory plan is
/// made against what they leave ([`beside`]).
pub fn head_expert_bytes(gguf: &GgufFile, il: usize) -> u64 {
    KINDS
        .iter()
        .filter_map(|k| gguf.tensor(&format!("blk.{il}.{k}.weight")))
        .map(|t| t.size)
        .sum()
}

/// `mem` less `bytes` of host memory that loads beside the tier ([`head_expert_bytes`]): what
/// [`size`] plans against.
pub fn beside(mem: MemInfo, bytes: u64) -> MemInfo {
    MemInfo {
        available: mem.available.saturating_sub(bytes),
        ..mem
    }
}

/// The names [`sources`]' tensors have: left out of the weights' load.
pub fn skipped_tensors(n_layer: usize) -> Vec<String> {
    (0..n_layer)
        .flat_map(|il| KINDS.map(|k| format!("blk.{il}.{k}.weight")))
        .collect()
}

/// The tier's counters since the load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostStats {
    /// Routed (token, expert) pairs by where the step found the expert.
    pub vram_pairs: u64,
    pub ram_pairs: u64,
    pub ssd_pairs: u64,
    /// Experts read into a RAM slot, and into the staging buffer.
    pub ram_loads: u64,
    pub stage_loads: u64,
    /// Experts big steps read into the staging buffer a layer ahead.
    pub ahead_loads: u64,
    /// Experts a VRAM slot dropped that went to a RAM slot.
    pub write_backs: u64,
    /// Bytes read from the GGUF (steps and the VRAM cache's copies).
    pub read_bytes: u64,
    /// Time steps waited in the fetch.
    pub fetch_ns: u64,
    pub fetches: u64,
}

#[derive(Default)]
struct Counters {
    vram_pairs: AtomicU64,
    ram_pairs: AtomicU64,
    ssd_pairs: AtomicU64,
    ram_loads: AtomicU64,
    stage_loads: AtomicU64,
    ahead_loads: AtomicU64,
    write_backs: AtomicU64,
    fetch_ns: AtomicU64,
    fetches: AtomicU64,
    /// Fetches whose reads landed in the SwiGLU op ([`Landing`]), and the time it waited.
    landed: AtomicU64,
    land_ns: AtomicU64,
    /// Experts read into RAM slots that held copies of VRAM experts ([`refill`]).
    dup_refills: AtomicU64,
    /// VRAM swaps' new experts read in the background ([`HostTier::read_for_swap`]).
    swap_reads: AtomicU64,
}

struct LayerMem {
    /// The layer's expert tensors in the GGUF, whole.
    src: [FileRange; 3],
    /// Host addresses of the RAM slots.
    ram: [usize; 3],
    /// One expert's bytes, per kind.
    bytes: [usize; 3],
    /// Host address of expert 0's staging place, per kind.
    stage: [usize; 3],
    /// The place index the layer's second set starts at ([`stage_layout`]).
    second: usize,
    /// The place index its first set starts at: 0, or 1 in a mixed model where place 0 would
    /// start within the first bytes of the staging buffer, which stay zero (a matmul reads
    /// them behind a layer's last RAM slot when that ends at the buffer's start).
    first: usize,
    /// Per kind, the bytes a matmul may read behind an expert ([`super::policy::expert_pad`]).
    pad: [usize; 3],
}

struct Inner {
    n_expert: usize,
    /// RAM slots per layer.
    slots: usize,
    /// Staging places per set, and the sets ([`stage_sets`]): layer `il`'s steps take set
    /// `il % sets` first.
    places: usize,
    sets: usize,
    /// The layers' experts differ in size ([`mixed`]): [`Self::zero_pads`] has work.
    mixed: bool,
    layers: Vec<LayerMem>,
    /// Pinned ids in and out of the fetch (CUDA), `cap` ids each.
    xchg: Option<(usize, usize)>,
    cap: usize,
    pool: Pool,
    state: Mutex<State>,
    /// The staged prompt pass whose reads are under way ([`HostTier::stage_pass`]).
    pass: Mutex<Option<passes::Running>>,
    /// A decode step's reads its fetch left running ([`Landing`]).
    landing: Mutex<Option<Landing>>,
    /// `(layer, slot)`: RAM slots whose reads failed after their caches named the new expert
    /// ([`Self::land`]); [`Self::settle_into`] empties them.
    lost: Mutex<Vec<(usize, usize)>>,
    counts: Counters,
}

/// The reads of a small step's fetch whose layer computes its other experts meanwhile (#37
/// round 35, [`defer_reads`]): the fetch returns with the ids, the layer's shared expert, its
/// VRAM experts and the CPU share's RAM-slot experts start, and the SwiGLU op waits for these
/// reads ([`land`]) before it launches the host experts' pairs; the share's pool waits for
/// them only for an expert they write ([`await_reads`]).
struct Landing {
    layer: usize,
    group: Arc<Group>,
    /// The indices past the VRAM slots (RAM slots and staging places) the reads write.
    at: Vec<usize>,
    /// The step's index of every expert ([`Inner::zero_pads`] once the reads are done).
    index: Vec<usize>,
}

/// The RAM slots of every layer, and the VRAM swaps whose copies are under way.
struct State {
    caches: Vec<SlotCache>,
    /// Batches of swaps ([`HostTier::swap`], closed by [`HostTier::swaps_queued`]), oldest
    /// first: one per [`HostTier::swaps_landed`].
    flights: VecDeque<Vec<Flight>>,
    /// The batch being queued.
    open: Vec<Flight>,
    /// Per layer, the experts the VRAM cache took ([`HostTier::sources`], [`HostTier::swap`])
    /// and has not dropped: a read ahead leaves them out.
    in_vram: Vec<Vec<bool>>,
    /// Per layer, the experts its last big step read from the checkpoint: what the next big
    /// step's read ahead takes (prompts route alike from chunk to chunk).
    last_big: Vec<Vec<usize>>,
    /// The read ahead under way, if any.
    ahead: Option<Ahead>,
    /// Per layer, the reads under way into RAM slots that held copies of VRAM experts
    /// ([`HostTier::refill_dups`]).
    refills: Vec<Vec<refill::Refill>>,
}

/// Experts of a layer being read into staging places ahead of the big step that is one layer
/// before it.
struct Ahead {
    layer: usize,
    group: Arc<Group>,
    /// `(expert, place)`.
    at: Vec<(usize, usize)>,
}

/// The experts a big step's read ahead takes for a layer: those its last big step read
/// (`last`) that are still in no VRAM slot (`in_vram`) and no RAM slot of `cache`, as many as
/// a set has `places`.
pub(crate) fn plan_ahead(
    cache: &SlotCache,
    in_vram: &[bool],
    last: &[usize],
    places: usize,
) -> Vec<usize> {
    last.iter()
        .copied()
        .filter(|&e| !in_vram[e] && cache.slot(e).is_none())
        .take(places)
        .collect()
}

/// Gives the experts a step stages their places: `taken` places of the step's own set (`set`
/// of `sets`, `places` each) hold experts read ahead; the others follow there, then in the
/// other sets from their first place. `None`: more experts than places. Returns the places
/// and whether another set was used (its places then hold this step's experts: no read ahead
/// into it).
pub(crate) fn assign_places(
    n: usize,
    set: usize,
    sets: usize,
    places: usize,
    taken: usize,
) -> Option<(Vec<usize>, bool)> {
    let own = places.saturating_sub(taken);
    if n > own + (sets - 1) * places {
        return None;
    }
    let at = (0..n)
        .map(|i| {
            if i < own {
                set * places + taken + i
            } else {
                let j = i - own;
                ((set + 1 + j / places) % sets) * places + j % places
            }
        })
        .collect();
    Some((at, n > own))
}

/// One VRAM swap's RAM slots while its copies are under way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Flight {
    pub layer: usize,
    /// The RAM slot the new expert's bytes are copied from (pinned; emptied when it lands:
    /// the expert is in VRAM then).
    pub from: Option<usize>,
    /// The expert the VRAM slot dropped and the RAM slot its bytes are copied to (reserved;
    /// the expert's when it lands).
    pub back: Option<(usize, usize)>,
}

/// Where a VRAM swap takes and leaves its experts ([`HostTier::swap`]), as indices past the
/// layer's VRAM slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapAt {
    /// The new expert's bytes: its RAM slot, or its staging place (read first).
    pub src: usize,
    /// The RAM slot the dropped expert's bytes go to, before the slot is overwritten.
    pub back: Option<usize>,
    /// `src` is a staging place: its bytes only stay until the next step or swap, so the
    /// copy must be done by then.
    pub staged: bool,
}

/// Plans one VRAM swap in a layer's RAM slots `cache`: `new` comes from its RAM slot (pinned
/// until the swap lands), `old` (what the VRAM slot held) goes to a reserved RAM slot unless
/// a RAM slot holds it already. The swap's [`Flight`] of layer `il`.
pub(crate) fn plan_swap(
    cache: &mut SlotCache,
    il: usize,
    new: usize,
    old: Option<usize>,
) -> Flight {
    let from = cache.slot(new);
    if let Some(r) = from {
        cache.pin(r, true);
    }
    let back = old
        .filter(|&o| cache.slot(o).is_none())
        .and_then(|o| cache.reserve().map(|s| (o, s)));
    Flight {
        layer: il,
        from,
        back,
    }
}

/// A swap's copies are done: the new expert leaves its RAM slot (it is in VRAM), the dropped
/// one takes the slot its bytes went to (unless a step read it into another meanwhile).
pub(crate) fn land_swap(cache: &mut SlotCache, f: &Flight) {
    if let Some(r) = f.from {
        cache.drop_slot(r);
    }
    if let Some((o, d)) = f.back {
        if cache.slot(o).is_some() {
            cache.drop_slot(d);
        } else {
            cache.put(o, d);
        }
    }
}

// SAFETY: the addresses point into host buffers the owning `HostTier` keeps alive; every write
// through them is ordered by the state lock and the backend's stream.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

static REGISTRY: Mutex<Vec<Option<Arc<Inner>>>> = Mutex::new(Vec::new());
/// The live tiers, for [`HostTier::of`].
static TIERS: Mutex<Vec<Weak<HostTier>>> = Mutex::new(Vec::new());

fn lookup(id: i32) -> Arc<Inner> {
    REGISTRY.lock().unwrap()[id as usize]
        .clone()
        .expect("a live host expert tier")
}

/// The tier of one model.
pub struct HostTier {
    inner: Arc<Inner>,
    id: i32,
    plan: Plan,
    /// The RAM slot tensors (named as the model's expert tensors), the staging tensors and the
    /// exchange buffers. Last: dropped after the readers.
    ctx: Context,
}

// SAFETY: the context's tensors are made once in `new` and only read after; their bytes are
// written through `Inner`'s addresses (see there).
unsafe impl Send for HostTier {}
unsafe impl Sync for HostTier {}

impl HostTier {
    /// The tier over `srcs` ([`sources`]) with `plan.slots` RAM slots per layer, its memory in
    /// `buft` (a pinned host arena the GPU maps), `max_tokens` the biggest step.
    pub fn new(
        gguf: &GgufFile,
        srcs: &[[crate::gguf::TensorInfo; 3]],
        n_expert: usize,
        n_used: usize,
        plan: Plan,
        buft: BufferType,
        max_tokens: usize,
    ) -> Result<Arc<Self>, String> {
        if srcs.is_empty() {
            return Err("no MoE layers".into());
        }
        let slots = plan.slots;
        if plan.places == 0 || plan.sets != 2 {
            return Err("the host expert tier needs staging places".into());
        }
        // One staging tensor per kind, shared by every layer whatever its experts' type (a
        // mixed quantization): as many experts of the kind's biggest type as hold
        // [`stage_layout`]'s bytes.
        let sizes = expert_bytes(srcs, n_expert);
        let (second, stage_bytes) = stage_layout(&sizes, plan.places);
        let biggest = [0, 1, 2].map(|k| {
            (0..srcs.len())
                .max_by_key(|&il| (sizes[il][k], std::cmp::Reverse(il)))
                .unwrap_or(0)
        });
        let ctx = Context::new(srcs.len() * 3 + 3 + 2, 0);
        let shape = |t: &crate::gguf::TensorInfo, n: usize| {
            [t.shape[0] as i64, t.shape[1] as i64, n as i64]
        };
        for (il, l) in srcs.iter().enumerate() {
            for (k, kind) in KINDS.iter().enumerate() {
                ctx.new_tensor(l[k].ggml_type, &shape(&l[k], slots))
                    .named(&format!("blk.{il}.{kind}.weight"));
            }
        }
        for (k, &il) in biggest.iter().enumerate() {
            let t = &srcs[il][k];
            let n = stage_bytes[k].div_ceil(sizes[il][k].max(1)) as usize;
            ctx.new_tensor(t.ggml_type, &shape(t, n))
                .named(&format!("host_tier.stage.{k}"));
        }
        let cap = n_used * max_tokens.max(1);
        ctx.new_tensor(types::I32, &[cap as i64])
            .named("host_tier.ids_in");
        ctx.new_tensor(types::I32, &[cap as i64])
            .named("host_tier.ids_out");
        ctx.alloc_tensors(buft)
            .map_err(|e| format!("host expert tier: {e}"))?;
        let t = |name: &str| ctx.tensor(name).expect("tier tensor");
        let addr = |name: &str| -> usize {
            // SAFETY: an allocated tensor of this context, in host memory.
            unsafe { (*t(name).raw()).data as usize }
        };
        let is_mixed = mixed(&sizes);
        let pads: Vec<[usize; 3]> = srcs
            .iter()
            .zip(&sizes)
            .map(|(l, b)| {
                [0, 1, 2].map(|k| {
                    let (values, rows) = (l[k].shape[0] as usize, l[k].shape[1] as usize);
                    super::policy::expert_pad(b[k] as usize / rows.max(1), values)
                })
            })
            .collect();
        // A mixed model: the first bytes of each staging buffer, as many as any layer's matmul
        // reads behind its last RAM slot, are no layer's place and stay zero.
        let head = [0, 1, 2].map(|k| {
            let most = pads.iter().map(|p| p[k]).max().unwrap_or(0);
            if is_mixed { most } else { 0 }
        });
        for (k, &n) in head.iter().enumerate() {
            // SAFETY: the start of the staging tensor just allocated in host memory, which holds
            // more than a place.
            unsafe {
                std::ptr::write_bytes(addr(&format!("host_tier.stage.{k}")) as *mut u8, 0, n)
            };
        }
        let mut layers = Vec::with_capacity(srcs.len());
        for (il, l) in srcs.iter().enumerate() {
            let bytes = [0, 1, 2].map(|k| (l[k].size / n_expert as u64) as usize);
            // A staging place's index past the VRAM slots is `slots + GAP + place`: its bytes
            // start that many experts after the RAM slots' start, of which the RAM tensor's own
            // pieces cover `span`.
            let mut stage = [0usize; 3];
            let mut first = 0;
            for (k, kind) in KINDS.iter().enumerate() {
                let ram = t(&format!("blk.{il}.{kind}.weight"));
                let name = format!("host_tier.stage.{k}");
                let (span, tail_span) = spans(ram, t(&name))?;
                let at = ((slots + GAP) * bytes[k])
                    .checked_sub(span)
                    .ok_or("the RAM slots' piece runs past the gap")?;
                if at < head[k] {
                    first = 1;
                }
                // The last place's bytes and a matmul's reads past them stay inside the buffer.
                if at + (second[il] + plan.places + 1) * bytes[k] > tail_span {
                    return Err("the staging buffer is too short".into());
                }
                stage[k] = addr(&name) + at;
            }
            layers.push(LayerMem {
                src: [0, 1, 2].map(|k| FileRange {
                    file: l[k].file_index,
                    offset: l[k].offset,
                    len: l[k].size,
                }),
                ram: [0, 1, 2].map(|k| addr(&format!("blk.{il}.{}.weight", KINDS[k]))),
                bytes,
                stage,
                second: second[il],
                first,
                pad: pads[il],
            });
        }
        let cuda = cfg!(feature = "cuda") && !buft.is_plain_cpu();
        let xchg = cuda.then(|| (addr("host_tier.ids_in"), addr("host_tier.ids_out")));
        let files: Vec<std::path::PathBuf> = gguf.shard_paths().map(|p| p.to_path_buf()).collect();
        let pool = Pool::new(&files, READERS, true)?;
        let inner = Arc::new(Inner {
            n_expert,
            slots,
            places: plan.places,
            sets: plan.sets,
            mixed: is_mixed,
            state: Mutex::new(State {
                caches: vec![SlotCache::new(n_expert, slots); layers.len()],
                flights: VecDeque::new(),
                open: Vec::new(),
                in_vram: vec![vec![false; n_expert]; layers.len()],
                last_big: vec![Vec::new(); layers.len()],
                ahead: None,
                refills: (0..layers.len()).map(|_| Vec::new()).collect(),
            }),
            layers,
            xchg,
            cap,
            pool,
            pass: Mutex::new(None),
            landing: Mutex::new(None),
            lost: Mutex::new(Vec::new()),
            counts: Counters::default(),
        });
        let id = {
            let mut r = REGISTRY.lock().unwrap();
            r.push(Some(inner.clone()));
            (r.len() - 1) as i32
        };
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        tracing::info!(
            layers = srcs.len(),
            ram_slots_per_layer = slots,
            experts = n_expert,
            ram_gib = gib(plan.slot_bytes),
            staging_gib = gib(plan.stage_bytes),
            direct = inner.pool.direct(),
            "host expert tier: experts in no VRAM or RAM slot are read from the GGUF"
        );
        let me = Arc::new(Self {
            inner,
            id,
            plan,
            ctx,
        });
        let mut tiers = TIERS.lock().unwrap();
        tiers.retain(|w| w.strong_count() > 0);
        tiers.push(Arc::downgrade(&me));
        Ok(me)
    }

    /// The tier `host` is a RAM slot tensor of, with its layer.
    pub fn of(host: Tensor<'_>) -> Option<(Arc<Self>, usize)> {
        // SAFETY: reading the data pointer of a live tensor.
        let data = unsafe { (*host.raw()).data as usize };
        if data == 0 {
            return None;
        }
        let tiers = TIERS.lock().unwrap();
        tiers.iter().filter_map(Weak::upgrade).find_map(|t| {
            let il = t.inner.layers.iter().position(|l| l.ram.contains(&data))?;
            Some((t, il))
        })
    }

    /// The tensor `name` of the tier: a layer's RAM slots under the model's name for its
    /// experts (`blk.N.ffn_*_exps.weight`).
    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        name.starts_with("blk.")
            .then(|| self.ctx.tensor(name))
            .flatten()
    }

    /// The staging tensor of expert kind `k`, which every layer maps.
    pub fn stage_tensor(&self, k: usize) -> Tensor<'_> {
        self.ctx
            .tensor(&format!("host_tier.stage.{k}"))
            .expect("staging tensor")
    }

    /// RAM slots per layer.
    pub fn slots(&self) -> usize {
        self.inner.slots
    }

    /// The experts of layer `il`'s tiered tensor past its VRAM slots: RAM slots, the gap and
    /// the staging places (its second set where [`stage_layout`] puts it).
    pub fn n_host(&self, il: usize) -> usize {
        self.inner.n_host(il)
    }

    /// The staging places: the most experts one [`Self::sources`] call can read.
    pub fn places(&self) -> usize {
        self.inner.places * self.inner.sets
    }

    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// `ids` (I32 `[n_used, n]`: a VRAM slot below `n_slots`, or `n_slots + expert`) as the
    /// indices the matmuls read, after the reads that takes.
    pub fn fetch<'a>(
        &self,
        ctx: &'a Context,
        il: usize,
        ids: Tensor<'a>,
        n_slots: usize,
    ) -> Result<Tensor<'a>, String> {
        let [n_used, n_tok, _, _] = ids.ne();
        let pairs = (n_used * n_tok) as usize;
        if self.inner.xchg.is_some() && pairs > self.inner.cap {
            return Err(format!(
                "a step of {n_tok} tokens: the host expert tier takes at most {}",
                self.inner.cap / n_used.max(1) as usize
            ));
        }
        let ids = if ids.is_contiguous() {
            ids
        } else {
            ctx.cont(ids)
        };
        Ok(ctx.external_with(
            &FETCH,
            types::I32,
            ids.ne(),
            &[ids],
            &[self.id, il as i32, n_slots as i32],
        ))
    }

    /// Where the VRAM cache copies `experts` of layer `il` from, as indices past the layer's
    /// VRAM slots: an expert's RAM slot, or its staging place, read first. The bytes stay
    /// until the next step or the next call: the copies must be done by then.
    pub fn sources(&self, il: usize, experts: &[u32]) -> Result<Vec<usize>, String> {
        self.inner.sources(il, experts)
    }

    /// [`Self::sources`] for a refill's RAM fill whose copies run while steps do (#37 round
    /// 28): the RAM slots of `experts` of layer `il` (indices past its VRAM slots), each
    /// pinned until [`Self::unpin`] (its expert stays there after, as with [`Self::sources`]);
    /// None for an expert not in RAM now (nothing pinned: the caller copies it with
    /// [`Self::sources`]).
    pub fn pin_fills(&self, il: usize, experts: &[u32]) -> Result<Vec<Option<usize>>, String> {
        let mut st = self.inner.state.lock().unwrap();
        let st = &mut *st;
        self.inner.take_ahead(st, None)?;
        Ok(experts
            .iter()
            .map(|&e| {
                let s = st.caches[il].slot(e as usize)?;
                st.caches[il].pin(s, true);
                st.in_vram[il][e as usize] = true;
                Some(s)
            })
            .collect())
    }

    /// The copies out of RAM slots `slots` of layer `il` that [`Self::pin_fills`] pinned are
    /// done.
    pub fn unpin(&self, il: usize, slots: &[usize]) {
        let mut st = self.inner.state.lock().unwrap();
        for &s in slots {
            st.caches[il].pin(s, false);
        }
    }

    /// A VRAM slot of layer `il` swaps `old` (what it held, if anything) for `new`: where
    /// the copies go. The caller queues, in this order, the slot's bytes to
    /// [`SwapAt::back`] and [`SwapAt::src`]'s to the slot, then closes its batch of swaps
    /// with [`Self::swaps_queued`] and tells when the batch's copies are done
    /// ([`Self::swaps_landed`], batches in order). Until then the RAM slots involved are
    /// pinned: `new` reads from its RAM slot, `old` from the checkpoint if a step wants it.
    /// So an expert a VRAM slot drops stays in RAM, and RAM holds no copy of an expert that
    /// is in VRAM: the two tiers hold different experts.
    pub fn swap(&self, il: usize, new: u32, old: Option<u32>) -> Result<SwapAt, String> {
        self.inner.swap(il, new as usize, old.map(|o| o as usize))
    }

    /// Closes the batch of [`Self::swap`]s queued since the last call.
    pub fn swaps_queued(&self) {
        self.inner.swaps_queued();
    }

    /// The routing heat of `layers`' experts (`(layer, per expert)`, the VRAM cache's own
    /// decayed counts) as of the step just learned: their RAM slots give up the coldest
    /// expert first from now on ([`SlotCache::set_heat`]), not the least recently used. An
    /// expert a VRAM slot holds counts as cold: no step reads its RAM copy (one the refill
    /// after a long prompt left), so that slot goes first.
    pub fn set_heat<'a>(&self, layers: impl Iterator<Item = (usize, &'a [f32])>) {
        let mut st = self.inner.state.lock().unwrap();
        let st = &mut *st;
        let mut cold = Vec::new();
        for (il, heat) in layers {
            cold.clear();
            cold.extend(
                heat.iter()
                    .zip(&st.in_vram[il])
                    .map(|(&h, &v)| if v { 0.0 } else { h }),
            );
            st.caches[il].set_heat(&cold);
        }
    }

    /// At load: reads `experts` of layer `il` (best first, none of them in a VRAM slot) from
    /// the checkpoint into the layer's empty RAM slots, as many as there are. Returns how many
    /// were read.
    pub fn prefill(&self, il: usize, experts: &[u32]) -> Result<usize, String> {
        let inner = &self.inner;
        let mut st = inner.state.lock().unwrap();
        let st = &mut *st;
        inner.take_ahead(st, None)?;
        let want: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
        let loads = plan_prefill(&mut st.caches[il], &want);
        let jobs: Vec<Job> = loads
            .iter()
            .flat_map(|&(e, s)| inner.reads(il, e, To::Slot(s)))
            .collect();
        if let Err(e) = inner.pool.run(jobs) {
            // The slots took the experts before their reads: empty again.
            for &(_, s) in &loads {
                st.caches[il].drop_slot(s);
            }
            return Err(e);
        }
        Ok(loads.len())
    }

    /// The oldest batch's copies are done.
    pub fn swaps_landed(&self) {
        self.inner.swaps_landed();
    }

    pub fn stats(&self) -> HostStats {
        let c = &self.inner.counts;
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        HostStats {
            vram_pairs: l(&c.vram_pairs),
            ram_pairs: l(&c.ram_pairs),
            ssd_pairs: l(&c.ssd_pairs),
            ram_loads: l(&c.ram_loads),
            stage_loads: l(&c.stage_loads),
            ahead_loads: l(&c.ahead_loads),
            write_backs: l(&c.write_backs),
            read_bytes: self.inner.pool.bytes_read(),
            fetch_ns: l(&c.fetch_ns),
            fetches: l(&c.fetches),
        }
    }
}

impl Drop for HostTier {
    fn drop(&mut self) {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.inner.cancel_refills(&mut st);
        }
        self.inner.settle();
        self.inner.report();
        REGISTRY.lock().unwrap()[self.id as usize] = None;
    }
}

/// One expert's bytes per layer of `srcs` and kind: what [`size`] counts in.
pub fn expert_bytes(srcs: &[[crate::gguf::TensorInfo; 3]], n_expert: usize) -> Vec<[u64; 3]> {
    srcs.iter()
        .map(|l| [0, 1, 2].map(|k| l[k].size / n_expert as u64))
        .collect()
}

/// The bytes a tiered range maps for the RAM slot tensor `ram` and the staging tensor `tail`.
fn spans(ram: Tensor<'_>, tail: Tensor<'_>) -> Result<(usize, usize), String> {
    #[cfg(feature = "cuda")]
    {
        super::cuda::arena_span(ram)
            .zip(super::cuda::arena_span(tail))
            .ok_or_else(|| "the host expert tier needs a pinned host arena".to_string())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ram, tail);
        Err("the host expert tier needs a CUDA build".to_string())
    }
}

/// What a step's fetch does for its misses: per expert the index past the VRAM slots, and the
/// reads `(expert, into a RAM slot or None for its staging place)`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Targets {
    /// Expert -> index past the VRAM slots (`usize::MAX`: not routed to).
    pub index: Vec<usize>,
    pub loads: Vec<(usize, Option<usize>)>,
    /// Expert -> it was in a RAM slot before this step.
    pub cached: Vec<bool>,
}

/// Plans a step that reads `need` (distinct experts no VRAM slot holds) of a layer with
/// `cache`: cached ones from their RAM slots, the others read into the slots this step does
/// not use, least recently used first, and past those into their staging places.
pub(crate) fn plan_step(cache: &mut SlotCache, n_expert: usize, need: &[usize]) -> Targets {
    let slots = cache.n_slots();
    let mut t = Targets {
        index: vec![usize::MAX; n_expert],
        loads: Vec::new(),
        cached: vec![false; n_expert],
    };
    for &e in need {
        t.cached[e] = cache.slot(e).is_some();
    }
    let (plan, over) = cache.plan_some(need);
    t.loads
        .extend(plan.loads.iter().map(|&(e, s)| (e, Some(s))));
    for &e in need {
        if let Some(s) = cache.slot(e) {
            t.index[e] = s;
        }
    }
    for e in over {
        t.index[e] = slots + GAP + e;
        t.loads.push((e, None));
    }
    t
}

/// The `(expert, slot)` reads that put `experts` (in order) into `cache`'s empty slots, until
/// none is left; the ones cached already are passed over.
pub(crate) fn plan_prefill(cache: &mut SlotCache, experts: &[usize]) -> Vec<(usize, usize)> {
    let mut loads = Vec::new();
    for &e in experts {
        if cache.slot(e).is_some() {
            continue;
        }
        match cache.take_empty(e) {
            Some(s) => loads.push((e, s)),
            None => break,
        }
    }
    loads
}

/// Where a read puts an expert: a RAM slot, a staging place (`set * places + i`), or the
/// place at this index past the gap (a staged pass's ring, [`passes::ring_places`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum To {
    Slot(usize),
    Place(usize),
    At(usize),
}

impl Inner {
    /// Staging place `p` (`set * places + i`) of layer `il` as its index past the gap: the
    /// second set is where [`stage_layout`] puts it for the layer's expert sizes.
    fn place_at(&self, il: usize, p: usize) -> usize {
        match p.checked_sub(self.places) {
            Some(i) => self.layers[il].second + i,
            None => self.layers[il].first + p,
        }
    }

    /// In a mixed model, zeroes the bytes a matmul may read behind every staging place a step
    /// of layer `il` uses (`index`: expert -> index past the VRAM slots) whose next place it
    /// does not use: that place may hold bytes of a layer of another size, which need not
    /// decode to finite values where the matmul reads them (times the zero of its padding: NaN,
    /// and the next router picks no expert). The place is this layer's set's, or the free one
    /// behind the set ([`stage_layout`]): nothing reads or writes it meanwhile. A model of one
    /// size: nothing, as it always was.
    fn zero_pads(&self, il: usize, index: &[usize]) {
        if !self.mixed {
            return;
        }
        let mem = &self.layers[il];
        let n = mem.second + self.places + 1;
        let mut used = vec![false; n + 1];
        for &ix in index {
            if let Some(q) = ix.checked_sub(self.slots + GAP).filter(|&q| q < n) {
                used[q] = true;
            }
        }
        for q in (0..n).filter(|&q| used[q] && !used[q + 1]) {
            for k in 0..3 {
                let at = mem.stage[k] + (q + 1) * mem.bytes[k];
                // SAFETY: the start of a place of this layer's set or of the free place behind
                // it, inside the staging buffer ([`HostTier::new`] checked the last one).
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, mem.pad[k]) };
            }
        }
    }

    /// The experts of layer `il`'s tiered tensor past its VRAM slots ([`HostTier::n_host`]).
    fn n_host(&self, il: usize) -> usize {
        self.slots + GAP + self.layers[il].second + self.places
    }

    /// The reads of expert `e` of layer `il` into RAM slot `to`, or into staging place `to`.
    fn reads(&self, il: usize, e: usize, to: To) -> [Job; 3] {
        let mem = &self.layers[il];
        [0, 1, 2].map(|k| {
            let n = mem.bytes[k];
            Job::Raw {
                src: FileRange {
                    file: mem.src[k].file,
                    offset: mem.src[k].offset + (e * n) as u64,
                    len: n as u64,
                },
                dst: match to {
                    To::Slot(s) => mem.ram[k] + s * n,
                    To::Place(p) => mem.stage[k] + self.place_at(il, p) * n,
                    To::At(q) => mem.stage[k] + q * n,
                },
            }
        })
    }

    /// Waits for the read ahead under way, if any, and gives its `(expert, place)` when it is
    /// layer `il`'s. Anything that writes or reads staging places starts with this: another
    /// layer's read ahead is dropped, its places free again. So are those of a staged prompt
    /// pass, done by now ([`Self::settle`]).
    /// Waits for a small step's reads its fetch left running ([`Landing`]), if any, and zeroes
    /// the pads behind its staging places. Returns whether there were any.
    fn land(&self) -> Result<bool, String> {
        let Some(group) = self
            .landing
            .lock()
            .unwrap()
            .as_ref()
            .map(|l| l.group.clone())
        else {
            return Ok(false);
        };
        let t = Instant::now();
        let r = group.wait();
        // Taken only now: the share's pool looks the reads up until they are done.
        let l = self.landing.lock().unwrap().take();
        if r.is_err()
            && let Some(l) = &l
        {
            // The RAM slots among the reads' targets hold no whole expert.
            let slots = l.at.iter().filter(|&&i| i < self.slots);
            let mut lost = self.lost.lock().unwrap();
            lost.extend(slots.map(|&s| (l.layer, s)));
        }
        r?;
        if let Some(l) = l {
            self.zero_pads(l.layer, &l.index);
        }
        let ns = t.elapsed().as_nanos() as u64;
        let c = &self.counts;
        c.fetch_ns.fetch_add(ns, Ordering::Relaxed);
        c.land_ns.fetch_add(ns, Ordering::Relaxed);
        c.landed.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// The reads under way that write layer `il`'s indices `at` (past its VRAM slots), if any.
    fn reads_of(&self, il: usize, at: &[usize]) -> Option<Arc<Group>> {
        let g = self.landing.lock().unwrap();
        let l = g.as_ref().filter(|l| l.layer == il)?;
        at.iter().any(|i| l.at.contains(i)).then(|| l.group.clone())
    }

    fn take_ahead(&self, st: &mut State, il: Option<usize>) -> Result<Vec<(usize, usize)>, String> {
        let landed = self.land();
        // Also after a failed landing: its RAM slots are emptied before the error returns.
        self.settle_into(st);
        landed?;
        let Some(a) = st.ahead.take() else {
            return Ok(Vec::new());
        };
        a.group.wait()?;
        Ok(if Some(a.layer) == il {
            a.at
        } else {
            Vec::new()
        })
    }

    /// The fetch of layer `il` for a step's `ids` into `out`. `defer`: a small step's reads
    /// may land after it returns ([`Landing`]; the layer's SwiGLU op waits for them).
    fn fetch(
        &self,
        il: usize,
        n_slots: usize,
        ids: &[i32],
        out: &mut [i32],
        defer: bool,
    ) -> Result<(), String> {
        let t0 = Instant::now();
        let mut seen = vec![false; self.n_expert];
        let mut need = Vec::new();
        for &id in ids {
            let Some(e) = (id as usize).checked_sub(n_slots) else {
                continue;
            };
            if id < 0 || e >= self.n_expert {
                return Err(format!("layer {il}: id {id} is no slot or expert"));
            }
            if !seen[e] {
                seen[e] = true;
                need.push(e);
            }
        }
        let c = &self.counts;
        if need.is_empty() {
            out.copy_from_slice(ids);
            c.vram_pairs.fetch_add(ids.len() as u64, Ordering::Relaxed);
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        let st = &mut *st;
        // The experts read ahead for this layer are in their places.
        let ready = self.take_ahead(st, Some(il))?;
        self.land_refills(st, il, &need)?;
        let mut place = vec![usize::MAX; self.n_expert];
        for &(e, p) in &ready {
            place[e] = p;
        }
        let cache = &mut st.caches[il];
        need.retain(|&e| place[e] == usize::MAX || cache.slot(e).is_some());
        let mut t = plan_step(cache, self.n_expert, &need);
        // The experts the RAM slots cannot hold: places after those read ahead.
        let over: Vec<usize> = t
            .loads
            .iter()
            .filter(|l| l.1.is_none())
            .map(|l| l.0)
            .collect();
        let set = il % self.sets;
        let (at, spilled) = assign_places(over.len(), set, self.sets, self.places, ready.len())
            .ok_or_else(|| format!("layer {il}: {} experts to stage, no place", over.len()))?;
        let mut jobs: Vec<Job> = Vec::new();
        for (&e, &p) in over.iter().zip(&at) {
            place[e] = p;
            jobs.extend(self.reads(il, e, To::Place(p)));
        }
        for &(e, s) in &t.loads {
            if let Some(s) = s {
                jobs.extend(self.reads(il, e, To::Slot(s)));
            }
        }
        for (e, &p) in place.iter().enumerate() {
            if p != usize::MAX && cache.slot(e).is_none() {
                t.index[e] = self.slots + GAP + self.place_at(il, p);
            }
        }
        let big = ids.len() >= AHEAD_PAIRS_PER_EXPERT * self.n_expert;
        // A small step waits for a few experts, three reads each: cut into pieces they keep
        // every reader busy. A big step's reads do already.
        let piece = if big { 0 } else { read_piece() };
        let defer = defer && !big && !jobs.is_empty();
        if piece > 0 {
            jobs = jobs
                .into_iter()
                .flat_map(|j| match j {
                    Job::Raw { src, dst } => raw_pieces(src, dst, piece),
                    j => vec![j],
                })
                .collect();
        }
        let group = self.pool.submit(jobs);
        // A big step: the next layer's experts start now, into the other set, which the layer
        // before is done with (the stream runs this after its kernels).
        let next = il + 1;
        if big {
            // What this step took from the checkpoint: the layer's next read ahead.
            let read = ready.iter().map(|r| r.0).filter(|&e| seen[e]);
            st.last_big[il] = read.chain(t.loads.iter().map(|l| l.0)).collect();
        }
        if big && self.sets > 1 && !spilled && next < self.layers.len() {
            let last = &st.last_big[next];
            let experts = plan_ahead(&st.caches[next], &st.in_vram[next], last, self.places);
            let base = (next % self.sets) * self.places;
            let at: Vec<(usize, usize)> = experts
                .iter()
                .enumerate()
                .map(|(i, &e)| (e, base + i))
                .collect();
            let jobs: Vec<Job> = at
                .iter()
                .flat_map(|&(e, p)| self.reads(next, e, To::Place(p)))
                .collect();
            c.ahead_loads.fetch_add(at.len() as u64, Ordering::Relaxed);
            st.ahead = Some(Ahead {
                layer: next,
                group: self.pool.submit(jobs),
                at,
            });
        }
        if !defer {
            group.wait()?;
        }
        let (mut vram, mut ram, mut ssd) = (0u64, 0u64, 0u64);
        for (o, &id) in out.iter_mut().zip(ids) {
            match (id as usize).checked_sub(n_slots) {
                None => {
                    *o = id;
                    vram += 1;
                }
                Some(e) => {
                    // An id past the layer's RAM slots and places would send the matmul
                    // outside the tensor: an error here, not an illegal access there.
                    if t.index[e] >= self.n_host(il) {
                        return Err(format!("layer {il}: expert {e} has no RAM slot or place"));
                    }
                    *o = (n_slots + t.index[e]) as i32;
                    if t.cached[e] {
                        ram += 1;
                    } else {
                        ssd += 1;
                    }
                }
            }
        }
        if defer {
            // The pads behind the places in use now too: the host pairs of the experts already
            // in place may run before the reads land (round 36); [`Inner::land`] zeroes them again
            // once the reads, which may write over them, are done.
            self.zero_pads(il, &t.index);
            let at = t.loads.iter().map(|l| t.index[l.0]).collect();
            *self.landing.lock().unwrap() = Some(Landing {
                layer: il,
                group,
                at,
                index: std::mem::take(&mut t.index),
            });
        } else {
            self.zero_pads(il, &t.index);
        }
        let staged = t.loads.iter().filter(|l| l.1.is_none()).count() as u64;
        c.vram_pairs.fetch_add(vram, Ordering::Relaxed);
        c.ram_pairs.fetch_add(ram, Ordering::Relaxed);
        c.ssd_pairs.fetch_add(ssd, Ordering::Relaxed);
        c.stage_loads.fetch_add(staged, Ordering::Relaxed);
        c.ram_loads
            .fetch_add(t.loads.len() as u64 - staged, Ordering::Relaxed);
        c.fetch_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if (c.fetches.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(REPORT_EVERY) {
            self.report();
        }
        Ok(())
    }

    fn sources(&self, il: usize, experts: &[u32]) -> Result<Vec<usize>, String> {
        let mut st = self.state.lock().unwrap();
        let st = &mut *st;
        self.take_ahead(st, None)?;
        let want: Vec<usize> = experts.iter().map(|&e| e as usize).collect();
        self.land_refills(st, il, &want)?;
        let mut jobs = Vec::new();
        let mut used = 0;
        let mut at = Vec::with_capacity(experts.len());
        for &e in experts {
            let e = e as usize;
            st.in_vram[il][e] = true;
            at.push(match st.caches[il].slot(e) {
                Some(s) => s,
                None => {
                    if used == self.places * self.sets {
                        return Err(format!("layer {il}: more experts than staging places"));
                    }
                    jobs.extend(self.reads(il, e, To::Place(used)));
                    used += 1;
                    self.slots + GAP + self.place_at(il, used - 1)
                }
            });
        }
        self.pool.run(jobs)?;
        Ok(at)
    }

    fn swap(&self, il: usize, new: usize, old: Option<usize>) -> Result<SwapAt, String> {
        let mut st = self.state.lock().unwrap();
        let st = &mut *st;
        self.take_ahead(st, None)?;
        self.land_refills(st, il, &[new])?;
        let f = plan_swap(&mut st.caches[il], il, new, old);
        st.in_vram[il][new] = true;
        if let Some(o) = old {
            st.in_vram[il][o] = false;
        }
        // Read first, the new expert is in the first staging place until its copy is done.
        let at = SwapAt {
            src: f.from.unwrap_or(self.slots + GAP),
            back: f.back.map(|b| b.1),
            staged: f.from.is_none(),
        };
        st.open.push(f);
        if at.staged {
            self.pool.run(self.reads(il, new, To::Place(0)).into())?;
        }
        if at.back.is_some() {
            self.counts.write_backs.fetch_add(1, Ordering::Relaxed);
        }
        Ok(at)
    }

    fn swaps_queued(&self) {
        let mut st = self.state.lock().unwrap();
        let batch = std::mem::take(&mut st.open);
        st.flights.push_back(batch);
    }

    fn swaps_landed(&self) {
        let mut st = self.state.lock().unwrap();
        for f in st.flights.pop_front().unwrap_or_default() {
            land_swap(&mut st.caches[f.layer], &f);
        }
    }

    fn report(&self) {
        let c = &self.counts;
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let (vram, ram, ssd) = (l(&c.vram_pairs), l(&c.ram_pairs), l(&c.ssd_pairs));
        let pairs = (vram + ram + ssd).max(1);
        let pct = |n: u64| format!("{:.1}%", 100.0 * n as f64 / pairs as f64);
        tracing::info!(
            vram_hit = pct(vram),
            ram_hit = pct(ram),
            ssd = pct(ssd),
            vram_pairs = vram,
            ram_pairs = ram,
            ssd_pairs = ssd,
            ram_loads = l(&c.ram_loads),
            stage_loads = l(&c.stage_loads),
            ahead_loads = l(&c.ahead_loads),
            write_backs = l(&c.write_backs),
            read_gib = self.pool.bytes_read() as f64 / (1u64 << 30) as f64,
            fetch_wait_s = l(&c.fetch_ns) as f64 / 1e9,
            fetches = l(&c.fetches),
            landed = l(&c.landed),
            land_wait_s = l(&c.land_ns) as f64 / 1e9,
            dup_refills = l(&c.dup_refills),
            swap_reads = l(&c.swap_reads),
            "host expert tier"
        );
    }
}

/// The fetch op's parameter that lets a small step's reads land after it ([`defer_reads`]).
const DEFER_PARAM: usize = 3;

/// Whether a fetch may leave its reads running: `LEGION_DEBUG_TIER_HIT_OVERLAP=0` turns it off
/// (the fetch waits for its reads, the way before); `=1` overlaps without the share's pool
/// leaving the experts being read to the link ([`pending_at`]).
fn hit_overlap() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("LEGION_DEBUG_TIER_HIT_OVERLAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    })
}

/// The fetch node behind `node` (itself, or a reshape or view of it), if it is one.
fn fetch_node(node: *const ffi::ggml_tensor) -> Option<*mut ffi::ggml_tensor> {
    let mut n = node as *mut ffi::ggml_tensor;
    // SAFETY: graph nodes; a view's or reshape's source is its first.
    unsafe {
        for _ in 0..4 {
            if n.is_null() {
                return None;
            }
            if crate::ggml::op_of(n).is_some_and(|op| std::ptr::eq(op, &FETCH)) {
                return Some(n);
            }
            if !matches!(
                (*n).op,
                ffi::ggml_op_GGML_OP_VIEW | ffi::ggml_op_GGML_OP_RESHAPE
            ) {
                return None;
            }
            n = (*n).src[0];
        }
    }
    None
}

/// Lets the fetch op behind `ids` leave a small step's reads running (#37 round 35): the
/// layer's SwiGLU op must call [`land`] before its host experts' pairs read anything, and
/// whoever else reads the layer's RAM slots or staging places in the step must wait with
/// [`await_reads`]. Returns whether `ids` came from a fetch (and the overlap is on).
pub fn defer_reads(ids: Tensor<'_>) -> bool {
    if hit_overlap() == 0 {
        return false;
    }
    let Some(n) = fetch_node(ids.raw()) else {
        return false;
    };
    // SAFETY: a fetch node of a graph not yet run.
    unsafe { crate::ggml::set_external_param(n, DEFER_PARAM, 1) };
    true
}

/// The tier and layer of the fetch behind `node`, if its reads may land late.
fn deferred(node: *const ffi::ggml_tensor) -> Option<(Arc<Inner>, usize)> {
    let n = fetch_node(node)?;
    // SAFETY: a fetch node.
    let p = external_params(unsafe { &*n });
    (p[DEFER_PARAM] != 0).then(|| (lookup(p[0]), p[1] as usize))
}

/// Whether the fetch behind `node` left reads running for its layer (none landed yet).
pub fn reads_pending(node: *const ffi::ggml_tensor) -> bool {
    deferred(node).is_some_and(|(inner, il)| {
        inner
            .landing
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|l| l.layer == il)
    })
}

/// The indices past the VRAM slots that the reads the fetch behind `node` left running write
/// (empty when none are, or with `LEGION_DEBUG_TIER_HIT_OVERLAP=1`).
pub fn pending_at(node: *const ffi::ggml_tensor) -> Vec<usize> {
    if hit_overlap() == 1 {
        return Vec::new();
    }
    deferred(node)
        .and_then(|(inner, il)| {
            let g = inner.landing.lock().unwrap();
            g.as_ref().filter(|l| l.layer == il).map(|l| l.at.clone())
        })
        .unwrap_or_default()
}

/// Waits for the reads the fetch behind `node` left running (the layer's SwiGLU op, before its
/// host experts' pairs). Errors when a read failed.
pub fn land(node: *const ffi::ggml_tensor) -> Result<(), String> {
    match deferred(node) {
        Some((inner, _)) => inner.land().map(|_| ()),
        None => Ok(()),
    }
}

/// Waits until no read of a small step under way writes layer `il`'s indices `at` (past its
/// VRAM slots) of any tier: the CPU share's pool before it reads its experts.
pub fn await_reads(il: usize, at: &[usize]) {
    let tiers: Vec<Arc<Inner>> = REGISTRY.lock().unwrap().iter().flatten().cloned().collect();
    for t in tiers {
        if let Some(g) = t.reads_of(il, at) {
            g.wait_landed();
        }
    }
}

/// The fetch op: `src[0]` the step's ids (`[n_used, n_tokens]` I32), out the indices the
/// matmuls read; params `[tier id, layer, the layer's VRAM slots, defer]` (defer: see
/// [`defer_reads`]).
pub static FETCH: ExternalOp = ExternalOp {
    name: "host_expert_fetch",
    cpu: fetch_cpu,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::fetch),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// # Safety
/// `dst` must be a node made by [`HostTier::fetch`], in host memory.
unsafe fn fetch_cpu(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    let p = external_params(dst);
    let inner = lookup(p[0]);
    let n = (dst.ne[0] * dst.ne[1]) as usize;
    // SAFETY: the op's I32 source (the step's ids, contiguous) and output (`n` ids), in host
    // memory.
    let (ids, out) = unsafe {
        let s = &*dst.src[0];
        (
            std::slice::from_raw_parts(s.data as *const i32, n),
            std::slice::from_raw_parts_mut(dst.data as *mut i32, n),
        )
    };
    if let Err(e) = inner.fetch(p[1] as usize, p[2] as usize, ids, out, false) {
        fatal(&e);
    }
}

/// A read failed inside a step: the op has no way to fail the step, and the slot's bytes are
/// not the expert's.
fn fatal(e: &str) -> ! {
    tracing::error!(error = e, "host expert tier: a read failed");
    eprintln!("host expert tier: {e}");
    std::process::abort();
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_void};
    use std::sync::{Arc, OnceLock};

    use super::{DEFER_PARAM, Inner, external_params, fatal, lookup};
    use crate::ggml::ffi;

    unsafe extern "C" {
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            n: usize,
            kind: c_int,
            s: *mut c_void,
        ) -> c_int;
        fn cudaLaunchHostFunc(
            s: *mut c_void,
            f: unsafe extern "C" fn(*mut c_void),
            user: *mut c_void,
        ) -> c_int;
        fn cudaStreamSynchronize(s: *mut c_void) -> c_int;
    }

    /// `cudaMemcpyDefault`: the direction from the pointers (unified addressing).
    const DEFAULT: c_int = 4;

    struct Job {
        inner: Arc<Inner>,
        layer: usize,
        n_slots: usize,
        n: usize,
    }

    unsafe extern "C" fn host(user: *mut c_void) {
        // SAFETY: the box `fetch` leaked for this call.
        let job = unsafe { Box::from_raw(user as *mut Job) };
        let (ids_in, ids_out) = job.inner.xchg.expect("exchange buffers");
        // SAFETY: the pinned exchange buffers, `cap >= n` ids each; the stream orders this
        // between the copy in and the copy out.
        let (ids, out) = unsafe {
            (
                std::slice::from_raw_parts(ids_in as *const i32, job.n),
                std::slice::from_raw_parts_mut(ids_out as *mut i32, job.n),
            )
        };
        if let Err(e) = job.inner.fetch(job.layer, job.n_slots, ids, out, false) {
            fatal(&e);
        }
    }

    /// Whether the fetch runs as a host function on the stream (`LEGION_DEBUG_TIER_FETCH=
    /// hostfunc`, the way before) instead of on the launching thread.
    fn as_host_function() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("LEGION_DEBUG_TIER_FETCH").is_some_and(|v| v == "hostfunc")
        })
    }

    /// Copies the ids to pinned memory, runs the fetch, and copies the result into the op's
    /// output. The launching thread waits for the ids and runs the fetch itself: a host
    /// function on the stream starts only once a driver thread has woken up for it, at every
    /// layer of every step, and that wake-up is longer than the wait here (the thread polls).
    pub(super) unsafe fn fetch(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let p = external_params(dst);
        let inner = lookup(p[0]);
        let n = (dst.ne[0] * dst.ne[1]) as usize;
        // SAFETY: the op's source, made by `HostTier::fetch`: the step's ids.
        let src = unsafe { &*dst.src[0] };
        let (ids_in, ids_out) = inner.xchg.ok_or("no exchange buffers")?;
        if n > inner.cap {
            return Err(format!("{n} ids, room for {}", inner.cap));
        }
        if !as_host_function() {
            // SAFETY: device and pinned buffers of `n` ids; after the wait the stream is done
            // with everything before this op (the copy in, the layer before and the copy out
            // of its fetch), so this thread reads and writes the exchange buffers alone.
            unsafe {
                let e = cudaMemcpyAsync(ids_in as *mut c_void, src.data, n * 4, DEFAULT, stream);
                if e != 0 {
                    return Err(format!("ids to host: CUDA error {e}"));
                }
                let e = cudaStreamSynchronize(stream);
                if e != 0 {
                    return Err(format!("waiting for the ids: CUDA error {e}"));
                }
                let ids = std::slice::from_raw_parts(ids_in as *const i32, n);
                let out = std::slice::from_raw_parts_mut(ids_out as *mut i32, n);
                let defer = p[DEFER_PARAM] != 0;
                if let Err(e) = inner.fetch(p[1] as usize, p[2] as usize, ids, out, defer) {
                    fatal(&e);
                }
                let e = cudaMemcpyAsync(dst.data, ids_out as *const c_void, n * 4, DEFAULT, stream);
                if e != 0 {
                    return Err(format!("ids to device: CUDA error {e}"));
                }
            }
            return Ok(());
        }
        let job = Box::into_raw(Box::new(Job {
            inner: inner.clone(),
            layer: p[1] as usize,
            n_slots: p[2] as usize,
            n,
        }));
        // SAFETY: device and pinned buffers of `n` ids; the host function owns `job`.
        unsafe {
            let e = cudaMemcpyAsync(ids_in as *mut c_void, src.data, n * 4, DEFAULT, stream);
            if e != 0 {
                drop(Box::from_raw(job));
                return Err(format!("ids to host: CUDA error {e}"));
            }
            let e = cudaLaunchHostFunc(stream, host, job.cast());
            if e != 0 {
                drop(Box::from_raw(job));
                return Err(format!("host function: CUDA error {e}"));
            }
            let e = cudaMemcpyAsync(dst.data, ids_out as *const c_void, n * 4, DEFAULT, stream);
            if e != 0 {
                return Err(format!("ids to device: CUDA error {e}"));
            }
        }
        Ok(())
    }
}
