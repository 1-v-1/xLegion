//! The VRAM hot-slot region's resolve and write-through (docs/kv-slot-cache.md §4.4-4.5; the
//! CUDA kernels in `src/cuda/kv_slot.cu`, Strata's `kv_stream.cu` ported).
//!
//! `resolve` runs between a decode or verify step's selection and its attention: the resolve
//! kernel stamps the resident blocks the selections name, claims the missing ones, sweeps the
//! clock for victims and re-points the map; the copy kernel fills the slots from the
//! authoritative pools. The attention that follows takes the map as optional inputs and reads a
//! cell from its slot when this step's resolve placed its block there, and from the pool
//! otherwise — the resolve is best-effort, the kernel is the fallback (docs §4.5).
//!
//! `mirror` runs right after `KvPool::write` scattered the step's K/V to the pool: the same
//! rows, through the same ggml `set_rows`, land again in the resident blocks' slots, so a
//! resident slot is never stale and nothing needs invalidating (Strata's append mirror, docs
//! §4.4). The block pool stays the authority either way.
//!
//! The map's block<->slot arrays are +1-biased (`slot_cache::MapLayout`): 0 is "none", so the
//! pools' zero-initialisation at allocation is already the empty state and no init kernel runs.

use crate::ggml::{Context, ExternalOp, Graph, Tensor, ffi, types};

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use crate::model::core::slot_cache::MapLayout;
use crate::model::core::{KV_BLOCK, KvPool};

/// Resolve one step's selections into the layer's slots. `src[0..7]`: the map, the slot K, the
/// slot V (the slot K for a K-only layer), the pool K, the pool V, the selection, the block
/// table; `params[0..3]`: the pool's block count, the slots' count, K-only.
static RESOLVE: ExternalOp = ExternalOp {
    name: "qsa_slot_resolve",
    cpu: cpu_resolve,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_resolve),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The grouped resolve (docs §10 item 1): `src[0]` the pointer table (I64 `[ng][7]`: map, sk,
/// The grouped resolve (docs §10 item 1): `src[0]` the pointer table (I64 `[ng][7]`: map, sk,
/// sv, k, v, sel, table per group), `params`: ng, nb, ns, k_only bits, clear, sel_row,
/// table_width, n_seqs, tokens, k_len. One resolve launch (grid = ng) and one grouped copy.
static RESOLVE_GROUPS: ExternalOp = ExternalOp {
    name: "qsa_slot_resolve_groups",
    cpu: cpu_resolve_groups,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_resolve_groups),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The fused write-through (docs §10 item 5): `src[0..8]` the step's K and V, the cells, the
/// map, the pool's K and V and the two slot tensors; `params`: nb, ns, row, k_type, n,
/// row_bytes. One launch writes the pool and the resident slots, quantized once per row.
static APPEND: ExternalOp = ExternalOp {
    name: "qsa_slot_append",
    cpu: cpu_append,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_append),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The pool's block count and the slots' count, derived from the tensors' shapes (the CUDA side
/// does the same arithmetic): the slots from the slot tensor (one pad cell past
/// `n_slots × KV_BLOCK`), the blocks from the map's length ([`MapLayout::len_with`] inverted).
fn pool_and_slots(map: Tensor<'_>, slot_k: Tensor<'_>) -> (usize, usize) {
    let (map_ne, slot_ne) = (map.ne(), slot_k.ne());
    let ns = slot_ne[1].saturating_sub(1) as usize / KV_BLOCK;
    let nb = MapLayout::blocks_of_len(map_ne[1] as usize, ns);
    (nb, ns)
}

/// Makes every block this step's selections name resident in layer `il`'s slots (docs §4.5),
/// and returns the node (its output is a scratch element; the work is in the map and the
/// slots). `None` when the pool has no slot region or the layer is outside it. Call it for the
/// decode and verify steps only — the prompt path bypasses (docs §4.6) — and pass its tensors
/// to [`super::qsa_attn::attention_resolved`] so the attention reads what it placed.
#[allow(clippy::type_complexity)]
pub fn resolve<'a>(
    ctx: &'a Context,
    kv: &'a KvPool,
    il: usize,
    sel: Tensor<'a>,
    table: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    k_only: bool,
    clear: bool,
    precede: Option<Tensor<'a>>,
) -> Option<Tensor<'a>> {
    let (sk, sv, map) = kv.slot_tensors(il)?;
    let sv = sv.unwrap_or(sk);
    let (nb, ns) = pool_and_slots(map, sk);
    // The write-through's output, unread: a trailing src that puts the mirror in this
    // node's dependency closure — the resolve of a step follows that step's mirror, the
    // way prepare_kv orders them.
    let mut args = vec![map, sk, sv, k, v, sel, table];
    if let Some(m) = precede {
        args.push(m);
    }
    Some(ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &args,
        &[nb as i32, ns as i32, k_only as i32, clear as i32],
    ))
}

/// The grouped resolve node (docs §10 item 1): one launch resolves every group's map in the
/// step. `k_only_bits` bit `g` marks group `g`'s layer K-only; `k_len` is the K and V run's
/// bytes per block (the caller asserts the two are equal — same types and dims across the
/// stage's layers).
#[allow(clippy::too_many_arguments)]
pub fn resolve_groups<'a>(
    ctx: &'a Context,
    ptr: Tensor<'a>,
    ng: usize,
    nb: usize,
    ns: usize,
    k_only_bits: u32,
    clear: bool,
    sel_row: usize,
    table_width: usize,
    n_seqs: usize,
    tokens: usize,
    k_len: usize,
) -> Option<Tensor<'a>> {
    Some(ctx.external_with(
        &RESOLVE_GROUPS,
        types::I32,
        [1, 1, 1, 1],
        &[ptr],
        &[
            ng as i32,
            nb as i32,
            ns as i32,
            k_only_bits as i32,
            clear as i32,
            sel_row as i32,
            table_width as i32,
            n_seqs as i32,
            tokens as i32,
            k_len as i32,
        ],
    ))
}

/// Write-through (docs §4.4): after `KvPool::write` scattered the step's K/V (`row`-wide rows,
/// `n` of them at `cells`) to the pool, the same rows land again in the resident blocks' slots
/// — the same ggml `set_rows`, so the same bits. `None`-free: a pool without a slot region (or
/// a layer outside it) is a no-op, which is every model without `--kv-slot-cache`.
unsafe fn cpu_append(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: called by ggml for a node made by `append`; the output is one element.
    unsafe {
        if ith != 0 || nth == 0 {
            return;
        }
        let params = crate::ggml::external_params(dst);
        let (_nb, _ns, row, k_type, n, row_bytes) = (
            params[0] as usize,
            params[1] as usize,
            params[2] as usize,
            params[3],
            params[4] as usize,
            params[5] as usize,
        );
        let src = |i: usize| &*dst.src[i];
        let (k, v, cells, map, pk, pv, sk, sv) = (
            src(0).data as *const u8,
            src(1).data as *const u8,
            src(2).data as *const i32,
            src(3).data as *const i32,
            src(4).data as *mut u8,
            src(5).data as *mut u8,
            src(6).data as *mut u8,
            src(7).data as *mut u8,
        );
        let k_only = sv == sk;
        let f32src = k_type == ffi::ggml_type_GGML_TYPE_F32 as i32;
        let q8 = row_bytes == (row / 32) * 34;
        let get = |base: *const u8, i: usize| -> f32 {
            if f32src {
                *(base as *const f32).add(i)
            } else {
                ffi::ggml_fp16_to_fp32(*(base as *const u16).add(i))
            }
        };
        for c in 0..n {
            let cell = *cells.add(c) as usize;
            let b = cell / KV_BLOCK as usize;
            let sl = *map.add(b);
            let off = cell % KV_BLOCK as usize;
            let slot_row = if (1..=(_ns as i32 + 1)).contains(&sl) {
                (sl as usize - 1) * KV_BLOCK as usize + off
            } else {
                _ns * KV_BLOCK as usize
            };
            let step = c * row * if f32src { 4 } else { 2 };
            let krow = k.add(step);
            let vrow = v.add(step);
            let pkrow = pk.add(cell * row_bytes);
            let skrow = sk.add(slot_row * row_bytes);
            let pvrow = pv.add(cell * row_bytes);
            let svrow = sv.add(slot_row * row_bytes);
            if q8 {
                for g in 0..row / 32 {
                    // K and V quantize separately, row for row — ggml's set_rows runs
                    // from_float once per row, and the parity test holds the fused
                    // writer to exactly that.
                    let amax = (0..32)
                        .map(|j| get(krow, g * 32 + j).abs())
                        .fold(0.0f32, f32::max);
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let h = ffi::ggml_fp32_to_fp16(d);
                    for j in 0..32 {
                        let qj = (get(krow, g * 32 + j) * id).round() as i8;
                        for dst in [pkrow, skrow] {
                            *dst.add(g * 34) = h as u8;
                            *dst.add(g * 34 + 1) = (h >> 8) as u8;
                            *dst.add(g * 34 + 2 + j) = qj as u8;
                        }
                    }
                    if !k_only {
                        let amax_v = (0..32)
                            .map(|j| get(vrow, g * 32 + j).abs())
                            .fold(0.0f32, f32::max);
                        let dv = amax_v / 127.0;
                        let idv = if dv != 0.0 { 1.0 / dv } else { 0.0 };
                        let hv = ffi::ggml_fp32_to_fp16(dv);
                        for j in 0..32 {
                            let qv = (get(vrow, g * 32 + j) * idv).round() as i8;
                            for dst in [pvrow, svrow] {
                                *dst.add(g * 34) = hv as u8;
                                *dst.add(g * 34 + 1) = (hv >> 8) as u8;
                                *dst.add(g * 34 + 2 + j) = qv as u8;
                            }
                        }
                    }
                }
            } else if row_bytes == row * 2 {
                for i in 0..row {
                    let h = ffi::ggml_fp32_to_fp16(get(krow, i));
                    for dst in [pkrow, skrow] {
                        *dst.add(i * 2) = h as u8;
                        *dst.add(i * 2 + 1) = (h >> 8) as u8;
                    }
                    if !k_only {
                        let hv = ffi::ggml_fp32_to_fp16(get(vrow, i));
                        for dst in [pvrow, svrow] {
                            *dst.add(i * 2) = hv as u8;
                            *dst.add(i * 2 + 1) = (hv >> 8) as u8;
                        }
                    }
                }
            } else {
                // An F32 destination: the source row copied through, as set_rows' from_float does.
                for i in 0..row {
                    let kv = get(krow, i);
                    for dst in [pkrow, skrow] {
                        *(dst as *mut f32).add(i) = kv;
                    }
                    if !k_only {
                        let vv = get(vrow, i);
                        for dst in [pvrow, svrow] {
                            *(dst as *mut f32).add(i) = vv;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_append(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `append`, device tensors of the stream's device.
    unsafe {
        let params = crate::ggml::external_params(dst);
        let src = |i: usize| &*dst.src[i];
        let p = cuda::SlotAppend {
            k: src(0).data as *const i8,
            v: src(1).data as *const i8,
            cells: src(2).data as *const i32,
            map: src(3).data as *const i32,
            pk: src(4).data as *mut i8,
            pv: src(5).data as *mut i8,
            sk: src(6).data as *mut i8,
            sv: src(7).data as *mut i8,
            n_blocks: params[0],
            n_slots: params[1],
            row: params[2],
            k_type: params[3],
            n: params[4],
            row_bytes: params[5],
        };
        launched(
            "qsa_slot_append",
            cuda::legion_qsa_slot_append_launch(&p, stream),
        )
    }
}

pub fn append<'a>(
    ctx: &'a Context,
    graph: &mut Graph<'a>,
    kv: &'a KvPool,
    il: usize,
    k: Tensor<'a>,
    v: Tensor<'a>,
    cells: Tensor<'a>,
    row: i64,
) -> Option<Tensor<'a>> {
    let Some((sk, sv, map)) = kv.slot_tensors(il) else {
        return None;
    };
    let sv = sv.unwrap_or(sk);
    let (nb, ns) = pool_and_slots(map, sk);
    let (pk, pv) = kv.pools(il);
    let n = cells.ne()[0];
    let row_bytes = crate::ggml::row_size(sk.ty(), row as usize) as i64;
    // The three destination shapes the kernel knows: q8_0's 34-byte blocks, f16's two
    // bytes, f32's four. A row length outside all three (a q8_0 row not a multiple of
    // 32) would take the wrong branch — the cache rows are head counts times head dims,
    // so this is a fuse, not a path.
    debug_assert!(
        row_bytes == (row / 32) * 34 || row_bytes == row * 2 || row_bytes == row * 4,
        "append: row {row} of {:?} has {row_bytes} bytes a row",
        sk.ty()
    );
    let node = ctx.external_with(
        &APPEND,
        types::I32,
        [1, 1, 1, 1],
        &[k, v, cells, map, pk, pv, sk, sv],
        &[
            nb as i32,
            ns as i32,
            row as i32,
            k.ty() as i32,
            n as i32,
            row_bytes as i32,
        ],
    );
    graph.expand(node.as_output());
    Some(node)
}

#[cfg(feature = "cuda")]
fn launched(name: &str, code: i32) -> Result<(), String> {
    match code {
        0 => Ok(()),
        1 => Err(format!("{name}: unsupported shape")),
        e => Err(format!("{name}: CUDA launch failed ({e})")),
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::c_void;

    /// `src/cuda/kv_slot.cu`'s `legion_qsa_slot_resolve` (field order included).
    #[repr(C)]
    pub struct SlotResolve {
        pub ctl: *mut i32,
        pub slot_of_block: *mut i32,
        pub slot_block: *mut i32,
        pub slot_stamp: *mut i32,
        pub slot_ref: *mut i32,
        pub slot_gen: *mut i32,
        pub miss_block: *mut i32,
        pub miss_slot: *mut i32,
        pub n_blocks: i32,
        pub n_slots: i32,
        pub sel: *const i32,
        pub sel_row: i32,
        pub table: *const i32,
        pub table_width: i32,
        pub n_tok: i32,
        pub tokens: i32,
        pub k_only: i32,
        pub clear: i32,
        pub k: *const u8,
        pub k_nb1: i64,
        pub v: *const u8,
        pub v_nb1: i64,
        pub ks: *mut u8,
        pub vs: *mut u8,
        pub ks_nb1: i64,
        pub vs_nb1: i64,
    }

    /// `src/cuda/kv_slot.cu`'s `legion_qsa_slot_resolve_groups` (field order included).
    #[repr(C)]
    pub struct SlotResolveGroups {
        pub ptr: *const i64,
        pub ng: i32,
        pub n_blocks: i32,
        pub n_slots: i32,
        pub k_only_bits: i32,
        pub clear: i32,
        pub sel_row: i32,
        pub table_width: i32,
        pub n_seqs: i32,
        pub tokens: i32,
        pub k_len: i32,
    }

    /// `src/cuda/kv_slot.cu`'s `legion_qsa_slot_append` (field order included).
    #[repr(C)]
    pub struct SlotAppend {
        pub k: *const i8,
        pub v: *const i8,
        pub cells: *const i32,
        pub map: *const i32,
        pub pk: *mut i8,
        pub pv: *mut i8,
        pub sk: *mut i8,
        pub sv: *mut i8,
        pub n_blocks: i32,
        pub n_slots: i32,
        pub row: i32,
        pub k_type: i32,
        pub n: i32,
        pub row_bytes: i32,
    }

    unsafe extern "C" {
        pub fn legion_qsa_slot_resolve_launch(p: *const SlotResolve, stream: *mut c_void) -> i32;
        pub fn legion_qsa_slot_resolve_groups_launch(
            p: *const SlotResolveGroups,
            stream: *mut c_void,
        ) -> i32;
        pub fn legion_qsa_slot_append_launch(p: *const SlotAppend, stream: *mut c_void) -> i32;
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_resolve(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `resolve`, device tensors of the stream's device.
    unsafe {
        let src = |i: usize| &*dst.src[i];
        let (map, sk, sv, k, v, sel, table) =
            (src(0), src(1), src(2), src(3), src(4), src(5), src(6));
        let params = crate::ggml::external_params(dst);
        let (nb, ns, k_only, clear) = (
            params[0] as usize,
            params[1] as usize,
            params[2] != 0,
            params[3] != 0,
        );
        if sk.nb[1] != k.nb[1] || (!k_only && sv.nb[1] != v.nb[1]) {
            return Err("qsa_slot_resolve: the slot tensors' rows differ from the pools'".into());
        }
        let m = MapLayout::new(nb, ns);
        let base = map.data as *mut i32;
        if params[3] != 0 {
            // The bypass just stood down (docs §4.6): the slots hold pre-bypass copies
            // nobody refreshed — unclaim every block and free every slot first.
            for i in 0..nb {
                *base.add(m.slot_of_block).add(i) = 0;
            }
            for i in 0..ns {
                *base.add(m.slot_block).add(i) = 0;
            }
        }
        let tokens = sel.ne[1] as usize;
        let n_seqs = table.ne[1] as usize;
        let p = cuda::SlotResolve {
            ctl: base.add(m.ctl),
            slot_of_block: base.add(m.slot_of_block),
            slot_block: base.add(m.slot_block),
            slot_stamp: base.add(m.slot_stamp),
            slot_ref: base.add(m.slot_ref),
            slot_gen: base.add(m.slot_gen),
            miss_block: base.add(m.miss_block),
            miss_slot: base.add(m.miss_slot),
            n_blocks: nb as i32,
            n_slots: ns as i32,
            sel: sel.data as *const i32,
            sel_row: sel.ne[0] as i32,
            table: table.data as *const i32,
            table_width: table.ne[0] as i32,
            n_tok: if n_seqs == 0 {
                1
            } else {
                (tokens / n_seqs) as i32
            },
            tokens: tokens as i32,
            k_only: k_only as i32,
            clear: clear as i32,
            k: k.data as *const u8,
            k_nb1: k.nb[1] as i64,
            v: v.data as *const u8,
            v_nb1: v.nb[1] as i64,
            ks: sk.data as *mut u8,
            vs: sv.data as *mut u8,
            ks_nb1: sk.nb[1] as i64,
            vs_nb1: sv.nb[1] as i64,
        };
        launched(
            "qsa_slot_resolve",
            cuda::legion_qsa_slot_resolve_launch(&p, stream),
        )
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_resolve_groups(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `resolve_groups`, device tensors of the stream's device.
    unsafe {
        let params = crate::ggml::external_params(dst);
        let (ng, nb, ns) = (params[0] as usize, params[1] as usize, params[2] as usize);
        let (bits, clear) = (params[3] as u32, params[4] != 0);
        let (sel_row, table_width) = (params[5] as usize, params[6] as usize);
        let (n_seqs, tokens, k_len) = (params[7] as usize, params[8] as usize, params[9] as usize);
        let p = cuda::SlotResolveGroups {
            ptr: (*dst.src[0]).data as *const i64,
            ng: ng as i32,
            n_blocks: nb as i32,
            n_slots: ns as i32,
            k_only_bits: bits as i32,
            clear: clear as i32,
            sel_row: sel_row as i32,
            table_width: table_width as i32,
            n_seqs: n_seqs as i32,
            tokens: tokens as i32,
            k_len: k_len as i32,
        };
        launched(
            "qsa_slot_resolve_groups",
            cuda::legion_qsa_slot_resolve_groups_launch(&p, stream),
        )
    }
}

#[cfg(feature = "cuda")]

/// [`RESOLVE`] on the CPU (the tests and the CPU engine): the same algorithm single-threaded
/// over host memory. The clock's victim choice is a valid sweep, not necessarily the kernel's
/// ranking — which slot a miss takes is policy; what a cell reads is decided by the stamps, and
/// those agree.
unsafe fn resolve_core(
    map: *mut i32,
    sk: *mut u8,
    sv: *mut u8,
    k: *const u8,
    v: *const u8,
    sel: *const i32,
    sel_row: usize,
    table: *const i32,
    table_width: usize,
    n_seqs: usize,
    tokens: usize,
    nb: usize,
    ns: usize,
    k_only: bool,
    clear: bool,
    k_nb1: usize,
    v_nb1: usize,
) {
    // SAFETY: the caller holds the tensors for the op's lifetime.
    unsafe {
        let m = MapLayout::new(nb, ns);
        let base = map;
        if clear {
            // The bypass just stood down (docs §4.6): the slots hold pre-bypass copies
            // nobody refreshed — unclaim every block and free every slot first.
            for i in 0..nb {
                *base.add(m.slot_of_block).add(i) = 0;
            }
            for i in 0..ns {
                *base.add(m.slot_block).add(i) = 0;
            }
        }
        let (ctl, sob, sblock, stamp, refb, sgen) = (
            base.add(m.ctl),
            base.add(m.slot_of_block),
            base.add(m.slot_block),
            base.add(m.slot_stamp),
            base.add(m.slot_ref),
            base.add(m.slot_gen),
        );
        let n_tok = if n_seqs == 0 { 1 } else { tokens / n_seqs };
        let epoch = *ctl + 1;
        let claimed = ns as i32 + 1;
        let mut lookups = 0usize;
        let mut evicted = 0usize;
        let mut misses: Vec<i32> = Vec::new();
        // 1. hits take this epoch and their reference bit; a missing block is claimed once.
        for tt in 0..tokens {
            let row = (sel).add(tt * sel_row);
            let count = *row;
            let tab = (table).add((tt / n_tok) * table_width);
            let mut prev = i32::MAX;
            for i in 0..count.max(0) as usize {
                let pos = *row.add(1 + i);
                if pos < 0 {
                    continue;
                }
                let bc = pos / KV_BLOCK as i32;
                if i > 0 && prev == bc {
                    continue; // positions ascending: one lookup per block
                }
                prev = bc;
                lookups += 1;
                let b = *tab.add(bc as usize);
                let raw = *sob.add(b as usize);
                if (1..=ns as i32).contains(&raw) {
                    let sl = (raw - 1) as usize;
                    if *sblock.add(sl) == b + 1 {
                        *stamp.add(sl) = epoch;
                        *refb.add(sl) = 1;
                    } else {
                        // Stale (docs §4.7-3): the slot holds cells of an earlier life under
                        // this block number (the write-through dirtied it), or another block's
                        // number is in it. Give the slot back and take the block as a miss —
                        // the copy refills every cell.
                        *sob.add(b as usize) = 0;
                        *sblock.add(sl) = 0;
                        *sob.add(b as usize) = claimed;
                        misses.push(b);
                    }
                } else if raw == 0 {
                    *sob.add(b as usize) = claimed;
                    misses.push(b);
                }
            }
        }
        // 2. the clock: up to three sweeps from the hand; this call's slots are never taken, a
        // referenced one loses its bit as the hand passes it.
        let mut hand = *ctl.add(1);
        let mut victims: Vec<usize> = Vec::new();
        for _pass in 0..3 {
            if victims.len() == misses.len() {
                break;
            }
            let mut seen = 0usize;
            for t in 0..ns {
                let j = ((hand as i64 + t as i64) % ns as i64) as usize;
                if *stamp.add(j) == epoch {
                    continue;
                }
                seen = t + 1;
                if *sblock.add(j) == 0 || *refb.add(j) == 0 {
                    if victims.len() < misses.len() {
                        victims.push(j);
                        *stamp.add(j) = epoch;
                    }
                } else {
                    *refb.add(j) = 0;
                }
            }
            hand = (hand + seen as i32) % ns as i32;
        }
        // 3. re-point the table; the copies fill the slots.
        let placed = victims.len().min(misses.len());
        for (idx, &b) in misses.iter().enumerate() {
            if idx >= placed {
                *sob.add(b as usize) = 0; // overflow: the claim goes back
                continue;
            }
            let sl = victims[idx];
            let old = *sblock.add(sl);
            if old > 0 {
                *sob.add((old - 1) as usize) = 0;
                evicted += 1;
            }
            *sblock.add(sl) = b + 1;
            *stamp.add(sl) = epoch;
            *refb.add(sl) = 1;
            *sgen.add(sl) += 1;
            *sob.add(b as usize) = sl as i32 + 1;
        }
        *ctl = epoch;
        *ctl.add(1) = hand;
        *ctl.add(2) = placed as i32;
        if placed < misses.len() {
            *ctl.add(3) = 1;
        }
        let c = ctl.add(4) as *mut u64;
        *c = *c + placed as u64; // misses (loads)
        *c.add(1) = *c.add(1) + lookups as u64;
        *c.add(2) = *c.add(2) + 1; // calls
        *c.add(4) = *c.add(4) + evicted as u64; // the slots the loads took over
        let (ks_nb1, vs_nb1) = (k_nb1, v_nb1);
        for idx in 0..placed {
            let b = misses[idx] as usize;
            let sl = victims[idx];
            std::ptr::copy_nonoverlapping(
                (k).add(b * KV_BLOCK * k_nb1),
                (sk).add(sl * KV_BLOCK * ks_nb1),
                KV_BLOCK * k_nb1,
            );
            if !k_only {
                std::ptr::copy_nonoverlapping(
                    (v).add(b * KV_BLOCK * v_nb1),
                    (sv).add(sl * KV_BLOCK * vs_nb1),
                    KV_BLOCK * vs_nb1,
                );
            }
        }
    }
}

/// those agree.
unsafe fn resolve_core(
    map: *mut i32,
    sk: *mut u8,
    sv: *mut u8,
    k: *const u8,
    v: *const u8,
    sel: *const i32,
    sel_row: usize,
    table: *const i32,
    table_width: usize,
    n_seqs: usize,
    tokens: usize,
    nb: usize,
    ns: usize,
    k_only: bool,
    clear: bool,
    k_nb1: usize,
    v_nb1: usize,
) {
    // SAFETY: the caller holds the tensors for the op's lifetime.
    unsafe {
        let m = MapLayout::new(nb, ns);
        let base = map;
        if clear {
            // The bypass just stood down (docs §4.6): the slots hold pre-bypass copies
            // nobody refreshed — unclaim every block and free every slot first.
            for i in 0..nb {
                *base.add(m.slot_of_block).add(i) = 0;
            }
            for i in 0..ns {
                *base.add(m.slot_block).add(i) = 0;
            }
        }
        let (ctl, sob, sblock, stamp, refb, sgen) = (
            base.add(m.ctl),
            base.add(m.slot_of_block),
            base.add(m.slot_block),
            base.add(m.slot_stamp),
            base.add(m.slot_ref),
            base.add(m.slot_gen),
        );
        let n_tok = if n_seqs == 0 { 1 } else { tokens / n_seqs };
        let epoch = *ctl + 1;
        let claimed = ns as i32 + 1;
        let mut lookups = 0usize;
        let mut evicted = 0usize;
        let mut misses: Vec<i32> = Vec::new();
        // 1. hits take this epoch and their reference bit; a missing block is claimed once.
        for tt in 0..tokens {
            let row = (sel).add(tt * sel_row);
            let count = *row;
            let tab = (table).add((tt / n_tok) * table_width);
            let mut prev = i32::MAX;
            for i in 0..count.max(0) as usize {
                let pos = *row.add(1 + i);
                if pos < 0 {
                    continue;
                }
                let bc = pos / KV_BLOCK as i32;
                if i > 0 && prev == bc {
                    continue; // positions ascending: one lookup per block
                }
                prev = bc;
                lookups += 1;
                let b = *tab.add(bc as usize);
                let raw = *sob.add(b as usize);
                if (1..=ns as i32).contains(&raw) {
                    let sl = (raw - 1) as usize;
                    if *sblock.add(sl) == b + 1 {
                        *stamp.add(sl) = epoch;
                        *refb.add(sl) = 1;
                    } else {
                        // Stale (docs §4.7-3): the slot holds cells of an earlier life under
                        // this block number (the write-through dirtied it), or another block's
                        // number is in it. Give the slot back and take the block as a miss —
                        // the copy refills every cell.
                        *sob.add(b as usize) = 0;
                        *sblock.add(sl) = 0;
                        *sob.add(b as usize) = claimed;
                        misses.push(b);
                    }
                } else if raw == 0 {
                    *sob.add(b as usize) = claimed;
                    misses.push(b);
                }
            }
        }
        // 2. the clock: up to three sweeps from the hand; this call's slots are never taken, a
        // referenced one loses its bit as the hand passes it.
        let mut hand = *ctl.add(1);
        let mut victims: Vec<usize> = Vec::new();
        for _pass in 0..3 {
            if victims.len() == misses.len() {
                break;
            }
            let mut seen = 0usize;
            for t in 0..ns {
                let j = ((hand as i64 + t as i64) % ns as i64) as usize;
                if *stamp.add(j) == epoch {
                    continue;
                }
                seen = t + 1;
                if *sblock.add(j) == 0 || *refb.add(j) == 0 {
                    if victims.len() < misses.len() {
                        victims.push(j);
                        *stamp.add(j) = epoch;
                    }
                } else {
                    *refb.add(j) = 0;
                }
            }
            hand = (hand + seen as i32) % ns as i32;
        }
        // 3. re-point the table; the copies fill the slots.
        let placed = victims.len().min(misses.len());
        for (idx, &b) in misses.iter().enumerate() {
            if idx >= placed {
                *sob.add(b as usize) = 0; // overflow: the claim goes back
                continue;
            }
            let sl = victims[idx];
            let old = *sblock.add(sl);
            if old > 0 {
                *sob.add((old - 1) as usize) = 0;
                evicted += 1;
            }
            *sblock.add(sl) = b + 1;
            *stamp.add(sl) = epoch;
            *refb.add(sl) = 1;
            *sgen.add(sl) += 1;
            *sob.add(b as usize) = sl as i32 + 1;
        }
        *ctl = epoch;
        *ctl.add(1) = hand;
        *ctl.add(2) = placed as i32;
        if placed < misses.len() {
            *ctl.add(3) = 1;
        }
        let c = ctl.add(4) as *mut u64;
        *c = *c + placed as u64; // misses (loads)
        *c.add(1) = *c.add(1) + lookups as u64;
        *c.add(2) = *c.add(2) + 1; // calls
        *c.add(4) = *c.add(4) + evicted as u64; // the slots the loads took over
        let (ks_nb1, vs_nb1) = (k_nb1, v_nb1);
        for idx in 0..placed {
            let b = misses[idx] as usize;
            let sl = victims[idx];
            std::ptr::copy_nonoverlapping(
                (k).add(b * KV_BLOCK * k_nb1),
                (sk).add(sl * KV_BLOCK * ks_nb1),
                KV_BLOCK * k_nb1,
            );
            if !k_only {
                std::ptr::copy_nonoverlapping(
                    (v).add(b * KV_BLOCK * v_nb1),
                    (sv).add(sl * KV_BLOCK * vs_nb1),
                    KV_BLOCK * vs_nb1,
                );
            }
        }
    }
}

unsafe fn cpu_resolve(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: called by ggml for a node made by `resolve`; the output is one element, so one
    // task runs it.
    unsafe {
        if ith != 0 || nth == 0 {
            return;
        }
        let params = crate::ggml::external_params(dst);
        let (nb, ns, k_only) = (params[0] as usize, params[1] as usize, params[2] != 0);
        let src = |i: usize| &*dst.src[i];
        let (map, sk, sv, k, v, sel, table) =
            (src(0), src(1), src(2), src(3), src(4), src(5), src(6));
        resolve_core(
            map.data as *mut i32,
            sk.data as *mut u8,
            sv.data as *mut u8,
            k.data as *const u8,
            v.data as *const u8,
            sel.data as *const i32,
            sel.ne[0] as usize,
            table.data as *const i32,
            table.ne[0] as usize,
            table.ne[1] as usize,
            sel.ne[1] as usize,
            nb,
            ns,
            k_only,
            params[3] != 0,
            k.nb[1] as usize,
            v.nb[1] as usize,
        );
    }
}

/// The grouped resolve's CPU reference (docs §10 item 1): one pass per group over the pointer
/// table's rows — the same [`resolve_core`] the single-group node runs, so the two can never
/// disagree about the phases.
unsafe fn cpu_resolve_groups(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: called by ggml for a node made by `resolve_groups`; the output is one element.
    unsafe {
        if ith != 0 || nth == 0 {
            return;
        }
        let params = crate::ggml::external_params(dst);
        let (ng, nb, ns) = (params[0] as usize, params[1] as usize, params[2] as usize);
        let (bits, clear) = (params[3] as u32, params[4] != 0);
        let (sel_row, table_width) = (params[5] as usize, params[6] as usize);
        let (n_seqs, tokens, k_len) = (params[7] as usize, params[8] as usize, params[9] as usize);
        let ptr = (*dst.src[0]).data as *const i64;
        for g in 0..ng {
            let row = ptr.add(g * 7);
            resolve_core(
                *row as *mut i32,
                *row.add(1) as *mut u8,
                *row.add(2) as *mut u8,
                *row.add(3) as *const u8,
                *row.add(4) as *const u8,
                *row.add(5) as *const i32,
                sel_row,
                *row.add(6) as *const i32,
                table_width,
                n_seqs,
                tokens,
                nb,
                ns,
                (bits >> g) & 1 != 0,
                clear,
                k_len,
                k_len,
            );
        }
    }
}

/// The resolve's counters (the map's `ctl`: Strata's misses/lookups/calls plus the two the
/// read-side heal keeps — the stale reloads and the slots the loads took over; docs §4.9).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotCounters {
    /// Blocks loaded into slots (misses that were placed).
    pub misses: u64,
    /// Distinct block lookups the selections made.
    pub lookups: u64,
    /// Resolve calls.
    pub calls: u64,
    /// Resident blocks the read-side heal reloaded (docs §4.7-3).
    pub stale: u64,
    /// Slots the loads took over from an occupied entry.
    pub evicted: u64,
    /// A call's distinct blocks exceeded the slots' count (the readers fell through).
    pub overflow: bool,
}

/// Reads one layer's map counters back — a synchronous device read, as Strata's end-of-request
/// summary; the engine's stats poll does it per planned layer.
pub fn counters(map: &Tensor<'_>, m: &MapLayout) -> SlotCounters {
    let w = map.to_i32();
    let at = |i: usize| w.get(i).copied().unwrap_or(0);
    let u64_at = |i: usize| -> u64 { (at(i) as u32 as u64) | ((at(i + 1) as u32 as u64) << 32) };
    SlotCounters {
        misses: u64_at(m.ctl + 4),
        lookups: u64_at(m.ctl + 6),
        calls: u64_at(m.ctl + 8),
        stale: u64_at(m.ctl + 10),
        evicted: u64_at(m.ctl + 12),
        overflow: at(m.ctl + 3) != 0,
    }
}

#[cfg(test)]
mod tests;
