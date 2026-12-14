//! Whether ggml's graph allocator would give a graph's leaves memory from a plan made for
//! another graph's leaves (#1375).
//!
//! `ggml_gallocr_alloc_graph` reuses the allocator's last plan when the new graph has as many
//! nodes and leaves and each node and source fits its slot (`ggml_gallocr_needs_realloc`). It
//! never compares the leaves themselves, yet it allocates them by position: leaf `i` of the new
//! graph gets what the plan gave leaf `i` of the graph it was made for. When the leaves come in
//! another order, a leaf without memory can meet a slot of a leaf that had memory (a weight: no
//! slot, buffer -1), and ggml indexes its buffers with -1: a segfault with no message. Kept
//! decode graphs inherit the allocator of the oldest graph they evict, so a step whose shape is
//! new (4 users down to 3) is planned from whatever shape that allocator served last; with
//! `--hc-mix-bf16`'s scratch leaves on Qwen4-35B-A3B NVFP4 that killed the server in its
//! first 4-user round. A leaf that meets a smaller slot gets memory that overlaps another
//! tensor's, silently.
//!
//! [`misfit`] runs ggml's own check on the plan and, where ggml would keep it, the same check on
//! the leaves by position: a leaf that does not fit is when either would happen, and the
//! allocator then plans the graph afresh (`ggml_gallocr_reserve`) first. Everywhere else ggml
//! goes on as before (keeping the plan or planning afresh itself), so the plans (and the bits)
//! of graphs that ran before stay as they were.
//!
//! `struct ggml_gallocr` is opaque in ggml's header (ggml-alloc.c, MIT); [`Gallocr`] mirrors
//! it, and the tests check the mirror against plans ggml made.

use std::os::raw::c_int;

use super::ffi;

#[cfg(test)]
mod tests;

/// `struct ggml_hash_set` (ggml-impl.h).
#[repr(C)]
struct HashSet {
    size: usize,
    used: *mut u32,
    keys: *mut *mut ffi::ggml_tensor,
}

/// `struct buffer_address` (ggml-alloc.c).
#[repr(C)]
struct BufferAddress {
    chunk: c_int,
    offset: usize,
}

/// `struct tensor_alloc` (ggml-alloc.c); `struct leaf_alloc` is one of these.
#[repr(C)]
struct TensorAlloc {
    buffer_id: c_int,
    addr: BufferAddress,
    /// 0: a tensor with memory of its own, a view, or unused.
    size_max: usize,
}

/// `struct ggml_gallocr` (ggml-alloc.c).
#[repr(C)]
struct Gallocr {
    bufts: *mut ffi::ggml_backend_buffer_type_t,
    buffers: *mut std::ffi::c_void,
    buf_tallocs: *mut std::ffi::c_void,
    n_buffers: c_int,
    hash_set: HashSet,
    hash_values: *mut std::ffi::c_void,
    node_allocs: *const NodeAlloc,
    n_nodes: c_int,
    leaf_allocs: *const TensorAlloc,
    n_leafs: c_int,
}

/// `struct node_alloc` (ggml-alloc.c).
#[repr(C)]
struct NodeAlloc {
    dst: TensorAlloc,
    src: [TensorAlloc; ffi::GGML_MAX_SRC as usize],
}

/// A leaf of a graph that does not fit the slot the allocator's plan has at its position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Misfit {
    /// The leaf's position in the graph.
    pub leaf: usize,
    /// Its name.
    pub name: String,
    /// The bytes it needs.
    pub bytes: usize,
    /// The slot's bytes; `None`: no slot (the plan's leaf there had memory of its own).
    pub slot: Option<usize>,
}

/// Whether `t` fits `slot` as `ggml_gallocr_node_needs_realloc` decides it (true: fits): a
/// tensor with memory of its own or a view fits any slot; one without needs a slot at least
/// its size.
///
/// # Safety
/// A valid tensor; `a` a live allocator whose plan holds `slot`.
unsafe fn fits(a: &Gallocr, t: *const ffi::ggml_tensor, slot: &TensorAlloc) -> bool {
    // SAFETY: the caller's.
    unsafe {
        if !(*t).data.is_null() || !(*t).view_src.is_null() {
            return true;
        }
        if slot.buffer_id < 0 || slot.buffer_id >= a.n_buffers {
            return false;
        }
        let buft = *a.bufts.add(slot.buffer_id as usize);
        ffi::ggml_backend_buft_get_alloc_size(buft, t) <= slot.size_max
    }
}

/// The first leaf of `graph` that does not fit its slot when ggml would allocate the graph from
/// `galloc`'s plan: where `ggml_gallocr_needs_realloc` keeps the plan (as many nodes and leaves
/// as the graph it was made for, every node and source fitting its slot) and a leaf without
/// memory meets no slot (a leaf with memory had it) or a smaller one. `None` where ggml plans
/// the graph afresh itself or every leaf fits.
///
/// # Safety
/// A live allocator and a live graph whose tensors are valid.
pub(crate) unsafe fn misfit(
    galloc: *const ffi::ggml_gallocr,
    graph: *mut ffi::ggml_cgraph,
) -> Option<Misfit> {
    // SAFETY: the caller's; `Gallocr` is the struct's layout (checked by the tests), its
    // `node_allocs` hold `n_nodes` entries, `leaf_allocs` `n_leafs` slots and `bufts`
    // `n_buffers` buffer types.
    unsafe {
        let a = &*(galloc as *const Gallocr);
        let n = ffi::ggml_graph_n_nodes(graph);
        let leafs = super::graph_uid::leafs(graph);
        // A plan with no nodes (or no leaves) may never have allocated that array: ggml grows
        // `node_allocs` / `leaf_allocs` only when the count grows, so a null one is only a
        // stale plan where it would be read.
        if a.n_nodes != n
            || a.n_leafs as usize != leafs.len()
            || (n > 0 && a.node_allocs.is_null())
            || (!leafs.is_empty() && a.leaf_allocs.is_null())
        {
            return None;
        }
        if leafs.is_empty() {
            return None;
        }
        let (nodes, allocs): (&[*mut ffi::ggml_tensor], &[NodeAlloc]) = if n > 0 {
            (
                std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n as usize),
                std::slice::from_raw_parts(a.node_allocs, n as usize),
            )
        } else {
            (&[], &[])
        };
        for (&t, na) in nodes.iter().zip(allocs) {
            if !fits(a, t, &na.dst) {
                return None;
            }
            for (&s, slot) in (*t).src.iter().zip(&na.src) {
                if !s.is_null() && !fits(a, s, slot) {
                    return None;
                }
            }
        }
        // ggml keeps the plan: its leaves go to the slots by position.
        let slots = std::slice::from_raw_parts(a.leaf_allocs, leafs.len());
        let (leaf, (&t, slot)) = leafs
            .iter()
            .zip(slots)
            .enumerate()
            .find(|(_, (t, slot))| !fits(a, **t, slot))?;
        Some(Misfit {
            leaf,
            name: std::ffi::CStr::from_ptr((*t).name.as_ptr())
                .to_string_lossy()
                .into_owned(),
            bytes: ffi::ggml_backend_buft_get_alloc_size(*a.bufts, t),
            slot: (slot.buffer_id >= 0).then_some(slot.size_max),
        })
    }
}
