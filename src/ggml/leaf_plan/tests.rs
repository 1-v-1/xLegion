use super::*;
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};

/// A weight: a tensor with memory of its own (in `ctx`'s buffer), as the model's weights are.
fn weight<'a>(ctx: &'a Context, buft: crate::ggml::BufferType, n: i64) -> Tensor<'a> {
    let w = ctx.new_tensor(types::F32, &[n]).named("w");
    ctx.alloc_tensors(buft).unwrap();
    w.set_f32(&vec![5.0; n as usize]);
    w
}

/// A graph of one node, `scale(x, 2)`, and the leaf `w` beside it; `w_first`: `w` is leaf 0
/// and `x` leaf 1, else the other way round. Either way the node and its source are the same,
/// so ggml's own check (`ggml_gallocr_needs_realloc`) finds either graph fits the other's plan.
fn two_leaves<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    n: i64,
    w_first: bool,
) -> (Graph<'a>, Tensor<'a>, Tensor<'a>) {
    let x = ctx.new_tensor(types::F32, &[n]).named("x").as_input();
    let y = ctx.scale(x, 2.0).as_output();
    let mut graph = ctx.new_graph(8);
    if w_first {
        graph.expand(w);
        graph.expand(y);
    } else {
        graph.expand(y);
        graph.expand(w);
    }
    (graph, x, y)
}

/// Leaves `small` (4 floats) and `large` (`n_large`) without memory, in that order or the
/// other, beside one node over `z` (`n_z` floats).
fn small_large(ctx: &Context, small_first: bool, n_large: i64, n_z: i64) -> Graph<'_> {
    let small = ctx.new_tensor(types::F32, &[4]).named("small").as_input();
    let large = ctx
        .new_tensor(types::F32, &[n_large])
        .named("large")
        .as_input();
    let z = ctx.new_tensor(types::F32, &[n_z]).as_input();
    let mut graph = ctx.new_graph(8);
    let (a, b) = if small_first {
        (small, large)
    } else {
        (large, small)
    };
    graph.expand(a);
    graph.expand(b);
    graph.expand(ctx.scale(z, 2.0).as_output());
    graph
}

/// The mirror is ggml's struct: after ggml planned a graph of a weight (leaf 0, memory of its
/// own: no slot) and an input (leaf 1: a slot in buffer 0), the mirror reads those slots and
/// the node's.
#[test]
fn mirror_matches_ggml_gallocr() {
    let buft = Backend::cpu().unwrap().buffer_type();
    let wctx = Context::new(1, 1);
    let w = weight(&wctx, buft, 16);
    let ctx = Context::new(8, 8);
    let (graph, x, y) = two_leaves(&ctx, w, 64, true);
    // SAFETY: a new allocator over a live buffer type, freed below; a live graph.
    unsafe {
        let galloc = ffi::ggml_gallocr_new(buft.raw());
        assert!(ffi::ggml_gallocr_reserve(galloc, graph.raw()));
        let a = &*(galloc as *const Gallocr);
        assert_eq!(a.n_buffers, 1);
        assert_eq!(*a.bufts, buft.raw());
        assert_eq!(a.n_nodes, 1);
        assert_eq!(a.n_leafs, 2);
        let slots = std::slice::from_raw_parts(a.leaf_allocs, 2);
        assert_eq!(slots[0].buffer_id, -1, "the weight has memory: no slot");
        assert_eq!(slots[0].addr.chunk, -1);
        assert_eq!(slots[0].addr.offset, usize::MAX);
        assert_eq!(slots[0].size_max, 0);
        assert_eq!(slots[1].buffer_id, 0);
        assert_eq!(slots[1].addr.chunk, 0);
        assert_eq!(slots[1].size_max, x.nbytes());
        let node = &*a.node_allocs;
        assert_eq!(node.dst.buffer_id, 0);
        assert_eq!(node.dst.size_max, y.nbytes());
        assert_eq!(node.src[0].buffer_id, 0, "x, the node's source");
        assert_eq!(node.src[0].addr.offset, slots[1].addr.offset);
        assert_eq!(node.src[1].buffer_id, -1, "no second source");
        assert_eq!(
            misfit(galloc, graph.raw()),
            None,
            "a graph fits its own plan"
        );
        ffi::ggml_gallocr_free(galloc);
    }
}

/// #1375: a graph whose leaves come in another order than those of the graph the plan was
/// made for, its node the same: ggml keeps the plan and gives the input the weight's no-slot
/// (buffer -1: a segfault). The misfit is found, the graph planned afresh, and it computes.
#[test]
fn leaves_in_another_order_are_planned_afresh() {
    let buft = Backend::cpu().unwrap().buffer_type();
    let wctx = Context::new(1, 1);
    let w = weight(&wctx, buft, 16);
    let ctx = Context::new(8, 8);
    let (first, _, _) = two_leaves(&ctx, w, 64, true);
    ctx.alloc_graph(&first, ComputeAllocator::new(buft))
        .unwrap();
    let used = ctx.into_allocator().expect("its own allocator");
    // The same order again fits the plan: ggml reuses it, as before.
    let same = Context::new(8, 8);
    let (again, _, _) = two_leaves(&same, w, 64, true);
    // SAFETY: a live allocator and graph.
    assert_eq!(unsafe { misfit(used.raw_for_tests(), again.raw()) }, None);
    // The other order does not.
    let ctx2 = Context::new(8, 8);
    let (swapped, x, y) = two_leaves(&ctx2, w, 64, false);
    // SAFETY: as above.
    let m = unsafe { misfit(used.raw_for_tests(), swapped.raw()) };
    assert_eq!(
        m,
        Some(Misfit {
            leaf: 0,
            name: "x".into(),
            bytes: 256,
            slot: None,
        })
    );
    ctx2.alloc_graph(&swapped, used).unwrap();
    x.set_f32(&(0..64).map(|i| i as f32).collect::<Vec<_>>());
    Backend::cpu().unwrap().compute(&swapped).unwrap();
    let out = y.to_f32();
    assert_eq!(out, (0..64).map(|i| 2.0 * i as f32).collect::<Vec<_>>());
    assert_eq!(w.to_f32(), vec![5.0; 16], "the weight untouched");
}

/// A graph whose leaf would get the slot of a smaller leaf (memory overlapping another
/// tensor's) misfits too; once planned afresh, no two of its tensors overlap.
#[test]
fn a_leaf_larger_than_its_slot_is_planned_afresh() {
    let buft = Backend::cpu().unwrap().buffer_type();
    let ctx = Context::new(8, 8);
    let first = small_large(&ctx, true, 256, 64);
    ctx.alloc_graph(&first, ComputeAllocator::new(buft))
        .unwrap();
    let used = ctx.into_allocator().expect("its own allocator");
    let ctx2 = Context::new(8, 8);
    let swapped = small_large(&ctx2, false, 256, 64);
    // SAFETY: a live allocator and graph.
    let m = unsafe { misfit(used.raw_for_tests(), swapped.raw()) };
    assert_eq!(
        m,
        Some(Misfit {
            leaf: 0,
            name: "large".into(),
            bytes: 1024,
            slot: Some(16),
        })
    );
    ctx2.alloc_graph(&swapped, used).unwrap();
    // SAFETY: an allocated graph; every leaf and node has memory in one buffer.
    let mut spans: Vec<(usize, usize)> = unsafe {
        let g = swapped.raw();
        // A node ggml runs in place (the scale reuses `z`, an input only it reads) shares its
        // source's memory by design; it is no overlap.
        let nodes = (0..ffi::ggml_graph_n_nodes(g))
            .map(|i| ffi::ggml_graph_node(g, i))
            .filter(|&t| {
                !(*t)
                    .src
                    .iter()
                    .any(|&s| !s.is_null() && (*s).data == (*t).data)
            });
        super::super::graph_uid::leafs(g)
            .iter()
            .copied()
            .chain(nodes)
            .map(|t| {
                let at = (*t).data as usize;
                (at, at + ffi::ggml_nbytes(t))
            })
            .collect()
    };
    spans.sort();
    for p in spans.windows(2) {
        assert!(p[0].1 <= p[1].0, "overlapping tensors: {p:?}");
    }
}

/// Where a node does not fit the plan, ggml plans the graph afresh itself: no misfit is
/// reported, whatever the leaves, so ggml's own decisions stay as they were.
#[test]
fn ggml_s_own_replans_are_left_to_it() {
    let buft = Backend::cpu().unwrap().buffer_type();
    let ctx = Context::new(8, 8);
    let first = small_large(&ctx, true, 256, 64);
    ctx.alloc_graph(&first, ComputeAllocator::new(buft))
        .unwrap();
    let used = ctx.into_allocator().expect("its own allocator");
    // `z` (the node's source) and the node twice as large: ggml's check fails on them.
    let ctx2 = Context::new(8, 8);
    let larger = small_large(&ctx2, false, 256, 128);
    // SAFETY: a live allocator and graph.
    assert_eq!(unsafe { misfit(used.raw_for_tests(), larger.raw()) }, None);
    // A smaller graph of the same shape fits: ggml keeps the plan, and so do we.
    let ctx3 = Context::new(8, 8);
    let smaller = small_large(&ctx3, true, 128, 32);
    // SAFETY: as above.
    assert_eq!(unsafe { misfit(used.raw_for_tests(), smaller.raw()) }, None);
}
