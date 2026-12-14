//! The CPU resolve and the cell map against hand-built steps (docs/kv-slot-cache.md §4.4-4.5):
//! the map's invariants (+1 bias, stamps, counters) and the copies' bytes. The rigs are local
//! to each test, as the attention tests' are: every tensor borrows its `Context`.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

const ROW: i64 = 2;

/// The pool's and the slots' contents of a rig: block `b`'s K rows are `(c % 997) - 400`, V's
/// half a step above, as `f32` (ggml's F16 rounding applies to both sides alike).
fn pool_data(nb: usize) -> (Vec<f32>, Vec<f32>) {
    let k: Vec<f32> = (0..nb * KV_BLOCK * ROW as usize)
        .map(|c| (c % 997) as f32 - 400.0)
        .collect();
    let v: Vec<f32> = k.iter().map(|x| x + 0.5).collect();
    (k, v)
}

fn cpu() -> Backend {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    b
}

#[test]
fn the_readers_derive_the_pool_size_from_the_tensors() {
    // `pool_and_slots` is how the ops learn the pool's block count at graph time (the CUDA
    // side does the same arithmetic): the map's length carries two block-sized arrays, so
    // the derivation has to invert them exactly (a regression here mis-places every map
    // array but `slot_of_block`).
    let ctx = Context::new(8, 8);
    let (nb, ns) = (8, 4);
    let map = ctx
        .new_tensor(types::I32, &[1, MapLayout::len_with(nb, ns) as i64])
        .as_input();
    let sk = ctx
        .new_tensor(types::F16, &[2, (ns * KV_BLOCK + 1) as i64])
        .as_input();
    assert_eq!(pool_and_slots(map, sk), (nb, ns));
}

#[test]
fn resolve_places_misses_and_copies() {
    let (nb, ns) = (8, 4);
    let ctx = Context::new(32, 32);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    // One token selecting blocks 1 (twice — deduped), 3 and 5: three lookups, three blocks.
    sel.set_i32(&[3, 66, 70, 200, 322]);

    let mut graph = ctx.new_graph(8);
    let node = ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &[map, sk, sv, k, v, sel, table],
        &[nb as i32, ns as i32, 0],
    );
    graph.expand(node);
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    backend.compute(&graph).unwrap();
    let got = map.to_i32();

    let (sob, sblock, stamp, refb, sgen, ctl) = (
        m.slot_of_block,
        m.slot_block,
        m.slot_stamp,
        m.slot_ref,
        m.slot_gen,
        m.ctl,
    );
    let slot_of = |b: usize| got[sob + b];
    let (b1, b3, b5) = (slot_of(1), slot_of(3), slot_of(5));
    assert!((1..=ns as i32).contains(&b1), "block 1 placed: {b1}");
    assert!((1..=ns as i32).contains(&b3), "block 3 placed: {b3}");
    assert!((1..=ns as i32).contains(&b5), "block 5 placed: {b5}");
    assert_ne!(b1, b3);
    assert_ne!(b1, b5);
    assert_ne!(b3, b5);
    // Unselected blocks stay out.
    assert_eq!(slot_of(0), 0);
    assert_eq!(slot_of(7), 0);
    // The slots point back (+1), stamped with this call's epoch, referenced, generated once.
    assert_eq!(got[sblock + (b1 - 1) as usize], 2);
    assert_eq!(got[sblock + (b3 - 1) as usize], 4);
    assert_eq!(got[sblock + (b5 - 1) as usize], 6);
    for &b in &[b1, b3, b5] {
        assert_eq!(got[stamp + (b - 1) as usize], 1, "epoch");
        assert_eq!(got[refb + (b - 1) as usize], 1);
        assert_eq!(got[sgen + (b - 1) as usize], 1);
    }
    // The control block: epoch, placements, overflow off, the u64 counters.
    assert_eq!(got[ctl], 1);
    assert_eq!(got[ctl + 2], 3);
    assert_eq!(got[ctl + 3], 0);
    let c = counters(&map, &m);
    assert_eq!(
        (c.misses, c.lookups, c.calls),
        (3, 3, 1),
        "misses, lookups, calls"
    );
    assert_eq!(
        (c.stale, c.evicted, c.overflow),
        (0, 0, false),
        "a first resolve on empty slots evicts nothing"
    );

    // The copies are byte-exact: each placed slot holds its block's K and V rows.
    let (skdat, svdat) = (sk.to_f32(), sv.to_f32());
    for &(b, sl) in &[(1, b1), (3, b3), (5, b5)] {
        for r in 0..ROW as usize {
            for c in 0..KV_BLOCK {
                let src = (b as usize * KV_BLOCK + c) * ROW as usize + r;
                let dst = ((sl - 1) as usize * KV_BLOCK + c) * ROW as usize + r;
                assert_eq!(skdat[dst], kdat[src], "K of block {b}");
                assert_eq!(svdat[dst], vdat[src], "V of block {b}");
            }
        }
    }
}

#[test]
fn resolve_stamps_hits_on_the_next_epoch() {
    let (nb, ns) = (8, 4);
    let ctx = Context::new(32, 32);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());

    let mut backend = cpu();
    let sel_t = sel;
    let mut run = |rows: &[i32]| {
        sel_t.set_i32(rows);
        let mut graph = ctx.new_graph(8);
        let node = ctx.external_with(
            &RESOLVE,
            types::I32,
            [1, 1, 1, 1],
            &[map, sk, sv, k, v, sel_t, table],
            &[nb as i32, ns as i32, 0],
        );
        graph.expand(node);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        backend.compute(&graph).unwrap();
        map.to_i32()
    };

    // Blocks 1 and 3, then the same blocks again: hits keep their slots, take the new epoch.
    let first = run(&[2, 66, 200, -1, -1]);
    let b1 = first[m.slot_of_block + 1];
    let b3 = first[m.slot_of_block + 3];
    assert!((1..=ns as i32).contains(&b1) && (1..=ns as i32).contains(&b3));
    let second = run(&[2, 70, 200, -1, -1]);
    assert_eq!(second[m.ctl], 2, "the epoch advanced");
    assert_eq!(second[m.slot_of_block + 1], b1, "block 1 kept its slot");
    assert_eq!(second[m.slot_block + (b1 - 1) as usize], 2);
    assert_eq!(second[m.slot_stamp + (b1 - 1) as usize], 2);
    assert_eq!(second[m.slot_stamp + (b3 - 1) as usize], 2);
}

#[test]
fn resolve_reloads_a_dirtied_block() {
    let (nb, ns) = (8, 4);
    let ctx = Context::new(32, 32);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F16, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F16, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let cells = [66i32, 70];
    let cells_t = input(types::I32, &[cells.len() as i64]);
    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    cells_t.set_i32(&cells);

    let mut backend = cpu();
    let mut compute = |graph_nodes: Vec<Tensor<'_>>| {
        let mut graph = ctx.new_graph(8);
        for t in graph_nodes {
            graph.expand(t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        backend.compute(&graph).unwrap();
    };
    let resolve_node = |rows: &[i32]| {
        sel.set_i32(rows);
        ctx.external_with(
            &RESOLVE,
            types::I32,
            [1, 1, 1, 1],
            &[map, sk, sv, k, v, sel, table],
            &[nb as i32, ns as i32, 0],
        )
    };

    // One resolve loads block 1 (generation 1 on its slot).
    let first = {
        compute(vec![resolve_node(&[1, 66, -1, -1, -1])]);
        map.to_i32()
    };
    let sl = first[m.slot_of_block + 1];
    assert!((1..=ns as i32).contains(&sl), "block 1 placed: {sl}");
    assert_eq!(first[m.slot_gen + (sl - 1) as usize], 1);
    assert_eq!(first[m.blk_dirty + 1], 0, "a load leaves the bit clear");

    // The write-through marks the block: its cells land in the slot, the bit goes up.
    compute(vec![ctx.external_with(
        &SLOT_CELLS,
        types::I32,
        [cells.len() as i64, 1, 1, 1],
        &[cells_t, map],
        &[nb as i32, ns as i32],
    )]);
    assert_eq!(
        map.to_i32()[m.blk_dirty + 1],
        1,
        "the mirror marked the block"
    );

    // A new life writes different data under the same block number.
    let fresh: Vec<f32> = kdat.iter().map(|x| *x + 11.0).collect();
    k.set_f32(&fresh);

    // The next resolve takes the block as a miss: the slot reloads every cell, so the block
    // reads only its new life's data (docs §4.7-3).
    let second = {
        compute(vec![resolve_node(&[1, 66, -1, -1, -1])]);
        map.to_i32()
    };
    assert_eq!(second[m.blk_dirty + 1], 0, "the reload cleared the bit");
    assert_eq!(second[m.ctl], 2, "the epoch advanced");
    let c = counters(&map, &m);
    assert_eq!(
        (c.stale, c.calls, c.misses, c.evicted),
        (1, 2, 2, 0),
        "the heal's reload counted; the freed slot was free, so nothing was evicted"
    );
    let sl2 = second[m.slot_of_block + 1];
    assert!(
        (1..=ns as i32).contains(&sl2),
        "block 1 placed again: {sl2}"
    );
    let sk2 = sk.to_f32();
    for r in 0..ROW as usize {
        for c in 0..KV_BLOCK {
            let dst = ((sl2 - 1) as usize * KV_BLOCK + c) * ROW as usize + r;
            assert_eq!(
                sk2[dst],
                fresh[c * ROW as usize + r],
                "the slot holds the new life's K"
            );
        }
    }
}

#[test]
fn slot_cells_map_residents_and_pad() {
    let (nb, ns) = (8, 4);
    let ctx = Context::new(32, 32);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    // Block 1 resident in slot 2; blocks 3 and 4 not.
    let mut mapdat = vec![0i32; MapLayout::len_with(nb, ns)];
    mapdat[1] = 3; // slot 2, +1-biased
    map.set_i32(&mapdat);
    let cells = [66i32, 70, 200, 260, 999];
    let cells_t = input(types::I32, &[cells.len() as i64]);
    cells_t.set_i32(&cells);

    let mut graph = ctx.new_graph(8);
    let node = ctx.external_with(
        &SLOT_CELLS,
        types::I32,
        [cells.len() as i64, 1, 1, 1],
        &[cells_t, map],
        &[nb as i32, ns as i32],
    );
    graph.expand(node);
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    backend.compute(&graph).unwrap();
    let pad = (ns * KV_BLOCK) as i32;
    assert_eq!(
        node.to_i32(),
        vec![1 * 64 + 2, 1 * 64 + 6, pad, pad, pad],
        "residents to their slot cells, the rest to the pad"
    );
    // The write-through's mark: the resident block's dirty bit went up (docs §4.7-3).
    let m = MapLayout::new(nb, ns);
    assert_eq!(map.to_i32()[m.blk_dirty + 1], 1);
}
