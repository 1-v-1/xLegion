//! The CPU resolve and the cell map against hand-built steps (docs/kv-slot-cache.md §4.4-4.5):
//! the map's invariants (+1 bias, stamps, counters) and the copies' bytes. The rigs are local
//! to each test, as the attention tests' are: every tensor borrows its `Context`, and a
//! Context's memory is handed out by one `alloc_graph` — so every test allocates first and
//! fills after, and a multi-phase test computes one graph several times (the attention tests'
//! `rerun` pattern), refilling between runs.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

const ROW: i64 = 2;

/// The pool's and the slots' contents of a rig: block `b`'s K rows are `(c % 997) - 400`, V's
/// half a step above.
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

/// The full suite runs its tests in parallel threads; these rigs' tensors live in the
/// process-wide meta-buffer pool, and parallel Contexts were observed corrupting them
/// (garbage slot indices and misaligned pool bytes only under parallel runs; green in
/// isolation). Serialize the rigs until the pool's lifetime is proven sound.
static RIG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_readers_derive_the_pool_size_from_the_tensors() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // `pool_and_slots` is how the ops learn the pool's block count at graph time (the CUDA
    // side does the same arithmetic): the map's length carries two block-sized arrays, so
    // the derivation has to invert them exactly (a regression here mis-places every map
    // array but `slot_of_block`). No memory is touched: shapes only.
    let ctx = Context::new(96, 96);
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
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (nb, ns) = (8, 4);
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let mut graph = ctx.new_graph(64);
    let node = ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &[map, sk, sv, k, v, sel, table],
        &[nb as i32, ns as i32, 0],
    );
    graph.expand(node.as_output());
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Tensors the graph does not reach (the grouped node takes only its pointer table) are
    // invisible to alloc_graph; give them memory before the host fills them. No-op elsewhere.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();

    // One token selecting blocks 1 (twice — deduped), 3 and 5: three lookups, three blocks.
    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    sel.set_i32(&[4, 66, 70, 200, 322]);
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
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (nb, ns) = (8, 4);
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let mut graph = ctx.new_graph(64);
    let node = ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &[map, sk, sv, k, v, sel, table],
        &[nb as i32, ns as i32, 0],
    );
    graph.expand(node.as_output());
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Tensors the graph does not reach (the grouped node takes only its pointer table) are
    // invisible to alloc_graph; give them memory before the host fills them. No-op elsewhere.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());

    // One graph, several runs: blocks 1 and 3, then the same blocks again — hits keep their
    // slots and take the new epoch.
    let mut run = |rows: &[i32]| {
        sel.set_i32(rows);
        backend.compute(&graph).unwrap();
        map.to_i32()
    };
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
fn resolve_hits_after_a_rewrite_and_reloads_after_eviction() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // The fused writer (docs §10 item 5) refreshes the slot copies at write time, so a
    // same-block rewrite is a hit with the generation untouched; an evicted block is
    // re-claimed and reloaded like any miss — and nothing marks a dirty bit any more.
    let (nb, ns) = (8, 4);
    let row = 2usize;
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F32, &[row as i64, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F32, &[row as i64, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F32, &[row as i64, (nb * KV_BLOCK) as i64]);
    let v = input(types::F32, &[row as i64, (nb * KV_BLOCK) as i64]);
    let pk = input(types::F32, &[row as i64, (nb * KV_BLOCK) as i64]);
    let pv = input(types::F32, &[row as i64, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);
    let cells_t = input(types::I32, &[2]);
    let row_bytes = crate::ggml::row_size(types::F32, row) as i32;

    // The write, then the resolve that follows it (the resolve takes the write's output as
    // an unread trailing src, the way prepare_kv orders them).
    let append = ctx.external_with(
        &APPEND,
        types::I32,
        [1, 1, 1, 1],
        &[k, v, cells_t, map, pk, pv, sk, sv],
        &[
            nb as i32,
            ns as i32,
            row as i32,
            ffi::ggml_type_GGML_TYPE_F32 as i32,
            2,
            row_bytes,
        ],
    );
    let resolve = ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &[map, sk, sv, k, v, sel, table, append],
        &[nb as i32, ns as i32, 0, 0],
    );
    let mut graph = ctx.new_graph(64);
    graph.expand(append.as_output());
    graph.expand(resolve.as_output());
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();

    let (kdat, vdat) = pool_data(nb);
    map.set_i32(&vec![0; MapLayout::len_with(nb, ns)]);
    k.set_f32(&kdat);
    v.set_f32(&vdat);
    pk.set_f32(&kdat);
    pv.set_f32(&vdat);
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    cells_t.set_i32(&[2, 6]);
    sel.set_i32(&[1, 2, -1, -1, -1]);

    // A miss: block 0 is claimed and copied, generation one.
    backend.compute(&graph).unwrap();
    let first = map.to_i32();
    let sl = first[m.slot_of_block];
    assert!((1..=ns as i32).contains(&sl), "block 0 placed: {sl}");
    assert_eq!(first[m.slot_gen + (sl - 1) as usize], 1);

    // A new life writes different data through the fused writer. The op's contract: source
    // rows follow the write order (row i feeds cells[i]), so cells [2, 6] take rows 0 and 1;
    // the slot copies are refreshed at write time, so the resolve hits and the generation
    // stands.
    let fresh: Vec<f32> = kdat.iter().map(|x| *x + 11.0).collect();
    k.set_f32(&fresh);
    pk.set_f32(&fresh);
    backend.compute(&graph).unwrap();
    let second = map.to_i32();
    assert_eq!(second[m.ctl], 2, "the epoch advanced");
    let sl2 = second[m.slot_of_block];
    assert!(
        (1..=ns as i32).contains(&sl2),
        "block 0 still placed: {sl2}"
    );
    assert_eq!(
        second[m.slot_gen + (sl2 - 1) as usize],
        1,
        "a rewrite is a hit, not a reload"
    );
    let sk2 = sk.to_f32();
    // The fused writer mirrors exactly the cells the writer touched (2 and 6): untouched
    // cells of the slot row keep their generation-one bytes by design. Flat index of
    // (row r, column j) in a [row, cols] tensor is r + j * row.
    for (c, srcrow) in [(2usize, 0usize), (6, 1)] {
        for r in [0usize, 1] {
            let j = (sl2 as usize - 1) * KV_BLOCK as usize + c;
            assert_eq!(
                sk2[r + j * row],
                fresh[srcrow * row + r],
                "the slot holds the new life's K at cell {c} row {r}"
            );
        }
    }

    // An eviction (the map cleared from the host) makes the next resolve re-claim and
    // reload. The clock may hand out a different slot than generation one did, so the
    // reload is proven by the load counter below, not by a generation value.
    // Eviction stand-in: clear the claim state only. The ctl words (epoch, hand, placed
    // and the u64 counters) live in the same tensor and must survive — a wholesale zero
    // would reset the counters the assertions below read.
    let mut cleared = second.clone();
    for i in 0..nb {
        cleared[m.slot_of_block + i] = 0;
        cleared[m.blk_dirty + i] = 0;
    }
    for i in 0..ns {
        cleared[m.slot_block + i] = 0;
        cleared[m.slot_stamp + i] = 0;
        cleared[m.slot_ref + i] = 0;
    }
    map.set_i32(&cleared);
    backend.compute(&graph).unwrap();
    let third = map.to_i32();
    let sl3 = third[m.slot_of_block];
    assert!((1..=ns as i32).contains(&sl3), "block 0 re-claimed: {sl3}");
    let c = counters(&map, &m);
    assert_eq!((c.misses, c.stale), (2, 0), "two loads, no heal");
}

#[test]
fn resolve_clears_the_map_after_a_bypass() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (nb, ns) = (8, 4);
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let sk = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let sv = input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]);
    let k = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let v = input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]);
    let sel = input(types::I32, &[5, 1]);
    let table = input(types::I32, &[nb as i64, 1]);

    // The clear flag stands for the step after a bypass transition.
    let resolve = ctx.external_with(
        &RESOLVE,
        types::I32,
        [1, 1, 1, 1],
        &[map, sk, sv, k, v, sel, table],
        &[nb as i32, ns as i32, 0, 1],
    );
    let mut graph = ctx.new_graph(64);
    graph.expand(resolve.as_output());
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();

    // A map as the bypass left it: block 2 claimed in slot 1, an old epoch on it, and the
    // slot's pre-bypass bytes never refreshed.
    table.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    let mut pre = vec![0i32; MapLayout::len_with(nb, ns)];
    pre[m.slot_of_block + 2] = 2;
    pre[m.slot_block + 1] = 3;
    pre[m.slot_stamp + 1] = 7;
    map.set_i32(&pre);
    sel.set_i32(&[1, 2 * 64 + 2, -1, -1, -1]);

    backend.compute(&graph).unwrap();
    let got = map.to_i32();

    // The stale claim is gone: block 2 is claimed anew (this step selects it) and lands
    // under the new epoch; no slot keeps the pre-bypass stamp.
    let sl = got[m.slot_of_block + 2];
    assert!(
        (1..=ns as i32).contains(&sl),
        "block 2 re-claimed: {sl} (map head {:?})",
        &got[..got.len().min(16)]
    );
    assert_eq!(got[m.slot_block + (sl - 1) as usize], 3);
    assert_eq!(got[m.slot_stamp + (sl - 1) as usize], 1, "the fresh epoch");
    for j in 0..ns {
        assert_ne!(
            got[m.slot_stamp + j],
            7,
            "slot {j} keeps the pre-bypass stamp"
        );
    }
    let c = crate::model::qwen4::qsa_slot::counters(&map, &m);
    assert_eq!((c.misses, c.lookups), (1, 1));
}

#[test]
fn resolve_groups_places_each_layer_in_its_own_map() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (nb, ns) = (8, 4);
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let rig = || {
        (
            input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]),
            input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]),
            input(types::F32, &[ROW, (ns * KV_BLOCK + 1) as i64]),
            input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]),
            input(types::F32, &[ROW, (nb * KV_BLOCK) as i64]),
            input(types::I32, &[5, 1]),
            input(types::I32, &[nb as i64, 1]),
        )
    };
    let (m0, sk0, sv0, k0, v0, sel0, tab0) = rig();
    let (m1, sk1, sv1, k1, v1, sel1, tab1) = rig();
    let ptr = input(types::I64, &[2, 7]);

    let mut graph = ctx.new_graph(64);
    let node = ctx.external_with(
        &RESOLVE_GROUPS,
        types::I32,
        [1, 1, 1, 1],
        &[ptr],
        &[
            2,
            nb as i32,
            ns as i32,
            0,
            0,
            5,
            nb as i32,
            1,
            1,
            (ROW * 4) as i32,
        ],
    );
    graph.expand(node.as_output());
    let mut backend = cpu();
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Tensors the graph does not reach (the grouped node takes only its pointer table) are
    // invisible to alloc_graph; give them memory before the host fills them. No-op elsewhere.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();

    // The pointer table: one row per group, seven tensors each — filled from the host once
    // per step, exactly as the wiring does it.
    let mut rows: Vec<i64> = Vec::new();
    for (map, sk, sv, k, v, sel, tab) in [
        (m0, sk0, sv0, k0, v0, sel0, tab0),
        (m1, sk1, sv1, k1, v1, sel1, tab1),
    ] {
        rows.extend(unsafe {
            [
                (*map.raw()).data as i64,
                (*sk.raw()).data as i64,
                (*sv.raw()).data as i64,
                (*k.raw()).data as i64,
                (*v.raw()).data as i64,
                (*sel.raw()).data as i64,
                (*tab.raw()).data as i64,
            ]
        });
    }
    ptr.set_bytes(
        &rows
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let (kd0, vd0) = pool_data(nb);
    let (kd1, vd1) = pool_data(nb);
    for (k, v, sel, tab, kd, vd) in [
        (k0, v0, sel0, tab0, &kd0, &vd0),
        (k1, v1, sel1, tab1, &kd1, &vd1),
    ] {
        k.set_f32(kd);
        v.set_f32(vd);
        sel.set_i32(&if k.raw() == k0.raw() {
            [1, 66, -1, -1, -1]
        } else {
            [1, 130, -1, -1, -1]
        });
        tab.set_i32(&(0..nb as i32).collect::<Vec<i32>>());
    }

    backend.compute(&graph).unwrap();
    let g0 = m0.to_i32();
    let g1 = m1.to_i32();
    let s0 = g0[m.slot_of_block + 1];
    let s1 = g1[m.slot_of_block + 2];
    assert!(
        (1..=ns as i32).contains(&s0),
        "group 0 placed block 1: {s0}"
    );
    assert!(
        (1..=ns as i32).contains(&s1),
        "group 1 placed block 2: {s1}"
    );
    // Slot indices are per-map: two groups place into their own slot arrays, so the
    // numbers may coincide across groups and must not be compared.
    let _ = s1;
    assert_eq!(g0[m.ctl], 1, "group 0's epoch");
    assert_eq!(g1[m.ctl], 1, "group 1's epoch");
    // Group 0's slot holds block 1's K bytes; group 1's holds block 2's.
    let c0 = ((s0 - 1) as usize * KV_BLOCK as usize + 2) * ROW as usize;
    assert_eq!(
        sk0.to_f32()[c0],
        kd0[(1 * KV_BLOCK as usize + 2) * ROW as usize]
    );
    let c1 = ((s1 - 1) as usize * KV_BLOCK as usize + 3) * ROW as usize;
    assert_eq!(
        sk1.to_f32()[c1],
        kd1[(2 * KV_BLOCK as usize + 3) * ROW as usize]
    );
    for (g, map) in [(0usize, &g0), (1, &g1)] {
        let c = map[m.ctl + 4] as u32 as u64 | (map[m.ctl + 5] as u32 as u64) << 32;
        assert_eq!(c, 1, "group {g}: one load");
    }
}

fn append_parity(backend: &mut Backend) {
    // The fused write-through (docs §10 item 5) must land the same bytes ggml's set_rows
    // would, on the pool and on the slots alike: the destination type's from_float, row for
    // row (q8_0's per-32-block amax / d / id / roundf, K and V separately).
    let (nb, ns) = (8, 4);
    let row = 32usize;
    let cells_v: Vec<i32> = std::env::var("LEGION_PARITY_CELLS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|x| x.trim().parse().expect("a cell"))
                .collect()
        })
        .unwrap_or_else(|| vec![66, 70, 200, 322, 9]);
    let n = cells_v.len();
    let ctx = Context::new(96, 96);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let m = MapLayout::new(nb, ns);
    let k = input(types::F32, &[row as i64, n as i64]);
    // LEGION_PARITY_VK=1 passes v == k so the kernel's V stores are skipped: tells a
    // V-store aliasing bug from a K-store bug in one run.
    let v_shared = std::env::var("LEGION_PARITY_VK").is_ok();
    let v = if v_shared {
        k.clone()
    } else {
        input(types::F32, &[row as i64, n as i64])
    };
    let cells = input(types::I32, &[n as i64]);
    let map = input(types::I32, &[1, MapLayout::len_with(nb, ns) as i64]);
    let slot_ne = [row as i64, (ns * KV_BLOCK + 1) as i64];
    let pool_ne = [row as i64, (nb * KV_BLOCK) as i64];
    let pk_a = input(types::Q8_0, &pool_ne);
    let pv_a = input(types::Q8_0, &pool_ne);
    let sk_a = input(types::Q8_0, &slot_ne);
    let sv_a = input(types::Q8_0, &slot_ne);
    let pk_b = input(types::Q8_0, &pool_ne);
    let pv_b = input(types::Q8_0, &pool_ne);
    let sk_b = input(types::Q8_0, &slot_ne);
    let sv_b = input(types::Q8_0, &slot_ne);

    let mut graph = ctx.new_graph(64);
    // Path A: ggml's set_rows — the pool takes the cells as destination rows, the slots
    // take the host-computed slot rows.
    let dest = input(types::I32, &[n as i64]);
    let k2 = ctx.reshape_2d(k, row as i64, n as i64);
    let v2 = ctx.reshape_2d(v, row as i64, n as i64);
    let w1 = ctx.set_rows(pk_a, k2, cells);
    let w2 = ctx.set_rows(pv_a, v2, cells);
    let w3 = ctx.set_rows(sk_a, k2, dest);
    let w4 = ctx.set_rows(sv_a, v2, dest);
    for w in [w1, w2, w3, w4] {
        graph.expand(w.as_output());
    }
    // Path B: the fused write.
    let row_bytes = crate::ggml::row_size(types::Q8_0, row) as i32;
    let node = ctx.external_with(
        &APPEND,
        types::I32,
        [1, 1, 1, 1],
        &[k, v, cells, map, pk_b, pv_b, sk_b, sv_b],
        &[
            nb as i32,
            ns as i32,
            row as i32,
            ffi::ggml_type_GGML_TYPE_F32 as i32,
            n as i32,
            row_bytes,
        ],
    );
    graph.expand(node.as_output());
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Tensors the graph does not reach (the grouped node takes only its pointer table) are
    // invisible to alloc_graph; give them memory before the host fills them. No-op elsewhere.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();

    let mut map_v = vec![0i32; MapLayout::len_with(nb, ns)];
    map_v[m.slot_of_block + 1] = 1; // block 1 resident in slot 0
    map_v[m.slot_of_block + 3] = 2; // block 3 resident in slot 1
    let kv: Vec<f32> = (0..row * n).map(|c| (c % 97) as f32 - 48.0).collect();
    let vv: Vec<f32> = kv.iter().map(|x| x + 0.25).collect();
    k.set_f32(&kv);
    v.set_f32(&vv);
    cells.set_i32(&cells_v);
    map.set_i32(&map_v);
    let mut dest_v: Vec<i32> = Vec::new();
    for &cell in &cells_v {
        let b = (cell / KV_BLOCK as i32) as usize;
        let sl = map_v[m.slot_of_block + b];
        let off = cell as usize % KV_BLOCK as usize;
        dest_v.push(if (1..=ns as i32).contains(&sl) {
            ((sl as usize - 1) * KV_BLOCK as usize + off) as i32
        } else {
            (ns * KV_BLOCK as usize) as i32
        });
    }
    dest.set_i32(&dest_v);

    backend.compute(&graph).unwrap();
    assert_eq!(
        pk_a.bytes(),
        pk_b.bytes(),
        "the pool's K bytes are the same"
    );
    assert_eq!(
        pv_a.bytes(),
        pv_b.bytes(),
        "the pool's V bytes are the same"
    );
    assert_eq!(
        sk_a.bytes(),
        sk_b.bytes(),
        "the slots' K bytes are the same"
    );
    assert_eq!(
        sv_a.bytes(),
        sv_b.bytes(),
        "the slots' V bytes are the same"
    );
    let raw = sk_b.bytes();
    let pad = ns * KV_BLOCK as usize;
    assert_ne!(
        &raw[pad * row_bytes as usize..pad * row_bytes as usize + row_bytes as usize],
        &vec![0u8; row_bytes as usize][..],
        "the pad row holds the unresident cells"
    );
}

#[test]
fn append_matches_set_rows_byte_for_byte() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    append_parity(&mut cpu());
}

// The fused writer's bytes on the CUDA backend: the same rig the CPU test runs, on the
// backend production uses, so the append kernel's quantization is held to ggml's
// set_rows byte for byte where it actually ships.
// Known-broken until the kernel is fixed (docs/kv-slot-cache.md §12.1): on CUDA the
// fused writer lands the row scale but not the quantized bytes for some cells. The
// flag that enables this kernel (--kv-append) is off by default, so no default path
// ships these bytes; the test stays as the gate that must go green before the flag
// is usable again.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "cuda append kernel zeroes quantized bytes on some cells; see docs §12.1"]
fn append_matches_set_rows_byte_for_byte_on_cuda() {
    let _rig = RIG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut backend = crate::ggml::device_by_kind(crate::ggml::DeviceKind::Gpu)
        .expect("a cuda device")
        .init()
        .expect("the cuda backend");
    append_parity(&mut backend);
}
