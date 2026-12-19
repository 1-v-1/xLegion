use super::BypassState;
use super::*;

fn indexed_all(il: usize) -> bool {
    il < 4
}

#[test]
fn off_and_empty_models_have_no_plan() {
    assert_eq!(plan(0, 48, indexed_all), None);
    // A model whose attention is not sparse has no layers to give slots to.
    assert_eq!(plan(98304, 48, |_| false), None);
}

#[test]
fn the_plan_takes_the_indexed_layers() {
    let p = plan(98304, 48, indexed_all).unwrap();
    assert_eq!(p.layers, vec![0, 1, 2, 3]);
    assert_eq!(p.n_slots, 98304 / KV_BLOCK);
    assert_eq!(p.tokens, p.n_slots * KV_BLOCK);
}

#[test]
fn small_requests_are_raised_to_the_kernel_floor() {
    // Below the resolve kernel's clock-sweep floor (1,024 slots) the plan is raised to it,
    // and Strata's 20,480-token resident minimum stays under that floor.
    let p = plan(1, 48, indexed_all).unwrap();
    assert_eq!(p.n_slots, KV_SLOT_CACHE_MIN_TOKENS / KV_BLOCK);
    assert_eq!(p.n_slots, 1024);
    assert_eq!(p.tokens, KV_SLOT_CACHE_MIN_TOKENS);
    // Just above the floor: kept as asked (a multiple of a block; the rest rounds down).
    let p = plan(KV_SLOT_CACHE_MIN_TOKENS + 64, 48, indexed_all).unwrap();
    assert_eq!(p.n_slots, 1025);
}

#[test]
fn the_map_layout_is_contiguous_and_covers_every_array() {
    let (n_blocks, n_slots) = (500, 1024);
    let m = MapLayout::new(n_blocks, n_slots);
    assert_eq!(m.slot_of_block, 0);
    assert_eq!(
        m.blk_dirty, n_blocks,
        "the dirty bit is per block, after the map"
    );
    assert_eq!(m.slot_block, 2 * n_blocks);
    assert_eq!(m.slot_stamp, 2 * n_blocks + n_slots);
    assert_eq!(m.slot_ref, 2 * n_blocks + 2 * n_slots);
    assert_eq!(m.slot_gen, 2 * n_blocks + 3 * n_slots);
    assert_eq!(m.ctl, 2 * n_blocks + 4 * n_slots);
    assert_eq!(m.miss_block, m.ctl + MAP_CTL_INTS);
    assert_eq!(m.miss_slot, m.miss_block + n_slots);
    assert_eq!(
        MapLayout::len_with(n_blocks, n_slots),
        m.miss_slot + n_slots,
        "the length covers the last miss list"
    );
}

#[test]
fn the_map_length_inverts_exactly() {
    // Every reader derives the pool's block count from the map tensor's length and the slots'
    // count (`pool_and_slots`, `Operands::of`): the two block-sized arrays make it a division,
    // and it has to come back exact for every size the engine can build.
    for &(nb, ns) in &[
        (1, 1),
        (8, 4),
        (500, 1024),
        (3125, 1536),
        (0, 1024),
        (1024, 0),
    ] {
        assert_eq!(
            MapLayout::blocks_of_len(MapLayout::len_with(nb, ns), ns),
            nb,
            "{nb} blocks over {ns} slots"
        );
    }
}

#[test]
fn yielded_blocks_cover_the_slot_bytes() {
    // A block's bytes over all layers do not divide the slot bytes evenly: the device segment
    // gives up whole blocks, rounding up.
    assert_eq!(slot_blocks(1000, 2500), 3);
    assert_eq!(slot_blocks(1000, 3000), 3);
    assert_eq!(
        slot_blocks(0, 10),
        10,
        "a zero block size never divides by zero"
    );
}

#[test]
fn the_bypass_hysteresis_flaps_only_at_the_edges() {
    let mut st = BypassState::default();
    // Three consecutive polls at or under 90% of the slots stand the bypass up…
    assert!(!st.step(50, 100));
    assert!(!st.step(50, 100));
    assert!(st.step(50, 100));
    // …and it holds through everything under 95%.
    assert!(st.step(94, 100));
    assert!(st.step(95, 100));
    // Three consecutive polls at or over 95% stand it back down.
    assert!(st.step(96, 100));
    assert!(st.step(96, 100));
    assert!(!st.step(96, 100));
    // A single good poll does not bring it back: the streak restarts.
    assert!(!st.step(50, 100));
    assert!(!st.step(50, 100));
    assert!(st.step(50, 100));
    // No slots, no bypass.
    let mut empty = BypassState::default();
    assert!(!empty.step(0, 0));
}

#[test]
fn the_guard_covers_one_call_distinct_blocks() {
    // Strata's bound: n_q × (cap / page + 2) blocks. A verify step of 3 tokens over 4
    // sequences selecting 2048 cells: 12 × (32 + 2) blocks = 408 blocks = 26112 tokens.
    assert_eq!(guard_tokens(12, 2048), 12 * 34 * 64);
    assert_eq!(guard_tokens(12, 2048), 26_112);
    // No sparse attention: no guard.
    assert_eq!(guard_tokens(12, 0), 0);
    // A single-token decode step is guarded too, at one token's worth.
    assert_eq!(guard_tokens(1, 2048), 34 * 64);
}
