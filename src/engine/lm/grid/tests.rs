use super::{
    BIG_STEP, FOLD_MIN_TOKENS, big_steps_default, first_take, fold_min, grid_take,
    grid_take_folded, next_chunk_len, router_miss,
};

/// The chunk ends of a `prompt`-token prompt in steps of `step` tokens on `grid`, folding last
/// parts of `fold` tokens or more.
fn ends_folded(prompt: usize, step: usize, grid: usize, fold: usize) -> Vec<usize> {
    let (mut at, mut out) = (0, Vec::new());
    while at < prompt {
        let len = step.min(prompt - at);
        at += grid_take_folded(len, grid, fold, at + len == prompt);
        out.push(at);
    }
    out
}

/// [`ends_folded`] without the fold.
fn ends(prompt: usize, step: usize, grid: usize) -> Vec<usize> {
    ends_folded(prompt, step, grid, 0)
}

#[test]
fn off_or_small_steps_keep_the_chunk() {
    assert_eq!(grid_take(8240, 0), 8240);
    assert_eq!(grid_take(4096, 4096), 4096);
    assert_eq!(grid_take(48, 4096), 48);
    assert_eq!(grid_take(4000, 4096), 4000);
}

#[test]
fn bigger_chunks_hold_whole_cells() {
    assert_eq!(grid_take(12288, 4096), 12288);
    assert_eq!(grid_take(8240, 4096), 8192);
    assert_eq!(grid_take(4100, 4096), 4096);
    // A room that is no multiple of the grid (decode rows took some of the step).
    assert_eq!(grid_take(12280, 4096), 8192);
}

#[test]
fn the_tail_runs_as_in_grid_sized_steps() {
    assert_eq!(ends(8240, 12288, 4096), [8192, 8240]);
    assert_eq!(ends(8240, 4096, 4096), [4096, 8192, 8240]);
    assert_eq!(ends(32738, 12288, 4096), [12288, 24576, 28672, 32738]);
    assert_eq!(ends(8192, 12288, 4096), [8192]);
    assert_eq!(ends(3000, 12288, 4096), [3000]);
}

#[test]
fn every_chunk_end_is_one_of_the_grid_sized_steps() {
    for prompt in (1..40_000).step_by(97) {
        let small = ends(prompt, 4096, 4096);
        for step in [8192, 12288, 16384, 10000] {
            let big = ends(prompt, step, 4096);
            assert!(
                big.iter().all(|e| small.contains(e)),
                "prompt {prompt} step {step}: {big:?} vs {small:?}"
            );
            // A part past the last whole cell runs alone, as in the grid-sized steps.
            let tail = prompt % 4096;
            if prompt > 4096 && tail > 0 {
                let n = big.len();
                assert_eq!(big[n - 1] - big[n - 2], tail, "prompt {prompt} step {step}");
            }
        }
    }
}

#[test]
fn a_long_last_part_folds_into_the_cells_before_it() {
    let fold = FOLD_MIN_TOKENS;
    assert_eq!(grid_take_folded(8162, 4096, fold, true), 8162);
    assert_eq!(grid_take_folded(6176, 4096, fold, true), 6176);
    assert_eq!(grid_take_folded(11300, 4096, fold, true), 11300);
    // Too short, not the prompt's end, or off: the cells alone.
    assert_eq!(grid_take_folded(8240, 4096, fold, true), 8192);
    assert_eq!(grid_take_folded(4096 + 2047, 4096, fold, true), 4096);
    assert_eq!(grid_take_folded(8162, 4096, fold, false), 4096);
    assert_eq!(grid_take_folded(8162, 4096, 0, true), 4096);
    assert_eq!(grid_take_folded(8162, 0, fold, true), 8162);
    assert_eq!(grid_take_folded(3000, 4096, fold, true), 3000);
    assert_eq!(ends_folded(32738, 12288, 4096, fold), [12288, 24576, 32738]);
    assert_eq!(ends_folded(8240, 12288, 4096, fold), [8192, 8240]);
    assert_eq!(ends_folded(11300, 12288, 4096, fold), [11300]);
    assert_eq!(ends_folded(16384 + 3000, 12288, 4096, fold), [12288, 19384]);
}

#[test]
fn folded_chunk_ends_stay_on_the_grid_sized_steps() {
    for prompt in (1..40_000).step_by(97) {
        let small = ends(prompt, 4096, 4096);
        for step in [8192, 12288, 16384, 10000] {
            let big = ends_folded(prompt, step, 4096, FOLD_MIN_TOKENS);
            assert!(
                big.iter().all(|e| small.contains(e)),
                "prompt {prompt} step {step}: {big:?} vs {small:?}"
            );
            // A short last part still runs alone; a long one shares the step before it.
            let tail = prompt % 4096;
            if prompt > 4096 && tail > 0 && tail < FOLD_MIN_TOKENS {
                let n = big.len();
                assert_eq!(big[n - 1] - big[n - 2], tail, "prompt {prompt} step {step}");
            }
            assert!(big.len() <= ends(prompt, step, 4096).len());
        }
    }
}

#[test]
fn the_fold_needs_the_router_kernel() {
    assert_eq!(fold_min(false), 0);
    assert_eq!(fold_min(true), FOLD_MIN_TOKENS);
    // The router on cuBLAS: every chunk exactly as the grid alone cuts it (the long last part
    // of 32,738 tokens in steps of 12,288 runs alone).
    for len in (1..40_000).step_by(37) {
        for at_end in [false, true] {
            assert_eq!(
                grid_take_folded(len, 4096, fold_min(false), at_end),
                grid_take(len, 4096),
                "{len} {at_end}"
            );
        }
    }
    let alone = ends_folded(32738, 12288, 4096, fold_min(false));
    assert_eq!(alone, [12288, 24576, 28672, 32738]);
    // Legion's router kernel: one step fewer.
    let folded = ends_folded(32738, 12288, 4096, fold_min(true));
    assert_eq!(folded, [12288, 24576, 32738]);
    // Short last parts run alone either way (6,182 = 4,096 + 2,086 folds; 4,147 does not).
    assert_eq!(ends_folded(6182, 12288, 4096, fold_min(true)), [6182]);
    assert_eq!(
        ends_folded(6182, 12288, 4096, fold_min(false)),
        [4096, 6182]
    );
    assert_eq!(ends_folded(4147, 12288, 4096, fold_min(true)), [4096, 4147]);
    assert_eq!(ends_folded(8224, 12288, 4096, fold_min(true)), [8192, 8224]);
    assert_eq!(ends_folded(11269, 12288, 4096, fold_min(true)), [11269]);
    assert_eq!(
        ends_folded(12309, 12288, 4096, fold_min(true)),
        [12288, 12309]
    );
}

/// Over machines the fold needs every rank's routers on Legion's kernel (#1183): rank 1 of a
/// split by layers holds routers rank 0 never sees, so its hello's miss turns the fold off.
#[test]
fn every_rank_must_take_the_router_kernel() {
    let fold = |own: Option<&str>, peers: &[(usize, Option<&str>)]| {
        let peers: Vec<_> = peers
            .iter()
            .map(|&(r, w)| (r, w.map(String::from)))
            .collect();
        let miss = router_miss(own.map(String::from), &peers);
        (fold_min(miss.is_none()), miss)
    };
    // One machine: its own answer.
    assert_eq!(fold(None, &[]), (FOLD_MIN_TOKENS, None));
    assert_eq!(
        fold(Some("--legion-router is off"), &[]),
        (0, Some("--legion-router is off".into()))
    );
    // A split whose rank 1 qualifies too: the fold.
    assert_eq!(fold(None, &[(1, None)]), (FOLD_MIN_TOKENS, None));
    // Rank 0's routers qualify, rank 1's do not: no fold, rank 1's reason.
    assert_eq!(
        fold(None, &[(1, Some("layer 40: the router has no BF16 copy"))]),
        (
            0,
            Some("rank 1: layer 40: the router has no BF16 copy".into())
        )
    );
    assert_eq!(
        fold(None, &[(1, Some("--legion-router is off"))]),
        (0, Some("rank 1: --legion-router is off".into()))
    );
    // Rank 0's own miss comes first.
    assert_eq!(
        fold(
            Some("no MoE routers"),
            &[(1, Some("--legion-router is off"))]
        ),
        (0, Some("no MoE routers".into()))
    );
    // Tensor parallelism: the first rank that misses.
    assert_eq!(
        fold(None, &[(1, None), (2, Some("x")), (3, Some("y"))]),
        (0, Some("rank 2: x".into()))
    );
    assert_eq!(
        fold(None, &[(1, None), (2, None), (3, None)]),
        (FOLD_MIN_TOKENS, None)
    );
}

#[test]
fn big_steps_default_only_for_a_qwen4exp_moe_alone_on_an_integrated_gpu() {
    let q = Some("qwen4exp");
    assert!(big_steps_default(q, 256, true, 1, 1, false));
    // A discrete GPU, a dense model, another architecture.
    assert!(!big_steps_default(q, 256, false, 1, 1, false));
    assert!(!big_steps_default(q, 0, true, 1, 1, false));
    assert!(!big_steps_default(
        Some("qwen35moe"),
        256,
        true,
        1,
        1,
        false
    ));
    assert!(!big_steps_default(None, 256, true, 1, 1, false));
    // Split over GPUs or machines.
    assert!(!big_steps_default(q, 256, true, 2, 1, false));
    assert!(!big_steps_default(q, 256, true, 1, 2, false));
    assert!(!big_steps_default(q, 256, true, 1, 1, true));
}

#[test]
fn big_steps_cut_prompts_where_the_default_steps_do() {
    // 32,730 tokens: 4,096 x 7 + 4,058 in default steps; 16,384 + 16,346 on the grid with the
    // fold (12,288 cells + a 4,058 last part).
    let grid = crate::engine::lm::MAX_BATCH_TOKENS_INTEGRATED;
    assert_eq!(
        grid_take_folded(BIG_STEP, grid, FOLD_MIN_TOKENS, false),
        BIG_STEP
    );
    assert_eq!(
        grid_take_folded(16_346, grid, FOLD_MIN_TOKENS, true),
        16_346
    );
    // 8,253: 8,192, then the 61 alone, as 4,096 + 4,096 + 61.
    assert_eq!(grid_take_folded(8_253, grid, FOLD_MIN_TOKENS, true), 8_192);
}

/// [`ends_folded`] with the first-cell cap: the first chunk takes at most `first` tokens.
fn ends_first(prompt: usize, step: usize, grid: usize, fold: usize, first: usize) -> Vec<usize> {
    let (mut at, mut out) = (0, Vec::new());
    while at < prompt {
        let len = first_take(step, first, at > 0).min(prompt - at);
        at += grid_take_folded(len, grid, fold, at + len == prompt);
        out.push(at);
    }
    out
}

#[test]
fn first_take_caps_only_a_prompts_first_chunk() {
    assert_eq!(first_take(BIG_STEP, 4096, false), 4096);
    assert_eq!(first_take(BIG_STEP, 4096, true), BIG_STEP);
    assert_eq!(first_take(1000, 4096, false), 1000);
    // Off: the room as it is.
    assert_eq!(first_take(BIG_STEP, 0, false), BIG_STEP);
}

#[test]
fn first_cell_cuts_stay_on_the_default_steps_cuts() {
    let (grid, fold) = (
        crate::engine::lm::MAX_BATCH_TOKENS_INTEGRATED,
        FOLD_MIN_TOKENS,
    );
    // 8,253 tokens: as the 4,096-token steps cut it.
    assert_eq!(
        ends_first(8_253, BIG_STEP, grid, fold, grid),
        ends(8_253, grid, grid)
    );
    assert_eq!(
        ends_first(8_253, BIG_STEP, grid, fold, grid),
        vec![4_096, 8_192, 8_253]
    );
    // 32,730: one cell, then 16,384, then the rest with its 4,058-token last part.
    assert_eq!(
        ends_first(32_730, BIG_STEP, grid, fold, grid),
        vec![4_096, 20_480, 32_730]
    );
    // Every end is a default step's end, or the prompt's end.
    for prompt in [1_972, 4_096, 12_000, 32_730, 122_217] {
        let def = ends(prompt, grid, grid);
        for end in ends_first(prompt, BIG_STEP, grid, fold, grid) {
            assert!(end % grid == 0 || end == prompt || def.contains(&end));
        }
    }
}

#[test]
fn next_chunk_reads_ahead_a_whole_step_after_the_first_cell() {
    assert_eq!(next_chunk_len(4096, BIG_STEP, 4096), BIG_STEP);
    assert_eq!(next_chunk_len(BIG_STEP, BIG_STEP, 4096), BIG_STEP);
    // Without the cap: the chunk's own length, as before.
    assert_eq!(next_chunk_len(4096, BIG_STEP, 0), 4096);
    assert_eq!(next_chunk_len(1024, 4096, 0), 1024);
}

#[test]
fn ranks_must_share_the_router_cell() {
    use super::same_router_cell;
    assert!(same_router_cell(1, 0, 0).is_ok());
    assert!(same_router_cell(1, 4096, 4096).is_ok());
    let e = same_router_cell(2, 8192, 4096).unwrap_err();
    assert!(e.contains("rank 2") && e.contains("8192") && e.contains("4096"));
    assert!(same_router_cell(1, 0, 4096).is_err());
}

#[test]
fn shared_steps_keep_the_default_step() {
    use super::shared_step_cap;
    let cell = crate::engine::lm::MAX_BATCH_TOKENS_INTEGRATED;
    // A prompt alone: the big step.
    assert_eq!(shared_step_cap(BIG_STEP, cell, false), BIG_STEP);
    // Beside decoding rows or other prompts: one cell, as the default steps; 8 decoding rows
    // then leave a prompt 4,088 tokens, as before.
    assert_eq!(shared_step_cap(BIG_STEP, cell, true), cell);
    assert_eq!(shared_step_cap(BIG_STEP, cell, true) - 8, 4_088);
    assert_eq!(shared_step_cap(usize::MAX, cell, true), cell);
    // Without the big steps' default: as it is.
    assert_eq!(shared_step_cap(BIG_STEP, 0, true), BIG_STEP);
}
