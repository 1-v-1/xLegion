use super::*;

#[test]
fn caps() {
    assert_eq!(draft_cap(4, 100, 10, 8192, 50), 4);
    // Two tokens left: one draft plus the bonus.
    assert_eq!(draft_cap(4, 12, 10, 8192, 50), 1);
    assert_eq!(draft_cap(4, 11, 10, 8192, 50), 0);
    assert_eq!(draft_cap(4, 10, 10, 8192, 50), 0);
    // Context: positions n_past..=n_past + k must stay below max_ctx.
    assert_eq!(draft_cap(4, 100, 10, 53, 50), 2);
    assert_eq!(draft_cap(4, 100, 10, 51, 50), 0);
}

#[test]
fn kinds_pick_their_drafters() {
    let info = TargetInfo {
        n_layer: 4,
        n_embd: 64,
        n_vocab: 259,
        model: "tiny.gguf".into(),
        draft: None,
        gpu: false,
        threads: 1,
        ctx_size: 512,
        max_seqs: 4,
        use_ref: true,
    };
    let cfg = |kind| SpecConfig {
        kind,
        k: 4,
        ..Default::default()
    };
    assert!(matches!(
        Drafting::new(&cfg(SpecKind::None), &info, 0, None, false),
        Ok(Drafting::Off)
    ));
    assert!(matches!(
        Drafting::new(&cfg(SpecKind::Ngram), &info, 0, None, false),
        Ok(Drafting::Tokens(_))
    ));
    assert!(matches!(
        Drafting::new(&cfg(SpecKind::Mtp), &info, 0, None, false),
        Ok(Drafting::Mtp(_))
    ));
}

/// A greedy target over `rows` (device argmax, logits), stop token 9 masked on the first row.
fn greedy_target<'s>(
    sampler: &'s mut Sampler,
    rows: Vec<(u32, Vec<f32>)>,
    device_picks: bool,
) -> SeqTarget<'s> {
    SeqTarget {
        sampler,
        rows,
        keep_raw: false,
        device_picks,
        raw: Vec::new(),
        mask_rows: 1,
        stop_tokens: &[9],
    }
}

fn greedy() -> Sampler {
    Sampler::new(&crate::engine::SamplingParams {
        temperature: 0.0,
        ..Default::default()
    })
}

#[test]
fn device_picks_skip_the_scan_unless_a_masked_stop_token_won() {
    // The rows' own argmax is token 3; the device argmax given differs, so the result shows
    // which of the two was used.
    let row = |hot: usize| {
        let mut r = vec![0.0f32; 16];
        r[hot] = 1.0;
        r[9] = 0.5;
        r
    };
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(5, row(3)), (7, row(3))], true);
    assert_eq!(t.dist(0), Dist::Greedy(5));
    assert_eq!(t.dist(1), Dist::Greedy(7));
    // Device argmax 9 is a stop token below min_tokens (row 0): the row is masked and scanned.
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(9, row(3)), (9, row(3))], true);
    assert_eq!(t.dist(0), Dist::Greedy(3));
    // Past min_tokens (row 1) a stop token is the pick.
    assert_eq!(t.dist(1), Dist::Greedy(9));
    // Without device picks the rows are scanned as before.
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(5, row(3)), (7, row(3))], false);
    assert_eq!(t.dist(0), Dist::Greedy(3));
    assert_eq!(t.dist(1), Dist::Greedy(3));
}

#[test]
fn device_picks_equal_the_masked_host_argmax() {
    // Rows with ties at the top: the first of the largest (the device argmax of a model with
    // `argmax_first_of_ties`) is the masked row's greedy pick whenever it is not masked.
    let mut rng = crate::engine::sampling::Rng::new(11);
    for _ in 0..2000 {
        let row: Vec<f32> = (0..64).map(|_| (rng.next_u64() % 6) as f32).collect();
        let device = crate::engine::sampling::argmax(&row) as u32;
        let stop = (rng.next_u64() % 64) as u32;
        let stops = [stop];
        let mut s = greedy();
        let mut host = SeqTarget {
            stop_tokens: &stops,
            ..greedy_target(&mut s, vec![(device, row.clone())], false)
        };
        let want = host.dist(0);
        let mut s = greedy();
        let mut fast = SeqTarget {
            stop_tokens: &stops,
            ..greedy_target(&mut s, vec![(device, row)], true)
        };
        assert_eq!(fast.dist(0), want);
    }
}

#[test]
fn device_take_in_reads_the_tail_and_its_pending_row() {
    // The pieces end TAKE_IN_TAIL rows before the end; the last piece's last row is pending.
    let ran = 4096;
    let mut skip = 0;
    while ran - skip > TAKE_IN_TAIL {
        skip += TAKE_IN_PIECE.min(ran - skip - TAKE_IN_TAIL);
    }
    assert_eq!(take_in_host_from(ran), skip - 1);
    assert_eq!(take_in_host_from(TAKE_IN_TAIL + 2), 1);
    assert_eq!(take_in_host_from(3), 0);
}

#[test]
fn device_take_in_room_covers_the_bonus_token_and_drafts() {
    use crate::model::core::KV_BLOCK;
    let k = 3;
    // A block-aligned prompt read in one chunk: the bonus token and the drafts sit in a block
    // past the prompt's, taken before the step.
    let prompt = 4 * KV_BLOCK;
    let room = device_take_in_room(prompt, 0, prompt, k, false).unwrap();
    assert_eq!(room, prompt + k);
    assert_eq!(room.div_ceil(KV_BLOCK), 5);
    // The last chunk of a longer one, and of one ending a token before its last block's end.
    assert_eq!(
        device_take_in_room(prompt, KV_BLOCK, prompt - KV_BLOCK, k, false),
        Some(prompt + k)
    );
    assert_eq!(
        device_take_in_room(prompt - 1, KV_BLOCK, prompt - 1 - KV_BLOCK, k, false),
        Some(prompt - 1 + k)
    );
    // A chunk with more than a block after it: its own tokens, which the plan already holds.
    assert_eq!(
        device_take_in_room(prompt, 0, 2 * KV_BLOCK, k, false),
        Some(2 * KV_BLOCK)
    );
    // At most a block after it: left for the next step; a short chunk: on the host.
    assert_eq!(device_take_in_room(prompt, 0, 3 * KV_BLOCK, k, false), None);
    assert_eq!(
        device_take_in_room(
            prompt,
            prompt - TAKE_IN_TAIL - 1,
            TAKE_IN_TAIL + 1,
            k,
            false
        ),
        None
    );
    assert!(
        device_take_in_room(
            prompt,
            prompt - TAKE_IN_TAIL - 2,
            TAKE_IN_TAIL + 2,
            k,
            false
        )
        .is_some()
    );
}

#[test]
fn device_take_in_room_now_keeps_the_chunk_before_a_short_rest() {
    use crate::model::core::KV_BLOCK;
    let (prompt, k) = (4 * KV_BLOCK + 61, 3);
    // The chunk that leaves 61 tokens: on the device and taken in at once, its own tokens.
    let len = 4 * KV_BLOCK;
    assert_eq!(device_take_in_room(prompt, 0, len, k, false), None);
    assert_eq!(device_take_in_room(prompt, 0, len, k, true), Some(len));
    // A short chunk stays on the host, and a chunk that ends the prompt is unchanged.
    let tail = TAKE_IN_TAIL + 1;
    assert_eq!(
        device_take_in_room(prompt, prompt - tail, tail, k, true),
        None
    );
    assert_eq!(
        device_take_in_room(prompt, len, prompt - len, k, true),
        device_take_in_room(prompt, len, prompt - len, k, false)
    );
}

#[test]
fn take_in_now_by_default_except_on_discrete_v100s() {
    // An integrated GPU (GB10) and a PCIe one (RTX 4090) take in now; an AC922's V100s defer.
    assert!(take_in_now_default(true, false));
    assert!(take_in_now_default(false, false));
    assert!(!take_in_now_default(false, true));
    assert!(take_in_now_default(true, true));
}

#[test]
fn a_pass_reads_its_new_drafts_and_the_padding_of_rows_done() {
    let fed: Vec<u32> = (1..=10).collect();
    let row = |drafts, new, done| PassRow {
        k: 0,
        drafts,
        new,
        done,
    };
    let d = [(50, 0.9), (51, 0.8)];
    // Going on: its new draft, after the last 8 tokens fed and its drafts before it.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], true, false), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50], 1));
    // At its cap: the new draft only (a verify step of 3 rows: bonus and two drafts).
    let (all, n) = pass_tokens(&fed, &row(&d, true, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 51], 1));
    // Under the floor after one draft: the bonus token again, as the verify step pads.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], false, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 10], 1));
    // Under the floor at once: two pads.
    let (all, n) = pass_tokens(&fed, &row(&[], false, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 10, 10], 2));
    // No row drafted (a decode step follows) or the padding unknown: nothing.
    assert_eq!(pass_tokens(&fed, &row(&[], false, true), 3, false).1, 0);
    assert_eq!(pass_tokens(&fed, &row(&[], false, true), 0, true).1, 0);
    // At its cap of one with three rows a sequence: the new draft and one pad.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], true, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 10], 2));
    assert_eq!(pass_tokens(&[], &row(&[], false, true), 3, true).1, 0);
}
