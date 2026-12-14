use super::{chunk_logits, rows, score, scored_rows};
use crate::engine::PromptLogprobs;
use crate::model::core::Logits;

fn last(n: u32) -> PromptLogprobs {
    PromptLogprobs { last: n, top: 0 }
}

#[test]
fn rows_cover_the_scored_tail_and_the_last_position() {
    // 10 tokens, the last 3 scored: positions 6, 7, 8 score tokens 7, 8, 9; 9 is the output's.
    assert_eq!(rows(last(3), 10, 10, 10), 4);
    // In chunks of 8 + 2: two rows each.
    assert_eq!(rows(last(3), 8, 8, 10), 2);
    assert_eq!(rows(last(3), 2, 10, 10), 2);
    // A chunk before the tail returns none.
    assert_eq!(rows(last(3), 4, 4, 10), 0);
    // A tail longer than the prompt: every row (the first token is not scored).
    assert_eq!(rows(last(50), 10, 10, 10), 10);
    assert_eq!(rows(last(9), 6, 6, 10), 6);
    assert_eq!(rows(last(9), 4, 10, 10), 4);
}

#[test]
fn scored_rows_start_at_the_tail_and_leave_the_output_row() {
    // 10 tokens, the last 3 scored: rows of positions 6, 7, 8 (9 samples the output).
    assert_eq!(scored_rows(last(3), 10, 10, 10), (6, 3));
    // Chunks of 8 + 2: positions 6, 7, then 8 (9 samples).
    assert_eq!(scored_rows(last(3), 8, 8, 10), (6, 2));
    assert_eq!(scored_rows(last(3), 2, 10, 10), (8, 1));
    assert_eq!(scored_rows(last(3), 4, 4, 10).1, 0);
}

#[test]
fn chunk_logits_widen_only_the_scored_chunks() {
    let s = Some(last(3));
    assert_eq!(chunk_logits(Logits::Greedy, None, 8, 8, 10), Logits::None);
    assert_eq!(
        chunk_logits(Logits::Greedy, None, 2, 10, 10),
        Logits::Greedy
    );
    assert_eq!(chunk_logits(Logits::Greedy, s, 4, 4, 10), Logits::None);
    assert_eq!(chunk_logits(Logits::Greedy, s, 4, 8, 10), Logits::Tail(2));
    assert_eq!(chunk_logits(Logits::Greedy, s, 2, 10, 10), Logits::Tail(2));
    // Only the last token scored: the output row alone, kept as the sequence asks for it.
    assert_eq!(rows(last(0), 10, 10, 10), 1);
}

#[test]
fn scores_are_log_softmax_with_ordered_top() {
    let row = [1.0f32, 3.0, 3.0, -2.0, 0.5];
    let lse = row.iter().map(|&v| (v as f64).exp()).sum::<f64>().ln();
    let s = score(&row, 7, 4, 3);
    assert_eq!((s.pos, s.token), (7, 4));
    assert!((s.logprob as f64 - (0.5 - lse)).abs() < 1e-6);
    let ids: Vec<u32> = s.top.iter().map(|t| t.0).collect();
    // Ties: the lower id first.
    assert_eq!(ids, [1, 2, 0]);
    assert!((s.top[0].1 as f64 - (3.0 - lse)).abs() < 1e-6);
    assert!(score(&row, 0, 1, 0).top.is_empty());
    assert_eq!(score(&row, 0, 1, 99).top.len(), row.len());
    let total: f64 = (score(&row, 0, 0, 5).top.iter())
        .map(|t| (t.1 as f64).exp())
        .sum();
    assert!((total - 1.0).abs() < 1e-6);
}
