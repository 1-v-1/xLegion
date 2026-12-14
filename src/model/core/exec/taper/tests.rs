use super::*;

#[test]
fn no_taper_cuts_full_micro_chunks_and_the_rest() {
    assert_eq!(micro_sizes(10_000, 3072, 0), vec![3072, 3072, 3072, 784]);
    assert_eq!(micro_sizes(6144, 3072, 0), vec![3072, 3072]);
    assert_eq!(micro_sizes(100, 3072, 0), vec![100]);
    // A taper not under the micro-chunk is none.
    assert_eq!(micro_sizes(10_000, 3072, 3072), vec![3072, 3072, 3072, 784]);
}

#[test]
fn a_taper_ramps_down_at_the_end() {
    let v = micro_sizes(122_585, 3072, 1024);
    assert_eq!(v.iter().sum::<usize>(), 122_585);
    assert_eq!(&v[v.len() - 2..], &[2048, 1024]);
    let mid = &v[..v.len() - 2];
    assert!(mid.iter().all(|&m| m <= 3072 && m + 1 >= mid[0]));
    assert!(mid.windows(2).all(|w| w[0] >= w[1]));
    // The ramp halves from under the micro-chunk.
    let v = micro_sizes(50_000, 4096, 512);
    assert_eq!(&v[v.len() - 3..], &[2048, 1024, 512]);
    assert!(v[0] <= 4096 && v[0] + 1 >= v[v.len() - 4]);
}

#[test]
fn a_short_step_is_cut_without_a_taper() {
    // The ramp (3072) and one full micro-chunk need 6144 tokens.
    assert_eq!(micro_sizes(6000, 3072, 1024), vec![3072, 2928]);
    assert_eq!(micro_sizes(6144, 3072, 1024), vec![3072, 2048, 1024]);
}

#[test]
fn scored_tails_split_with_their_rows_in_each_micro_chunk() {
    use crate::model::core::Logits;
    assert!(splits(Logits::Last) && splits(Logits::None) && splits(Logits::Tail(3)));
    assert!(!splits(Logits::All) && !splits(Logits::First(2)));
    // 10 tokens in micro-chunks 0..4, 4..8, 8..10; the last 5 rows (positions 5..10) wanted.
    let parts = [(0, 4), (4, 8), (8, 10)];
    let got: Vec<_> = parts
        .iter()
        .map(|&(at, end)| micro_logits(Logits::Tail(5), 10, at, end))
        .collect();
    assert_eq!(got, [Logits::None, Logits::Tail(3), Logits::Tail(2)]);
    // A tail longer than the chunk: every row.
    assert_eq!(micro_logits(Logits::Tail(50), 10, 0, 4), Logits::Tail(4));
    // Other kinds: the last micro-chunk only, as before.
    assert_eq!(micro_logits(Logits::Greedy, 10, 4, 8), Logits::None);
    assert_eq!(micro_logits(Logits::Greedy, 10, 8, 10), Logits::Greedy);
}
