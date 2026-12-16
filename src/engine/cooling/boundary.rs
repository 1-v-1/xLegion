//! The message-boundary checkpoint: reuse long chat history when the last user message is edited.
//!
//! Ported from Strata's `engine/include/strata/program/message_boundary.hpp` (`STRATA_CACHE_MESSAGE_BOUNDARY`,
//! `docs/MESSAGE_BOUNDARY_CACHE.md`). An agent keeps the same long history but replaces the final
//! user message: the final cached state no longer matches, and the nearest periodic checkpoint may
//! be far behind, so the engine rereads history it already processed. This rule finds the previous
//! turn boundary — the last `turn_token` before `turn_at` — when its tail is at most `max_tail`
//! long and its prefix at least `min_prefix`, and returns it as a checkpoint position (Strata
//! stores it as a *tail*-class checkpoint: first to be evicted, never competing with periodic
//! points). Measured there: a first full edit 17.24 s → 11.53 s, reused prefix 22,016 → 32,831
//! tokens.

/// The boundary position, or `None` (nothing usable: bad inputs, no earlier turn token within the
/// tail window, or the prefix shorter than `min_prefix`).
pub fn message_checkpoint_boundary(
    ids: &[i64],
    resume: i64,
    turn_at: i64,
    turn_token: i64,
    min_prefix: i64,
    max_tail: i64,
) -> Option<i64> {
    if resume < 0
        || turn_token < 0
        || turn_at <= resume
        || turn_at >= ids.len() as i64
        || ids[turn_at as usize] != turn_token
        || min_prefix < 0
        || max_tail <= 0
    {
        return None;
    }
    let mut i = turn_at - 1;
    while i > resume {
        if turn_at - i > max_tail {
            return None;
        }
        if ids[i as usize] == turn_token {
            return (i >= min_prefix).then_some(i);
        }
        i -= 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: i64 = 248045;

    fn fixture() -> Vec<i64> {
        let mut ids = vec![7i64; 33100];
        for &p in &[0usize, 12, 32800, 33000] {
            ids[p] = TOKEN;
        }
        ids
    }

    #[test]
    fn boundary_scenarios() {
        let ids = fixture();
        let b = |resume: i64, turn: i64| {
            message_checkpoint_boundary(&ids, resume, turn, TOKEN, 8192, 1024)
        };
        assert_eq!(b(0, 33000), Some(32800));
        assert_eq!(b(22016, 33000), Some(32800));
        assert_eq!(b(32800, 33000), None);
        assert_eq!(b(33000, 33000), None);
        assert_eq!(b(-1, 33000), None);
        assert_eq!(b(0, -1), None);
        assert_eq!(b(0, 33100), None);
        assert_eq!(b(0, 32999), None);
        assert_eq!(b(0, 12), None, "12 < min_prefix 8192");
        assert_eq!(b(0, 32800), None);
    }

    #[test]
    fn tail_window_is_the_bound() {
        for tail in [1i64, 63, 64, 512, 1024, 1025, 2048] {
            let mut fixture = vec![9i64; (8192 + tail + 1) as usize];
            fixture[8192] = TOKEN;
            fixture[(8192 + tail) as usize] = TOKEN;
            let got = message_checkpoint_boundary(&fixture, 0, 8192 + tail, TOKEN, 8192, 1024);
            assert_eq!(
                got,
                if tail <= 1024 { Some(8192) } else { None },
                "tail {tail}"
            );
        }
    }

    #[test]
    fn degenerate_inputs_refuse() {
        let ids = fixture();
        assert_eq!(
            message_checkpoint_boundary(&[], 0, 0, TOKEN, 8192, 1024),
            None
        );
        assert_eq!(
            message_checkpoint_boundary(&ids, 0, 33000, -1, 8192, 1024),
            None
        );
        assert_eq!(
            message_checkpoint_boundary(&ids, 0, 33000, TOKEN, 8192, 0),
            None
        );
        assert_eq!(
            message_checkpoint_boundary(&ids, 0, 33000, TOKEN, -1, 1024),
            None
        );
    }
}
