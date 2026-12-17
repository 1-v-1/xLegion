//! The retention policy: which checkpoint leaves when the chain is over its slot budget.
//!
//! Ported from Strata's `engine/include/strata/program/conv_cache.hpp`. The cache holds
//! conversation checkpoints — snapshots of the running state a request resumes its prompt from —
//! and the request path keeps only the checkpoints whose tokens are a prefix of the current
//! prompt, so the retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.
//! That is a radix cache's tree collapsed onto the one branch of history the session can hold.
//!
//! The chain's root is the deepest point every request so far has shared — in practice the end of
//! the system prompt — so it is PINNED: dropping it costs every future conversation that shares
//! the prefix a full re-read (a 30K system prompt is ~30 s at ~1,000 tok/s). Every other slot
//! rotates by least recent use; a stamp advances when a checkpoint is created, when a new one lands
//! on its length, and when a request mounts through it. With a budget below two slots there is no
//! room to keep root and leaf apart, so the pin switches off and the oldest leaves.

/// #2409: what a conversation restore can allocate on a card before it refuses (a copy stream and
/// the two small residency kernels' first launch; Strata: `kRestoreFirstUseMib`).
pub const RESTORE_FIRST_USE_MIB: u64 = 64;
/// The bounded suffix a rewind may keep (Strata's `--conversation-cache-rewind-keep` bound);
/// past it the shared prefix is no longer the bulk of the conversation and the resume is
/// dropped in favour of recomputing.
pub const REWIND_MAX_SUFFIX: i64 = 4096;

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.
/// `stamps` are the items' last-use stamps; the caller owns the chain and erases the returned
/// index. Pure and deterministic so the tests can walk the scenarios by hand.
///
/// `tail` flags the extra checkpoint near the prompt's end (Strata `--prompt-cache-tail`): it goes
/// first — it serves only a branch of the last request — unless it is the newest item; never the
/// root. `pinned` flags the pin=N shared prefixes: never the victim whatever their stamp; when
/// every other item is pinned too, the oldest pinned one leaves (a backstop; the caller limits how
/// many pins it takes).
pub fn eviction_victim(
    stamps: &[u64],
    cap: i64,
    tail: Option<&[bool]>,
    pinned: Option<&[bool]>,
) -> usize {
    let n = stamps.len();
    let pinned = match pinned {
        // The plain and tail policies first (Strata's overload cascade, kept in that order).
        None => {
            if let Some(t) = tail {
                if n >= 2 && cap >= 2 {
                    let newest = newest_stamp(stamps);
                    for i in 1..n {
                        if t[i] && i != newest {
                            return i;
                        }
                    }
                }
            }
            if cap < 2 || n < 2 {
                return 0;
            }
            return lru_victim(stamps);
        }
        Some(p) => p,
    };
    if cap < 2 || n < 2 {
        return 0;
    }
    let newest = newest_stamp(stamps);
    if let Some(t) = tail {
        for i in 1..n {
            if t[i] && !pinned[i] && i != newest {
                return i;
            }
        }
    }
    // The least recently used among the unpinned non-root items.
    let mut v = usize::MAX;
    for i in 1..n {
        if !pinned[i] && (v == usize::MAX || stamps[i] < stamps[v]) {
            v = i;
        }
    }
    if v != usize::MAX {
        return v;
    }
    // All pinned: the oldest of them (never the root, index 0).
    lru_victim(stamps)
}

/// `--prompt-cache-spread`: the item whose removal leaves the smallest gap for its distance from
/// the newest, so the kept points thin out geometrically towards the root and an edit `d` tokens
/// before the end reads about `d` again. `lens`: the chain's token counts. Never the root, the
/// newest or a pinned item; the tail rule first, as above. Falls back to [`eviction_victim`].
pub fn spread_victim(
    lens: &[i64],
    stamps: &[u64],
    cap: i64,
    tail: Option<&[bool]>,
    pinned: Option<&[bool]>,
) -> usize {
    let n = lens.len();
    if n >= 3 && cap >= 2 {
        let is_pinned = |i: usize| pinned.is_some_and(|p| p[i]);
        if let Some(t) = tail {
            for i in 1..n - 1 {
                if t[i] && !is_pinned(i) {
                    return i;
                }
            }
        }
        let mut v = usize::MAX;
        let mut best = 0.0f64;
        for i in 1..n - 1 {
            if is_pinned(i) {
                continue;
            }
            let gap = (lens[i + 1] - lens[i - 1]) as f64 / (lens[n - 1] - lens[i - 1]) as f64;
            if v == usize::MAX || gap < best {
                v = i;
                best = gap;
            }
        }
        if v != usize::MAX {
            return v;
        }
    }
    eviction_victim(stamps, cap, tail, pinned)
}

/// `--conversation-cache-rewind-keep N`: this request resumes the conversation at `resume` tokens
/// and the session still holds `live.len()` — at most N of them past that point. Those are the
/// client's private suffix (the answer it did not send back, because it strips reasoning), and
/// parking the whole K/V to keep them puts a 6-8 GB copy on the follow-up's critical path (measured
/// 4.7-5.0 s at 460K). The shared prefix must be exactly `resume` tokens and the bulk of the live
/// conversation, so a switch that only shares a system prompt parks as before. A park only reads,
/// so skipping it cannot change a token.
pub fn rewind_keep(live: &[u32], prompt: &[u32], resume: i64, max_suffix: i64) -> bool {
    if max_suffix <= 0 || resume <= 0 {
        return false;
    }
    let live_n = live.len() as i64;
    if live_n <= resume || live_n - resume > max_suffix {
        return false;
    }
    if resume.saturating_mul(2) < live_n {
        return false; // the shared prefix must be the bulk of the conversation
    }
    for i in 0..resume as usize {
        if live[i] != prompt[i] {
            return false;
        }
    }
    true
}

/// #2409: whether a parked snapshot can be restored without a first-use allocation failing: every
/// card for which the restore would have to create its copy stream (`stream_ready[i]` false) must
/// have `need_bytes` free. A card that already has a stream needs nothing, so it never refuses. A
/// missing sample (`None`) does not refuse.
pub fn restore_fits(
    free_bytes: Option<&[u64]>,
    stream_ready: Option<&[u8]>,
    need_bytes: u64,
) -> bool {
    let (Some(free), Some(ready)) = (free_bytes, stream_ready) else {
        return true;
    };
    if need_bytes == 0 {
        return true;
    }
    !free
        .iter()
        .zip(ready.iter())
        .any(|(&f, &r)| r == 0 && f < need_bytes)
}

/// The newest item's index (strict `>`, so ties keep the earlier one), over `stamps[1..]`.
fn newest_stamp(stamps: &[u64]) -> usize {
    let mut newest = 0;
    for i in 1..stamps.len() {
        if stamps[i] > stamps[newest] {
            newest = i;
        }
    }
    newest
}

/// The least recently used among `stamps[1..]`; `stamps[0]` is the protected root. Ties take the
/// earlier index, deterministically. Callers have already checked `len >= 2`.
fn lru_victim(stamps: &[u64]) -> usize {
    let mut v = 1;
    for i in 2..stamps.len() {
        if stamps[i] < stamps[v] {
            v = i;
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation of `turns` turns of `turn` tokens each after a `root`-token system prompt, a
    /// checkpoint at every turn's end and at most `cap` kept; returns how many tokens a request
    /// whose prompt differs `back` tokens before the end reuses (Strata's `reuse_after_edit`).
    fn reuse_after_edit(
        spread: bool,
        root: i64,
        turn: i64,
        turns: i64,
        cap: i64,
        back: i64,
    ) -> i64 {
        let mut lens: Vec<i64> = vec![root];
        let mut stamps: Vec<u64> = vec![1];
        for t in 1..=turns {
            lens.push(root + t * turn);
            stamps.push((t + 1) as u64);
            while lens.len() as i64 > cap {
                let v = if spread {
                    spread_victim(&lens, &stamps, cap, None, None)
                } else {
                    eviction_victim(&stamps, cap, None, None)
                };
                lens.remove(v);
                stamps.remove(v);
            }
        }
        let edit = lens[lens.len() - 1] - back;
        let mut reuse = 0;
        for &l in &lens {
            if l <= edit {
                reuse = l;
            }
        }
        reuse
    }

    #[test]
    fn spread_thins_towards_the_root() {
        // 200 turns of 1,000 tokens after a 9,525-token system prompt, 6 checkpoints
        let end = 9525 + 200 * 1000;
        let lru6 = reuse_after_edit(false, 9525, 1000, 200, 6, 6000);
        let spread6 = reuse_after_edit(true, 9525, 1000, 200, 6, 6000);
        assert_eq!(
            lru6, 9525,
            "least recent use: an edit 6K back falls through to the root"
        );
        assert!(
            end - spread6 < 4 * 6000,
            "spread: an edit 6K back reads less than 24K again ({spread6})"
        );
        let spread42 = reuse_after_edit(true, 9525, 1000, 200, 6, 42000);
        assert!(
            end - spread42 < 4 * 42000,
            "spread: an edit 42K back reads less than 168K again ({spread42})"
        );
        assert_eq!(
            reuse_after_edit(true, 9525, 1000, 200, 6, 500),
            end - 1000,
            "spread: the turn before is still kept"
        );
    }

    #[test]
    fn spread_falls_back_to_the_plain_policy() {
        let lens = [100i64, 200, 300, 400];
        let stamps = [1u64, 2, 3, 4];
        let pinned = [false, true, true, false];
        assert_eq!(
            spread_victim(&lens, &stamps, 3, None, Some(&pinned)),
            eviction_victim(&stamps, 3, None, Some(&pinned)),
            "spread: every candidate pinned — the plain policy"
        );
        assert_eq!(
            spread_victim(&lens, &stamps, 1, None, None),
            0,
            "spread: two items, one slot — the plain policy"
        );
    }

    #[test]
    fn root_survives_leaf_rotation() {
        // chat A: root + six turns, one over
        let stamps = [1u64, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            eviction_victim(&stamps, 6, None, None),
            1,
            "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)"
        );
        // chat B mounts through the root long after it was created; its stamp stays ancient
        let stamps = [1u64, 100, 101, 102, 103, 104, 105];
        let v = eviction_victim(&stamps, 6, None, None);
        assert_eq!(v, 1, "the root's stale stamp never makes it the victim");
        assert_ne!(v, 0, "the root — the shared prefix — is never the victim");
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves on
        let stamped = [1u64, 8, 3, 4, 5, 6, 7];
        assert_eq!(
            eviction_victim(&stamped, 6, None, None),
            2,
            "after a mount, the rotation takes the next least recently used leaf"
        );
        let stamps = [1u64, 90, 91, 92];
        assert_eq!(
            eviction_victim(&stamps, 2, None, None),
            1,
            "a two-slot budget keeps root + newest and drops the leaf in between"
        );
        assert_eq!(
            eviction_victim(&stamps, 1, None, None),
            0,
            "a one-slot budget has no pin: the oldest leaves, the newest point stays"
        );
        // ties among equally stale leaves: the earlier index, deterministically
        let stamps = [7u64, 3, 3, 5];
        assert_eq!(eviction_victim(&stamps, 4, None, None), 1);
        assert_eq!(eviction_victim(&stamps, 4, None, None), 1);
    }

    #[test]
    fn tail_goes_first_but_never_root_or_newest() {
        let st = [1u64, 2, 3, 4, 5, 6, 7];
        let t2 = [false, false, false, true, false, false, false];
        assert_eq!(
            eviction_victim(&st, 6, Some(&t2), None),
            3,
            "a stale tail checkpoint leaves before the oldest leaf"
        );
        let t3 = [false, false, false, false, false, false, true];
        assert_eq!(
            eviction_victim(&st, 6, Some(&t3), None),
            1,
            "the newest item, even a tail, is not the victim"
        );
        let t4 = [true, false, false, false, false, false, false];
        assert_eq!(
            eviction_victim(&st, 6, Some(&t4), None),
            1,
            "the root is never the victim, tail flag or not"
        );
        assert_eq!(
            eviction_victim(&st, 6, None, None),
            1,
            "no tail flags: the plain policy"
        );
    }

    #[test]
    fn pinned_prefixes_survive() {
        let st = [1u64, 2, 30, 4, 5, 6, 7];
        let pin1 = [false, true, false, false, false, false, false];
        assert_eq!(
            eviction_victim(&st, 6, None, Some(&pin1)),
            3,
            "the oldest checkpoint is pinned: the next least recently used leaves"
        );
        assert_eq!(
            eviction_victim(&st, 6, None, None),
            1,
            "no pin flags: the plain policy"
        );
        let pin2 = [false, true, false, true, false, false, false];
        assert_eq!(
            eviction_victim(&st, 6, None, Some(&pin2)),
            4,
            "two pins: the third oldest leaves"
        );
        let tail3 = [false, false, false, true, false, false, false];
        assert_eq!(
            eviction_victim(&st, 6, Some(&tail3), Some(&pin2)),
            4,
            "a pinned item is not taken as the tail either"
        );
        let all = [false, true, true, true];
        let s4 = [1u64, 9, 3, 5];
        assert_eq!(
            eviction_victim(&s4, 4, None, Some(&all)),
            2,
            "everything pinned: the oldest pin leaves, never the root"
        );
        assert_eq!(
            eviction_victim(&s4, 1, None, Some(&all)),
            0,
            "a one-slot budget keeps no pin: the oldest leaves"
        );
    }

    #[test]
    fn restore_refuses_only_a_full_card_without_a_stream() {
        let need = RESTORE_FIRST_USE_MIB << 20;
        let loaded = [300u64 << 20, 104 << 20]; // a loaded card: far under --vram-reserve-mib
        let ready = [1u8, 1];
        assert!(
            restore_fits(Some(&loaded), Some(&ready), need),
            "cards with their stream already"
        );
        let later_new = [1u8, 0];
        assert!(
            restore_fits(Some(&loaded), Some(&later_new), need),
            "104 MiB free: admitted"
        );
        let full = [300u64 << 20, 20 << 20];
        assert!(
            !restore_fits(Some(&full), Some(&later_new), need),
            "20 MiB free: reread instead"
        );
        assert!(
            restore_fits(Some(&full), Some(&ready), need),
            "the same full card with its stream"
        );
        let edge = [need, need - 1];
        let none = [0u8, 0];
        assert!(
            !restore_fits(Some(&edge), Some(&none), need),
            "one byte under the need refuses"
        );
        assert!(
            restore_fits(Some(&edge), Some(&none[..1]), need),
            "exactly the need admits"
        );
        assert!(
            restore_fits(None, Some(&none), need),
            "no sample: do not refuse"
        );
        assert!(
            restore_fits(Some(&full), None, need),
            "no cards: do not refuse"
        );
        assert!(
            restore_fits(Some(&full), Some(&none), 0),
            "no need: do not refuse"
        );
    }

    #[test]
    fn rewind_keeps_only_a_private_suffix_on_a_bulk_prefix() {
        let live = vec![7u32; 200];
        let mut prompt = vec![7u32; 200];
        assert!(
            rewind_keep(&live, &prompt, 198, 4096),
            "198 of 200 live: keeps the conversation"
        );
        assert!(
            !rewind_keep(&live, &prompt, 198, 0),
            "max_suffix 0: never skips"
        );
        assert!(
            !rewind_keep(&live, &prompt, 198, 1),
            "2 past the resume with max_suffix 1: parks"
        );
        prompt[100] = 8;
        assert!(
            !rewind_keep(&live, &prompt, 198, 4096),
            "a different conversation (diverges before resume): parks"
        );
        prompt[100] = 7;
        let long_live = vec![7u32; 10000];
        let long_prompt = vec![7u32; 10000];
        assert!(
            !rewind_keep(&long_live, &long_prompt, 100, 4096),
            "9,900 past: parks"
        );
        assert!(
            !rewind_keep(&long_live, &long_prompt, 2000, 4096),
            "8,000 past: parks"
        );
        assert!(
            !rewind_keep(&long_live, &long_prompt, 4000, 8192),
            "6,000 past, within max_suffix, but the resume point is under half: parks"
        );
        assert!(
            rewind_keep(&long_live, &long_prompt, 8000, 4096),
            "2,000 past and the prefix is the bulk: skips"
        );
        // a batch slot holding 5,000 tokens of which the request shares a 2,000-token prefix
        let slot_live = vec![7u32; 5000];
        let mut slot_prompt = vec![7u32; 5000];
        assert!(
            !rewind_keep(&slot_live, &slot_prompt, 2000, 4096),
            "5K slot sharing a 2K prefix: parks"
        );
        assert!(
            rewind_keep(&slot_live, &slot_prompt, 4500, 4096),
            "5K slot, 500 past: skips"
        );
        slot_prompt[3000] = 8; // equal up to 3,000 only: 4,500 is not a shared prefix
        assert!(
            !rewind_keep(&slot_live, &slot_prompt, 4500, 4096),
            "tokens differ below the resume: parks"
        );
        assert!(
            !rewind_keep(&live, &prompt, 200, 4096),
            "resume at the end: parked (strict bound)"
        );
        assert!(
            !rewind_keep(&live, &prompt, 0, 4096),
            "empty live session: never skips"
        );
    }
}
