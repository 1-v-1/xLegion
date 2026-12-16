//! Where the next periodic conversation checkpoint of a prompt read is due (`--prompt-cache-every`
//! equivalent: Legion's `--prefix-cache-interval`).
//!
//! Ported from Strata's `engine/include/strata/core/prompt_checkpoint_grid.hpp`. The periodic
//! checkpoints sit on the grid `anchor + k * every` (k = 1, 2, ...), `anchor` = where the request
//! resumed (its reused prefix). A checkpoint can only be taken at a chunk end, so it is taken at
//! the first chunk end at or past a grid point; after one at `done`, the next is due at the first
//! grid point PAST `done`. (#6052: it used to be due at `done + every`, so equal prompt chunks a
//! little shorter than the spacing skipped every other grid point: 15,412-token chunks with a
//! spacing of 16,384 gave checkpoints at 30,824 and 61,648 instead of 30,824, 46,236 and 61,648.)
//! A chunk that crosses several grid points still gives one checkpoint.
//!
//! Strata takes the checkpoint at a *prefill chunk* end; Legion's prefill steps on whole KV blocks,
//! so the caller passes block-aligned positions — the rule is unchanged, the boundary unit differs.

/// The next periodic checkpoint position, or `None` (spacing off, or past the range; Strata:
/// `INT64_MAX`). `anchor` is the resume point the grid is laid from, `done` the position just
/// completed, `every` the spacing in tokens.
pub fn next_periodic_checkpoint(anchor: i64, done: i64, every: i64) -> Option<i64> {
    if every <= 0 || anchor < 0 {
        return None;
    }
    let k = if done < anchor {
        1
    } else {
        (done - anchor) / every + 1
    };
    // k * every <= (i64::MAX - anchor) keeps the sum in range, as Strata's guard does.
    let max_k = (i64::MAX - anchor) / every;
    if k > max_k {
        return None;
    }
    Some(anchor + k * every)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chunk ends of a prompt read from `resume` to `total` in `chunks` (the last one cut at
    /// `total`), as the C++ test's `ends()`.
    fn ends(resume: i64, total: i64, chunks: &[i64]) -> Vec<i64> {
        let mut out = Vec::new();
        let mut at = resume;
        let mut i = 0;
        while at < total {
            at = total.min(at + chunks[i.min(chunks.len() - 1)]);
            out.push(at);
            i += 1;
        }
        out
    }

    /// The periodic checkpoints taken over those chunk ends, as the C++ test's `periodic()`: the
    /// request starts with `due = resume + every`, and each end at or past `due` takes one and
    /// re-arms from `next_periodic_checkpoint`.
    fn periodic(resume: i64, every: i64, chunk_ends: &[i64]) -> Vec<i64> {
        let mut out = Vec::new();
        let mut due = if every > 0 {
            Some(resume + every)
        } else {
            None
        };
        for &done in chunk_ends {
            if due.is_some_and(|d| done >= d) {
                out.push(done);
                due = next_periodic_checkpoint(resume, done, every);
            }
        }
        out
    }

    fn expect(what: &str, resume: i64, total: i64, chunks: &[i64], every: i64, want: &[i64]) {
        let e = ends(resume, total, chunks);
        let got = periodic(resume, every, &e);
        assert_eq!(got, want, "{what}");
    }

    #[test]
    fn grid_scenarios() {
        // #6052's numbers: 61,647 tokens in four equal chunks of 15,412 (the last 15,411), spacing 16,384
        expect(
            "equal chunks just under the spacing (#6052)",
            0,
            61647,
            &[15412],
            16384,
            &[30824, 46236, 61647],
        );
        // two equal ~30.8K chunks under an auto:32768 cap: one per chunk end past a grid point
        expect(
            "equal chunks over the spacing",
            0,
            61647,
            &[30824],
            16384,
            &[30824, 61647],
        );
        // chunk ends on the grid: as before
        expect(
            "chunks of exactly the spacing",
            0,
            65536,
            &[16384],
            16384,
            &[16384, 32768, 49152, 65536],
        );
        // a resumed request: the grid starts where it resumed
        expect(
            "resumed at 30,822 (#6052's follow-up turn)",
            30822,
            64758,
            &[15412],
            16384,
            &[61646, 64758],
        );
        expect(
            "resumed, chunks of the spacing",
            5000,
            70000,
            &[16384],
            16384,
            &[21384, 37768, 54152],
        ); // 70,000 < 70,536
        // one long chunk crossing several grid points: one checkpoint, and the next is due at the
        // next point after it
        expect(
            "one chunk crosses two grid points",
            0,
            100000,
            &[40000, 4000],
            16384,
            &[40000, 52000, 68000, 84000, 100000],
        );
        // spacing off: none
        expect("spacing off", 0, 61647, &[15412], 0, &[]);
        assert_eq!(next_periodic_checkpoint(0, 100, 0), None, "spacing 0");
        assert_eq!(
            next_periodic_checkpoint(0, 100, -5),
            None,
            "spacing negative"
        );
        // no overflow near the end of the range
        assert_eq!(
            next_periodic_checkpoint(i64::MAX - 10, i64::MAX - 5, 16384),
            None,
            "past the range"
        );
        assert_eq!(
            next_periodic_checkpoint(0, i64::MAX - 1, i64::MAX / 2),
            None,
            "a huge spacing"
        );
        assert_eq!(
            next_periodic_checkpoint(1000, 500, 16384),
            Some(1000 + 16384),
            "a position before the anchor: the first grid point"
        );
    }

    /// splitmix64, standing in for the C++ test's `mt19937_64` (seeded the same way, different
    /// stream — the property is what is under test, not the numbers).
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// The grid's property over random chunk sequences: every grid point up to the last chunk end
    /// is served by the first chunk end at or past it, and no two periodic checkpoints serve the
    /// same grid cell.
    #[test]
    fn grid_random_property() {
        let mut rng = Rng(6052);
        for round in 0..2000 {
            let every = 1024 + (rng.next_u64() % 40000) as i64;
            let resume = (rng.next_u64() % 50000) as i64;
            let total = resume + 1 + (rng.next_u64() % 300000) as i64;
            let chunks: Vec<i64> = (0..64)
                .map(|_| 512 + (rng.next_u64() % 70000) as i64)
                .collect();
            let e = ends(resume, total, &chunks);
            let p = periodic(resume, every, &e);
            let last = *e.last().unwrap();
            let mut at = 0;
            let mut g = resume + every;
            while g <= last {
                while at < e.len() && e[at] < g {
                    at += 1;
                }
                assert!(
                    p.contains(&e[at]),
                    "round {round}: grid point {g} served by chunk end {}",
                    e[at]
                );
                g += every;
            }
            for i in 1..p.len() {
                assert!(
                    (p[i] - resume) / every > (p[i - 1] - resume) / every,
                    "round {round}: grid cells advance"
                );
            }
        }
    }
}
