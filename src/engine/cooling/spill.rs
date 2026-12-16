//! The SSD tier's size, its in-flight accounting, and whether a conversation is worth writing.
//!
//! Ported from Strata's `engine/include/strata/core/conversation_spill.hpp` (the policy half; the
//! folder/lock namespace and the background writer are P1/P2 wiring). Budget: min(32 GiB, 25% of
//! the free space), never below the free-space floor; a write reserves its estimate first and the
//! reservation counts until the write ends (temporary files included).

/// The tier's hard ceiling (Strata: `min(32 GiB, free/4)`).
pub const SPILL_CAP_BYTES: u64 = 32 << 30;

/// The SSD tier's size: min([`SPILL_CAP_BYTES`], `free_bytes` / 4), and never more than what
/// keeps `floor_bytes` free.
pub fn spill_default_budget(free_bytes: u64, floor_bytes: u64) -> u64 {
    if free_bytes <= floor_bytes {
        return 0;
    }
    let mut b = free_bytes / 4;
    if b > SPILL_CAP_BYTES {
        b = SPILL_CAP_BYTES;
    }
    if b > free_bytes - floor_bytes {
        b = free_bytes - floor_bytes;
    }
    b
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight)
/// never pass `cap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpillBudget {
    pub cap: u64,
    pub used: u64,
    pub reserved: u64,
}

impl SpillBudget {
    /// Take a reservation for a write of up to `n` bytes. `false` when it would pass the cap.
    pub fn reserve(&mut self, n: u64) -> bool {
        if n > self.cap || self.used.saturating_add(self.reserved) > self.cap - n {
            return false;
        }
        self.reserved += n;
        true
    }

    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed). A file larger
    /// than its reservation is the caller's to remove when `used` would pass the cap ([`Self::over`]).
    pub fn finish(&mut self, reserved_n: u64, written: u64) {
        self.reserved -= reserved_n.min(self.reserved);
        self.used += written;
    }

    pub fn over(&self) -> bool {
        self.used.saturating_add(self.reserved) > self.cap
    }

    /// An entry left: give its bytes back.
    pub fn drop(&mut self, n: u64) {
        self.used -= n.min(self.used);
    }
}

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first)
/// must cost less than reading its prompt again. A parked image has a fixed-size running state
/// (~236 MB on Qwen3.8-Flash-Next) whatever its length, so a short conversation is cheaper to
/// re-read than to round-trip through the disk, and a long one is not (Strata's l620 field notes:
/// a 51-token conversation re-read in ~220 ms against 120 ms written + 220 ms read back; an 8K one
/// 1.6 s against ~0.5 s). The speeds are this engine's own, measured as it runs (exponential
/// moving averages; defaults until the first measurement: 2 tokens per ms — a mid-range card's
/// prompt speed — and 1 GB/s each way). The prompt speed is learned only from passes of at least
/// [`SpillCost::MIN_TOKENS`] fresh tokens, so a request's fixed costs do not make re-reading look
/// slow.
#[derive(Debug, Clone, PartialEq)]
pub struct SpillCost {
    pub reread_tokens_per_ms: f64,
    pub write_bytes_per_ms: f64,
    pub read_bytes_per_ms: f64,
}

impl Default for SpillCost {
    fn default() -> Self {
        Self {
            reread_tokens_per_ms: 2.0,
            write_bytes_per_ms: 1.0e6,
            read_bytes_per_ms: 1.0e6,
        }
    }
}

impl SpillCost {
    /// Passes shorter than this teach nothing (a request's fixed costs would dominate).
    pub const MIN_TOKENS: i64 = 512;
    /// The moving-average weight.
    pub const ALPHA: f64 = 0.3;
    /// The round trip must beat the re-read by this margin.
    pub const MARGIN: f64 = 1.25;

    fn blend(avg: &mut f64, sample: f64) {
        if sample > 0.0 && sample < 1e300 {
            *avg = *avg * (1.0 - Self::ALPHA) + sample * Self::ALPHA;
        }
    }

    /// One prompt pass: `tokens` fresh tokens in `ms`.
    pub fn saw_prompt(&mut self, tokens: i64, ms: f64) {
        if tokens >= Self::MIN_TOKENS && ms > 0.0 {
            Self::blend(&mut self.reread_tokens_per_ms, tokens as f64 / ms);
        }
    }

    pub fn saw_write(&mut self, bytes: u64, ms: f64) {
        if bytes > 0 && ms > 0.0 {
            Self::blend(&mut self.write_bytes_per_ms, bytes as f64 / ms);
        }
    }

    pub fn saw_read(&mut self, bytes: u64, ms: f64) {
        if bytes > 0 && ms > 0.0 {
            Self::blend(&mut self.read_bytes_per_ms, bytes as f64 / ms);
        }
    }

    pub fn reread_ms(&self, tokens: i64) -> f64 {
        if tokens > 0 {
            tokens as f64 / self.reread_tokens_per_ms
        } else {
            0.0
        }
    }

    pub fn round_trip_ms(&self, bytes: u64) -> f64 {
        bytes as f64 / self.write_bytes_per_ms + bytes as f64 / self.read_bytes_per_ms
    }

    /// Write it or re-read it: the round trip must beat the re-read by [`SpillCost::MARGIN`].
    pub fn worth(&self, tokens: i64, bytes: u64) -> bool {
        self.reread_ms(tokens) > Self::MARGIN * self.round_trip_ms(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn budget_is_a_quarter_capped_at_32_gib_above_the_floor() {
        assert_eq!(
            spill_default_budget(400 * GIB, 4 * GIB),
            32 * GIB,
            "400 GiB free: 32 GiB"
        );
        assert_eq!(
            spill_default_budget(40 * GIB, 4 * GIB),
            10 * GIB,
            "40 GiB free: a quarter"
        );
        assert_eq!(
            spill_default_budget(5 * GIB, 4 * GIB),
            1 * GIB,
            "5 GiB free, floor 4: the 1 GiB above the floor"
        );
        assert_eq!(
            spill_default_budget(4 * GIB, 4 * GIB),
            0,
            "at the floor: none"
        );
        assert_eq!(
            spill_default_budget(3 * GIB, 4 * GIB),
            0,
            "under the floor: none"
        );
    }

    #[test]
    fn reservations_count_until_the_writes_end() {
        let mut b = SpillBudget {
            cap: 10 * GIB,
            used: 0,
            reserved: 0,
        };
        assert!(b.reserve(6 * GIB) && !b.reserve(5 * GIB) && b.reserve(4 * GIB));
        b.finish(6 * GIB, 5 * GIB);
        assert_eq!(b.used, 5 * GIB);
        assert_eq!(b.reserved, 4 * GIB);
        assert!(
            !b.over(),
            "a write ends: its reservation goes, its bytes stay"
        );
        b.finish(4 * GIB, 0);
        assert_eq!(b.used, 5 * GIB);
        assert_eq!(b.reserved, 0, "a failed write leaves nothing");
        assert!(
            !b.reserve(6 * GIB) && b.reserve(5 * GIB),
            "the cap includes what is written"
        );
        b.finish(5 * GIB, 6 * GIB);
        assert!(
            b.over(),
            "a file larger than its reservation shows as over the cap"
        );
        b.drop(6 * GIB);
        assert!(
            !b.over() && b.used == 5 * GIB,
            "a dropped entry gives its bytes back"
        );
        assert!(!SpillBudget::default().reserve(1), "no budget: nothing");
    }

    #[test]
    fn cost_learns_only_from_long_enough_passes() {
        let mut c = SpillCost::default();
        let before = c.reread_tokens_per_ms;
        c.saw_prompt(511, 1.0); // under MIN_TOKENS: ignored
        assert_eq!(
            c.reread_tokens_per_ms, before,
            "a 511-token pass teaches nothing"
        );
        c.saw_prompt(2000, 10.0); // 200 tok/ms
        assert!(
            c.reread_tokens_per_ms > before && c.reread_tokens_per_ms < 200.0,
            "the average moves towards the sample without jumping ({})",
            c.reread_tokens_per_ms
        );
        c.saw_prompt(2000, 0.0); // no time: ignored
        c.saw_write(0, 5.0);
        c.saw_read(1, -1.0);
        assert_eq!(
            (c.write_bytes_per_ms, c.read_bytes_per_ms),
            (1.0e6, 1.0e6),
            "degenerate samples change nothing"
        );
    }

    #[test]
    fn worth_compares_round_trip_against_reread_by_the_margin() {
        let c = SpillCost::default();
        // 236 MB of running state at the defaults: write 236 ms + read 236 ms = 472 ms, ×1.25 = 590 ms
        assert!(
            c.worth(8192, 236 << 20),
            "an 8K conversation: re-read 4,096 ms > 590 ms"
        );
        assert!(
            !c.worth(51, 236 << 20),
            "a 51-token conversation: re-read 25.5 ms < 590 ms"
        );
        assert!(!c.worth(0, 236 << 20), "nothing to re-read");
        // a fast prompt and a slow disk can flip a long conversation the other way
        let slow = SpillCost {
            reread_tokens_per_ms: 50.0,
            write_bytes_per_ms: 1.0e5,
            read_bytes_per_ms: 1.0e5,
        };
        // 1 MiB round trip at 100 MB/s each way: 2 × 10.485 ms = 20.97, ×1.25 = 26.2 ms
        assert!(
            !slow.worth(1000, 1 << 20),
            "20 ms re-read vs a 26.2 ms round trip: still re-read"
        );
        assert!(
            slow.worth(4000, 1 << 20),
            "80 ms re-read vs the same round trip: worth writing"
        );
    }
}
