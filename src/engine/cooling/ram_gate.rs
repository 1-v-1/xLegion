//! The RAM gate: how much host memory the parked-conversation cache may take, and the eviction
//! loop that makes room under pressure.
//!
//! Ported from Strata's `engine/include/strata/core/conversation_memory.hpp`. The budget is the
//! free RAM once the model is loaded: 40% of what is left above the parking floor, at most 8,192
//! MiB (four 100K-token agent conversations were parked in 8 GiB in Strata's report), in steps of
//! 256, and off when less than 1,024 would be left to give. The eviction loop (#5697, #2253) stops
//! at the first eviction whose memory did not show up in the reading — a gain under half of the
//! entry's bytes AND under 64 MiB (the C library kept it, or another process took it) — and when
//! the reading is short by more than everything that may leave, evicts nothing at all.

/// The parked-conversation cache budget in MiB for `available_bytes` of RAM left above the model,
/// with `min_free_mib` kept free besides it. 0: off.
pub fn auto_conversation_cache_mib(available_bytes: Option<u64>, min_free_mib: i64) -> i64 {
    let Some(available) = available_bytes else {
        return 0; // unknown telemetry: off
    };
    let usable = (available >> 20) as i64 - min_free_mib;
    if usable <= 0 {
        return 0;
    }
    let mut mib = usable * 2 / 5;
    if mib > 8192 {
        mib = 8192;
    }
    mib -= mib % 256;
    if mib >= 1024 { mib } else { 0 }
}

/// Whether an allocation of `allocation` bytes fits the sampled `available` bytes with `floor`
/// kept free. Unknown fails closed.
pub fn conversation_memory_admit(available: Option<u64>, allocation: u64, floor: u64) -> bool {
    available.is_some_and(|a| a >= floor && allocation <= a - floor)
}

/// What an [`evict_for_ram`] run did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EvictForRam {
    pub fits: bool,
    pub evicted: usize,
    /// Stopped because an eviction gave nothing back to the reading.
    pub no_progress: bool,
    /// #2253: short by more than all that may leave; nothing evicted.
    pub cannot_help: bool,
    /// With `cannot_help`: the bytes the reading was short by.
    pub short_by: u64,
}

/// #5697: the physical-RAM gate's eviction loop. `admit()` samples the memory reading and says
/// whether the park fits; `available()` is the reading `admit()` took last (`None`: unknown);
/// `evict()` drops the oldest parked conversation that may go and returns its bytes (0: none could
/// go). Evicts until the park fits, at most `max_evictions` entries, and stops at the first
/// eviction whose memory did not show up in the reading: a gain under half of the entry's bytes AND
/// under 64 MiB. #2253: `required` is what `admit()` wants the reading to show (the park's bytes
/// plus the floor) and `evictable` what every parked conversation that may go holds in all — when
/// the reading is known and short by more than `evictable`, nothing is evicted (even an empty cache
/// would refuse the park). `required` 0: no such check; pass [`EVICTABLE_ALL`] for `evictable`
/// when nothing is known.
pub fn evict_for_ram<F, G, H>(
    mut admit: F,
    mut available: G,
    mut evict: H,
    max_evictions: usize,
    required: u64,
    evictable: u64,
) -> EvictForRam
where
    F: FnMut() -> bool,
    G: FnMut() -> Option<u64>,
    H: FnMut() -> u64,
{
    let mut r = EvictForRam {
        fits: admit(),
        ..Default::default()
    };
    if !r.fits && required > 0 {
        if let Some(have) = available() {
            if have < required && required - have > evictable {
                r.cannot_help = true;
                r.short_by = required - have;
                return r;
            }
        }
    }
    while !r.fits && r.evicted < max_evictions {
        let before = available();
        let freed = evict();
        if freed == 0 {
            break;
        }
        r.evicted += 1;
        r.fits = admit();
        let after = available();
        if !r.fits
            && before.is_some_and(|b| {
                after.is_some_and(|a| {
                    let gain = a.saturating_sub(b);
                    gain < freed / 2 && gain < (64 << 20)
                })
            })
        {
            r.no_progress = true;
            break;
        }
    }
    r
}

/// `evictable` when every parked conversation's bytes count (Strata's `UINT64_MAX` default).
pub const EVICTABLE_ALL: u64 = u64::MAX;

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn budget_is_40_percent_capped_stepped_and_off_when_small() {
        assert_eq!(
            auto_conversation_cache_mib(None, 2560),
            0,
            "unknown telemetry: off"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(2560 * MIB), 2560),
            0,
            "nothing left: off"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(1000 * MIB), 2560),
            0,
            "under the floor: off"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(3560 * MIB), 2560),
            0,
            "1,000 MiB usable: 400 < 1,024: off"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(5120 * MIB), 2560),
            1024,
            "2,560 usable: 40% = 1,024"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(102_400 * MIB), 2560),
            8192,
            "100 GiB left: capped at 8,192"
        );
        // steps of 256: 3,000 usable → 1,200 → 1,024 after the step-down
        assert_eq!(
            auto_conversation_cache_mib(Some(5560 * MIB), 2560),
            1024,
            "1,200 steps down to 1,024"
        );
        assert_eq!(
            auto_conversation_cache_mib(Some(6560 * MIB), 2560),
            1536,
            "4,000 usable: 40% = 1,600, steps down to 1,536"
        );
    }

    #[test]
    fn admit_fails_closed_on_unknown() {
        assert!(
            !conversation_memory_admit(None, 0, 0),
            "unknown fails closed even with zero floor"
        );
        assert!(
            conversation_memory_admit(Some(100), 40, 60),
            "exact allocation plus floor fits"
        );
        assert!(
            !conversation_memory_admit(Some(99), 40, 60),
            "one byte below rejected"
        );
        assert!(
            !conversation_memory_admit(Some(59), 0, 60),
            "floor subtraction cannot underflow"
        );
        assert!(
            conversation_memory_admit(Some(60), 0, 60),
            "post-capture floor check"
        );
        assert!(
            !conversation_memory_admit(Some(100), u64::MAX, 1),
            "allocation arithmetic cannot overflow"
        );
        assert!(
            conversation_memory_admit(Some(u64::MAX), u64::MAX, 0),
            "a full address space admits itself"
        );
    }

    /// A gate over a fake machine: `avail` MiB free, an entry of `entry` MiB to evict, and whether
    /// the reading shows the gain. Held in a `RefCell` by the tests so the three closures handed
    /// to [`evict_for_ram`] can each borrow it mutably in turn.
    struct Gate {
        avail: u64,
        need: u64,
        floor: u64,
        pool: Vec<u64>,
        gain_visible: bool,
    }

    impl Gate {
        fn admit(&mut self) -> bool {
            conversation_memory_admit(Some(self.avail * MIB), self.need * MIB, self.floor * MIB)
        }
        fn available(&self) -> Option<u64> {
            Some(self.avail * MIB)
        }
        fn evict(&mut self) -> u64 {
            match self.pool.pop() {
                Some(freed) => {
                    if self.gain_visible {
                        self.avail += freed;
                    }
                    freed * MIB
                }
                None => 0,
            }
        }
    }

    #[test]
    fn evict_until_the_park_fits() {
        let g = Gate {
            avail: 10,
            need: 25,
            floor: 5,
            pool: vec![10, 10, 10],
            gain_visible: true,
        };
        let g = std::cell::RefCell::new(g);
        let r = evict_for_ram(
            || g.borrow_mut().admit(),
            || g.borrow().available(),
            || g.borrow_mut().evict(),
            8,
            30 * MIB,
            EVICTABLE_ALL,
        );
        assert!(r.fits && r.evicted == 2 && !r.no_progress && !r.cannot_help);
    }

    #[test]
    fn one_eviction_that_gives_nothing_back_stops_the_loop() {
        let g = Gate {
            avail: 10,
            need: 25,
            floor: 5,
            pool: vec![10, 10, 10],
            gain_visible: false, // the C library kept it: the reading shows no gain
        };
        let g = std::cell::RefCell::new(g);
        let r = evict_for_ram(
            || g.borrow_mut().admit(),
            || g.borrow().available(),
            || g.borrow_mut().evict(),
            8,
            30 * MIB,
            EVICTABLE_ALL,
        );
        assert!(!r.fits && r.evicted == 1 && r.no_progress, "{r:?}");
        assert_eq!(
            g.borrow().pool.len(),
            2,
            "the conversations after it stay parked"
        );
    }

    #[test]
    fn short_by_more_than_all_evictable_refuses_without_evicting() {
        let g = Gate {
            avail: 100,
            need: 200,
            floor: 5,
            pool: vec![10, 10],
            gain_visible: true,
        };
        let g = std::cell::RefCell::new(g);
        let r = evict_for_ram(
            || g.borrow_mut().admit(),
            || g.borrow().available(),
            || g.borrow_mut().evict(),
            8,
            1000 * MIB,
            50 * MIB,
        );
        assert!(
            r.cannot_help && r.short_by == 900 * MIB && r.evicted == 0,
            "{r:?}"
        );
    }

    #[test]
    fn the_loop_respects_max_evictions() {
        let g = Gate {
            avail: 10,
            need: 10_000,
            floor: 5,
            pool: vec![100; 50],
            gain_visible: true,
        };
        let g = std::cell::RefCell::new(g);
        let r = evict_for_ram(
            || g.borrow_mut().admit(),
            || g.borrow().available(),
            || g.borrow_mut().evict(),
            3,
            0,
            EVICTABLE_ALL,
        );
        assert!(!r.fits && r.evicted == 3 && !r.no_progress, "{r:?}");
    }

    #[test]
    fn an_empty_cache_stops_immediately() {
        let g = Gate {
            avail: 10,
            need: 25,
            floor: 5,
            pool: vec![],
            gain_visible: true,
        };
        let g = std::cell::RefCell::new(g);
        let r = evict_for_ram(
            || g.borrow_mut().admit(),
            || g.borrow().available(),
            || g.borrow_mut().evict(),
            8,
            0,
            EVICTABLE_ALL,
        );
        assert!(!r.fits && r.evicted == 0 && !r.no_progress, "{r:?}");
    }
}
