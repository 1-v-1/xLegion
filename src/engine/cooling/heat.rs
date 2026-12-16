//! The cooling path's temperature signal: which KV blocks were read, and when.
//!
//! One tick per step, per block: [`BlockHeat::touch`] stamps the blocks a step's sequences read
//! (their tables' blocks), and [`BlockHeat::coolest`] picks the victim among the candidates a
//! window offers. Strata does the same job in-kernel with a clock reference bit
//! (`kv_stream.hpp`'s `slot_stamp`/`slot_ref`, never taking a slot the current call uses); here
//! the signal is host-side and the window is the cooling path's, so a coarse per-step stamp is
//! enough and costs one write per referenced block.
//!
//! Ticks are monotonic per engine (`next_tick`), so `tick_of` comparisons are recency, and a
//! block never touched since the pool was sized reads as 0 — the oldest thing there is.

/// Per-block last-use ticks, indexed by [`BlockId`].
#[derive(Debug, Clone)]
pub struct BlockHeat {
    ticks: Vec<u64>,
    tick: u64,
}

impl BlockHeat {
    /// A heat table over `n_blocks` blocks, every one of them untouched (tick 0).
    pub fn new(n_blocks: usize) -> Self {
        Self {
            ticks: vec![0; n_blocks],
            tick: 0,
        }
    }

    /// Grow or shrink the table with the pool; the new blocks read as untouched.
    pub fn resize(&mut self, n_blocks: usize) {
        self.ticks.resize(n_blocks, 0);
    }

    /// The tick of the step that is about to run.
    pub fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    pub fn current_tick(&self) -> u64 {
        self.tick
    }

    /// Stamp `blocks` as read in the step now ending. Block ids are the pool's `u32` indices;
    /// the caller converts from [`crate::kv::BlockId`] (a newtype over the same value), which
    /// keeps this module free of crate paths and standalone-compilable.
    pub fn touch(&mut self, blocks: &[u32], tick: u64) {
        for &b in blocks {
            if let Some(slot) = self.ticks.get_mut(b as usize) {
                *slot = tick;
            }
        }
    }

    /// The step a block was last read in (0: never).
    pub fn tick_of(&self, b: u32) -> u64 {
        self.ticks.get(b as usize).copied().unwrap_or(0)
    }

    /// The coldest of `candidates` — the smallest tick, ties to the lowest id, deterministically.
    pub fn coolest(&self, candidates: &[u32]) -> Option<u32> {
        let mut best: Option<(u64, u32)> = None;
        for &b in candidates {
            let t = self.tick_of(b);
            if best.is_none_or(|(bt, bb)| t < bt || (t == bt && b < bb)) {
                best = Some((t, b));
            }
        }
        best.map(|(_, b)| b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untouched_blocks_are_the_coldest() {
        let heat = BlockHeat::new(8);
        let v = heat.coolest(&[3, 5]).unwrap();
        assert_eq!(v, 3, "ties go to the lowest id");
        let mut heat = BlockHeat::new(8);
        heat.touch(&[3], 1);
        assert_eq!(heat.coolest(&[3, 5]), Some(5));
    }

    #[test]
    fn touches_replace_recency() {
        let mut heat = BlockHeat::new(4);
        let t = heat.next_tick();
        heat.touch(&[0, 1], t);
        let t2 = heat.next_tick();
        heat.touch(&[1], t2);
        assert_eq!(heat.tick_of(0), t);
        assert_eq!(heat.tick_of(1), t2);
        assert_eq!(heat.coolest(&[0, 1]), Some(0));
    }

    #[test]
    fn resize_keeps_old_marks_and_blanks_new() {
        let mut heat = BlockHeat::new(2);
        heat.touch(&[1], 7);
        heat.resize(6);
        assert_eq!(heat.tick_of(1), 7);
        assert_eq!(heat.tick_of(4), 0);
        heat.resize(3);
        assert_eq!(heat.tick_of(1), 7);
    }
}
