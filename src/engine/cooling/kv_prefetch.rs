//! The KV prefetch queue (borrow-list item ⑥, Strata's `kv_released`/`kv_ready` event pairs in
//! their queue form): the blocks a placement is about to read are issued into a bounded FIFO so
//! the reader drains them in order, and the counters say whether the overlap is paying.
//!
//! Strata overlaps a *layer's* copy with the *previous layer's* compute inside the prefill
//! graph; Legion's per-layer copy lives in the CUDA paged-attention launch, one node at a time,
//! with no cross-node tensor access from Rust — so the cross-layer form waits for that hook
//! (recorded in the borrow list), and this queue is the piece that is real today: every block a
//! cold or session promote brings back passes through it, in order, counted.
//!
//! Std-only on purpose, like the rest of the cooling tree.

use std::collections::VecDeque;

/// The queue's depth in blocks: past it an issue is refused and counted, so a stalled reader
/// cannot grow the queue without bound.
pub const CAP_BLOCKS: usize = 512;

/// What the queue moves: one placement's block ids, in capture order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefetchQueue {
    pending: VecDeque<Vec<u32>>,
    issued: u64,
    joined: u64,
    refused: u64,
}

impl PrefetchQueue {
    /// Offer `blocks` for the reader to drain. Refused whole when the queue is at [`CAP_BLOCKS`].
    pub fn issue(&mut self, blocks: Vec<u32>) -> bool {
        if blocks.is_empty() || self.pending.len() >= CAP_BLOCKS {
            if !blocks.is_empty() {
                self.refused += 1;
            }
            return false;
        }
        self.issued += blocks.len() as u64;
        self.pending.push_back(blocks);
        true
    }

    /// The next placement's blocks, oldest first.
    pub fn take(&mut self) -> Option<Vec<u32>> {
        let out = self.pending.pop_front()?;
        self.joined += out.len() as u64;
        Some(out)
    }

    /// Blocks offered since start.
    pub fn issued(&self) -> u64 {
        self.issued
    }

    /// Blocks the reader has drained since start.
    pub fn joined(&self) -> u64 {
        self.joined
    }

    /// Placements the depth cap refused since start.
    pub fn refused(&self) -> u64 {
        self.refused
    }

    /// Placements waiting right now.
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_queue_keeps_order_and_counts_every_path() {
        let mut q = PrefetchQueue::default();
        assert!(q.issue(vec![1, 2, 3]));
        assert!(q.issue(vec![4]));
        assert!(!q.issue(vec![]));
        assert_eq!(q.issued(), 4);
        assert_eq!(q.len(), 2);
        assert_eq!(q.take(), Some(vec![1, 2, 3]));
        assert_eq!(q.take(), Some(vec![4]));
        assert_eq!(q.take(), None);
        assert_eq!(q.joined(), 4);
        assert_eq!(q.refused(), 0);
    }

    #[test]
    fn the_depth_cap_refuses_without_growing() {
        let mut q = PrefetchQueue::default();
        for i in 0..CAP_BLOCKS {
            assert!(q.issue(vec![i as u32]));
        }
        assert!(!q.issue(vec![999]));
        assert_eq!(q.refused(), 1);
        assert_eq!(q.len(), CAP_BLOCKS);
        assert!(q.take().is_some());
        assert!(q.issue(vec![999]));
    }
}
