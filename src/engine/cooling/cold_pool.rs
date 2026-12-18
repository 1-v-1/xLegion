//! L2 of the cooling path: a budgeted pool of cold prefixes' KV bytes, in host memory.
//!
//! The cooling path's promise (docs/kv-cooling-refactor.md, figure 2): the fast tier (L1, the
//! existing KV pool) keeps only the working set, and a prefix that leaves it without being read
//! again for a while sinks here instead of being dropped. An entry is one resumable position's
//! worth of KV: the token prefix, the physical block ids it was captured from (meaningless on the
//! far side — the restore allocates fresh ones in capture order), the packed per-block rows
//! ([`super::snapshot::pack`] over [`super::snapshot::BlockLayer`]) and the tail marker.
//!
//! Under budget pressure the pool evicts least-recently-used entries and hands them to the caller
//! (which may sink them to L3, the SSD, or drop them); [`ColdPool::get`] takes an entry out whole
//! so the restore can put it back without a second copy.

use std::collections::BTreeMap;

use super::fingerprint;

/// The pool's key for a prefix: the FNV-1a fingerprint of its little-endian token bytes.
pub fn prefix_key(prefix: &[u32]) -> u64 {
    let bytes: Vec<u8> = prefix.iter().flat_map(|t| t.to_le_bytes()).collect();
    fingerprint(&[&bytes])
}

/// One cold prefix's KV, as [`ColdPool`] holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdEntry {
    /// The token prefix the entry summarizes.
    pub prefix: Vec<u32>,
    /// The physical block ids in capture order (the restore's fresh blocks follow this order).
    pub blocks: Vec<u32>,
    /// [`super::snapshot::pack`] over the per-block [`super::snapshot::BlockLayer`]s.
    pub blob: Vec<u8>,
    /// The partly filled block's cell count, or [`super::session::TAIL_NONE`].
    pub tail_cells: u32,
}

/// A budgeted LRU pool of [`ColdEntry`]s, keyed by the FNV-1a fingerprint of the prefix.
#[derive(Debug)]
pub struct ColdPool {
    budget: u64,
    used: u64,
    tick: u64,
    entries: BTreeMap<u64, ColdEntry>,
    last_used: BTreeMap<u64, u64>,
}

impl ColdPool {
    /// A pool allowed `budget_bytes` of entry bytes (0: every put evicts immediately).
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget: budget_bytes,
            used: 0,
            tick: 0,
            entries: BTreeMap::new(),
            last_used: BTreeMap::new(),
        }
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, prefix: &[u32]) -> bool {
        self.entries.contains_key(&prefix_key(prefix))
    }

    /// Add an entry, charging its bytes; returns the least recently used entry when the budget
    /// is over (the caller sinks it further or drops it). An entry larger than the whole budget
    /// is refused whole — there is nothing to evict that would make room for it.
    /// Take the least recently used entry out whole (B10's reclaim works from here).
    pub fn evict_oldest(&mut self) -> Option<ColdEntry> {
        let (oldest, _) = self
            .last_used
            .iter()
            .min_by_key(|(_, t)| **t)
            .map(|(k, _)| (*k, ()))?;
        let taken = self.entries.remove(&oldest)?;
        self.last_used.remove(&oldest);
        self.used -= taken.blob.len() as u64;
        Some(taken)
    }

    pub fn put(&mut self, entry: ColdEntry) -> Option<ColdEntry> {
        let key = prefix_key(&entry.prefix);
        let size = entry.blob.len() as u64;
        if size > self.budget {
            return Some(entry);
        }
        self.tick += 1;
        // An insert over an existing key replaces the entry: charge the difference, not the
        // whole new size on top of bytes the pool no longer holds. Re-sinking a prefix the
        // pool already holds (a repeating workload's idle passes do exactly that) used to
        // inflate `used` by every re-sink while `len` stayed put.
        let replaced = self.entries.insert(key, entry);
        if let Some(old) = replaced {
            self.used -= old.blob.len() as u64;
        }
        self.last_used.insert(key, self.tick);
        self.used += size;
        let mut evicted = None;
        while self.used > self.budget {
            let (oldest, _) = self
                .last_used
                .iter()
                .min_by_key(|(_, t)| **t)
                .map(|(k, _)| (*k, ()))?;
            let taken = self.entries.remove(&oldest)?;
            self.last_used.remove(&oldest);
            self.used -= taken.blob.len() as u64;
            evicted = Some(taken);
        }
        evicted
    }

    /// The entry whose prefix is the longest prefix of `prompt` — what a placement resumes
    /// from after a prefix cooled out of the radix tree. Ties keep the first entry in key
    /// order, deterministically.
    /// The longest token prefix shared by any held entry and `prompt` — the diagnostic's
    /// "a cold copy could have served part of this prompt" measure. Bounded by the entry
    /// count and the prompt length, and called only by the one-shot diagnostic.
    pub fn longest_prefix_sharing(&self, prompt: &[u32]) -> usize {
        self.entries
            .values()
            .map(|e| {
                e.prefix
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    pub fn match_prefix(&self, prompt: &[u32]) -> Option<&ColdEntry> {
        self.entries
            .values()
            .filter(|e| {
                e.prefix.len() <= prompt.len() && e.prefix.iter().zip(prompt).all(|(a, b)| a == b)
            })
            .max_by_key(|e| e.prefix.len())
    }

    /// Take an entry out whole (the restore re-inserts its blocks elsewhere).
    pub fn get(&mut self, prefix: &[u32]) -> Option<ColdEntry> {
        let key = prefix_key(prefix);
        let taken = self.entries.remove(&key)?;
        self.last_used.remove(&key);
        self.used -= taken.blob.len() as u64;
        Some(taken)
    }

    /// Borrow an entry, marking it recently used.
    pub fn peek(&mut self, prefix: &[u32]) -> Option<&ColdEntry> {
        let key = prefix_key(prefix);
        self.tick += 1;
        self.last_used.insert(key, self.tick);
        self.entries.get(&key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(n: u32, bytes: u64) -> ColdEntry {
        ColdEntry {
            prefix: vec![n; 4],
            blocks: vec![n],
            blob: vec![n as u8; bytes as usize],
            tail_cells: super::super::session::TAIL_NONE,
        }
    }

    #[test]
    fn put_then_get_round_trips() {
        let mut pool = ColdPool::new(1024);
        let e = entry(1, 100);
        assert_eq!(pool.put(e.clone()), None);
        assert!(pool.contains(&e.prefix));
        assert_eq!(pool.used(), 100);
        assert_eq!(pool.get(&e.prefix), Some(e));
        assert!(pool.is_empty());
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn over_budget_evicts_least_recently_used() {
        let mut pool = ColdPool::new(250);
        assert_eq!(pool.put(entry(1, 100)), None);
        assert_eq!(pool.put(entry(2, 100)), None);
        // touch 1 so 2 is the coldest, then push 3 in
        pool.peek(&vec![1u32; 4]);
        let evicted = pool.put(entry(3, 100));
        assert_eq!(evicted.map(|e| e.prefix[0]), Some(2));
        assert_eq!(pool.used(), 200);
        assert!(pool.contains(&vec![1u32; 4]));
        assert!(pool.contains(&vec![3u32; 4]));
    }

    #[test]
    fn re_sinking_a_prefix_replaces_its_bytes_instead_of_stacking() {
        let mut pool = ColdPool::new(1024);
        let mk = |fill: u8, len: usize| ColdEntry {
            prefix: vec![7],
            blocks: vec![1],
            blob: vec![fill; len],
            tail_cells: super::super::TAIL_NONE,
        };
        assert!(pool.put(mk(1, 100)).is_none());
        assert_eq!(pool.used(), 100);
        // the same prefix again, bigger: the old bytes leave the account with the entry
        assert!(pool.put(mk(2, 250)).is_none());
        assert_eq!(
            pool.used(),
            250,
            "replaced entry must not stack on the old bytes"
        );
        assert_eq!(pool.len(), 1);
        // three distinct keys still add up
        let mut e8 = mk(3, 50);
        e8.prefix = vec![8];
        assert!(pool.put(e8).is_none());
        let mut e9 = mk(4, 50);
        e9.prefix = vec![9];
        assert!(pool.put(e9).is_none());
        assert_eq!(pool.used(), 350);
        assert_eq!(pool.len(), 3);
    }

    #[test]
    fn an_entry_bigger_than_the_budget_is_refused_whole() {
        let mut pool = ColdPool::new(64);
        assert_eq!(pool.put(entry(1, 100)).map(|e| e.prefix[0]), Some(1));
        assert!(pool.is_empty());
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn a_zero_budget_keeps_nothing() {
        let mut pool = ColdPool::new(0);
        assert!(pool.put(entry(1, 1)).is_some());
        assert!(pool.is_empty());
    }

    #[test]
    fn match_prefix_takes_the_longest() {
        let mut pool = ColdPool::new(4096);
        let short = ColdEntry {
            prefix: vec![1, 2],
            blocks: vec![1],
            blob: vec![0; 8],
            tail_cells: super::super::session::TAIL_NONE,
        };
        let long = ColdEntry {
            prefix: vec![1, 2, 3, 4, 5],
            blocks: vec![1, 2],
            blob: vec![0; 16],
            tail_cells: super::super::session::TAIL_NONE,
        };
        let other = ColdEntry {
            prefix: vec![9],
            blocks: vec![3],
            blob: vec![0; 8],
            tail_cells: super::super::session::TAIL_NONE,
        };
        pool.put(short);
        pool.put(long);
        pool.put(other);
        assert_eq!(
            pool.match_prefix(&[1, 2, 3, 4, 5, 6])
                .map(|e| e.prefix.len()),
            Some(5)
        );
        assert_eq!(
            pool.match_prefix(&[1, 2, 7]).map(|e| e.prefix.len()),
            Some(2)
        );
        assert_eq!(pool.match_prefix(&[8]), None);
        assert_eq!(
            pool.match_prefix(&[1, 2, 3, 4, 5]).map(|e| e.blocks.len()),
            Some(2)
        );
    }

    #[test]
    fn peek_marks_recency_for_the_next_eviction() {
        let mut pool = ColdPool::new(250);
        pool.put(entry(1, 100));
        pool.put(entry(2, 100));
        pool.peek(&vec![2u32; 4]);
        assert_eq!(pool.put(entry(3, 100)).map(|e| e.prefix[0]), Some(1));
    }
}
