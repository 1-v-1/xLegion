//! L3 of the cooling path: the cold pool's overflow, on disk.
//!
//! [`super::ColdPool`] is budgeted host memory; what it evicts least-recently-used does not
//! have to die — it can sink one layer further, into a directory of session files
//! ([`super::SessionStore`]: exclusive 0600 temporary, flush, rename, directory flush; reads
//! fail-closed against the identity and the read limits). An L3 entry is a cold entry whose
//! bytes are already a packed [`super::Snapshot`], so the file carries the prefix and the blob
//! verbatim; the capture-order block ids are not stored, because the packed layers carry the
//! same order and the restore maps positionally.
//!
//! The index is in memory (prefixes and paths only, the bytes stay on disk) and is built at
//! open from the directory, so a placement's lookup is one pass over prefixes, not one read
//! per file.

use std::path::PathBuf;

use super::{
    ColdEntry, SessionEntry, SessionIdentity, SessionReadLimits, SessionStore, SpillBudget,
    TAIL_NONE,
};

/// A directory of cold entries on disk, indexed by prefix.
#[derive(Debug)]
pub struct ColdSsd {
    store: SessionStore,
    identity: SessionIdentity,
    /// `(key, prefix, path, bytes on disk)`, in directory order.
    index: Vec<(u64, Vec<u32>, PathBuf, u64)>,
    /// What the tier holds and has promised (Strata's spill budget): every write reserves its
    /// estimate first and the reservation counts until the write ends.
    budget: SpillBudget,
}

/// One `write`'s outcome: the bytes that landed, or a refusal the cap made before any I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Write {
    Written(u64),
    Skipped,
}

/// Fixed overhead of the session wrapper around a blob (header, identity, entry framing).
const HEADER_SLACK: u64 = 4096;

impl ColdSsd {
    /// Opens `dir` and indexes what is already there: every file of this identity, by its
    /// first entry's prefix. A file that does not fail-closed is skipped with the store's
    /// own error, not fatal to the directory.
    pub fn open(
        dir: impl Into<PathBuf>,
        identity: SessionIdentity,
        cap_bytes: u64,
    ) -> std::io::Result<Self> {
        let store = SessionStore::open(dir)?;
        let mut index = Vec::new();
        let mut budget = SpillBudget {
            cap: cap_bytes,
            ..Default::default()
        };
        for path in store.adopt(identity)? {
            let Ok(session) = store.read(&path, identity, SessionReadLimits::default()) else {
                continue;
            };
            let Some(first) = session.entries.first() else {
                continue;
            };
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            budget.used += bytes;
            index.push((
                super::cold_key(&first.prefix),
                first.prefix.clone(),
                path,
                bytes,
            ));
        }
        Ok(Self {
            store,
            identity,
            index,
            budget,
        })
    }

    /// Whether an entry's prefix already has a file on the tier (B10's reclaim works from
    /// here: an entry with an L3 copy can leave the pool without losing its bytes).
    pub fn contains(&self, prefix: &[u32]) -> bool {
        let key = super::cold_key(prefix);
        self.index.iter().any(|(k, _, _, _)| *k == key)
    }

    /// Reserve `n` bytes of the cap for a write the background thread will perform.
    pub fn try_reserve(&mut self, n: u64) -> bool {
        self.budget.reserve(n)
    }

    /// A reservation whose write will not happen: hand it back.
    pub fn release(&mut self, n: u64) {
        self.budget.finish(n, 0);
    }

    /// Apply one background write's acknowledgement: settle the reservation, then index the
    /// file — replacing any earlier file of the same key — or, past the cap, take the oldest
    /// files back until `used` fits. A failed write releases its reservation and indexes
    /// nothing.
    pub fn absorb(&mut self, key: u64, prefix: Vec<u32>, bytes: u64, reserve: u64, failed: bool) {
        self.budget.finish(reserve, if failed { 0 } else { bytes });
        if failed {
            return;
        }
        if let Some(pos) = self.index.iter().position(|(k, _, _, _)| *k == key) {
            let (_, _, old, old_len) = self.index.remove(pos);
            let _ = self.store.remove(&old);
            self.budget.drop(old_len);
        }
        let path = self.store.root().join(format!("cold-{key:016x}.sess"));
        self.index.push((key, prefix, path, bytes));
        while self.budget.over() && self.index.len() > 1 {
            let Some(pos) = self.index.iter().position(|(k, _, _, _)| *k != key) else {
                break;
            };
            let (_, _, old, old_len) = self.index.remove(pos);
            let _ = self.store.remove(&old);
            self.budget.drop(old_len);
        }
    }

    /// The directory the tier writes to (the background writer's own handle opens it too).
    pub fn root(&self) -> &std::path::Path {
        self.store.root()
    }

    /// What the tier holds, and what it has promised.
    pub fn used(&self) -> u64 {
        self.budget.used
    }

    pub fn reserved(&self) -> u64 {
        self.budget.reserved
    }

    pub fn cap(&self) -> u64 {
        self.budget.cap
    }

    /// Writes one cold entry under its prefix's key, replacing any earlier file of the same
    /// key (the pool evicts and re-sinks the same prefix over a long run).
    pub fn write(&mut self, entry: &ColdEntry) -> std::io::Result<Write> {
        let key = super::cold_key(&entry.prefix);
        // A replace gives the old bytes back first: the entry leaving and the new one arriving
        // are one accounting event, not two.
        if let Some(pos) = self.index.iter().position(|(k, _, _, _)| *k == key) {
            let (_, _, old, old_len) = self.index.remove(pos);
            let _ = self.store.remove(&old);
            self.budget.drop(old_len);
        }
        let reserve = entry.blob.len() as u64 + HEADER_SLACK;
        if !self.budget.reserve(reserve) {
            return Ok(Write::Skipped);
        }
        let name = format!("cold-{key:016x}");
        self.store.write(
            &name,
            self.identity,
            &[SessionEntry {
                prefix: entry.prefix.clone(),
                blob: entry.blob.clone(),
                tail_meta: if entry.tail_cells == TAIL_NONE {
                    TAIL_NONE
                } else {
                    entry.tail_cells
                },
            }],
        )?;
        let path = self.store.root().join(format!("{name}.sess"));
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(reserve);
        self.budget.finish(reserve, bytes);
        if self.budget.over() {
            // A file larger than its reservation: take it back so `used` never passes the cap.
            let _ = self.store.remove(&path);
            self.budget.drop(bytes);
            return Ok(Write::Skipped);
        }
        self.index.push((key, entry.prefix.clone(), path, bytes));
        Ok(Write::Written(bytes))
    }

    /// The longest indexed prefix of `prompt` — what a placement resumes from when the cold
    /// pool's own prefixes missed.
    pub fn match_prefix(&self, prompt: &[u32]) -> Option<Vec<u32>> {
        self.index
            .iter()
            .filter(|(_, prefix, _, _)| {
                prefix.len() <= prompt.len() && prefix.iter().zip(prompt).all(|(a, b)| a == b)
            })
            .max_by_key(|(_, prefix, _, _)| prefix.len())
            .map(|(_, prefix, _, _)| prefix.clone())
    }

    /// Reads one indexed prefix back as a cold entry (the caller puts it into the cold pool).
    pub fn read(&mut self, prefix: &[u32]) -> Option<ColdEntry> {
        let key = super::cold_key(prefix);
        let (_, indexed, path, _) = self.index.iter().find(|(k, _, _, _)| *k == key)?.clone();
        let session = self
            .store
            .read(&path, self.identity, SessionReadLimits::default())
            .ok()?;
        let first = session.entries.first()?;
        if first.prefix != indexed {
            return None;
        }
        Some(ColdEntry {
            prefix: first.prefix.clone(),
            blocks: Vec::new(),
            blob: first.blob.clone(),
            tail_cells: first.tail_meta,
        })
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn entry(n: u32, tokens: &[u32]) -> ColdEntry {
        ColdEntry {
            prefix: tokens.to_vec(),
            blocks: vec![n],
            blob: vec![n as u8; 32],
            tail_cells: TAIL_NONE,
        }
    }

    fn temp(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("legion-cold-ssd-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn write_match_read_round_trip() {
        let dir = temp("rt");
        let id = SessionIdentity {
            model: 1,
            config: 2,
        };
        let mut ssd = ColdSsd::open(&dir, id, 1 << 30).unwrap();
        assert_eq!(ssd.len(), 0);
        let e = entry(7, &[1, 2, 3, 4]);
        ssd.write(&e).unwrap();
        assert_eq!(ssd.len(), 1);
        assert_eq!(
            ssd.match_prefix(&[1, 2, 3, 4, 5, 6]).as_deref(),
            Some(&[1u32, 2, 3, 4][..])
        );
        assert_eq!(ssd.match_prefix(&[9]), None);
        let got = ssd.read(&[1, 2, 3, 4]).unwrap();
        assert_eq!(got.prefix, e.prefix);
        assert_eq!(got.blob, e.blob);
        assert_eq!(got.tail_cells, TAIL_NONE);
        // a reopened store re-indexes what is on disk
        let again = ColdSsd::open(&dir, id, 1 << 30).unwrap();
        assert_eq!(again.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rewriting_a_key_replaces_the_file() {
        let dir = temp("rw");
        let id = SessionIdentity {
            model: 1,
            config: 2,
        };
        let mut ssd = ColdSsd::open(&dir, id, 1 << 30).unwrap();
        ssd.write(&entry(1, &[1, 2])).unwrap();
        ssd.write(&entry(2, &[1, 2])).unwrap();
        assert_eq!(ssd.len(), 1, "the same prefix replaces, not stacks");
        let files: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files.len(), 1, "{files:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_cap_gates_writes_and_a_replace_returns_the_old_bytes() {
        let dir = temp("cap");
        let id = SessionIdentity {
            model: 1,
            config: 2,
        };
        let mut ssd = ColdSsd::open(&dir, id, 200_000).unwrap();
        let mk = |n: u32, len: usize| ColdEntry {
            prefix: vec![n],
            blocks: vec![9],
            blob: vec![n as u8; len],
            tail_cells: TAIL_NONE,
        };
        assert!(matches!(
            ssd.write(&mk(1, 100_000)).unwrap(),
            Write::Written(_)
        ));
        let held = ssd.used();
        assert!(held > 100_000, "the wrapper overhead counts: {held}");
        // a second prefix that would pass the cap is refused before any I/O
        assert_eq!(ssd.write(&mk(2, 150_000)).unwrap(), Write::Skipped);
        assert_eq!(ssd.used(), held);
        // a replace gives the old bytes back: only the new file is held afterwards
        assert!(matches!(
            ssd.write(&mk(1, 120_000)).unwrap(),
            Write::Written(_)
        ));
        assert!(
            ssd.used() >= 120_000 && ssd.used() <= 200_000,
            "{}",
            ssd.used()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pool_eviction_reaches_the_ssd_and_comes_back() {
        let dir = temp("cross");
        let id = SessionIdentity {
            model: 1,
            config: 2,
        };
        // a two-entry cold pool: putting a third evicts the least recently used one
        let mut pool = super::super::ColdPool::new(2 * 32);
        let mut ssd = ColdSsd::open(&dir, id, 1 << 30).unwrap();
        let mk = |n: u32, fill: u8| super::super::ColdEntry {
            prefix: vec![n],
            blocks: vec![9],
            blob: vec![fill; 32],
            tail_cells: TAIL_NONE,
        };
        pool.put(mk(1, 7));
        pool.put(mk(2, 8));
        let evicted = pool.put(mk(3, 9)).expect("the third put evicts the first");
        assert_eq!(evicted.prefix[0], 1);
        ssd.write(&evicted).unwrap();
        // the pool no longer holds it; the disk does, and a hit re-enters the pool
        assert!(pool.match_prefix(&[1]).is_none());
        assert_eq!(ssd.match_prefix(&[1, 4]).as_deref(), Some(&[1u32][..]));
        let back = ssd.read(&[1]).unwrap();
        assert_eq!(back.blob, vec![7; 32]);
        pool.put(back);
        assert!(pool.match_prefix(&[1, 4]).is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn another_identity_sees_nothing() {
        let dir = temp("id");
        let id = SessionIdentity {
            model: 1,
            config: 2,
        };
        let mut ssd = ColdSsd::open(&dir, id, 1 << 30).unwrap();
        ssd.write(&entry(1, &[1, 2])).unwrap();
        let other = ColdSsd::open(
            &dir,
            SessionIdentity {
                model: 1,
                config: 3,
            },
            1 << 30,
        )
        .unwrap();
        assert_eq!(other.len(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
