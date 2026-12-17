//! The L3 tier's background writer: the sink path reserves and enqueues, a thread writes, and
//! the acknowledgements come back for the worker to absorb into the index and the budget.
//!
//! Strata's `BackgroundWriter` exists because a multi-gigabyte session write on the admission
//! path is a stall the request pays in latency; moving the write off the critical path is the
//! whole point, so the queue and the acknowledgement are the contract, not the thread itself:
//! a write that is queued but not yet in the index is a miss for a lookup (the placement
//! recomputes or resumes from elsewhere), and a worker that exits leaves whatever is still
//! queued unwritten, exactly as Strata's does.
//!
//! Std-only on purpose (the cooling tree's standalone test build has no threads beyond std):
//! `mpsc` is std, and the store's rename-based write is self-contained per file, so the writer
//! thread owns its own [`SessionStore`] handle of the same directory.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};

use super::{ColdEntry, SessionEntry, SessionIdentity, SessionStore, TAIL_NONE};

/// What the sink path hands the writer: the entry plus the reservation its size was charged
/// under, so the acknowledgement can settle the reservation against the file's real size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    /// A cold-pool overflow: the L3 directory.
    L3,
    /// A session capture: the session directory.
    Capture,
}

#[derive(Debug, Clone)]
pub struct Pending {
    /// The entry to write.
    pub entry: ColdEntry,
    /// The bytes the worker's budget reserved for this write.
    pub reserve: u64,
    /// Which directory the write belongs to.
    pub kind: JobKind,
    /// The file name the writer must use.
    pub name: String,
}

/// What the writer thread returns: the file's real size and the reservation it settles.
#[derive(Debug, Clone)]
pub struct Ack {
    /// The entry's prefix fingerprint key.
    pub key: u64,
    /// The entry's prefix, for the index.
    pub prefix: Vec<u32>,
    /// The bytes the file ended up holding.
    pub bytes: u64,
    /// The reservation to release.
    pub reserve: u64,
    /// The write failed: the reservation goes back and nothing enters the index.
    pub failed: bool,
    /// Which directory the write belonged to.
    pub kind: JobKind,
}

/// The pending queue's byte cap: past it the sink path falls back to writing synchronously
/// rather than growing an unbounded backlog the worker would have to drain later.
pub const QUEUE_CAP_BYTES: u64 = 2 << 30;

/// The queue, pure: push enforces the cap, drain hands out at most `max` entries in order and
/// keeps the accounting straight.
#[derive(Debug, Default)]
pub struct Queue {
    pending: VecDeque<Pending>,
    queued_bytes: u64,
}

impl Queue {
    /// Append `entry`, reserving `entry`'s blob under [`QUEUE_CAP_BYTES`]. `None` when the cap
    /// is already reached: the caller writes synchronously instead.
    pub fn push(&mut self, entry: ColdEntry, kind: JobKind, name: String) -> Option<()> {
        let size = entry.blob.len() as u64;
        if self.queued_bytes + size > QUEUE_CAP_BYTES {
            return None;
        }
        self.queued_bytes += size;
        self.pending.push_back(Pending {
            kind,
            name,
            entry,
            reserve: size,
        });
        Some(())
    }

    /// Hand out at most `max` entries, oldest first.
    pub fn drain(&mut self, max: usize) -> Vec<Pending> {
        let n = max.min(self.pending.len());
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(p) = self.pending.pop_front() else {
                break;
            };
            self.queued_bytes = self.queued_bytes.saturating_sub(p.entry.blob.len() as u64);
            out.push(p);
        }
        out
    }

    /// Bytes queued right now.
    pub fn queued_bytes(&self) -> u64 {
        self.queued_bytes
    }

    /// Entries queued right now.
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Spawns the writer thread: it owns a store handle of `dir`, writes every [`Pending`] it
/// receives, and answers with an [`Ack`]. When the sender drops it drains what is left and
/// exits, so a graceful stop flushes the queue; a hard exit leaves it unwritten.
pub fn spawn(
    dir: PathBuf,
    identity: SessionIdentity,
    session_dir: Option<PathBuf>,
) -> std::io::Result<(SyncSender<Pending>, Receiver<Ack>)> {
    let store = SessionStore::open(dir)?;
    let session_store = session_dir.map(SessionStore::open).transpose()?;
    // Bounded: a stalled writer builds backpressure instead of an unbounded queue.
    let (tx, rx) = sync_channel::<Pending>(64);
    let (atx, arx) = channel::<Ack>();
    std::thread::Builder::new()
        .name("kv-cold-ssd-writer".into())
        .spawn(move || {
            let store = store;
            let tx = atx;
            while let Ok(p) = rx.recv() {
                let key = super::cold_key(&p.entry.prefix);
                let name = p.name.clone();
                let store = match p.kind {
                    JobKind::L3 => &store,
                    JobKind::Capture => session_store.as_ref().unwrap_or(&store),
                };
                let outcome = store.write(
                    &name,
                    identity,
                    &[SessionEntry {
                        prefix: p.entry.prefix.clone(),
                        blob: p.entry.blob.clone(),
                        tail_meta: if p.entry.tail_cells == TAIL_NONE {
                            TAIL_NONE
                        } else {
                            p.entry.tail_cells
                        },
                    }],
                );
                let bytes = std::fs::metadata(store.root().join(format!("{name}.sess")))
                    .map(|m| m.len())
                    .unwrap_or(p.reserve);
                let ack = match outcome {
                    Ok(()) => Ack {
                        kind: p.kind,
                        key,
                        prefix: p.entry.prefix.clone(),
                        bytes,
                        reserve: p.reserve,
                        failed: false,
                    },
                    Err(_) => Ack {
                        kind: p.kind,
                        key,
                        prefix: p.entry.prefix.clone(),
                        bytes: 0,
                        reserve: p.reserve,
                        failed: true,
                    },
                };
                let _ = tx.send(ack);
            }
        })
        .map_err(|e| std::io::Error::other(e))?;
    Ok((tx, arx))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(n: u32, len: usize) -> ColdEntry {
        ColdEntry {
            prefix: vec![n],
            blocks: vec![9],
            blob: vec![n as u8; len],
            tail_cells: TAIL_NONE,
        }
    }

    #[test]
    fn the_cap_refuses_further_writes_and_drain_keeps_order_and_accounting() {
        let mut q = Queue::default();
        assert!(q.push(mk(1, 10), JobKind::L3, "a".into()).is_some());
        assert!(q.push(mk(2, 20), JobKind::L3, "b".into()).is_some());
        assert_eq!(q.queued_bytes(), 30);
        assert_eq!(q.len(), 2);
        let out = q.drain(1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].entry.prefix, vec![1]);
        assert_eq!(out[0].reserve, 10);
        assert_eq!(q.queued_bytes(), 20);
        assert_eq!(q.len(), 1);
        assert!(q.is_empty() == false);
        // the cap is byte-based: a single entry past it is refused whole
        let mut big = Queue::default();
        assert!(
            big.push(
                mk(3, (QUEUE_CAP_BYTES + 1) as usize),
                JobKind::L3,
                "c".into()
            )
            .is_none()
        );
        assert_eq!(big.queued_bytes(), 0);
    }

    #[test]
    fn the_writer_thread_answers_every_pending() {
        let dir = std::env::temp_dir().join(format!("kv-ssd-writer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (tx, rx) = spawn(
            dir.clone(),
            SessionIdentity {
                model: 1,
                config: 2,
            },
            None,
        )
        .unwrap();
        tx.send(Pending {
            kind: JobKind::L3,
            name: "cold-0000000000000007".into(),
            entry: mk(7, 64),
            reserve: 64,
        })
        .unwrap();
        tx.send(Pending {
            kind: JobKind::Capture,
            name: "0000000000000008".into(),
            entry: mk(8, 96),
            reserve: 96,
        })
        .unwrap();
        drop(tx);
        let mut acks = Vec::new();
        while let Ok(a) = rx.recv() {
            acks.push(a);
        }
        assert_eq!(acks.len(), 2, "{acks:?}");
        assert!(acks.iter().all(|a| !a.failed), "{acks:?}");
        assert!(acks.iter().all(|a| a.bytes >= 64), "{acks:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
