//! The hardware connection (#1222): under tensor parallelism over machines only rank 0 serves
//! HTTP, so `legion top` against it would see only rank 0's GPU. While a dashboard watches rank
//! 0 (its sampler runs, [`crate::server::stats::StatsHub::attach`]), rank 0 dials one such
//! connection to every other rank ([`super::dial_hw`], [`Peers`]); each rank takes it on a
//! thread of its own ([`super::ControlListener::accept_side`]), starts the same NVML sampler
//! rank 0 runs, and sends its GPUs' readings ([`RankHw`]) every [`PUSH_EVERY`] until rank 0
//! hangs up: then its sampler stops. Rank 0 merges the latest reading of each rank into its
//! snapshot ([`Peers::readings`]).
//!
//! Nothing here touches the steps: the readings travel on their own connection and threads,
//! never on the control connection the steps take, and only while someone watches. A reading
//! is a few hundred bytes of JSON a GPU, four times a second.
//!
//! Frames, little endian: `version: u32` ([`HW_VERSION`]), `len: u32`, then `len` bytes of a
//! [`RankHw`] as JSON.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::dashboard::snapshot::{GpuSnap, HwStatus, RankSnap};

#[cfg(test)]
mod tests;

/// The readings' frame version: both ends must speak it.
pub const HW_VERSION: u32 = 1;

/// How often a rank sends its readings (its sampler's own interval).
pub const PUSH_EVERY: Duration = Duration::from_millis(250);

/// A rank's reading older than this is left out of rank 0's snapshot (the rank stopped
/// sending).
pub const STALE: Duration = Duration::from_secs(5);

/// A rank rank 0 could not reach is dialed again no sooner than this.
pub const RETRY: Duration = Duration::from_secs(10);

/// The most bytes one reading may take (a few KB a GPU).
const MAX_FRAME: usize = 1 << 20;

/// One rank's GPUs, as its sampler reads them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RankHw {
    pub rank: u32,
    /// The rank's host name (empty when it has none).
    pub host: String,
    /// Whether its sampler runs, and why not.
    pub hw: HwStatus,
    /// Its GPUs, as rank 0's own ([`crate::server::stats::gpu_snaps`]) without Legion's bytes,
    /// which rank 0 counts.
    pub gpus: Vec<GpuSnap>,
}

/// `reading` as a frame.
pub fn encode(reading: &RankHw) -> Vec<u8> {
    let json = serde_json::to_vec(reading).unwrap_or_default();
    let mut b = Vec::with_capacity(8 + json.len());
    b.extend_from_slice(&HW_VERSION.to_le_bytes());
    b.extend_from_slice(&(json.len() as u32).to_le_bytes());
    b.extend_from_slice(&json);
    b
}

/// Reads one frame: `Ok(None)` at a clean end of the stream.
pub fn read(r: &mut impl Read) -> io::Result<Option<RankHw>> {
    let mut head = [0u8; 8];
    match r.read_exact(&mut head[..4]) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    r.read_exact(&mut head[4..])?;
    let version = u32::from_le_bytes(head[..4].try_into().expect("4 bytes"));
    let len = u32::from_le_bytes(head[4..].try_into().expect("4 bytes")) as usize;
    if version != HW_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("hardware readings version {version}, this build speaks {HW_VERSION}"),
        ));
    }
    if len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed hardware reading",
        ));
    }
    let mut json = vec![0u8; len];
    r.read_exact(&mut json)?;
    serde_json::from_slice(&json)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// This machine's host name (empty without one).
pub fn host_name() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|h| h.trim().to_string())
        .unwrap_or_default()
}

/// A rank above 0's end: samples its first `gpus` GPUs (all with 0) and sends their readings
/// every [`PUSH_EVERY`] until rank 0 hangs up. The sampler runs only as long as this does.
pub fn serve(mut s: TcpStream, rank: usize, gpus: usize) -> io::Result<()> {
    // A rank 0 that stopped reading must not hold this thread forever.
    s.set_write_timeout(Some(STALE))?;
    let host = host_name();
    let counters = crate::hw::counters::HwCounters::start(PUSH_EVERY);
    let header = crate::dashboard::snapshot::Header {
        gpus: gpus as u32,
        ..Default::default()
    };
    let stats = crate::engine::EngineStats::default();
    match &counters {
        Ok(c) => tracing::info!(gpus = ?c.gpus(), "dashboard: hardware sampler started for rank 0"),
        Err(e) => tracing::info!(error = %e, "dashboard: no hardware sampler for rank 0"),
    }
    loop {
        let reading = match &counters {
            Ok(c) => RankHw {
                rank: rank as u32,
                host: host.clone(),
                hw: HwStatus {
                    sampling: true,
                    reason: None,
                },
                gpus: crate::server::stats::gpu_snaps(&c.live(), &stats, &header),
            },
            Err(e) => RankHw {
                rank: rank as u32,
                host: host.clone(),
                hw: HwStatus {
                    sampling: false,
                    reason: Some(e.clone()),
                },
                gpus: Vec::new(),
            },
        };
        let sent = s.write_all(&encode(&reading)).and_then(|()| s.flush());
        if let Err(e) = sent {
            tracing::info!("dashboard: rank 0 stopped watching, hardware sampler stopped");
            return match e.kind() {
                io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset => Ok(()),
                _ => Err(e),
            };
        }
        std::thread::sleep(PUSH_EVERY);
    }
}

/// One rank's side of [`Peers`].
#[derive(Debug, Default)]
struct Slot {
    /// Its latest reading and when it came (or why there is none).
    last: Option<(Instant, RankHw)>,
    /// A reader thread runs for it.
    reading: bool,
    /// When a dial last failed.
    failed: Option<Instant>,
}

/// Rank 0's end: a reader thread per rank above 0 while a dashboard watches, and the latest
/// reading of each.
pub struct Peers {
    /// Every rank's address (`--tp-peers`), in rank order.
    addrs: Vec<String>,
    host: String,
    wanted: AtomicBool,
    slots: Mutex<Vec<Slot>>,
}

impl Peers {
    pub fn new(addrs: Vec<String>) -> Arc<Self> {
        let n = addrs.len();
        Arc::new(Self {
            addrs,
            host: host_name(),
            wanted: AtomicBool::new(false),
            slots: Mutex::new((0..n).map(|_| Slot::default()).collect()),
        })
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, Vec<Slot>> {
        self.slots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A dashboard watches: a reader for every rank above 0 that has none (a rank whose dial
    /// failed once [`RETRY`] has passed).
    pub fn want(self: &Arc<Self>) {
        self.wanted.store(true, Ordering::Relaxed);
        let mut slots = self.slots();
        for (rank, slot) in slots.iter_mut().enumerate().skip(1) {
            if slot.reading || slot.failed.is_some_and(|t| t.elapsed() < RETRY) {
                continue;
            }
            slot.reading = true;
            let me = self.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("legion-hw-r{rank}"))
                .spawn(move || me.read_rank(rank));
            if spawned.is_err() {
                slot.reading = false;
                slot.failed = Some(Instant::now());
            }
        }
    }

    /// No dashboard watches any more: the readers hang up at their next reading, and the
    /// ranks stop their samplers.
    pub fn stop(&self) {
        self.wanted.store(false, Ordering::Relaxed);
    }

    /// Reads rank `rank`'s readings while wanted.
    fn read_rank(&self, rank: usize) {
        let ended = self.dial_and_read(rank);
        let mut slots = self.slots();
        let slot = &mut slots[rank];
        slot.reading = false;
        if let Err(e) = ended {
            tracing::debug!(rank, error = %e, "dashboard: no hardware readings from a rank");
            slot.failed = Some(Instant::now());
            slot.last = Some((
                Instant::now(),
                RankHw {
                    rank: rank as u32,
                    hw: HwStatus {
                        sampling: false,
                        reason: Some(format!("rank {rank}: {e}")),
                    },
                    ..Default::default()
                },
            ));
        }
    }

    fn dial_and_read(&self, rank: usize) -> io::Result<()> {
        let mut s = super::dial_hw(&self.addrs[rank], rank, self.addrs.len())?;
        s.set_read_timeout(Some(STALE))?;
        while self.wanted.load(Ordering::Relaxed) {
            let Some(mut reading) = read(&mut s)? else {
                return Ok(());
            };
            reading.rank = rank as u32;
            self.slots()[rank].last = Some((Instant::now(), reading));
        }
        Ok(())
    }

    /// Every rank above 0's latest reading not older than [`STALE`] at `now`, in rank order.
    pub fn readings(&self, now: Instant) -> Vec<RankHw> {
        self.slots()
            .iter()
            .filter_map(|s| s.last.as_ref())
            .filter(|(at, _)| now.saturating_duration_since(*at) < STALE)
            .map(|(_, r)| r.clone())
            .collect()
    }

    /// Rank 0's host name.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Ranks, including rank 0.
    pub fn n_ranks(&self) -> usize {
        self.addrs.len()
    }
}

/// Merges the other ranks' `readings` into rank 0's `gpus` (which keep rank 0) and returns
/// every rank's line for the snapshot (rank 0's from `host` and `hw`), in rank order. A rank
/// without a fresh reading has a line that says so and no GPUs.
pub fn merge(
    gpus: &mut Vec<GpuSnap>,
    hw: &HwStatus,
    host: &str,
    n_ranks: usize,
    mut readings: Vec<RankHw>,
) -> Vec<RankSnap> {
    let mut ranks = vec![RankSnap {
        rank: 0,
        host: host.to_string(),
        hw: hw.clone(),
    }];
    readings.sort_by_key(|r| r.rank);
    for rank in 1..n_ranks as u32 {
        match readings.iter_mut().find(|r| r.rank == rank) {
            Some(r) => {
                for mut g in std::mem::take(&mut r.gpus) {
                    g.rank = rank;
                    gpus.push(g);
                }
                ranks.push(RankSnap {
                    rank,
                    host: std::mem::take(&mut r.host),
                    hw: r.hw.clone(),
                });
            }
            None => ranks.push(RankSnap {
                rank,
                host: String::new(),
                hw: HwStatus {
                    sampling: false,
                    reason: Some("no reading yet".into()),
                },
            }),
        }
    }
    ranks
}
