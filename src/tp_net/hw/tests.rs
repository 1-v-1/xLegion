//! The hardware readings' frames, rank 0's merge, and a reading's way from a rank above 0 to
//! rank 0 over loopback (a fake rank: no NVML here).

use std::io::{Cursor, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use super::*;
use crate::dashboard::snapshot::{GpuSnap, HwStatus};
use crate::tp_net::{ControlListener, KIND_ROWS, Side, dial_hw, dial_rank};

fn gpu(index: u32, name: &str) -> GpuSnap {
    GpuSnap {
        index,
        name: name.into(),
        sm_busy_pct: Some(50.0),
        power_w: Some(60.0),
        unified: true,
        ..Default::default()
    }
}

fn sampling() -> HwStatus {
    HwStatus {
        sampling: true,
        reason: None,
    }
}

fn reading(rank: u32) -> RankHw {
    RankHw {
        rank,
        host: format!("host-{rank}"),
        hw: sampling(),
        gpus: vec![gpu(0, "NVIDIA GB10")],
    }
}

#[test]
fn a_reading_survives_its_frame() {
    let r = reading(1);
    let frame = encode(&r);
    assert_eq!(&frame[..4], &HW_VERSION.to_le_bytes());
    assert_eq!(
        frame.len(),
        8 + u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize
    );
    let mut two = frame.clone();
    two.extend_from_slice(&encode(&reading(2)));
    let mut c = Cursor::new(two);
    assert_eq!(read(&mut c).unwrap(), Some(r));
    assert_eq!(read(&mut c).unwrap().unwrap().rank, 2);
    // A clean end of the stream.
    assert_eq!(read(&mut c).unwrap(), None);
}

#[test]
fn a_frame_of_another_version_or_too_long_is_refused() {
    let mut frame = encode(&reading(1));
    frame[..4].copy_from_slice(&(HW_VERSION + 1).to_le_bytes());
    let e = read(&mut Cursor::new(frame)).unwrap_err();
    assert!(e.to_string().contains("version"), "{e}");
    let mut long = HW_VERSION.to_le_bytes().to_vec();
    long.extend_from_slice(&(MAX_FRAME as u32 + 1).to_le_bytes());
    assert!(read(&mut Cursor::new(long)).is_err());
    // Cut short, and not JSON.
    let frame = encode(&reading(1));
    assert!(read(&mut Cursor::new(frame[..frame.len() - 1].to_vec())).is_err());
    let mut junk = HW_VERSION.to_le_bytes().to_vec();
    junk.extend_from_slice(&3u32.to_le_bytes());
    junk.extend_from_slice(b"{x}");
    assert!(read(&mut Cursor::new(junk)).is_err());
}

#[test]
fn merge_appends_every_ranks_gpus_in_rank_order() {
    let mut gpus = vec![gpu(0, "rank 0's")];
    let mut r2 = reading(2);
    r2.gpus.push(gpu(1, "second"));
    // Out of order, and one that says it is rank 0 (it is not: rank 0's are local).
    let ranks = merge(
        &mut gpus,
        &sampling(),
        "host-0",
        3,
        vec![r2, reading(1), reading(0)],
    );
    let got: Vec<(u32, u32)> = gpus.iter().map(|g| (g.rank, g.index)).collect();
    assert_eq!(got, [(0, 0), (1, 0), (2, 0), (2, 1)]);
    assert_eq!(gpus[0].name, "rank 0's");
    let hosts: Vec<(u32, &str)> = ranks.iter().map(|r| (r.rank, r.host.as_str())).collect();
    assert_eq!(hosts, [(0, "host-0"), (1, "host-1"), (2, "host-2")]);
    assert!(ranks.iter().all(|r| r.hw.sampling));
}

#[test]
fn merge_marks_a_rank_without_a_reading() {
    let mut gpus = vec![gpu(0, "rank 0's")];
    let mut down = reading(1);
    down.hw = HwStatus {
        sampling: false,
        reason: Some("NVML: not found".into()),
    };
    down.gpus.clear();
    let ranks = merge(&mut gpus, &sampling(), "host-0", 3, vec![down]);
    assert_eq!(gpus.len(), 1);
    assert_eq!(ranks.len(), 3);
    assert_eq!(ranks[1].hw.reason.as_deref(), Some("NVML: not found"));
    assert!(!ranks[2].hw.sampling);
    assert_eq!(ranks[2].hw.reason.as_deref(), Some("no reading yet"));
}

/// A fake rank 1 on `listener`: answers a hardware connection and sends `reading` until rank 0
/// hangs up; returns how many it sent.
fn fake_rank(listener: TcpListener, reading: RankHw) -> std::thread::JoinHandle<usize> {
    std::thread::spawn(move || {
        let mut control = ControlListener {
            listener,
            rank: 1,
            n: 2,
            early: None,
        };
        let (side, mut s) = control.accept_side().unwrap();
        assert_eq!(side, Side::Hw);
        let mut sent = 0;
        while s.write_all(&encode(&reading)).is_ok() {
            sent += 1;
            std::thread::sleep(Duration::from_millis(10));
        }
        sent
    })
}

#[test]
fn rank_0_reads_a_ranks_readings_while_wanted() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let rank1 = fake_rank(listener, reading(1));
    let peers = Peers::new(vec!["127.0.0.1:9".into(), addr]);
    assert_eq!(peers.n_ranks(), 2);
    assert!(peers.readings(Instant::now()).is_empty());
    peers.want();
    let t0 = Instant::now();
    let got = loop {
        let r = peers.readings(Instant::now());
        if !r.is_empty() || t0.elapsed() > Duration::from_secs(10) {
            break r;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(got, vec![reading(1)]);
    // A second want while the reader runs dials nothing more (the fake takes one connection).
    peers.want();
    peers.stop();
    // Rank 0 hangs up: the rank's sends fail and it stops.
    assert!(rank1.join().unwrap() >= 1);
    // An old reading is left out.
    assert!(peers.readings(Instant::now() + STALE).is_empty());
}

#[test]
fn a_rank_that_cannot_be_reached_says_why() {
    // A port nothing listens on.
    let free = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = free.local_addr().unwrap().to_string();
    drop(free);
    let peers = Peers::new(vec!["127.0.0.1:9".into(), addr]);
    peers.want();
    let t0 = Instant::now();
    let got = loop {
        let r = peers.readings(Instant::now());
        if !r.is_empty() || t0.elapsed() > Duration::from_secs(10) {
            break r;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(got.len(), 1);
    assert!(!got[0].hw.sampling);
    assert!(got[0].hw.reason.as_deref().unwrap().starts_with("rank 1: "));
    // Not dialed again at once.
    peers.want();
    assert!(!peers.slots()[1].reading);
}

#[test]
fn rows_and_hardware_connections_are_told_apart() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let mut control = ControlListener {
        listener,
        rank: 1,
        n: 2,
        early: None,
    };
    let dialer = {
        let addr = addr.clone();
        std::thread::spawn(move || {
            // A stranger first: refused, and the listener goes on.
            let mut junk = TcpStream::connect(&addr).unwrap();
            let _ = junk.write_all(&[0u8; 20]);
            drop(junk);
            let rows = dial_rank(&addr, KIND_ROWS, 0, 1, 2, Duration::from_secs(5)).unwrap();
            let hw = dial_hw(&addr, 1, 2).unwrap();
            (rows, hw)
        })
    };
    let (a, _sa) = control.accept_side().unwrap();
    let (b, _sb) = control.accept_side().unwrap();
    assert_eq!((a, b), (Side::Rows, Side::Hw));
    let _ = dialer.join().unwrap();
}
