//! The blob a session entry carries: one resumable position's recurrent state and the KV blocks
//! it owns, packed and read back fail-closed.
//!
//! [`super::session`] owns the file; this owns the payload inside it. The engine side packs what
//! [`crate::model::core::StatePool`] and [`crate::model::core::KvPool`] yield for one saved
//! position — per recurrent tensor the slot's bytes, per owned KV block the K/V/indexer rows —
//! and this module turns that into bytes and back, checking every length against the caller's
//! limits before a single buffer is allocated, the same discipline as the file around it. The
//! field order is fixed and named by position (states, then layers in `il` order with the fixed
//! k/v/idx/pkey tuple), so a restore never needs a schema: the sizes in the stream *are* the
//! schema, and a mismatch against the running engine's geometry is caught by the identity
//! fingerprints outside, not re-derived here.

use std::io;

const MAGIC: &[u8; 8] = b"LEGBLOB!";
const VERSION: u32 = 1;

/// One recurrent tensor's bytes for one saved slot, named as the pool names it
/// (`conv_state-<il>`, `ssm_state-<il>`, `tokens`, ...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatePart {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// One owned KV block's rows for one layer, in the fixed k / v / indexer-key / pool-key order
/// (an absent part is an empty `Vec`, never a missing field).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerBytes {
    pub il: usize,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub idx: Vec<u8>,
    pub pkey: Vec<u8>,
}

/// One owned KV block and its per-layer rows. The block id is carried because the snapshot
/// spans several blocks and a restore has to put each layer's bytes back where they were.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockLayer {
    pub block: u32,
    pub parts: Vec<LayerBytes>,
}

/// One resumable position: the token prefix it summarizes, the state and block bytes, and the
/// cell count of the partly filled block after its full blocks (0: none).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub prefix: Vec<u32>,
    pub states: Vec<StatePart>,
    pub layers: Vec<BlockLayer>,
    pub tail_cells: u32,
}

/// What an [`unpack`] may allocate; every check runs before the matching buffer exists.
#[derive(Debug, Clone, Copy)]
pub struct SnapshotLimits {
    pub max_states: u32,
    pub max_state_bytes: u64,
    pub max_layers: u32,
    pub max_layer_bytes: u64,
    pub max_total_bytes: u64,
}

impl Default for SnapshotLimits {
    fn default() -> Self {
        Self {
            max_states: 64,
            max_state_bytes: 512 << 20,
            max_layers: 128,
            max_layer_bytes: 256 << 20,
            max_total_bytes: 4 << 30,
        }
    }
}

/// Pack a snapshot: little-endian, the fixed order named in the module docs.
pub fn pack(s: &Snapshot) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(s.prefix.len() as u32).to_le_bytes());
    for &t in &s.prefix {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(&(s.states.len() as u32).to_le_bytes());
    for st in &s.states {
        out.extend_from_slice(&(st.name.len() as u32).to_le_bytes());
        out.extend_from_slice(st.name.as_bytes());
        out.extend_from_slice(&(st.bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&st.bytes);
    }
    out.extend_from_slice(&(s.layers.len() as u32).to_le_bytes());
    for bl in &s.layers {
        out.extend_from_slice(&bl.block.to_le_bytes());
        out.extend_from_slice(&(bl.parts.len() as u32).to_le_bytes());
        for l in &bl.parts {
            out.extend_from_slice(&(l.il as u32).to_le_bytes());
            // The four lengths first, then the four payloads: `unpack` reads the size table as a
            // table, so a length has to be visible before any byte of it is consumed.
            for part in [&l.k, &l.v, &l.idx, &l.pkey] {
                out.extend_from_slice(&(part.len() as u64).to_le_bytes());
            }
        }
        for l in &bl.parts {
            for part in [&l.k, &l.v, &l.idx, &l.pkey] {
                out.extend_from_slice(part);
            }
        }
    }
    out.extend_from_slice(&s.tail_cells.to_le_bytes());
    out
}

/// Unpack a blob, fail-closed against `limits`: magic, version, and every length checked before
/// its buffer is allocated.
pub fn unpack(bytes: &[u8], limits: SnapshotLimits) -> io::Result<Snapshot> {
    let mut r = Cursor::new(bytes);
    if r.take(8)? != MAGIC {
        return Err(bad("not a snapshot blob"));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(bad(format!(
            "snapshot version {version}, expected {VERSION}"
        )));
    }
    let n_prefix = r.u32()?;
    let mut prefix = vec![0u32; n_prefix as usize];
    for t in &mut prefix {
        *t = r.u32()?;
    }
    let mut used: u64 = 8 + 4 + u64::from(n_prefix) * 4;
    let n_states = r.u32()?;
    if n_states > limits.max_states {
        return Err(bad(format!(
            "{n_states} state tensors, limit {}",
            limits.max_states
        )));
    }
    let mut states = Vec::with_capacity(n_states as usize);
    for _ in 0..n_states {
        let name_len = r.u32()?;
        if u64::from(name_len) > limits.max_state_bytes
            || used + u64::from(name_len) > limits.max_total_bytes
        {
            return Err(bad("state name past the byte limits"));
        }
        let name = String::from_utf8(r.take(name_len as usize)?.to_vec())
            .map_err(|_| bad("state name is not utf-8"))?;
        used += u64::from(name_len);
        let len = r.u64()?;
        if len > limits.max_state_bytes || used + len > limits.max_total_bytes {
            return Err(bad(format!("state of {len} bytes past the limits")));
        }
        let b = r.take(len as usize)?;
        used += len;
        states.push(StatePart {
            name,
            bytes: b.to_vec(),
        });
    }
    let n_blocks = r.u32()?;
    if n_blocks > limits.max_layers {
        return Err(bad(format!(
            "{n_blocks} block groups, limit {}",
            limits.max_layers
        )));
    }
    let mut layers = Vec::with_capacity(n_blocks as usize);
    let mut parts_total: u32 = 0;
    for _ in 0..n_blocks {
        let block = r.u32()?;
        let n_parts = r.u32()?;
        parts_total = parts_total.saturating_add(n_parts);
        if parts_total > limits.max_layers {
            return Err(bad(format!(
                "{parts_total} layers, limit {}",
                limits.max_layers
            )));
        }
        // The size table first: every length of the group is checked before a payload byte of
        // it is consumed.
        let mut sizes = Vec::with_capacity(n_parts as usize);
        for _ in 0..n_parts {
            let il = r.u32()? as usize;
            let mut part = [0u64; 4];
            for p in &mut part {
                *p = r.u64()?;
            }
            for (i, len) in part.iter().enumerate() {
                if *len > limits.max_layer_bytes || used + *len > limits.max_total_bytes {
                    return Err(bad(format!(
                        "layer {il} part {i} of {len} bytes past the limits"
                    )));
                }
                used += *len;
            }
            sizes.push((il, part));
        }
        let mut parts = Vec::with_capacity(n_parts as usize);
        for (n, (_, part)) in sizes.iter().enumerate() {
            let mut got = Vec::with_capacity(4);
            for len in part {
                got.push(r.take(*len as usize)?.to_vec());
            }
            parts.push(LayerBytes {
                il: sizes[n].0,
                k: got[0].clone(),
                v: got[1].clone(),
                idx: got[2].clone(),
                pkey: got[3].clone(),
            });
        }
        layers.push(BlockLayer { block, parts });
    }

    let tail_cells = r.u32()?;
    if r.rest() != 0 {
        return Err(bad(format!("{} trailing bytes", r.rest())));
    }
    Ok(Snapshot {
        prefix,
        states,
        layers,
        tail_cells,
    })
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// A byte cursor that checks every read against what is left.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn rest(&self) -> usize {
        self.bytes.len() - self.at
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if n > self.rest() {
            return Err(bad(format!(
                "truncated: wanted {n} bytes, {} left",
                self.rest()
            )));
        }
        let out = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> Snapshot {
        Snapshot {
            prefix: vec![7, 8, 9, 10],
            states: vec![
                StatePart {
                    name: "conv_state-0".into(),
                    bytes: vec![1; 64],
                },
                StatePart {
                    name: "tokens".into(),
                    bytes: vec![0; 8],
                },
            ],
            layers: vec![BlockLayer {
                block: 77,
                parts: vec![LayerBytes {
                    il: 3,
                    k: vec![2; 128],
                    v: vec![3; 128],
                    idx: vec![],
                    pkey: vec![4; 16],
                }],
            }],
            tail_cells: 17,
        }
    }

    #[test]
    fn round_trip_keeps_every_part() {
        let s = snapshot();
        let got = unpack(&pack(&s), SnapshotLimits::default()).unwrap();
        assert_eq!(got, s);
    }

    #[test]
    fn an_empty_snapshot_round_trips() {
        let s = Snapshot {
            prefix: vec![],
            states: vec![],
            layers: vec![],
            tail_cells: 0,
        };
        assert_eq!(unpack(&pack(&s), SnapshotLimits::default()).unwrap(), s);
    }

    #[test]
    fn every_truncation_is_refused() {
        let packed = pack(&snapshot());
        for cut in [0usize, 1, 7, 8, 20, 40, 60, 100, 200, packed.len() - 1] {
            assert!(
                unpack(&packed[..cut], SnapshotLimits::default()).is_err(),
                "cut at {cut} accepted"
            );
        }
        assert!(unpack(&packed, SnapshotLimits::default()).is_ok());
    }

    #[test]
    fn limits_refuse_before_allocating() {
        let packed = pack(&snapshot());
        let tight = SnapshotLimits {
            max_states: 1,
            ..SnapshotLimits::default()
        };
        assert!(
            unpack(&packed, tight)
                .unwrap_err()
                .to_string()
                .contains("state tensors")
        );
        let tight = SnapshotLimits {
            max_state_bytes: 16,
            ..SnapshotLimits::default()
        };
        assert!(
            unpack(&packed, tight)
                .unwrap_err()
                .to_string()
                .contains("past the limits")
        );
        let tight = SnapshotLimits {
            max_layers: 0,
            ..SnapshotLimits::default()
        };
        assert!(
            unpack(&packed, tight)
                .unwrap_err()
                .to_string()
                .contains("block groups")
        );
        // one block group with two layers under a one-layer budget: the part cap is the one
        // that bites (the group count passed its own check)
        let mut two = snapshot();
        two.layers[0].parts.push(LayerBytes {
            il: 4,
            k: vec![],
            v: vec![],
            idx: vec![],
            pkey: vec![],
        });
        let packed2 = pack(&two);
        let tight = SnapshotLimits {
            max_layers: 1,
            ..SnapshotLimits::default()
        };
        assert!(
            unpack(&packed2, tight)
                .unwrap_err()
                .to_string()
                .contains("2 layers")
        );

        let tight = SnapshotLimits {
            max_total_bytes: 200,
            ..SnapshotLimits::default()
        };
        assert!(
            unpack(&packed, tight)
                .unwrap_err()
                .to_string()
                .contains("past the limits")
        );
    }

    #[test]
    fn foreign_magic_and_version_are_refused() {
        let mut packed = pack(&snapshot());
        packed[0] = b'X';
        assert!(unpack(&packed, SnapshotLimits::default()).is_err());
        let mut packed = pack(&snapshot());
        packed[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(
            unpack(&packed, SnapshotLimits::default())
                .unwrap_err()
                .to_string()
                .contains("version 2")
        );
    }

    #[test]
    fn a_non_utf8_name_is_refused() {
        let s = Snapshot {
            prefix: vec![],
            states: vec![StatePart {
                name: String::from_utf8_lossy(&[0xff, 0xfe]).into_owned(),
                bytes: vec![],
            }],
            layers: vec![],
            tail_cells: 0,
        };
        // pack writes the raw bytes of whatever the String holds; a lone 0xff cannot be in a
        // String, so craft the stream by hand
        let mut packed = Vec::new();
        packed.extend_from_slice(MAGIC);
        packed.extend_from_slice(&VERSION.to_le_bytes());
        packed.extend_from_slice(&0u32.to_le_bytes()); // no prefix
        packed.extend_from_slice(&1u32.to_le_bytes()); // one state
        packed.extend_from_slice(&2u32.to_le_bytes()); // name length
        packed.extend_from_slice(&[0xff, 0xfe]);
        packed.extend_from_slice(&0u64.to_le_bytes());
        packed.extend_from_slice(&0u32.to_le_bytes()); // no layers
        packed.extend_from_slice(&0u32.to_le_bytes()); // tail
        let _ = s;
        assert!(
            unpack(&packed, SnapshotLimits::default())
                .unwrap_err()
                .to_string()
                .contains("utf-8")
        );
    }
}
