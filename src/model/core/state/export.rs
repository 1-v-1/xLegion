//! Exports of one saved slot's state and one owned KV block's bytes, for the session store
//! (P1 capture): the same bytes [`StatePool::slot_digests`] hashes, kept instead of hashed, and
//! the same cell-to-byte rule [`KvPool::slot_span`] views with, read back block by block.
//!
//! [`KvPool::export_block`] speaks only for pools [`KvPool::exportable`] accepts — no ring
//! layers, no compact granules, no TurboQuant types — because the offsets below are derived for
//! plain K/V pools; a capture over anything else skips the sequence (and says so once) rather
//! than guessing a layout.

use crate::engine::cooling::snapshot::{LayerBytes, StatePart};
use crate::ggml::Tensor;

use super::{KV_BLOCK, KvPool, StatePool};

impl StatePool {
    /// One slot's state tensors as named byte runs (per recurrent layer its conv history and
    /// delta-rule state, then the per-layer embedding's history if the pool has one), plus the
    /// slot's token history as `("tokens", …)` little-endian `u32`s. Reads the slot back from
    /// the device, as [`StatePool::slot_digests`] does: the caller orders it after the work that
    /// writes the slot.
    pub fn export_slot(&self, slot: usize) -> Vec<StatePart> {
        assert!(slot < self.n_slots, "slot {slot} out of range");
        let mut out: Vec<StatePart> = self
            .tensors()
            .map(|t| {
                // Slots in dim 3, each contiguous.
                let per = t.nb()[3];
                StatePart {
                    name: t.name(),
                    bytes: t.bytes_at(slot * per, per).to_vec(),
                }
            })
            .collect();
        let tokens = self.peek_tokens(slot);
        out.push(StatePart {
            name: "tokens".into(),
            bytes: tokens.iter().flat_map(|t| t.to_le_bytes()).collect(),
        });
        out
    }
}

impl KvPool {
    /// Whether [`Self::export_block`] can speak for this pool (see the module docs).
    pub fn exportable(&self) -> bool {
        !self.ring_layers.iter().any(|r| *r)
            && !self.compact.iter().any(|c| *c > 0)
            && !self.types.has_tq()
    }

    /// One physical block's K / V / indexer-key / pool-key rows, per non-ring layer, in the fixed
    /// order [`LayerBytes`] packs. Cells are `b * KV_BLOCK .. (b + 1) * KV_BLOCK`, and a cell's
    /// bytes sit at `cell * tensor.nb()[1]` — the rule [`Self::slot_span`] views with, read back
    /// instead of viewed.
    pub fn export_block(&self, b: u32) -> Vec<LayerBytes> {
        assert!(
            self.exportable(),
            "export_block over a pool exportable() refuses"
        );
        let first = (b as usize) * KV_BLOCK;
        let mut out = Vec::new();
        for (il, d) in self.dims.iter().enumerate() {
            let Some(_) = d.filter(|_| !self.ring_layers[il]) else {
                continue;
            };
            let (k, v) = self.pools(il);
            let k = block_rows(&k, first);
            let v = if self.k_only[il] {
                Vec::new()
            } else {
                block_rows(&v, first)
            };
            let idx = self
                .ctx
                .tensor(&format!("cache_idx-{il}"))
                .map_or(Vec::new(), |t| block_rows(&t, first));
            let pkey = self
                .ctx
                .tensor(&format!("cache_pkey-{il}"))
                .map_or(Vec::new(), |t| block_rows(&t, first));
            out.push(LayerBytes {
                il,
                k,
                v,
                idx,
                pkey,
            });
        }
        out
    }
}

/// The bytes of cells `first .. first + KV_BLOCK` of `t`, one cell's stride at a time folded
/// into a single run: cells of one tensor are contiguous, so a block is one span.
fn block_rows(t: &Tensor<'_>, first: usize) -> Vec<u8> {
    let per = t.nb()[1];
    t.bytes_at(first * per, KV_BLOCK * per).to_vec()
}

impl StatePool {
    /// The inverse of [`Self::export_slot`]: write a saved slot's state and token history back
    /// (P1 restore). Parts the pool does not own (another pipeline stage's layers) are ignored,
    /// so every stage can be offered the whole list.
    pub fn import_slot(&self, slot: usize, parts: &[StatePart]) {
        assert!(slot < self.n_slots, "slot {slot} out of range");
        for t in self.tensors() {
            let Some(part) = parts.iter().find(|p| p.name == t.name()) else {
                continue;
            };
            let per = t.nb()[3];
            t.set_bytes_at(slot * per, &part.bytes);
        }
        if let Some(tok) = parts.iter().find(|p| p.name == "tokens") {
            let history: Vec<u32> = tok
                .bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            self.set_tokens(slot, &[], &history);
        }
    }
}

impl KvPool {
    /// Whether layer `il` belongs to this pool (a pipeline stage's slice of the layers).
    pub fn owns(&self, il: usize) -> bool {
        self.dims.get(il).is_some_and(|d| d.is_some())
    }

    /// The inverse of [`Self::export_block`]: write one block's rows back (P1 restore), at the
    /// same cell-to-byte offsets [`Self::export_block`] read.
    pub fn import_block(&self, b: u32, parts: &LayerBytes) {
        assert!(
            self.owns(parts.il),
            "layer {} is not in this pool",
            parts.il
        );
        let first = (b as usize) * KV_BLOCK;
        let (k, v) = self.pools(parts.il);
        if !parts.k.is_empty() {
            k.set_bytes_at(first * k.nb()[1], &parts.k);
        }
        if !parts.v.is_empty() && !self.k_only[parts.il] {
            v.set_bytes_at(first * v.nb()[1], &parts.v);
        }
        if !parts.idx.is_empty()
            && let Some(t) = self.ctx.tensor(&format!("cache_idx-{}", parts.il))
        {
            t.set_bytes_at(first * t.nb()[1], &parts.idx);
        }
        if !parts.pkey.is_empty()
            && let Some(t) = self.ctx.tensor(&format!("cache_pkey-{}", parts.il))
        {
            t.set_bytes_at(first * t.nb()[1], &parts.pkey);
        }
    }
}
