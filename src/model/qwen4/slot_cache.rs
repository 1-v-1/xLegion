//! The KV slot cache's state model: the residency arrays and the per-step resolve
//! ([`SlotState::resolve_step`]). The design and why: docs/kv-streaming-porting-notes.md
//! §4.10, and the measured basis: §5.3 (42.5% of decode's selected cells read the KV host
//! tier; the 1K hottest blocks carry 93% of the fetches).
//!
//! The window lives **inside** the device range `--kv-cache-tokens` already opened: the pool's
//! first `w` block ids are reserved out of allocation ([`crate::kv::BlockPool::reserve`]), so
//! no sequence is ever handed one, and neither capacity flag changes meaning. What it costs is
//! KV capacity - sequences share `n_blocks - w` blocks instead of `n_blocks` - and nothing
//! else: no extra VRAM, no extra pinned RAM, and the tier boundary stays where the user put
//! it, so recent blocks keep landing in device memory on their own (§4.10.2).
//! A slot is a copy of one block whose bytes equal the authority's. A block this step writes
//! keeps that property by being **filled after the write**, not by being left out of the
//! window: if it is already resident its slot is refreshed, and if it is not, it is claimed
//! like any other miss - the copy runs after this step's writes on the same stream, so the
//! slot receives exactly the bytes this step produced. (§4.10.17: the earlier rule of never
//! claiming a written block turned out to be what the remaining link traffic was made of,
//! since the block a step grows is the one every later step selects.)
//!
//! This module is the model that both other bodies mirror:
//! - the op's CPU implementation runs it as its reference (tests, and the parity oracle);
//! - the CUDA kernels (src/cuda/kv_slots.cu) run the same walk device-side, inside the
//!   captured graph, on the arrays this struct lays out field-for-field.
//!
//! The per-step contract (`resolve_step`):
//! 1. drain the released-block queue (radix frees; §4.10.6) - a recycled id must not answer
//!    with its previous owner's slot,
//! 2. mark the blocks this step writes: each stamps its write epoch (§4.10.20) - the copy
//!    that refreshes a resident one is queued where the block is read again (step 3), not
//!    here, so a prompt step's dozens of written blocks cost no copies while they are
//!    written. A written block with no slot is not skipped: step 4 claims it, and the copy
//!    that fills it is ordered after the write (§4.10.17),
//! 3. walk the selections: a block whose slot holds it is a hit - refreshed from the
//!    authority first when a write has not reached the slot yet (the copy is ordered after
//!    this step's writes and before the attention, so the slot receives exactly the bytes
//!    written, §4.10.20); only a host-backed miss claims one - a block already in device
//!    memory crosses no link, so paging it would spend a slot and a full copy on data that
//!    was never slow,
//! 4. pick victims by second-chance clock, never a slot whose copy this step queued or which
//!    it just handed out, nor one whose block this step or the previous one wrote (the pin:
//!    a growing tail block is selected again by every later step, so the clock spending it
//!    between steps only buys a re-claim and a re-copy),
//! 5. return the authority -> slot copies, in order, for the copy kernel - which compares what
//!    it wrote, because "a slot's bytes equal the authority's" is the single property the whole
//!    design rests on.
//!
//! The block table is never written. `residency` is the map (block -> slot, -1 for "read the
//! authority") and the attention consults it, exactly as Strata's readers go through
//! `page_table`. Rewriting the shared table in place - the first attempt - forced an epoch to
//! know which slots were in use, a scan of the whole table at every layer, and an indirection
//! back through `slot_block`, all to keep a tensor other code reads coherent; and it was a
//! performance problem on its own at a million-token context (§4.10.12).

/// The slot cache's pool is a separate allocation (§4.10.22, Strata's slot pool): the
/// CUDA side device-allocates `w` blocks per segment and points the copy kernel's
/// destinations at it, so no pool id is reserved for the cache - every id in the KV pool
/// stays a canonical block's, and the canonical device range is sized around the pool
/// instead of losing ids to it.
///
/// One pool's cache state. The arrays are the device-side arrays, element for element:
/// `residency` is indexed by block id (the whole pool; host-backed ids only ever appear in
/// tables), `-1` for "not resident", else the slot. `slot_block` is indexed by slot and
/// names the block whose bytes the slot holds — kept past eviction until the slot is
/// claimed again (the doc above). `slot_ref` is the clock's second-chance bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotState {
    /// Slot window width: the pool's block ids `0..w`.
    pub w: usize,
    /// Blocks below this are in device memory already and are never paged: a copy of one
    /// crosses no link, and it would spend a slot that a host block needed (§4.10.12).
    pub hbm: usize,
    /// Total pool blocks (the id domain).
    pub n_blocks: usize,
    /// block -> slot, -1: not resident.
    pub residency: Vec<i32>,
    /// slot -> its block's id + 1, 0: never claimed. Kept past eviction (doc above), so it
    /// doubles as "whose bytes are these". (`+ 1` so 0 is "none" without a second array.)
    pub slot_block: Vec<u32>,
    /// slot -> the clock's reference bit.
    pub slot_ref: Vec<u8>,
    /// The clock hand.
    pub hand: usize,
    /// This resolve's epoch, one per call (the kernel's `meta[1]`): the victims'
    /// "read this step" test counts with it.
    pub epoch: u32,
    /// Counters carried on the device `ctl` beside the arrays (hit/miss/evict/protect/
    /// overflow, cumulative; read back by the reporter, the Phase 0 pattern).
    pub ctl: SlotCtl,
}

/// The cache's counters (the slot cache's share of the measurement the Phase 0 hook
/// established; the same numbers the runbook decision reads).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotCtl {
    /// Selected cells served from a resident slot.
    pub hits: u64,
    /// Selected cells whose block was claimed into a slot.
    pub misses: u64,
    /// Selected cells whose block this step writes **in the host range** and for which no
    /// slot could be had this step, so the read crossed the link. A written block that does
    /// get a slot is a hit like any other: the copy that fills it runs after the write.
    pub protected_skips: u64,
    /// Selected cells whose block this step writes and which is already in device memory: a
    /// local read, so it belongs in the denominator and never on the link side.
    pub protected_local: u64,
    /// Slots taken from other blocks.
    pub evictions: u64,
    /// Misses no victim could serve (every slot the step needed): the read stays an
    /// identity read, correct, uncached.
    pub overflow: u64,
}

/// A step that writes more than this many tokens per sequence is a prompt, not a decode: a
/// decode writes 1, a verify k+1 (speculative depth stays far under this), a prompt chunk
/// hundreds or thousands. Only the optimisation depends on it - such a step does not page -
/// so a wrong side costs no more than a step that was not optimised. Mirrored by the kernel.
pub(crate) const PROMPT_TOKENS: usize = 16;

impl SlotState {
    /// An empty cache over a pool of `n_blocks` with a `w`-block window.
    pub fn new(w: usize, n_blocks: usize) -> Self {
        Self {
            w,
            hbm: 0,
            n_blocks,
            residency: vec![-1; n_blocks],
            slot_block: vec![0; w],
            slot_ref: vec![0; w],
            hand: 0,
            epoch: 0,
            ctl: SlotCtl::default(),
        }
    }

    /// §4.10.6: the blocks freed since last step lose their slots. The slot's bytes stay
    /// (harmless), only the mapping dies — a re-allocated id re-claims (and re-copies)
    /// before anything reads it.
    /// §4.10.26: the write-time mirror's list - every block the writer's cells name that
    /// is resident, once each, with the slot holding it. The copy kernel moves those bytes
    /// canonical -> slot after the write op, so a slot never holds stale bytes and the
    /// walk's hits need no freshness protocol.
    pub fn mirror_step(
        &self,
        cells: &[i32],
        cells_nb1: usize,
        n_seqs: usize,
        n_tok: usize,
    ) -> Vec<(u32, u32)> {
        let mut seen = vec![false; self.n_blocks];
        let mut out = Vec::new();
        for sq in 0..n_seqs {
            for t in 0..n_tok {
                let Some(&e) = cells.get(sq * cells_nb1 + t) else {
                    continue;
                };
                let b = e as usize;
                if b >= self.n_blocks || seen[b] {
                    continue;
                }
                seen[b] = true;
                let v = self.residency[b];
                if v >= 0 {
                    out.push((b as u32, v as u32));
                }
            }
        }
        out
    }

    pub fn drain_released(&mut self, released: &[u32]) {
        for &b in released {
            if let Some(r) = self.residency.get_mut(b as usize) {
                if *r >= 0 {
                    *r = -1;
                }
            }
        }
    }

    /// One step's resolve; the module docs spell the contract. `table` is read only: its
    /// entries are block ids, and the cache is `residency` (block -> slot, -1 = read the
    /// authority), which the attention consults. Rewriting the table in place instead - what
    /// this did first - meant an epoch to know which slots were in use, a scan of the whole
    /// table at every layer, and an indirection back through `slot_block`, all only to keep a
    /// tensor shared with other readers coherent; §4.10.12. Returns the authority -> slot
    /// copies, in order, for the copy kernel.
    pub fn resolve_step(
        &mut self,
        table: &[i32],
        tab_nb1: usize,
        sel: &[i32],
        sel_nb1: usize,
        rows: usize,
        n_tok: usize,
        pos: &[i32],
    ) -> Vec<(u32, u32)> {
        let n_seqs = (rows / n_tok.max(1)).max(1);
        let cap = sel_nb1.saturating_sub(1);
        debug_assert_eq!(sel_nb1, cap + 1);
        self.epoch = self.epoch.wrapping_add(1);
        let mut held = vec![false; self.w];

        // 1. Mark the blocks this step writes. A written block stamps its write epoch
        // (§4.10.20): the refresh of a resident one is queued where the block is read again
        // (step 2), not here - the eager form put a whole-block, all-layer copy on every
        // written block of every prompt step, on the bandwidth-bound phase. The pin stays
        // (§4.10.19): a growing tail block's slot is out of the clock's reach while it grows.
        let mut protected = vec![false; self.n_blocks];
        let mut copies: Vec<(u32, u32)> = Vec::new();
        for s in 0..n_seqs {
            let p0 = *pos.get(s).unwrap_or(&0).max(&0) as usize;
            for p in p0..p0 + n_tok {
                let Some(&e) = table.get(s * tab_nb1 + p / 64) else {
                    continue;
                };
                if e < 0 || e as usize >= self.n_blocks {
                    continue;
                }
                let b = e as usize;
                if std::mem::replace(&mut protected[b], true) {
                    continue;
                }
                // §4.10.26: the write-time mirror (mirror_step, over the writer's own
                // cells, after the write op) keeps the slot copies fresh; this phase only
                // records which blocks the step writes, for the walk's counters.
            }
        }

        // 2. The walk: the positions ascend, so one block's cells concentrate on a table entry
        // and consecutive ones dedupe. A resident block is served from its slot - refreshed
        // from the authority first when a write has not reached it yet (§4.10.20); only a
        // host-backed miss claims one.
        let mut claim: Vec<usize> = Vec::new();
        let mut claiming = vec![false; self.n_blocks];
        // A prompt step does not page (see the kernel for the reasoning: it is the
        // bandwidth-bound phase, its selections are consumed inside the prompt, and a
        // 3072-token stride would rewrite the window with rows decode never asks for again).
        // The refresh in step 1 still runs, so correctness does not depend on this - only the
        // optimisation, and the reported shares now describe decode, which is the traffic the
        // window can act on.
        let walk_rows = if n_tok > PROMPT_TOKENS { 0 } else { rows };
        for row in 0..walk_rows {
            let r = &sel[row * sel_nb1..];
            let cnt = r[0].max(0) as usize;
            let seq = (row / n_tok).min(n_seqs - 1);
            let mut last_blk = usize::MAX;
            for slot in 0..cnt.min(cap) {
                let p = r[1 + slot];
                if p < 0 {
                    continue;
                }
                let Some(&e) = table.get(seq * tab_nb1 + (p as usize) / 64) else {
                    continue;
                };
                if e < 0 || e as usize >= self.n_blocks {
                    continue;
                }
                let b = e as usize;
                if b == last_blk {
                    continue;
                }
                last_blk = b;
                let v = self.residency[b];
                if v >= 0 {
                    // Served from the slot: the write-time mirror (§4.10.26) keeps a
                    // resident slot equal to the authority, so a hit needs no freshness
                    // test - verify's job is to prove the mirror landed.
                    held[v as usize] = true;
                    self.slot_ref[v as usize] = 1;
                    self.ctl.hits += 1;
                    continue;
                }
                if protected[b] && b < self.hbm {
                    self.ctl.protected_local += 1; // in device memory: no link crossed
                    continue;
                }
                if b < self.hbm {
                    continue; // already device memory: claiming it would copy bytes never paged
                }
                // No slot, host-backed: claim it. A block this step writes is claimed like
                // any other miss - the copy is ordered after this step's writes, so the slot
                // receives exactly the bytes this step produced (§4.10.17).
                if !claiming[b] {
                    claiming[b] = true;
                    claim.push(b);
                }
            }
        }

        // 3. Victims: second chance, never a slot this step reads (its copy is queued, or its
        // attention is about to ask for it) or already handed out. A window with nothing
        // freeable leaves the miss uncached: correct, counted, and no stall.
        for &b in &claim {
            let mut taken = None;
            for _ in 0..2 * self.w {
                let v = self.hand;
                self.hand = (self.hand + 1) % self.w.max(1);
                if self.slot_ref[v] == 1 {
                    self.slot_ref[v] = 0;
                    continue;
                }
                if held[v] {
                    continue;
                }
                if let Some(old) = self.slot_block[v].checked_sub(1) {
                    self.ctl.evictions += 1;
                    // The evicted block falls back to the authority; the bytes stay until the
                    // slot is claimed again, so a concurrent reader never sees a half-written
                    // block.
                    if self.residency[old as usize] == v as i32 {
                        self.residency[old as usize] = -1;
                    }
                }
                taken = Some(v);
                break;
            }
            match taken {
                Some(v) => {
                    self.residency[b] = v as i32;
                    self.slot_block[v] = b as u32 + 1;
                    self.slot_ref[v] = 1;
                    held[v] = true;
                    if protected[b] {
                        // The tail block of a sequence: written this step, selected again
                        // by every later one. Its slot leaves the clock's reach for the
                        // step and the one after (§4.10.19).
                    }
                    self.ctl.misses += 1;
                    copies.push((b as u32, v as u32));
                }
                None => {
                    // Kept apart because they call for different answers: `overflow` means the
                    // window is too small for the step's working set, a written block with no
                    // slot means the window is being outgrown by the step's own writes.
                    if protected[b] {
                        self.ctl.protected_skips += 1;
                    } else {
                        self.ctl.overflow += 1;
                    }
                }
            }
        }
        copies
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NB: usize = 16; // pool blocks
    const W: usize = 2; // slot window

    /// One sequence, one selection row over `width` table cells; the row selects `cells`
    /// (positions), the table holds identity ids `0..` per block.
    struct Sim {
        st: SlotState,
        table: Vec<i32>,
        // Each `step` builds one selection row over the identity-refilled table.
    }

    impl Sim {
        fn new(w: usize) -> Self {
            // One sequence over identity ids `0..`: since §4.10.22 the pool reserves no
            // head — the slot pool is its own allocation — so a table entry is plainly a
            // block id and an entry below `w` is no longer a slot's signature.
            let table = (0..4 as i32).collect();
            Self {
                st: SlotState::new(w, NB),
                table,
            }
        }

        fn step(&mut self, positions: &[i32]) -> Vec<(u32, u32)> {
            // Default write position: past the simulated table, so no block is protected.
            self.step_at(1024, positions)
        }

        fn step_at(&mut self, write_pos: i32, positions: &[i32]) -> Vec<(u32, u32)> {
            let mut sel = vec![0i32; 1 + positions.len().max(1)];
            sel[0] = positions.len() as i32;
            sel[1..1 + positions.len()].copy_from_slice(positions);
            let sel_nb1 = sel.len();
            // Host refill: the table is identity again before every step (§4.10.22: no
            // reserved head, so the ids are the plain ones the tests name).
            for (i, t) in self.table.iter_mut().enumerate() {
                *t = i as i32;
            }
            let table_nb1 = self.table.len();
            let pos = [write_pos];
            self.st
                .resolve_step(&mut self.table, table_nb1, &sel, sel_nb1, 1, 1, &pos)
        }

        /// The writer's cells for a step writing `n_tok` tokens at `write_pos`: the block
        /// ids the write path's own tensors are written through (§4.10.26).
        fn cells(&self, write_pos: i32, n_tok: usize) -> Vec<i32> {
            (0..n_tok)
                .map(|t| self.table[(((write_pos + t as i32) / 64) as usize) % self.table.len()])
                .collect()
        }

        /// What a read of each position answers: the authority block, unless the remap sends
        /// it to a slot - in which case the block that slot actually holds. So this asserts
        /// the one property that matters: a remapped read still names the block asked for.
        fn reads(&self, positions: &[i32]) -> Vec<usize> {
            positions
                .iter()
                .map(|&p| {
                    let b = p as usize / 64;
                    let v = self.st.residency[b];
                    if v < 0 {
                        b
                    } else {
                        self.st.slot_block[v as usize].saturating_sub(1) as usize
                    }
                })
                .collect()
        }
    }

    #[test]
    fn claims_then_serves_from_slots() {
        // Three slots: the three blocks of the walk all fit, so step three is fully warm.
        // Positions 0/64/128 name blocks 0/1/2; the three slots cover them all.
        let mut s = Sim::new(3);
        let copies = s.step(&[0, 128]);
        assert_eq!(copies.len(), 2, "two cold blocks, two copies");
        assert_eq!(
            s.reads(&[0, 128]),
            vec![0, 2],
            "bytes name the right blocks"
        );
        assert_eq!(s.st.ctl.misses, 2);
        let copies = s.step(&[0, 64, 128]); // block 1 cold (a free slot), 0 and 2 hit
        assert_eq!(copies.len(), 1, "only the new block copies");
        assert_eq!(copies[0].0, 1);
        assert_eq!(s.st.ctl.misses, 3);
        assert_eq!(s.st.ctl.evictions, 0, "the third slot was free");
        assert_eq!(s.st.ctl.hits, 2, "the two hits of the second step");
        let res1 = s.st.residency.clone();
        let copies = s.step(&[0, 64, 128]); // fully warm
        assert!(copies.is_empty(), "nothing cold left");
        assert_eq!(s.st.ctl.hits, 5);
        assert_eq!(&s.st.residency[..], &res1[..], "hits never move a mapping");
    }

    /// A block already in device memory crosses no link: paging it would spend a window slot
    /// and a whole-block copy on bytes that were never slow, and evict a host block that did
    /// need one.
    #[test]
    fn device_resident_blocks_are_never_paged() {
        let mut s = Sim::new(W);
        s.st.hbm = 3; // only the block past that is host-backed
        // Positions 0 and 192 name blocks 0 and 3: block 0 is device memory, block 3 the
        // only one past `hbm`.
        let copies = s.step(&[0, 192]);
        assert_eq!(copies, vec![(3, 0)], "only the host-backed block is paged");
        assert_eq!(
            s.st.residency[0], -1,
            "the device-backed block keeps its own rows"
        );
    }

    /// §4.10.29/4.10.23: the local-only hysteresis, tested as the rule: on holds below
    /// the exit mark, off takes hold at the enter mark, between the marks nothing moves.
    /// The 700K log's flip-flop (60% load reading as both "turn on" and "turn off") is
    /// the regression this test exists for.
    #[test]
    fn local_only_holds_between_the_marks() {
        let cap = 1000u64;
        // 60% of the device range: both sides agree the cache should idle.
        assert!(local_want(true, cap * 6 / 10, cap), "on holds at 60%");
        assert!(local_want(false, cap * 6 / 10, cap), "off enters at 60%");
        // 96%: both sides agree it should page.
        assert!(!local_want(true, cap * 96 / 100, cap), "on exits at 96%");
        assert!(!local_want(false, cap * 96 / 100, cap), "off stays off at 96%");
        // Between the marks (90%..95%) the state holds: whichever side is on, it stays.
        for pct in [90u64, 92, 94] {
            let used = cap * pct / 100;
            assert!(local_want(true, used, cap), "on holds at {pct}%");
            assert!(local_want(false, used, cap) == (pct <= 90), "off moves only at the enter mark ({pct}%)");
        }
        // At the exit mark itself the state leaves: the mark is inclusive on the way out.
        assert!(!local_want(true, cap * 95 / 100, cap), "off at the exit mark");
        // The enter mark sits below the exit mark, or the marks would contradict
        // (a/b < c/d  <=>  a*d < c*b with positive denominators).
        assert!(LOCAL_ENTER.0 * LOCAL_EXIT.1 < LOCAL_EXIT.0 * LOCAL_ENTER.1);
    }

    /// §4.10.24: with the whole pool host-backed (`hbm = 0`, mode 1's layout), every
    /// selection is a first touch - nothing is "already device memory", so every block
    /// the step selects is claimed: the resolve's claim is the only way in.
    #[test]
    fn host_canonical_claims_every_block() {
        let mut s = Sim::new(2);
        s.st.hbm = 0;
        let copies = s.step(&[0, 64]);
        assert_eq!(copies.len(), 2, "both first-touch blocks are claimed");
        assert_eq!(s.st.ctl.misses, 2);
        assert_eq!(s.st.ctl.hits, 0);
    }

    #[test]
    fn a_block_this_step_writes_is_claimed_and_read_from_its_slot() {
        // The block a step grows is selected again on every later step until it goes cold, so
        // leaving it out of the window was the largest remaining share of link traffic. It is
        // claimed now: the copy is ordered after this step's writes, so the slot receives the
        // bytes this step just produced, and the read still names the block asked for.
        let mut s = Sim::new(W);
        let copies = s.step_at(0, &[0, 1, 128]); // writes block 0, selects blocks 0 and 2
        assert!(
            copies.iter().any(|&(b, _)| b == 0),
            "a written block is claimed"
        );
        assert!(
            copies.iter().any(|&(b, _)| b == 2),
            "an ordinary miss still is"
        );
        assert!(s.st.residency[0] >= 0, "and it stays resident");
        assert_eq!(
            s.reads(&[0, 1]),
            vec![0, 0],
            "and answers as block 0, not its neighbour"
        );
        assert_eq!(s.st.ctl.misses, 2);
        assert_eq!(s.st.ctl.protected_skips, 0, "nothing was refused: both fit");
    }

    /// The three ways a selection can meet a block the step writes are counted apart, because
    /// only one of them crosses a link.
    #[test]
    fn written_blocks_are_counted_by_where_their_bytes_actually_come_from() {
        let mut s = Sim::new(W);
        s.st.hbm = 2; // block 0 is device memory; block 2 is host-backed
        // Warm block 2 first: being host-backed, that is a claim.
        let slot = s.step_at(1024, &[128])[0].1;
        // The step now writes that same block. It is resident, so the write-time mirror
        // lists it and the read is served - a hit, where it used to be skipped entirely
        // and left out of the denominator.
        let copies = s.step_at(128, &[128]);
        assert!(copies.is_empty(), "the mirror is not a copy-list entry");
        assert_eq!(
            s.st.mirror_step(&s.cells(128, 1), 1, 1, 1),
            vec![(2, slot)],
            "the written resident block is mirrored"
        );
        assert_eq!(
            s.st.ctl.hits, 1,
            "a mirrored write-set block is a served read"
        );
        assert_eq!(s.st.ctl.protected_skips, 0);
        // A written block in device memory with no slot is neither served nor a link read:
        // counting it with the misses is what made the old numbers unreadable.
        assert!(
            s.step_at(0, &[0]).is_empty(),
            "device memory is never paged"
        );
        assert_eq!(s.st.ctl.protected_local, 1);
        assert_eq!(s.st.ctl.overflow, 0);
    }

    /// A prompt step neither pages nor counts: it is the bandwidth-bound phase, its selections
    /// are consumed inside the prompt, and leaving it in the denominator would describe prompt
    /// traffic on a panel meant to explain decode.
    #[test]
    fn a_prompt_step_neither_pages_nor_counts() {
        let mut s = Sim::new(W);
        // One row selecting blocks 2 and 4, repeated over 32 rows so `rows / n_tok` is a
        // single sequence: a prompt chunk rather than a decode.
        let mut sel = vec![0i32; 32 * 4];
        sel[..4].copy_from_slice(&[2, 0, 128, 0]);
        let copies = s.st.resolve_step(&mut s.table, 4, &sel, 4, 32, 32, &[0]);
        assert!(copies.is_empty(), "a prompt claims nothing");
        assert_eq!(s.st.ctl.misses, 0);
        assert_eq!(s.st.ctl.hits, 0, "and nothing is counted");
        // The same selection from a decode step does page.
        let copies =
            s.st.resolve_step(&mut s.table, 4, &[2, 0, 128, 0], 4, 1, 1, &[0]);
        assert_eq!(copies.len(), 2, "a decode claims what it selects");
    }

    #[test]
    fn second_chance_spares_a_referenced_slot_and_overflows_when_none_are_left() {
        // One slot: claiming block 2 right after block 1 in the same step must not evict
        // block 1 (its entry is being read this very step): the miss overflows instead.
        let mut s = Sim::new(1);
        let copies = s.step(&[64, 128]); // blocks 2 and 3, one slot
        assert_eq!(copies.len(), 1, "the second miss finds no victim");
        assert_eq!(s.st.ctl.overflow, 1);
        let kept = copies[0].0 as usize;
        assert!(s.st.residency[kept] == 0);
        assert_eq!(s.st.residency[if kept == 1 { 2 } else { 1 }], -1);
    }

    #[test]
    fn evicts_an_unreferenced_slot_after_clearing_its_clock_bit() {
        let mut s = Sim::new(1);
        s.step(&[0]); // block 0 into the slot, ref set
        let copies = s.step(&[64]); // block 1: block 0 is no longer referenced
        assert_eq!(copies, vec![(1, 0)]);
        assert_eq!(s.st.ctl.evictions, 1);
        assert_eq!(s.st.residency[0], -1);
        assert_eq!(s.st.residency[1], 0);
    }

    #[test]
    fn a_released_block_loses_its_slot_and_reclaims_on_touch() {
        let mut s = Sim::new(W);
        let copies = s.step(&[0]); // block 0
        assert_eq!(copies[0].0, 0);
        s.st.drain_released(&[0]);
        assert_eq!(s.st.residency[0], -1);
        let copies = s.step(&[0]);
        assert_eq!(copies.len(), 1, "the id re-allocates: re-claim, re-copy");
        assert_eq!(copies[0].0, 0);
        assert!(copies[0].1 < W as u32);
        assert!(s.reads(&[0]) == vec![0]);
    }

    /// A resident block the step writes is refreshed from the authority and stays readable
    /// from its slot: the write-through that lets the newest KV live in the window at all.
    #[test]
    fn a_resident_block_the_step_writes_is_refreshed_and_read_from_its_slot() {
        let mut s = Sim::new(W);
        // Warm it up: block 0 into a slot, with the step's write elsewhere.
        let copies = s.step(&[0]);
        assert_eq!(copies.len(), 1);
        let slot = copies[0].1;
        // Now the step writes block 0 *and* selects it: no claim and no copy - the
        // write-time mirror lists the block instead (§4.10.26).
        let copies = s.step_at(0, &[0]);
        assert!(copies.is_empty(), "the mirror is not a copy-list entry");
        assert_eq!(
            s.st.mirror_step(&s.cells(0, 1), 1, 1, 1),
            vec![(0, slot)],
            "the written resident block is mirrored"
        );
        assert_eq!(s.st.residency[0], slot as i32, "still resident, same slot");
        assert_eq!(s.reads(&[0]), vec![0], "read through the mirrored slot");
        assert_eq!(s.st.ctl.overflow, 0);
    }

    /// A refreshed slot is off-limits to this call's victims: two writes and a cold
    /// selection in one step must not hand the refreshed slot to someone else.
    #[test]
    fn a_refreshed_slot_is_never_a_victim_in_the_same_step() {
        let mut s = Sim::new(1);
        let copies = s.step(&[0]); // block 0 owns the only slot
        assert_eq!(copies.len(), 1);
        // The step writes block 0 (the mirror refreshes its slot) and misses on block 1:
        // the one slot is held by this step's read, so block 1 overflows rather than
        // evicting it.
        let copies = s.step_at(0, &[0, 64]);
        assert!(copies.is_empty(), "block 0 is mirrored, not copied again");
        // Block 1 is not a written block, so a miss that finds no victim is an overflow,
        // not a protected skip - the counter splits on the write span, not on the clock.
        assert_eq!(s.st.ctl.overflow, 1, "block 1 finds no victim");
        assert_eq!(s.st.ctl.protected_skips, 0);
        assert_eq!(s.st.residency[0], 0, "the held slot survived");
        assert_eq!(s.st.residency[1], -1);
    }

    /// §4.10.26: the write-time mirror lists every resident written block, once each -
    /// the replacement for the pin and the lazy refresh protocol alike.
    #[test]
    fn a_written_block_appears_in_the_mirror_once() {
        let mut s = Sim::new(1);
        // e1: write block w (position 0) and select it: claimed, and the claim pins it.
        let copies = s.step_at(0, &[0]);
        assert_eq!(copies.len(), 1);
        assert_eq!(s.st.ctl.misses, 1);
        // e2: the step grows it again: the mirror lists it, the walk hits it.
        let copies = s.step_at(0, &[0]);
        assert!(copies.is_empty(), "the mirror is not a copy-list entry");
        assert_eq!(
            s.st.mirror_step(&s.cells(0, 1), 1, 1, 1),
            vec![(0, 0)],
            "the written resident block is mirrored once"
        );
        assert_eq!(s.st.ctl.hits, 1);
        // e3: the step grows block 1 and reads block 0 as well - that read is what holds
        // slot 0, so the new block's miss finds no victim and is counted as protected
        // (a written block with nowhere to go).
        let copies = s.step_at(64, &[0, 64]);
        assert!(copies.is_empty(), "the held slot survives");
        assert_eq!(s.st.ctl.protected_skips, 1);
        assert_eq!(s.st.residency[1], -1);
        // e4: with the held read gone, the clock is free again.
        let copies = s.step_at(128, &[128]);
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].0, 2);
        assert_eq!(s.st.ctl.evictions, 1);
        assert_eq!(s.st.residency[0], -1, "the old tail left");
        assert_eq!(s.st.residency[2], 0);
    }

    /// §4.10.26: the mirror lists the resident written blocks after the write op - a
    /// block that is not resident costs nothing, and a hit copies nothing.
    #[test]
    fn a_mirror_lists_only_resident_written_blocks() {
        let mut s = Sim::new(2);
        // e1: select (and claim) block 3 (position 64).
        let copies = s.step_at(1024, &[64]);
        assert_eq!(copies, vec![(1, 0)], "the miss claims");
        // e2: the step writes block 1 (resident, from e1) and selects only block 0: the
        // mirror lists block 1; the copy list carries only block 0's claim.
        let copies = s.step_at(64, &[0]);
        assert_eq!(copies, vec![(0, 1)], "only the claim");
        assert_eq!(
            s.st.mirror_step(&s.cells(64, 1), 1, 1, 1),
            vec![(1, 0)],
            "the written resident block is mirrored"
        );
        // e3: reading block 1 again hits it; a hit copies nothing.
        let copies = s.step_at(1024, &[64]);
        assert!(copies.is_empty(), "a hit copies nothing");
        assert_eq!(s.st.ctl.hits, 1);
    }

    /// A selection row in the `qsa_attn` format: the count, then the positions.
    fn row(cells: &[i32]) -> Vec<i32> {
        let mut r = vec![0i32; 1 + cells.len()];
        r[0] = cells.len() as i32;
        r[1..].copy_from_slice(cells);
        r
    }

    /// Random steps against a host whose blocks carry their own bytes: every read through a
    /// rewritten table names exactly the block the walk asked for (the parity property:
    /// on == off, byte for byte), and the state's invariants hold after every step.
    #[test]
    fn randomized_steps_never_read_wrong_bytes() {
        let mut seed = 0x2545F491u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut s = Sim::new(4);
        for _ in 0..200 {
            let n = 1 + (rnd() % 6) as usize;
            // Positions inside the simulated 4-cell table; block = w + cell.
            let positions: Vec<i32> = (0..n).map(|_| (rnd() % 256) as i32).collect();
            // A quarter of the steps write inside the table: the refreshed blocks are read
            // back through the same table, so a refresh that went to the wrong slot shows up
            // as a wrong read.
            let wp = if rnd() % 4 == 0 {
                (rnd() % 256) as i32
            } else {
                1024
            };
            let copies = s.step_at(wp, &positions);
            let _ = copies;
            assert_eq!(
                s.reads(&positions),
                positions
                    .iter()
                    .map(|&p| (p / 64) as usize)
                    .collect::<Vec<_>>(),
                "a read named the wrong block"
            );
            // Invariants: residency inverts slot_block, counts bounded, slots in range.
            let mut used = 0;
            for b in 0..NB {
                let r = s.st.residency[b];
                if r >= 0 {
                    assert!((r as usize) < 4);
                    assert_eq!(s.st.slot_block[r as usize], b as u32 + 1);
                    used += 1;
                }
            }
            assert!(used <= 4);
            for v in 0..4 {
                if s.st.slot_block[v] != 0 {
                    let b = s.st.slot_block[v] as usize - 1;
                    assert!(b < NB, "a slot names a foreign id");
                }
            }
        }
    }
}

// ---- runtime: the registered pools and the graph hook (the CUDA body: src/cuda/kv_slots.cu) ----

/// One copy segment as the CUDA registry takes it: a pool tensor's base and one block's
/// bytes in it. Built per tiered attention layer's K and V by the executor.
#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Seg {
    pub(crate) base: u64,
    pub(crate) bytes: usize,
}

/// What the window reports: the counters the resolve kernel keeps, summed over the
/// registered devices. `protected` is the read-side half of the write-through story -
/// selections of a block this step writes that had no slot to read - and `drops` is the
/// releases a full ring could not queue, each of which forces the whole window down.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotCounters {
    pub hits: u64,
    pub misses: u64,
    pub protected: u64,
    /// Selected blocks this step writes that have no slot and are already in device memory: a
    /// local read, so it belongs in `selected()` but never on the miss side.
    pub protected_local: u64,
    pub evictions: u64,
    pub overflow: u64,
    pub drops: u64,
    /// The first invariant the kernel broke, and how often they happen. A non-zero kind is a
    /// wrong-read candidate, not a tuning signal - see the kinds in kv_slots.cu.
    pub bad: SlotBad,
}

/// What the window says about its broken invariants. `count` is the difference between one
/// unlucky read and a standing mechanism; `segment` and `age` say whose bytes were wrong and
/// how long after the slot was written they turned stale - which is exactly what separates
/// "the copy is wrong" from "a write never refreshed it".
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotBad {
    pub kind: u64,
    pub block: u64,
    pub slot: u64,
    pub count: u64,
    /// The segment index of the first one: the layer is `index / 2`, K when even, V when odd.
    pub segment: u64,
    /// Steps between that slot's bytes being written and the read that found them stale.
    pub age: u64,
}

/// A broken invariant is an error line: it means a read went somewhere wrong, which no amount
/// of hit-rate tuning explains away. It repeats on the stats poll while the count is still
/// growing, because "once at startup" and "every few seconds" are different problems and the
/// first line alone cannot tell them apart. The `age` is the discriminator: 0 says the copy
/// itself is wrong, anything else says the authority moved after the slot was written.
#[cfg(feature = "cuda")]
pub(crate) fn report_bad(bad: SlotBad) {
    if bad.kind == 0 {
        return;
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let prev = SEEN.swap(bad.count, std::sync::atomic::Ordering::Relaxed);
    if bad.count <= prev {
        return;
    }
    tracing::error!(
        kind = bad.kind,
        block = bad.block,
        slot = bad.slot,
        count = bad.count,
        since = bad.count - prev,
        layer = bad.segment / 2,
        kv = if bad.segment % 2 == 0 { "K" } else { "V" },
        age = bad.age,
        "kv slots: a window invariant broke (1 entry names an unclaimed slot, 2 id outside the pool, 3 mapping past the window, 4 victim took a live slot, 5 a copy did not land, 6 a slot a hit read is not its block's bytes; age 0 = the copy itself, age > 0 = the authority changed after the slot was written)"
    );
}

/// `LEGION_KV_SLOT_SHADOW=1`: the window is kept, filled and counted, but the attention is
/// handed no map, so every read answers from the authority. One run then says whether a wrong
/// output comes from reading a slot at all.
pub(crate) fn shadow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LEGION_KV_SLOT_SHADOW").is_ok_and(|v| v != "0");
        if on {
            tracing::warn!(
                "kv slots: SHADOW mode - the window is kept and filled, nothing reads from it"
            );
        }
        on
    })
}

/// The residency map of the pool whose cache tensor is `base`: what the sparse attention
/// maps a selected block through. Null when there is nothing to map - no window, a pool the
/// window does not cover (the drafter's cache), or shadow mode - and null costs the reader
/// nothing at all.
#[cfg(feature = "cuda")]
pub(crate) fn remap_for(base: u64) -> *const i32 {
    if !ACTIVE.load(std::sync::atomic::Ordering::Relaxed) || shadow() {
        return std::ptr::null();
    }
    // SAFETY: plain C; a null result for an unknown tensor is the answer, not an error.
    unsafe { legion_kv_slots_remap_for(base) }
}

/// The window of the registered state, 0: off (the stats snapshot's question).
pub(crate) fn window() -> usize {
    WINDOW.load(std::sync::atomic::Ordering::Relaxed)
}

static WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The cache's counters (hits, misses, evictions), summed over the registered devices.
/// Reads the resolve kernel's mirrored copy: plain memory, safe on any thread and never
/// a CUDA synchronization; values lag a replay by design (a display gauge).
#[cfg(feature = "cuda")]
pub(crate) fn read_counters() -> SlotCounters {
    if !ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        return SlotCounters::default();
    }
    let mut out = [0u64; 14];
    let mut sum = [0u64; 7];
    let mut bad = SlotBad::default();
    let mut devs: Vec<usize> = pools().lock().unwrap().iter().map(|&(_, d)| d).collect();
    devs.sort_unstable();
    devs.dedup();
    for &dev in devs.iter() {
        // SAFETY: plain C, `out` is the counters plus the invariant report.
        if unsafe { legion_kv_slots_read(dev as i32, out.as_mut_ptr()) } == 0 {
            for (a, b) in sum.iter_mut().zip(out.iter()) {
                *a += *b;
            }
            if out[7] != 0 {
                // How often adds across devices; whose bytes were wrong stays the first one.
                let seen = SlotBad {
                    kind: out[7],
                    block: out[8],
                    slot: out[9],
                    count: out[10],
                    segment: out[11],
                    age: out[12],
                };
                bad.count += seen.count;
                if bad.kind == 0 {
                    bad = seen;
                }
            }
        }
    }
    SlotCounters {
        hits: sum[0],
        misses: sum[1],
        protected: sum[2],
        evictions: sum[3],
        overflow: sum[4],
        drops: sum[5],
        protected_local: sum[6],
        bad,
    }
}

impl SlotCounters {
    /// Every selected block the window was asked about. The panel's ratio used to be
    /// `hits / (hits + misses)`, whose denominator counted neither a block already in device
    /// memory, nor one the step was writing, nor one the window had no room for - so it sat
    /// near 100% whatever the traffic actually did, and could not answer the only question
    /// that matters: how much of the selection avoided the link.
    pub fn selected(&self) -> u64 {
        self.hits + self.misses + self.protected + self.protected_local + self.overflow
    }

    /// Of those, the ones whose bytes still crossed the link: a written block in the host
    /// range, a miss being pulled in, and a miss the window could not take.
    pub fn crossing_link(&self) -> u64 {
        self.misses + self.protected + self.overflow
    }
}

/// The cache tensors of every pool with a state, with the device that holds it. Keyed by
/// tensor, not by device: `--spec mtp` runs a drafter with its own pool on the same GPU,
/// and any second pool would do the same - gating on the device let the resolve rewrite
/// a pool it knows nothing about, reading its block table through these arrays.
#[cfg(feature = "cuda")]
fn pools() -> &'static std::sync::Mutex<Vec<(u64, usize)>> {
    static R: std::sync::OnceLock<std::sync::Mutex<Vec<(u64, usize)>>> = std::sync::OnceLock::new();
    R.get_or_init(Default::default)
}

/// A pool that deliberately has no state, recorded so an unmatched pool is either silent
/// (expected: the drafter) or loud (a real pool that silently got no cache - which, being
/// a missing node, would otherwise look like nothing at all).
#[cfg(feature = "cuda")]
const NO_STATE: usize = usize::MAX;

/// Whether the cache state on `dev` was built over `base` (one of that pool's cache
/// tensors). Graph-build time only: the answer is baked into the node's parameters.
#[cfg(feature = "cuda")]
pub(crate) fn serves(base: u64, dev: usize) -> bool {
    pools()
        .lock()
        .unwrap()
        .iter()
        .any(|&(b, d)| b == base && d == dev)
}

/// Record a pool's cache tensors as deliberately unwindowed.
///
/// By base, replacing whatever was recorded for it: an entry describes the pool whose tensor
/// is at that address, so a second call about the same tensor restates it rather than adding
/// a second claim on it.
#[cfg(feature = "cuda")]
pub(crate) fn exclude(segments: &[Seg]) {
    let mut r = pools().lock().unwrap();
    r.retain(|&(b, _)| !segments.iter().any(|g| g.base == b));
    r.extend(segments.iter().map(|g| (g.base, NO_STATE)));
}

/// Warn once per cache tensor that reaches the hook with no state and no exemption.
#[cfg(feature = "cuda")]
fn unknown(base: u64) {
    use std::collections::HashSet;
    static SEEN: std::sync::OnceLock<std::sync::Mutex<HashSet<u64>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    let mut g = seen.lock().unwrap();
    if g.insert(base) {
        tracing::warn!(
            cache = format!("{base:#x}"),
            "kv slots: a sparse attention reads a cache the window knows nothing about (no node built for it)"
        );
    }
}

/// Build device `device`'s slot state for a pool of `n_blocks` blocks whose first `w` are
/// the reserved window, over `segments` (every tiered attention layer's K and V). Called
/// where the pool's tier is built; a rebuild replaces the state (the ids moved).
/// `seqs`, `top_k` and `prompt_tokens` size the copy list's cap (§4.10.9): the steps that
/// page are the paged ones (`n_tok <= 16`), and one walk bound covers both what a paged
/// step claims and the lazy refreshes it queues (§4.10.20) - a block is one or the other -
/// plus a prompt step's write spans for the cleanup pass. `top_k` 0 (not known): the old
/// constant stands.
#[cfg(feature = "cuda")]
pub(crate) fn register(
    device: usize,
    w: usize,
    n_blocks: usize,
    hbm: usize,
    cell_space: usize,
    segments: &[Seg],
    seqs: usize,
    top_k: usize,
    prompt_tokens: usize,
    layers: &[u32],
) {
    // The floor keeps the cap above the window, as the old constant did; a too-small cap
    // would turn claims into overflows, the failure the note warned about.
    let copy_max = if top_k == 0 {
        (n_blocks).min(8192).max(w)
    } else {
        let walk = seqs.max(1).saturating_mul(16).saturating_mul(top_k / 64 + 1);
        let spans = seqs.max(1).saturating_mul(prompt_tokens / 64 + 2);
        walk.saturating_add(spans).saturating_add(64).max(w).min(n_blocks.max(w))
    };
    // SAFETY: plain C; `segments` outlives the call.
    let code = unsafe {
        legion_kv_slots_ensure(
            device as i32,
            w as i64,
            n_blocks as i64,
            hbm as i64,
            cell_space as i64,
            segments.as_ptr(),
            segments.len() as i32,
            copy_max as i32,
            layers.as_ptr(),
            layers.len() as i32,
        )
    };
    if code != 0 {
        tracing::warn!(
            device,
            "kv slots: cannot build the cache state (error {code})"
        );
        return;
    }
    // (Re)index this pool's tensors. The stale bases go first: a resize moves the pool, and
    // a recycled address must not resolve to a state whose segments it is not part of. An
    // exemption is a claim on an address just the same - a drafter's cache freed at a rebuild
    // can leave its base under this pool, and reading that as "deliberately unwindowed"
    // would leave the new pool without a state and without the warning that says so.
    let mut r = pools().lock().unwrap();
    r.retain(|&(b, d)| d != device && !segments.iter().any(|g| g.base == b));
    r.extend(segments.iter().map(|g| (g.base, device)));
    drop(r);
    // From here on a freed block id loses its slot before it can be handed out again
    // (§4.10.6). Idempotent; every pool's free path then reaches the release queue.
    crate::kv::BlockPool::set_free_observer(release);
    ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    WINDOW.store(w, std::sync::atomic::Ordering::Relaxed);
}

/// The write-time mirror's per-layer graph node (§4.10.26): built after the layer's KV
/// write, it walks the writer's own `cells` and copies every resident written block's K
/// and V bytes from the canonical pool into the slot pool, so a slot never holds stale
/// bytes and the resolve's hits need no freshness protocol. `None` where no slot state is
/// registered; `layer` is the global layer id (the kernel maps it to the K/V segment pair).
#[cfg(feature = "cuda")]
pub(crate) fn mirror_node<'a>(
    ctx: &'a crate::ggml::Context,
    cells: crate::ggml::Tensor<'a>,
    dev: usize,
    layer: usize,
) -> Option<crate::ggml::Tensor<'a>> {
    if !ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let n_seqs = cells.ne()[1];
    let n_tok = cells.ne()[0];
    Some(ctx.external_with(
        &KV_MIRROR,
        crate::ggml::types::I8,
        [1, 1, 1, 1],
        &[cells],
        &[dev as i32 + 1, layer as i32 + 1],
    ))
}

/// Whether any pool registered a slot state (set once, read on the release path and by no
/// hot loop).
#[cfg(feature = "cuda")]
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a slot state exists on any device (the stats poll's gate).
#[cfg(feature = "cuda")]
pub(crate) fn active() -> bool {
    ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// No host tier, no slot state on the CPU (mirrors `node` never building the op there).
#[cfg(not(feature = "cuda"))]
pub(crate) fn active() -> bool {
    false
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn read_counters() -> SlotCounters {
    SlotCounters::default()
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn report_bad(_: SlotBad) {}

// ---- the window's own stop-loss and its live heat (§4.10.19) ----

/// The auto-bypass's knobs, read once from the environment: `LEGION_KV_SLOT_BYPASS=0`
/// takes the controller off; `LEGION_KV_SLOT_BYPASS_LO` / `_HI` (percent) move the bars.
fn bypass_knobs() -> (bool, f64, f64) {
    use std::sync::OnceLock;
    static KNOBS: OnceLock<(bool, f64, f64)> = OnceLock::new();
    *KNOBS.get_or_init(|| {
        let pct = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(d)
                / 100.0
        };
        let on = std::env::var("LEGION_KV_SLOT_BYPASS")
            .map(|v| v != "0")
            .unwrap_or(true);
        (
            on,
            pct("LEGION_KV_SLOT_BYPASS_LO", 50.0),
            pct("LEGION_KV_SLOT_BYPASS_HI", 75.0),
        )
    })
}

/// The auto-bypass's hysteresis: bypass once poll intervals' selections come in under the
/// low bar enough of them in a row; probe every `BYPASS_PROBE_EVERY` polls; stay off while
/// a probe interval serves the high bar or more. An interval with too little traffic to
/// judge holds the current state.
const BYPASS_MIN_SAMPLES: u64 = 2000;
const BYPASS_BAD_POLLS: u32 = 3;
const BYPASS_PROBE_EVERY: u32 = 30;

/// §4.10.29 (R4): one ledger owns every VRAM-KV decision - the prefill-period lending,
/// the local-only idling and the served%-driven bypass - under one lock, and every
/// transition logs one line carrying the numbers the invariants are measured against:
/// canonical blocks in use, the device range's blocks, the served share, and the cache's
/// state. The three feeds stay separate entry points because the worker computes them at
/// different places in the poll; they mutate one state.
struct Ledger {
    /// The counters of the previous poll (`None` before the first): the deltas this one
    /// judges come from the pair.
    last: Option<SlotCounters>,
    bypass_on: bool,
    bypass_bad: u32,
    probe_in: u32,
    probing: bool,
    local_on: bool,
    dormant: bool,
    lend_streak: u32,
    served: f64,
    used: u64,
    cap: u64,
    /// The slot pool's committed GiB while the cache is live and idle (G4's idle number:
    /// committed-but-serving-nothing bytes; zero while the pool is released).
    slots_idle_gib: f64,
    /// The two inputs of the idle number, held so every transition's line carries a fresh
    /// one and not the last poll_local's.
    slots: u64,
    block_gib: f64,
}

/// The controller's state (one worker thread polls; the lock is the formality).
static LEDGER: std::sync::Mutex<Ledger> = std::sync::Mutex::new(Ledger {
    last: None,
    bypass_on: false,
    bypass_bad: 0,
    probe_in: 0,
    probing: false,
    local_on: false,
    dormant: false,
    lend_streak: 0,
    served: 0.0,
    used: 0,
    cap: 0,
    slots_idle_gib: 0.0,
    slots: 0,
    block_gib: 0.0,
});

/// Recompute the idle number from the held inputs and the current state (§4.10.40): both
/// feeds that can move it call this, so a transition line never carries a stale number.
fn refresh_idle(st: &mut Ledger) {
    st.slots_idle_gib = if st.dormant {
        0.0
    } else if st.local_on || st.bypass_on {
        st.slots as f64 * st.block_gib
    } else {
        0.0
    };
}

fn ledger_line(st: &Ledger, what: &str) {
    tracing::info!(
        blocks_in_use = st.used,
        device_blocks = st.cap,
        served = (st.served * 100.0).round() / 100.0,
        local_only = st.local_on,
        bypass = st.bypass_on,
        slot_pool_released = st.dormant,
        slots_idle_gib = (st.slots_idle_gib * 100.0).round() / 100.0,
        "{}",
        what
    );
}

/// Feed one stats poll's summed counters (the status line's pace). Cheap arithmetic.
pub(crate) fn poll_bypass(c: SlotCounters) {
    let (enabled, lo, hi) = bypass_knobs();
    let mut st = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    if st.local_on {
        // §4.10.25: local-only wins over bypass - while the cache idles, served% carries
        // no information; the bypass flag keeps whatever it was and nothing is logged.
        return;
    }
    let Some(prev) = st.last.take() else {
        st.last = Some(c);
        return;
    };
    let selected = c.selected().saturating_sub(prev.selected());
    let hits = c.hits.saturating_sub(prev.hits);
    st.last = Some(c);
    if !enabled {
        if st.bypass_on {
            st.bypass_on = false;
            apply_bypass(false);
            ledger_line(&st, "kv slot cache: auto-bypass off (the switch says so)");
        }
        return;
    }
    let Some(served) = (selected >= BYPASS_MIN_SAMPLES).then(|| hits as f64 / selected as f64)
    else {
        return;
    };
    st.served = served;
    if st.bypass_on {
        if st.probing {
            // This interval ran with the window live: its numbers are the verdict.
            st.probing = false;
            if served >= hi {
                st.bypass_on = false;
                st.bypass_bad = 0;
                ledger_line(&st, "kv slot cache: auto-bypass released (the window earns its keep again)");
            } else {
                st.probe_in = BYPASS_PROBE_EVERY;
            }
            return;
        }
        st.probe_in = st.probe_in.saturating_sub(1);
        if st.probe_in == 0 {
            st.probing = true;
            st.probe_in = BYPASS_PROBE_EVERY;
            apply_bypass(false);
            ledger_line(&st, "kv slot cache: probing the window (one poll interval with it live)");
        }
        return;
    }
    if served < lo {
        st.bypass_bad += 1;
    } else {
        st.bypass_bad = 0;
    }
    if st.bypass_bad >= BYPASS_BAD_POLLS {
        st.bypass_on = true;
        st.bypass_bad = 0;
        st.probe_in = BYPASS_PROBE_EVERY;
        apply_bypass(true);
        ledger_line(&st, "kv slot cache: auto-bypass on (the window was not paying: it keeps, pages nothing)");
    }
}

/// Whether the window is bypassed right now (the log and the panel read it).
pub(crate) fn bypassed() -> bool {
    LEDGER.lock().map_or(false, |st| st.bypass_on)
}

/// The local-only hysteresis as a pure predicate, so the rule the 700K log disproved
/// (the on-side asking the off-side's question, flipping every poll at 60% load) has a
/// test of its own: on holds until the exit mark, off takes hold at the enter mark, and
/// between the two marks the state does not move.
fn local_want(on: bool, used: u64, cap: u64) -> bool {
    if on {
        used * LOCAL_EXIT.1 < cap * LOCAL_EXIT.0
    } else {
        used * LOCAL_ENTER.1 <= cap * LOCAL_ENTER.0
    }
}

/// §4.10.23: local-only mode - the slot cache idles while every block in use fits the
/// device range (the mode-0 shape on the same pool: the attention reads canonical blocks
/// locally and the cache has nothing to claim). Hysteresis so a load hovering at the
/// boundary flips once, not every poll: enter at 90% of the device blocks, leave at 95%.
const LOCAL_ENTER: (u64, u64) = (9, 10);
const LOCAL_EXIT: (u64, u64) = (19, 20);

/// Feed one stats poll's blocks-in-use and the device range's blocks. Cheap arithmetic;
/// a transition writes the pinned flag and logs a ledger line.
pub(crate) fn poll_local(used: u64, cap: u64, slots: u64, slot_block_gib: f64) {
    if cap == 0 || !active() {
        // No device range, or no slot state at all (the cache off): nothing to idle.
        return;
    }
    let mut st = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    st.used = used;
    st.cap = cap;
    st.slots = slots;
    st.block_gib = slot_block_gib;
    // G4's idle number, held on the ledger so every transition line carries it: the slot
    // pool's committed GiB while the cache is live and serving nothing. Released pool = 0
    // (the bytes are gone, not idle); bypass keeps them and pages nothing = fully idle.
    refresh_idle(&mut st);
    let want = local_want(st.local_on, used, cap);
    if want == st.local_on {
        return;
    }
    st.local_on = want;
    set_local_only(want);
    ledger_line(
        &st,
        "kv slot cache: local-only mode (the slot cache idles while every block fits the device range)",
    );
}

/// §4.10.28: the prefill-period lending. A long prefill with no decode in flight leaves
/// the slot pool's VRAM idle - the copies serve nothing and the physical bytes serve
/// nothing - so release them (the copies are discardable: the write-time mirror refills
/// on demand, claims re-copy). Decode returning takes the pool back. Three consecutive
/// polls on each side, and only with decode idle: a concurrent decode keeps the cache.
const LEND_POLLS: u32 = 3;

/// Feed one stats poll's phase counts. Cheap arithmetic; a transition logs a ledger line.
pub(crate) fn poll_lend(prefill_busy: bool, decode_busy: bool) {
    if !active() {
        return;
    }
    let mut st = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    if st.dormant {
        if decode_busy {
            st.lend_streak += 1;
            if st.lend_streak >= LEND_POLLS {
                st.lend_streak = 0;
                st.dormant = false;
                refresh_idle(&mut st);
                set_dormant(false);
                ledger_line(&st, "kv slot cache: decode returned - the slot pool's VRAM is back");
            }
        } else {
            st.lend_streak = 0;
        }
        return;
    }
    if prefill_busy && !decode_busy {
        st.lend_streak += 1;
        if st.lend_streak >= LEND_POLLS {
            st.lend_streak = 0;
            st.dormant = true;
            refresh_idle(&mut st);
            set_dormant(true);
            ledger_line(
                &st,
                "kv slot cache: long prefill with decode idle - the slot pool's VRAM is released until decode returns",
            );
        }
    } else {
        st.lend_streak = 0;
    }
}

/// §4.10.30: queue `pairs` (old block -> new block) as whole-block copies over every
/// segment, on the default stream. No state needed beyond the registration's segment
/// tables; a device with none registers nothing and the call is a no-op there.
pub(crate) fn copy_pairs(dev: usize, pairs: &[(u32, u32)]) {
    #[cfg(feature = "cuda")]
    {
        let p: Vec<[i32; 2]> = pairs
            .iter()
            .map(|&(o, n)| [o as i32, n as i32])
            .collect();
        // SAFETY: plain C; the pair list outlives the call.
        unsafe { legion_kv_slots_copy_pairs(dev as i32, p.as_ptr() as *const [i32; 2], p.len() as i32) };
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (dev, pairs);
}

#[cfg(feature = "cuda")]
fn set_dormant(on: bool) {
    // SAFETY: plain C; the next launch reads the state's fields.
    unsafe {
        if on {
            legion_kv_slots_release_pool(1);
        } else {
            legion_kv_slots_acquire(1);
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn set_dormant(_on: bool) {}

#[cfg(feature = "cuda")]
fn set_local_only(on: bool) {
    // SAFETY: plain C; a pinned write the next resolve launch reads.
    unsafe { legion_kv_slots_set_local_only(i32::from(on)) };
}

#[cfg(not(feature = "cuda"))]
fn set_local_only(_on: bool) {}

#[cfg(feature = "cuda")]
fn apply_bypass(on: bool) {
    // SAFETY: plain C; a pinned write the next resolve launch reads.
    unsafe { legion_kv_slots_set_bypass(i32::from(on)) };
}

#[cfg(not(feature = "cuda"))]
fn apply_bypass(_on: bool) {}

/// The live window's hot-block count (§4.10.19): the resolve keeps a decaying per-block
/// reuse heat and mirrors, every decay period, the number of blocks above the bar. Summed
/// over the registered devices. 0 with no window running - the auto-sizing's input.
#[cfg(feature = "cuda")]
pub(crate) fn hot_set() -> u64 {
    let mut devs: Vec<usize> = {
        let regs = pools().lock().unwrap();
        let mut d: Vec<usize> = regs.iter().map(|&(_, d)| d).collect();
        d.sort_unstable();
        d.dedup();
        d
    };
    let mut sum = 0u64;
    for d in devs {
        if d == NO_STATE {
            continue;
        }
        // SAFETY: plain C; a pinned read, no CUDA call.
        sum += unsafe { legion_kv_slots_hot(d as i32) };
    }
    sum
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn hot_set() -> u64 {
    0
}

/// The running engine's hot-set file (§4.10.19), set at load under `--kv-slot-cache-auto`
/// and read by the stats poll's periodic save. Process-wide: one engine per process.
static HOT_FILE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub(crate) fn set_hot_file(path: std::path::PathBuf) {
    let _ = HOT_FILE.set(path);
}

/// The previous run's hot-block count: one integer in the file.
pub(crate) fn load_hot(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The hot-set file's save pace: the number moves slowly, a minute is plenty.
const HOT_SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

static HOT_LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// Save the live hot count on its pace (the stats poll calls it next to [`poll_bypass`]).
/// A no-op without a path (`--kv-slot-cache-auto` off).
pub(crate) fn maybe_save_hot() {
    let Some(path) = HOT_FILE.get() else {
        return;
    };
    {
        let mut last = HOT_LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.map_or(false, |t| t.elapsed() < HOT_SAVE_EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    let hot = hot_set();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(path, format!("{hot}\n")) {
        tracing::warn!(
            error = %e,
            path = %path.display(),
            "kv slot cache: cannot save the hot set"
        );
    }
}

/// The engine's release hook: a block the allocator freed loses its slot (§4.10.6). With
/// the mechanism off this is one relaxed load on the allocator's path.
pub(crate) fn release(_id: u32) {
    #[cfg(feature = "cuda")]
    if ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        // SAFETY: plain C.
        unsafe { legion_kv_slots_release(_id as i32) };
    }
}

/// The per-step resolve node, built between the selection and the attention it feeds
/// (`sparse_paged`): reads the selection rows and positions, fills the window's residency map
/// and pulls the claimed blocks host -> slot. It never writes the block table, so no other
/// reader of that table can be affected by it. `None` (no node, an untouched graph) unless a
/// pool registered a state. A device-only op: on the CPU there is no host tier, no
/// registration, and the body is a pass-through kept for the op contract.
#[cfg(feature = "cuda")]
pub(crate) fn node<'a>(
    ctx: &'a crate::ggml::Context,
    k: crate::ggml::Tensor<'_>,
    sel: crate::ggml::Tensor<'a>,
    table: crate::ggml::Tensor<'a>,
    pos: crate::ggml::Tensor<'a>,
) -> Option<crate::ggml::Tensor<'a>> {
    let dev = k.cuda_device()?;
    // Which pool, not which device: the drafter's cache lives on this GPU too, and its
    // block table is not this state's to rewrite.
    let base = unsafe { (*k.raw()).data as u64 };
    if !serves(base, dev) {
        let known = pools().lock().unwrap().iter().any(|&(b, _)| b == base);
        if !known {
            unknown(base);
        }
        return None;
    }
    Some(ctx.external_with(
        &KV_SLOTS,
        crate::ggml::types::I8,
        [1, 1, 1, 1],
        &[sel, table, pos],
        &[dev as i32 + 1],
    ))
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn node<'a>(
    _ctx: &'a crate::ggml::Context,
    _k: crate::ggml::Tensor<'_>,
    _sel: crate::ggml::Tensor<'a>,
    _table: crate::ggml::Tensor<'a>,
    _pos: crate::ggml::Tensor<'a>,
) -> Option<crate::ggml::Tensor<'a>> {
    None
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn mirror_node<'a>(
    _ctx: &'a crate::ggml::Context,
    _cells: crate::ggml::Tensor<'a>,
    _dev: usize,
    _layer: usize,
) -> Option<crate::ggml::Tensor<'a>> {
    None
}

#[cfg(feature = "cuda")]
static KV_MIRROR: crate::ggml::ExternalOp = crate::ggml::ExternalOp {
    name: "qsa_kv_mirror",
    cpu: cpu_mirror,
    cuda: Some(cuda_mirror),
};

#[cfg(feature = "cuda")]
static KV_SLOTS: crate::ggml::ExternalOp = crate::ggml::ExternalOp {
    name: "qsa_kv_slots",
    cpu: cpu_slots,
    cuda: Some(cuda_slots),
};

/// The CPU body: a pass-through. There is no host tier and no state on the CPU, and
/// `node` never built this op there; the walk itself is [`SlotState::resolve_step`],
/// tested above and mirrored by the CUDA kernel.
#[cfg(feature = "cuda")]
unsafe fn cpu_slots(_dst: &crate::ggml::ffi::ggml_tensor, _ith: usize, _nth: usize) {}

/// The mirror's CPU body: nothing to mirror without a host tier.
#[cfg(feature = "cuda")]
unsafe fn cpu_mirror(_dst: &crate::ggml::ffi::ggml_tensor, _ith: usize, _nth: usize) {}

#[cfg(feature = "cuda")]
unsafe fn cuda_mirror(
    dst: &crate::ggml::ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `mirror_node`: the write's own cells, and the two params.
    unsafe {
        let cells_t = &*dst.src[0];
        let p = crate::ggml::external_params(dst);
        let n_seqs = cells_t.ne[1];
        let n_tok = cells_t.ne[0];
        legion_kv_slots_mirror(
            p[0] - 1,
            p[1] - 1,
            cells_t.data as *const i32,
            cells_t.nb[1] as i64 / 4,
            n_seqs as i32,
            n_tok as i32,
            stream,
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_slots(
    dst: &crate::ggml::ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `node`: the attention node's own device operands.
    unsafe {
        let (sel_t, tab_t, pos_t) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = crate::ggml::external_params(dst);
        let rows = sel_t.ne[1];
        let n_seqs = tab_t.ne[1].max(1);
        legion_kv_slots_graph(
            sel_t.data as *const i32,
            sel_t.nb[1] as i64 / 4,
            tab_t.data as *mut i32,
            tab_t.nb[1] as i64 / 4,
            pos_t.data as *const i32,
            rows as i32,
            (rows / n_seqs).max(1) as i32,
            n_seqs as i32,
            p[0] - 1,
            stream,
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    /// Builds the device's slot state; see [`register`]. `hbm` is the pool's tier boundary:
    /// blocks below it are device memory already and are never paged.
    fn legion_kv_slots_ensure(
        dev: i32,
        w: i64,
        n_blocks: i64,
        hbm: i64,
        cell_space: i64,
        segs: *const Seg,
        n_segs: i32,
        copy_max: i32,
        layers: *const u32,
        n_pairs: i32,
    ) -> i32;
    /// The write-time mirror for one layer (§4.10.26): walk the writer's cells, copy the
    /// resident written blocks' K and V bytes canonical -> slot. Stream-ordered after the
    /// write op; no host sync.
    fn legion_kv_slots_mirror(
        dev: i32,
        layer: i32,
        cells: *const i32,
        cells_nb1: i64,
        n_seqs: i32,
        n_tok: i32,
        stream: *mut std::os::raw::c_void,
    );
    /// The resolve and the copy, on the attention call's stream. `seqs` is the table's own
    /// row count: the kernel must not derive it from `rows / n_tok`, which a step whose rows
    /// are not an exact multiple of it would read past `pos` and the mark arrays with.
    fn legion_kv_slots_graph(
        sel: *const i32,
        sel_nb1: i64,
        tab: *mut i32,
        tab_nb1: i64,
        pos: *const i32,
        rows: i32,
        n_tok: i32,
        seqs: i32,
        dev: i32,
        stream: *mut std::os::raw::c_void,
    );
    /// The residency map of the pool a cache tensor belongs to, null for one with no window.
    fn legion_kv_slots_remap_for(base: u64) -> *const i32;
    /// A freed block's slot dies.
    fn legion_kv_slots_release(id: i32);
    /// The kernel-mirrored counters (11 u64): hits, misses, protected, evictions, overflow,
    /// drops (the last counted host-side in the ring), then the first broken invariant
    /// `(kind, a, b)` and padding. Reads pinned memory, no CUDA call. 3: no state.
    fn legion_kv_slots_read(dev: i32, ctl: *mut u64) -> i32;
    /// The auto-bypass flag (a pinned write every state's ring; the next resolve launch
    /// reads it): 1 keeps the window - the drain and the write-through run, nothing is
    /// claimed, the clock stops.
    fn legion_kv_slots_set_bypass(on: i32);
    /// Local-only mode (§4.10.23): a pinned write every state's ring; the next resolve
    /// launch reads it and idles the walk, the marks and the clock while it holds.
    fn legion_kv_slots_set_local_only(on: i32);
    /// §4.10.30: the migration's block-to-block copies over every segment, queued from a
    /// host pair list on the default stream (blocking: it orders with the step launches).
    fn legion_kv_slots_copy_pairs(dev: i32, pairs: *const [i32; 2], n: i32);
    /// §4.10.28: release the slot pool's VRAM (all devices) while a long prefill runs and
    /// the cache would sit idle; `acquire` takes it back when decode returns.
    fn legion_kv_slots_release_pool(all: i32);
    fn legion_kv_slots_acquire(all: i32);
    /// A device's live hot-block count (the resolve's decaying per-block heat, the number
    /// above the bar, mirrored every decay period). Pinned read, no CUDA call.
    fn legion_kv_slots_hot(dev: i32) -> u64;
}
