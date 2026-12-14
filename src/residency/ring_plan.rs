//! Which bytes of a spilled decode state get the VRAM (#1131).
//!
//! A decode state that does not fit beside the weights spills its sliding-window rings into
//! pinned host memory (`residency::cuda::spill_type_keeping`). Mapped back to back, VRAM first,
//! the buffer's first tensors (whole layers, every sequence's ring) were in VRAM and the rest in
//! host memory: a sequence's sliding-window layers read their keys mostly over the link,
//! whichever ring it had. Gemma 4 31B on two V100s at 16 sequences: 92 of a verify step's 100
//! ring gathers came from host memory, ~17.5 us each instead of ~4.5 us from VRAM.
//!
//! Sequences take free rings lowest first, so one or a few users run on the first rings. With a
//! [`RingPlan`] of the pool's tensors the spill buffer gives its VRAM by ring instead: the
//! layers an MTP head reads in every draft pass whole (as before), then ring 0 of every layer,
//! ring 1, and so on; tensors without rings last. Only where the bytes live changes: the same
//! tensors, the same addresses, the same kernels, so outputs are the same.

use std::cell::RefCell;

use crate::ggml::ffi;

#[cfg(test)]
mod tests;

/// One tensor of a KV pool's context, in allocation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanTensor {
    pub ty: ffi::ggml_type,
    /// Elements per row, the whole tensor's (every GPU's share together).
    pub ne0: i64,
    /// Rows (all dimensions past the first).
    pub rows: i64,
    /// A cache's KV heads: under tensor parallelism it is split by heads when they divide
    /// evenly over the GPUs, else whole on each (`model::core::tp::split_of`). 0: whole on each.
    pub heads: i64,
    /// Rings it holds back to back (0: not a ring tensor).
    pub rings: usize,
    /// Read in every MTP draft pass: all of it before any ring of the others.
    pub hot: bool,
}

/// A KV pool's tensors as its buffer allocates them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RingPlan {
    pub tensors: Vec<PlanTensor>,
}

/// One tensor as one GPU's buffer holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceTensor {
    /// Its data, which its rings split evenly.
    pub bytes: usize,
    /// What the buffer allocates for it before alignment: `bytes` and ggml-cuda's row padding.
    pub alloc: usize,
    pub rings: usize,
    pub hot: bool,
}

thread_local! {
    // Per thread: the pool allocates on the thread that builds it, and tensor-parallel ranks
    // build theirs at once on their own threads.
    static PLAN: RefCell<Option<RingPlan>> = const { RefCell::new(None) };
}

/// Clears the plan when dropped.
pub struct PlanScope(());

impl Drop for PlanScope {
    fn drop(&mut self) {
        PLAN.with(|p| *p.borrow_mut() = None);
    }
}

/// Sets the plan this thread's decode-state spill buffers follow while the returned scope
/// lives. The pool sets it around its allocation only.
#[must_use]
pub fn set(plan: RingPlan) -> PlanScope {
    PLAN.with(|p| *p.borrow_mut() = Some(plan));
    PlanScope(())
}

/// The plan set on this thread now.
pub fn current() -> Option<RingPlan> {
    PLAN.with(|p| p.borrow().clone())
}

/// The plan's tensors as each of `share` GPUs holds them: a cache split by heads keeps
/// `1/share` of each row, anything else all of it; quantized rows get ggml-cuda's padding
/// (`ggml_backend_cuda_buffer_type_get_alloc_size`). `None` for a split that does not divide
/// the row into whole blocks.
pub fn on_device(plan: &RingPlan, share: usize) -> Option<Vec<DeviceTensor>> {
    let share = share.max(1) as i64;
    plan.tensors
        .iter()
        .map(|t| {
            let split = share > 1 && t.heads > 0 && t.heads % share == 0;
            let ne0 = if split {
                if t.ne0 % share != 0 {
                    return None;
                }
                t.ne0 / share
            } else {
                t.ne0
            };
            let block = crate::ggml::block_size(t.ty) as i64;
            if ne0 < 0 || t.rows < 0 || ne0 % block.max(1) != 0 {
                return None;
            }
            let bytes = crate::ggml::row_size(t.ty, ne0 as usize) * t.rows as usize;
            Some(DeviceTensor {
                bytes,
                alloc: bytes + crate::ggml::mapped_tail_padding(t.ty, ne0),
                rings: t.rings,
                hot: t.hot,
            })
        })
        .collect()
}

/// The byte ranges of one GPU's buffer in the order they get VRAM: `tensors` packed from 0,
/// each padded to `align` (as ggml allocates a context's tensors). `None` unless that packing
/// is exactly the buffer's `total` bytes, or when a ring tensor does not split evenly into
/// its rings: then the plan does not describe this buffer and it is placed as before.
pub fn ranges(tensors: &[DeviceTensor], align: usize, total: usize) -> Option<Vec<(usize, usize)>> {
    let align = align.max(1);
    let mut placed = Vec::with_capacity(tensors.len());
    let mut off = 0usize;
    for t in tensors {
        if t.rings > 0 && t.bytes % t.rings != 0 {
            return None;
        }
        placed.push((off, t.bytes, *t));
        off += t.alloc.div_ceil(align) * align;
    }
    if off != total {
        return None;
    }
    let mut out = Vec::new();
    for &(o, b, t) in &placed {
        if t.hot && b > 0 {
            out.push((o, b));
        }
    }
    let max_rings = placed.iter().map(|p| p.2.rings).max().unwrap_or(0);
    for r in 0..max_rings {
        for &(o, b, t) in &placed {
            if !t.hot && r < t.rings {
                let per = b / t.rings;
                if per > 0 {
                    out.push((o + r * per, per));
                }
            }
        }
    }
    for &(o, b, t) in &placed {
        if !t.hot && t.rings == 0 && b > 0 {
            out.push((o, b));
        }
    }
    Some(out)
}

/// Per granule of a `total`-byte buffer (`gran` bytes each), whether it is VRAM: `ranges` in
/// order take the granules they touch while `budget` bytes (whole granules) last.
pub fn granules(ranges: &[(usize, usize)], total: usize, gran: usize, budget: usize) -> Vec<bool> {
    let gran = gran.max(1);
    let n = total.div_ceil(gran);
    let mut left = budget / gran;
    let mut vram = vec![false; n];
    'outer: for &(off, len) in ranges {
        if len == 0 {
            continue;
        }
        let (g0, g1) = (off / gran, (off + len).div_ceil(gran).min(n));
        for v in &mut vram[g0..g1] {
            if !*v {
                if left == 0 {
                    break 'outer;
                }
                *v = true;
                left -= 1;
            }
        }
    }
    vram
}

/// Runs of equal granules: `(first granule, granules, vram)`.
pub fn runs(vram: &[bool]) -> Vec<(usize, usize, bool)> {
    let mut out: Vec<(usize, usize, bool)> = Vec::new();
    for (i, &v) in vram.iter().enumerate() {
        match out.last_mut() {
            Some(last) if last.2 == v => last.1 += 1,
            _ => out.push((i, 1, v)),
        }
    }
    out
}
