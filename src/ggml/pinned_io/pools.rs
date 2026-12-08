//! A sparse-attention group's listed-pool tables written on the device from the sequences' block
//! tables (#1247).
//!
//! qwen4exp's indexer lists every complete pool of a sequence each step: per pool the cell of
//! its key (`pool_cells`, I32), its member positions (`pool_idxs`, I32 × `kpool`) and a
//! tie-break bias (`pool_bias`, F32), padding after the last sequence's pools. The host built
//! them in full every step, 24 bytes a pool (6 MB at 1M positions), and they went through the
//! pinned buffer to the device. At depth that was the step's biggest host cost before its
//! first launch: about 0.24 ms more per token from 262K to 524K positions on a GB10, with the
//! GPU idle, and past ~650K positions the tables no longer fit the pinned buffer and went as
//! synchronous copies.
//!
//! Between [`super::PinnedIo::begin_packed`] and [`super::PinnedIo::flush`],
//! [`super::PinnedIo::write_pools`] instead writes only each sequence's block table (4 bytes
//! per 64 positions) and a small descriptor into the pinned memory, and the flush launches
//! `qsa_pool_tables_kernel` (`src/cuda/input_pack.cu`) after the packed copies: one thread a
//! listed pool, reading the block table over the host link, writing the three tables. Its
//! arithmetic is [`host`]'s (the host's integer math and one F32 multiply, rounded to nearest),
//! so the tables hold the same bytes. Nothing persists between steps, so new or removed
//! sequences, prefix-cache reuse and verify groups need nothing special.
//!
//! On by default where packing runs; `--no-qsa-pool-gen` keeps the host's tables.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::ggml::Tensor;

#[cfg(test)]
mod tests;

static ON: AtomicBool = AtomicBool::new(true);
static HOST_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// Turns the device-built pool tables on or off (`--no-qsa-pool-gen`; on by default).
pub fn set_pool_gen(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// How many device builds fell back to the host's tables since start (a failed kernel launch);
/// the bench checks it so host tables are never reported as device-built.
pub fn host_fallbacks() -> usize {
    HOST_FALLBACKS.load(Ordering::Relaxed)
}

/// Whether [`super::PinnedIo::write_pools`] builds the tables on the device.
pub(super) fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Sequences one launch takes at most (`POOL_MAX_SEQS`: their descriptors sit in shared
/// memory); a group of more is built on the host.
pub(super) const MAX_SEQS: usize = 256;

/// Threads per block of the kernel (`POOL_THREADS`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const THREADS: u32 = 256;

/// One sequence's pools in a group's listing: the first `n_pools` of it, `blocks` its block
/// table (cache block of each [`crate::model::core::KV_BLOCK`]-position run).
#[derive(Clone, Copy, Debug)]
pub struct PoolSeq<'b> {
    pub blocks: &'b [u32],
    pub n_pools: usize,
}

/// A group's listed-pool tables to write: `cells` I32 `[n_pool]`, `idxs` I32
/// `[kpool, n_pool]`, `bias` F32 `[n_pool]`; the sequences' pools one after another from 0,
/// then padding to `n_pool` (`pad` in `cells`, `sentinel` in `idxs`, 0 in `bias`).
pub struct PoolTables<'t, 'b> {
    pub cells: Tensor<'t>,
    pub idxs: Tensor<'t>,
    pub bias: Tensor<'t>,
    pub kpool: usize,
    /// Positions per block-table entry.
    pub block: usize,
    pub sentinel: i32,
    pub pad: i32,
    pub seqs: &'b [PoolSeq<'b>],
}

/// The cell of position `p` of a sequence with block table `blocks`, as an I32 (the host's
/// `as i32`: the low 32 bits).
fn cell(blocks: &[u32], block: usize, p: usize) -> i32 {
    (blocks[p / block] as usize * block + p % block) as i32
}

/// Block-table entries the pools of `s` read: up to the one of its last pool's last member.
pub(super) fn blocks_used(s: &PoolSeq<'_>, kpool: usize, block: usize) -> usize {
    (s.n_pools * kpool).div_ceil(block)
}

/// The tables on the host, `n_pool` pools (the reference the kernel matches): `(cells, idxs,
/// bias)`.
pub fn host(
    seqs: &[PoolSeq<'_>],
    kpool: usize,
    block: usize,
    n_pool: usize,
    sentinel: i32,
    pad: i32,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let mut cells = Vec::with_capacity(n_pool);
    let mut bias: Vec<f32> = Vec::with_capacity(n_pool);
    let mut idxs = Vec::with_capacity(n_pool * kpool);
    for s in seqs {
        for b in 0..s.n_pools {
            cells.push(cell(s.blocks, block, b * kpool + kpool - 1));
            bias.push(b as f32 * 1e-30);
            idxs.extend((0..kpool).map(|k| (b * kpool + k) as i32));
        }
    }
    assert!(cells.len() <= n_pool, "more pools than the listing holds");
    cells.resize(n_pool, pad);
    bias.resize(n_pool, 0.0);
    idxs.resize(n_pool * kpool, sentinel);
    (cells, idxs, bias)
}

/// `SeqDesc` of `src/cuda/input_pack.cu`: a sequence's first listed pool, its pool count and the
/// pinned offset of its block table.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) struct SeqDesc {
    pub first: u32,
    pub count: u32,
    pub blocks: u32,
    pub _pad: u32,
}

/// A held table build (`PoolArgs` of `src/cuda/input_pack.cu` but the pinned base).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gen {
    pub cells: u64,
    pub idxs: u64,
    pub bias: u64,
    /// Pinned offset of the `n_seqs` [`SeqDesc`]s.
    pub seqs: u32,
    pub n_seqs: u32,
    pub n_pool: u32,
    pub kpool: u32,
    pub block: u32,
    pub sentinel: i32,
    pub pad: i32,
    pub _pad: u32,
}

impl Gen {
    /// The tables' device ranges `[start, end)`.
    pub fn ranges(&self) -> [(u64, u64); 3] {
        let n = self.n_pool as u64;
        [
            (self.cells, self.cells + 4 * n),
            (self.idxs, self.idxs + 4 * n * self.kpool as u64),
            (self.bias, self.bias + 4 * n),
        ]
    }

    /// The tables on the host from the descriptors and block tables in `pinned` (the pinned
    /// buffer's host bytes): what the kernel writes.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn host_tables(&self, pinned: &[u8]) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let word = |at: usize| u32::from_ne_bytes(pinned[at..at + 4].try_into().unwrap());
        let descs: Vec<SeqDesc> = (0..self.n_seqs as usize)
            .map(|i| {
                let at = self.seqs as usize + 16 * i;
                SeqDesc {
                    first: word(at),
                    count: word(at + 4),
                    blocks: word(at + 8),
                    _pad: 0,
                }
            })
            .collect();
        let (kpool, block) = (self.kpool as usize, self.block as usize);
        let tables: Vec<Vec<u32>> = descs
            .iter()
            .map(|d| {
                let n = (d.count as usize * kpool).div_ceil(block);
                (0..n).map(|i| word(d.blocks as usize + 4 * i)).collect()
            })
            .collect();
        let seqs: Vec<PoolSeq<'_>> = descs
            .iter()
            .zip(&tables)
            .map(|(d, t)| PoolSeq {
                blocks: t,
                n_pools: d.count as usize,
            })
            .collect();
        host(
            &seqs,
            kpool,
            block,
            self.n_pool as usize,
            self.sentinel,
            self.pad,
        )
    }
}

#[cfg(feature = "cuda")]
pub(super) use cuda::launch;

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;
    use std::sync::Once;

    use super::{Gen, HOST_FALLBACKS, THREADS};

    /// `PoolArgs` of `src/cuda/input_pack.cu`.
    #[repr(C)]
    struct Args {
        base: *const u8,
        gen_: Gen,
    }

    const _: () = assert!(std::mem::size_of::<Gen>() == 56);
    const _: () = assert!(std::mem::size_of::<Args>() == 64);

    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// `cudaMemcpyHostToDevice`.
    const H2D: i32 = 1;

    unsafe extern "C" {
        /// `qsa_pool_tables_kernel`'s host stub.
        static legion_qsa_pool_tables_kernel: *const c_void;
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            n: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaGetLastError() -> i32;
    }

    /// Queues the build `g` on `stream` (of the current device); if the launch fails, the
    /// tables are built on the host from the pinned bytes and copied (pageable copies, staged
    /// before the call returns).
    ///
    /// # Safety
    /// `base` is the device address of the pinned buffer at `host` of `len` bytes; the build's
    /// descriptors and block tables lie in it and nothing writes them until the stream is
    /// synchronized; the tables are device memory of the stream's device that nothing else
    /// writes meanwhile.
    pub unsafe fn launch(stream: *mut c_void, base: usize, host: *const u8, len: usize, g: &Gen) {
        static WARN: Once = Once::new();
        let mut a = Args {
            base: base as *const u8,
            gen_: *g,
        };
        let mut argv = [(&raw mut a).cast::<c_void>()];
        let grid = Dim3 {
            x: g.n_pool.div_ceil(THREADS),
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: THREADS,
            y: 1,
            z: 1,
        };
        // SAFETY: the caller's contract; the launch copies `a`.
        let e = unsafe {
            cudaLaunchKernel(
                legion_qsa_pool_tables_kernel,
                grid,
                block,
                argv.as_mut_ptr(),
                0,
                stream,
            )
        };
        if e == 0 {
            return;
        }
        // SAFETY: no arguments.
        unsafe { cudaGetLastError() };
        HOST_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        WARN.call_once(|| {
            tracing::warn!(
                error = e,
                "qsa pool table kernel failed to launch; host tables"
            );
        });
        // SAFETY: the caller's contract: `len` bytes of live pinned memory.
        let pinned = unsafe { std::slice::from_raw_parts(host, len) };
        let (cells, idxs, bias) = g.host_tables(pinned);
        let copy = |dst: u64, src: *const c_void, n: usize| {
            // SAFETY: the caller's contract for `dst`; `src` is a live host slice of `n` bytes
            // (pageable: staged before the call returns).
            let e = unsafe { cudaMemcpyAsync(dst as *mut c_void, src, n, H2D, stream) };
            assert_eq!(e, 0, "pool table copy failed: CUDA error {e}");
        };
        copy(g.cells, cells.as_ptr().cast(), 4 * cells.len());
        copy(g.idxs, idxs.as_ptr().cast(), 4 * idxs.len());
        copy(g.bias, bias.as_ptr().cast(), 4 * bias.len());
    }
}
