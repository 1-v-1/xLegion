//! qwen4exp's hyper-connection mixer after the down projection, prompt steps on a GB10: the up
//! matmul and the gated mix as one external op ([`crate::ggml::ExternalOp`], CPU reference plus
//! the kernels in `src/cuda/hc_up_mix.cu`), instead of ggml's `mul_mat(up, lo)` and
//! `hc_pre_gated(xn, gate, scale)`. The gate (`hc · n_embd` F32 values per token) stays in
//! registers instead of being written by the matmul and read back by the mix (#526).
//!
//! The same bits as ggml's two ops: the kernel quantizes `lo` with ggml-cuda's expressions,
//! adds MMQ's per-block products in MMQ's order and then mixes as `dsv4_hc_pre_f32` does. That
//! holds where ggml's MMQ computes every output tile in one CTA; with a stream-k split
//! (`mul_mat_q_stream_k_fixup`) ggml adds partial sums in another order, so [`fits`] keeps
//! ggml's ops for those step sizes ([`mmq_whole_tiles`]).
//!
//! After [`super::hc_norm::hc_post_norm_rebuilt`] the op also rebuilds `xn` itself
//! ([`up_mix_rebuilt`]): the norm then writes each stream's scale instead of `xn` (4 floats a
//! token, not `hc · n_embd`), and `xn = (res · scale) · gamma` here is the norm's own two
//! rounded multiplies, so the same bits; `legion serve --hc-xn-written` keeps `xn` written.
//!
//! BF16 `up` weights (the NVFP4 checkpoints' mixers, #836), where ggml runs the up matmul on
//! cuBLAS (`lo` rounded to BF16, a BF16 GEMM with F32 sums), can take a BF16 MMA kernel
//! instead: the GEMM's m16n8k16 products added in K order from zero, then the same mix
//! ([`fits_up_bf16`]), as two nodes in the places of ggml's two (`HC_UP_LOB`), so ggml's
//! allocator plans the graph as it does for ggml's ops. On by default (`legion serve
//! --no-hc-up-mix-bf16` keeps ggml's ops): its first form (one node of another size) moved
//! greedy output at C=4 on a GB10 through ggml-cuda's layout-dependent MoE fusions; with the
//! two nodes the greedy output equals ggml's ops' (and it did under `--stable-fusions` too).
//!
//! Chosen on compute capability 12.x GPUs (GB10), where it was measured; `legion serve
//! --hc-up-mix-ggml` keeps ggml's two ops everywhere.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

static HC_UP_MIX: ExternalOp = ExternalOp {
    name: "hc_up_mix",
    cpu: cpu_hc_up_mix,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_hc_up_mix),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// For a BF16 `up`: `lo` rounded to BF16 into a node of the gate's shape (`[hc · e, n]` F32,
/// the place ggml's `mul_mat(up, lo)` takes), which the mix node then reads (#836). The two
/// nodes have the sizes, sources and order of ggml's matmul and `hc_pre`, so ggml's allocator
/// places every tensor of the graph where it does for ggml's two ops (a graph of other sizes
/// moves ggml-cuda's layout-dependent MoE fusions, `crate::model::core::stable_fusions`).
static HC_UP_LOB: ExternalOp = ExternalOp {
    name: "hc_up_lob",
    cpu: cpu_hc_up_lob,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_hc_up_lob),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Streams the kernel takes.
const HC: i64 = 4;

/// Mixed columns per CTA: `n_embd` must be a multiple.
const ROWS: i64 = 16;

/// Values per Q8_0 block and per scale of the quantized `lo`.
const GROUP: usize = 32;

/// Largest low rank the kernel takes (16 blocks).
const MAX_RANK: i64 = 512;

/// Fewest tokens [`fits`] takes. The kernel is ggml's bits from 9 tokens (below, ggml-cuda runs
/// the up matmul as MMVQ, its own sums), but an external op splits the step's CUDA graph: on
/// decode and verify steps (up to 16 sequences x 9 tokens with the GB10's default draft depth
/// of 8) the extra segments cost more than the op saves (GB10, `--deterministic` 9-token verify
/// steps: +0.5 ms per token). Prompt steps are far larger.
pub(super) const MIN_TOKENS: i64 = 256;

/// Whether graphs built from now on may use [`up_mix`] (`legion serve --hc-up-mix-ggml` turns
/// it off for comparisons).
static ON: AtomicBool = AtomicBool::new(true);

/// Whether graphs built from now on may use [`up_mix`] with BF16 `up` weights (on by default;
/// `legion serve --no-hc-up-mix-bf16` keeps ggml's two ops for them).
static BF16_ON: AtomicBool = AtomicBool::new(true);

/// Largest low rank the BF16 kernel takes (its `up` rows staged in 48 KiB of shared memory).
const MAX_RANK_BF16: i64 = 368;

/// The BF16 kernel launches run with ([`force_kernel`]).
static KERNEL: AtomicI32 = AtomicI32::new(0);

/// Forces the BF16 up-mix's kernel for the launches from now on (`legion hc-up-mix-bench`): 0
/// the default (`up_mix_bf16_reg` at rank 320 or 256 and 512 tokens or more, else
/// `up_mix_bf16`), 1 `up_mix_bf16`, 2 `up_mix_bf16_reg` at any token count, 2 + 100 R its runs of R tiles a CTA
/// (`src/cuda/hc_up_mix.cu`). Every kernel adds the same products in the same order, so the
/// same bits.
#[doc(hidden)]
pub fn force_kernel(kernel: i32) {
    KERNEL.store(kernel, Ordering::Relaxed);
}

/// Whether `up_mix_bf16_reg` copies `lo` through L1 (#1176 r43, on by default on compute
/// capability 12.x, the GB10, where it was measured; L2 only elsewhere; kernel codes
/// [`force_kernel`] forces plus 1000 copy it through L2 only, plus 2000 through L1 on any GPU).
/// `LEGION_DEBUG_HC_UP_MIX_L1=0`: L2 only, `=1`: through L1 on any GPU (#1213 round 30), for
/// A/B runs; the offset [`l1_offset`] gives. The same bits either way.
#[cfg(feature = "cuda")]
fn l1() -> i32 {
    static ON: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ON.get_or_init(|| l1_offset(std::env::var("LEGION_DEBUG_HC_UP_MIX_L1").ok().as_deref()))
}

/// The kernel code offset a `LEGION_DEBUG_HC_UP_MIX_L1` value asks for: 1000 for `0` (L2
/// only), 2000 for `1` (through L1 on any GPU), else 0 (the device's default).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn l1_offset(v: Option<&str>) -> i32 {
    match v {
        Some("0") => 1000,
        Some("1") => 2000,
        _ => 0,
    }
}

/// `up_mix_bf16_reg`'s options (#1183, `src/cuda/hc_up_mix.cu`'s `REG_*`): the same products in
/// the same order and the same mix with any of them, so the same bits. The streams prefetched
/// into L2 two tiles ahead instead of one.
pub const REG_PD2: i32 = 1;
/// The mix's operands of a tile (stream values, scales, lazy streams' inputs) copied into shared
/// memory by `cp.async` while the tile's matmul runs, instead of loaded from L2 after it.
pub const REG_XS: i32 = 2;
/// `lo`'s B fragments loaded with one `ldmatrix.x4` per K step instead of four 32-bit shared
/// loads (the same words in the same registers).
pub const REG_LD: i32 = 4;
/// The L2 prefetch going on past a CTA's run into the next run's first tiles.
pub const REG_CROSS: i32 = 8;
/// Every option bit.
pub const REG_ALL: i32 = REG_PD2 | REG_XS | REG_LD | REG_CROSS;
/// The options on by default: `ldmatrix.x4` and the mix's operands staged in shared memory
/// (`legion serve --no-hc-up-mix-ldmatrix` and `--no-hc-up-mix-stage` turn them off; together
/// 1-12% faster than neither on one GB10, by mode). The prefetch options stay off: both were
/// slower there.
pub const DEFAULT_REG_OPTS: i32 = REG_LD | REG_XS;

/// The options the launches run with ([`set_up_mix_ldmatrix`], [`set_up_mix_stage`]).
static REG_OPTS: AtomicI32 = AtomicI32::new(DEFAULT_REG_OPTS);

/// The options [`force_reg_opts`] forces, or -1.
static FORCED_REG_OPTS: AtomicI32 = AtomicI32::new(-1);

/// Sets option `bit` of the configured ones on or off.
fn set_reg_opt(bit: i32, on: bool) {
    if on {
        REG_OPTS.fetch_or(bit, Ordering::Relaxed);
    } else {
        REG_OPTS.fetch_and(!bit, Ordering::Relaxed);
    }
}

/// Sets whether `up_mix_bf16_reg` loads `lo`'s B fragments with `ldmatrix.x4` (on by default;
/// the same bits either way).
pub fn set_up_mix_ldmatrix(on: bool) {
    set_reg_opt(REG_LD, on);
}

/// Sets whether `up_mix_bf16_reg` stages each tile's mix operands in shared memory while its
/// matmul runs ([`REG_XS`]; on by default; the same bits either way).
pub fn set_up_mix_stage(on: bool) {
    set_reg_opt(REG_XS, on);
}

/// Forces `up_mix_bf16_reg`'s options ([`REG_ALL`] bits) for the launches from now on
/// (`legion hc-up-mix-bench`, tests); `None` goes back to the configured ones.
#[doc(hidden)]
pub fn force_reg_opts(opts: Option<i32>) {
    FORCED_REG_OPTS.store(opts.map_or(-1, |o| o & REG_ALL), Ordering::Relaxed);
}

/// The options launches run with now: forced ([`force_reg_opts`]) or configured.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn reg_opts() -> i32 {
    match FORCED_REG_OPTS.load(Ordering::Relaxed) {
        o if o >= 0 => o,
        _ => REG_OPTS.load(Ordering::Relaxed),
    }
}

/// Sets whether graphs built from now on run the mixer's up matmul and gated mix as one op for
/// BF16 `up` weights where it fits (on by default; [`set_up_mix`] off turns it off too); `false`
/// keeps ggml's cuBLAS `mul_mat` and `hc_pre`.
pub fn set_up_mix_bf16(on: bool) {
    BF16_ON.store(on, Ordering::Relaxed);
}

/// Whether graphs built from now on may use [`up_mix_rebuilt`] (`legion serve --hc-xn-written`
/// turns it off for comparisons).
static REBUILD: AtomicBool = AtomicBool::new(true);

/// Sets whether graphs built from now on have the norm write the streams' scales instead of
/// `xn` where [`up_mix`] follows and rebuild `xn` there (on by default); `false` keeps `xn`
/// written and read.
pub fn set_rebuild(on: bool) {
    REBUILD.store(on, Ordering::Relaxed);
}

/// See [`set_rebuild`].
pub(super) fn rebuild() -> bool {
    REBUILD.load(Ordering::Relaxed)
}

/// The engine's GPU's streaming multiprocessors when it is one the op is chosen for (compute
/// capability 12.x), else 0; set when the engine loads ([`set_gpu`]).
static GPU_SMS: AtomicI32 = AtomicI32::new(0);

/// Sets whether graphs built from now on run the mixer's up matmul and gated mix as one op where
/// it fits (on by default); `false` keeps ggml's `mul_mat` and `hc_pre`.
pub fn set_up_mix(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The engine's GPU: [`up_mix`] is used on compute capability 12.x (`cc_major`: GB10) with
/// `sms` streaming multiprocessors (what ggml-cuda's stream-k decomposition splits over).
pub fn set_gpu(cc_major: Option<i32>, sms: i32) {
    GPU_SMS.store(
        if cc_major == Some(12) { sms.max(0) } else { 0 },
        Ordering::Relaxed,
    );
}

/// The SMs of `up`'s GPU where the op is chosen for it (compute capability 12.x), else 0: asked
/// once per device (a box may hold GPUs of different architectures, #1201), whose SM count the
/// split is planned for; the engine's GPU's ([`set_gpu`]) where the weight names no device.
fn sms_for(up: Tensor<'_>) -> i32 {
    crate::hw::per_device::sms_if_cc12_on(up.cuda_device(), GPU_SMS.load(Ordering::Relaxed))
}

/// ggml-cuda's MMQ tile widths for a Q8_0 weight whose rows are a multiple of 128
/// (`mmq-config-ampere.cuh`, which Blackwell and Ampere take; no `fallback`).
const MMQ_J: [i64; 11] = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128];

/// Rows per MMQ tile (`I`).
const MMQ_I: i64 = 128;

/// Q8_0 blocks per MMQ K iteration (`MMQ_ITER_K / QK8_0`).
const MMQ_BLOCKS_PER_ITER: i64 = 8;

/// Whether ggml-cuda's MMQ of a Q8_0 weight of `rows` rows of `k` values times `n` columns,
/// on a GPU with `sms` multiprocessors, computes every output tile in one CTA, from the first
/// K block to the last: then each output is MMQ's sum in K order, as [`up_mix`] computes it.
/// It mirrors `ggml_cuda_mul_mat_q` (the tile width) and `launch_mul_mat_q` (stream-k: one CTA
/// per tile when the tiles fill the waves to 90%, else `sms` CTAs splitting the tiles' K
/// blocks evenly, each share's start moved back to its K iteration's start; a tile is whole
/// when no share starts inside it).
pub(super) fn mmq_whole_tiles(rows: i64, k: i64, n: i64, sms: i64) -> bool {
    if rows % MMQ_I != 0 || k % GROUP as i64 != 0 || n < 1 || sms < 1 {
        return false;
    }
    // ggml takes the first width with the fewest column tiles.
    let mut best = i64::MAX;
    for j in MMQ_J {
        best = best.min((n + j - 1) / j);
    }
    let ntiles = best * (rows / MMQ_I);
    let waves = (ntiles + sms - 1) / sms;
    if 100 * ntiles / (sms * waves) >= 90 {
        return true;
    }
    let per_tile = k / GROUP as i64;
    let total = ntiles * per_tile;
    (1..sms).all(|b| {
        let kbc = b * total / sms;
        let kbc = kbc - (kbc % per_tile) % MMQ_BLOCKS_PER_ITER;
        kbc % per_tile == 0
    })
}

/// Whether [`up_mix`] takes the mixer's `up` (Q8_0 or BF16 `[rank, hc · e]`) times `lo` (F32
/// `[rank, n]`) mixed with `xn` (F32 `[hc · e, n]`): switched on, a 12.x GPU ([`set_gpu`]), 4
/// streams, an `up` in one device's memory, contiguous F32 operands, at least [`MIN_TOKENS`]
/// tokens and, for Q8_0, a step size whose MMQ ggml computes in whole tiles
/// ([`mmq_whole_tiles`]; BF16: [`fits_up_bf16`]).
pub(super) fn fits(up: Tensor<'_>, lo: Tensor<'_>, xn: Tensor<'_>, hc: i64) -> bool {
    let [rank, rows, _, _] = up.ne();
    let n = lo.ne()[1];
    (fits_up(up, n, hc) || fits_up_bf16(up, n, hc))
        && lo.ty() == types::F32
        && lo.ne() == [rank, n, 1, 1]
        && lo.is_contiguous()
        && xn.ty() == types::F32
        && xn.ne() == [rows, n, 1, 1]
        && xn.is_contiguous()
}

/// The part of [`fits`] about `up` and the step's `n` tokens, before `lo` and `xn` exist (as
/// [`up_mix_rebuilt`] needs to know before the norm runs).
pub(super) fn fits_up(up: Tensor<'_>, n: i64, hc: i64) -> bool {
    let sms = sms_for(up) as i64;
    let [rank, rows, u2, u3] = up.ne();
    let e = rows / hc.max(1);
    ON.load(Ordering::Relaxed)
        && sms > 0
        && cfg!(feature = "cuda")
        && hc == HC
        && up.ty() == types::Q8_0
        && u2 == 1
        && u3 == 1
        && up.is_contiguous()
        && !up.is_host()
        && !up.is_meta()
        && rank % GROUP as i64 == 0
        && (GROUP as i64..=MAX_RANK).contains(&rank)
        && rows == hc * e
        && e % ROWS == 0
        && n >= MIN_TOKENS
        && mmq_whole_tiles(rows, rank, n, sms)
}

/// The part of [`fits`] for a BF16 `up` (the NVFP4 checkpoints, #836): switched on (both
/// switches), a 12.x GPU, 4 streams, contiguous rows of a multiple of 16 values up to
/// [`MAX_RANK_BF16`] in one device's memory, and at least [`MIN_TOKENS`] tokens. ggml runs this
/// matmul on cuBLAS, whose GEMM at the mixer's shape (K = rank, at most a few hundred, and
/// `hc · e` rows) computes each output tile in one CTA, the products in K order: the sums the
/// kernel adds.
pub(super) fn fits_up_bf16(up: Tensor<'_>, n: i64, hc: i64) -> bool {
    let sms = sms_for(up);
    let [rank, rows, u2, u3] = up.ne();
    let e = rows / hc.max(1);
    ON.load(Ordering::Relaxed)
        && BF16_ON.load(Ordering::Relaxed)
        && sms > 0
        && cfg!(feature = "cuda")
        && hc == HC
        && up.ty() == types::BF16
        && u2 == 1
        && u3 == 1
        && up.is_contiguous()
        && !up.is_host()
        && !up.is_meta()
        && rank % 16 == 0
        && (16..=MAX_RANK_BF16).contains(&rank)
        && rows == hc * e
        && e % ROWS == 0
        && n >= MIN_TOKENS
        // The kernel stages the rows 16 bytes at a time.
        // SAFETY: a live tensor; reads a field.
        && unsafe { (*up.raw()).data as usize }.is_multiple_of(16)
}

/// Where [`up_mix`]'s parts sit in its F32 node, in bytes: `[mixed | lq | ld]`, the scratch
/// parts 256 bytes aligned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Layout {
    /// `lo`'s quants, `[rank / 32][n][32]` int8.
    pub lq: usize,
    /// `lo`'s scales, `[rank / 32][n]` F32.
    pub ld: usize,
    /// The node's size in floats.
    pub floats: usize,
}

impl Layout {
    pub(super) fn new(e: usize, rank: usize, n: usize) -> Self {
        let lq = (e * n * 4).next_multiple_of(256);
        let ld = (lq + rank * n).next_multiple_of(256);
        Layout {
            lq,
            ld,
            floats: (ld + rank / GROUP * n * 4).div_ceil(4),
        }
    }
}

/// `mixed = scale · Σ_c xn[c] · sigmoid(gate[c])` with `gate = mul_mat(up, lo)` (F32 `[e, n]`),
/// as ggml's `mul_mat` and `hc_pre_gated(xn, gate, scale)` compute it: `up` Q8_0 or BF16
/// `[rank, hc · e]`, `lo` F32 `[rank, n]`, `xn` F32 `[hc · e, n]`, both contiguous (see [`fits`]).
pub(super) fn up_mix<'a>(
    ctx: &'a Context,
    up: Tensor<'a>,
    lo: Tensor<'a>,
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let [rank, rows, _, _] = up.ne();
    let n = lo.ne()[1];
    let e = rows / hc;
    let bf16 = up.ty() == types::BF16;
    assert!(up.ty() == types::Q8_0 || bf16, "hc_up_mix: Q8_0 or BF16 up");
    assert_eq!(rows, hc * e, "hc_up_mix: up rows");
    let k_unit = if bf16 { 16 } else { GROUP as i64 };
    assert_eq!(rank % k_unit, 0, "hc_up_mix: rank");
    assert_eq!(lo.ne(), [rank, n, 1, 1], "hc_up_mix: lo");
    assert_eq!(xn.ne(), [rows, n, 1, 1], "hc_up_mix: xn");
    for t in [lo, xn] {
        assert_eq!(t.ty(), types::F32, "hc_up_mix: F32 operands");
        assert!(t.is_contiguous(), "hc_up_mix: contiguous operands");
    }
    if bf16 {
        // ggml's two nodes' places: the gate's for `lo` as BF16, then `[e, n]` (see HC_UP_LOB).
        let lob = ctx.external(&HC_UP_LOB, types::F32, [rows, n, 1, 1], &[lo]);
        return ctx.external_with(
            &HC_UP_MIX,
            types::F32,
            [e, n, 1, 1],
            &[up, lob, xn],
            &[scale.to_bits() as i32, hc as i32],
        );
    }
    node(ctx, &[up, lo, xn], e, rank, n, hc, scale)
}

/// Where `lo` as BF16 (`rank · n` values) sits in its `hc_up_lob` node of `node_bytes` bytes:
/// at the node's end, 256-byte aligned. The node has the gate's size (see [`HC_UP_LOB`]), far
/// more than `lo` needs; whatever the allocator puts first in its memory once the mix has run
/// (usually the BF16 copy of the mixed values, the next node) then shares none of it with the
/// part the mix reads, so the mix may write that copy itself (#1183, [`mix_cast_reads`]).
pub(super) fn lob_offset(node_bytes: usize, rank: usize, n: usize) -> usize {
    (node_bytes - rank * n * 2) / 256 * 256
}

/// The BF16 `lo` of the `hc_up_lob` node `lob` ([`lob_offset`]).
///
/// # Safety
/// `lob` is a node made by [`up_mix`] or [`up_mix_rebuilt`] with memory; `rank` and `n` its
/// `lo`'s.
pub(super) unsafe fn lob_data(lob: &ffi::ggml_tensor, rank: usize, n: usize) -> *mut u16 {
    // SAFETY: the caller's; the offset stays within the node.
    unsafe {
        let bytes = ffi::ggml_nbytes(lob);
        (lob.data as *mut u8).add(lob_offset(bytes, rank, n)) as *mut u16
    }
}

/// For an `hc_up_lob` node with memory (the BF16 form of [`up_mix`] and [`up_mix_rebuilt`]):
/// its F32 `lo` (the source it rounds) and the bytes of the node holding `lo` as BF16, the part
/// its mix reads, `(start, end)`. `None` for any other node.
///
/// # Safety
/// `node` is a valid tensor; its sources valid tensors.
pub(crate) unsafe fn up_lob(
    node: *const ffi::ggml_tensor,
) -> Option<(*mut ffi::ggml_tensor, (usize, usize))> {
    // SAFETY: the caller's.
    unsafe {
        if !crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &HC_UP_LOB))
            || (*node).data.is_null()
            || (*node).src[0].is_null()
        {
            return None;
        }
        let lo = (*node).src[0];
        let (rank, n) = ((*lo).ne[0] as usize, (*lo).ne[1] as usize);
        let at = lob_data(&*node, rank, n) as usize;
        Some((lo, (at, at + rank * n * 2)))
    }
}

/// For a BF16 mix node (`up_mix` or `up_mix_rebuilt` with a BF16 `up`) that writes no BF16
/// copy yet: the bytes it reads (`up`, the part of its `hc_up_lob` node holding `lo`, `xn` or
/// the streams, and the scales and gamma), as `(start, end)` ranges. `None` for any other
/// node. The node fusion asks it before the mix writes a cast's values ([`set_mix_cast`]).
///
/// # Safety
/// `node` is a valid tensor of an allocated graph; its sources valid tensors.
pub(crate) unsafe fn mix_cast_reads(node: *const ffi::ggml_tensor) -> Option<Vec<(usize, usize)>> {
    // SAFETY: the caller's.
    unsafe {
        if (*node).src[MIX_CAST_SRC].is_null() {
            mix_reads(node)
        } else {
            None
        }
    }
}

/// For a BF16 mix node with a BF16 copy set before the graph was planned again (the early cast
/// of [`crate::model::core::node_fuse::fold`], #1183): that copy and the bytes the node reads
/// ([`mix_cast_reads`]'s ranges). `None` for any other node.
///
/// # Safety
/// As [`mix_cast_reads`].
pub(crate) unsafe fn mix_cast_set(
    node: *const ffi::ggml_tensor,
) -> Option<(*mut ffi::ggml_tensor, Vec<(usize, usize)>)> {
    // SAFETY: the caller's.
    unsafe {
        let cast = (*node).src[MIX_CAST_SRC];
        if cast.is_null() {
            return None;
        }
        mix_reads(node).map(|r| (cast, r))
    }
}

/// [`mix_cast_reads`] whether or not the node has a copy set.
///
/// # Safety
/// As [`mix_cast_reads`].
unsafe fn mix_reads(node: *const ffi::ggml_tensor) -> Option<Vec<(usize, usize)>> {
    // SAFETY: the caller's.
    unsafe {
        let op = crate::ggml::op_of(node)?;
        let t = &*node;
        if !std::ptr::eq(op, &HC_UP_MIX)
            || t.src[0].is_null()
            || (*t.src[0]).type_ != types::BF16
            || t.src[1].is_null()
            || t.src[2].is_null()
            || t.data.is_null()
        {
            return None;
        }
        let lob = &*t.src[1];
        let lo = &*lob.src[0];
        let (rank, n) = (lo.ne[0] as usize, lo.ne[1] as usize);
        let whole = |s: *const ffi::ggml_tensor| {
            let p = (*s).data as usize;
            (p, p + ffi::ggml_nbytes(s))
        };
        let l = lob_data(lob, rank, n) as usize;
        let mut reads = vec![whole(t.src[0]), (l, l + rank * n * 2)];
        // (src[5] is the cast; 6 and 7 the lazy streams' inputs, `set_lazy_streams`.)
        for &s in t.src[2..5]
            .iter()
            .chain(&t.src[LAZY_OUT_SRC..=LAZY_INJ_SRC])
        {
            if !s.is_null() {
                reads.push(whole(s));
            }
        }
        Some(reads)
    }
}

/// What one up-mix node reads and writes, per token, as it will run (for the node fusion's
/// audit log, #1183).
pub(crate) struct MixAudit {
    /// Tokens of the step.
    pub n: i64,
    /// The input form, as `legion hc-up-mix-bench` names its modes: `s16` (BF16 streams),
    /// `f32` (F32 streams), `pre` (F32 streams made from the block's output, lazy), `xn` (the
    /// F32 normed streams), `q8` (a Q8_0 `up`, `xn` or streams).
    pub mode: &'static str,
    /// What it reads: (what, bytes a token). The weights (read once a call) are left out.
    pub reads: Vec<(&'static str, usize)>,
    /// What it writes: (what, bytes a token, the tensor whose readers read it; null when not
    /// written).
    pub writes: Vec<(&'static str, usize, *mut ffi::ggml_tensor)>,
    /// The `hc_up_lob` node holding `lo` as BF16 (null for a Q8_0 `up`).
    pub lob: *mut ffi::ggml_tensor,
}

/// [`MixAudit`] of `node`, an up-mix node of an allocated graph after the node fusion; `None`
/// for any other node.
///
/// # Safety
/// `node` is a valid tensor; its sources valid tensors.
pub(crate) unsafe fn audit(node: *mut ffi::ggml_tensor) -> Option<MixAudit> {
    // SAFETY: the caller's.
    unsafe {
        if !crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &HC_UP_MIX)) {
            return None;
        }
        let t = &*node;
        let (up, x) = (&*t.src[0], &*t.src[2]);
        let params = crate::ggml::external_params(t);
        let hc = params[1] as usize;
        let rows = up.ne[1] as usize;
        let n = (*lo_of(up, &*t.src[1])).ne[1];
        let (rank, e) = (up.ne[0] as usize, rows / hc);
        let up_bf16 = up.type_ == types::BF16;
        let rebuilt = !t.src[3].is_null();
        let lazy = !t.src[LAZY_OUT_SRC].is_null();
        let x16 = x.type_ == types::BF16;
        let mode = match (up_bf16, rebuilt, lazy, x16) {
            (false, ..) => "q8",
            (true, false, ..) => "xn",
            (true, true, true, _) => "pre",
            (true, true, false, true) => "s16",
            (true, true, false, false) => "f32",
        };
        let mut reads = Vec::new();
        if rebuilt {
            reads.push((
                if x16 { "streams BF16" } else { "streams F32" },
                rows * if x16 { 2 } else { 4 },
            ));
            reads.push(("norm scales F32", hc * 4));
        } else {
            reads.push(("xn F32", rows * 4));
        }
        if lazy {
            reads.push(("block output F32", e * 4));
            reads.push(("inject weights F32", hc * 4));
        }
        reads.push(if up_bf16 {
            ("lo BF16", rank * 2)
        } else {
            ("lo F32", rank * 4)
        });
        let skip_f32 = params[P_SKIP_F32] != 0 || params[P_BY_EXCHANGE] != 0;
        let mut writes = vec![(
            "mixed F32",
            if skip_f32 { 0 } else { e * 4 },
            if skip_f32 { std::ptr::null_mut() } else { node },
        )];
        let cast = t.src[MIX_CAST_SRC];
        if !cast.is_null() {
            writes.push(("mixed BF16", e * 2, cast));
        }
        let lob = if up_bf16 {
            t.src[1]
        } else {
            std::ptr::null_mut()
        };
        Some(MixAudit {
            n,
            mode,
            reads,
            writes,
            lob,
        })
    }
}

/// Whether `t` is a mix node with a BF16 `up` ([`up_mix`], [`up_mix_rebuilt`]), whose BF16
/// cast the node fusion lets it write itself ([`mix_cast_reads`]); for graph builds.
pub(crate) fn is_bf16_mix(t: Tensor<'_>) -> bool {
    // SAFETY: a live tensor of a graph being built; its sources are valid tensors or null.
    unsafe {
        let node = t.raw();
        crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &HC_UP_MIX))
            && !(*node).src[0].is_null()
            && (*(*node).src[0]).type_ == types::BF16
    }
}

/// The source slot of a BF16 mix node's BF16 copy ([`set_mix_cast`]).
const MIX_CAST_SRC: usize = 5;

/// The parameter of a BF16 mix node set when it does not write the F32 mixed values.
const P_SKIP_F32: usize = 2;

/// The parameter of a BF16 mix node that the all-gather reading it sets ([`set_by_exchange`]).
const P_BY_EXCHANGE: usize = 3;

/// Leaves the BF16 mix node `node` ([`mix_cast_reads`]) to the all-gather that alone reads it
/// (#1176, [`crate::tp_net::seq_par::take_mix`]): on CUDA the node launches nothing, and the
/// exchange runs the mix itself ([`launch_mix`]), its values rounded to BF16 straight into the
/// send buffer. The CPU op computes the node as before.
///
/// # Safety
/// As [`crate::ggml::make_external`]: a valid mix node of an allocated graph that has not run.
pub(crate) unsafe fn set_by_exchange(node: *mut ffi::ggml_tensor) {
    // SAFETY: the caller's.
    unsafe { crate::ggml::set_external_param(node, P_BY_EXCHANGE, 1) };
}

/// Makes the BF16 mix node `node` ([`mix_cast_reads`]) also write its mixed values rounded to
/// BF16 into `cast` (contiguous BF16, as many values), as ggml's F32 -> BF16 copy rounds them
/// (#1183); with `skip_f32`, not the F32 values themselves (nothing reads them).
///
/// # Safety
/// As [`crate::ggml::make_external`]: valid nodes of an allocated graph that has not run.
pub(crate) unsafe fn set_mix_cast(
    node: *mut ffi::ggml_tensor,
    cast: *mut ffi::ggml_tensor,
    skip_f32: bool,
) {
    // SAFETY: the caller's.
    unsafe {
        (*node).src[MIX_CAST_SRC] = cast;
        crate::ggml::set_external_param(node, P_SKIP_F32, i32::from(skip_f32));
    }
}

/// The source slot of a lazy-streams mix node's block output ([`set_lazy_streams`]); its
/// inject weights are in the next.
const LAZY_OUT_SRC: usize = 6;
const LAZY_INJ_SRC: usize = 7;

/// Whether `node` is a mix node made by [`up_mix_rebuilt`] with a BF16 `up` and F32 streams
/// that does not make its streams yet ([`set_lazy_streams`], #1183).
///
/// # Safety
/// `node` is a valid tensor.
pub(crate) unsafe fn lazy_mix_target(node: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's; a mix node's sources are valid tensors.
    unsafe {
        if !crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &HC_UP_MIX)) {
            return false;
        }
        let t = &*node;
        !t.src[0].is_null()
            && (*t.src[0]).type_ == types::BF16
            && !t.src[2].is_null()
            && (*t.src[2]).type_ == types::F32
            && !t.src[3].is_null()
            && !t.src[4].is_null()
            && t.src[LAZY_OUT_SRC..].iter().all(|s| s.is_null())
    }
}

/// Makes the [`lazy_mix_target`] `node` read the streams before the attention block's
/// combine, `res` (F32 `[e, hc, n]`, contiguous), and make the new streams itself per value
/// as the norm did, `out · w + res` with `w = 2 sigmoid(inj / hc)` per stream (one FMA on
/// CUDA, the norm kernels' expressions, so the same bits): `out` the block's output (F32
/// `[e, n]`, rows contiguous), `inj` the norm's inject weights for it (F32 `[hc, n]`, rows
/// contiguous). Lazy streams (#1183): that norm then need not write the new streams.
///
/// # Safety
/// As [`crate::ggml::make_external`]: valid nodes of an allocated graph that has not run.
pub(crate) unsafe fn set_lazy_streams(
    node: *mut ffi::ggml_tensor,
    res: *mut ffi::ggml_tensor,
    out: *mut ffi::ggml_tensor,
    inj: *mut ffi::ggml_tensor,
) {
    // SAFETY: the caller's.
    unsafe {
        (*node).src[2] = res;
        (*node).src[LAZY_OUT_SRC] = out;
        (*node).src[LAZY_INJ_SRC] = inj;
    }
}

/// The F32 `lo` (`[rank, n]`) a BF16 mix node reads: its `lob` node's source.
///
/// # Safety
/// `lo` is a node's `src[1]`, made by [`up_mix`].
unsafe fn lo_of(up: &ffi::ggml_tensor, lo: &ffi::ggml_tensor) -> *const ffi::ggml_tensor {
    if up.type_ == types::BF16 {
        lo.src[0]
    } else {
        lo
    }
}

unsafe fn cpu_hc_up_lob(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `up_mix`: src[0] F32 `[rank, n]` contiguous, dst at least
    // `rank · n` BF16 values, host memory.
    unsafe {
        let lo = &*dst.src[0];
        let m = ffi::ggml_nelements(lo) as usize;
        let y = lob_data(dst, lo.ne[0] as usize, lo.ne[1] as usize);
        let x = lo.data as *const f32;
        for i in (ith..m).step_by(nth) {
            *y.add(i) = crate::model::nvfp4_mm::bf16_bits(*x.add(i));
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_hc_up_lob(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `up_mix`, device tensors of the stream's device.
    unsafe {
        let lo = &*dst.src[0];
        let mut p = HcUpMix::empty();
        p.lo = lo.data as *const f32;
        (p.rank, p.n) = (lo.ne[0] as i32, lo.ne[1] as i32);
        p.lob = lob_data(dst, lo.ne[0] as usize, lo.ne[1] as usize);
        match legion_hc_up_lob_launch(&p, stream) {
            0 => Ok(()),
            e => Err(format!("hc_up_lob: error {e}")),
        }
    }
}

/// [`up_mix`] with `xn` rebuilt from what [`super::hc_norm::hc_post_norm_rebuilt`] writes in
/// its place, `xn = (res · scales) · gamma` per value as the norm computes it (the same bits):
/// `res` the new streams (F32 `[e, hc, n]`), `scales` each stream's norm scale (F32 `[hc, n]`),
/// `gamma` the norm's weight (F32 `[e · hc]`), all contiguous. Saves the norm writing `xn` and
/// this op reading it back: `res` is read instead (#526). `res` may also be BF16, the streams
/// of `legion serve --hc-streams-bf16` (#826) or, for a BF16 `up`, `--hc-bf16` (#1183): each
/// value is widened to F32 first.
#[allow(clippy::too_many_arguments)]
pub(super) fn up_mix_rebuilt<'a>(
    ctx: &'a Context,
    up: Tensor<'a>,
    lo: Tensor<'a>,
    res: Tensor<'a>,
    scales: Tensor<'a>,
    gamma: Tensor<'a>,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let [rank, rows, _, _] = up.ne();
    let n = lo.ne()[1];
    let e = rows / hc;
    let bf16 = up.ty() == types::BF16;
    assert!(up.ty() == types::Q8_0 || bf16, "hc_up_mix: Q8_0 or BF16 up");
    assert_eq!(rows, hc * e, "hc_up_mix: up rows");
    let k_unit = if bf16 { 16 } else { GROUP as i64 };
    assert_eq!(rank % k_unit, 0, "hc_up_mix: rank");
    assert_eq!(lo.ne(), [rank, n, 1, 1], "hc_up_mix: lo");
    assert_eq!(res.ne(), [e, hc, n, 1], "hc_up_mix: streams");
    assert_eq!(scales.ne(), [hc, n, 1, 1], "hc_up_mix: scales");
    assert_eq!(gamma.elements(), rows as usize, "hc_up_mix: gamma");
    assert!(
        res.ty() == types::F32 || res.ty() == types::BF16,
        "hc_up_mix: F32 or BF16 streams"
    );
    assert!(res.is_contiguous(), "hc_up_mix: contiguous operands");
    for t in [lo, scales, gamma] {
        assert_eq!(t.ty(), types::F32, "hc_up_mix: F32 operands");
        assert!(t.is_contiguous(), "hc_up_mix: contiguous operands");
    }
    if bf16 {
        // The two nodes of `up_mix`'s BF16 form, the mix node reading the streams, scales and
        // gamma in place of `xn`. `res` and the scales are views of the norm's node, as `xn`
        // is, so ggml's allocator frees and places every tensor as it does for `up_mix` (#836).
        // BF16 streams: `legion serve --hc-bf16` (#1183).
        let lob = ctx.external(&HC_UP_LOB, types::F32, [rows, n, 1, 1], &[lo]);
        return ctx.external_with(
            &HC_UP_MIX,
            types::F32,
            [e, n, 1, 1],
            &[up, lob, res, scales, gamma],
            &[scale.to_bits() as i32, hc as i32],
        );
    }
    node(ctx, &[up, lo, res, scales, gamma], e, rank, n, hc, scale)
}

/// The op's node for `src` (`[up, lo, xn]` or `[up, lo, res, scales, gamma]`) and its mixed
/// values' view.
fn node<'a>(
    ctx: &'a Context,
    src: &[Tensor<'a>],
    e: i64,
    rank: i64,
    n: i64,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let at = Layout::new(e as usize, rank as usize, n as usize);
    let node = ctx.external_with(
        &HC_UP_MIX,
        types::F32,
        [at.floats as i64, 1, 1, 1],
        src,
        &[scale.to_bits() as i32, hc as i32],
    );
    ctx.view_2d(node, [e, n], e as usize * 4, 0)
}

/// Quantizes the 32 values of `x` as ggml's `quantize_mmq_q8_1` does (scale `1 / (127 /
/// amax)`); an all-zero group gets scale 0 and quants 0, as on the GPU.
pub(super) fn quantize_group(x: &[f32], q: &mut [i8]) -> f32 {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d_inv = 127.0 / amax;
    for (o, v) in q.iter_mut().zip(x) {
        // NaN (an all-zero group) converts to 0.
        *o = (v * d_inv).round() as i8;
    }
    1.0 / d_inv
}

unsafe fn cpu_hc_up_mix(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `up_mix`, host tensors. The reference: MMQ's sums per block of 32
    // (integer products times both scales) in K order, then ggml's gated mix.
    unsafe {
        let (up, xn) = (&*dst.src[0], &*dst.src[2]);
        let lo = &*lo_of(up, &*dst.src[1]);
        let params = crate::ggml::external_params(dst);
        let scale = f32::from_bits(params[0] as u32);
        let hc = params[1] as usize;
        let (rank, rows) = (up.ne[0] as usize, up.ne[1] as usize);
        let n = lo.ne[1] as usize;
        let e = rows / hc;
        let nkb = rank / GROUP;
        let lop = lo.data as *const f32;
        // `xn`, or (`up_mix_rebuilt`) the streams with the scales and gamma to rebuild it from;
        // BF16 streams (#826) widened to F32.
        let xp = xn.data as *const f32;
        let x16 = (xn.type_ == types::BF16).then_some(xn.data as *const u16);
        let xv_at = |at: usize| match x16 {
            Some(p) => f32::from_bits(u32::from(*p.add(at)) << 16),
            None => *xp.add(at),
        };
        let rebuilt = rebuilt(dst).map(|(s, g)| ((*s).data as *const f32, (*g).data as *const f32));
        let out = dst.data as *mut f32;
        // block_q8_0: an F16 scale, 32 int8.
        const Q8_0: usize = 34;
        let up_bf16 = up.type_ == types::BF16;
        let bf16 = |b: u16| f32::from_bits(u32::from(b) << 16);
        // BF16: `lo` as BF16 from the `hc_up_lob` node (src[1]), as on CUDA. The F32 `lo` is
        // no source of this node: the allocator may have handed its memory on (to `dst`).
        let lob = if up_bf16 {
            lob_data(&*dst.src[1], rank, n) as *const u16
        } else {
            std::ptr::null()
        };
        // The node fusion's BF16 copy of the mixed values (#1183), and whether the F32 ones go.
        let mixedb = dst.src[MIX_CAST_SRC];
        let mixedb = (!mixedb.is_null()).then(|| (*mixedb).data as *mut u16);
        let skip_f32 = params[P_SKIP_F32] != 0;
        // Lazy streams (#1183): the attention block's output and its inject weights, combined
        // into the streams first as the norm's CPU code combines them.
        let lazy = (!dst.src[LAZY_OUT_SRC].is_null())
            .then(|| (&*dst.src[LAZY_OUT_SRC], &*dst.src[LAZY_INJ_SRC]));
        let mut q = vec![0i8; rank];
        let mut d = vec![0f32; nkb];
        let mut xb = vec![0f32; rank];
        let mut gate = vec![0f32; rows];
        for t in (ith..n).step_by(nth) {
            if up_bf16 {
                // ggml's cuBLAS path: `lo` rounded to BF16, F32 sums of the products in K order.
                for (k, o) in xb.iter_mut().enumerate() {
                    *o = bf16(*lob.add(t * rank + k));
                }
                for (r, g) in gate.iter_mut().enumerate() {
                    let row = (up.data as *const u8).add(r * up.nb[1]) as *const u16;
                    let mut sum = 0f32;
                    for (k, v) in xb.iter().enumerate() {
                        sum += bf16(row.add(k).read_unaligned()) * v;
                    }
                    *g = sum;
                }
            } else {
                let x = std::slice::from_raw_parts(lop.add(t * rank), rank);
                for b in 0..nkb {
                    d[b] = quantize_group(&x[b * GROUP..][..GROUP], &mut q[b * GROUP..][..GROUP]);
                }
                for (r, g) in gate.iter_mut().enumerate() {
                    let row = (up.data as *const u8).add(r * up.nb[1]);
                    let mut sum = 0f32;
                    for b in 0..nkb {
                        let wb = row.add(b * Q8_0);
                        let dw = ffi::ggml_fp16_to_fp32(u16::from_le_bytes([*wb, *wb.add(1)]));
                        let mut isum = 0i32;
                        for i in 0..GROUP {
                            isum += (*wb.add(2 + i) as i8 as i32) * q[b * GROUP + i] as i32;
                        }
                        sum += isum as f32 * dw * d[b];
                    }
                    *g = sum;
                }
            }
            let pre = lazy.map(|(o, j)| {
                let orow = (o.data as *const u8).add(t * o.nb[1]) as *const f32;
                let irow = (j.data as *const u8).add(t * j.nb[1]) as *const f32;
                let w: Vec<f32> = (0..hc)
                    .map(|c| {
                        let v = *irow.add(c) * (1.0 / hc as f32);
                        1.0 / (1.0 + (-v).exp()) * 2.0
                    })
                    .collect();
                (orow, w)
            });
            for i in 0..e {
                let mut sum = 0f32;
                for c in 0..hc {
                    let mut xv = xv_at(t * rows + c * e + i);
                    if let Some((orow, w)) = &pre {
                        xv = *orow.add(i) * w[c] + xv;
                    }
                    if let Some((sc, g)) = rebuilt {
                        xv = (xv * *sc.add(t * hc + c)) * *g.add(c * e + i);
                    }
                    sum += xv * (1.0 / (1.0 + (-gate[c * e + i]).exp()));
                }
                let v = scale * sum;
                if !skip_f32 {
                    *out.add(t * e + i) = v;
                }
                if let Some(b) = mixedb {
                    *b.add(t * e + i) = crate::model::nvfp4_mm::bf16_bits(v);
                }
            }
        }
    }
}

/// For a node made by [`up_mix_rebuilt`], its scales and gamma (`src[3]`, `src[4]`; `src[2]`
/// is then the streams); `None` for [`up_mix`]'s (`src[2]` is `xn`).
fn rebuilt(dst: &ffi::ggml_tensor) -> Option<(*const ffi::ggml_tensor, *const ffi::ggml_tensor)> {
    (!dst.src[3].is_null()).then(|| (dst.src[3] as *const _, dst.src[4] as *const _))
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct HcUpMix {
    up: *const u8,
    up_nb1: i64,
    lo: *const f32,
    xn: *const f32,
    mixed: *mut f32,
    lq: *mut i8,
    ld: *mut f32,
    e: i32,
    hc: i32,
    rank: i32,
    n: i32,
    scale: f32,
    /// Null, or (with `sc` and `g`) the streams `xn` is rebuilt from ([`up_mix_rebuilt`]).
    res: *const f32,
    sc: *const f32,
    g: *const f32,
    /// Nonzero: `res` holds BF16 values (#826).
    res_bf16: i32,
    /// Nonzero: `up` holds BF16 rows (#836); `lob` is then the scratch for `lo` as BF16.
    up_bf16: i32,
    lob: *mut u16,
    /// Nonzero: `lob` already holds `lo` as BF16 (the `hc_up_lob` node).
    lob_ready: i32,
    /// BF16 `up` only: null, or where the mixed values rounded to BF16 go ([`set_mix_cast`]).
    mixedb: *mut u16,
    /// Nonzero: the F32 mixed values are not written.
    skip_f32: i32,
    /// BF16 `up` only: the kernel ([`force_kernel`]; 0 the default).
    kernel: i32,
    /// Null, or (lazy streams, [`set_lazy_streams`]) the attention block's output and its
    /// inject weights, combined into `res` first, rows `pre_out_ld` / `pre_inj_ld` floats apart.
    pre_out: *const f32,
    pre_out_ld: i64,
    pre_inj: *const f32,
    pre_inj_ld: i64,
    /// BF16 `up`, `up_mix_bf16_reg` only: its options ([`REG_ALL`] bits).
    reg_opts: i32,
}

#[cfg(feature = "cuda")]
impl HcUpMix {
    fn empty() -> Self {
        HcUpMix {
            up: std::ptr::null(),
            up_nb1: 0,
            lo: std::ptr::null(),
            xn: std::ptr::null(),
            mixed: std::ptr::null_mut(),
            lq: std::ptr::null_mut(),
            ld: std::ptr::null_mut(),
            e: 0,
            hc: 0,
            rank: 0,
            n: 0,
            scale: 0.0,
            res: std::ptr::null(),
            sc: std::ptr::null(),
            g: std::ptr::null(),
            res_bf16: 0,
            up_bf16: 0,
            lob: std::ptr::null_mut(),
            lob_ready: 0,
            mixedb: std::ptr::null_mut(),
            skip_f32: 0,
            kernel: 0,
            pre_out: std::ptr::null(),
            pre_out_ld: 0,
            pre_inj: std::ptr::null(),
            pre_inj_ld: 0,
            reg_opts: 0,
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_up_mix_launch(p: *const HcUpMix, stream: *mut c_void) -> i32;
    fn legion_hc_up_lob_launch(p: *const HcUpMix, stream: *mut c_void) -> i32;
    fn legion_hc_up_mix_last_kernel() -> i32;
    fn legion_hc_up_mix_last_opts() -> i32;
}

/// The BF16 up-mix kernel the last launch ran, numbered as [`force_kernel`] numbers them (0: none
/// yet, or no CUDA build).
#[doc(hidden)]
pub fn last_kernel() -> i32 {
    #[cfg(feature = "cuda")]
    {
        // SAFETY: reads an atomic.
        unsafe { legion_hc_up_mix_last_kernel() }
    }
    #[cfg(not(feature = "cuda"))]
    0
}

/// The `up_mix_bf16_reg` options ([`REG_ALL`] bits) the last BF16 launch ran with: [`REG_XS`]
/// dropped where the streams are not 16-byte aligned or two CTAs an SM do not fit with it, 0
/// after an `up_mix_bf16` launch (or no CUDA build).
#[doc(hidden)]
pub fn last_reg_opts() -> i32 {
    #[cfg(feature = "cuda")]
    {
        // SAFETY: reads an atomic.
        unsafe { legion_hc_up_mix_last_opts() }
    }
    #[cfg(not(feature = "cuda"))]
    0
}

#[cfg(feature = "cuda")]
unsafe fn cuda_hc_up_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // The all-gather reading it runs it ([`set_by_exchange`]).
    if crate::ggml::external_params(dst)[P_BY_EXCHANGE] != 0 {
        return Ok(());
    }
    // SAFETY: the caller's.
    unsafe { launch_mix(dst, None, stream) }
}

/// Runs the mix node `dst` on `stream`: as the node itself (`out16` `None`), or, for the
/// all-gather that took it over ([`set_by_exchange`], #1176), a BF16 mix with its values rounded
/// to BF16 at the device address `out16` only (`[e, n]` contiguous: the gather's send buffer),
/// as [`set_mix_cast`]'s copy rounds them, the F32 values not written.
///
/// # Safety
/// `dst` is a mix node of an allocated graph whose sources hold their values, device tensors
/// of the stream's device; `out16` device-writable for the node's values.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn launch_mix(
    dst: &ffi::ggml_tensor,
    out16: Option<u64>,
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `up_mix`, device tensors of the stream's device.
    unsafe {
        let (up, xn) = (&*dst.src[0], &*dst.src[2]);
        let lo = &*lo_of(up, &*dst.src[1]);
        let params = crate::ggml::external_params(dst);
        let hc = params[1];
        let (rank, rows, n) = (up.ne[0], up.ne[1], lo.ne[1]);
        let e = rows / hc as i64;
        let up_bf16 = up.type_ == types::BF16;
        let at = Layout::new(e as usize, rank as usize, n as usize);
        let base = dst.data as *mut u8;
        let null = std::ptr::null::<f32>();
        let (res, sc, g) = match rebuilt(dst) {
            Some((s, g)) => (
                xn.data as *const f32,
                (*s).data as *const f32,
                (*g).data as *const f32,
            ),
            None => (null, null, null),
        };
        let mut p = HcUpMix {
            up: up.data as *const u8,
            up_nb1: up.nb[1] as i64,
            lo: lo.data as *const f32,
            xn: if res.is_null() {
                xn.data as *const f32
            } else {
                null
            },
            mixed: dst.data as *mut f32,
            // Unused for BF16 (the node is the mixed values only).
            lq: if up_bf16 {
                std::ptr::null_mut()
            } else {
                base.add(at.lq) as *mut i8
            },
            ld: if up_bf16 {
                std::ptr::null_mut()
            } else {
                base.add(at.ld) as *mut f32
            },
            e: e as i32,
            hc,
            rank: rank as i32,
            n: n as i32,
            scale: f32::from_bits(params[0] as u32),
            res,
            sc,
            g,
            res_bf16: i32::from(!res.is_null() && xn.type_ == types::BF16),
            up_bf16: i32::from(up_bf16),
            // BF16: the `hc_up_lob` node (src[1]) holds `lo` as BF16 already.
            lob: if up_bf16 {
                lob_data(&*dst.src[1], rank as usize, n as usize)
            } else {
                std::ptr::null_mut()
            },
            lob_ready: i32::from(up_bf16),
            // The node fusion's BF16 copy of the mixed values, if it made one (#1183).
            mixedb: match dst.src[MIX_CAST_SRC] {
                c if c.is_null() => std::ptr::null_mut(),
                c => (*c).data as *mut u16,
            },
            skip_f32: params[P_SKIP_F32],
            kernel: KERNEL.load(Ordering::Relaxed) + l1(),
            pre_out: std::ptr::null(),
            pre_out_ld: 0,
            pre_inj: std::ptr::null(),
            pre_inj_ld: 0,
            reg_opts: reg_opts(),
        };
        if let Some(a) = out16 {
            if !up_bf16 {
                return Err("hc_up_mix: only a BF16 mix writes for an exchange".into());
            }
            p.mixedb = a as *mut u16;
            p.skip_f32 = 1;
        }
        // Lazy streams (#1183, `set_lazy_streams`).
        if !dst.src[LAZY_OUT_SRC].is_null() {
            let (o, j) = (&*dst.src[LAZY_OUT_SRC], &*dst.src[LAZY_INJ_SRC]);
            p.pre_out = o.data as *const f32;
            p.pre_out_ld = (o.nb[1] / 4) as i64;
            p.pre_inj = j.data as *const f32;
            p.pre_inj_ld = (j.nb[1] / 4) as i64;
        }
        match legion_hc_up_mix_launch(&p, stream) {
            0 => Ok(()),
            e => Err(format!("hc_up_mix: error {e}")),
        }
    }
}

pub mod bench;

#[cfg(test)]
mod tests;
