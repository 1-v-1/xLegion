//! qwen4exp's hyper-connection mixer chain on a GPU without ggml-cuda's elementwise ops
//! (`src/cuda/hc_chain.cu`, #836: all compute in Legion kernels):
//!
//! - [`lo_act`]: the low-rank gate's `silu(scale(lo, 1/hc))` in every mixer's tail, one kernel in
//!   place of ggml's two (both in place on `lo` there too).
//! - [`combine`]: `hc_post(out, res, 2 · sigmoid(inject / hc))`, where the chain combines the
//!   block output into the streams (decode and verify steps of BF16 mixers without
//!   `--hc-mix-bf16`, the MTP head): one kernel in place of ggml's scale, sigmoid, scale and
//!   hc_post.
//! - [`rms_mul`]: the mixer's grouped norm there, `rms_norm(x) · gamma`, one kernel in place of
//!   ggml's rms_norm and mul; before Legion's Q8_0 mixer matvecs ([`super::hc_mv1`], #1228)
//!   also the normed streams' Q8_1 blocks ([`rms_mul_q8`]), in place of a quantize launch.
//! - [`combine_rms`]: the two above in one kernel for decode and verify steps (#1375); before
//!   the Q8_0 mixer matvecs also the Q8_1 blocks ([`combine_rms_q8`], #1371).
//! - [`inject_mv`] (`--hc-inject-mv`, opt-in): the F32 inject matmul of 2-8 token steps with
//!   `mul_mat_vec_f`'s arithmetic, off cuBLAS (#1375).
//!
//! Each kernel is ggml-cuda's expressions in ggml's order with the same fast-math flags, so the
//! same bits; and each node takes the memory ggml's allocator gives the ops it replaces (the
//! in-place ones in place, the others one tensor of the result's shape), so the graph's
//! allocation stays ggml's. The CPU graph keeps ggml's ops (the reference); the CPU bodies here
//! are references for the tests. On by default; `legion serve --hc-chain-ggml` keeps ggml's ops.
//! The matmuls (down, up, inject) stay ggml's, except where [`inject_mv`] takes the inject and
//! where the down matmul is Legion's dense op, which then runs [`lo_act`]'s expressions in its
//! epilogue ([`crate::model::dense_mv::mul_mat_act`], #1375). [`combine_rms`]'s node takes one
//! tensor of both its outputs' size instead of the two ops' two.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};
use crate::model::core::q8_group;

static HC_LO_ACT: ExternalOp = ExternalOp {
    name: "hc_lo_act",
    cpu: cpu_lo_act,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_lo_act),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static HC_COMBINE: ExternalOp = ExternalOp {
    name: "hc_combine",
    cpu: cpu_combine,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_combine),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static HC_RMS_MUL: ExternalOp = ExternalOp {
    name: "hc_rms_mul",
    cpu: cpu_rms_mul,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_rms_mul),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static HC_COMBINE_RMS: ExternalOp = ExternalOp {
    name: "hc_combine_rms",
    cpu: cpu_combine_rms,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_combine_rms),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static HC_INJECT_MV: ExternalOp = ExternalOp {
    name: "hc_inject_mv",
    cpu: cpu_inject_mv,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_inject_mv),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether [`inject_mv_fits`] may take a step (`--hc-inject-mv`, off by default).
static INJECT_MV: AtomicBool = AtomicBool::new(false);

/// Sets whether graphs built from now on run the mixers' F32 inject matmul of 2-8 token steps
/// as [`inject_mv`] (`legion serve --hc-inject-mv`, #1375). Opt-in: from 4 tokens ggml-cuda runs
/// that matmul on cuBLAS (TF32 products, split-K), so the bits move there.
pub fn set_inject_mv(on: bool) {
    INJECT_MV.store(on, Ordering::Relaxed);
}

/// Whether graphs built from now on run the chain's ops as this module's (on by default).
static ON: AtomicBool = AtomicBool::new(true);

/// Sets whether graphs built from now on run the mixer chain's scale+SiLU, combine and grouped
/// norm as Legion's kernels on a GPU (`legion serve --hc-chain-ggml` turns it off; the same
/// bits either way).
pub fn set_hc_chain(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// See [`set_hc_chain`].
pub(super) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Whether the mixer whose weight `w` is runs on one GPU: `w` in device memory, not host
/// memory and not split over devices (tensor parallelism), as the other mixer ops check.
pub(super) fn on_gpu(w: Tensor<'_>) -> bool {
    !w.is_host() && !w.is_meta()
}

/// Whether this module's ops may take a step: on, built with CUDA, `on_gpu` (from
/// [`on_gpu`]).
fn gpu(on_gpu: bool) -> bool {
    on() && cfg!(feature = "cuda") && on_gpu
}

/// Whether `t` is a plain node of the graph (not a view, not a leaf), which ggml's allocator
/// lets its only reader take over in place.
fn plain_node(t: Tensor<'_>) -> bool {
    // SAFETY: a live tensor; the fields are read only.
    unsafe {
        let r = t.raw();
        (*r).view_src.is_null() && (*r).op != ffi::ggml_op_GGML_OP_NONE
    }
}

/// `silu(scale(lo, scale))` as ggml computes it (`lo` F32, contiguous); on a GPU one op in
/// place on `lo`, as ggml's two run there. `lo` must have no other reader. On a GPU `lo` may
/// also be the down part of a merged down + inject matmul ([`merged_rows`], #1228), whose rows
/// the op reads and writes in place.
pub(super) fn lo_act<'a>(ctx: &'a Context, lo: Tensor<'a>, scale: f32, on_gpu: bool) -> Tensor<'a> {
    let rows = lo.is_contiguous() && plain_node(lo) || merged_rows(lo);
    if gpu(on_gpu) && lo.ty() == types::F32 && rows {
        return ctx.external_inplace(&HC_LO_ACT, lo, &[], &[scale.to_bits() as i32]);
    }
    // (ggml-cuda's scale reads a flat array: a strided part made contiguous first. The callers
    // keep merged parts away from here, `takes_merged`.)
    let lo = if lo.is_contiguous() { lo } else { ctx.cont(lo) };
    ctx.silu(ctx.scale(lo, scale))
}

/// Whether [`lo_act`] would run as this module's kernel for a plain F32 node (on a GPU, the
/// chain on): where it would, a matmul may make the activation itself with that kernel's
/// expressions instead ([`crate::model::dense_mv::mul_mat_act`], #1375).
pub(super) fn lo_act_on_gpu(on_gpu: bool) -> bool {
    gpu(on_gpu)
}

/// Whether a step of `n` tokens may hand [`lo_act`] and [`combine`] the down and inject parts of
/// a merged down + inject matmul (`Model::mm_merged`, #1228) of the mixer `on_gpu` (from
/// [`on_gpu`]) tells of: where this module's ops read their strided rows in place, or one token,
/// whose parts are contiguous. Not with `--hc-chain-ggml` on bigger steps: ggml-cuda's scale
/// there reads a flat array, so later tokens would read the wrong rows.
pub(super) fn takes_merged(on_gpu: bool, n: i64) -> bool {
    takes_merged_with(on(), on_gpu, n)
}

/// [`takes_merged`] with the chain switch `on` given.
fn takes_merged_with(on: bool, on_gpu: bool, n: i64) -> bool {
    n == 1 || on && cfg!(feature = "cuda") && on_gpu
}

/// Whether `t` is a 2-D F32 view of some of a matmul node's rows (a merged weight's part,
/// `Model::mm_merged`, or of [`super::hc_mv1::down`]'s node, #1228): its values a contiguous run
/// per column, columns `nb[1]` bytes apart, more than its own rows.
fn merged_rows(t: Tensor<'_>) -> bool {
    // SAFETY: a live tensor and its view source; the fields are read only.
    let of_matmul = unsafe {
        let src = (*t.raw()).view_src;
        !src.is_null() && ((*src).op == ffi::ggml_op_GGML_OP_MUL_MAT || super::hc_mv1::is_down(src))
    };
    let [e, _, n2, n3] = t.ne();
    of_matmul
        && t.ty() == types::F32
        && t.nb()[0] == 4
        && t.nb()[1] > e as usize * 4
        && t.nb()[1] % 4 == 0
        && n2 == 1
        && n3 == 1
}

/// Whether [`combine`] takes these operands: `out` F32 `[e, n]`, `res` F32 `[e, hc, n]`,
/// `inject` F32 `[hc, n]` a plain node (ggml's scales and sigmoid run in place on it), rows
/// contiguous.
pub(super) fn combine_fits(
    out: Tensor<'_>,
    res: Tensor<'_>,
    inject: Tensor<'_>,
    on_gpu: bool,
) -> bool {
    let [e, hc, n, one] = res.ne();
    let f32_rows = |t: Tensor<'_>| t.ty() == types::F32 && t.nb()[0] == 4;
    gpu(on_gpu)
        && one == 1
        && out.ne() == [e, n, 1, 1]
        && inject.ne() == [hc, n, 1, 1]
        && f32_rows(out)
        && f32_rows(res)
        && f32_rows(inject)
        // (Or the inject part of a merged down + inject matmul, #1228, which it reads in place.)
        && (plain_node(inject) || merged_rows(inject))
}

/// `hc_post(out, res, scale(sigmoid(scale(inject, 1/hc)), 2))`, ggml's combine of the block
/// output into the streams: F32 `[e, hc, n]`, contiguous. Needs [`combine_fits`].
pub(super) fn combine<'a>(
    ctx: &'a Context,
    out: Tensor<'a>,
    res: Tensor<'a>,
    inject: Tensor<'a>,
) -> Tensor<'a> {
    let [e, hc, n, _] = res.ne();
    let inv = 1.0 / hc as f32;
    ctx.external_with(
        &HC_COMBINE,
        types::F32,
        [e, hc, n, 1],
        &[out, res, inject],
        &[inv.to_bits() as i32, 2f32.to_bits() as i32],
    )
}

/// Whether [`rms_mul`] takes `x` (F32 `[e, hc, n]`, rows contiguous) and `gamma` (F32, `e · hc`
/// values, contiguous).
pub(super) fn rms_mul_fits(x: Tensor<'_>, gamma: Tensor<'_>, on_gpu: bool) -> bool {
    let [e, hc, n, one] = x.ne();
    gpu(on_gpu)
        && one == 1
        && x.ty() == types::F32
        && x.nb()[0] == 4
        && gamma.ty() == types::F32
        && gamma.is_contiguous()
        && gamma.elements() == (e * hc) as usize
        && e <= i32::MAX as i64
        && hc <= 65535
        && n <= 65535
}

/// `mul(rms_norm(x, eps), gamma)` with `gamma` as `[e, hc]`, as ggml computes it: F32
/// `[e, hc, n]`, contiguous. Needs [`rms_mul_fits`].
pub(super) fn rms_mul<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    gamma: Tensor<'a>,
    eps: f32,
) -> Tensor<'a> {
    ctx.external_with(
        &HC_RMS_MUL,
        types::F32,
        x.ne(),
        &[x, gamma],
        &[eps.to_bits() as i32, 0],
    )
}

/// Whether [`combine_rms`] takes these operands: [`combine_fits`], and `gamma` as
/// [`rms_mul_fits`] wants it for the combined streams.
pub(super) fn combine_rms_fits(
    out: Tensor<'_>,
    res: Tensor<'_>,
    inject: Tensor<'_>,
    gamma: Tensor<'_>,
    on_gpu: bool,
) -> bool {
    let [e, hc, n, _] = res.ne();
    combine_fits(out, res, inject, on_gpu)
        && gamma.ty() == types::F32
        && gamma.is_contiguous()
        && gamma.elements() == (e * hc) as usize
        && e <= i32::MAX as i64
        && hc <= 65535
        && n <= 65535
}

/// [`combine`] then [`rms_mul`] of its result in one op (#1375): `(streams, xn)`, both F32
/// `[e, hc, n]` and contiguous, with the two ops' bits (each block makes one stream of one token
/// with the combine's expressions and norms it as the norm's block does). One kernel per mixer
/// instead of two, and the new streams are not read back. Needs [`combine_rms_fits`].
pub(super) fn combine_rms<'a>(
    ctx: &'a Context,
    out: Tensor<'a>,
    res: Tensor<'a>,
    inject: Tensor<'a>,
    gamma: Tensor<'a>,
    eps: f32,
) -> (Tensor<'a>, Tensor<'a>) {
    let [e, hc, n, _] = res.ne();
    let inv = 1.0 / hc as f32;
    let node = ctx.external_with(
        &HC_COMBINE_RMS,
        types::F32,
        [e, hc, n, 2],
        &[out, res, inject, gamma],
        &[
            inv.to_bits() as i32,
            2f32.to_bits() as i32,
            eps.to_bits() as i32,
        ],
    );
    let (row, tok) = (e as usize * 4, (e * hc) as usize * 4);
    let streams = ctx.view_3d(node, [e, hc, n], [row, tok], 0);
    let xn = ctx.view_3d(node, [e, hc, n], [row, tok], tok * n as usize);
    (streams, xn)
}

/// Whether [`combine_rms_q8`] takes these operands: [`combine_rms_fits`], rows of whole Q8_1
/// blocks.
pub(super) fn combine_rms_q8_fits(
    out: Tensor<'_>,
    res: Tensor<'_>,
    inject: Tensor<'_>,
    gamma: Tensor<'_>,
    on_gpu: bool,
) -> bool {
    let [e, hc, _, _] = res.ne();
    combine_rms_fits(out, res, inject, gamma, on_gpu) && e % 32 == 0 && e * hc <= i32::MAX as i64
}

/// [`combine_rms`] that also writes the normed streams' Q8_1 blocks as [`rms_mul_q8`] does
/// (#1371): `(streams [e, hc, n], xn [e · hc, n])`, and `xn`'s blocks are what
/// [`q8_group::quantized`] returns for it, so the Q8_0 mixer matvecs ([`super::hc_mv1::down`])
/// read them with no quantize launch. One kernel for the combine, the norm and the quantize.
/// `pf`: up to two weights the mixer reads next, which an RTX 40's kernel prefetches into L2
/// while it runs (#1371; the same values). Needs [`combine_rms_q8_fits`].
pub(super) fn combine_rms_q8<'a>(
    ctx: &'a Context,
    out: Tensor<'a>,
    res: Tensor<'a>,
    inject: Tensor<'a>,
    gamma: Tensor<'a>,
    eps: f32,
    pf: &[Tensor<'a>],
) -> (Tensor<'a>, Tensor<'a>) {
    assert!(
        pf.len() <= 2,
        "combine_rms_q8: at most two prefetched weights"
    );
    let [e, hc, n, _] = res.ne();
    let k = e * hc;
    let nq = q8_group::quantized_elements(k, n);
    let inv = 1.0 / hc as f32;
    let node = ctx.external_with(
        &HC_COMBINE_RMS,
        types::F32,
        [2 * k * n + nq, 1, 1, 1],
        &[&[out, res, inject, gamma][..], pf].concat(),
        &[
            inv.to_bits() as i32,
            2f32.to_bits() as i32,
            eps.to_bits() as i32,
            1,
        ],
    );
    let (row, tok) = (e as usize * 4, k as usize * 4);
    let streams = ctx.view_3d(node, [e, hc, n], [row, tok], 0);
    let xn = ctx.view_2d(node, [k, n], tok, tok * n as usize);
    q8_group::set_quantized(ctx, xn, ctx.view_1d(node, nq, 2 * tok * n as usize));
    (streams, xn)
}

/// Whether [`inject_mv`] takes `w @ xn` (with `--hc-inject-mv`): F32 weights `w` (`[k, m]`, rows
/// contiguous, an even stride) in a GPU's memory, F32 `xn` (`[k, n]`, values contiguous, an
/// even column stride) of 2-8 tokens, and `k` for which ggml's `mul_mat_vec_f` picks 256
/// threads (the order the kernel keeps).
pub(super) fn inject_mv_fits(w: Tensor<'_>, xn: Tensor<'_>, on_gpu: bool) -> bool {
    let [k, m, w2, w3] = w.ne();
    let [xk, n, x2, x3] = xn.ne();
    INJECT_MV.load(Ordering::Relaxed)
        && gpu(on_gpu)
        && w.ty() == types::F32
        && xn.ty() == types::F32
        && [w2, w3, x2, x3] == [1, 1, 1, 1]
        && xk == k
        && k % 2 == 0
        && mmvf_threads(k) == 256
        && (1..=65535).contains(&m)
        && (2..=super::hc::MAX_TOKENS).contains(&n)
        && w.nb()[0] == 4
        && w.nb()[1] % 8 == 0
        && xn.nb()[0] == 4
        && xn.nb()[1] % 8 == 0
}

/// The block size ggml-cuda's `mul_mat_vec_f` picks for rows of `k` values (NVIDIA, warps of
/// 32: the fewest iterations of two values a thread, the smallest such block from 32 to 256).
pub(super) fn mmvf_threads(k: i64) -> i64 {
    let iters = |b: i64| (k + 2 * b - 1) / (2 * b);
    let mut best = 32;
    for b in (64..=256).step_by(32) {
        if iters(b) < iters(best) {
            best = b;
        }
    }
    best
}

/// `w @ xn` for the mixer's F32 inject weights (`[k, m]`) and normed streams (`[k, n]`): F32
/// `[m, n]`, each output with ggml's `mul_mat_vec_f` arithmetic (the bits ggml-cuda gives at
/// 1-3 tokens). Needs [`inject_mv_fits`].
pub(super) fn inject_mv<'a>(ctx: &'a Context, w: Tensor<'a>, xn: Tensor<'a>) -> Tensor<'a> {
    let (m, n) = (w.ne()[1], xn.ne()[1]);
    ctx.external(&HC_INJECT_MV, types::F32, [m, n, 1, 1], &[w, xn])
}

/// Whether [`rms_mul_q8`] takes `x` and `gamma`: [`rms_mul_fits`], rows of whole Q8_1 blocks.
pub(super) fn rms_mul_q8_fits(x: Tensor<'_>, gamma: Tensor<'_>, on_gpu: bool) -> bool {
    let [e, hc, n, _] = x.ne();
    rms_mul_fits(x, gamma, on_gpu) && e % 32 == 0 && (e * hc) <= i32::MAX as i64 && n >= 1
}

/// [`rms_mul`] as `[e · hc, n]` (the mixer's normed streams `xn`) that also writes `xn`'s Q8_1
/// blocks as ggml's `quantize_q8_1` would, beside it in the same node, and makes them what
/// [`q8_group::quantized`] returns for `xn` (#1228): the Q8_0 mixer matvecs that read them
/// ([`super::hc_mv1::down`]) need no quantize launch of their own. Needs [`rms_mul_q8_fits`].
pub(super) fn rms_mul_q8<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    gamma: Tensor<'a>,
    eps: f32,
) -> Tensor<'a> {
    let [e, hc, n, _] = x.ne();
    let k = e * hc;
    let nq = q8_group::quantized_elements(k, n);
    let node = ctx.external_with(
        &HC_RMS_MUL,
        types::F32,
        [k * n + nq, 1, 1, 1],
        &[x, gamma],
        &[eps.to_bits() as i32, 1],
    );
    let xn = ctx.view_2d(node, [k, n], k as usize * 4, 0);
    q8_group::set_quantized(ctx, xn, ctx.view_1d(node, nq, (k * n) as usize * 4));
    xn
}

fn param(dst: &ffi::ggml_tensor, i: usize) -> f32 {
    f32::from_bits(crate::ggml::external_params(dst)[i] as u32)
}

/// A float at `t`'s byte offset `off`.
///
/// # Safety
/// `off` is within `t`'s host data.
unsafe fn at(t: &ffi::ggml_tensor, off: usize) -> f32 {
    unsafe { *((t.data as *const u8).add(off) as *const f32) }
}

unsafe fn cpu_lo_act(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `lo_act`: dst is a view of src[0], F32, contiguous or rows of
    // `ne[0]` values `nb[1]` bytes apart ([`merged_rows`]), host memory.
    unsafe {
        let scale = param(dst, 0);
        let n = ffi::ggml_nelements(dst) as usize;
        let e = dst.ne[0] as usize;
        let x1 = if ffi::ggml_is_contiguous(dst) {
            e
        } else {
            dst.nb[1] / 4
        };
        let x = (*dst.src[0]).data as *const f32;
        let y = dst.data as *mut f32;
        for i in (ith..n).step_by(nth) {
            let at = i / e * x1 + i % e;
            *y.add(at) = lo_act_value(*x.add(at), scale);
        }
    }
}

/// One value of [`lo_act`] as its CPU op makes it: `silu(scale · x)` (ggml's CPU scale, then
/// `x / (1 + exp(-x))`). Also the down matmul's where it writes the up-mix's BF16 `lo` itself
/// ([`super::hc_down::set_lob`], #1183).
pub(super) fn lo_act_value(x: f32, scale: f32) -> f32 {
    let s = scale * x;
    s / (1.0 + (-s).exp())
}

/// For an `hc_lo_act` node ([`lo_act`] on a GPU): its scale.
///
/// # Safety
/// `node` is a valid tensor.
pub(crate) unsafe fn lo_act_scale(node: *const ffi::ggml_tensor) -> Option<f32> {
    // SAFETY: the caller's.
    unsafe {
        crate::ggml::op_of(node)
            .is_some_and(|op| std::ptr::eq(op, &HC_LO_ACT))
            .then(|| param(&*node, 0))
    }
}

/// [`lo_act`]'s op whatever the build and backend (its CPU op is the reference), for the tests.
#[cfg(test)]
pub(super) fn lo_act_op<'a>(ctx: &'a Context, lo: Tensor<'a>, scale: f32) -> Tensor<'a> {
    ctx.external_inplace(&HC_LO_ACT, lo, &[], &[scale.to_bits() as i32])
}

unsafe fn cpu_combine(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `combine`, host tensors of the checked shapes.
    unsafe {
        let (out, res, inj) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (s1, s2) = (param(dst, 0), param(dst, 1));
        let (e, hc, n) = (res.ne[0] as usize, res.ne[1] as usize, res.ne[2] as usize);
        let y = dst.data as *mut f32;
        for t in (ith..n).step_by(nth) {
            for h in 0..hc {
                let a = s1 * at(inj, h * 4 + t * inj.nb[1]);
                let post = s2 * (1.0 / (1.0 + (-a).exp()));
                for i in 0..e {
                    let x = at(out, i * 4 + t * out.nb[1]);
                    let r = at(res, i * 4 + h * res.nb[1] + t * res.nb[2]);
                    *y.add(i + h * e + t * e * hc) = x.mul_add(post, r);
                }
            }
        }
    }
}

unsafe fn cpu_rms_mul(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `rms_mul`, host tensors of the checked shapes.
    unsafe {
        let (x, g) = (&*dst.src[0], &*dst.src[1]);
        let eps = param(dst, 0);
        let (e, hc, n) = (x.ne[0] as usize, x.ne[1] as usize, x.ne[2] as usize);
        let gp = g.data as *const f32;
        let y = dst.data as *mut f32;
        for r in (ith..hc * n).step_by(nth) {
            let (h, t) = (r % hc, r / hc);
            let row = |i: usize| at(x, i * 4 + h * x.nb[1] + t * x.nb[2]);
            let sum: f64 = (0..e).map(|i| f64::from(row(i)) * f64::from(row(i))).sum();
            let scale = 1.0 / ((sum / e as f64) as f32 + eps).sqrt();
            for i in 0..e {
                *y.add(i + h * e + t * e * hc) = (scale * row(i)) * *gp.add(i + h * e);
            }
            // With the Q8_1 blocks ([`rms_mul_q8`]): the row's blocks after the F32 values.
            if crate::ggml::external_params(dst)[1] != 0 {
                let vals = std::slice::from_raw_parts(y.add(h * e + t * e * hc), e);
                let blocks = (y.add(e * hc * n) as *mut u8).add((t * hc + h) * (e / 32) * 36);
                q8_group::write_q8_1(|_| vals, e, 1, blocks);
            }
        }
    }
}

unsafe fn cpu_combine_rms(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `combine_rms`, host tensors of the checked shapes.
    unsafe {
        let (out, res, inj, g) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let (s1, s2, eps) = (param(dst, 0), param(dst, 1), param(dst, 2));
        let (e, hc, n) = (res.ne[0] as usize, res.ne[1] as usize, res.ne[2] as usize);
        let gp = g.data as *const f32;
        let y = dst.data as *mut f32;
        let xn = y.add(e * hc * n);
        for r in (ith..hc * n).step_by(nth) {
            let (h, t) = (r % hc, r / hc);
            let a = s1 * at(inj, h * 4 + t * inj.nb[1]);
            let post = s2 * (1.0 / (1.0 + (-a).exp()));
            let base = h * e + t * e * hc;
            let mut sum = 0f64;
            for i in 0..e {
                let x = at(out, i * 4 + t * out.nb[1]);
                let v = x.mul_add(post, at(res, i * 4 + h * res.nb[1] + t * res.nb[2]));
                *y.add(base + i) = v;
                sum += f64::from(v) * f64::from(v);
            }
            let scale = 1.0 / ((sum / e as f64) as f32 + eps).sqrt();
            for i in 0..e {
                *xn.add(base + i) = (scale * *y.add(base + i)) * *gp.add(i + h * e);
            }
            // With the Q8_1 blocks ([`combine_rms_q8`]): the row's blocks after both outputs.
            if crate::ggml::external_params(dst)[3] != 0 {
                let vals = std::slice::from_raw_parts(xn.add(base), e);
                let blocks = (y.add(2 * e * hc * n) as *mut u8).add((t * hc + h) * (e / 32) * 36);
                q8_group::write_q8_1(|_| vals, e, 1, blocks);
            }
        }
    }
}

unsafe fn cpu_inject_mv(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `inject_mv`, host tensors of the checked shapes.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let (k, m, n) = (w.ne[0] as usize, w.ne[1] as usize, x.ne[1] as usize);
        let y = dst.data as *mut f32;
        for o in (ith..m * n).step_by(nth) {
            let (r, t) = (o % m, o / m);
            let s: f32 = (0..k)
                .map(|i| at(w, i * 4 + r * w.nb[1]) * at(x, i * 4 + t * x.nb[1]))
                .sum();
            *y.add(t * m + r) = s;
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct HcChain {
    x: *const f32,
    res: *const f32,
    inj: *const f32,
    g: *const f32,
    dst: *mut f32,
    e: i64,
    hc: i64,
    n: i64,
    x1: i64,
    x2: i64,
    r1: i64,
    r2: i64,
    i1: i64,
    scale: f32,
    bias: f32,
    scale2: f32,
    eps: f32,
    xq: *mut c_void,
    pf: [*const c_void; 2],
    pf_bytes: [i64; 2],
    pf_ctas: i32,
}

#[cfg(feature = "cuda")]
impl HcChain {
    fn empty(dst: *mut f32) -> Self {
        HcChain {
            x: std::ptr::null(),
            res: std::ptr::null(),
            inj: std::ptr::null(),
            g: std::ptr::null(),
            dst,
            e: 0,
            hc: 0,
            n: 0,
            x1: 0,
            x2: 0,
            r1: 0,
            r2: 0,
            i1: 0,
            scale: 0.0,
            // ggml_scale's bias (a kernel argument there too).
            bias: 0.0,
            scale2: 0.0,
            eps: 0.0,
            xq: std::ptr::null_mut(),
            pf: [std::ptr::null(); 2],
            pf_bytes: [0; 2],
            pf_ctas: 0,
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_lo_act_launch(p: *const HcChain, stream: *mut c_void) -> i32;
    fn legion_hc_combine_launch(p: *const HcChain, stream: *mut c_void) -> i32;
    fn legion_hc_rms_mul_launch(p: *const HcChain, stream: *mut c_void) -> i32;
    fn legion_hc_combine_rms_launch(p: *const HcChain, stream: *mut c_void) -> i32;
    fn legion_hc_inject_mv_launch(p: *const HcChain, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
fn launched(name: &str, e: i32) -> Result<(), String> {
    match e {
        0 => Ok(()),
        e => Err(format!("{name}: error {e}")),
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_lo_act(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `lo_act`, device tensors of the stream's device.
    unsafe {
        let mut p = HcChain::empty(dst.data as *mut f32);
        p.x = (*dst.src[0]).data as *const f32;
        p.n = ffi::ggml_nelements(dst);
        // A merged matmul's row view (#1228, [`lo_act`]): rows `nb[1]` bytes apart.
        if !ffi::ggml_is_contiguous(dst) {
            (p.e, p.x1) = (dst.ne[0], (dst.nb[1] / 4) as i64);
        }
        p.scale = param(dst, 0);
        launched("hc_lo_act", legion_hc_lo_act_launch(&p, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_combine(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `combine`, device tensors of the stream's device.
    unsafe {
        let (out, res, inj) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let mut p = HcChain::empty(dst.data as *mut f32);
        p.x = out.data as *const f32;
        p.res = res.data as *const f32;
        p.inj = inj.data as *const f32;
        (p.e, p.hc, p.n) = (res.ne[0], res.ne[1], res.ne[2]);
        p.x1 = (out.nb[1] / 4) as i64;
        (p.r1, p.r2) = ((res.nb[1] / 4) as i64, (res.nb[2] / 4) as i64);
        p.i1 = (inj.nb[1] / 4) as i64;
        (p.scale, p.scale2) = (param(dst, 0), param(dst, 1));
        launched("hc_combine", legion_hc_combine_launch(&p, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_rms_mul(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `rms_mul`, device tensors of the stream's device.
    unsafe {
        let (x, g) = (&*dst.src[0], &*dst.src[1]);
        let mut p = HcChain::empty(dst.data as *mut f32);
        p.x = x.data as *const f32;
        p.g = g.data as *const f32;
        (p.e, p.hc, p.n) = (x.ne[0], x.ne[1], x.ne[2]);
        (p.x1, p.x2) = ((x.nb[1] / 4) as i64, (x.nb[2] / 4) as i64);
        p.scale = param(dst, 0);
        // With the Q8_1 blocks ([`rms_mul_q8`]): after the F32 values in the node.
        if crate::ggml::external_params(dst)[1] != 0 {
            p.xq = dst
                .data
                .cast::<f32>()
                .add((p.e * p.hc * p.n) as usize)
                .cast();
        }
        launched("hc_rms_mul", legion_hc_rms_mul_launch(&p, stream))
    }
}

/// combine_rms's CTAs that only prefetch `bytes` into L2 ([`combine_rms_q8`]'s `pf`): a
/// 128-byte line a thread of the kernel's block (rms_mul's: 256 threads under 1024 columns,
/// else 1024), at most 64.
#[cfg(feature = "cuda")]
fn prefetch_ctas(bytes: i64, e: i64) -> i32 {
    let block: u64 = if e < 1024 { 256 } else { 1024 };
    let lines = (bytes.max(0) as u64).div_ceil(128);
    lines.div_ceil(block).min(64) as i32
}

#[cfg(feature = "cuda")]
unsafe fn cuda_combine_rms(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `combine_rms`, device tensors of the stream's device.
    unsafe {
        let (out, res, inj, g) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let mut p = HcChain::empty(dst.data as *mut f32);
        p.x = out.data as *const f32;
        p.res = res.data as *const f32;
        p.inj = inj.data as *const f32;
        p.g = g.data as *const f32;
        (p.e, p.hc, p.n) = (res.ne[0], res.ne[1], res.ne[2]);
        p.x1 = (out.nb[1] / 4) as i64;
        (p.r1, p.r2) = ((res.nb[1] / 4) as i64, (res.nb[2] / 4) as i64);
        p.i1 = (inj.nb[1] / 4) as i64;
        (p.scale, p.scale2, p.eps) = (param(dst, 0), param(dst, 1), param(dst, 2));
        // With the Q8_1 blocks ([`combine_rms_q8`]): after both F32 outputs in the node.
        if crate::ggml::external_params(dst)[3] != 0 {
            p.xq = dst
                .data
                .cast::<f32>()
                .add((2 * p.e * p.hc * p.n) as usize)
                .cast();
        }
        // The weights to prefetch ([`combine_rms_q8`]'s `pf`), after the four operands.
        for i in 0..2 {
            if let Some(w) = dst.src[4 + i].as_ref() {
                p.pf[i] = w.data as *const c_void;
                p.pf_bytes[i] = ffi::ggml_nbytes(w) as i64;
            }
        }
        p.pf_ctas = prefetch_ctas(p.pf_bytes[0] + p.pf_bytes[1], p.e);
        launched("hc_combine_rms", legion_hc_combine_rms_launch(&p, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_inject_mv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `inject_mv`, device tensors of the stream's device.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let mut p = HcChain::empty(dst.data as *mut f32);
        p.x = w.data as *const f32;
        p.res = x.data as *const f32;
        (p.e, p.hc, p.n) = (w.ne[0], w.ne[1], x.ne[1]);
        p.x1 = (w.nb[1] / 4) as i64;
        p.r2 = (x.nb[1] / 4) as i64;
        launched("hc_inject_mv", legion_hc_inject_mv_launch(&p, stream))
    }
}

#[cfg(test)]
mod tests;
