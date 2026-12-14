//! `--hc-fp8` (#1375): qwen4exp's hyper-connection mixer after its norm, at steps of 1 to
//! [`MAX_TOKENS`] tokens, from FP8 E4M3 copies of its low-rank down and up matrices
//! ([`crate::hf::dense_fp8::takes_mixer`], one F32 scale per row) instead of the BF16 matrices
//! of the NVFP4 checkpoints. One external op ([`crate::ggml::ExternalOp`], kernels in
//! `src/cuda/hc_fp8.cu`) of two kernels:
//!
//! - the down matvec of the normed streams `xn` (`[hc · e, n]` F32) by the down copy, each
//!   row's scale and the gate's scale and SiLU in its epilogue (`lo = silu(s_r · (w_r · xn) /
//!   hc)`), into the node's tail;
//! - the up matvec of `lo` by the up copy for the `hc` rows of each value (`c · e + i`), each
//!   row's scale, and the gated mix of the streams `scale · Σ_c xn[c · e + i] · sigmoid(g_c)`
//!   (ggml's gated `hc_pre`), the gates in registers.
//!
//! Where it runs, the BF16 path reads 2 x 4 MiB a mixer on Qwen4-35B-A3B (8192 x 256 each) in
//! the down matvec, its scale-and-SiLU launch, the up matmul and the mix; the op reads half the
//! weight bytes in two launches. Activations stay F32 (the weights decoded to F32 exactly, F32
//! sums): the only rounding added is the copies' (as `--dense-fp8`'s projections). Opt-in,
//! output-moving: only the steps of graphs that read the dense copies take it (decode and
//! verify; with `--dense-fp8-prompt` prompt steps of up to [`MAX_TOKENS`] tokens too). The CPU
//! implementation is the reference (plain F32 sums).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

static HC_FP8_MIX: ExternalOp = ExternalOp {
    name: "hc_fp8_mix",
    cpu: cpu_mix,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mix),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step the op takes (the small-step mixer's, [`super::hc::MAX_TOKENS`]).
pub const MAX_TOKENS: i64 = 8;

/// Streams the kernels are built for.
pub const HC: i64 = 4;

/// Most values of the low-rank gate (the up kernel's chunks a lane holds, `UP_IT` in
/// `src/cuda/hc_fp8.cu`, of 8 values each a lane).
pub const MAX_RANK: i64 = 1024;

/// Whether `t` is a contiguous 2-D FP8 copy (I8 `[k, rows]`) in the memory of one GPU (`host`:
/// or host memory, for tests).
fn codes(t: Tensor<'_>, k: i64, rows: i64, host: bool) -> bool {
    t.ty() == types::I8
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.ne() == [k, rows, 1, 1]
}

/// Whether `t` is the F32 row scales of a copy of `rows` rows, contiguous, on the GPU (`host`:
/// or in host memory).
fn scales(t: Tensor<'_>, rows: i64, host: bool) -> bool {
    t.ty() == types::F32
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.elements() as i64 == rows
}

/// Whether [`mix`] takes the mixer with the down copy `down` (codes `[hc · e, rank]` and row
/// scales), the up copy `up` (codes `[rank, hc · e]` and row scales) and the normed streams
/// `xn` (1 to [`MAX_TOKENS`] packed F32 columns of `hc · e` values): CUDA, [`HC`] streams, rows
/// of whole 16-byte chunks, a rank of whole 8-value chunks up to [`MAX_RANK`].
pub fn fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
) -> bool {
    cfg!(feature = "cuda") && shape_fits(down, up, xn, hc, false)
}

/// [`fits`] whatever the build: the shapes and types the kernels take, in GPU memory (`host`:
/// or host memory, for tests).
fn shape_fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
    host: bool,
) -> bool {
    let [k, n, x2, x3] = xn.ne();
    let rank = down.0.ne()[1];
    hc == HC
        && k > 0
        && k % (16 * hc) == 0
        && k <= i32::MAX as i64
        && rank > 0
        && rank % 8 == 0
        && rank <= MAX_RANK
        && (1..=MAX_TOKENS).contains(&n)
        && x2 == 1
        && x3 == 1
        && xn.ty() == types::F32
        && xn.nb()[0] == 4
        && (n == 1 || xn.nb()[1] == k as usize * 4)
        && (host || !xn.is_host())
        && codes(down.0, k, rank, host)
        && scales(down.1, rank, host)
        && codes(up.0, rank, k, host)
        && scales(up.1, k, host)
}

/// The mixed block input `scale · Σ_c xn_c · sigmoid(up · silu(down · xn / hc))` (`[e, n]` F32)
/// of the normed streams `xn` (`[hc · e, n]`) with the mixer's FP8 copies `down` and `up`
/// (codes, row scales). Needs [`fits`]. The node holds the low-rank gate after the mix.
pub fn mix<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let [k, n, _, _] = xn.ne();
    let (e, rank) = (k / hc, down.0.ne()[1]);
    let node = ctx.external_with(
        &HC_FP8_MIX,
        types::F32,
        [(e + rank) * n, 1, 1, 1],
        &[down.0, down.1, up.0, up.1, xn],
        &[hc as i32, scale.to_bits() as i32, e as i32, n as i32],
    );
    ctx.view_2d(node, [e, n], e as usize * 4, 0)
}

fn param(dst: &ffi::ggml_tensor, i: usize) -> i32 {
    crate::ggml::external_params(dst)[i]
}

/// ggml's `silu(scale(x, s))` (as [`super::hc_chain`]'s reference).
pub(crate) fn lo_act(x: f32, s: f32) -> f32 {
    let v = s * x;
    v / (1.0 + (-v).exp())
}

/// Row `r` of the FP8 codes `w` (`k` values), decoded, times its scale `s`.
///
/// # Safety
/// `w` is a host I8 tensor with a row `r` of `k` bytes, `s` a host F32 tensor with `r + 1`
/// values or more.
unsafe fn fp8_row(w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, r: usize, k: usize) -> Vec<f32> {
    unsafe {
        let row = std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), k);
        let sc = *(s.data as *const f32).add(r);
        row.iter()
            .map(|&b| crate::model::fp8::e4m3_to_f32(b) * sc)
            .collect()
    }
}

unsafe fn cpu_mix(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // The gate is needed whole before the mix: one thread does both (a reference).
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `mix`: host tensors of the shapes `fits` checked.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0) as usize;
        let scale = f32::from_bits(param(dst, 1) as u32);
        let (e, n) = (param(dst, 2) as usize, param(dst, 3) as usize);
        let (k, rank) = (e * hc, dw.ne[1] as usize);
        let out = dst.data as *mut f32;
        let col = |t: usize| {
            std::slice::from_raw_parts((xn.data as *const u8).add(t * xn.nb[1]) as *const f32, k)
        };
        let mut lo = vec![0f32; rank * n];
        for r in 0..rank {
            let w = fp8_row(dw, ds, r, k);
            for t in 0..n {
                let v: f32 = w.iter().zip(col(t)).map(|(a, b)| a * b).sum();
                lo[t * rank + r] = lo_act(v, 1.0 / hc as f32);
            }
        }
        for i in 0..e {
            let rows: Vec<Vec<f32>> = (0..hc).map(|c| fp8_row(uw, us, c * e + i, rank)).collect();
            for t in 0..n {
                let l = &lo[t * rank..(t + 1) * rank];
                let x = col(t);
                let mut sum = 0f32;
                for (c, row) in rows.iter().enumerate() {
                    let g: f32 = row.iter().zip(l).map(|(a, b)| a * b).sum();
                    sum += x[c * e + i] * (1.0 / (1.0 + (-g).exp()));
                }
                *out.add(t * e + i) = scale * sum;
            }
        }
        for (j, v) in lo.iter().enumerate() {
            *out.add(e * n + j) = *v;
        }
    }
}

/// `legion_hc_fp8` of `src/cuda/hc_fp8.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Params {
    down: *const u8,
    down_s: *const f32,
    up: *const u8,
    up_s: *const f32,
    xn: *const f32,
    lo: *mut f32,
    dst: *mut f32,
    k: i32,
    rank: i32,
    e: i32,
    n: i32,
    lo_scale: f32,
    scale: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_fp8_mix_launch(p: *const Params, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mix` (its shapes passed `fits`), device tensors of the stream's
    // device.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0);
        let (e, n) = (param(dst, 2), param(dst, 3));
        let p = Params {
            down: dw.data as *const u8,
            down_s: ds.data as *const f32,
            up: uw.data as *const u8,
            up_s: us.data as *const f32,
            xn: xn.data as *const f32,
            lo: (dst.data as *mut f32).add((e * n) as usize),
            dst: dst.data as *mut f32,
            k: e * hc,
            rank: dw.ne[1] as i32,
            e,
            n,
            lo_scale: 1.0 / hc as f32,
            scale: f32::from_bits(param(dst, 1) as u32),
        };
        match legion_hc_fp8_mix_launch(&p, stream) {
            0 => Ok(()),
            err => Err(format!("hc_fp8_mix: error {err}")),
        }
    }
}

#[cfg(test)]
mod tests;
