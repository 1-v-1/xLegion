//! W4A4 NVFP4 matmuls on block-scaled FP4 tensor cores (`src/cuda/sm120/nvfp4_a4.cu`): the
//! activations are quantized to NVFP4 in the op (one F32 decode scale per token row, one UE4M3
//! scale per 16 elements, E2M1 codes), then multiplied with the NVFP4 weights as loaded by
//! `mma.sync ... kind::mxf4nvf4.block_scale` (F32 sums), times the weight's per-tensor (or
//! per-expert) scale and the row's decode scale. Same ops as [`super::nvfp4_mm`]:
//! - [`mul_mat_act`]: a dense weight `[k, m]`, with the epilogues of [`Act`];
//! - [`mul_mat_id_act`]: stacked experts, grouped by expert on the device;
//! - [`swiglu`]: the fused gate / up pair of a SwiGLU FFN, BF16 out;
//! - [`swiglu_id`]: the same for routed experts, grouped by expert, F32 out;
//! - [`mul_mat_add`] and [`swiglu_norm`]: a residual add in the dense GEMM's epilogue and an
//!   input RMS norm in the SwiGLU's quantization, each with the unfused ops' bits (#749).
//!
//! The grouped ops take one of two kernels ([`Grouped`]): a GEMM through shared-memory tiles
//! for prefill batches, and for batches of up to [`MV_MAX_TOKENS`] tokens (decode steps, a few
//! tokens per expert) a matvec bound by the weight stream, which copies each row's blocks in
//! long runs and multiplies them as stored, one MMA per 64 weights.
//!
//! Only on GPUs whose build has the FP4 kernels ([`device_supported`]: sm_120a / sm_121a
//! targets, e.g. the GB10); the policy that picks these over the W4A16 kernels is
//! [`super::core::Nvfp4A4`]. 4-bit activations shift the outputs: W4A16 checkpoints are not
//! calibrated for them.
//!
//! Quantization of a row `x` of `k`: `amax = max |x|`, decode scale `d = amax / 2688` (6 · 448:
//! the row's largest sub-block scale becomes 448); per 16 elements, scale `s = e4m3(amax16 ·
//! (448 / amax))` or one of the two codes either side of it, whichever quantizes the sub-block
//! with the smallest squared error (as ggml's activation quantizer), and codes `e2m1(x · (2688
//! / amax) / s)`, rounded to nearest even and saturated; all in IEEE F32 (the CUDA kernel's
//! `__fdiv_rn` / `__fmul_rn`): [`quantize`] is its bit-exact CPU reference. Codes are packed
//! as ggml packs NVFP4 weights (element `j` of a 16-element sub-block in the low, `j + 8` in
//! the high nibble of byte `j`).
//!
//! The CPU implementations quantize the activations the same way and sum the dequantized
//! products in F32: references for the CUDA kernels.

use super::nvfp4_mm::Act;
use crate::ggml::{Context, ExternalOp, Tensor, external_params, ffi, types};

static A4_MM: ExternalOp = ExternalOp {
    name: "nvfp4_a4_mm",
    cpu: cpu_mm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mul_mat),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_MM_MULTI: ExternalOp = ExternalOp {
    name: "nvfp4_a4_mm_multi",
    cpu: cpu_mm_multi,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mul_mat_multi),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_MM_ID: ExternalOp = ExternalOp {
    name: "nvfp4_a4_mm_id",
    cpu: cpu_mm_id,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mul_mat_id),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_SWIGLU: ExternalOp = ExternalOp {
    name: "nvfp4_a4_swiglu",
    cpu: cpu_swiglu,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::swiglu),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_MM_ID_W: ExternalOp = ExternalOp {
    name: "nvfp4_a4_mm_id_weighted",
    cpu: cpu_mm_id_weighted,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mul_mat_id_weighted),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_SWIGLU_ID: ExternalOp = ExternalOp {
    name: "nvfp4_a4_swiglu_id",
    cpu: cpu_swiglu_id,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::swiglu_id),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether `op` is the grouped W4A4 experts' matmul ([`mul_mat_id_act`]; `glu`: the grouped
/// SwiGLU, [`swiglu_id`]), whose ids may be -1 under [`super::nvfp4_mm::skips`] (#1176).
pub(crate) fn is_grouped(op: &ExternalOp, glu: bool) -> bool {
    std::ptr::eq(op, if glu { &A4_SWIGLU_ID } else { &A4_MM_ID })
}

static A4_QUANT: ExternalOp = ExternalOp {
    name: "nvfp4_a4_quant",
    cpu: cpu_quant,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::quant),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static A4_SUM_QUANT: ExternalOp = ExternalOp {
    name: "nvfp4_a4_sum_quant",
    cpu: cpu_sum_quant,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::sum_quant),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Bytes per 64-weight NVFP4 block: four sub-block scales and 32 bytes of codes.
const BLOCK_BYTES: i64 = 36;

/// Whether the current device runs the W4A4 kernels (probed once per device).
pub fn device_supported() -> bool {
    #[cfg(feature = "cuda")]
    {
        let mut dev = 0;
        // SAFETY: a plain query of the calling thread's device.
        if unsafe { cuda::cudaGetDevice(&mut dev) } != 0 {
            return false;
        }
        usize::try_from(dev).is_ok_and(supported_on)
    }
    #[cfg(not(feature = "cuda"))]
    false
}

/// Whether CUDA device `dev` runs the W4A4 kernels: this build has the FP4 code for it (one
/// probe kernel on it, the first time a device is asked; kept per device, #1201).
pub fn supported_on(dev: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        static SUPPORTED: crate::hw::per_device::PerDevice =
            crate::hw::per_device::PerDevice::new();
        SUPPORTED.get(dev, cuda::probe) == 1
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        false
    }
}

/// Whether `w · x` can take these ops: an NVFP4 weight as [`super::nvfp4_mm::supports`]
/// takes, on a GPU with the FP4 kernels (the weight's).
pub fn supports(w: Tensor<'_>) -> bool {
    super::nvfp4_mm::supports(w)
        && !w.is_host()
        && w.cuda_device().map_or_else(device_supported, supported_on)
}

/// A quantized activation row (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Quantized {
    /// E2M1 codes, `k / 2` bytes in ggml's NVFP4 nibble order.
    pub codes: Vec<u8>,
    /// UE4M3 scales, one per 16 elements.
    pub scales: Vec<u8>,
    /// The row's decode scale.
    pub dec: f32,
}

/// `v` (>= 0) as E4M3, rounded to nearest even, saturated to 448 (`__NV_SATFINITE`).
pub fn e4m3(v: f32) -> u8 {
    if v.is_nan() || v >= 448.0 {
        return 0x7e;
    }
    // Units of the smallest subnormal (2^-9) below 2^-6, of 2^(e - 3) above (v is a normal
    // F32 there: e is its exponent).
    let e = if v < 2f32.powi(-6) {
        -6
    } else {
        ((v.to_bits() >> 23) & 0xff) as i32 - 127
    };
    let ulp = 2f32.powi(e - 3);
    let q = v / ulp;
    let r = q.round_ties_even();
    let mant = r as u32; // 8..=16 for normals, 0..=8 below
    let bits = if e == -6 && mant < 8 {
        mant
    } else if mant == 16 {
        ((e + 1 + 7) as u32) << 3
    } else {
        ((e + 7) as u32) << 3 | (mant - 8)
    };
    bits.min(0x7e) as u8
}

/// The value of an E4M3 (sign ignored, 0x7f as 0, as ggml decodes NVFP4 scales).
pub fn e4m3_value(b: u8) -> f32 {
    let b = b & 0x7f;
    if b == 0x7f {
        return 0.0;
    }
    let (e, m) = ((b >> 3) as i32, (b & 7) as f32);
    if e == 0 {
        m * 2f32.powi(-9)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// `v` as an E2M1 code (sign in bit 3), rounded to nearest even, saturated to +-6.
pub fn e2m1(v: f32) -> u8 {
    let a = v.abs();
    // Midpoints between 0, 0.5, 1, 1.5, 2, 3, 4 and 6; at a tie the even code wins.
    let code = (a > 0.25) as u8
        + (a >= 0.75) as u8
        + (a > 1.25) as u8
        + (a >= 1.75) as u8
        + (a > 2.5) as u8
        + (a >= 3.5) as u8
        + (a > 5.0) as u8;
    code | if v.is_sign_negative() { 8 } else { 0 }
}

/// The value of an E2M1 code.
pub fn e2m1_value(c: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(c & 7) as usize];
    if c & 8 != 0 { -v } else { v }
}

/// Quantizes a row (`x.len()` a multiple of 16) exactly as the CUDA kernel does.
pub fn quantize(x: &[f32]) -> Quantized {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let live = amax > 0.0;
    let enc = if live { 2688.0 / amax } else { 0.0 };
    let enc16 = if live { 448.0 / amax } else { 0.0 };
    let mut codes = Vec::with_capacity(x.len() / 2);
    let mut scales = Vec::with_capacity(x.len() / 16);
    // A sub-block's squared error with scale code `c`, in the row's scale units, summed in the
    // order j, j + 8 for j = 0..7 (as the kernel sums it).
    let error = |sb: &[f32], c: u8| {
        let sf = e4m3_value(c);
        let qs = if sf > 0.0 { enc / sf } else { 0.0 };
        let mut err = 0f32;
        for j in 0..8 {
            for v in [sb[j], sb[j + 8]] {
                let d = v.abs() * enc - e2m1_value(e2m1(v * qs) & 7) * sf;
                err += d * d;
            }
        }
        err
    };
    for sb in x.as_chunks::<16>().0 {
        let bmax = sb.iter().fold(0f32, |m, v| m.max(v.abs()));
        // The scale rounded to nearest, then the two codes either side if one gives a smaller
        // squared error (as ggml's `quantize_mmq_nvfp4`).
        let first = e4m3(bmax * enc16);
        let (mut s, mut best) = (first, error(sb, first));
        for off in [-1, 1, -2, 2] {
            let c = first as i32 + off;
            if (0..=0x7e).contains(&c) {
                let e = error(sb, c as u8);
                if e < best {
                    (s, best) = (c as u8, e);
                }
            }
        }
        let sf = e4m3_value(s);
        let qs = if sf > 0.0 { enc / sf } else { 0.0 };
        scales.push(s);
        for j in 0..8 {
            codes.push(e2m1(sb[j] * qs) | e2m1(sb[j + 8] * qs) << 4);
        }
    }
    Quantized {
        codes,
        scales,
        dec: amax / 2688.0,
    }
}

/// The values a quantized row stands for, in element order: code · scale · decode scale.
pub fn dequantize(q: &Quantized) -> Vec<f32> {
    let mut out = vec![0f32; q.codes.len() * 2];
    for (sb, &s) in q.scales.iter().enumerate() {
        let sf = e4m3_value(s);
        for j in 0..8 {
            let b = q.codes[sb * 8 + j];
            out[sb * 16 + j] = e2m1_value(b & 15) * sf * q.dec;
            out[sb * 16 + j + 8] = e2m1_value(b >> 4) * sf * q.dec;
        }
    }
    out
}

/// Row strides of the quantized activations in the op's scratch: (code bytes, scale bytes),
/// k padded to a multiple of 256 (whole pipeline stages of the GEMM).
fn q_strides(k: i64) -> (i64, i64) {
    let sb = (k + 255) / 256 * 16;
    (sb * 8, sb)
}

/// Byte offsets in a node: the result (`out` bytes), then the codes, scales and decode scales
/// of `rows` activation rows, then `plan` I32s; each part 256-byte aligned. Returns the four
/// offsets after the result and the total.
fn layout(out: usize, rows: i64, k: i64, plan: usize) -> ([usize; 4], usize) {
    let up = |v: usize| v.div_ceil(256) * 256;
    let (q_ld, s_ld) = q_strides(k);
    let codes = up(out);
    let scales = codes + up((rows * q_ld) as usize);
    let dec = scales + up((rows * s_ld) as usize);
    let plan_at = dec + up(rows as usize * 4);
    ([codes, scales, dec, plan_at], plan_at + plan * 4)
}

/// Byte offsets in a node that holds the F32 sums of `width` tokens of `k` values first and
/// then their norm's quantized rows (a tensor-parallel finish with [`crate::tp_net::Norm`]'s
/// `a4`, #1133; [`sum_rms_quant_op`]): the codes, the scales and the decode scales as the ops'
/// scratch lays them out ([`layout`]), after the sums; and the node's bytes.
pub(crate) fn normed_layout(k: i64, width: i64) -> ([usize; 3], usize) {
    let base = ((4 * k * width) as usize).div_ceil(256) * 256;
    let ([codes, scales, dec, end], _) = layout(0, width, k, 0);
    ([base + codes, base + scales, base + dec], base + end)
}

/// The quantized rows of [`swiglu_norm`]'s CPU reference for the tokens `t0..` (their sums
/// `ys`, `k` values each) of a node of `width` tokens at `base` ([`normed_layout`]): the rows
/// normed by `w` as ggml's CPU ops norm them, then [`quantize`]d (padding zero).
///
/// # Safety
/// `base` holds [`normed_layout`]'s bytes; `ys` is at most `width - t0` rows.
pub(crate) unsafe fn rms_quant_host(
    ys: &[f32],
    w: &[f32],
    eps: f32,
    k: usize,
    (t0, width): (usize, usize),
    base: *mut u8,
) {
    let ([codes, scales, dec], _) = normed_layout(k as i64, width as i64);
    let (q_ld, s_ld) = q_strides(k as i64);
    let (q_ld, s_ld) = (q_ld as usize, s_ld as usize);
    for (i, x) in ys.chunks_exact(k).enumerate() {
        let t = t0 + i;
        let q = quantize(&rms_norm_row(x, w, eps));
        // SAFETY: the caller's: row `t` of each part is inside the node.
        unsafe {
            let c = base.add(codes + t * q_ld);
            std::ptr::write_bytes(c, 0, q_ld);
            std::ptr::copy_nonoverlapping(q.codes.as_ptr(), c, q.codes.len());
            let s = base.add(scales + t * s_ld);
            std::ptr::write_bytes(s, 0, s_ld);
            std::ptr::copy_nonoverlapping(q.scales.as_ptr(), s, q.scales.len());
            (base.add(dec + 4 * t) as *mut f32).write_unaligned(q.dec);
        }
    }
}

/// The sum of `srcs` (F32 `[k, n]` each, 1 to 7, in order) plus `res`, and the norm by `w`
/// (F32 `[k]`) of the sums quantized, as a tensor-parallel finish with [`crate::tp_net::Norm`]'s
/// `a4` computes them (#1133; tests): I8 bytes laid out as [`normed_layout`] says, the sums
/// first. On CUDA the finish's kernel ([`sum_rms_quant`]); [`swiglu_quantized`] reads it.
#[doc(hidden)]
pub fn sum_rms_quant_op<'a>(
    ctx: &'a Context,
    srcs: &[Tensor<'a>],
    res: Tensor<'a>,
    w: Tensor<'a>,
    eps: f32,
) -> Tensor<'a> {
    let [k, n, _, _] = res.ne();
    assert!(
        (1..=7).contains(&srcs.len())
            && srcs
                .iter()
                .chain([&res])
                .all(|t| t.ty() == types::F32 && t.ne() == [k, n, 1, 1] && t.is_contiguous())
            && w.ty() == types::F32
            && w.ne() == [k, 1, 1, 1],
        "nvfp4 a4 sum quant: F32 [k, n] partials and residual, an F32 [k] weight"
    );
    // Whole 64-value rows the CUDA kernel takes, so both backends quantize every value.
    assert!(
        k > 0 && k % 64 == 0 && k <= RMS_MAX_K,
        "nvfp4 a4 sum quant: rows of a multiple of 64 values up to {RMS_MAX_K}, not {k}"
    );
    // Both backends read the weight as `k` packed F32s.
    let w = if w.is_contiguous() { w } else { ctx.cont(w) };
    let (_, total) = normed_layout(k, n);
    let mut args = srcs.to_vec();
    args.extend([res, w]);
    ctx.external_with(
        &A4_SUM_QUANT,
        types::I8,
        [total as i64, 1, 1, 1],
        &args,
        &[srcs.len() as i32, eps.to_bits() as i32],
    )
}

/// The CPU implementation of [`sum_rms_quant_op`] (one thread).
unsafe fn cpu_sum_quant(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    let [n_src, eps, ..] = external_params(dst);
    let n_src = n_src as usize;
    // SAFETY: a node made by `sum_rms_quant_op`: contiguous F32 host tensors as checked there.
    unsafe {
        let res = &*dst.src[n_src];
        let (k, n) = (res.ne[0] as usize, res.ne[1] as usize);
        let mut ys = values(&*dst.src[0], k * n);
        for i in 1..n_src {
            for (y, v) in ys.iter_mut().zip(values(&*dst.src[i], k * n)) {
                *y += v;
            }
        }
        for (y, r) in ys.iter_mut().zip(values(res, k * n)) {
            *y += r;
        }
        let w = values(&*dst.src[n_src + 1], k);
        let base = dst.data as *mut u8;
        std::ptr::write_bytes(base, 0, dst.ne[0] as usize);
        std::ptr::copy_nonoverlapping(ys.as_ptr(), base as *mut f32, k * n);
        rms_quant_host(&ys, &w, f32::from_bits(eps as u32), k, (0, n), base);
    }
}

/// The ops' activation quantization alone (tests): `x` `[k, rows]` (F32 or BF16) to I8 bytes
/// laid out as [`quant_layout`] says.
#[doc(hidden)]
pub fn quantize_op<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let x = input(ctx, x);
    let [k, n1, n2, n3] = x.ne();
    let (_, total) = layout(0, n1 * n2 * n3, k, 0);
    ctx.external(&A4_QUANT, types::I8, [total as i64, 1, 1, 1], &[x])
}

/// Where [`quantize_op`] puts `rows` quantized rows of `k`: (code bytes per row, scale bytes
/// per row, offsets of the codes, the scales and the F32 decode scales).
#[doc(hidden)]
pub fn quant_layout(k: i64, rows: i64) -> (i64, i64, [usize; 3]) {
    let ([codes, scales, dec, _], _) = layout(0, rows, k, 0);
    let (q_ld, s_ld) = q_strides(k);
    (q_ld, s_ld, [codes, scales, dec])
}

/// `x` as the op takes it: contiguous F32 or BF16.
fn input<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let x = if x.is_contiguous() { x } else { ctx.cont(x) };
    if x.ty() == types::F32 || x.ty() == types::BF16 {
        x
    } else {
        ctx.cast(x, types::F32)
    }
}

/// `legion_nvfp4_a4`'s act: 0 F32, 1 relu(v)² as BF16, 2 BF16.
fn act_code(act: Act) -> i32 {
    match act {
        Act::None => 0,
        Act::ReluSqr => 1,
        Act::Bf16 => 2,
    }
}

fn out_type(act: Act) -> ffi::ggml_type {
    if act == Act::None {
        types::F32
    } else {
        types::BF16
    }
}

/// `scale · (w · x)` with 4-bit activations, through the epilogue `act`: `w` an NVFP4 `[k, m]`
/// (see [`supports`]), `x` `[k, n, ..]` (F32 or BF16), `scale` an optional F32 `[1]`; out
/// `[m, n, ..]` of `act`'s type.
pub fn mul_mat_act<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    act: Act,
) -> Tensor<'a> {
    dense(ctx, w, x, scale, act, None)
}

/// [`mul_mat`] plus `res` (F32, contiguous, the output's shape `[m, n, ..]`) added in the
/// GEMM's epilogue with one rounding, `fl(fl(scale · (w · x)) + res)`: bit-identical to the
/// matmul followed by `ctx.add(.., res)`.
pub fn mul_mat_add<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    res: Tensor<'a>,
) -> Tensor<'a> {
    dense(ctx, w, x, scale, Act::None, Some(res))
}

fn dense<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    act: Act,
    res: Option<Tensor<'a>>,
) -> Tensor<'a> {
    let [k, m, w2, _] = w.ne();
    assert!(
        super::nvfp4_mm::supports(w) && w2 == 1,
        "unsupported NVFP4 weight {:?}",
        w.ne()
    );
    assert_eq!(
        x.ne()[0],
        k,
        "NVFP4 W4A4: x rows of {} for k = {k}",
        x.ne()[0]
    );
    if let Some(s) = scale {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [1, 1, 1, 1]),
            "a per-tensor scale"
        );
    }
    let x = input(ctx, x);
    let [_, n1, n2, n3] = x.ne();
    let rows = n1 * n2 * n3;
    let ty = out_type(act);
    let esize = crate::ggml::row_size(ty, 1);
    let (_, total) = layout((m * rows) as usize * esize, rows, k, 0);
    let mut args = vec![w, x];
    args.extend(scale);
    if let Some(r) = res {
        assert!(
            act == Act::None
                && r.ty() == types::F32
                && r.is_contiguous()
                && r.ne() == [m, n1, n2, n3],
            "an NVFP4 W4A4 residual is contiguous F32 of the output's shape"
        );
        args.push(r);
    }
    let node = ctx.external_with(
        &A4_MM,
        ty,
        [(total / esize) as i64, 1, 1, 1],
        &args,
        &[scale.is_some() as i32, act_code(act), res.is_some() as i32],
    );
    let e = esize;
    ctx.view_4d(
        node,
        [m, n1, n2, n3],
        [
            m as usize * e,
            (m * n1) as usize * e,
            (m * n1 * n2) as usize * e,
        ],
        0,
    )
}

/// [`mul_mat_act`] without an epilogue: F32 out.
pub fn mul_mat<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Option<Tensor<'a>>,
) -> Tensor<'a> {
    mul_mat_act(ctx, w, x, scale, Act::None)
}

/// How many weights [`mul_mat_multi`] takes.
pub const MULTI_MAX: usize = 3;

/// [`mul_mat`] of up to [`MULTI_MAX`] weights `ws` (each with its optional per-tensor scale)
/// over one input as one op: the activations are quantized once, and with `norm` (`(nw,
/// eps)`) the input is `mul(rms_norm(x, eps), nw)` normed in that quantization as in
/// [`swiglu_norm`] ([`rms_norm_fits`] on CUDA). F32 outs `[m_i, n, ..]`, each the bits of its
/// own [`mul_mat`] (attention's q, k and v projections: one quantization instead of three).
pub fn mul_mat_multi<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Option<Tensor<'a>>)],
    x: Tensor<'a>,
    norm: Option<(Tensor<'a>, f32)>,
) -> Vec<Tensor<'a>> {
    let [_, n1, n2, n3] = x.ne();
    let node = multi_node(ctx, ws, x, norm, None);
    multi_views(ctx, node, ws, [n1, n2, n3])
}

/// [`mul_mat_multi`] over the `x.ne()[1]` columns from `col0` of a step's `n` (a part of
/// them, e.g. half; `x` 2-D): the node writes its outputs at those columns of the step's
/// outputs, `[m_i, n]` each back to back. `into`: the node of another part of the same step
/// and weights, whose memory this node's outputs go into (a view of it); `None`: the node
/// holds every part's outputs. Each column gets the bits of [`mul_mat_multi`] over the step's
/// whole `x` (per-token quantization, the same MMAs at every batch over
/// [`crate::model::core::linear::NVFP4_A4_MIN_N`]). [`multi_part_outputs`] takes the outputs
/// from the last part's node. For models that run a step's per-token work in parts (#619).
pub fn mul_mat_multi_part<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Option<Tensor<'a>>)],
    x: Tensor<'a>,
    norm: Option<(Tensor<'a>, f32)>,
    n: i64,
    col0: i64,
    into: Option<Tensor<'a>>,
) -> Tensor<'a> {
    let [_, cols, a, b] = x.ne();
    assert!(
        (a, b) == (1, 1) && col0 >= 0 && col0 + cols <= n,
        "an NVFP4 W4A4 part: 2-D x of {cols} columns from {col0} of {n}"
    );
    multi_node(ctx, ws, x, norm, Some((n, col0, into)))
}

/// The outputs (`[m_i, n]`, F32) of the parts of [`mul_mat_multi_part`] whose last node is
/// `node`: every part's columns, read after that node.
pub fn multi_part_outputs<'a>(
    ctx: &'a Context,
    node: Tensor<'a>,
    ws: &[(Tensor<'a>, Option<Tensor<'a>>)],
    n: i64,
) -> Vec<Tensor<'a>> {
    multi_views(ctx, node, ws, [n, 1, 1])
}

/// Views of the back-to-back outputs `[m_i, n1, n2, n3]` of a multi node.
fn multi_views<'a>(
    ctx: &'a Context,
    node: Tensor<'a>,
    ws: &[(Tensor<'a>, Option<Tensor<'a>>)],
    [n1, n2, n3]: [i64; 3],
) -> Vec<Tensor<'a>> {
    let rows = n1 * n2 * n3;
    let mut off = 0usize;
    ws.iter()
        .map(|&(w, _)| {
            let m = w.ne()[1];
            let out = ctx.view_4d(
                node,
                [m, n1, n2, n3],
                [
                    m as usize * 4,
                    (m * n1) as usize * 4,
                    (m * n1 * n2) as usize * 4,
                ],
                off,
            );
            off += (m * rows) as usize * 4;
            out
        })
        .collect()
}

/// The node of [`mul_mat_multi`] (`part`: None) or of [`mul_mat_multi_part`] (`(n, col0,
/// into)`).
fn multi_node<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Option<Tensor<'a>>)],
    x: Tensor<'a>,
    norm: Option<(Tensor<'a>, f32)>,
    part: Option<(i64, i64, Option<Tensor<'a>>)>,
) -> Tensor<'a> {
    assert!(
        !ws.is_empty() && ws.len() <= MULTI_MAX,
        "{} weights for one NVFP4 W4A4 input",
        ws.len()
    );
    let k = x.ne()[0];
    for &(w, s) in ws {
        assert!(
            super::nvfp4_mm::supports(w) && w.ne()[2] == 1 && w.ne()[0] == k,
            "unsupported NVFP4 weight {:?} for k = {k}",
            w.ne()
        );
        if let Some(s) = s {
            assert_eq!(
                (s.ty(), s.ne()),
                (types::F32, [1, 1, 1, 1]),
                "a per-tensor scale"
            );
        }
    }
    let x = input(ctx, x);
    let [_, n1, n2, n3] = x.ne();
    // The step's columns: the outputs' and (any part's) scratch rows.
    let rows = part.map_or(n1 * n2 * n3, |(n, ..)| n);
    let m_sum: i64 = ws.iter().map(|(w, _)| w.ne()[1]).sum();
    let (_, total) = layout((m_sum * rows) as usize * 4, rows, k, 0);
    let mut args: Vec<Tensor<'a>> = ws.iter().map(|&(w, _)| w).collect();
    args.push(x);
    let mut mask = 0;
    for (i, &(_, s)) in ws.iter().enumerate() {
        if let Some(s) = s {
            args.push(s);
            mask |= 1 << i;
        }
    }
    let mut params = vec![ws.len() as i32, mask];
    if let Some((nw, eps)) = norm {
        assert!(
            x.ty() == types::F32 && nw.ty() == types::F32 && nw.ne() == [k, 1, 1, 1],
            "an NVFP4 W4A4 norm takes F32 x and an F32 [k] weight"
        );
        args.push(nw);
        params.extend([1, eps.to_bits() as i32]);
    }
    let shape = [(total / 4) as i64, 1, 1, 1];
    let mut into = None;
    if let Some((n, col0, other)) = part {
        // Params 4 and 5: the step's columns and this part's first (0, 0: a whole node).
        params.resize(4, 0);
        params.extend([n as i32, col0 as i32]);
        if let Some(t) = other {
            assert_eq!(
                t.ne(),
                shape,
                "an NVFP4 W4A4 part of another step or weights"
            );
            // A source past the ones the kernels read: this node runs after it.
            args.push(t);
            into = Some(t);
        }
    }
    let node = ctx.external_with(&A4_MM_MULTI, types::F32, shape, &args, &params);
    if let Some(t) = into {
        // The node writes into `t`'s memory: ggml's allocator gives a view no memory of its
        // own and keeps `t` alive while the view is used (as `tp_net::micro::finish`).
        // SAFETY: a fresh node, not allocated yet; `t` is a node of the same graph, ahead of
        // it (one of its sources) and of its shape.
        unsafe {
            let raw = node.raw();
            let t = t.raw();
            // A part into a part: the memory's owner.
            (*raw).view_src = if (*t).view_src.is_null() {
                t
            } else {
                (*t).view_src
            };
            (*raw).view_offs = 0;
        }
    }
    node
}

/// The CPU implementation of [`mul_mat_multi`].
unsafe fn cpu_mm_multi(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let [count, mask, has_norm, eps, whole, col0, ..] = external_params(dst);
    let count = count as usize;
    // SAFETY: a node made by `mul_mat_multi`: host tensors, x contiguous.
    unsafe {
        let x = &*dst.src[count];
        let k = x.ne[0] as usize;
        let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
        // A part's outputs: its columns from `col0` of the step's `whole` (`mul_mat_multi_part`).
        let (n_out, col0) = if whole > 0 {
            (whole as usize, col0 as usize)
        } else {
            (n, 0)
        };
        let n_scales = (mask as u32).count_ones() as usize;
        let xq = if has_norm != 0 {
            let nw = values(&*dst.src[count + 1 + n_scales], k);
            let eps = f32::from_bits(eps as u32);
            values(x, k * n)
                .chunks_exact(k)
                .map(|r| dequantize(&quantize(&rms_norm_row(r, &nw, eps))))
                .collect()
        } else {
            quantized_rows(x, k, n)
        };
        let mut out = dst.data as *mut f32;
        let mut si = count + 1;
        for i in 0..count {
            let w = &*dst.src[i];
            let scale = if mask & (1 << i) != 0 {
                si += 1;
                *((*dst.src[si - 1]).data as *const f32)
            } else {
                1.0
            };
            let m = w.ne[1] as usize;
            for j in (ith..m).step_by(nth) {
                let row = weight_row(w, 0, j);
                for (t, xr) in xq.iter().enumerate() {
                    *out.add((col0 + t) * m + j) = dot(&row, xr) * scale;
                }
            }
            out = out.add(m * n_out);
        }
    }
}

/// The expert matmul with 4-bit activations, as [`super::nvfp4_mm::mul_mat_id_act`]: experts
/// `w` `[k, m, n_expert]`, `x` `[k, n_x, n_tok]` (`n_x` 1 or `n_used`), `ids` I32 `[n_used,
/// n_tok]`, per-expert F32 `scale` `[n_expert]`; out `[m, n_used, n_tok]` of `act`'s type.
pub fn mul_mat_id_act<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    act: Act,
) -> Tensor<'a> {
    mul_mat_id_node(ctx, w, x, ids, scale, act, false)
}

/// [`mul_mat_id_act`] of the result `x` (`[k, n_used, n_tok]`) of a [`swiglu_id_quantized`]
/// node, reading the codes, scales and decode scales that node left instead of quantizing
/// `x` (#1375): the same bits.
pub fn mul_mat_id_quantized<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    act: Act,
) -> Tensor<'a> {
    // SAFETY: a tensor of `ctx`; its view source, if any, too.
    let quantized = unsafe {
        let t = &*x.raw();
        !t.view_src.is_null()
            && t.view_offs == 0
            && crate::ggml::op_of(t.view_src).is_some_and(|op| std::ptr::eq(op, &A4_SWIGLU_ID))
            && external_params(&*t.view_src)[3] == 1
    };
    assert!(
        quantized && x.ne()[1] == ids.ne()[0] && x.ty() == types::BF16,
        "NVFP4 W4A4 mul_mat_id: x is not a quantized SwiGLU's result"
    );
    mul_mat_id_node(ctx, w, x, ids, scale, act, true)
}

fn mul_mat_id_node<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    act: Act,
    quantized: bool,
) -> Tensor<'a> {
    assert!(
        super::nvfp4_mm::supports(w),
        "unsupported NVFP4 experts {:?}",
        w.ne()
    );
    let [k, m, n_expert, _] = w.ne();
    let [n_used, n_tok, _, _] = ids.ne();
    let [xk, n_x, xt, _] = x.ne();
    assert_eq!(xk, k, "NVFP4 W4A4 mul_mat_id: x rows of {xk} for k = {k}");
    assert!(
        (n_x == 1 || n_x == n_used) && xt == n_tok,
        "NVFP4 W4A4 mul_mat_id: x {:?} for ids {:?}",
        x.ne(),
        ids.ne()
    );
    assert!(
        n_expert <= 1024,
        "NVFP4 W4A4 mul_mat_id: {n_expert} experts"
    );
    assert_eq!(ids.ty(), types::I32);
    if let Some(s) = scale {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [n_expert, 1, 1, 1]),
            "a per-expert scale"
        );
    }
    let x = input(ctx, x);
    let ids = if ids.is_contiguous() {
        ids
    } else {
        ctx.cont(ids)
    };
    let ty = out_type(act);
    let esize = crate::ggml::row_size(ty, 1);
    let plan = super::nvfp4_mm::plan_len(n_expert, n_used * n_tok);
    let (_, total) = layout((m * n_used * n_tok) as usize * esize, n_x * n_tok, k, plan);
    let mut args = vec![w, x, ids];
    args.extend(scale);
    let node = ctx.external_with(
        &A4_MM_ID,
        ty,
        [(total / esize) as i64, 1, 1, 1],
        &args,
        &[scale.is_some() as i32, act_code(act), quantized as i32],
    );
    ctx.view_3d(
        node,
        [m, n_used, n_tok],
        [m as usize * esize, (m * n_used) as usize * esize],
        0,
    )
}

/// [`mul_mat_id_act`] without an epilogue: F32 out.
pub fn mul_mat_id<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    scale: Option<Tensor<'a>>,
) -> Tensor<'a> {
    mul_mat_id_act(ctx, w, x, ids, scale, Act::None)
}

/// Where [`mul_mat_id_weighted`]'s node keeps the BF16 expert outputs: after the result
/// (`out` bytes), the quantized activations of `rows` rows of `k` and the plan, 256-aligned.
fn weighted_mid(out: usize, rows: i64, k: i64, n_expert: i64, pairs: i64) -> usize {
    let (_, end) = layout(out, rows, k, super::nvfp4_mm::plan_len(n_expert, pairs));
    end.div_ceil(256) * 256
}

/// A MoE layer's routed experts, weighted and summed: `Σ_s weights[s, t] · scale[e] · (w_e ·
/// x)` over the `n_used` slots `s` of each token `t` (expert `e = ids[s, t]`), in slot order,
/// with 4-bit activations. `w`, `x`, `ids`, `scale` as [`mul_mat_id_act`]; `weights` F32 with
/// `n_used · n_tok` elements (`[1, n_used, n_tok]` as the router makes them). F32 `[m,
/// n_tok]`. The weighted expert outputs are rounded to BF16 before the sum (as vLLM's MoE
/// sums them), which halves what the GEMM writes and the sum reads.
pub fn mul_mat_id_weighted<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    scale: Option<Tensor<'a>>,
    weights: Tensor<'a>,
) -> Tensor<'a> {
    assert!(
        super::nvfp4_mm::supports(w),
        "unsupported NVFP4 experts {:?}",
        w.ne()
    );
    let [k, m, n_expert, _] = w.ne();
    let [n_used, n_tok, _, _] = ids.ne();
    let [xk, n_x, xt, _] = x.ne();
    assert_eq!(xk, k, "NVFP4 W4A4 experts: x rows of {xk} for k = {k}");
    assert!((n_x == 1 || n_x == n_used) && xt == n_tok);
    assert!(n_expert <= 1024 && ids.ty() == types::I32);
    assert_eq!(weights.ty(), types::F32);
    assert_eq!(
        weights.ne().iter().product::<i64>(),
        n_used * n_tok,
        "routing weights"
    );
    if let Some(s) = scale {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [n_expert, 1, 1, 1]),
            "a per-expert scale"
        );
    }
    let x = input(ctx, x);
    let ids = if ids.is_contiguous() {
        ids
    } else {
        ctx.cont(ids)
    };
    let weights = if weights.is_contiguous() {
        weights
    } else {
        ctx.cont(weights)
    };
    let out = (m * n_tok) as usize * 4;
    let total = weighted_mid(out, n_x * n_tok, k, n_expert, n_used * n_tok)
        + (m * n_used * n_tok) as usize * 2;
    let mut args = vec![w, x, ids, weights];
    args.extend(scale);
    let node = ctx.external_with(
        &A4_MM_ID_W,
        types::F32,
        [total.div_ceil(4) as i64, 1, 1, 1],
        &args,
        &[scale.is_some() as i32],
    );
    ctx.view_2d(node, [m, n_tok], m as usize * 4, 0)
}

/// `silu(sg · (wg · x)) ⊙ (su · (wu · x))` with 4-bit activations, as
/// [`super::nvfp4_mm::swiglu`]: BF16 `[m, n, ..]`.
pub fn swiglu<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_with(ctx, wg, wu, x, sg, su, None, false)
}

/// [`swiglu`] with the tanh GELU of the gate (as ggml's `geglu_split`) for silu: Gemma 4's
/// GeGLU FFN, BF16 `[m, n, ..]`.
pub fn geglu<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_with(ctx, wg, wu, x, sg, su, None, true)
}

/// [`geglu`] of `mul(rms_norm(x, eps), nw)`, the norm in the quantization as [`swiglu_norm`].
#[allow(clippy::too_many_arguments)]
pub fn geglu_norm<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    nw: Tensor<'a>,
    eps: f32,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_with(ctx, wg, wu, x, sg, su, Some((nw, eps)), true)
}

/// [`swiglu`] of `mul(rms_norm(x, eps), nw)` (ggml's ops; `x` F32 `[k, n, ..]`, `nw` F32 `[k]`)
/// with the norm in the activations' quantization: one kernel instead of ggml's norm and the
/// quantization of its output, the same bits ([`rms_norm_fits`] on CUDA).
#[allow(clippy::too_many_arguments)]
pub fn swiglu_norm<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    nw: Tensor<'a>,
    eps: f32,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_with(ctx, wg, wu, x, sg, su, Some((nw, eps)), false)
}

/// [`swiglu_norm`] of the tokens `at..at + rows` of a node `q` that holds the sums of `width`
/// tokens and their norm's quantized rows already ([`normed_layout`]: a tensor-parallel finish
/// with [`crate::tp_net::Norm`]'s `a4`, or [`sum_rms_quant_op`]), the GEMM alone: the bits of
/// [`swiglu_norm`] of those sums with that norm (the same codes, scales and decode scales into
/// the same GEMM at the same batch), BF16 `[m, rows]`.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_quantized<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    q: Tensor<'a>,
    (at, rows, width): (i64, i64, i64),
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    assert!(
        super::nvfp4_mm::supports(wg)
            && super::nvfp4_mm::supports(wu)
            && wg.ne() == wu.ne()
            && wg.nb() == wu.nb()
            && wg.ne()[2] == 1,
        "unsupported NVFP4 gate / up {:?} {:?}",
        wg.ne(),
        wu.ne()
    );
    let [k, m, _, _] = wg.ne();
    let (_, bytes) = normed_layout(k, width);
    assert!(
        q.ty() == types::I8 && q.is_contiguous() && q.elements() >= bytes,
        "NVFP4 W4A4 SwiGLU: a normed node of {width} tokens of {k}"
    );
    assert!(
        at >= 0 && rows > 0 && at + rows <= width,
        "NVFP4 W4A4 SwiGLU: tokens {at}..{} of {width}",
        at + rows
    );
    for s in [sg, su].into_iter().flatten() {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [1, 1, 1, 1]),
            "a per-tensor scale"
        );
    }
    let mut args = vec![wg, wu, q];
    args.extend(sg);
    args.extend(su);
    let params = [
        sg.is_some() as i32,
        su.is_some() as i32,
        0,
        0,
        0,
        1,
        at as i32,
        rows as i32,
        width as i32,
    ];
    let node = ctx.external_with(&A4_SWIGLU, types::BF16, [m * rows, 1, 1, 1], &args, &params);
    ctx.view_2d(node, [m, rows], m as usize * 2, 0)
}

/// The tokens and the node's [`swiglu_quantized`] reads: `(at, rows, width)` when the node is
/// one (its params `pre` set).
fn quantized_part(p: &[i32]) -> Option<(usize, usize, usize)> {
    (p[5] != 0).then(|| (p[6] as usize, p[7] as usize, p[8] as usize))
}

/// The longest row [`swiglu_norm`]'s CUDA kernel normalizes (its rows sit in shared memory).
pub const RMS_MAX_K: i64 = 8192;

/// Whether [`swiglu_norm`] takes `x` normed by `nw` on this GPU: F32, contiguous, rows of `k`
/// a multiple of 64 up to [`RMS_MAX_K`], `nw` F32 `[k]` in device memory.
pub fn rms_norm_fits(x: Tensor<'_>, nw: Tensor<'_>) -> bool {
    let k = x.ne()[0];
    device_supported()
        && x.ty() == types::F32
        && x.is_contiguous()
        && k % 64 == 0
        && k <= RMS_MAX_K
        && nw.ty() == types::F32
        && nw.is_contiguous()
        && nw.ne() == [k, 1, 1, 1]
        && !nw.is_host()
}

/// Params: has_sg, has_su, has_norm, the norm's eps bits, gelu.
#[allow(clippy::too_many_arguments)]
fn swiglu_with<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
    norm: Option<(Tensor<'a>, f32)>,
    gelu: bool,
) -> Tensor<'a> {
    assert!(
        super::nvfp4_mm::supports(wg)
            && super::nvfp4_mm::supports(wu)
            && wg.ne() == wu.ne()
            && wg.nb() == wu.nb()
            && wg.ne()[2] == 1,
        "unsupported NVFP4 gate / up {:?} {:?}",
        wg.ne(),
        wu.ne()
    );
    let [k, m, _, _] = wg.ne();
    assert_eq!(
        x.ne()[0],
        k,
        "NVFP4 W4A4 SwiGLU: x rows of {} for k = {k}",
        x.ne()[0]
    );
    for s in [sg, su].into_iter().flatten() {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [1, 1, 1, 1]),
            "a per-tensor scale"
        );
    }
    let x = input(ctx, x);
    let [_, n1, n2, n3] = x.ne();
    let rows = n1 * n2 * n3;
    let (_, total) = layout((m * rows) as usize * 2, rows, k, 0);
    let mut args = vec![wg, wu, x];
    args.extend(sg);
    args.extend(su);
    let mut params = vec![sg.is_some() as i32, su.is_some() as i32];
    if let Some((nw, eps)) = norm {
        assert!(
            x.ty() == types::F32 && nw.ty() == types::F32 && nw.ne() == [k, 1, 1, 1],
            "an NVFP4 W4A4 SwiGLU norm takes F32 x and an F32 [k] weight"
        );
        args.push(nw);
        params.extend([1, eps.to_bits() as i32]);
    } else {
        params.extend([0, 0]);
    }
    params.push(gelu as i32);
    let node = ctx.external_with(
        &A4_SWIGLU,
        types::BF16,
        [(total / 2) as i64, 1, 1, 1],
        &args,
        &params,
    );
    ctx.view_4d(
        node,
        [m, n1, n2, n3],
        [
            m as usize * 2,
            (m * n1) as usize * 2,
            (m * n1 * n2) as usize * 2,
        ],
        0,
    )
}

/// [`swiglu`] for routed experts, with 4-bit activations: `silu(sg[e] · (wg[e] · x)) ⊙ (su[e] ·
/// (wu[e] · x))` for each token and its experts `e` from `ids` (I32 `[n_used, n_tok]`), NVFP4
/// `wg` and `wu` of the same shape `[k, m, n_expert]`, `x` `[k, n_x, n_tok]` (`n_x` 1 or
/// `n_used`) and optional F32 `[n_expert]` per-expert scales: F32 `[m, n_used, n_tok]`, the down
/// [`mul_mat_id`]'s input. On CUDA one grouped GEMM that quantizes `x` once; the same bits as
/// the two [`mul_mat_id`]s, ggml-cuda's `silu` and its `mul` (each output is the same F32 sum
/// and the same epilogue arithmetic).
pub fn swiglu_id<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_id_out(ctx, wg, wu, x, ids, sg, su, false)
}

/// [`swiglu_id`], with `bf16` its outputs rounded to BF16 (BF16 `[m, n_used, n_tok]`, #1375):
/// half the bytes the GEMM writes and the down matmul's quantization reads, which then
/// quantizes the rounded values (other bits than the F32 path).
#[allow(clippy::too_many_arguments)]
pub fn swiglu_id_out<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
    bf16: bool,
) -> Tensor<'a> {
    swiglu_id_node(ctx, wg, wu, x, ids, (sg, su), bf16, false)
}

/// Where a node of [`swiglu_id_quantized`] keeps its rows quantized for the down GEMM, after
/// its BF16 rows (`out` bytes): the codes, scales and decode scales of `pairs` rows of `m`, as
/// [`layout`] lays them out; and the end of that part.
fn rows_quant_at(out: usize, pairs: i64, m: i64) -> ([usize; 3], usize) {
    let base = out.div_ceil(256) * 256;
    let ([codes, scales, dec, end], _) = layout(0, pairs, m, 0);
    ([base + codes, base + scales, base + dec], base + end)
}

/// [`swiglu_id_out`] with BF16 outputs, which the node also leaves quantized for the down
/// matmul (#1375): [`mul_mat_id_quantized`] of its result reads those codes instead of
/// quantizing the rows itself. The activation-stationary gate/up GEMM
/// ([`set_gateup_stationary`]) quantizes each pair's row as soon as it is whole; elsewhere the
/// node quantizes its rows after the GEMM. Either way the codes, scales and decode scales of
/// the quantizer on the BF16 rows: the bits of [`swiglu_id_out`] then [`mul_mat_id_act`].
#[allow(clippy::too_many_arguments)]
pub fn swiglu_id_quantized<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    sg: Option<Tensor<'a>>,
    su: Option<Tensor<'a>>,
) -> Tensor<'a> {
    swiglu_id_node(ctx, wg, wu, x, ids, (sg, su), true, true)
}

#[allow(clippy::too_many_arguments)]
fn swiglu_id_node<'a>(
    ctx: &'a Context,
    wg: Tensor<'a>,
    wu: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    (sg, su): (Option<Tensor<'a>>, Option<Tensor<'a>>),
    bf16: bool,
    quant: bool,
) -> Tensor<'a> {
    assert!(
        super::nvfp4_mm::supports(wg)
            && super::nvfp4_mm::supports(wu)
            && wg.ne() == wu.ne()
            && wg.nb() == wu.nb(),
        "unsupported NVFP4 gate / up experts {:?} {:?}",
        wg.ne(),
        wu.ne()
    );
    let [k, m, n_expert, _] = wg.ne();
    let [n_used, n_tok, _, _] = ids.ne();
    let [xk, n_x, xt, _] = x.ne();
    assert_eq!(
        xk, k,
        "NVFP4 W4A4 SwiGLU experts: x rows of {xk} for k = {k}"
    );
    assert!(
        !quant || m % 64 == 0,
        "NVFP4 W4A4 SwiGLU experts: quantized rows of {m}"
    );
    assert!(
        (n_x == 1 || n_x == n_used) && xt == n_tok,
        "NVFP4 W4A4 SwiGLU experts: x {:?} for ids {:?}",
        x.ne(),
        ids.ne()
    );
    assert!(
        n_expert <= 1024,
        "NVFP4 W4A4 SwiGLU experts: {n_expert} experts"
    );
    assert_eq!(ids.ty(), types::I32);
    for s in [sg, su].into_iter().flatten() {
        assert_eq!(
            (s.ty(), s.ne()),
            (types::F32, [n_expert, 1, 1, 1]),
            "a per-expert scale"
        );
    }
    let x = input(ctx, x);
    let ids = if ids.is_contiguous() {
        ids
    } else {
        ctx.cont(ids)
    };
    let plan = super::nvfp4_mm::plan_len(n_expert, n_used * n_tok);
    let (ty, esize) = if bf16 {
        (types::BF16, 2)
    } else {
        (types::F32, 4)
    };
    let mut out = (m * n_used * n_tok) as usize * esize;
    if quant {
        out = rows_quant_at(out, n_used * n_tok, m).1;
    }
    let (_, total) = layout(out, n_x * n_tok, k, plan);
    let mut args = vec![wg, wu, x, ids];
    args.extend(sg);
    args.extend(su);
    let node = ctx.external_with(
        &A4_SWIGLU_ID,
        ty,
        [total.div_ceil(esize) as i64, 1, 1, 1],
        &args,
        &[
            sg.is_some() as i32,
            su.is_some() as i32,
            bf16 as i32,
            quant as i32,
        ],
    );
    ctx.view_3d(
        node,
        [m, n_used, n_tok],
        [m as usize * esize, (m * n_used) as usize * esize],
        0,
    )
}

/// Rows of a contiguous F32 or BF16 host tensor as F32, `len` elements.
///
/// # Safety
/// `x` is such a tensor with at least `len` elements.
unsafe fn values(x: &ffi::ggml_tensor, len: usize) -> Vec<f32> {
    // SAFETY: as documented.
    unsafe {
        if x.type_ == types::BF16 {
            std::slice::from_raw_parts(x.data as *const u16, len)
                .iter()
                .map(|&b| f32::from_bits((b as u32) << 16))
                .collect()
        } else {
            std::slice::from_raw_parts(x.data as *const f32, len).to_vec()
        }
    }
}

/// Every row of `x` (`rows` of `k`) quantized and dequantized.
///
/// # Safety
/// As [`values`].
unsafe fn quantized_rows(x: &ffi::ggml_tensor, k: usize, rows: usize) -> Vec<Vec<f32>> {
    // SAFETY: as documented.
    let xs = unsafe { values(x, k * rows) };
    xs.chunks_exact(k)
        .map(|r| dequantize(&quantize(r)))
        .collect()
}

/// `w`'s row `j` of expert `e`, dequantized.
///
/// # Safety
/// `w` is an NVFP4 host tensor with that row.
unsafe fn weight_row(w: &ffi::ggml_tensor, e: usize, j: usize) -> Vec<f32> {
    let k = w.ne[0] as usize;
    // SAFETY: as documented.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (w.data as *const u8).add(e * w.nb[2] + j * w.nb[1]),
            k / 64 * BLOCK_BYTES as usize,
        )
    };
    crate::ggml::dequantize(types::NVFP4, bytes, k)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

/// `v` rounded to the nearest BF16 (ties to even), as `__float2bfloat16_rn`.
fn bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Stores `v` through the epilogue `act` (1: relu² as BF16) at element `i` of `out`.
///
/// # Safety
/// `out` holds `i + 1` elements of the epilogue's output type.
unsafe fn store(out: *mut u8, i: usize, v: f32, act: i32) {
    // SAFETY: as documented.
    unsafe {
        if act == 1 {
            *(out as *mut u16).add(i) = bf16_bits(v.max(0.0) * v.max(0.0));
        } else if act == 2 {
            *(out as *mut u16).add(i) = bf16_bits(v);
        } else {
            *(out as *mut f32).add(i) = v;
        }
    }
}

/// The CPU implementation of [`quantize_op`] (one thread; padding stays zero).
unsafe fn cpu_quant(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `quantize_op`: host tensors, x contiguous.
    unsafe {
        let x = &*dst.src[0];
        let k = x.ne[0];
        let rows = x.ne[1] * x.ne[2] * x.ne[3];
        let (q_ld, s_ld, [codes, scales, dec]) = quant_layout(k, rows);
        let out = std::slice::from_raw_parts_mut(dst.data as *mut u8, dst.ne[0] as usize);
        out.fill(0);
        let xs = values(x, (k * rows) as usize);
        for (r, row) in xs.chunks_exact(k as usize).enumerate() {
            let q = quantize(row);
            let c = codes + r * q_ld as usize;
            out[c..c + q.codes.len()].copy_from_slice(&q.codes);
            let s = scales + r * s_ld as usize;
            out[s..s + q.scales.len()].copy_from_slice(&q.scales);
            out[dec + 4 * r..dec + 4 * r + 4].copy_from_slice(&q.dec.to_ne_bytes());
        }
    }
}

/// The CPU implementation of [`mul_mat_act`]: every thread quantizes the activations (the op
/// has no barrier between the two phases), then takes every `nth` weight row.
unsafe fn cpu_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let [has_scale, act, has_res, ..] = external_params(dst);
    // SAFETY: a node made by `mul_mat_act` or `mul_mat_add`: host tensors, x and the residual
    // contiguous.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let scale = if has_scale != 0 {
            *((*dst.src[2]).data as *const f32)
        } else {
            1.0
        };
        let res = (has_res != 0).then(|| (*dst.src[2 + has_scale as usize]).data as *const f32);
        let (k, m) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
        let xq = quantized_rows(x, k, n);
        let out = dst.data as *mut u8;
        for j in (ith..m).step_by(nth) {
            let row = weight_row(w, 0, j);
            for (t, xr) in xq.iter().enumerate() {
                let v = dot(&row, xr) * scale;
                match res {
                    Some(r) => *(out as *mut f32).add(t * m + j) = v + *r.add(t * m + j),
                    None => store(out, t * m + j, v, act),
                }
            }
        }
    }
}

/// `mul(rms_norm(x, eps), w)` of one row as ggml's CPU ops compute it (F64 sum of the F32
/// squares).
fn rms_norm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sum: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
}

/// The CPU implementation of [`mul_mat_id_act`].
unsafe fn cpu_mm_id(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let [has_scale, act, ..] = external_params(dst);
    // SAFETY: a node made by `mul_mat_id_act`: contiguous host tensors as checked there.
    unsafe {
        let (w, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let scale = (has_scale != 0).then(|| (*dst.src[3]).data as *const f32);
        let (k, m) = (w.ne[0] as usize, w.ne[1] as usize);
        let (n_used, n_tok) = (ids.ne[0] as usize, ids.ne[1] as usize);
        let n_x = x.ne[1] as usize;
        let xq = quantized_rows(x, k, n_x * n_tok);
        let out = dst.data as *mut u8;
        for j in (ith..m).step_by(nth) {
            for t in 0..n_tok {
                for s in 0..n_used {
                    // An id of -1 (`nvfp4_mm::skips`): no expert, a zero.
                    let Ok(e) = usize::try_from(*(ids.data as *const i32).add(t * n_used + s))
                    else {
                        store(out, (t * n_used + s) * m + j, 0.0, act);
                        continue;
                    };
                    let sc = scale.map_or(1.0, |p| *p.add(e));
                    let xr = &xq[t * n_x + if n_x == 1 { 0 } else { s }];
                    let v = dot(&weight_row(w, e, j), xr) * sc;
                    store(out, (t * n_used + s) * m + j, v, act);
                }
            }
        }
    }
}

/// The CPU implementation of [`mul_mat_id_weighted`].
unsafe fn cpu_mm_id_weighted(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let [has_scale, ..] = external_params(dst);
    // SAFETY: a node made by `mul_mat_id_weighted`: contiguous host tensors as checked there.
    unsafe {
        let (w, x, ids, weights) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let scale = (has_scale != 0).then(|| (*dst.src[4]).data as *const f32);
        let (k, m) = (w.ne[0] as usize, w.ne[1] as usize);
        let (n_used, n_tok) = (ids.ne[0] as usize, ids.ne[1] as usize);
        let n_x = x.ne[1] as usize;
        let xq = quantized_rows(x, k, n_x * n_tok);
        let out = dst.data as *mut f32;
        let pw = weights.data as *const f32;
        for j in (ith..m).step_by(nth) {
            for t in 0..n_tok {
                let mut sum = 0f32;
                for s in 0..n_used {
                    let q = t * n_used + s;
                    let e = *(ids.data as *const i32).add(q) as usize;
                    let sc = scale.map_or(1.0, |p| *p.add(e));
                    let xr = &xq[t * n_x + if n_x == 1 { 0 } else { s }];
                    let v = dot(&weight_row(w, e, j), xr) * sc * *pw.add(q);
                    sum += f32::from_bits((bf16_bits(v) as u32) << 16);
                }
                *out.add(t * m + j) = sum;
            }
        }
    }
}

/// The CPU implementation of [`swiglu`].
unsafe fn cpu_swiglu(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let p = external_params(dst);
    let [has_g, has_u, has_norm, eps, gelu, ..] = p;
    // SAFETY: a node made by `swiglu_with` (or `swiglu_quantized`): host tensors, x contiguous.
    unsafe {
        let (wg, wu, x) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let value = |on: i32, i: usize| {
            if on != 0 {
                *((*dst.src[i]).data as *const f32)
            } else {
                1.0
            }
        };
        let sg = value(has_g, 3);
        let su = value(has_u, 3 + has_g as usize);
        let (k, m) = (wg.ne[0] as usize, wg.ne[1] as usize);
        let part = quantized_part(&p);
        let n = match part {
            Some((_, rows, _)) => rows,
            None => (x.ne[1] * x.ne[2] * x.ne[3]) as usize,
        };
        let xq = if let Some((at, rows, width)) = part {
            let ([codes, scales, dec], _) = normed_layout(k as i64, width as i64);
            let (q_ld, s_ld) = q_strides(k as i64);
            let base = x.data as *const u8;
            (at..at + rows)
                .map(|t| {
                    let at = |off: usize, len: usize| {
                        std::slice::from_raw_parts(base.add(off), len).to_vec()
                    };
                    dequantize(&Quantized {
                        codes: at(codes + t * q_ld as usize, k / 2),
                        scales: at(scales + t * s_ld as usize, k / 16),
                        dec: (base.add(dec + 4 * t) as *const f32).read_unaligned(),
                    })
                })
                .collect()
        } else if has_norm != 0 {
            let nw = values(&*dst.src[3 + (has_g + has_u) as usize], k);
            let eps = f32::from_bits(eps as u32);
            values(x, k * n)
                .chunks_exact(k)
                .map(|r| dequantize(&quantize(&rms_norm_row(r, &nw, eps))))
                .collect()
        } else {
            quantized_rows(x, k, n)
        };
        let out = dst.data as *mut u16;
        for j in (ith..m).step_by(nth) {
            let (rg, ru) = (weight_row(wg, 0, j), weight_row(wu, 0, j));
            for (t, xr) in xq.iter().enumerate() {
                let g = dot(&rg, xr) * sg;
                let a = if gelu != 0 {
                    super::nvfp4_mm::gelu_tanh(g)
                } else {
                    g / (1.0 + (-g).exp())
                };
                *out.add(t * m + j) = bf16_bits(a * (dot(&ru, xr) * su));
            }
        }
    }
}

/// The CPU implementation of [`swiglu_id`]: per (token, slot), the gate and up sums as
/// [`cpu_mm_id`] makes them, then `silu(gate) · up` in F32.
unsafe fn cpu_swiglu_id(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let [has_g, has_u, bf16, ..] = external_params(dst);
    let act = if bf16 != 0 { 2 } else { 0 };
    // SAFETY: a node made by `swiglu_id`: contiguous host tensors as checked there.
    unsafe {
        let (wg, wu, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let sg = (has_g != 0).then(|| (*dst.src[4]).data as *const f32);
        let su = (has_u != 0).then(|| (*dst.src[4 + has_g as usize]).data as *const f32);
        let (k, m) = (wg.ne[0] as usize, wg.ne[1] as usize);
        let (n_used, n_tok) = (ids.ne[0] as usize, ids.ne[1] as usize);
        let n_x = x.ne[1] as usize;
        let xq = quantized_rows(x, k, n_x * n_tok);
        let out = dst.data as *mut u8;
        for j in (ith..m).step_by(nth) {
            for t in 0..n_tok {
                for s in 0..n_used {
                    let q = t * n_used + s;
                    // An id of -1 (`nvfp4_mm::skips`): no expert, a zero.
                    let Ok(e) = usize::try_from(*(ids.data as *const i32).add(q)) else {
                        store(out, q * m + j, 0.0, act);
                        continue;
                    };
                    let xr = &xq[t * n_x + if n_x == 1 { 0 } else { s }];
                    let g = dot(&weight_row(wg, e, j), xr) * sg.map_or(1.0, |p| *p.add(e));
                    let u = dot(&weight_row(wu, e, j), xr) * su.map_or(1.0, |p| *p.add(e));
                    store(out, q * m + j, g / (1.0 + (-g).exp()) * u, act);
                }
            }
        }
    }
}

/// Grouped matmuls ([`mul_mat_id_act`], [`swiglu_id`], [`mul_mat_id_weighted`]) of up to this
/// many tokens take the decode kernel ([`Grouped::Mv`]), larger ones the GEMM. A batch this
/// small has a few tokens per expert (Qwen3.8-Flash-Next, 64 tokens: 640 pairs over 512
/// experts), so the matmul is bound by the weight stream.
pub const MV_MAX_TOKENS: i64 = 64;

/// The kernel of a grouped matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grouped {
    /// The tiled GEMM (prefill).
    Gemm,
    /// The decode kernel: 16 · `rt` weight rows (`rt` 1 or 2; the SwiGLU: 2 or 4, `rt / 2` row
    /// tiles of the gate and the same rows of the up weight) and 8, 16 or 32 tokens of one
    /// expert per CTA, `kw` (2, 4 or 8) warps splitting k. Its sums depend on k and `kw` only,
    /// so the grouped SwiGLU keeps the bits of its two matmuls and the activation.
    Mv { rt: i32, kw: i32 },
}

/// The decode kernel's shape for experts with rows of `k` (`glu`: the grouped SwiGLU), as
/// measured on the GB10 (`tests/nvfp4_a4.rs`, `cuda_decode_timings`, Qwen3.8-Flash-Next's
/// experts): rows of up to 16 blocks (its down matmul, k 640) on 2 warps, longer rows (its
/// gate and up, k 2560) on 8. `kw` depends on `k` alone (see [`Grouped::Mv`]).
pub fn mv_shape(k: i64, glu: bool) -> Grouped {
    let kw = if k <= 16 * 64 { 2 } else { 8 };
    Grouped::Mv {
        rt: if glu { 2 } else { 1 },
        kw,
    }
}

/// The decode kernel's token tile for `per` tokens per expert: 8 · `nt` tokens, `nt` 1, 2 or 4.
pub fn mv_tokens_tile(per: i64) -> i32 {
    match per {
        ..=8 => 1,
        9..=16 => 2,
        _ => 4,
    }
}

/// Runs every grouped matmul from now on on `kernel` (the decode kernel where its weights
/// allow it), or the default choice for `None`: for tests and tuning. A token tile forced by
/// [`force_tokens_tile`] also forces the GEMM.
#[doc(hidden)]
pub fn force_grouped(kernel: Option<Grouped>) {
    #[cfg(feature = "cuda")]
    cuda::FORCED_GROUPED.store(
        match kernel {
            None => 0,
            Some(Grouped::Gemm) => 1,
            Some(Grouped::Mv { rt, kw }) => 2 | (rt as u64) << 8 | (kw as u64) << 16,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    #[cfg(not(feature = "cuda"))]
    let _ = kernel;
}

/// Token tile of the GEMM for `n` tokens (per expert when grouped): 16 · `nt` tokens, `nt` 2,
/// 4 or 8.
pub fn tokens_tile(n: i64) -> i32 {
    #[cfg(feature = "cuda")]
    {
        let f = cuda::FORCED_NT.load(std::sync::atomic::Ordering::Relaxed);
        if f != 0 {
            return f;
        }
    }
    match n {
        ..=32 => 2,
        33..=64 => 4,
        _ => 8,
    }
}

/// Launches every W4A4 GEMM from now on with token tile `nt` (2, 4 or 8; grouped also
/// [`TWO_CTAS_4`]), or the default choice for `None`: for tests and tuning.
#[doc(hidden)]
pub fn force_tokens_tile(nt: Option<i32>) {
    #[cfg(feature = "cuda")]
    cuda::FORCED_NT.store(nt.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "cuda"))]
    let _ = nt;
}

/// The grouped tile of 64 tokens sized for two CTAs per SM (`legion_nvfp4_a4_gemm_launch`'s
/// `LEGION_NVFP4_A4_TWO_CTAS | 4`), also for [`force_tokens_tile`].
#[doc(hidden)]
pub const TWO_CTAS_4: i32 = 0x104;

/// The activation-stationary grouped GEMM's 64-token tile (`legion_nvfp4_a4_gemm_launch`'s
/// `LEGION_NVFP4_A4_STAT | 4`), also for [`force_tokens_tile`] (no kernel where its weights, k
/// or shared memory do not fit it; bits 12-14 the bench's variants).
#[doc(hidden)]
pub const STAT_4: i32 = 0x804;

/// The fewest pairs per expert a step needs for [`STAT_4`]: one CTA walks all of an expert's
/// row tiles, so with about one token tile per expert (a 2K prompt) there are too few CTAs and
/// the GB10 server's 2K request took 0.73 s against 0.56-0.61 s; at 4K-token steps (128 pairs
/// per expert) it is the faster kernel.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const STAT_MIN_PER: i64 = 128;

static EXPERT_STATIONARY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `legion serve --nvfp4-a4-expert-stationary` (#1375; off by default): plain grouped W4A4 GEMMs
/// (the routed experts' down projection, not the fused gate/up) that take the 64-token two-CTA
/// tile ([`TWO_CTAS_4`]) in steps of 128+ pairs per expert run as [`STAT_4`] instead where it
/// fits: each CTA keeps one token tile's activations in shared memory and walks all of its
/// expert's row tiles over them, so every pair's activation row is read once instead of once
/// per row tile. The same sums in the same order, so the same bits.
pub fn set_expert_stationary(on: bool) {
    EXPERT_STATIONARY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The activation-stationary grouped GEMM's 32-token tile for the fused gate/up GEMM
/// (`legion_nvfp4_a4_gemm_launch`'s `LEGION_NVFP4_A4_STAT | 2`; a plain GEMM takes [`STAT_4`]'s
/// tile), also for [`force_tokens_tile`]; bits 12-14 the bench's variants.
#[doc(hidden)]
pub const STAT_2: i32 = 0x802;

static GATEUP_STATIONARY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `legion serve --nvfp4-a4-gateup-stationary` (#1375; off by default): the routed experts'
/// fused gate/up W4A4 GEMMs that take the 64-token two-CTA tile in steps of 128+ pairs per
/// expert run as [`STAT_2`] instead where it fits: 32-pair token tiles whose activations stay
/// in shared memory while the CTA walks all of the expert's row tiles, with room for three
/// weight stages of four blocks. The same sums in the same order, so the same bits. With BF16
/// rows ([`gateup_stationary`]) the down matmul's input comes quantized from that kernel.
pub fn set_gateup_stationary(on: bool) {
    GATEUP_STATIONARY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_gateup_stationary`] is on: the routed experts' BF16 SwiGLU rows then go
/// through [`swiglu_id_quantized`] and [`mul_mat_id_quantized`].
pub fn gateup_stationary() -> bool {
    GATEUP_STATIONARY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Launches every dense TMA-fed W4A4 GEMM (token tile 8) from now on with tile `variant`
/// (`legion_nvfp4_a4`'s `variant`: 1 the kernel before #1133 r12, 2 to 5 one tile; bits 8-9 a
/// probe of tiles 2 and 4, whose outputs are not the GEMM's), or the default choice for 0:
/// for `legion nvfp4-a4-bench`.
#[doc(hidden)]
pub fn force_dense_variant(variant: i32) {
    #[cfg(feature = "cuda")]
    cuda::FORCED_VARIANT.store(variant, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "cuda"))]
    let _ = variant;
}

/// The parameter of an [`A4_MM`] node that the micro all-reduce reading its output sets
/// ([`crate::tp_net::micro::send_gemm`], #1133): the node launches nothing, and the exchange
/// runs it ([`mul_mat_to`]) with its output straight into the send buffer.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const P_BY_EXCHANGE: usize = 3;

/// Whether `t` is an [`A4_MM`] node with an F32 output and no residual (a plain
/// [`mul_mat`]): its `[m, n]` output ([`sendable_shape`]) at the start of its memory.
///
/// # Safety
/// `t` is a valid tensor.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) unsafe fn sendable(t: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let [_, act, has_res, ..] = external_params(&*t);
        crate::ggml::op_of(t).is_some_and(|op| std::ptr::eq(op, &A4_MM)) && act == 0 && has_res == 0
    }
}

/// `(m, n)` of the [`sendable`] node `t`: its weight's rows and its activations' tokens.
///
/// # Safety
/// `t` is a [`sendable`] node.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) unsafe fn sendable_shape(t: *const ffi::ggml_tensor) -> (usize, usize) {
    // SAFETY: the caller's: an `A4_MM` node's sources 0 and 1 are its weight and activations.
    unsafe {
        let (w, x) = (&*(*t).src[0], &*(*t).src[1]);
        (w.ne[1] as usize, (x.ne[1] * x.ne[2] * x.ne[3]) as usize)
    }
}

/// CUDA's limit on a grid's y and z dimensions.
const MAX_GRID_Y: i64 = 65535;

/// The token ranges `(first, count)` of the weighted-expert combine's launches: its grid has one
/// y row per token, so more than [`MAX_GRID_Y`] tokens go in several launches. Every token is
/// summed on its own (the slots in order), so the split changes no value.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn combine_chunks(n_tok: i64) -> impl Iterator<Item = (i64, i64)> {
    (0..n_tok.max(0))
        .step_by(MAX_GRID_Y as usize)
        .map(move |t0| (t0, (n_tok - t0).min(MAX_GRID_Y)))
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::mul_mat_to;
#[cfg(feature = "cuda")]
pub(crate) use cuda::sum_rms_quant;

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::c_void;
    use std::sync::atomic::AtomicI32;

    /// A token tile forced by [`super::force_tokens_tile`]; 0 is none.
    pub(super) static FORCED_NT: AtomicI32 = AtomicI32::new(0);

    /// A dense tile forced by [`super::force_dense_variant`]; 0 is none.
    pub(super) static FORCED_VARIANT: AtomicI32 = AtomicI32::new(0);

    /// The dense GEMM's tile variant: a forced one, else 1 (the kernel before #1133 r12) under
    /// `LEGION_DEBUG_NVFP4_A4_GENERIC=1`, else 0 (the default).
    fn dense_variant() -> i32 {
        static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        match FORCED_VARIANT.load(std::sync::atomic::Ordering::Relaxed) {
            0 => {
                let old = *OLD.get_or_init(|| {
                    std::env::var_os("LEGION_DEBUG_NVFP4_A4_GENERIC").is_some_and(|v| v == "1")
                });
                old as i32
            }
            v => v,
        }
    }

    /// A grouped kernel forced by [`super::force_grouped`]: 0 none, 1 the GEMM, `2 | rt << 8 |
    /// kw << 16` the decode kernel.
    pub(super) static FORCED_GROUPED: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// The grouped kernel for `n_tok` tokens of experts with rows of `k`.
    fn pick_grouped(n_tok: i64, k: i64, glu: bool) -> Grouped {
        use std::sync::atomic::Ordering::Relaxed;
        match FORCED_GROUPED.load(Relaxed) {
            1 => return Grouped::Gemm,
            0 => {}
            f => {
                return Grouped::Mv {
                    rt: (f >> 8 & 0xff) as i32,
                    kw: (f >> 16 & 0xff) as i32,
                };
            }
        }
        if FORCED_NT.load(Relaxed) != 0 || n_tok > MV_MAX_TOKENS {
            Grouped::Gemm
        } else {
            mv_shape(k, glu)
        }
    }

    use super::*;

    /// The dense GLU's GeGLU epilogue (`act`): the tanh GELU of the gate, BF16 out.
    const ACT_GEGLU: i32 = 3;

    /// `legion_nvfp4_a4` of `src/cuda/sm120/nvfp4_a4.cu`.
    #[repr(C)]
    struct Params {
        w: *const u8,
        xq: *const u8,
        xs: *const u8,
        xd: *const f32,
        scale: *const f32,
        dst: *mut c_void,
        k: i64,
        m: i64,
        n: i64,
        xq_ld: i64,
        xs_ld: i64,
        w_ld: i64,
        w_e: i64,
        tiles_m: i32,
        tiles_n: i32,
        group_m: i32,
        plan: *const i32,
        n_expert: i32,
        n_used: i32,
        n_x: i32,
        w2: *const u8,
        scale2: *const f32,
        act: i32,
        pw: *const f32,
        res: *const f32,
        unread_skips: i32,
        variant: i32,
        qq: *mut u8,
        qs: *mut u8,
        qd: *mut f32,
        q_ld: i64,
        s_ld: i64,
    }

    unsafe extern "C" {
        pub(super) fn cudaGetDevice(device: *mut i32) -> i32;
        fn cudaSetDevice(device: i32) -> i32;
        fn legion_nvfp4_a4_supported() -> i32;
    }

    /// `legion_nvfp4_a4_supported` on device `dev` (1 when it runs the FP4 kernels, else 0),
    /// the calling thread's device put back after.
    pub(super) fn probe(dev: usize) -> i32 {
        let Ok(dev) = i32::try_from(dev) else {
            return 0;
        };
        let mut was = 0;
        // SAFETY: device queries and one probe kernel (synchronous) on device `dev`.
        unsafe {
            if cudaGetDevice(&mut was) != 0 {
                return 0;
            }
            if was != dev && cudaSetDevice(dev) != 0 {
                return 0;
            }
            let ok = legion_nvfp4_a4_supported() != 0;
            if was != dev {
                cudaSetDevice(was);
            }
            i32::from(ok)
        }
    }

    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn legion_nvfp4_a4_quant_launch(
            x: *const c_void,
            x_bf16: i32,
            x_ld: i64,
            k: i64,
            rows: i64,
            q: *mut u8,
            q_ld: i64,
            s: *mut u8,
            s_ld: i64,
            d: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn legion_nvfp4_a4_rms_quant_launch(
            x: *const f32,
            x_ld: i64,
            w: *const f32,
            eps: f32,
            k: i64,
            rows: i64,
            q: *mut u8,
            q_ld: i64,
            s: *mut u8,
            s_ld: i64,
            d: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        fn legion_nvfp4_a4_gemm_launch(p: *const Params, nt: i32, stream: *mut c_void) -> i32;
        fn legion_nvfp4_a4_mv_launch(
            p: *const Params,
            nt: i32,
            rt: i32,
            kw: i32,
            stream: *mut c_void,
        ) -> i32;
        fn legion_nvfp4_a4_combine_launch(
            y: *const u16,
            m: i64,
            n_used: i32,
            n_tok: i64,
            out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        fn legion_nvfp4_plan_launch(
            ids: *const i32,
            ids_ld: i64,
            rows: *const i32,
            skip_pad: i32,
            n_used: i32,
            n_tokens: i64,
            n_expert: i32,
            plan: *mut i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// The grouped GEMM's tile for token tile `nt` ([`tokens_tile`]): the SwiGLU's and short-k
    /// (the routed experts' down matmul) tiles of 64 or 128 tokens as 64-token tiles for two
    /// CTAs per SM, faster on the GB10 for Qwen3.8-Flash-Next's experts (the launcher). A
    /// forced tile stays as forced. The sums are the same either way (k in the same order).
    fn grouped_tile(nt: i32, glu: bool, k: i64) -> i32 {
        let forced = FORCED_NT.load(std::sync::atomic::Ordering::Relaxed) != 0;
        if !forced && nt >= 4 && (glu || k <= 1024) {
            TWO_CTAS_4
        } else {
            nt
        }
    }

    /// Weight rows per CTA (half as many output rows for SwiGLU) and the dense tile order's
    /// group.
    const BM: i64 = 128;
    const GROUP_M: i32 = 8;

    /// Quantizes `rows` rows of `x` into the node's scratch; returns the codes, scales and
    /// decode scales' addresses.
    fn quantize(
        dst: &ffi::ggml_tensor,
        x: &ffi::ggml_tensor,
        k: i64,
        rows: i64,
        out_bytes: usize,
        stream: *mut c_void,
    ) -> Result<(*const u8, *const u8, *const f32), String> {
        let x_ld = (x.nb[1] / x.nb[0]) as i64;
        if k % 64 != 0 || !(x.nb[1]).is_multiple_of(16) || !(x.data as usize).is_multiple_of(16) {
            return Err(format!(
                "unsupported NVFP4 W4A4 input: k = {k}, x_ld = {x_ld}"
            ));
        }
        let ([codes, scales, dec, _], _) = layout(out_bytes, rows, k, 0);
        let (q_ld, s_ld) = q_strides(k);
        let base = dst.data as *mut u8;
        // SAFETY: offsets inside the node (see `layout`).
        let (q, s, d) = unsafe { (base.add(codes), base.add(scales), base.add(dec) as *mut f32) };
        // SAFETY: device pointers of the node's input and scratch.
        let code = unsafe {
            legion_nvfp4_a4_quant_launch(
                x.data as *const c_void,
                (x.type_ == types::BF16) as i32,
                x_ld,
                k,
                rows,
                q,
                q_ld,
                s,
                s_ld,
                d,
                stream,
            )
        };
        if code != 0 {
            return Err(format!("nvfp4 a4 quant: CUDA error {code}"));
        }
        Ok((q, s, d))
    }

    #[allow(clippy::too_many_arguments)]
    fn params(
        w: &ffi::ggml_tensor,
        (xq, xs, xd): (*const u8, *const u8, *const f32),
        scale: *const f32,
        dst: *mut c_void,
        (k, m, n): (i64, i64, i64),
        tiles: (i64, i64),
        act: i32,
    ) -> Params {
        let (q_ld, s_ld) = q_strides(k);
        Params {
            w: w.data as *const u8,
            xq,
            xs,
            xd,
            scale,
            dst,
            k,
            m,
            n,
            xq_ld: q_ld,
            xs_ld: s_ld,
            w_ld: w.nb[1] as i64,
            w_e: w.nb[2] as i64,
            tiles_m: tiles.0 as i32,
            tiles_n: tiles.1 as i32,
            group_m: GROUP_M,
            plan: std::ptr::null(),
            n_expert: 0,
            n_used: 0,
            n_x: 0,
            w2: std::ptr::null(),
            scale2: std::ptr::null(),
            act,
            pw: std::ptr::null(),
            res: std::ptr::null(),
            unread_skips: 0,
            variant: dense_variant(),
            qq: std::ptr::null_mut(),
            qs: std::ptr::null_mut(),
            qd: std::ptr::null_mut(),
            q_ld: 0,
            s_ld: 0,
        }
    }

    fn launch(p: &Params, nt: i32, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: parameters checked by the callers; the node's stream.
        match unsafe { legion_nvfp4_a4_gemm_launch(p, nt, stream) } {
            0 => Ok(()),
            -1 => Err(format!("nvfp4 a4: no kernel for nt = {nt}")),
            e => Err(format!("nvfp4 a4 gemm: CUDA error {e}")),
        }
    }

    fn scale_ptr(dst: &ffi::ggml_tensor, on: i32, i: usize) -> *const f32 {
        if on == 0 {
            return std::ptr::null();
        }
        // SAFETY: src[i] of a node made in this module, flagged as present.
        unsafe { (*dst.src[i]).data as *const f32 }
    }

    pub(super) unsafe fn quant(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `quantize_op`, tensors in device memory of the stream's device.
        let x = unsafe { &*dst.src[0] };
        quantize(dst, x, x.ne[0], x.ne[1] * x.ne[2] * x.ne[3], 0, stream).map(|_| ())
    }

    pub(super) unsafe fn mul_mat(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // The exchange reading it runs it (#1133).
        if external_params(dst)[super::P_BY_EXCHANGE] != 0 {
            return Ok(());
        }
        // SAFETY: the caller's.
        unsafe { mul_mat_into(dst, None, stream) }
    }

    /// For the micro all-reduce that took over the [`super::A4_MM`] node `dst`
    /// ([`super::P_BY_EXCHANGE`], #1133): runs it on `stream` with its F32 output written at
    /// the device address `out` (the send buffer) instead of the node's own memory; its
    /// activations are quantized into the node's scratch as always.
    ///
    /// # Safety
    /// `dst` is such a node (F32 out, no residual) of an allocated graph, its sources holding
    /// their values; `out` device-writable for its `[m, n]` output.
    ///
    /// `staged`: `out` is mapped host memory, which the TMA-fed GEMM then writes by whole runs
    /// of a token's rows (`a4_epilogue_staged`, `VARIANT_STAGED`); the same values.
    pub(crate) unsafe fn mul_mat_to(
        dst: &ffi::ggml_tensor,
        out: u64,
        staged: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [_, act, has_res, ..] = external_params(dst);
        if act != 0 || has_res != 0 {
            return Err("nvfp4 a4: only an F32 matmul without a residual writes elsewhere".into());
        }
        // SAFETY: the caller's.
        unsafe { mul_mat_into(dst, Some((out as *mut c_void, staged)), stream) }
    }

    /// `legion_nvfp4_a4`'s variant bit for [`mul_mat_to`]'s `staged` (`A4_STAGED` in
    /// nvfp4_a4_tma.cuh).
    const VARIANT_STAGED: i32 = 0x400;

    /// The node's matmul, its output into `out` (else the node's own memory), staged or not
    /// ([`mul_mat_to`]).
    ///
    /// # Safety
    /// As [`mul_mat`], and `out` as [`mul_mat_to`]'s.
    unsafe fn mul_mat_into(
        dst: &ffi::ggml_tensor,
        out: Option<(*mut c_void, bool)>,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [has_scale, act, has_res, ..] = external_params(dst);
        // SAFETY: a node made by `mul_mat_act` or `mul_mat_add`, tensors in device memory of
        // the stream's device.
        let (w, x) = unsafe { (&*dst.src[0], &*dst.src[1]) };
        let (k, m, n) = (w.ne[0], w.ne[1], x.ne[1] * x.ne[2] * x.ne[3]);
        let esize = if act != 0 { 2 } else { 4 };
        let xq = quantize(dst, x, k, n, (m * n) as usize * esize, stream)?;
        let nt = tokens_tile(n);
        let tiles = (
            (m + BM - 1) / BM,
            (n + 16 * nt as i64 - 1) / (16 * nt as i64),
        );
        let mut p = params(
            w,
            xq,
            scale_ptr(dst, has_scale, 2),
            out.map_or(dst.data, |o| o.0),
            (k, m, n),
            tiles,
            act,
        );
        p.res = scale_ptr(dst, has_res, 2 + has_scale as usize);
        if out.is_some_and(|o| o.1) {
            p.variant |= VARIANT_STAGED;
        }
        launch(&p, nt, stream)
    }

    pub(super) unsafe fn mul_mat_multi(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [count, mask, has_norm, eps, whole, col0, ..] = external_params(dst);
        let count = count as usize;
        // SAFETY: a node made by `mul_mat_multi`, tensors in device memory of the stream's
        // device.
        let x = unsafe { &*dst.src[count] };
        let (k, n) = (x.ne[0], x.ne[1] * x.ne[2] * x.ne[3]);
        // A part's outputs: its columns from `col0` of the step's `whole`
        // (`mul_mat_multi_part`); its scratch after all of them.
        let (n_out, col0) = if whole > 0 {
            (whole as i64, col0 as i64)
        } else {
            (n, 0)
        };
        // SAFETY: the node's first `count` sources are its weights.
        let ws: Vec<&ffi::ggml_tensor> = (0..count).map(|i| unsafe { &*dst.src[i] }).collect();
        let out_bytes = ws.iter().map(|w| (w.ne[1] * n_out) as usize * 4).sum();
        let n_scales = (mask as u32).count_ones() as usize;
        let xq = if has_norm != 0 {
            // SAFETY: the norm weight follows the scales (see `mul_mat_multi`).
            let nw = unsafe { &*dst.src[count + 1 + n_scales] };
            let eps = f32::from_bits(eps as u32);
            rms_norm_quantize(dst, x, nw, eps, (k, n), out_bytes, stream)?
        } else {
            quantize(dst, x, k, n, out_bytes, stream)?
        };
        let nt = tokens_tile(n);
        let mut out = dst.data as *mut u8;
        let mut si = count + 1;
        for (i, w) in ws.iter().enumerate() {
            let m = w.ne[1];
            let scale = if mask & (1 << i) != 0 {
                si += 1;
                scale_ptr(dst, 1, si - 1)
            } else {
                std::ptr::null()
            };
            let tiles = (
                (m + BM - 1) / BM,
                (n + 16 * nt as i64 - 1) / (16 * nt as i64),
            );
            // SAFETY: inside this weight's output (a part's columns of it).
            let at = unsafe { out.add((col0 * m) as usize * 4) };
            let p = params(w, xq, scale, at as *mut c_void, (k, m, n), tiles, 0);
            launch(&p, nt, stream)?;
            // SAFETY: the outputs lie back to back at the start of the node (see `layout`).
            out = unsafe { out.add((m * n_out) as usize * 4) };
        }
        Ok(())
    }

    /// `x`'s rows normed by `nw` (`mul(rms_norm(x, eps), nw)`, ggml-cuda's bits) and quantized
    /// into the node's scratch, as [`quantize`].
    fn rms_norm_quantize(
        dst: &ffi::ggml_tensor,
        x: &ffi::ggml_tensor,
        nw: &ffi::ggml_tensor,
        eps: f32,
        (k, rows): (i64, i64),
        out_bytes: usize,
        stream: *mut c_void,
    ) -> Result<(*const u8, *const u8, *const f32), String> {
        let ([codes, scales, dec, _], _) = layout(out_bytes, rows, k, 0);
        let (q_ld, s_ld) = q_strides(k);
        let base = dst.data as *mut u8;
        // SAFETY: offsets inside the node (see `layout`).
        let (q, s, d) = unsafe { (base.add(codes), base.add(scales), base.add(dec) as *mut f32) };
        // SAFETY: device pointers of the node's inputs and scratch; x contiguous F32 (checked
        // by `swiglu_norm`).
        let code = unsafe {
            legion_nvfp4_a4_rms_quant_launch(
                x.data as *const f32,
                k,
                nw.data as *const f32,
                eps,
                k,
                rows,
                q,
                q_ld,
                s,
                s_ld,
                d,
                stream,
            )
        };
        match code {
            0 => Ok((q, s, d)),
            1 => Err(format!("unsupported NVFP4 W4A4 norm: k = {k}")),
            e => Err(format!("nvfp4 a4 rms quant: CUDA error {e}")),
        }
    }

    /// `legion_nvfp4_a4_sum` of `src/cuda/sm120/nvfp4_a4.cu`.
    #[repr(C)]
    struct SumArgs {
        srcs: [*const c_void; 8],
        res: *const f32,
        w: *const f32,
        xs: *mut f32,
        q: *mut u8,
        s: *mut u8,
        d: *mut f32,
        q_ld: i64,
        s_ld: i64,
        n_src: i32,
        src_bf16: i32,
        k: i32,
        eps: f32,
    }

    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        static legion_nvfp4_a4_sum_rms_quant_256: *const c_void;
        static legion_nvfp4_a4_sum_rms_quant_1024: *const c_void;
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
    }

    /// The finish of a tensor-parallel all-reduce with the post-attention norm in the W4A4
    /// quantization (#1133, [`crate::tp_net::Norm`]'s `a4`): the sums of `srcs` (1 to 8, rank
    /// order; F32, or BF16 with `src_bf16`) plus `res` for tokens `at..at + rows` of a node of
    /// `width` tokens of `k` values at `base` ([`normed_layout`]), to `xs` (the sums of token
    /// `at`; `tp_net.cu`'s bits), and the codes, scales and decode scales of their norm by `w`
    /// (F32 `[k]`) into the node: [`rms_norm_quantize`]'s bits on those sums, without reading
    /// them back. [`SumQuantError`] for a shape it does not take or a failed launch.
    ///
    /// # Safety
    /// Device pointers on the stream's device: `srcs` and `res` of `k * rows` values, `w` of
    /// `k`, `xs` and `base` (the node's [`normed_layout`] bytes) writable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn sum_rms_quant(
        srcs: &[*const c_void],
        src_bf16: bool,
        res: Option<*const f32>,
        (w, eps): (*const f32, f32),
        xs: *mut f32,
        base: *mut u8,
        (k, at, rows, width): (usize, usize, usize, usize),
        stream: *mut c_void,
    ) -> Result<(), SumQuantError> {
        if srcs.is_empty()
            || srcs.len() > 8
            || !k.is_multiple_of(64)
            || k as i64 > RMS_MAX_K
            || rows > u32::MAX as usize
        {
            return Err(SumQuantError::Shape);
        }
        if rows == 0 {
            return Ok(());
        }
        let ([codes, scales, dec], _) = normed_layout(k as i64, width as i64);
        let (q_ld, s_ld) = q_strides(k as i64);
        let mut a = SumArgs {
            srcs: [std::ptr::null(); 8],
            res: res.unwrap_or(std::ptr::null()),
            w,
            xs,
            // SAFETY: offsets inside the node (the caller's).
            q: unsafe { base.add(codes + at * q_ld as usize) },
            s: unsafe { base.add(scales + at * s_ld as usize) },
            d: unsafe { base.add(dec + 4 * at) as *mut f32 },
            q_ld,
            s_ld,
            n_src: srcs.len() as i32,
            src_bf16: i32::from(src_bf16),
            k: k as i32,
            eps,
        };
        a.srcs[..srcs.len()].copy_from_slice(srcs);
        // As `legion_nvfp4_a4_rms_quant_launch` picks the block.
        // SAFETY: link-time constants of the kernels' host stubs.
        let kernel = unsafe {
            if k < 1024 {
                legion_nvfp4_a4_sum_rms_quant_256
            } else {
                legion_nvfp4_a4_sum_rms_quant_1024
            }
        };
        let mut argv = [(&raw mut a).cast::<c_void>()];
        let dim = |x| Dim3 { x, y: 1, z: 1 };
        // SAFETY: the caller's; the kernel reads `a` from the launch's copy.
        let code = unsafe {
            cudaLaunchKernel(
                kernel,
                dim(rows as u32),
                dim(256),
                argv.as_mut_ptr(),
                k * 4,
                stream,
            )
        };
        if code == 0 {
            Ok(())
        } else {
            Err(SumQuantError::Launch(code))
        }
    }

    /// Why [`sum_rms_quant`] did not enqueue its kernel.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum SumQuantError {
        /// A shape it does not take.
        Shape,
        /// `cudaLaunchKernel`'s status.
        Launch(i32),
    }

    impl std::fmt::Display for SumQuantError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Shape => f.write_str("unsupported NVFP4 W4A4 sum norm shape"),
                Self::Launch(e) => write!(f, "nvfp4 a4 sum rms quant: CUDA error {e}"),
            }
        }
    }

    pub(super) unsafe fn sum_quant(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // The graph's op does not check the device (the models' gates do, `supports`).
        if !super::device_supported() {
            return Err("unsupported NVFP4 W4A4 sum norm: no FP4 kernels on this GPU".into());
        }
        let [n_src, eps, ..] = external_params(dst);
        let n_src = n_src as usize;
        // SAFETY: a node made by `sum_rms_quant_op`, tensors in device memory of the stream's
        // device.
        let done = unsafe {
            let res = &*dst.src[n_src];
            let (k, n) = (res.ne[0] as usize, res.ne[1] as usize);
            let srcs: Vec<*const c_void> = (0..n_src)
                .map(|i| (*dst.src[i]).data as *const c_void)
                .collect();
            sum_rms_quant(
                &srcs,
                false,
                Some(res.data as *const f32),
                (
                    (*dst.src[n_src + 1]).data as *const f32,
                    f32::from_bits(eps as u32),
                ),
                dst.data as *mut f32,
                dst.data as *mut u8,
                (k, 0, n, n),
                stream,
            )
        };
        done.map_err(|e| e.to_string())
    }

    pub(super) unsafe fn swiglu(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let p = external_params(dst);
        let [has_g, has_u, has_norm, eps, gelu, ..] = p;
        // SAFETY: a node made by `swiglu_with` (or `swiglu_quantized`), tensors in device
        // memory of the stream's device.
        let (wg, wu, x) = unsafe { (&*dst.src[0], &*dst.src[1], &*dst.src[2]) };
        let part = quantized_part(&p);
        let (k, m) = (wg.ne[0], wg.ne[1]);
        let n = match part {
            Some((_, rows, _)) => rows as i64,
            None => x.ne[1] * x.ne[2] * x.ne[3],
        };
        let out_bytes = (m * n) as usize * 2;
        let xq = if let Some((at, _, width)) = part {
            // The rows a finish quantized (`normed_layout`), from the part's first token.
            let ([codes, scales, dec], _) = normed_layout(k, width as i64);
            let (q_ld, s_ld) = q_strides(k);
            let base = x.data as *const u8;
            // SAFETY: offsets inside the node (`swiglu_quantized` checked its size).
            unsafe {
                (
                    base.add(codes + at * q_ld as usize),
                    base.add(scales + at * s_ld as usize),
                    base.add(dec + 4 * at) as *const f32,
                )
            }
        } else if has_norm != 0 {
            // SAFETY: the norm weight follows the scales (see `swiglu_norm`).
            let nw = unsafe { &*dst.src[3 + (has_g + has_u) as usize] };
            let eps = f32::from_bits(eps as u32);
            rms_norm_quantize(dst, x, nw, eps, (k, n), out_bytes, stream)?
        } else {
            quantize(dst, x, k, n, out_bytes, stream)?
        };
        let nt = tokens_tile(n);
        let tiles = (
            (m + BM / 2 - 1) / (BM / 2),
            (n + 16 * nt as i64 - 1) / (16 * nt as i64),
        );
        let mut p = params(
            wg,
            xq,
            scale_ptr(dst, has_g, 3),
            dst.data,
            (k, m, n),
            tiles,
            if gelu != 0 { ACT_GEGLU } else { 2 },
        );
        p.w2 = wu.data as *const u8;
        p.scale2 = scale_ptr(dst, has_u, 3 + has_g as usize);
        launch(&p, nt, stream)
    }

    /// A grouped GEMM of the node's experts (src 0), activations (1) and ids (2), its output
    /// (`out_bytes`) at `out` in the node; `pw`: routing weights for act 2.
    #[allow(clippy::too_many_arguments)]
    fn grouped(
        dst: &ffi::ggml_tensor,
        scale: *const f32,
        act: i32,
        out: *mut c_void,
        out_bytes: usize,
        pw: *const f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat_id_act` or `mul_mat_id_weighted`, tensors in device
        // memory of the stream's device.
        let (w, x, ids) = unsafe { (&*dst.src[0], &*dst.src[1], &*dst.src[2]) };
        let [_, _, quantized, ..] = external_params(dst);
        let given = if quantized != 0 {
            // The rows a `swiglu_id_quantized` node left quantized (`rows_quant_at`): x is its
            // result, at the start of the node.
            let (k, pairs) = (x.ne[0], x.ne[1] * x.ne[2]);
            let ([codes, scales, dec], _) = rows_quant_at((k * pairs) as usize * 2, pairs, k);
            let base = x.data as *const u8;
            // SAFETY: offsets inside that node (`swiglu_id_node` sized it).
            Some(unsafe {
                (
                    base.add(codes),
                    base.add(scales),
                    base.add(dec) as *const f32,
                )
            })
        } else {
            None
        };
        grouped_on(
            dst,
            (w, None),
            (x, given),
            ids,
            (scale, std::ptr::null()),
            act,
            (out, out_bytes, None),
            pw,
            stream,
        )
        .map(|_| ())
    }

    /// Quantized rows: codes, scales, decode scales (`legion_nvfp4_a4`'s `xq`, `xs`, `xd`).
    type Rows = (*const u8, *const u8, *const f32);

    /// [`grouped`] on given tensors: experts `w.0` (and the SwiGLU's up experts `w.1`, scales
    /// `scales.1`), activations `x.0` (or their quantized rows `x.1`), `ids`; the output at
    /// `out.0`, the node's scratch after `out.1` bytes, and `out.2`: where a BF16 SwiGLU's rows
    /// go quantized too (`legion_nvfp4_a4`'s `qq`). Whether the GEMM stored those.
    #[allow(clippy::too_many_arguments)]
    fn grouped_on(
        dst: &ffi::ggml_tensor,
        w: (&ffi::ggml_tensor, Option<&ffi::ggml_tensor>),
        (x, given): (&ffi::ggml_tensor, Option<Rows>),
        ids: &ffi::ggml_tensor,
        scales: (*const f32, *const f32),
        act: i32,
        (out, out_bytes, qrows): (*mut c_void, usize, Option<Rows>),
        pw: *const f32,
        stream: *mut c_void,
    ) -> Result<bool, String> {
        let (w, w2) = w;
        let (scale, scale2) = scales;
        let (k, m, n_expert) = (w.ne[0], w.ne[1], w.ne[2]);
        let (n_used, n_tok) = (ids.ne[0], ids.ne[1]);
        let n_x = x.ne[1];
        let xq = match given {
            Some(rows) => rows,
            None => quantize(dst, x, k, n_x * n_tok, out_bytes, stream)?,
        };
        let ([.., plan_at], _) = layout(out_bytes, n_x * n_tok, k, 0);
        // SAFETY: the plan's I32s follow the scratch in the node (see `layout`).
        let plan = unsafe { (dst.data as *mut u8).add(plan_at) } as *mut i32;
        // SAFETY: device pointers of the node's inputs and scratch.
        let code = unsafe {
            legion_nvfp4_plan_launch(
                ids.data as *const i32,
                (ids.nb[1] / 4) as i64,
                std::ptr::null(),
                0,
                n_used as i32,
                n_tok,
                n_expert as i32,
                plan,
                stream,
            )
        };
        if code != 0 {
            return Err(format!("nvfp4 plan: CUDA error {code}"));
        }
        let pairs = n_used * n_tok;
        let per = pairs / pairs.min(n_expert).max(1);
        // Ids that may be -1 (`nvfp4_mm::skips`, #1176): the GEMM, whose CTAs past the last tile
        // store those pairs' zeros (the mv stores none).
        let skip = crate::model::nvfp4_mm::skipping(dst);
        let shape = if skip {
            Grouped::Gemm
        } else {
            pick_grouped(n_tok, k, w2.is_some())
        };
        if let Grouped::Mv { rt, kw } = shape {
            let nt = mv_tokens_tile(per);
            let rows = if w2.is_some() { 8 } else { 16 } * rt as i64;
            let tiles = (
                (m + rows - 1) / rows,
                pairs / (8 * nt as i64) + pairs.min(n_expert),
            );
            let mut p = params(w, xq, scale, out, (k, m, pairs), tiles, act);
            if let Some(w2) = w2 {
                p.w2 = w2.data as *const u8;
                p.scale2 = scale2;
            }
            p.plan = plan;
            p.n_expert = n_expert as i32;
            p.n_used = n_used as i32;
            p.n_x = n_x as i32;
            p.pw = pw;
            // SAFETY: parameters checked above; the node's stream.
            match unsafe { legion_nvfp4_a4_mv_launch(&p, nt, rt, kw, stream) } {
                0 => return Ok(false),
                -1 => {} // weights the kernel cannot copy: the GEMM below
                e => return Err(format!("nvfp4 a4 mv: CUDA error {e}")),
            }
        }
        let nt = grouped_tile(tokens_tile(per), w2.is_some(), k);
        let cols = 16 * (nt & 0xff) as i64;
        // The full tiles, plus at most one partial tile per expert (and with skips one spare
        // tile, whose CTAs store the skipped pairs' zeros); SwiGLU tiles are half as many output
        // rows.
        let bm = if w2.is_some() { BM / 2 } else { BM };
        let spare = i64::from(skip);
        let tiles = (
            (m + bm - 1) / bm,
            pairs / cols + pairs.min(n_expert) + spare,
        );
        let mut p = params(w, xq, scale, out, (k, m, pairs), tiles, act);
        p.unread_skips = (skip && crate::model::nvfp4_mm::unread(dst)) as i32;
        if let Some(w2) = w2 {
            p.w2 = w2.data as *const u8;
            p.scale2 = scale2;
        }
        p.plan = plan;
        p.n_expert = n_expert as i32;
        p.n_used = n_used as i32;
        p.n_x = n_x as i32;
        p.pw = pw;
        if nt == TWO_CTAS_4
            && w2.is_none()
            && per >= STAT_MIN_PER
            && EXPERT_STATIONARY.load(std::sync::atomic::Ordering::Relaxed)
        {
            // The same 64-token tiles, activation-stationary, where they fit. Not the fused
            // gate/up GEMM: at k 2048 its token tile leaves room for only two 9 KiB weight stages,
            // and it ran 15% slower than the two-CTA tile on the GB10 (#1375).
            // SAFETY: parameters checked above; the node's stream.
            match unsafe { legion_nvfp4_a4_gemm_launch(&p, STAT_4, stream) } {
                0 => return Ok(false),
                -1 => {}
                e => return Err(format!("nvfp4 a4 stationary: CUDA error {e}")),
            }
        }
        let stat32 = |nt: i32| (nt & !0x7000) == STAT_2;
        if let Some((q, s, d)) = qrows.filter(|_| w2.is_some() && act == 2) {
            (p.qq, p.qs, p.qd) = (q as *mut u8, s as *mut u8, d as *mut f32);
            (p.q_ld, p.s_ld) = q_strides(m);
        }
        if nt == TWO_CTAS_4
            && w2.is_some()
            && per >= STAT_MIN_PER
            && GATEUP_STATIONARY.load(std::sync::atomic::Ordering::Relaxed)
        {
            // The fused gate/up GEMM on 32-token activation-stationary tiles, where they fit;
            // with `qrows` it quantizes the rows for the down GEMM too.
            // SAFETY: parameters checked above; the node's stream.
            match unsafe { legion_nvfp4_a4_gemm_launch(&p, STAT_2, stream) } {
                0 => return Ok(!p.qq.is_null()),
                -1 => {}
                e => return Err(format!("nvfp4 a4 stationary: CUDA error {e}")),
            }
        }
        if !stat32(nt) || w2.is_none() {
            p.qq = std::ptr::null_mut();
        }
        // A forced 32-token stationary SwiGLU tile ran (or the launch fails).
        launch(&p, nt, stream).map(|_| !p.qq.is_null())
    }

    pub(super) unsafe fn mul_mat_id(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [has_scale, act, ..] = external_params(dst);
        // SAFETY: a node made by `mul_mat_id_act`.
        let (m, ids) = unsafe { ((*dst.src[0]).ne[1], &*dst.src[2]) };
        let esize = if act != 0 { 2 } else { 4 };
        let out = (m * ids.ne[0] * ids.ne[1]) as usize * esize;
        let scale = scale_ptr(dst, has_scale, 3);
        grouped(dst, scale, act, dst.data, out, std::ptr::null(), stream)
    }

    pub(super) unsafe fn swiglu_id(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [has_g, has_u, bf16, quant, ..] = external_params(dst);
        // SAFETY: a node made by `swiglu_id_node`, tensors in device memory of the stream's
        // device.
        let (wg, wu, x, ids) = unsafe { (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]) };
        let esize = if bf16 != 0 { 2 } else { 4 };
        let (m, pairs) = (wg.ne[1], ids.ne[0] * ids.ne[1]);
        let mut out = (m * pairs) as usize * esize;
        let mut qrows = None;
        if quant != 0 {
            // The rows quantized for the down GEMM after the BF16 rows (`rows_quant_at`), the
            // node's scratch after them.
            let ([codes, scales, dec], end) = rows_quant_at(out, pairs, m);
            let base = dst.data as *const u8;
            // SAFETY: offsets inside the node (`swiglu_id_node` sized it).
            qrows = Some(unsafe {
                (
                    base.add(codes),
                    base.add(scales),
                    base.add(dec) as *const f32,
                )
            });
            out = end;
        }
        let scales = (
            scale_ptr(dst, has_g, 4),
            scale_ptr(dst, has_u, 4 + has_g as usize),
        );
        let fused = grouped_on(
            dst,
            (wg, Some(wu)),
            (x, None),
            ids,
            scales,
            if bf16 != 0 { 2 } else { 0 },
            (dst.data, out, qrows),
            std::ptr::null(),
            stream,
        )?;
        let Some((q, s, d)) = qrows.filter(|_| !fused) else {
            return Ok(());
        };
        // The kernel that ran stored only the BF16 rows: quantize them as the down GEMM would.
        let (q_ld, s_ld) = q_strides(m);
        // SAFETY: the node's BF16 rows and its quantized part (`rows_quant_at`).
        let code = unsafe {
            legion_nvfp4_a4_quant_launch(
                dst.data as *const c_void,
                1,
                m,
                m,
                pairs,
                q as *mut u8,
                q_ld,
                s as *mut u8,
                s_ld,
                d as *mut f32,
                stream,
            )
        };
        if code != 0 {
            return Err(format!("nvfp4 a4 quant: CUDA error {code}"));
        }
        Ok(())
    }

    pub(super) unsafe fn mul_mat_id_weighted(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let [has_scale, ..] = external_params(dst);
        // SAFETY: a node made by `mul_mat_id_weighted`.
        let (w, x, ids, weights) =
            unsafe { (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]) };
        let (k, m, n_expert) = (w.ne[0], w.ne[1], w.ne[2]);
        let (n_used, n_tok) = (ids.ne[0], ids.ne[1]);
        let out = (m * n_tok) as usize * 4;
        let mid = weighted_mid(out, x.ne[1] * n_tok, k, n_expert, n_used * n_tok);
        // SAFETY: the BF16 expert outputs at the end of the node (see `weighted_mid`).
        let y = unsafe { (dst.data as *mut u8).add(mid) } as *mut c_void;
        let scale = scale_ptr(dst, has_scale, 4);
        grouped(dst, scale, 2, y, out, weights.data as *const f32, stream)?;
        for (t0, nt) in combine_chunks(n_tok) {
            // SAFETY: device pointers inside the node; tokens t0.. of the BF16 outputs
            // ([n_tok][n_used][m]) and of the F32 output ([n_tok][m]).
            let code = unsafe {
                legion_nvfp4_a4_combine_launch(
                    (y as *const u16).add((t0 * n_used * m) as usize),
                    m,
                    n_used as i32,
                    nt,
                    (dst.data as *mut f32).add((t0 * m) as usize),
                    stream,
                )
            };
            if code != 0 {
                return Err(format!("nvfp4 a4 combine: CUDA error {code}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
