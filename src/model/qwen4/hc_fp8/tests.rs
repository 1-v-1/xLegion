//! The op's CPU reference against ggml's chain on the decoded copies, and the shapes it takes.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Codes and row scales of `rows` rows of `k` values (`val(i)` the value at `i`), as the
/// `--dense-fp8` copy makes them ([`crate::hf::dense_fp8`]), and the values they decode to.
fn copy_of(rows: usize, k: usize, val: impl Fn(usize) -> f32) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    use crate::hf::dense_fp8::{quantize_row, row_scale};
    let (mut codes, mut scales, mut dec) = (vec![0u8; rows * k], Vec::new(), Vec::new());
    for r in 0..rows {
        let row: Vec<f32> = (0..k).map(|j| val(r * k + j)).collect();
        let s = row_scale(&row).unwrap();
        quantize_row(&row, s, &mut codes[r * k..(r + 1) * k]);
        scales.push(s);
        dec.extend(
            codes[r * k..(r + 1) * k]
                .iter()
                .map(|&b| crate::model::fp8::e4m3_to_f32(b) * s),
        );
    }
    (codes, scales, dec)
}

/// The op's mix and gate equal ggml's chain (down matmul, scale and SiLU, up matmul, gated
/// `hc_pre`) on the F32 values the copies decode to, at 1 to 8 tokens, to F32 rounding.
#[test]
fn cpu_reference_matches_the_chain_on_decoded_copies() {
    let (e, hc, rank) = (64i64, HC, 32i64);
    let k = e * hc;
    let val = |m: usize, d: f32| move |i: usize| ((i * m % 97) as f32 - 48.0) / d;
    let (dc, ds, dd) = copy_of(rank as usize, k as usize, val(31, 900.0));
    let (uc, us, ud) = copy_of(k as usize, rank as usize, val(17, 400.0));
    for n in [1i64, 3, 8] {
        let x_f: Vec<f32> = (0..(k * n) as usize).map(val(29, 30.0)).collect();
        let run = |ours: bool| -> Vec<f32> {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(2);
            let w = Context::new(8, 0);
            let down = w.new_tensor(types::I8, &[k, rank]);
            let down_s = w.new_tensor(types::F32, &[rank]);
            let up = w.new_tensor(types::I8, &[rank, k]);
            let up_s = w.new_tensor(types::F32, &[k]);
            let down_f = w.new_tensor(types::F32, &[k, rank]);
            let up_f = w.new_tensor(types::F32, &[rank, k]);
            w.alloc_tensors(b.buffer_type()).unwrap();
            down.set_bytes(&dc);
            down_s.set_f32(&ds);
            up.set_bytes(&uc);
            up_s.set_f32(&us);
            down_f.set_f32(&dd);
            up_f.set_f32(&ud);
            let ctx = Context::new(16, 64);
            let xn = ctx.new_tensor(types::F32, &[k, n]);
            ctx.alloc_tensors(b.buffer_type()).unwrap();
            xn.set_f32(&x_f);
            let scale = 1.0 / hc as f32;
            let mixed = if ours {
                assert!(shape_fits((down, down_s), (up, up_s), xn, hc, true));
                mix(&ctx, (down, down_s), (up, up_s), xn, hc, scale)
            } else {
                let lo = ctx.silu(ctx.scale(ctx.mul_mat(down_f, xn), scale));
                let gate = ctx.mul_mat(up_f, lo);
                ctx.hc_pre_gated(
                    ctx.reshape_3d(xn, e, hc, n),
                    ctx.reshape_3d(gate, e, hc, n),
                    scale,
                )
            };
            let mixed = ctx.cont(mixed);
            let mut g = ctx.new_graph(64);
            g.expand(mixed);
            ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
                .unwrap();
            b.compute(&g).unwrap();
            mixed.to_f32()
        };
        let (am, bm) = (run(true), run(false));
        let rel = |a: &[f32], b: &[f32]| {
            let s = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / s
        };
        assert_eq!(am.len(), (e * n) as usize);
        assert!(rel(&am, &bm) < 1e-4, "{n} tokens, mixed: {}", rel(&am, &bm));
    }
}

/// The shapes taken: Qwen4-35B-A3B's mixers (8192 x 256, 4 streams) at 1-8 tokens, not 9; not
/// BF16 matrices, other stream counts, ranks the up kernel does not hold, or strided tokens.
#[test]
fn shapes() {
    let ctx = Context::new(32, 0);
    let (k, rank) = (8192i64, 256i64);
    let down = ctx.new_tensor(types::I8, &[k, rank]);
    let down_s = ctx.new_tensor(types::F32, &[rank]);
    let up = ctx.new_tensor(types::I8, &[rank, k]);
    let up_s = ctx.new_tensor(types::F32, &[k]);
    let fits = |d, u, x, hc| shape_fits(d, u, x, hc, true);
    for n in 1..=MAX_TOKENS {
        let xn = ctx.new_tensor(types::F32, &[k, n]);
        assert!(fits((down, down_s), (up, up_s), xn, 4), "{n} tokens");
        assert!(!fits((down, down_s), (up, up_s), xn, 2), "2 streams");
    }
    let xn9 = ctx.new_tensor(types::F32, &[k, 9]);
    assert!(!fits((down, down_s), (up, up_s), xn9, 4), "9 tokens");
    let bf16 = ctx.new_tensor(types::BF16, &[k, rank]);
    let xn = ctx.new_tensor(types::F32, &[k, 2]);
    assert!(!fits((bf16, down_s), (up, up_s), xn, 4), "BF16 down");
    let short = ctx.new_tensor(types::F32, &[rank - 1]);
    assert!(
        !fits((down, short), (up, up_s), xn, 4),
        "scales of other rows"
    );
    let wide = ctx.new_tensor(types::I8, &[k, MAX_RANK + 8]);
    let wide_s = ctx.new_tensor(types::F32, &[MAX_RANK + 8]);
    let wide_up = ctx.new_tensor(types::I8, &[MAX_RANK + 8, k]);
    assert!(
        !fits((wide, wide_s), (wide_up, up_s), xn, 4),
        "rank too wide"
    );
    let big = ctx.new_tensor(types::F32, &[2 * k, 2]);
    let strided = ctx.view_2d(big, [k, 2], 2 * k as usize * 4, 0);
    assert!(
        !fits((down, down_s), (up, up_s), strided, 4),
        "strided tokens"
    );
    // Never without CUDA.
    if !cfg!(feature = "cuda") {
        assert!(!super::fits((down, down_s), (up, up_s), xn, 4));
    }
}

/// The reference SiLU is ggml's `silu(scale · x)`.
#[test]
fn lo_act_is_scaled_silu() {
    assert_eq!(lo_act(0.0, 0.25), 0.0);
    let v = lo_act(8.0, 0.25);
    assert!((v - 2.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
}
