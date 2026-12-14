//! The ops' bits against ggml's chain on one GPU (#1371): for each step size, one graph holds
//! ggml's `mul_mat` of the merged down + inject weight, its `silu(scale(..))` of the down rows,
//! `mul_mat` of the up weight and its gated `hc_pre`, and [`super::down`] and [`super::up_mix`]
//! of the same inputs, and the Q8_1 blocks the up-mix writes against ggml's `quantize_q8_1`.
//! Used by the hidden `legion hc-mv1-check` subcommand (a build tree's binary on the GPU box).

use super::{GROUP, HC, Q8_0_BYTES, down, down_fits, up_mix, up_mix_fits};
use crate::ggml::{Backend, ComputeAllocator, Context, ffi, types};
use crate::model::core::q8_group;

/// One step size: outputs compared and how many differ in their bits, per part.
#[derive(Clone, Debug)]
pub struct Check {
    pub cols: usize,
    /// The down rows after the gate's SiLU: outputs, differing.
    pub lo: (usize, usize),
    /// The merged inject rows: outputs, differing.
    pub inject: (usize, usize),
    /// The gated mix: outputs, differing.
    pub mixed: (usize, usize),
    /// The mix's Q8_1 blocks the up-mix writes: bytes, differing (against ggml's
    /// `quantize_q8_1` of the reference mix).
    pub blocks: (usize, usize),
    /// Largest absolute difference over all parts.
    pub max_diff: f32,
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// A Q8_0 matrix of `blocks` blocks: int8 in -127..=127, scales in [0.001, 0.011).
fn weights(blocks: usize, seed: u64) -> Vec<u8> {
    let qs = noise(blocks * GROUP as usize, seed);
    let ds = noise(blocks, seed + 1);
    let mut out = Vec::with_capacity(blocks * Q8_0_BYTES);
    for (b, d) in ds.iter().enumerate() {
        // SAFETY: a plain conversion.
        let h = unsafe { ffi::ggml_fp32_to_fp16(0.006 + 0.005 * d) };
        out.extend_from_slice(&h.to_le_bytes());
        for q in &qs[b * GROUP as usize..(b + 1) * GROUP as usize] {
            out.push(((q * 127.0).round() as i8) as u8);
        }
    }
    out
}

fn compare(a: &[f32], b: &[f32]) -> (usize, usize, f32) {
    let (d, m) = a.iter().zip(b).fold((0, 0f32), |(n, m), (p, q)| {
        (
            n + usize::from(p.to_bits() != q.to_bits()),
            m.max((p - q).abs()),
        )
    });
    (a.len(), d, m)
}

/// The mixer of `e` values a stream, [`HC`] streams, low rank `rank` and `inject` merged inject
/// rows at every step size of `cols` on `gpu`: the ops against ggml's chain.
pub fn check(
    gpu: &mut Backend,
    e: usize,
    rank: usize,
    inject: usize,
    cols: &[usize],
) -> Result<Vec<Check>, String> {
    let hc = HC as usize;
    let k = e * hc;
    let rows = rank + inject;
    let scale = 1.0 / hc as f32;
    let mut out = Vec::new();
    for &n in cols {
        let ctx = Context::new(64, 64);
        let xn = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
        let wd = ctx
            .new_tensor(types::Q8_0, &[k as i64, rows as i64])
            .as_input();
        let up = ctx
            .new_tensor(types::Q8_0, &[rank as i64, k as i64])
            .as_input();
        if !down_fits(wd, rank as i64, xn) {
            return Err(format!("{n} columns: the down op does not take them"));
        }
        // The ops.
        let r = down(&ctx, wd, xn, rank as i64, scale);
        let nb1 = r.nb()[1];
        let lo = ctx.view_2d(r, [rank as i64, n as i64], nb1, 0);
        if !up_mix_fits(up, lo, xn, HC) {
            return Err(format!("{n} columns: the up-mix op does not take them"));
        }
        let mixed = up_mix(&ctx, up, lo, xn, HC, scale, true);
        let ours_q = ctx.cont(q8_group::quantized(&ctx, mixed)).as_output();
        let mixed = ctx.cont(mixed).as_output();
        let ours_lo = ctx.cont(lo).as_output();
        let ours_inj = ctx
            .cont(ctx.view_2d(r, [inject as i64, n as i64], nb1, rank * 4))
            .as_output();
        // ggml's chain.
        let m = ctx.mul_mat(wd, xn);
        let mnb = m.nb()[1];
        let lo_ref = ctx.silu(ctx.scale(
            ctx.cont(ctx.view_2d(m, [rank as i64, n as i64], mnb, 0)),
            scale,
        ));
        let inj_ref = ctx
            .cont(ctx.view_2d(m, [inject as i64, n as i64], mnb, rank * 4))
            .as_output();
        let gate = ctx.mul_mat(up, lo_ref);
        let mixed_ref = ctx.cont(ctx.hc_pre_gated(
            ctx.reshape_3d(xn, e as i64, hc as i64, n as i64),
            ctx.reshape_3d(gate, e as i64, hc as i64, n as i64),
            scale,
        ));
        let mixed_ref = ctx.reshape_2d(mixed_ref, e as i64, n as i64).as_output();
        let theirs_q = q8_group::quantized(&ctx, mixed_ref).as_output();
        let lo_ref = lo_ref.as_output();
        let mut graph = ctx.new_graph(128);
        for t in [
            mixed, ours_lo, ours_inj, lo_ref, inj_ref, mixed_ref, ours_q, theirs_q,
        ] {
            graph.expand(t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        // Some all-zero groups and one large value: ggml's quantization's corner cases.
        let mut xs = noise(k * n, 9000 + n as u64);
        xs[32..64].fill(0.0);
        xs[k / 2 + 7] = 30.0;
        xn.set_f32(&xs);
        wd.set_bytes(&weights(wd.nbytes() / Q8_0_BYTES, 9100));
        up.set_bytes(&weights(up.nbytes() / Q8_0_BYTES, 9200));
        gpu.compute(&graph).map_err(|e| e.to_string())?;
        let l = compare(&ours_lo.to_f32(), &lo_ref.to_f32());
        let i = compare(&ours_inj.to_f32(), &inj_ref.to_f32());
        let x = compare(&mixed.to_f32(), &mixed_ref.to_f32());
        let bytes = q8_group::quantized_bytes(e as i64, n as i64);
        let (qa, qb) = (ours_q.bytes(), theirs_q.bytes());
        let qd = qa[..bytes]
            .iter()
            .zip(&qb[..bytes])
            .filter(|(p, q)| p != q)
            .count();
        out.push(Check {
            cols: n,
            lo: (l.0, l.1),
            inject: (i.0, i.1),
            mixed: (x.0, x.1),
            blocks: (bytes, qd),
            max_diff: l.2.max(i.2).max(x.2),
        });
    }
    Ok(out)
}
