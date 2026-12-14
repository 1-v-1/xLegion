//! The fused up matmul and gated mix: ggml's stream-k split rule, the node layout and the
//! quantization, the CPU reference against ggml's `mul_mat` + `hc_pre_gated` on the CPU, and
//! (ignored, needs a GPU) bit for bit against ggml's two ops on CUDA.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::mmq_preq::tests::{noise, q8_0_matrix};
use crate::model::core::node_fuse::{Counts, rewrite_graph};

#[test]
fn l1_offset_reads_zero_and_one() {
    assert_eq!(l1_offset(Some("0")), 1000);
    assert_eq!(l1_offset(Some("1")), 2000);
    for v in [None, Some(""), Some("2"), Some("yes")] {
        assert_eq!(l1_offset(v), 0, "{v:?}");
    }
}

#[test]
fn mmq_whole_tiles_follows_ggml_stream_k() {
    // qwen4exp's up matmul (10240 rows, K 320) on a GB10 (48 SMs): 4096 tokens are 2560
    // tiles, 98% of 54 waves, a CTA per tile.
    assert!(mmq_whole_tiles(10240, 320, 4096, 48));
    // 9 tokens: one column tile (J 16), 80 tiles in 2 waves (83%), so 48 CTAs share the 800
    // K blocks; every share starts at a tile (17 -> 10, 33 -> 30, 50, 66 -> 60, ...).
    assert!(mmq_whole_tiles(10240, 320, 9, 48));
    // On 46 SMs the fourth share starts at block 69, moved back to 68: inside tile 6.
    assert!(!mmq_whole_tiles(10240, 320, 9, 46));
    // On 48 SMs every step size of this shape is whole.
    assert!((9..=8192).all(|n| mmq_whole_tiles(10240, 320, n, 48)));
    // Rows ggml tiles with the fallback configs, and nothing to tile.
    assert!(!mmq_whole_tiles(10240 + 64, 320, 4096, 48));
    assert!(!mmq_whole_tiles(10240, 320, 0, 48));
    assert!(!mmq_whole_tiles(10240, 320, 4096, 0));
}

#[test]
fn layout_parts_follow_each_other() {
    let (e, rank, n) = (2560usize, 320usize, 4097usize);
    let at = Layout::new(e, rank, n);
    assert!(at.lq >= e * n * 4 && at.lq.is_multiple_of(256));
    assert!(at.ld >= at.lq + rank * n && at.ld.is_multiple_of(256));
    assert!(at.floats * 4 >= at.ld + rank / 32 * n * 4);
    assert!(at.floats * 4 < at.ld + rank / 32 * n * 4 + 4);
}

#[test]
fn bf16_nodes_are_ggmls_nodes() {
    // A BF16 `up`: `lo` as BF16 in a node of the gate's shape, then the mixed values as a plain
    // `[e, n]` node reading it, as ggml's `mul_mat` and `hc_pre` (#836).
    let (e, rank, n) = (256i64, 320i64, 300i64);
    // Four tensors here and the op's nodes.
    let ctx = Context::new(16, 4);
    let up = ctx.new_tensor(types::BF16, &[rank, 4 * e]);
    let lo = ctx.cont(ctx.new_tensor(types::F32, &[rank, n]));
    let xn = ctx.new_tensor(types::F32, &[4 * e, n]);
    let mixed = up_mix(&ctx, up, lo, xn, 4, 0.25);
    assert_eq!(mixed.ne(), [e, n, 1, 1]);
    let srcs = mixed.srcs();
    assert_eq!(srcs.len(), 3);
    assert_eq!(srcs[1].ne(), [4 * e, n, 1, 1]);
    assert_eq!(srcs[1].srcs()[0].ne(), lo.ne());
    // SAFETY: live tensors; fields read only.
    unsafe {
        assert!((*mixed.raw()).view_src.is_null());
        assert!((*srcs[1].raw()).view_src.is_null());
        // The BF16 `lo` fits the gate's place.
        assert!((rank * n * 2) as usize <= srcs[1].elements() * 4);
    }
}

#[test]
fn quantize_group_is_ggmls() {
    let mut x = noise(32, 7);
    x[5] = -2.0;
    let mut q = [0i8; 32];
    let d = quantize_group(&x, &mut q);
    assert_eq!(d, 1.0 / (127.0 / 2.0));
    assert_eq!(q[5], -127);
    for (v, q) in x.iter().zip(q) {
        assert!((f32::from(q) * d - v).abs() <= d * 0.5 + 1e-6);
    }
    // An all-zero group: scale 0, quants 0 (NaN converts to 0).
    let d = quantize_group(&[0.0; 32], &mut q);
    assert_eq!((d, q), (0.0, [0i8; 32]));
}

#[test]
fn bf16_up_mix_defaults_on() {
    // On by default (#836): in ggml's two-node layout the greedy output equals ggml's ops'.
    assert!(BF16_ON.load(Ordering::Relaxed));
}

#[test]
fn fits_needs_the_gpu() {
    // On no GPU (the default until the engine sets one) nothing fits.
    let ctx = Context::new(4, 4);
    let up = ctx.new_tensor(types::Q8_0, &[320, 10240]);
    let lo = ctx.new_tensor(types::F32, &[320, 4096]);
    let xn = ctx.new_tensor(types::F32, &[10240, 4096]);
    assert!(!fits(up, lo, xn, 4));
    let up = ctx.new_tensor(types::BF16, &[320, 10240]);
    assert!(!fits(up, lo, xn, 4));
    assert!(!fits_up_bf16(up, 4096, 4));
}

/// A BF16 `[k, rows]` matrix of noise, as bytes.
fn bf16_matrix(k: usize, rows: usize, seed: u64) -> Vec<u8> {
    noise(k * rows, seed)
        .into_iter()
        .flat_map(|v| crate::model::nvfp4_mm::bf16_bits(v * 0.25).to_ne_bytes())
        .collect()
}

/// `up_mix` (`ours`) or ggml's `mul_mat` + `hc_pre_gated` on `backend`, for `n` tokens of
/// `e` columns, 4 streams and rank `rank`: the mixed values' bytes.
fn case(backend: &mut Backend, ours: bool, e: i64, rank: i64, n: i64, up: &[u8]) -> Vec<u8> {
    case_typed(backend, types::Q8_0, ours, e, rank, n, up)
}

/// [`case`] with an `up` of type `ty` (Q8_0 or BF16).
fn case_typed(
    backend: &mut Backend,
    ty: ffi::ggml_type,
    ours: bool,
    e: i64,
    rank: i64,
    n: i64,
    up: &[u8],
) -> Vec<u8> {
    let hc = 4;
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(ty, &[rank, hc * e]).as_input();
    let lo = ctx.new_tensor(types::F32, &[rank, n]).as_input();
    let xn = ctx.new_tensor(types::F32, &[hc * e, n]).as_input();
    let y = if ours {
        up_mix(&ctx, w, lo, xn, hc, 1.0 / hc as f32)
    } else {
        let gate = ctx.mul_mat(w, lo);
        ctx.hc_pre_gated(
            ctx.reshape_3d(xn, e, hc, n),
            ctx.reshape_3d(gate, e, hc, n),
            1.0 / hc as f32,
        )
    };
    let y = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(y);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    w.set_bytes(up);
    // lo as a SiLU output would be: mostly small, some larger.
    lo.set_f32(
        &noise((rank * n) as usize, 62)
            .iter()
            .map(|v| v * 1.5)
            .collect::<Vec<_>>(),
    );
    xn.set_f32(&noise((hc * e * n) as usize, 63));
    backend.compute(&graph).unwrap();
    y.bytes()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// On the CPU the reference quantizes `lo` to Q8_1-style F32 scales, ggml's CPU `mul_mat` to
/// Q8_0 (F16 scales): close, not equal.
#[test]
fn cpu_up_mix_matches_ggml_chain() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    let (e, rank) = (64i64, 320i64);
    let up = q8_0_matrix(rank as usize, (4 * e) as usize, 64);
    for n in [1, 9] {
        let ours = floats(&case(&mut cpu, true, e, rank, n, &up));
        let ggml = floats(&case(&mut cpu, false, e, rank, n, &up));
        let scale = ggml.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = ours
            .iter()
            .zip(&ggml)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 2e-3 * scale, "{n} tokens: {worst:e} of {scale:e}");
    }
}

/// With a BF16 `up` the CPU reference (F32 sums of `lo` rounded to BF16) is close to ggml's CPU
/// `mul_mat` + `hc_pre_gated` (its own BF16 dot products).
#[test]
fn cpu_bf16_up_mix_matches_ggml_chain() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    let (e, rank) = (64i64, 320i64);
    let up = bf16_matrix(rank as usize, (4 * e) as usize, 65);
    for n in [1, 9] {
        let ours = floats(&case_typed(&mut cpu, types::BF16, true, e, rank, n, &up));
        let ggml = floats(&case_typed(&mut cpu, types::BF16, false, e, rank, n, &up));
        let scale = ggml.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "nothing mixed");
        let worst = ours
            .iter()
            .zip(&ggml)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-4 * scale, "{n} tokens: {worst:e} of {scale:e}");
    }
}

/// On CUDA the BF16 op is close to ggml's `mul_mat` (cuBLAS) + `hc_pre_gated` at qwen4exp's
/// shape (2560 columns, 4 streams, rank 320) for prompt step sizes, and how many values differ
/// in their bits (cuBLAS picks its kernel per shape, so not always none: the op is opt-in); and
/// the time of each path.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_bf16_up_mix_is_close_to_ggml() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let (e, rank) = (2560i64, 320i64);
    let up = bf16_matrix(rank as usize, (4 * e) as usize, 66);
    for n in [256, 300, 1000, 2048, 4096] {
        let mut timed = |ours: bool| {
            let t0 = std::time::Instant::now();
            let y = case_typed(&mut gpu, types::BF16, ours, e, rank, n, &up);
            (y, t0.elapsed().as_secs_f64() * 1e3)
        };
        let (ours, ours_ms) = timed(true);
        let (ggml, ggml_ms) = timed(false);
        println!("{n} tokens: up_mix {ours_ms:.1} ms, ggml {ggml_ms:.1} ms (with setup)");
        let (a, b) = (floats(&ours), floats(&ggml));
        let diff = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        println!(
            "{n} tokens: {diff} of {} values differ, worst {worst:e}",
            a.len()
        );
        assert!(worst <= 1e-4 * scale, "{n} tokens: {worst:e} of {scale:e}");
    }
}

/// The mixer of a prompt step after the combine-and-norm, from the same inputs on `backend`:
/// with `rebuilt`, [`super::super::hc_norm::hc_post_norm_rebuilt`] (scales, no `xn`) and
/// [`up_mix_rebuilt`]; else `hc_post_norm` writing `xn` and [`up_mix`]. Both take the down
/// matmul from the quantized `xn`. `e` columns, 4 streams, rank `rank`, `n` tokens: the bytes of
/// the new streams, the inject weights and the mixed values.
fn chain_case(backend: &mut Backend, rebuilt: bool, e: i64, rank: i64, n: i64) -> [Vec<u8>; 3] {
    use super::super::hc_norm::{hc_post_norm, hc_post_norm_rebuilt};
    use crate::model::core::mmq_preq;
    let (hc, n_inj) = (4i64, 4i64);
    let k = hc * e;
    let ctx = Context::new(64, 64);
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let out = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let inj = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[k]).as_input();
    let w = ctx.new_tensor(types::F32, &[k, n_inj]).as_input();
    let down = ctx.new_tensor(types::Q8_0, &[k, rank]).as_input();
    let up = ctx.new_tensor(types::Q8_0, &[rank, k]).as_input();
    let silu = |lo| ctx.silu(ctx.scale(lo, 1.0 / hc as f32));
    let (r, ij, mixed) = if rebuilt {
        let p = hc_post_norm_rebuilt(&ctx, res, out, inj, g, w, 1e-6, false);
        let lo = silu(mmq_preq::mul_mat_cols(&ctx, down, p.xq, n));
        let m = up_mix_rebuilt(&ctx, up, lo, p.res, p.scales, g, hc, 1.0 / hc as f32);
        (p.res, p.inject, m)
    } else {
        let p = hc_post_norm(&ctx, res, out, inj, g, w, 1e-6, None, true);
        let lo = silu(mmq_preq::mul_mat(&ctx, down, p.xq.expect("xq"), p.xn));
        (
            p.res,
            p.inject,
            up_mix(&ctx, up, lo, p.xn, hc, 1.0 / hc as f32),
        )
    };
    let outs = [r, ij, mixed].map(|t| ctx.cont(t).as_output());
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    res.set_f32(&noise((k * n) as usize, 71));
    out.set_f32(&noise((e * n) as usize, 72));
    inj.set_f32(&noise((hc * n) as usize, 73));
    // gamma: noise with an all-zero group, tiny values (flushed to zero on the GPU) and huge ones.
    let mut gamma = noise(k as usize, 74);
    gamma[64..96].fill(0.0);
    gamma[160..192].iter_mut().for_each(|v| *v *= 1e-38);
    gamma[256..288].iter_mut().for_each(|v| *v *= 1e30);
    g.set_f32(&gamma);
    w.set_f32(&noise((k * n_inj) as usize, 75));
    down.set_bytes(&q8_0_matrix(k as usize, rank as usize, 76));
    up.set_bytes(&q8_0_matrix(rank as usize, k as usize, 77));
    backend.compute(&graph).unwrap();
    outs.map(|t| t.bytes())
}

/// On the CPU (the references) the rebuilt chain gives the bytes of the one with `xn`.
#[test]
fn cpu_rebuilt_chain_is_the_xn_chain() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [1, 9] {
        let ours = chain_case(&mut cpu, true, 128, 64, n);
        let xn = chain_case(&mut cpu, false, 128, 64, n);
        assert!(ours == xn, "{n} tokens: the rebuilt chain moved");
    }
}

/// `up_mix_rebuilt` from BF16 streams (#826) gives the bytes of the op from F32 streams
/// holding the same values (on the CPU, the reference).
#[test]
fn cpu_rebuilt_bf16_streams_are_the_f32_ones() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    check_bf16_streams(&mut cpu, 128, 64, 9);
}

/// The same on CUDA at qwen4exp's shape (`up_mix_mma` with BF16 streams against F32 ones).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rebuilt_bf16_streams_are_the_f32_ones() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in [9, 300, 4096] {
        check_bf16_streams(&mut gpu, 2560, 320, n);
    }
}

/// `up_mix_rebuilt` on `backend` from F32 streams and from BF16 ones with the same values, `e`
/// columns, 4 streams, rank `rank`, `n` tokens: the same bytes.
fn check_bf16_streams(backend: &mut Backend, e: i64, rank: i64, n: i64) {
    use crate::model::nvfp4_mm::bf16_bits;
    let hc = 4i64;
    let k = hc * e;
    let ctx = Context::new(64, 64);
    let up = ctx.new_tensor(types::Q8_0, &[rank, k]).as_input();
    let lo = ctx.new_tensor(types::F32, &[rank, n]).as_input();
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let res16 = ctx.new_tensor(types::BF16, &[e, hc, n]).as_input();
    let sc = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[k]).as_input();
    let outs = [res, res16].map(|r| {
        let m = up_mix_rebuilt(&ctx, up, lo, r, sc, g, hc, 1.0 / hc as f32);
        ctx.cont(m).as_output()
    });
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let bits: Vec<u16> = noise((k * n) as usize, 61)
        .into_iter()
        .map(bf16_bits)
        .collect();
    let widened: Vec<f32> = bits
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    res.set_f32(&widened);
    res16.set_bytes(
        &bits
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<u8>>(),
    );
    up.set_bytes(&q8_0_matrix(rank as usize, k as usize, 62));
    lo.set_f32(&noise((rank * n) as usize, 63));
    sc.set_f32(&noise((hc * n) as usize, 64));
    g.set_f32(&noise(k as usize, 65));
    backend.compute(&graph).unwrap();
    let [f, b] = outs.map(|t| t.bytes());
    assert!(floats(&f).iter().any(|v| *v != 0.0), "nothing mixed");
    assert!(f == b, "the BF16 streams moved the op");
}

/// On CUDA the rebuilt chain gives the bytes of the one with `xn` at qwen4exp's shape, with
/// each of the norm's kernels (the default one, the register one, the generic one).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rebuilt_chain_is_the_xn_chain() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for mode in [0, 2, 1] {
        super::super::hc_norm::force_post_norm_kernel(mode);
        for n in [9, 256, 300, 1000, 4096] {
            let t0 = std::time::Instant::now();
            let ours = chain_case(&mut gpu, true, 2560, 320, n);
            let t1 = std::time::Instant::now();
            let xn = chain_case(&mut gpu, false, 2560, 320, n);
            println!(
                "kernel {mode}, {n} tokens: rebuilt {:.1} ms, xn {:.1} ms (with setup)",
                (t1 - t0).as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3
            );
            for (i, what) in ["streams", "inject", "mixed"].iter().enumerate() {
                let diff = floats(&ours[i])
                    .iter()
                    .zip(floats(&xn[i]))
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    diff, 0,
                    "kernel {mode}, {n} tokens: {diff} {what} values moved"
                );
            }
        }
    }
    super::super::hc_norm::force_post_norm_kernel(0);
}

/// On CUDA the op is ggml's `mul_mat` (MMQ) + `hc_pre_gated`, bit for bit, at qwen4exp's shape
/// (2560 columns, 4 streams, rank 320) for step sizes ggml computes in whole tiles, from 9
/// tokens (ggml's first MMQ size) up; and the time of each path.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_up_mix_is_ggml_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let sms = crate::residency::cuda::caps(0).map_or(0, |c| c.sms) as i64;
    let (e, rank) = (2560i64, 320i64);
    let up = q8_0_matrix(rank as usize, (4 * e) as usize, 61);
    for n in [9, 16, 100, 128, 129, 300, 790, 1000, 2048, 4096] {
        if !mmq_whole_tiles(4 * e, rank, n, sms) {
            println!("{n} tokens: ggml splits tiles on {sms} SMs, not compared");
            continue;
        }
        let mut timed = |ours: bool| {
            let t0 = std::time::Instant::now();
            let y = case(&mut gpu, ours, e, rank, n, &up);
            (y, t0.elapsed().as_secs_f64() * 1e3)
        };
        let (ours, ours_ms) = timed(true);
        let (ggml, ggml_ms) = timed(false);
        println!("{n} tokens: up_mix {ours_ms:.1} ms, ggml {ggml_ms:.1} ms (with setup)");
        if ours != ggml {
            let (a, b) = (floats(&ours), floats(&ggml));
            let diff = a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            panic!(
                "{n} tokens: {diff} of {} values differ from ggml's",
                a.len()
            );
        }
    }
}

#[test]
fn bf16_rebuilt_nodes_are_the_xn_nodes() {
    // A BF16 `up` rebuilding `xn` (#836): the same two nodes as `up_mix`'s, the mix node
    // reading the streams, scales and gamma in place of `xn`.
    let (e, rank, n) = (256i64, 320i64, 300i64);
    let ctx = Context::new(16, 8);
    let up = ctx.new_tensor(types::BF16, &[rank, 4 * e]);
    let lo = ctx.cont(ctx.new_tensor(types::F32, &[rank, n]));
    let xn = ctx.new_tensor(types::F32, &[4 * e, n]);
    let res = ctx.new_tensor(types::F32, &[e, 4, n]);
    let sc = ctx.new_tensor(types::F32, &[4, n]);
    let g = ctx.new_tensor(types::F32, &[4 * e]);
    let plain = up_mix(&ctx, up, lo, xn, 4, 0.25);
    let ours = up_mix_rebuilt(&ctx, up, lo, res, sc, g, 4, 0.25);
    assert_eq!(ours.ne(), plain.ne());
    let (a, b) = (ours.srcs(), plain.srcs());
    assert_eq!(a.len(), 5);
    assert_eq!(a[1].ne(), b[1].ne());
    assert_eq!(a[1].srcs()[0].ne(), lo.ne());
    assert_eq!(ours.nbytes(), plain.nbytes(), "the mix node's size");
    // SAFETY: a live tensor; a field read only.
    unsafe {
        assert!((*ours.raw()).view_src.is_null());
    }
}

/// The mixer of a prompt step with BF16 mixer weights (the NVFP4 checkpoints) where the BF16
/// up-mix takes it, from the same inputs on `backend`: with `rebuilt`,
/// [`super::super::hc_norm::hc_post_norm_rebuilt_xnb`] (scales and the BF16 `xn`, no F32 `xn`)
/// and [`up_mix_rebuilt`]; else `hc_post_norm` writing `xn` and the BF16 copy and [`up_mix`]
/// (main's chain). Both take the down matmul from the BF16 `xn`. `e` columns, 4 streams, rank
/// `rank`, `n` tokens: the bytes of the new streams, the inject weights and the mixed values.
fn bf16_chain_case(
    backend: &mut Backend,
    rebuilt: bool,
    e: i64,
    rank: i64,
    n: i64,
) -> [Vec<u8>; 3] {
    use super::super::hc_norm::{hc_post_norm, hc_post_norm_rebuilt_xnb};
    let (hc, n_inj) = (4i64, 4i64);
    let k = hc * e;
    let ctx = Context::new(64, 64);
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let out = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let inj = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[k]).as_input();
    let w = ctx.new_tensor(types::F32, &[k, n_inj]).as_input();
    let down = ctx.new_tensor(types::BF16, &[k, rank]).as_input();
    let up = ctx.new_tensor(types::BF16, &[rank, k]).as_input();
    let scale = 1.0 / hc as f32;
    let lo = |xnb| ctx.silu(ctx.scale(ctx.mul_mat(down, xnb), scale));
    let (r, ij, m) = if rebuilt {
        let p = hc_post_norm_rebuilt_xnb(&ctx, res, out, inj, g, w, 1e-6, down, false);
        let mixed = up_mix_rebuilt(&ctx, up, lo(p.xnb), p.res, p.scales, g, hc, scale);
        (p.res, p.inject, mixed)
    } else {
        let p = hc_post_norm(&ctx, res, out, inj, g, w, 1e-6, Some(down), false);
        let mixed = up_mix(&ctx, up, lo(p.xnb.expect("the BF16 xn")), p.xn, hc, scale);
        (p.res, p.inject, mixed)
    };
    let outs = [r, ij, m].map(|t| ctx.cont(t).as_output());
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    res.set_f32(&noise((k * n) as usize, 81));
    out.set_f32(&noise((e * n) as usize, 82));
    inj.set_f32(&noise((hc * n) as usize, 83));
    // gamma: noise with an all-zero group, tiny values (flushed to zero on the GPU) and huge ones.
    let mut gamma = noise(k as usize, 84);
    gamma[64..96].fill(0.0);
    gamma[160..192].iter_mut().for_each(|v| *v *= 1e-38);
    gamma[256..288].iter_mut().for_each(|v| *v *= 1e3);
    g.set_f32(&gamma);
    w.set_f32(&noise((k * n_inj) as usize, 85));
    down.set_bytes(&bf16_matrix(k as usize, rank as usize, 86));
    up.set_bytes(&bf16_matrix(rank as usize, k as usize, 87));
    backend.compute(&graph).unwrap();
    outs.map(|t| t.bytes())
}

/// On the CPU (the references) the rebuilt BF16 chain gives the bytes of the one with `xn`.
#[test]
fn cpu_rebuilt_bf16_chain_is_the_xn_chain() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [1, 9] {
        let ours = bf16_chain_case(&mut cpu, true, 128, 64, n);
        let xn = bf16_chain_case(&mut cpu, false, 128, 64, n);
        assert!(floats(&xn[2]).iter().any(|v| *v != 0.0), "nothing mixed");
        assert!(ours == xn, "{n} tokens: the rebuilt BF16 chain moved");
    }
}

/// On sm_80+ (BF16 tensor cores: the GB10) the rebuilt BF16 chain (the register kernel writing
/// scales and the BF16 xn, `up_mix_bf16<true>` rebuilding xn) is main's chain bit for bit at
/// qwen4exp's shape (2560 columns, rank 320) and the step sizes the BF16 up-mix takes (256+
/// tokens); and the time of each.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an sm_80+ GPU"]
fn cuda_rebuilt_bf16_chain_is_the_xn_chain() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::fp8::bf16_mma() {
        println!("no BF16 tensor cores: skipped");
        return;
    }
    for n in [256, 300, 2058, 4096] {
        let t0 = std::time::Instant::now();
        let ours = bf16_chain_case(&mut gpu, true, 2560, 320, n);
        let t1 = std::time::Instant::now();
        let xn = bf16_chain_case(&mut gpu, false, 2560, 320, n);
        println!(
            "{n} tokens: rebuilt {:.1} ms, xn {:.1} ms (with setup)",
            (t1 - t0).as_secs_f64() * 1e3,
            t1.elapsed().as_secs_f64() * 1e3
        );
        for (i, what) in ["streams", "inject", "mixed"].iter().enumerate() {
            let diff = ours[i].iter().zip(&xn[i]).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{n} tokens: {diff} {what} bytes moved");
        }
    }
}

/// The BF16 up-mix rebuilding xn from BF16 streams (`--hc-bf16`, #1183) and from F32 streams
/// holding the same values, on `backend`: the mixed values' bytes of each.
fn bf16_streams_case(backend: &mut Backend, e: i64, rank: i64, n: i64) -> [Vec<u8>; 2] {
    let hc = 4i64;
    let k = hc * e;
    let ctx = Context::new(64, 64);
    let up = ctx.new_tensor(types::BF16, &[rank, k]).as_input();
    let lo = ctx.new_tensor(types::F32, &[rank, n]).as_input();
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let res16 = ctx.new_tensor(types::BF16, &[e, hc, n]).as_input();
    let sc = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[k]).as_input();
    let outs = [res, res16].map(|r| up_mix_rebuilt(&ctx, up, lo, r, sc, g, hc, 0.25).as_output());
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    up.set_bytes(&bf16_matrix(rank as usize, k as usize, 71));
    lo.set_f32(&noise((rank * n) as usize, 72));
    let r: Vec<u16> = noise((k * n) as usize, 73)
        .into_iter()
        .map(crate::model::nvfp4_mm::bf16_bits)
        .collect();
    let wide: Vec<f32> = r
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    res.set_f32(&wide);
    res16.set_bytes(&r.iter().flat_map(|b| b.to_ne_bytes()).collect::<Vec<_>>());
    sc.set_f32(
        &noise((hc * n) as usize, 74)
            .iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>(),
    );
    g.set_f32(&noise(k as usize, 75));
    backend.compute(&graph).unwrap();
    outs.map(|t| t.bytes())
}

/// BF16 streams widen exactly, so the mix is the F32 streams' bit for bit (the CPU reference).
#[test]
fn cpu_bf16_streams_up_mix_is_the_f32_one() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [1, 9] {
        let [f, b] = bf16_streams_case(&mut cpu, 128, 64, n);
        assert!(floats(&f).iter().any(|v| *v != 0.0), "nothing mixed");
        assert!(f == b, "{n} tokens: BF16 streams moved the mix");
    }
}

/// The same on sm_80+ at qwen4exp's shape: `up_mix_bf16<true, true>` against
/// `up_mix_bf16<true>`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an sm_80+ GPU"]
fn cuda_bf16_streams_up_mix_is_the_f32_one() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::fp8::bf16_mma() {
        println!("no BF16 tensor cores: skipped");
        return;
    }
    for n in [256, 300, 2058] {
        let [f, b] = bf16_streams_case(&mut gpu, 2560, 320, n);
        assert!(f == b, "{n} tokens: BF16 streams moved the mix");
    }
}

/// `lo` as BF16 sits at the end of its node, 256-byte aligned, within it (#1183).
#[test]
fn lob_sits_at_the_node_end() {
    for (rows, rank, n) in [(10240usize, 320usize, 4096usize), (512, 64, 9), (64, 16, 1)] {
        let bytes = rows * n * 4;
        let at = lob_offset(bytes, rank, n);
        assert_eq!(at % 256, 0, "{rows} {rank} {n}: aligned");
        let end = at + rank * n * 2;
        assert!(end <= bytes, "{rows} {rank} {n}: within the node");
        assert!(end + 256 > bytes, "{rows} {rank} {n}: at the end");
    }
}

/// The BF16 up-mix rebuilding `xn` and ggml's cast of its values to BF16, on the CPU, with the
/// node fusion (`fuse`) or as built: the cast's bytes, the mixed values' bytes (`keep_f32`: a
/// graph output, else read by the cast only) and what the fusion did.
fn mix_cast_case(fuse: bool, keep_f32: bool) -> (Vec<u8>, Option<Vec<u8>>, Counts) {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    let (e, rank, n, hc) = (128i64, 64i64, 9i64, 4i64);
    let k = hc * e;
    let ctx = Context::new(64, 64);
    // Inputs kept for the whole graph (outputs too), as weights and earlier layers' tensors are:
    // otherwise the allocator may put the cast in their memory once the mix has read them, and
    // the fusion rightly refuses a cast over what the mix reads.
    let kept = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
    let up = kept(types::BF16, &[rank, k]);
    let lo = kept(types::F32, &[rank, n]);
    let res = kept(types::F32, &[e, hc, n]);
    let sc = kept(types::F32, &[hc, n]);
    let g = kept(types::F32, &[k]);
    // `lo` made in the graph, as the down projection's output is.
    let lo2 = ctx.scale(lo, 1.5);
    let mixed = up_mix_rebuilt(&ctx, up, lo2, res, sc, g, hc, 0.25);
    let mixed = if keep_f32 { mixed.as_output() } else { mixed };
    let cast = ctx.cast(mixed, types::BF16).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(cast);
    if keep_f32 {
        graph.expand(mixed);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    // SAFETY: an allocated graph that has not run.
    let c = if fuse {
        unsafe { rewrite_graph(graph.raw(), false) }
    } else {
        Counts::default()
    };
    up.set_bytes(&bf16_matrix(rank as usize, k as usize, 81));
    lo.set_f32(&noise((rank * n) as usize, 82));
    res.set_f32(&noise((k * n) as usize, 83));
    sc.set_f32(
        &noise((hc * n) as usize, 84)
            .iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>(),
    );
    g.set_f32(&noise(k as usize, 85));
    cpu.compute(&graph).unwrap();
    (cast.bytes(), keep_f32.then(|| mixed.bytes()), c)
}

/// The fused cast is ggml's cast bit for bit; the mix skips its F32 values only where nothing
/// but the cast reads them.
#[test]
fn cpu_mix_cast_is_ggmls_cast() {
    for keep_f32 in [false, true] {
        let (built, built_f32, _) = mix_cast_case(false, keep_f32);
        let (fused, fused_f32, c) = mix_cast_case(true, keep_f32);
        assert_eq!(c.mix_cast, 1, "keep_f32 {keep_f32}: the cast fused");
        let skipped = usize::from(!keep_f32);
        assert_eq!(c.mix_f32_skipped, skipped, "keep_f32 {keep_f32}: skipped");
        assert!(built.iter().any(|&b| b != 0), "nothing mixed");
        assert!(built == fused, "keep_f32 {keep_f32}: the cast moved");
        assert!(built_f32 == fused_f32, "keep_f32 {keep_f32}: F32 moved");
    }
}

/// The BF16 up-mix rebuilding `xn`, its F32 values read by another node as well as by ggml's
/// cast to BF16 (through a reshape with `view`), its inputs freed after it, on the CPU: as
/// built, or (`early`) with the cast made the mix's before the graph is planned again
/// ([`EARLY_CAST_RELAYOUT`](crate::model::core::node_fuse::fold::EARLY_CAST_RELAYOUT)) and
/// the node fusion run. The cast's bytes, the other reader's and what the fusion did.
fn early_cast_case(early: bool, view: bool) -> (Vec<u8>, Vec<u8>, Counts) {
    use crate::model::core::node_fuse::fold::EARLY_CAST_RELAYOUT;
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    let (e, rank, n, hc) = (128i64, 64i64, 9i64, 4i64);
    let k = hc * e;
    let ctx = Context::new(64, 64);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let up = input(types::BF16, &[rank, k]);
    let lo = input(types::F32, &[rank, n]);
    let res = input(types::F32, &[e, hc, n]);
    let sc = input(types::F32, &[hc, n]);
    let g = input(types::F32, &[k]);
    // The mix's inputs made in the graph, so they are freed once it has read them.
    let lo2 = ctx.scale(lo, 1.5);
    let res2 = ctx.scale(res, 0.5);
    let mixed = up_mix_rebuilt(&ctx, up, lo2, res2, sc, g, hc, 0.25);
    // The mix is F32 `[e, n]` (the block input); the view is all of it as one row.
    assert_eq!(mixed.ne(), [e, n, 1, 1]);
    let src = if view {
        ctx.reshape_2d(mixed, e * n, 1)
    } else {
        mixed
    };
    let cast = ctx.cast(src, types::BF16);
    // Readers after both, so the cast lives past the mix's inputs.
    let other = ctx.scale(mixed, 2.0).as_output();
    let read = ctx.scale(ctx.cast(cast, types::F32), 1.0).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(other);
    graph.expand(read);
    let allocator = ComputeAllocator::new(cpu.buffer_type());
    let allocator = if early {
        allocator.with_relayout(EARLY_CAST_RELAYOUT)
    } else {
        allocator
    };
    ctx.alloc_graph(&graph, allocator).unwrap();
    // SAFETY: an allocated graph that has not run.
    let c = if early {
        unsafe { rewrite_graph(graph.raw(), false) }
    } else {
        Counts::default()
    };
    up.set_bytes(&bf16_matrix(rank as usize, k as usize, 81));
    lo.set_f32(&noise((rank * n) as usize, 82));
    res.set_f32(&noise((k * n) as usize, 83));
    sc.set_f32(
        &noise((hc * n) as usize, 84)
            .iter()
            .map(|v| v.abs() + 0.5)
            .collect::<Vec<_>>(),
    );
    g.set_f32(&noise(k as usize, 85));
    cpu.compute(&graph).unwrap();
    (read.bytes(), other.bytes(), c)
}

/// The early cast (#1183) is ggml's cast bit for bit, the F32 values' other reader unmoved, and
/// the node fusion counts it (it fuses nothing more there).
#[test]
fn cpu_early_cast_is_ggmls_cast() {
    for view in [false, true] {
        let (built, built_f32, _) = early_cast_case(false, view);
        let (early, early_f32, c) = early_cast_case(true, view);
        assert_eq!(c.early_cast, 1, "view {view}: the cast made early");
        assert_eq!(c.mix_cast, 0, "view {view}: nothing fused after");
        assert!(built.iter().any(|&b| b != 0), "nothing mixed");
        assert!(built == early, "view {view}: the cast moved");
        assert!(built_f32 == early_f32, "view {view}: F32 moved");
    }
}

/// `legion hc-up-mix-bench`'s variants read and write `up_mix_bf16_reg`'s options by name.
#[test]
fn bench_variants_parse() {
    use bench::Variant;
    let v = |s: &str| Variant::parse(s).unwrap();
    assert_eq!(v("2"), Variant::new(2, None));
    assert_eq!(v("1002:none"), Variant::new(1002, Some(0)));
    assert_eq!(v("2:ld+xs"), Variant::new(2, Some(REG_LD | REG_XS)));
    assert_eq!(v("2:15"), Variant::new(2, Some(REG_ALL)));
    assert_eq!(v("2:pd2+cross"), Variant::new(2, Some(REG_PD2 | REG_CROSS)));
    for s in ["2:foo", "x", "2:16", "2:-1", "2:ld+"] {
        assert!(Variant::parse(s).is_err(), "{s}");
    }
    for s in ["2", "1002:none", "2:pd2+xs+ld+cross", "2:ld"] {
        assert_eq!(v(s).to_string(), s);
    }
    // What ran: the kernel, and the options where some were forced.
    assert!(v("2:ld").ran_as(2, REG_LD));
    assert!(!v("2:ld+xs").ran_as(2, REG_LD), "XS dropped");
    assert!(!v("2:ld").ran_as(1, 0), "fell back to up_mix_bf16");
    assert!(v("2").ran_as(2, REG_PD2));
    assert!(v("0").ran_as(1, 0) && v("1").ran_as(1, 0));
    // The default picking up_mix_bf16_reg still runs the options asked for; picking
    // up_mix_bf16 has none to run.
    assert!(v("0:ld+xs").ran_as(2, REG_LD | REG_XS));
    assert!(!v("0:ld+xs").ran_as(2, REG_LD), "XS dropped");
    assert!(
        !v("0:ld+xs").ran_as(1002, REG_LD),
        "XS dropped, lo through L2"
    );
    assert!(v("0:ld+xs").ran_as(1, 0));
}

/// The options' switch tests change the same configured options: one at a time.
static REG_OPTS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The configured options with `set(false)`, then with `set(true)`.
fn reg_opts_off_on(set: fn(bool)) -> (i32, i32) {
    let _lock = REG_OPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set(false);
    let off = REG_OPTS.load(std::sync::atomic::Ordering::Relaxed);
    set(true);
    let on = REG_OPTS.load(std::sync::atomic::Ordering::Relaxed);
    (off, on)
}

/// `--no-hc-up-mix-ldmatrix` takes ldmatrix out of the default options and nothing else.
#[test]
fn ldmatrix_switch_is_the_ld_bit() {
    assert_eq!(DEFAULT_REG_OPTS, REG_LD | REG_XS);
    let (off, on) = reg_opts_off_on(set_up_mix_ldmatrix);
    assert_eq!(off, DEFAULT_REG_OPTS & !REG_LD);
    assert_eq!(on, DEFAULT_REG_OPTS);
}

/// `--no-hc-up-mix-stage` takes the shared-memory staging out of the default options and
/// nothing else.
#[test]
fn stage_switch_is_the_xs_bit() {
    assert_eq!(
        DEFAULT_REG_OPTS & (REG_PD2 | REG_CROSS),
        0,
        "the prefetch options stay off"
    );
    let (off, on) = reg_opts_off_on(set_up_mix_stage);
    assert_eq!(off, DEFAULT_REG_OPTS & !REG_XS);
    assert_eq!(on, DEFAULT_REG_OPTS);
}

/// Qwen3.8-Flash-Next's mixer at the token counts of the docs command's steps (#1183): 12,288
/// (a full prompt step), 8,067 (a tail with a part tile and a part run), 129 and 1.
fn flash_next_mixer(tokens: Vec<i64>) -> bench::Config {
    bench::Config {
        e: 2560,
        rank: 320,
        tokens,
        ..bench::Config::default()
    }
}

/// Qwen4-35B-A3B's mixer (#1375: 2,048 columns, rank 256, the KS = 16 form) at token counts
/// around the default's 512-token threshold: 512 (whole tiles), 527 (a part tile and a part run)
/// and 511 (the default runs `up_mix_bf16`).
fn qwen4_35b_a3b_mixer(tokens: Vec<i64>) -> bench::Config {
    bench::Config {
        e: 2048,
        rank: 256,
        tokens,
        ..bench::Config::default()
    }
}

/// Every `up_mix_bf16_reg` option alone and together, with `lo` through L1 (kernel 2 on a GB10)
/// and L2 only (1002), the default and `up_mix_bf16`: the same bits as the kernel without
/// options in every mode, the docs command's forms (F32 streams with and without lazy streams,
/// BF16 streams, `xn`) included, for Qwen3.8-Flash-Next's rank-320 mixer and Qwen4-35B-A3B's
/// rank-256 one. Each check must have run the options it forced.
#[test]
#[ignore = "needs an sm_80+ GPU"]
fn cuda_up_mix_reg_options_are_the_same_bits() {
    use bench::Variant;
    let mut gpu = crate::ggml::backend_by_name("CUDA0").expect("no CUDA0");
    let all = [
        0,
        REG_PD2,
        REG_XS,
        REG_LD,
        REG_CROSS,
        REG_XS | REG_LD,
        REG_ALL,
    ];
    let variants: Vec<Variant> = [2, 1002]
        .iter()
        .flat_map(|&k| all.iter().map(move |&o| Variant::new(k, Some(o))))
        .chain([
            Variant::new(0, Some(DEFAULT_REG_OPTS)),
            Variant::new(1, Some(0)),
        ])
        .collect();
    for mut cfg in [
        flash_next_mixer(vec![12288, 8067, 129, 1]),
        qwen4_35b_a3b_mixer(vec![512, 527, 511]),
    ] {
        cfg.copies = 1;
        cfg.reference = Variant::new(2, Some(0));
        cfg.variants = variants.clone();
        let checks = bench::check(&mut gpu, &cfg).unwrap();
        assert_eq!(
            checks.len(),
            cfg.tokens.len() * bench::MODES.len() * cfg.variants.len()
        );
        for c in &checks {
            eprintln!(
                "rank {} {:>6} {:<5} {:>14} ran {}:{} differing {} of {}",
                cfg.rank,
                c.tokens,
                c.mode,
                c.variant.to_string(),
                c.ran,
                c.ran_opts,
                c.differing,
                c.values
            );
        }
        for c in &checks {
            let what = format!(
                "rank {} {} tokens {} {}",
                cfg.rank, c.tokens, c.mode, c.variant
            );
            assert!(
                c.variant.ran_as(c.ran, c.ran_opts),
                "{what}: ran {}:{}",
                c.ran,
                c.ran_opts
            );
            assert_eq!(
                c.differing, 0,
                "{what}: {} of {} values",
                c.differing, c.values
            );
        }
    }
}

/// The microbench (#1183): every option against the kernel without them, call by call, which
/// runs first alternating per round; median, min and speedup per mode and token count (with
/// `--nocapture`). Fails only when a variant did not run as forced.
#[test]
#[ignore = "needs an sm_80+ GPU; a timing run"]
fn cuda_up_mix_reg_options_microbench() {
    use bench::Variant;
    let mut gpu = crate::ggml::backend_by_name("CUDA0").expect("no CUDA0");
    let base = Variant::new(2, Some(0));
    let mut cfg = flash_next_mixer(vec![12288, 8067]);
    cfg.copies = 8;
    cfg.rounds = 15;
    cfg.variants = [
        0,
        REG_LD,
        REG_PD2,
        REG_XS,
        REG_CROSS,
        REG_LD | REG_XS,
        REG_LD | REG_PD2,
        REG_ALL,
    ]
    .map(|o| Variant::new(2, Some(o)))
    .to_vec();
    let rows = bench::ab(&mut gpu, &cfg, &["s16", "f32", "pre", "bf16"], base).unwrap();
    println!(
        "{:>6} {:<5} {:>14} {:>9} {:>9} {:>9} {:>9} {:>7} {:>7}",
        "tokens",
        "mode",
        "variant",
        "base med",
        "var med",
        "base min",
        "var min",
        "speedup",
        "min sp"
    );
    for r in &rows {
        println!(
            "{:>6} {:<5} {:>14} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>7.3} {:>7.3}",
            r.tokens,
            r.mode,
            r.variant.to_string(),
            r.median[0] * 1e6,
            r.median[1] * 1e6,
            r.min[0] * 1e6,
            r.min[1] * 1e6,
            r.speedup(),
            r.speedup_min()
        );
    }
    for r in &rows {
        assert!(r.base.ran_as(r.ran[0].0, r.ran[0].1), "{r:?}");
        assert!(r.variant.ran_as(r.ran[1].0, r.ran[1].1), "{r:?}");
    }
}
