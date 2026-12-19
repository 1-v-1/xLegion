//! The mixer chain's ops against ggml's: on the CPU (the references, within libm's `expf` and
//! summation order) and, ignored (needs a GPU), bit for bit against ggml-cuda's ops.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::mmq_preq::tests::noise;

#[test]
fn chain_defaults_on() {
    assert!(on());
}

/// Which op a case builds.
#[derive(Clone, Copy, Debug)]
enum Op {
    LoAct,
    Combine,
    RmsMul,
    /// [`combine_rms`]'s normed streams (ggml's: the combine, then the norm of its result).
    CombineRms,
    /// [`combine_rms`]'s new streams.
    CombineRmsStreams,
}

/// Every op [`case`] builds.
const OPS: [Op; 5] = [
    Op::LoAct,
    Op::Combine,
    Op::RmsMul,
    Op::CombineRms,
    Op::CombineRmsStreams,
];

/// `op` as this module's node (`ours`) or ggml's ops on `backend`, `e` columns, 4 streams, `n`
/// tokens (for [`Op::LoAct`] `e · n` values): the result's bytes. The streams of
/// [`Op::RmsMul`] are a strided view (every other token of a wider tensor), as a mixer may get.
fn case(backend: &mut Backend, op: Op, ours: bool, e: i64, n: i64) -> Vec<u8> {
    let hc = 4i64;
    let ctx = Context::new(32, 32);
    let a = ctx.new_tensor(types::F32, &[e, hc, 2 * n]).as_input();
    let b = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let c = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * hc]).as_input();
    let y = match op {
        Op::LoAct => {
            // A plain node to act on, as the down matmul's result is.
            let lo = ctx.cont(b);
            if ours {
                ctx.external_inplace(&HC_LO_ACT, lo, &[], &[0.25f32.to_bits() as i32])
            } else {
                ctx.silu(ctx.scale(lo, 0.25))
            }
        }
        Op::Combine => {
            let res = ctx.view_3d(a, [e, hc, n], [e as usize * 4, (e * hc) as usize * 4], 0);
            let inj = ctx.cont(c);
            if ours {
                combine(&ctx, b, res, inj)
            } else {
                let w = ctx.scale(ctx.sigmoid(ctx.scale(inj, 1.0 / hc as f32)), 2.0);
                ctx.hc_post(b, res, w)
            }
        }
        Op::RmsMul => {
            // Every other token: a token stride of two tokens' streams.
            let x = ctx.view_3d(
                a,
                [e, hc, n],
                [e as usize * 4, 2 * (e * hc) as usize * 4],
                0,
            );
            if ours {
                rms_mul(&ctx, x, g, 1e-6)
            } else {
                ctx.mul(ctx.rms_norm(x, 1e-6), ctx.reshape_2d(g, e, hc))
            }
        }
        Op::CombineRms | Op::CombineRmsStreams => {
            let res = ctx.view_3d(a, [e, hc, n], [e as usize * 4, (e * hc) as usize * 4], 0);
            let inj = ctx.cont(c);
            let (streams, xn) = if ours {
                combine_rms(&ctx, b, res, inj, g, 1e-6)
            } else {
                let w = ctx.scale(ctx.sigmoid(ctx.scale(inj, 1.0 / hc as f32)), 2.0);
                let s = ctx.hc_post(b, res, w);
                (s, ctx.mul(ctx.rms_norm(s, 1e-6), ctx.reshape_2d(g, e, hc)))
            };
            if matches!(op, Op::CombineRms) {
                xn
            } else {
                streams
            }
        }
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Allocate every tensor too: the uses tables below fill only some inputs, and a
    // table/builder mismatch should cost memory, not a "no memory yet" panic.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    // Only the inputs `op` reads are in the graph and get memory.
    let (uses_a, uses_b, uses_c, uses_g) = match op {
        Op::LoAct => (false, true, false, false),
        Op::Combine => (true, true, true, false),
        Op::RmsMul => (true, false, false, true),
        Op::CombineRms | Op::CombineRmsStreams => (true, true, true, true),
    };
    if uses_a {
        a.set_f32(&noise((e * hc * 2 * n) as usize, 71));
    }
    if uses_b {
        b.set_f32(
            &noise((e * n) as usize, 72)
                .iter()
                .map(|v| 8.0 * v)
                .collect::<Vec<_>>(),
        );
    }
    if uses_c {
        c.set_f32(
            &noise((hc * n) as usize, 73)
                .iter()
                .map(|v| 4.0 * v)
                .collect::<Vec<_>>(),
        );
    }
    if uses_g {
        g.set_f32(&noise((e * hc) as usize, 74));
    }
    backend.compute(&graph).unwrap();
    out.bytes()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn cpu_ops_are_ggml_ops() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for op in OPS {
        for (e, n) in [(256, 1), (2560, 3), (96, 9)] {
            let (a, b) = (
                floats(&case(&mut cpu, op, true, e, n)),
                floats(&case(&mut cpu, op, false, e, n)),
            );
            assert_eq!(a.len(), b.len());
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "{op:?} {e}x{n}, value {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn fits_checks() {
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[2560, 4, 3]);
    let g = ctx.new_tensor(types::F32, &[2560 * 4]);
    let short = ctx.new_tensor(types::F32, &[2560]);
    // Never off a GPU.
    assert!(!rms_mul_fits(x, g, false));
    assert!(!rms_mul_fits(x, short, true));
    let out = ctx.new_tensor(types::F32, &[2560, 3]);
    let inj = ctx.new_tensor(types::F32, &[4, 3]);
    // A leaf inject (not a node ggml would take over in place) is not taken.
    assert!(!combine_fits(out, x, inj, true));
    assert!(!plain_node(inj));
    assert!(plain_node(ctx.cont(inj)));
}

/// Merged down + inject parts (#1228) go to the chain only where its ops read their strided
/// rows: with `--hc-chain-ggml` (chain off) or off a GPU, only one-token steps, whose parts are
/// contiguous.
#[test]
fn merged_parts_only_where_the_chain_reads_strides() {
    for n in [2, 3, 8] {
        assert!(!takes_merged_with(false, true, n), "chain off, {n} tokens");
        assert!(!takes_merged_with(true, false, n), "off a GPU, {n} tokens");
        assert!(!takes_merged_with(false, false, n));
        assert_eq!(takes_merged_with(true, true, n), cfg!(feature = "cuda"));
    }
    for (on, gpu) in [(false, false), (false, true), (true, false), (true, true)] {
        assert!(takes_merged_with(on, gpu, 1));
    }
}

/// ggml's chain on a strided part of a matmul's rows (a merged down + inject's down part)
/// gives each token's own rows: `lo_act` off the GPU equals it on the part made contiguous.
#[test]
fn lo_act_fallback_reads_each_tokens_rows() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    let (k, rows, part, n) = (64i64, 40i64, 32i64, 3i64);
    let run = |strided: bool, cpu: &mut Backend| {
        let ctx = Context::new(32, 32);
        let w = ctx.new_tensor(types::F32, &[k, rows]).as_input();
        let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
        let r = ctx.mul_mat(w, x);
        let lo = ctx.view_2d(r, [part, n], r.nb()[1], 0);
        let lo = if strided { lo } else { ctx.cont(lo) };
        assert_eq!(lo.is_contiguous(), !strided);
        let out = ctx.cont(lo_act(&ctx, lo, 0.25, false)).as_output();
        let mut graph = ctx.new_graph(64);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
            .unwrap();
        w.set_f32(&noise((k * rows) as usize, 3));
        x.set_f32(&noise((k * n) as usize, 4));
        cpu.compute(&graph).unwrap();
        floats(&out.bytes())
    };
    let (a, b) = (run(true, &mut cpu), run(false, &mut cpu));
    assert_eq!(a.len(), (part * n) as usize);
    assert_eq!(a, b);
}

/// On a GPU each op gives ggml-cuda's bits at qwen4exp's shape (2560 columns, 4 streams) and
/// the step sizes the chain runs (1-8 tokens) and a prompt's.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_ops_are_ggml_ops_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for op in OPS {
        for (e, n) in [
            (2560, 1),
            (2560, 3),
            (2560, 8),
            (2560, 300),
            (320, 2048),
            (96, 5),
        ] {
            let ours = case(&mut gpu, op, true, e, n);
            let ggml = case(&mut gpu, op, false, e, n);
            let diff = ours
                .chunks(4)
                .zip(ggml.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "{op:?} {e}x{n}: {diff} values moved");
        }
    }
}

/// The mixer's down matmul with the gate activation in its epilogue
/// ([`crate::model::dense_mv::mul_mat_act`], #1375) and the two ops it replaces (`ours` false:
/// the matmul, then [`lo_act_op`]), BF16 `[k, m]` weights and `n` tokens: the result's bytes.
fn down_act_case(backend: &mut Backend, ours: bool, k: i64, m: i64, n: i64) -> Vec<u8> {
    use crate::model::dense_mv;
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let w = ctx.new_tensor(types::BF16, &[k, m]).as_input();
    let y = if ours {
        dense_mv::mul_mat_act(&ctx, w, x, 0.25)
    } else {
        lo_act_op(&ctx, dense_mv::mul_mat(&ctx, &[w], x)[0], 0.25)
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Allocate every tensor too: the uses tables below fill only some inputs, and a
    // table/builder mismatch should cost memory, not a "no memory yet" panic.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    x.set_f32(
        &noise((k * n) as usize, 81)
            .iter()
            .map(|v| 4.0 * v)
            .collect::<Vec<_>>(),
    );
    let bf16: Vec<u8> = noise((k * m) as usize, 82)
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
        .collect();
    w.set_bytes(&bf16);
    backend.compute(&graph).unwrap();
    out.bytes()
}

#[test]
fn cpu_down_act_is_down_then_act() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (k, m, n) in [(256, 64, 2), (512, 32, 9)] {
        let (a, b) = (
            down_act_case(&mut cpu, true, k, m, n),
            down_act_case(&mut cpu, false, k, m, n),
        );
        assert_eq!(a, b, "{k}x{m}, {n} tokens");
    }
}

/// On a GPU where the dense op runs, the down matmul with the activation in its epilogue gives
/// the bits of the matmul then the activation kernel, at Qwen4-35B-A3B's mixer shape (8,192 x
/// 256) and qwen4exp's (10,240 x 320), 2-16 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_down_act_is_down_then_act_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::dense_mv::device_supported() {
        eprintln!("dense_mv: not supported on this GPU, skipped");
        return;
    }
    for (k, m) in [(8192, 256), (10240, 320)] {
        for n in 2..=16 {
            let ours = down_act_case(&mut gpu, true, k, m, n);
            let two = down_act_case(&mut gpu, false, k, m, n);
            let diff = ours
                .chunks(4)
                .zip(two.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "{k}x{m}, {n} tokens: {diff} values moved");
        }
    }
}

#[test]
fn mmvf_threads_is_ggmls_choice() {
    // Qwen4-35B-A3B's and qwen4exp's mixer widths (4 x 2,048 and 4 x 2,560) take 256 threads.
    assert_eq!(mmvf_threads(8192), 256);
    assert_eq!(mmvf_threads(10240), 256);
    assert_eq!(mmvf_threads(64), 32);
    // 448 values: 224 threads run one pair each, 256 too, so the first (224) stays.
    assert_eq!(mmvf_threads(448), 224);
}

#[test]
fn inject_mv_is_opt_in() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::F32, &[8192, 4]);
    let xn = ctx.new_tensor(types::F32, &[8192, 4]);
    assert!(!INJECT_MV.load(Ordering::Relaxed));
    assert!(!inject_mv_fits(w, xn, true));
}

/// The inject op (`ours`) or ggml's `mul_mat` of F32 `[k, 4]` weights and `n` tokens: the
/// result's bytes.
fn inject_case(backend: &mut Backend, ours: bool, k: i64, n: i64) -> Vec<u8> {
    let ctx = Context::new(32, 32);
    let w = ctx.new_tensor(types::F32, &[k, 4]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let y = if ours {
        inject_mv(&ctx, w, x)
    } else {
        ctx.mul_mat(w, x)
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Allocate every tensor too: the uses tables below fill only some inputs, and a
    // table/builder mismatch should cost memory, not a "no memory yet" panic.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    w.set_f32(&noise((k * 4) as usize, 91));
    x.set_f32(&noise((k * n) as usize, 92));
    backend.compute(&graph).unwrap();
    out.bytes()
}

#[test]
fn cpu_inject_mv_is_the_matmul() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [2, 5, 8] {
        let a = floats(&inject_case(&mut cpu, true, 8192, n));
        let b = floats(&inject_case(&mut cpu, false, 8192, n));
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!(
                (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                "{n} tokens, value {i}: {a} vs {b}"
            );
        }
    }
}

/// On a GPU the inject op gives ggml-cuda's bits where ggml-cuda runs `mul_mat_vec_f` (1-3
/// tokens on tensor-core GPUs), and runs at 4-8 tokens (cuBLAS's TF32 there: close, not equal).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_inject_mv_is_ggmls_mmvf() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for k in [8192, 10240] {
        for n in 1..=8 {
            let ours = inject_case(&mut gpu, true, k, n);
            let ggml = inject_case(&mut gpu, false, k, n);
            if n <= 3 {
                assert_eq!(ours, ggml, "k {k}, {n} tokens");
            } else {
                for (a, b) in floats(&ours).iter().zip(&floats(&ggml)) {
                    assert!(
                        (a - b).abs() <= 1e-2 * (1.0 + b.abs()),
                        "k {k}, {n} tokens: {a} vs {b}"
                    );
                }
            }
        }
    }
}

/// [`rms_mul_q8`] on `backend` for `e` columns, 4 streams, `n` tokens: (its xn and Q8_1 blocks,
/// [`rms_mul`]'s xn and [`q8_group::quantized`]'s blocks of a copy of it).
fn q8_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 4] {
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[e, 4, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * 4]).as_input();
    let xn = rms_mul_q8(&ctx, x, g, 1e-6);
    assert!(q8_group::has_quantized(&ctx, xn));
    let ours_q = q8_group::quantized(&ctx, xn).as_output();
    let ours = ctx.cont(xn).as_output();
    let plain = ctx.cont(ctx.reshape_2d(rms_mul(&ctx, x, g, 1e-6), e * 4, n));
    let theirs_q = q8_group::quantized(&ctx, plain).as_output();
    let theirs = plain.as_output();
    let mut graph = ctx.new_graph(64);
    for t in [ours_q, ours, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Allocate every tensor too: the uses tables below fill only some inputs, and a
    // table/builder mismatch should cost memory, not a "no memory yet" panic.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    x.set_f32(&noise((e * 4 * n) as usize, 75));
    g.set_f32(&noise((e * 4) as usize, 76));
    backend.compute(&graph).unwrap();
    [
        ours.bytes(),
        ours_q.bytes(),
        theirs.bytes(),
        theirs_q.bytes(),
    ]
}

/// The norm's own Q8_1 blocks are the quantize op's of its output, its F32 values unchanged.
#[test]
fn rms_mul_q8_writes_the_quantize_ops_blocks_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 1), (256, 3)] {
        let [xn, q, xn2, q2] = q8_case(&mut cpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// The same on a GPU, bit for bit, at Qwen4-35B-A3B's width and 1-8 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rms_mul_q8_writes_the_quantize_ops_blocks() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 1), (2048, 4), (2048, 8), (256, 3)] {
        let [xn, q, xn2, q2] = q8_case(&mut gpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// [`combine_rms_q8`] on `backend` for `e` columns, 4 streams, `n` tokens: (its streams, xn and
/// Q8_1 blocks, [`combine_rms`]'s streams and xn and [`q8_group::quantized`]'s blocks of a copy
/// of that xn).
fn combine_q8_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 6] {
    let hc = 4i64;
    let ctx = Context::new(32, 32);
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let out = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let inj_in = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * hc]).as_input();
    let inj = ctx.cont(inj_in);
    let (s, xn) = combine_rms_q8(&ctx, out, res, inj, g, 1e-6, &[]);
    assert!(q8_group::has_quantized(&ctx, xn));
    let ours_q = q8_group::quantized(&ctx, xn).as_output();
    let ours_s = ctx.cont(s).as_output();
    let ours = ctx.cont(xn).as_output();
    let (s2, xn2) = combine_rms(&ctx, out, res, inj, g, 1e-6);
    let theirs_s = ctx.cont(s2).as_output();
    let plain = ctx.cont(ctx.reshape_2d(ctx.cont(xn2), e * hc, n));
    let theirs_q = q8_group::quantized(&ctx, plain).as_output();
    let theirs = plain.as_output();
    let mut graph = ctx.new_graph(64);
    for t in [ours_q, ours_s, ours, theirs_s, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Allocate every tensor too: the uses tables below fill only some inputs, and a
    // table/builder mismatch should cost memory, not a "no memory yet" panic.
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    res.set_f32(&noise((e * hc * n) as usize, 81));
    out.set_f32(
        &noise((e * n) as usize, 82)
            .iter()
            .map(|v| 8.0 * v)
            .collect::<Vec<_>>(),
    );
    inj_in.set_f32(
        &noise((hc * n) as usize, 83)
            .iter()
            .map(|v| 4.0 * v)
            .collect::<Vec<_>>(),
    );
    g.set_f32(&noise((e * hc) as usize, 84));
    backend.compute(&graph).unwrap();
    [
        ours_s.bytes(),
        ours.bytes(),
        ours_q.bytes(),
        theirs_s.bytes(),
        theirs.bytes(),
        theirs_q.bytes(),
    ]
}

/// The combine-and-norm's own Q8_1 blocks are the quantize op's of its xn; its streams and xn
/// stay [`combine_rms`]'s.
#[test]
fn combine_rms_q8_writes_the_quantize_ops_blocks_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 1), (256, 3)] {
        let [s, xn, q, s2, xn2, q2] = combine_q8_case(&mut cpu, e, n);
        assert_eq!(s, s2, "{e}x{n}: streams");
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// The same on a GPU, bit for bit, at Qwen4-35B-A3B's width and 1-8 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_combine_rms_q8_writes_the_quantize_ops_blocks() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 1), (2048, 3), (2048, 8), (256, 3)] {
        let [s, xn, q, s2, xn2, q2] = combine_q8_case(&mut gpu, e, n);
        assert_eq!(s, s2, "{e}x{n}: streams");
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}
