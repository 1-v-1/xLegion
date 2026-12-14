//! `legion nvfp4-a4-bench --experts k:m:n_expert:n_used` (#1375): a MoE layer's routed experts
//! at prompt steps on one GPU, the W4A4 grouped ops (the activation quantization, the fused
//! gate/up/SwiGLU GEMM, the down GEMM, the weighted down GEMM) in token tiles and probes, next
//! to the W4A16 ops, µs per layer. Random routings: each token picks `n_used` distinct experts.

use super::{Nvfp4A4BenchArgs, Rng, weights};
use legion::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};
use legion::model::{nvfp4_a4 as a4, nvfp4_mm as a16};

#[derive(Clone, Copy, PartialEq)]
enum Op {
    QuantX,
    QuantA,
    A16Glu,
    A16Down,
    Glu,
    Down,
    DownWeighted,
    DownBf16,
    /// Whole layers: gate/up then down, as `legion serve` builds them.
    ChainA16,
    ChainA16Bf16,
    ChainA4,
    ChainA4Bf16,
    /// ChainA4Bf16 with the SwiGLU's rows quantized for the down GEMM by the SwiGLU's node.
    ChainA4Q,
}

struct Arm {
    op: Op,
    /// The forced token tile (0: the default pick).
    tile: i32,
    /// The grouped GEMM's probe (variant bits 12-14; 0 none).
    probe: i32,
}

impl Arm {
    fn name(&self) -> String {
        let op = match self.op {
            Op::QuantX => "quant x",
            Op::QuantA => "quant act",
            Op::A16Glu => "w4a16 glu",
            Op::A16Down => "w4a16 down",
            Op::Glu => "a4 glu",
            Op::Down => "a4 down",
            Op::DownWeighted => "a4 down-w",
            Op::DownBf16 => "a4 down-b16",
            Op::ChainA16 => "w4a16 layer",
            Op::ChainA16Bf16 => "w4a16 layer b16",
            Op::ChainA4 => "a4 layer",
            Op::ChainA4Bf16 => "a4 layer b16",
            Op::ChainA4Q => "a4 layer b16q",
        };
        let mut s = op.to_string();
        if self.tile != 0 {
            s += &format!(" t{:x}", self.tile);
        }
        if self.probe != 0 {
            s += &format!(" p{}", self.probe);
        }
        s
    }
}

fn parse(s: &str) -> anyhow::Result<[usize; 4]> {
    let v: Vec<usize> = s
        .split(':')
        .map(|p| p.trim().parse::<usize>())
        .collect::<Result<_, _>>()?;
    anyhow::ensure!(
        v.len() == 4 && v[0] % 256 == 0 && v[1] % 256 == 0 && v[3] <= v[2] && v[3] > 0,
        "--experts takes k:m:n_expert:n_used (k and m multiples of 256), not {s}"
    );
    Ok([v[0], v[1], v[2], v[3]])
}

/// `n_tok` tokens' expert ids, `n_used` distinct experts each.
fn routing(n_used: usize, n_tok: usize, n_expert: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut ids = Vec::with_capacity(n_used * n_tok);
    for _ in 0..n_tok {
        let mut picked: Vec<i32> = Vec::with_capacity(n_used);
        while picked.len() < n_used {
            let e = (rng.next() % n_expert as u64) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids.extend(picked);
    }
    ids
}

fn time(gpu: &mut Backend, graph: &Graph<'_>, reps: usize) -> anyhow::Result<f64> {
    let t = std::time::Instant::now();
    for _ in 0..reps {
        gpu.compute(graph)?;
    }
    Ok(t.elapsed().as_secs_f64() / reps as f64)
}

pub fn run(spec: &str, args: &Nvfp4A4BenchArgs) -> anyhow::Result<()> {
    let [k, m, n_expert, n_used] = parse(spec)?;
    let layers = args.layers;
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let wctx = Context::new(3 * layers + 1, 0);
    let new =
        |a: usize, b: usize| wctx.new_tensor(types::NVFP4, &[a as i64, b as i64, n_expert as i64]);
    let gs: Vec<_> = (0..layers).map(|_| new(k, m)).collect();
    let us: Vec<_> = (0..layers).map(|_| new(k, m)).collect();
    let ds: Vec<_> = (0..layers).map(|_| new(m, k)).collect();
    let st = wctx.new_tensor(types::F32, &[n_expert as i64]);
    wctx.alloc_tensors(gpu.buffer_type())?;
    let wq = weights(k, m * n_expert, 5);
    let wd = weights(m, k * n_expert, 6);
    // The same bytes in every layer: at other addresses they stream past the L2 all the same.
    for w in gs.iter().chain(&us) {
        w.set_bytes(&wq);
    }
    for w in &ds {
        w.set_bytes(&wd);
    }
    st.set_f32(&vec![0.01; n_expert]);

    let mut arms = vec![
        Arm {
            op: Op::QuantX,
            tile: 0,
            probe: 0,
        },
        Arm {
            op: Op::QuantA,
            tile: 0,
            probe: 0,
        },
        Arm {
            op: Op::A16Glu,
            tile: 0,
            probe: 0,
        },
        Arm {
            op: Op::A16Down,
            tile: 0,
            probe: 0,
        },
    ];
    for op in [
        Op::Glu,
        Op::Down,
        Op::DownBf16,
        Op::ChainA4Bf16,
        Op::ChainA4Q,
    ] {
        for &t in &args.tiles {
            arms.push(Arm {
                op,
                tile: t,
                probe: 0,
            });
        }
        if matches!(op, Op::DownBf16 | Op::ChainA4Bf16 | Op::ChainA4Q) {
            continue;
        }
        for &p in &args.probes {
            arms.push(Arm {
                op,
                tile: 0,
                probe: p,
            });
        }
    }
    for op in [
        Op::DownWeighted,
        Op::ChainA16,
        Op::ChainA16Bf16,
        Op::ChainA4,
    ] {
        arms.push(Arm {
            op,
            tile: 0,
            probe: 0,
        });
    }

    println!(
        "experts k {k} m {m} n_expert {n_expert} n_used {n_used}, {layers} layers, best of {} x {} reps",
        args.rounds, args.reps
    );
    println!(
        "{:>6} {:<20} {:>9} {:>8} {:>10}",
        "tokens", "op", "us/layer", "TFLOPS", "bits"
    );
    for &n_tok in &args.tokens {
        let ids = routing(n_used, n_tok, n_expert, 11 + n_tok as u64);
        let mut rng = Rng(0x1234_5678 + n_tok as u64);
        let xs: Vec<f32> = (0..k * n_tok).map(|_| rng.unit()).collect();
        let acts: Vec<f32> = (0..m * n_used * n_tok).map(|_| rng.unit()).collect();
        let route_w: Vec<f32> = (0..n_used * n_tok)
            .map(|_| (rng.unit().abs() + 0.1) / n_used as f32)
            .collect();
        let bf16: Vec<u8> = acts
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        // The tile-0 arms' outputs of the bit-checked ops (Glu, Down, DownBf16, ChainA4Bf16).
        let mut reference: [Vec<u8>; 4] = Default::default();
        let mut best = vec![f64::INFINITY; arms.len()];
        let mut bits = vec![String::new(); arms.len()];
        for round in 0..args.rounds {
            for (ai, arm) in arms.iter().enumerate() {
                a4::force_tokens_tile((arm.tile != 0).then_some(arm.tile));
                a4::force_dense_variant(arm.probe << 12);
                let ctx = Context::new(16 * layers + 16, 16 * layers + 16);
                let x = ctx
                    .new_tensor(types::F32, &[k as i64, 1, n_tok as i64])
                    .as_input();
                let a = ctx
                    .new_tensor(types::F32, &[m as i64, n_used as i64, n_tok as i64])
                    .as_input();
                let ab = ctx
                    .new_tensor(types::BF16, &[m as i64, n_used as i64, n_tok as i64])
                    .as_input();
                let id = ctx
                    .new_tensor(types::I32, &[n_used as i64, n_tok as i64])
                    .as_input();
                let rw = ctx
                    .new_tensor(types::F32, &[1, n_used as i64, n_tok as i64])
                    .as_input();
                let mut graph = ctx.new_graph(16 * layers + 16);
                let s = Some(st);
                let mut outs: Vec<Tensor<'_>> = Vec::new();
                for l in 0..layers {
                    let out = match arm.op {
                        Op::QuantX => {
                            a4::quantize_op(&ctx, ctx.reshape_2d(x, k as i64, n_tok as i64))
                        }
                        Op::QuantA => a4::quantize_op(
                            &ctx,
                            ctx.reshape_2d(a, m as i64, (n_used * n_tok) as i64),
                        ),
                        Op::A16Glu => a16::swiglu_id(&ctx, gs[l], us[l], x, id, s, s),
                        Op::A16Down => a16::mul_mat_id(&ctx, ds[l], ab, id, s),
                        Op::Glu => a4::swiglu_id(&ctx, gs[l], us[l], x, id, s, s),
                        Op::Down => a4::mul_mat_id(&ctx, ds[l], a, id, s),
                        Op::DownWeighted => a4::mul_mat_id_weighted(&ctx, ds[l], a, id, s, rw),
                        Op::DownBf16 => a4::mul_mat_id_act(&ctx, ds[l], a, id, s, a16::Act::Bf16),
                        Op::ChainA16 | Op::ChainA16Bf16 => {
                            let act = a16::swiglu_id(&ctx, gs[l], us[l], x, id, s, s);
                            if arm.op == Op::ChainA16 {
                                a16::mul_mat_id(&ctx, ds[l], act, id, s)
                            } else {
                                a16::mul_mat_id_act(&ctx, ds[l], act, id, s, a16::Act::Bf16)
                            }
                        }
                        Op::ChainA4 | Op::ChainA4Bf16 => {
                            let b16 = arm.op == Op::ChainA4Bf16;
                            let act = a4::swiglu_id_out(&ctx, gs[l], us[l], x, id, s, s, b16);
                            if b16 {
                                a4::mul_mat_id_act(&ctx, ds[l], act, id, s, a16::Act::Bf16)
                            } else {
                                a4::mul_mat_id(&ctx, ds[l], act, id, s)
                            }
                        }
                        Op::ChainA4Q => {
                            let act = a4::swiglu_id_quantized(&ctx, gs[l], us[l], x, id, s, s);
                            a4::mul_mat_id_quantized(&ctx, ds[l], act, id, s, a16::Act::Bf16)
                        }
                    }
                    .as_output();
                    graph.expand(out);
                    outs.push(out);
                }
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))?;
                // Only the inputs the arm's ops read have memory.
                match arm.op {
                    Op::QuantX
                    | Op::A16Glu
                    | Op::Glu
                    | Op::ChainA16
                    | Op::ChainA16Bf16
                    | Op::ChainA4
                    | Op::ChainA4Bf16
                    | Op::ChainA4Q => x.set_f32(&xs),
                    Op::A16Down => ab.set_bytes(&bf16),
                    _ => a.set_f32(&acts),
                }
                if !matches!(arm.op, Op::QuantX | Op::QuantA) {
                    id.set_i32(&ids);
                }
                if arm.op == Op::DownWeighted {
                    rw.set_f32(&route_w);
                }
                // A warm-up run (and the bits, the first round).
                if gpu.compute(&graph).is_err() {
                    a4::force_tokens_tile(None);
                    a4::force_dense_variant(0);
                    gpu.compute(&graph).ok();
                    bits[ai] = "no kernel".into();
                    continue;
                }
                let checked = match arm.op {
                    Op::Glu => Some(0),
                    Op::Down => Some(1),
                    Op::DownBf16 => Some(2),
                    Op::ChainA4Bf16 | Op::ChainA4Q => Some(3),
                    _ => None,
                };
                if let (0, 0, Some(ri)) = (round, arm.probe, checked) {
                    let got: Vec<u8> = outs[0].bytes();
                    let r = &mut reference[ri];
                    if arm.tile == 0 && arm.op != Op::ChainA4Q {
                        *r = got;
                        bits[ai] = "ref".into();
                    } else {
                        let bad = got
                            .chunks(4)
                            .zip(r.chunks(4))
                            .filter(|(a, b)| a != b)
                            .count();
                        bits[ai] = if bad == 0 {
                            "same".into()
                        } else {
                            format!("{bad} DIFF")
                        };
                    }
                } else if round == 0 && arm.probe != 0 {
                    bits[ai] = "probe".into();
                }
                let secs = time(&mut gpu, &graph, args.reps)? / layers as f64;
                best[ai] = best[ai].min(secs);
            }
        }
        a4::force_tokens_tile(None);
        a4::force_dense_variant(0);
        for (ai, arm) in arms.iter().enumerate() {
            let flops = 2.0
                * (n_used * n_tok) as f64
                * (k * m) as f64
                * match arm.op {
                    Op::A16Glu | Op::Glu => 2.0,
                    Op::ChainA16
                    | Op::ChainA16Bf16
                    | Op::ChainA4
                    | Op::ChainA4Bf16
                    | Op::ChainA4Q => 3.0,
                    Op::QuantX | Op::QuantA => 0.0,
                    _ => 1.0,
                };
            if !best[ai].is_finite() {
                println!("{n_tok:>6} {:<20} {:>9}", arm.name(), bits[ai]);
                continue;
            }
            println!(
                "{n_tok:>6} {:<20} {:>9.1} {:>8.1} {:>10}",
                arm.name(),
                best[ai] * 1e6,
                flops / best[ai] / 1e12,
                bits[ai]
            );
        }
    }
    Ok(())
}
