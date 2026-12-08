//! The Kimi-K3 ops' CPU references on small inputs against direct formulas; with
//! `--features cuda` (ignored tests, a GPU) the CUDA kernels against the same formulas.

use std::cell::Cell;

use super::*;
use crate::cpu::gpu_exact::{f16_to_f32, f32_to_f16};
use crate::ggml::{Backend, ComputeAllocator};

thread_local! {
    /// Whether [`run`] runs its graph on the GPU (the `cuda_*` tests).
    static ON_GPU: Cell<bool> = const { Cell::new(false) };
}

fn backend() -> Backend {
    #[cfg(feature = "cuda")]
    if ON_GPU.get() {
        use crate::ggml::{DeviceKind, device_by_kind};
        return device_by_kind(DeviceKind::Gpu)
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap();
    }
    let mut b = Backend::cpu().unwrap();
    b.set_threads(3);
    b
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

enum Data {
    F32(Vec<f32>),
    F16(Vec<f32>),
    I32(Vec<i32>),
}

/// Builds `f` over input tensors of the given shapes and values, runs it and returns its
/// output.
fn run(
    inputs: &[(&[i64], Data)],
    f: impl for<'a> Fn(&'a Context, &[Tensor<'a>]) -> Tensor<'a>,
) -> Vec<f32> {
    let mut backend = backend();
    let ctx = Context::new(32, 16);
    let ts: Vec<Tensor<'_>> = inputs
        .iter()
        .map(|(ne, d)| {
            let ty = match d {
                Data::F32(_) => types::F32,
                Data::F16(_) => types::F16,
                Data::I32(_) => types::I32,
            };
            ctx.new_tensor(ty, ne).as_input()
        })
        .collect();
    let out = f(&ctx, &ts).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    for &t in &ts {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    for (t, (_, d)) in ts.iter().zip(inputs) {
        match d {
            Data::F32(v) => t.set_f32(v),
            Data::I32(v) => t.set_i32(v),
            Data::F16(v) => {
                let b: Vec<u8> = v
                    .iter()
                    .flat_map(|x| f32_to_f16(*x).to_ne_bytes())
                    .collect();
                t.set_bytes(&b);
            }
        }
    }
    backend.compute(&graph).unwrap();
    out.to_f32()
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    let tol = if ON_GPU.get() { tol.max(2e-5) } else { tol };
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{i}: {x} vs {y}");
    }
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn situ_case() {
    let n = 300;
    let g: Vec<f32> = noise(n, 1).iter().map(|v| v * 40.0).collect();
    let u: Vec<f32> = noise(n, 2).iter().map(|v| v * 60.0).collect();
    let got = run(
        &[
            (&[20, 15], Data::F32(g.clone())),
            (&[20, 15], Data::F32(u.clone())),
        ],
        |ctx, t| situ(ctx, t[0], t[1], 4.0, 25.0),
    );
    let want: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&g, &u)| 4.0 * (g / 4.0).tanh() * sig(g) * 25.0 * (u / 25.0).tanh())
        .collect();
    close(&got, &want, 1e-6);
}

/// `_apply_attn_res` written out: values `[blocks.., prefix]`, rms-normed keys, scores against
/// `w`, softmax, weighted sum.
fn mix_want(w: &[f32], vals: &[&[f32]], e: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; e * n];
    for t in 0..n {
        let scores: Vec<f32> = vals
            .iter()
            .map(|v| {
                let x = &v[t * e..][..e];
                let ms = x.iter().map(|a| a * a).sum::<f32>() / e as f32;
                x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() / (ms + eps).sqrt()
            })
            .collect();
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|s| (s - m).exp()).sum();
        for (v, s) in vals.iter().zip(&scores) {
            let p = (s - m).exp() / sum;
            for i in 0..e {
                out[t * e + i] += p * v[t * e + i];
            }
        }
    }
    out
}

fn res_case() {
    let (e, n, eps) = (24usize, 5usize, 1e-5f32);
    let w = noise(e, 5);
    let (b0, b1, pre) = (noise(e * n, 6), noise(e * n, 7), noise(e * n, 8));
    let (ei, ni) = (e as i64, n as i64);
    // No blocks yet: the prefix alone (softmax of one value).
    let got = run(
        &[
            (&[ei], Data::F32(w.clone())),
            (&[ei, ni], Data::F32(pre.clone())),
        ],
        |ctx, t| res_mix(ctx, t[0], t[1], None, eps),
    );
    close(&got, &pre, 1e-6);
    // Two pushed blocks and the prefix.
    let got = run(
        &[
            (&[ei], Data::F32(w.clone())),
            (&[ei, ni], Data::F32(b0.clone())),
            (&[ei, ni], Data::F32(b1.clone())),
            (&[ei, ni], Data::F32(pre.clone())),
        ],
        |ctx, t| {
            let s = res_push(ctx, None, t[1]);
            let s = res_push(ctx, Some(s), t[2]);
            res_mix(ctx, t[0], t[3], Some(s), eps)
        },
    );
    close(&got, &mix_want(&w, &[&b0, &b1, &pre], e, n, eps), 1e-5);
    // The stack itself: blocks in push order.
    let got = run(
        &[
            (&[ei, ni], Data::F32(b0.clone())),
            (&[ei, ni], Data::F32(b1.clone())),
        ],
        |ctx, t| {
            let s = res_push(ctx, None, t[0]);
            res_push(ctx, Some(s), t[1])
        },
    );
    close(&got, &[b0, b1].concat(), 0.0);
}

fn attn_case() {
    // Two sequences of 3 tokens each at positions 66..69 (crossing a block of 64), keys of
    // width 12, values the first 8; each sequence's blocks in its own order.
    let (d, dv, h, n_tok, n_seq) = (12usize, 8usize, 2usize, 3usize, 2usize);
    let block = crate::model::core::KV_BLOCK;
    let width = 2usize;
    let tables: Vec<i32> = vec![3, 1, 0, 2];
    let cells = 4 * block;
    let cache: Vec<f32> = noise(d * cells, 9)
        .iter()
        .map(|&x| f16_to_f32(f32_to_f16(x)))
        .collect();
    let n = n_tok * n_seq;
    let q = noise(d * h * n, 10);
    let pos: Vec<i32> = (0..n).map(|t| 66 + (t % n_tok) as i32).collect();
    let scale = 0.3f32;
    let got = run(
        &[
            (&[d as i64, h as i64, n as i64], Data::F32(q.clone())),
            (&[d as i64, cells as i64], Data::F16(cache.clone())),
            (&[width as i64, n_seq as i64], Data::I32(tables.clone())),
            (&[n as i64], Data::I32(pos.clone())),
        ],
        |ctx, t| {
            attn(
                ctx,
                t[0],
                t[1],
                t[2],
                t[3],
                n_tok as i64,
                dv as i64,
                scale,
                block as i64,
                &[],
            )
        },
    );
    let mut want = vec![0f32; dv * h * n];
    for t in 0..n {
        let s = t / n_tok;
        for hd in 0..h {
            let qr = &q[(t * h + hd) * d..][..d];
            let rows: Vec<&[f32]> = (0..=pos[t] as usize)
                .map(|j| {
                    let c = tables[s * width + j / block] as usize * block + j % block;
                    &cache[c * d..][..d]
                })
                .collect();
            let sc: Vec<f32> = rows
                .iter()
                .map(|r| qr.iter().zip(*r).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = sc.iter().map(|x| (x - m).exp()).sum();
            for (r, x) in rows.iter().zip(&sc) {
                let p = (x - m).exp() / sum;
                for i in 0..dv {
                    want[(t * h + hd) * dv + i] += p * r[i];
                }
            }
        }
    }
    close(&got, &want, 1e-5);
}

/// Table entries outside the cache (negative or too large) and positions past the table's
/// width are skipped, never read. One token a sequence: token 0 (row `[0, 99]`, at 70) and
/// token 2 (the same row, at 200) see cells 0..64 only, token 1 (row `[-1, -1]`) nothing.
fn attn_bounds_case() {
    let (d, dv) = (8usize, 4usize);
    let block = crate::model::core::KV_BLOCK;
    let cells = 2 * block;
    let cache: Vec<f32> = noise(d * cells, 11)
        .iter()
        .map(|&x| f16_to_f32(f32_to_f16(x)))
        .collect();
    let tables: Vec<i32> = vec![0, 99, -1, -1, 0, 99];
    let pos: Vec<i32> = vec![70, 70, 200];
    let n = pos.len();
    let q = noise(d * n, 12);
    let scale = 0.5f32;
    let got = run(
        &[
            (&[d as i64, 1, n as i64], Data::F32(q.clone())),
            (&[d as i64, cells as i64], Data::F16(cache.clone())),
            (&[2, n as i64], Data::I32(tables)),
            (&[n as i64], Data::I32(pos)),
        ],
        |ctx, t| {
            attn(
                ctx,
                t[0],
                t[1],
                t[2],
                t[3],
                1,
                dv as i64,
                scale,
                block as i64,
                &[],
            )
        },
    );
    let mut want = vec![0f32; dv * n];
    for t in [0, 2] {
        let qr = &q[t * d..][..d];
        let sc: Vec<f32> = (0..block)
            .map(|c| {
                qr.iter()
                    .zip(&cache[c * d..][..d])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale
            })
            .collect();
        let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = sc.iter().map(|x| (x - m).exp()).sum();
        for (c, x) in sc.iter().enumerate() {
            for i in 0..dv {
                want[t * dv + i] += (x - m).exp() / sum * cache[c * d + i];
            }
        }
    }
    close(&got, &want, 1e-5);
}

#[test]
fn situ_matches_its_formula() {
    situ_case();
}

#[test]
fn res_mix_softmaxes_over_blocks_and_prefix() {
    res_case();
}

#[test]
fn attn_is_causal_over_the_block_table() {
    attn_case();
}

#[test]
fn attn_skips_cells_the_table_does_not_map() {
    attn_bounds_case();
}

/// The attention of one token at `pos` over a one-cell cache holding 2 (table `[0]`, `block`
/// cells a page, d = dv = 1, zero query).
fn attn_one_cell(pos: i32, block: i64) -> Vec<f32> {
    run(
        &[
            (&[1, 1, 1], Data::F32(vec![0.0])),
            (&[1, 1], Data::F16(vec![2.0])),
            (&[1, 1], Data::I32(vec![0])),
            (&[1], Data::I32(vec![pos])),
        ],
        |ctx, t| attn(ctx, t[0], t[1], t[2], t[3], 1, 1, 1.0, block, &[]),
    )
}

/// `i32::MAX` as a position still sees the cells its table maps; a negative one sees none.
#[test]
fn attn_bounds_extreme_positions() {
    assert_eq!(attn_one_cell(i32::MAX, 1), [2.0]);
    assert_eq!(attn_one_cell(-1, 1), [0.0]);
}

/// The block size goes to the op as an i32: a larger one is refused, not wrapped negative.
#[test]
#[should_panic(expected = "kimi_attn: block, n_tok")]
fn attn_refuses_a_block_past_i32() {
    attn_one_cell(1, i32::MAX as i64 + 1);
}

#[cfg(feature = "cuda")]
fn on_gpu(f: fn()) {
    ON_GPU.set(true);
    f();
    ON_GPU.set(false);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_ops_match_their_formulas() {
    on_gpu(situ_case);
    on_gpu(res_case);
    on_gpu(attn_case);
    on_gpu(attn_bounds_case);
}
