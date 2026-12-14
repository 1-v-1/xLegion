//! The op's shape checks, its plan and ggml's per-expert choices (the GPU bits against ggml's
//! `mul_mat_id`: `legion mmid-group-bench` on the GPU box).

use super::*;

#[test]
fn fits_shape_takes_the_prompt_steps() {
    let ctx = Context::new(64, 0);
    let gate = ctx.new_tensor(types::Q4_K, &[2048, 512, 256]);
    let down = ctx.new_tensor(types::Q6_K, &[512, 2048, 256]);
    let q8 = ctx.new_tensor(types::Q8_0, &[2048, 512, 256]);
    let x = |k, n_x, n| ctx.new_tensor(types::F32, &[k, n_x, n]);
    let ids = |n| ctx.new_tensor(types::I32, &[8, n]);
    for n in [64, 300, 512, 1024] {
        assert!(fits_shape(gate, x(2048, 1, n), ids(n)), "gate at {n}");
        assert!(fits_shape(down, x(512, 8, n), ids(n)), "down at {n}");
    }
    // ggml's MMQ / MMVQ steps (no host loop), another type, a column count that is neither 1
    // nor n_used, a step past the bound.
    assert!(!fits_shape(gate, x(2048, 1, 63), ids(63)));
    assert!(!fits_shape(q8, x(2048, 1, 128), ids(128)));
    assert!(!fits_shape(down, x(512, 3, 128), ids(128)));
    assert!(!fits_shape(gate, x(2048, 1, 1025), ids(1025)));
    // Off by default.
    assert!(!usable(gate, x(2048, 1, 128), ids(128)));
}

/// The node has `mul_mat_id`'s shape and sources and nothing else (#814).
#[test]
fn node_has_mul_mat_ids_sources_only() {
    let ctx = Context::new(64, 0);
    let down = ctx.new_tensor(types::Q5_K, &[512, 2048, 256]);
    let x = ctx.new_tensor(types::F32, &[512, 8, 128]);
    let ids = ctx.new_tensor(types::I32, &[8, 128]);
    let want = ctx.mul_mat_id(down, x, ids);
    let out = mul_mat_id(&ctx, down, x, ids);
    assert_eq!(out.ne(), want.ne());
    assert_eq!(out.ty(), want.ty());
    // SAFETY: live nodes of `ctx`.
    let (o, m) = unsafe { (&*out.raw(), &*want.raw()) };
    assert_eq!(o.src[..3], m.src[..3]);
    assert!(o.src[3..].iter().all(|s| s.is_null()), "no other source");
}

/// ggml-cuda's choice per expert on a V100: MMVQ up to the type's bound (4 warps for 2-4
/// columns, else 2: mmvq.cu's TURING table), MMQ below 64, cuBLAS from 64.
#[test]
fn kind_follows_ggml_on_a_v100() {
    assert_eq!(kind(types::Q4_K, 1), Kind::Mmvq { warps: 2 });
    assert_eq!(kind(types::Q6_K, 1), Kind::Mmvq { warps: 2 });
    assert_eq!(kind(types::Q4_K, 2), Kind::Mmvq { warps: 4 });
    assert_eq!(kind(types::Q4_K, 4), Kind::Mmvq { warps: 4 });
    assert_eq!(kind(types::Q4_K, 5), Kind::Mmvq { warps: 2 });
    assert_eq!(kind(types::Q4_K, 6), Kind::Mmq);
    assert_eq!(kind(types::Q5_K, 6), Kind::Mmvq { warps: 2 });
    assert_eq!(kind(types::Q5_K, 7), Kind::Mmq);
    assert_eq!(kind(types::Q6_K, 7), Kind::Mmvq { warps: 2 });
    assert_eq!(kind(types::Q6_K, 8), Kind::Mmq);
    assert_eq!(kind(types::Q6_K, 63), Kind::Mmq);
    assert_eq!(kind(types::Q6_K, 64), Kind::Cublas);
}

/// One expert's few tiles spread over every SM (a V100's 80), unless they fill the waves.
#[test]
fn stream_k_grid_is_ggmls() {
    assert_eq!(stream_k_grid(512, 80), 80);
    assert_eq!(stream_k_grid(2048, 80), 80);
    assert_eq!(stream_k_grid(128 * 80, 80), 80);
    assert_eq!(stream_k_grid(128 * 160, 80), 160);
    assert_eq!(stream_k_grid(128 * 75, 80), 75);
}

/// Pairs grouped by kind, then expert id, in token order within an expert.
#[test]
fn plan_groups_pairs_by_kind_and_expert() {
    let (n_used, n_tok) = (2, 70);
    // Token t: experts 0 (every token: cuBLAS) and 1 + t % 10 (7 pairs each: Q4_K's MMQ).
    let mut ids = Vec::new();
    for t in 0..n_tok {
        ids.extend([0, 1 + (t % 10) as i32]);
    }
    // Token 0 also picks expert 11 once (MMVQ, 2 warps) instead.
    ids[1] = 11;
    let p = plan(types::Q4_K, &ids, n_used, n_used, n_tok, 16).expect("ids in range");
    assert_eq!(p.mv2, vec![[11, 0, 1]]);
    assert!(p.mv4.is_empty());
    assert_eq!(p.mmq.len(), 10);
    assert_eq!(p.mmq[0], [1, 1, 6], "expert 1 lost token 0's pair");
    assert_eq!(p.mmq[1], [2, 7, 7]);
    assert_eq!(p.big, vec![[0, 70, 70]]);
    assert_eq!(p.big0, 70);
    assert_eq!(p.pairs.len(), 140);
    assert_eq!(p.pairs[0], 1);
    assert_eq!(&p.pairs[1..3], &[21, 41], "expert 1: tokens 10, 20, ...");
    let big: Vec<i32> = (0..70).map(|t| 2 * t).collect();
    assert_eq!(&p.pairs[70..], &big[..]);
    assert!(
        plan(types::Q4_K, &[0, 16], 2, 2, 1, 16).is_none(),
        "id out of range"
    );
}

/// The CPU reference against a plain dot product of the dequantized rows.
#[test]
fn cpu_reference_matches_a_plain_dot() {
    use crate::ggml::{Backend, ComputeAllocator, quantize};
    let (k, rows, n_expert, n_used, n) = (256usize, 128usize, 4usize, 2usize, 64usize);
    let w: Vec<f32> = (0..k * rows * n_expert)
        .map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5)
        .collect();
    let q = quantize(types::Q5_K, &w, k);
    let x: Vec<f32> = (0..k * n)
        .map(|i| ((i * 104_729) % 997) as f32 / 997.0 - 0.5)
        .collect();
    let ids: Vec<i32> = (0..n)
        .flat_map(|t| [(t % 4) as i32, ((t + 1) % 4) as i32])
        .collect();
    let mut cpu = Backend::cpu().expect("cpu backend");
    let ctx = Context::new(8, 16);
    let wt = ctx.new_tensor(types::Q5_K, &[k as i64, rows as i64, n_expert as i64]);
    let xt = ctx.new_tensor(types::F32, &[k as i64, 1, n as i64]);
    let it = ctx.new_tensor(types::I32, &[n_used as i64, n as i64]);
    ctx.alloc_tensors(cpu.buffer_type()).expect("alloc");
    wt.set_bytes(&q);
    xt.set_f32(&x);
    it.set_i32(&ids);
    let out = mul_mat_id(&ctx, wt, xt, it);
    let mut g = ctx.new_graph(16);
    g.expand(out);
    ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
        .expect("graph");
    cpu.compute(&g).expect("compute");
    let got = out.to_f32();
    let row_bytes = crate::ggml::row_size(types::Q5_K, k);
    for t in [0, 17, 63] {
        for j in 0..n_used {
            let e = ids[t * n_used + j] as usize;
            for r in [0, 77] {
                let wr = crate::ggml::dequantize(
                    types::Q5_K,
                    &q[(e * rows + r) * row_bytes..][..row_bytes],
                    k,
                );
                let want: f32 = wr
                    .iter()
                    .zip(&x[t * k..(t + 1) * k])
                    .map(|(a, b)| a * b)
                    .sum();
                assert_eq!(got[(t * n_used + j) * rows + r], want);
            }
        }
    }
}
