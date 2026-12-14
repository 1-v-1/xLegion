//! The op in isolation (#1369): Qwen4-35B-A3B's expert matmuls (gate/up Q4_K and Q5_K, down
//! Q5_K and Q6_K; 256 experts, 8 a token) at 64-512-token steps on one GPU, ggml's `mul_mat_id`
//! (its per-expert host loop) against [`super::mul_mat_id`]. Checks that every output has
//! ggml's bits and times both. Routing is skewed (a few hot experts), so a step has experts of
//! every kind: MMVQ (few pairs), MMQ (up to 63) and cuBLAS (64+). Used by the hidden
//! `legion mmid-group-bench` subcommand (a build tree's binary on the GPU box).

use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, quantize, types};

/// One op shape.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub name: &'static str,
    pub ty: u32,
    pub k: usize,
    pub rows: usize,
    /// One activation column per token (gate, up); else one per pair (down).
    pub shared_x: bool,
}

pub const CASES: [Case; 4] = [
    Case {
        name: "gate/up Q4_K",
        ty: types::Q4_K,
        k: 2048,
        rows: 512,
        shared_x: true,
    },
    Case {
        name: "gate/up Q5_K",
        ty: types::Q5_K,
        k: 2048,
        rows: 512,
        shared_x: true,
    },
    Case {
        name: "down Q5_K",
        ty: types::Q5_K,
        k: 512,
        rows: 2048,
        shared_x: false,
    },
    Case {
        name: "down Q6_K",
        ty: types::Q6_K,
        k: 512,
        rows: 2048,
        shared_x: false,
    },
];

/// What [`run`] measures.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_expert: usize,
    pub n_used: usize,
    /// Distinct experts quantized (the stack repeats them).
    pub distinct: usize,
    pub toks: Vec<usize>,
    /// Id sets per round.
    pub sets: usize,
    pub rounds: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            n_expert: 256,
            n_used: 8,
            distinct: 32,
            toks: vec![64, 128, 300, 512],
            sets: 4,
            rounds: 3,
        }
    }
}

/// One case at one step size.
#[derive(Clone, Debug)]
pub struct Row {
    pub case: &'static str,
    pub n_tok: usize,
    /// Best mean time per op over the rounds: ggml's, the op's (seconds).
    pub secs: [f64; 2],
    /// Output values whose bits differ from ggml's, over every set ...
    pub differ: usize,
    /// ... of the experts of each kind (MMVQ, MMQ, cuBLAS).
    pub differ_kind: [usize; 3],
    pub values: usize,
    /// Experts per op of each kind (MMVQ, MMQ, cuBLAS), summed over the sets.
    pub kinds: [usize; 3],
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn f32(&mut self) -> f32 {
        (self.unit() * 2.0 - 1.0) as f32
    }
}

/// Distinct ids per token, skewed towards low ids (a few experts get 64+ pairs at 300+ tokens).
pub fn ids(n_used: usize, n_tok: usize, n_expert: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(n_used * n_tok);
    for _ in 0..n_tok {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < n_used {
            let e = ((rng.unit().powf(2.5) * n_expert as f64) as usize).min(n_expert - 1) as i32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        out.extend(chosen);
    }
    out
}

/// Every case at every step size of `cfg` on `gpu`.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    #[cfg(feature = "cuda")]
    super::set_gpu(crate::residency::cuda::caps(0).map(|c| (c.cc_major, c.cc_minor)));
    super::set_mmid_group(true);
    let mut rows = Vec::new();
    for c in CASES {
        let mut rng = Rng(7);
        let w: Vec<f32> = (0..c.k * c.rows * cfg.distinct)
            .map(|_| rng.f32() * 0.05)
            .collect();
        let q = quantize(c.ty, &w, c.k);
        let stack: Vec<u8> = (0..cfg.n_expert.div_ceil(cfg.distinct))
            .flat_map(|_| q.iter().copied())
            .take(q.len() / cfg.distinct * cfg.n_expert)
            .collect();
        for &n_tok in &cfg.toks {
            rows.push(case(gpu, cfg, c, &stack, n_tok)?);
        }
    }
    Ok(rows)
}

struct Built<'a> {
    xt: Tensor<'a>,
    it: Tensor<'a>,
    out: Tensor<'a>,
}

fn case(
    gpu: &mut Backend,
    cfg: &Config,
    c: Case,
    stack: &[u8],
    n_tok: usize,
) -> Result<Row, String> {
    let (n_used, n_expert) = (cfg.n_used, cfg.n_expert);
    let weights = Context::new(1, 0);
    let w = weights.new_tensor(c.ty, &[c.k as i64, c.rows as i64, n_expert as i64]);
    weights
        .alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    w.set_bytes(stack);
    let n_x = if c.shared_x { 1 } else { n_used };
    let mut rng = Rng(11 + n_tok as u64);
    let x: Vec<f32> = (0..c.k * n_x * n_tok).map(|_| rng.f32()).collect();
    let ctxs = [Context::new(8, 16), Context::new(8, 16)];
    let mut built = Vec::new();
    let mut graphs = Vec::new();
    for (m, ctx) in ctxs.iter().enumerate() {
        let xt = ctx.new_tensor(types::F32, &[c.k as i64, n_x as i64, n_tok as i64]);
        let it = ctx.new_tensor(types::I32, &[n_used as i64, n_tok as i64]);
        ctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        xt.set_f32(&x);
        if m == 1 && !super::usable(w, xt, it) {
            return Err(format!(
                "{}: the op does not take {n_tok} tokens here",
                c.name
            ));
        }
        let out = if m == 0 {
            ctx.mul_mat_id(w, xt, it)
        } else {
            super::mul_mat_id(ctx, w, xt, it)
        };
        let mut graph = ctx.new_graph(16);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        built.push(Built { xt, it, out });
        graphs.push(graph);
    }
    let sets: Vec<Vec<i32>> = (0..cfg.sets as u64)
        .map(|i| ids(n_used, n_tok, n_expert, 100 + 16 * i + n_tok as u64))
        .collect();
    let mut kinds = [0; 3];
    // Per set, each pair's kind (0 MMVQ, 1 MMQ, 2 cuBLAS).
    let mut pair_kind: Vec<Vec<u8>> = Vec::new();
    for s in &sets {
        let p = super::plan(c.ty, s, n_used, n_used, n_tok, n_expert).ok_or("ids")?;
        kinds[0] += p.mv4.len() + p.mv2.len();
        kinds[1] += p.mmq.len();
        kinds[2] += p.big.len();
        let mut pk = vec![0u8; n_used * n_tok];
        for (kd, list) in [(0u8, &p.mv4), (0, &p.mv2), (1, &p.mmq), (2, &p.big)] {
            for &[_, first, cnt] in list.iter() {
                for &pair in &p.pairs[first as usize..(first + cnt) as usize] {
                    pk[pair as usize] = kd;
                }
            }
        }
        pair_kind.push(pk);
    }
    let mut differ_kind = [0; 3];
    let mut best = [f64::MAX; 2];
    let (mut differ, mut values) = (0, 0);
    for round in 0..=cfg.rounds {
        let mut total = [0.0; 2];
        for (si, set) in sets.iter().enumerate() {
            let mut got: [Vec<f32>; 2] = Default::default();
            for m in 0..2 {
                let b = &built[m];
                b.xt.set_f32(&x);
                b.it.set_i32(set);
                let t = std::time::Instant::now();
                gpu.compute(&graphs[m]).map_err(|e| e.to_string())?;
                total[m] += t.elapsed().as_secs_f64();
                if round == 0 {
                    got[m] = b.out.to_f32();
                }
            }
            if round == 0 {
                values += got[0].len();
                for (i, (a, b)) in got[0].iter().zip(&got[1]).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        differ += 1;
                        differ_kind[pair_kind[si][i / c.rows] as usize] += 1;
                    }
                }
            }
        }
        if round > 0 {
            for m in 0..2 {
                best[m] = best[m].min(total[m] / sets.len() as f64);
            }
        }
    }
    Ok(Row {
        case: c.name,
        n_tok,
        secs: best,
        differ,
        differ_kind,
        values,
        kinds,
    })
}
