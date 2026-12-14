//! The prompt kernels timed at qwen4exp's shape (`legion qsa-bench`, #828), and the synthetic
//! data the tests share with it.

use super::*;
#[cfg(feature = "cuda")]
use crate::ggml::Backend;
use crate::model::core::Hparams;
#[cfg(feature = "cuda")]
use crate::model::core::{KvPool, KvType, KvTypes};

/// A one-layer attention model's hyperparameters (layer 0 an attention layer).
pub(crate) fn hparams(head_dim: i64, n_head: i64, n_head_kv: i64) -> Hparams {
    Hparams {
        n_layer: 1,
        n_embd: head_dim * n_head,
        n_head,
        n_head_kv,
        head_dim,
        n_rot: head_dim as i32,
        rope_sections: [0; 4],
        rope_freq_base: 1e4,
        n_ctx_train: 4096,
        rms_eps: 1e-6,
        moe: false,
        n_expert: 0,
        n_expert_used: 0,
        // Layer 0 is an attention layer.
        full_attention_interval: 1,
        ssm_d_conv: 4,
        ssm_d_state: 16,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 16,
        n_vocab: 16,
        arch: crate::model::core::ArchRef::new(crate::model::qwen35::Qwen35),
    }
}

/// Deterministic values in [-1, 1).
pub(crate) fn noise(n: usize, seed: u64) -> Vec<f32> {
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

/// Score rows as the indexer makes them: -inf outside each row's visible range, ties when
/// `levels` > 0 (values rounded to that many steps), and zeros.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn topk_scores(n: usize, rows: usize, levels: u32, seed: u64) -> Vec<f32> {
    let mut v = noise(n * rows, seed);
    for (r, row) in v.chunks_mut(n).enumerate() {
        let (first, end) = (r % 13, n - (3 * r) % (n / 2));
        for (j, x) in row.iter_mut().enumerate() {
            *x = if j < first || j >= end {
                f32::NEG_INFINITY
            } else if levels > 0 {
                (x.abs() * levels as f32).floor()
            } else if j % 17 == 0 {
                0.0
            } else {
                x.abs()
            };
        }
    }
    v
}

/// [`topk_scores`] without ties, the top of each row in one window of `n / 64` pools (a
/// different place each row): what a sample of the row sees least well (#1244).
#[cfg(feature = "cuda")]
pub(crate) fn topk_scores_cluster(n: usize, rows: usize, seed: u64) -> Vec<f32> {
    let mut v = topk_scores(n, rows, 0, seed);
    let w = (n / 64).max(1);
    for (r, row) in v.chunks_mut(n).enumerate() {
        let at = (r * 7919) % (n - w + 1);
        for x in &mut row[at..at + w] {
            *x += 1.0;
        }
    }
    v
}

/// The score rows of `legion qsa-bench --topk`.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
pub enum TopkData {
    /// [`topk_scores`] without ties.
    Plain,
    /// [`topk_scores`] rounded to this many levels.
    Ties(u32),
    /// [`topk_scores_cluster`].
    Cluster,
}

/// [`top_k`] of `k` over `rows` score rows of `n` pools (`data`) on `backend` (`legion
/// qsa-bench --topk`, #1240): the best time of a call over `reps` calls, and how many rows
/// differ from the CPU rule ([`top_k_row`], the order included).
#[cfg(feature = "cuda")]
pub fn topk_ms(
    backend: &mut Backend,
    n: usize,
    rows: usize,
    k: usize,
    data: TopkData,
    reps: usize,
) -> (f64, usize) {
    use crate::ggml::ComputeAllocator;
    let seed = 11 + n as u64;
    let scores = match data {
        TopkData::Plain => topk_scores(n, rows, 0, seed),
        TopkData::Ties(levels) => topk_scores(n, rows, levels, seed),
        TopkData::Cluster => topk_scores_cluster(n, rows, seed),
    };
    let ctx = Context::new(8, 8);
    let s = ctx
        .new_tensor(types::F32, &[n as i64, rows as i64])
        .as_input();
    let top = top_k(&ctx, s, k as i64).as_output();
    let mut graph = ctx.new_graph(8);
    graph.expand(top);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    s.set_f32(&scores);
    backend.compute(&graph).unwrap();
    let mut ms = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t0 = std::time::Instant::now();
        backend.compute(&graph).unwrap();
        ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    let got = top.to_i32();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads);
    let differ = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..rows)
            .step_by(per)
            .map(|r0| {
                let (scores, got) = (&scores, &got);
                sc.spawn(move || {
                    let mut want = vec![0i32; k];
                    (r0..(r0 + per).min(rows))
                        .filter(|&r| {
                            top_k_row(&scores[r * n..(r + 1) * n], &mut want);
                            want[..] != got[r * k..(r + 1) * k]
                        })
                        .count()
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum()
    });
    (ms, differ)
}

/// A multiplier coprime to `blocks` (from 7919 up): block b of a benched sequence sits in cache
/// block (b * mult) % blocks, a permutation for every pool count.
#[cfg(feature = "cuda")]
fn block_mult(blocks: usize) -> usize {
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    (7919..).find(|&m| gcd(m, blocks) == 1).unwrap()
}

/// Where [`scores_dec_ms`] keeps the pool keys.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecLayout {
    /// The indexer cache (raw and pooled halves, each pool's key in its last member's row),
    /// 64-row blocks in a scrambled order (a used cache).
    Scrambled,
    /// The same with the blocks in order (a fresh cache).
    Seq,
    /// Probe: the pool keys contiguous (256-byte rows, pool j in row j).
    Compact,
}

/// One layout of [`scores_dec`] in [`scores_dec_ms`]: tokens a CTA takes (0: the launcher's
/// pick), best ms per call, entries whose bits differ from ggml's chain, from the CPU rule, and
/// from the first run.
#[cfg(feature = "cuda")]
pub struct ScoresDecRun {
    pub tpc: i32,
    pub ms: f64,
    pub differ_chain: usize,
    pub differ_cpu: usize,
    pub differ_first: usize,
}

/// [`scores_dec`] against ggml's chain on `backend` for a decode step of `ng` tokens over
/// `n_pool` listed pools (`legion qsa-bench --scores-dec`, #1245, #1251, #1257): F16 keys in
/// `layout`, token `t` seeing pools `t * 13 .. n_pool - t * 7` (every token another range, as an
/// MTP verify step's tokens or a batch's sequences). As in the model, `layers` caches of their
/// own (a buffer outside the graph's memory) are read one op each in one graph, so the keys come
/// from DRAM and not from L2; a call's time is the graph's divided by `layers`. The chain and
/// each of `tpcs` (tokens a CTA; the first should be 1) are run over `reps` graphs, in rounds
/// that put each of them in every position once (round r runs them rotated by r), so clock ramp
/// or heat favours none; each one's time is its best graph. Returns the chain's best ms per call
/// and the op's runs.
#[cfg(feature = "cuda")]
pub fn scores_dec_ms(
    backend: &mut Backend,
    n_pool: usize,
    ng: usize,
    reps: usize,
    layers: usize,
    layout: DecLayout,
    tpcs: &[i32],
) -> (f64, Vec<ScoresDecRun>) {
    use crate::ggml::ComputeAllocator;
    let (d, nh) = (128usize, 4usize);
    let layers = layers.max(1);
    let blocks = (4 * n_pool).div_ceil(64) + 1;
    // Cache rows and the pooled key's offset in a row (F16 elements).
    let (rows, row, off) = match layout {
        DecLayout::Compact => (n_pool, d, 0),
        _ => (blocks * 64, 2 * d, d),
    };
    let mult = block_mult(blocks);
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            match layout {
                // Block b of the sequence sits in cache block (b * mult) % blocks.
                DecLayout::Scrambled => (((p / 64) * mult) % blocks * 64 + p % 64) as i32,
                DecLayout::Seq => p as i32,
                DecLayout::Compact => j as i32,
            }
        })
        .collect();
    let cache = f16_bytes(&noise(row * rows, 21));
    let q = noise(d * nh * ng, 22);
    let w = vec![1.0 / (d as f32).sqrt(); nh * ng];
    let vis: Vec<i32> = (0..ng)
        .flat_map(|t| {
            [
                (t * 13).min(n_pool) as i32,
                n_pool.saturating_sub(t * 7) as i32,
            ]
        })
        .collect();
    let bias: Vec<f32> = (0..n_pool).map(|j| j as f32 * 1e-30).collect();
    // The inputs, in a buffer of their own.
    let ins = Context::new(2 * layers + 4, 0);
    let idx: Vec<_> = (0..layers)
        .map(|_| ins.new_tensor(types::F16, &[row as i64, rows as i64]))
        .collect();
    let ct: Vec<_> = (0..layers)
        .map(|_| ins.new_tensor(types::I32, &[n_pool as i64]))
        .collect();
    let qt = ins.new_tensor(types::F32, &[d as i64, nh as i64, ng as i64]);
    let wt = ins.new_tensor(types::F32, &[nh as i64, ng as i64]);
    let vt = ins.new_tensor(types::I32, &[2, ng as i64]);
    let bt = ins.new_tensor(types::F32, &[n_pool as i64]);
    ins.alloc_tensors(backend.buffer_type()).unwrap();
    for (i, c) in idx.iter().zip(&ct) {
        i.set_bytes(&cache);
        c.set_i32(&cells);
    }
    qt.set_f32(&q);
    wt.set_f32(&w);
    vt.set_i32(&vis);
    bt.set_f32(&bias);
    let run = |backend: &mut Backend, fused: bool, reps: usize| -> (f64, Vec<f32>) {
        let ctx = Context::new(16 * layers, 16 * layers);
        let outs: Vec<_> = idx
            .iter()
            .zip(&ct)
            .map(|(&ix, &c)| {
                let pooled = ctx.view_2d(ix, [d as i64, rows as i64], ix.nb()[1], off * 2);
                if fused {
                    scores_dec(&ctx, qt, pooled, c, wt, vt, bt)
                } else {
                    let keys = ctx.reshape_3d(ctx.get_rows(pooled, c), d as i64, 1, n_pool as i64);
                    let mask = pool_mask(&ctx, vt, n_pool as i64);
                    ctx.add(ctx.lightning_indexer(qt, keys, wt, mask), bt)
                }
                .as_output()
            })
            .collect();
        let mut graph = ctx.new_graph(16 * layers);
        for &o in &outs {
            graph.expand(o);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        backend.compute(&graph).unwrap();
        let got = outs[0].to_f32();
        // Every layer reads the same keys: the same scores.
        for o in &outs[1..] {
            assert!(
                o.to_f32()
                    .iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let mut ms = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            backend.compute(&graph).unwrap();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        (ms / layers as f64, got)
    };
    // None: ggml's chain; Some(tpc): the op with that layout. The bits compared below are each
    // one's first output.
    let ways: Vec<Option<i32>> = std::iter::once(None)
        .chain(tpcs.iter().map(|&t| Some(t)))
        .collect();
    let n = ways.len();
    let mut best = vec![f64::INFINITY; n];
    let mut outs: Vec<Option<Vec<f32>>> = vec![None; n];
    for r in 0..n {
        for k in 0..n {
            let v = (r + k) % n;
            if let Some(tpc) = ways[v] {
                set_scores_dec_tpc(tpc);
            }
            let (ms, got) = run(backend, ways[v].is_some(), reps.max(1).div_ceil(n));
            set_scores_dec_tpc(0);
            best[v] = best[v].min(ms);
            outs[v].get_or_insert(got);
        }
    }
    let mut outs = outs.into_iter().map(Option::unwrap);
    let (chain_ms, chain) = (best[0], outs.next().unwrap());
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    // The CPU rule from the same F16 keys.
    let mut keyf = vec![0f32; d];
    let mut cpu = vec![0f32; ng * n_pool];
    for t in 0..ng {
        let (first, end) = (vis[2 * t] as usize, vis[2 * t + 1] as usize);
        for j in 0..n_pool {
            let want = if j < first || j >= end {
                f32::NEG_INFINITY
            } else {
                let at = (cells[j] as usize * row + off) * 2;
                let h: Vec<u16> = (0..d)
                    .map(|i| u16::from_ne_bytes([cache[at + 2 * i], cache[at + 2 * i + 1]]))
                    .collect();
                // SAFETY: equal lengths.
                unsafe { ffi::ggml_fp16_to_fp32_row(h.as_ptr(), keyf.as_mut_ptr(), d as i64) };
                let s = score_dec_row(
                    &q[t * d * nh..(t + 1) * d * nh],
                    &keyf,
                    &w[t * nh..(t + 1) * nh],
                );
                (s + 0.0) + bias[j]
            };
            cpu[t * n_pool + j] = want;
        }
    }
    let mut out = Vec::new();
    let mut first: Option<Vec<f32>> = None;
    for ((&tpc, op), &ms) in tpcs.iter().zip(outs).zip(&best[1..]) {
        let differ_first = first.as_deref().map_or(0, |f| differ(f, &op));
        out.push(ScoresDecRun {
            tpc,
            ms,
            differ_chain: differ(&chain, &op),
            differ_cpu: differ(&cpu, &op),
            differ_first,
        });
        first.get_or_insert(op);
    }
    (chain_ms, out)
}

/// [`scores_prompt_ms`]'s result: ms per call of each way to a prompt chunk's indexer scores and
/// how their outputs compare.
#[cfg(feature = "cuda")]
pub struct ScoresPrompt {
    /// ggml's chain: get_rows (F32 copy of every listed key), pool mask, lightning indexer, add.
    pub chain_ms: f64,
    /// [`scores_exact`] on the F32 copy (before #1248).
    pub copy_ms: f64,
    /// [`scores_exact`] reading the F16 keys through the cells (#1248).
    pub in_place_ms: f64,
    /// [`scores_exact`] with [`set_scores_mma`] (#1238).
    pub mma_ms: f64,
    /// Entries where the F32-copy op differs from the chain, the in-place op from the F32-copy
    /// op, and the CPU op (in place) from the CUDA one (`None`: not checked, too big).
    pub copy_differ: usize,
    pub in_place_differ: usize,
    pub cpu_differ: Option<usize>,
    /// Whether the device ran the tensor-core kernel.
    pub mma_ran: bool,
    /// Tensor-core scores against the exact ones over the visible entries: the largest
    /// |difference| over the row's largest |score|, the mean of that, entries with other bits.
    pub mma_max_rel: f64,
    pub mma_mean_rel: f64,
    pub mma_differ: usize,
    /// Each row's top `n_top` (the CPU rule) from both: the share of picks in common, mean and
    /// smallest over the rows, and the rows with the same set.
    pub overlap_mean: f64,
    pub overlap_min: f64,
    pub rows_same: usize,
}

/// A prompt chunk's indexer scores (`legion qsa-bench --scores-prompt`, #1238 / #1248): `ng`
/// tokens over `n_pool` listed pools, F16 keys in an indexer-cache layout (as
/// [`scores_dec_ms`]), a causal chunk's visibility (every pool before the chunk, then one more
/// pool every 4 tokens). Times ggml's chain, [`scores_exact`] on an F32 copy, in place, and on
/// the tensor cores; checks the bits of the exact ones and measures the tensor-core shift (score
/// error and the top `n_top` picks of each row).
#[cfg(feature = "cuda")]
pub fn scores_prompt_ms(
    backend: &mut Backend,
    n_pool: usize,
    ng: usize,
    n_top: usize,
    reps: usize,
    cpu_check: bool,
) -> ScoresPrompt {
    use crate::ggml::ComputeAllocator;
    let (d, nh) = (128usize, 4usize);
    let blocks = (4 * n_pool).div_ceil(64) + 1;
    let rows = blocks * 64;
    let mult = block_mult(blocks);
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            (((p / 64) * mult) % blocks * 64 + p % 64) as i32
        })
        .collect();
    let cache = f16_bytes(&noise(2 * d * rows, 31));
    let q: Vec<f32> = noise(d * nh * ng, 32).iter().map(|x| 3.0 * x).collect();
    let w = vec![1.0 / (d as f32).sqrt(); nh * ng];
    let before = n_pool.saturating_sub(ng / 4);
    let vis: Vec<i32> = (0..ng)
        .flat_map(|t| [0, (before + t / 4 + 1).min(n_pool) as i32])
        .collect();
    let bias: Vec<f32> = (0..n_pool).map(|j| j as f32 * 1e-30).collect();
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Chain,
        Copy,
        InPlace,
        Mma,
    }
    let run = |backend: &mut Backend, way: Way| -> (f64, Vec<f32>) {
        let ctx = Context::new(16, 16);
        // Filled once, read by every timed run: outputs too, so no node is placed over them.
        let idx = ctx
            .new_tensor(types::F16, &[2 * d as i64, rows as i64])
            .as_input()
            .as_output();
        let pooled = ctx.view_2d(idx, [d as i64, rows as i64], idx.nb()[1], d * 2);
        let qt = ctx
            .new_tensor(types::F32, &[d as i64, nh as i64, ng as i64])
            .as_input()
            .as_output();
        let ct = ctx
            .new_tensor(types::I32, &[n_pool as i64])
            .as_input()
            .as_output();
        let wt = ctx
            .new_tensor(types::F32, &[nh as i64, ng as i64])
            .as_input()
            .as_output();
        let vt = ctx
            .new_tensor(types::I32, &[2, ng as i64])
            .as_input()
            .as_output();
        let bt = ctx
            .new_tensor(types::F32, &[n_pool as i64])
            .as_input()
            .as_output();
        let copy = || ctx.reshape_3d(ctx.get_rows(pooled, ct), d as i64, 1, n_pool as i64);
        set_scores_mma(way == Way::Mma);
        let out = match way {
            Way::Chain => {
                let mask = pool_mask(&ctx, vt, n_pool as i64);
                ctx.add(ctx.lightning_indexer(qt, copy(), wt, mask), bt)
            }
            Way::Copy => scores_exact(&ctx, qt, copy(), None, wt, vt, bt, true),
            Way::InPlace | Way::Mma => scores_exact(&ctx, qt, pooled, Some(ct), wt, vt, bt, true),
        }
        .as_output();
        set_scores_mma(false);
        let mut graph = ctx.new_graph(16);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        idx.set_bytes(&cache);
        qt.set_f32(&q);
        ct.set_i32(&cells);
        wt.set_f32(&w);
        vt.set_i32(&vis);
        bt.set_f32(&bias);
        backend.compute(&graph).unwrap();
        // The first call's output (see scores_dec_ms: the cache is only seen through a view).
        let got = out.to_f32();
        let mut ms = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            backend.compute(&graph).unwrap();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        (ms, got)
    };
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let (chain_ms, chain) = run(backend, Way::Chain);
    let (copy_ms, copy) = run(backend, Way::Copy);
    let (in_place_ms, in_place) = run(backend, Way::InPlace);
    let (mma_ms, mma) = run(backend, Way::Mma);
    let cpu_differ = cpu_check.then(|| {
        let mut cpu = Backend::cpu().unwrap();
        cpu.set_threads(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let (_, cpu_out) = run(&mut cpu, Way::InPlace);
        differ(&cpu_out, &in_place)
    });
    // The tensor-core shift, row by row.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = ng.div_ceil(threads);
    let k = n_top.min(n_pool);
    let stats: Vec<(f64, f64, usize, usize, f64, f64, usize)> = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..ng)
            .step_by(per)
            .map(|r0| {
                let (exact, mma) = (&in_place, &mma);
                sc.spawn(move || {
                    let (mut max_rel, mut sum_rel, mut n, mut bad) = (0f64, 0f64, 0usize, 0usize);
                    let (mut ov_sum, mut ov_min, mut same) = (0f64, 1f64, 0usize);
                    let (mut a, mut b) = (vec![0i32; k], vec![0i32; k]);
                    for r in r0..(r0 + per).min(ng) {
                        let (x, y) = (&exact[r * n_pool..][..n_pool], &mma[r * n_pool..][..n_pool]);
                        let top = x
                            .iter()
                            .filter(|v| v.is_finite())
                            .fold(0f64, |m, v| m.max(v.abs() as f64));
                        for (u, v) in x.iter().zip(y) {
                            bad += (u.to_bits() != v.to_bits()) as usize;
                            if u.is_finite() && top > 0.0 {
                                let e = (*u as f64 - *v as f64).abs() / top;
                                max_rel = max_rel.max(e);
                                sum_rel += e;
                                n += 1;
                            }
                        }
                        top_k_row(x, &mut a);
                        top_k_row(y, &mut b);
                        a.sort_unstable();
                        b.sort_unstable();
                        let common = a.iter().filter(|i| b.binary_search(i).is_ok()).count();
                        let ov = common as f64 / k as f64;
                        ov_sum += ov;
                        ov_min = ov_min.min(ov);
                        same += (common == k) as usize;
                    }
                    (max_rel, sum_rel, n, bad, ov_sum, ov_min, same)
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let n_rel: usize = stats.iter().map(|s| s.2).sum();
    ScoresPrompt {
        chain_ms,
        copy_ms,
        in_place_ms,
        mma_ms,
        copy_differ: differ(&copy, &chain),
        in_place_differ: differ(&in_place, &copy),
        cpu_differ,
        mma_ran: super::scores_mma_ok(0),
        mma_max_rel: stats.iter().map(|s| s.0).fold(0.0, f64::max),
        mma_mean_rel: stats.iter().map(|s| s.1).sum::<f64>() / n_rel.max(1) as f64,
        mma_differ: stats.iter().map(|s| s.3).sum(),
        overlap_mean: stats.iter().map(|s| s.4).sum::<f64>() / ng.max(1) as f64,
        overlap_min: stats.iter().map(|s| s.5).fold(1.0, f64::min),
        rows_same: stats.iter().map(|s| s.6).sum(),
    }
}

/// The listed-pool tables of `n_seqs` sequences of about `n_ctx` positions each (#1247), written
/// as a step's packed inputs are: built on the host and copied through the pinned buffer (the
/// old way, `--no-qsa-pool-gen`), and built on the device from the block tables
/// ([`crate::ggml::pinned_io::pools`]). Returns the best host-side time of each (ms, from the
/// first table built to the copies or the build queued) and the entries of the device's tables
/// that differ from the host's.
#[cfg(feature = "cuda")]
pub fn pool_tables_ms(
    backend: &mut Backend,
    n_ctx: usize,
    n_seqs: usize,
    reps: usize,
) -> (f64, f64, usize) {
    use crate::ggml::pinned_io::PinnedIo;
    use crate::ggml::pinned_io::pools::{self, PoolSeq, PoolTables};
    let (kpool, block) = (4usize, crate::model::core::KV_BLOCK);
    let ends: Vec<usize> = (0..n_seqs).map(|i| n_ctx.saturating_sub(37 * i)).collect();
    let n_blocks: usize = ends.iter().map(|e| e.div_ceil(block)).sum::<usize>() + 1;
    // Each sequence's blocks scattered over the cache: block b of all of them is entry b of a
    // shared permutation (7919 is prime).
    let tables: Vec<Vec<u32>> = (ends.iter().enumerate())
        .map(|(i, &e)| {
            (0..e.div_ceil(block) + 1)
                .map(|b| ((b * n_seqs + i) * 7919 % n_blocks) as u32)
                .collect()
        })
        .collect();
    let seqs: Vec<PoolSeq<'_>> = (tables.iter().zip(&ends))
        .map(|(t, &e)| PoolSeq {
            blocks: t,
            n_pools: e / kpool,
        })
        .collect();
    let n_pool = seqs.iter().map(|s| s.n_pools).sum::<usize>() + 64;
    let (sentinel, pad) = (i32::MAX, (n_blocks * block) as i32);
    let ctx = Context::new(4, 0);
    let cells = ctx.new_tensor(types::I32, &[n_pool as i64]);
    let idxs = ctx.new_tensor(types::I32, &[kpool as i64, n_pool as i64]);
    let bias = ctx.new_tensor(types::F32, &[n_pool as i64]);
    ctx.alloc_tensors(backend.buffer_type())
        .expect("pool tables on the device");
    let t = PoolTables {
        cells,
        idxs,
        bias,
        kpool,
        block,
        sentinel,
        pad,
        seqs: &seqs,
    };
    let mut io = PinnedIo::default();
    let max = 256 << 20;
    // One pass of each way: `true` when the device built the tables.
    let pass = |io: &mut PinnedIo, backend: &mut Backend, gen_: bool| -> (f64, bool) {
        io.begin_packed(backend, max);
        let t0 = std::time::Instant::now();
        let built = gen_ && io.write_pools(backend, &t);
        if !gen_ {
            let (c, i, b) = pools::host(&seqs, kpool, block, n_pool, sentinel, pad);
            io.write_i32(backend, cells, &c);
            io.write_i32(backend, idxs, &i);
            io.write_f32(backend, bias, &b);
        }
        io.flush(backend);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        io.finish(backend);
        (ms, built)
    };
    let mut best = [f64::INFINITY; 2];
    let mut built = false;
    // A failed kernel launch falls back to host tables inside the build: count those too.
    let fallbacks = pools::host_fallbacks();
    for _ in 0..reps.max(2) {
        for (k, gen_) in [false, true].into_iter().enumerate() {
            let (ms, b) = pass(&mut io, backend, gen_);
            best[k] = best[k].min(ms);
            built |= b && gen_;
        }
    }
    // Clear the tables, then build them on the device once more and read them back.
    cells.set_i32(&vec![-7; n_pool]);
    idxs.set_i32(&vec![-7; n_pool * kpool]);
    bias.set_f32(&vec![-7.0; n_pool]);
    let (_, last) = pass(&mut io, backend, true);
    assert!(built && last, "the device did not build the pool tables");
    assert_eq!(
        pools::host_fallbacks(),
        fallbacks,
        "the pool table kernel failed to launch: host tables, not device-built"
    );
    let (c, i, b) = pools::host(&seqs, kpool, block, n_pool, sentinel, pad);
    let got_b = bias.to_f32();
    let differ = (cells.to_i32().iter().zip(&c))
        .filter(|(x, y)| x != y)
        .count()
        + (idxs.to_i32().iter().zip(&i))
            .filter(|(x, y)| x != y)
            .count()
        + (got_b.iter().zip(&b))
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    (best[0], best[1], differ)
}

pub(crate) fn f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut h = vec![0u16; v.len()];
    // SAFETY: equal lengths.
    unsafe { ffi::ggml_fp32_to_fp16_row(v.as_ptr(), h.as_mut_ptr(), v.len() as i64) };
    h.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// FNV-1a over the bits of `v`.
pub(crate) fn bits_hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// Each token's pools in [`prompt_ms`]: `n_tok` rows of 512 sorted, distinct pools below the
/// token's own (pools of 4; `n_ctx - n_tok + t` is token `t`'s position). `local`: the tokens
/// of each run of 64 share 448 of their pools (a prompt's neighbours pick mostly the same
/// pools, so their K / V rows meet in L2), the other 64 their own; else every token picks
/// pseudo-random pools of the whole context.
#[cfg(feature = "cuda")]
pub(crate) fn prompt_pools(n_ctx: usize, n_tok: usize, local: bool) -> Vec<Vec<usize>> {
    let r = noise(n_tok * 512, 4);
    let shared = noise(n_tok.div_ceil(64) * 448, 5);
    (0..n_tok)
        .map(|t| {
            let below = (n_ctx - n_tok + t) / 4;
            let pick = |x: f32| ((x.abs() * below as f32) as usize).min(below - 1);
            let mut pools: Vec<usize> = if local {
                let g = t / 64 * 448;
                let first = (n_ctx - n_tok + t / 64 * 64) / 4;
                (0..448)
                    .map(|j| ((shared[g + j].abs() * first as f32) as usize).min(first - 1))
                    .chain((0..64).map(|j| pick(r[t * 512 + j])))
                    .collect()
            } else {
                (0..512).map(|j| pick(r[t * 512 + j])).collect()
            };
            pools.sort_unstable();
            pools.dedup();
            pools
        })
        .collect()
}

/// One kernel's time in [`prompt_ms`].
#[cfg(feature = "cuda")]
pub struct Timing {
    pub kernel: PromptKernel,
    /// The positions of its passes ([`set_pass_positions`]).
    pub pass: i32,
    /// Milliseconds per call: the best round's mean over its `reps` calls.
    pub ms: f64,
    /// [`bits_hash`] of the output: equal for kernels that agree bit for bit.
    pub bits: u64,
    /// Selected keys over all tokens (each kv head reads them all).
    pub keys: u64,
    /// Chunks of 32 selected keys over all tokens (the prompt kernels' unit of work).
    pub chunks: u64,
    /// K / V rows a pair of neighbouring tokens sharing a 64-slot window would load over all
    /// tokens (each kv head, [`super::sel_dump::pair_window`]): what sharing could save.
    pub pair_rows: u64,
    /// The context and tokens run (a recorded layout's own).
    pub ctx: usize,
    pub tokens: usize,
}

/// The selections [`prompt_ms`] runs.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub enum Layout<'a> {
    /// [`prompt_pools`], local.
    Local,
    /// [`prompt_pools`], spread.
    Spread,
    /// Every token the first token's [`prompt_pools`] (local) plus its own tail: all tokens read
    /// the same K / V rows, so they stay in L2 (the L2 hit ceiling).
    Same,
    /// Recorded selection rows (`LEGION_DEBUG_QSA_SEL`): `row` I32s a token, the count, then
    /// the positions; the block table in order.
    Real { rows: &'a [i32], row: usize },
}

/// Times [`attention`] on `backend` at qwen4exp's shape (head size 256, `heads` = (query
/// heads, kv heads): (24, 2) on one GPU, (12, 1) a rank of two under tensor parallelism) with
/// caches of `types`: `n_tok` tokens at the end of an `n_ctx` context, every token with the
/// pools of [`prompt_pools`] (2,048 keys or fewer) plus its tail, or the recorded rows of
/// [`Layout::Real`] (their tokens and positions instead). Each round runs every kernel of
/// `kernels` in turn (each with its [`set_pass_positions`] value), one warm-up call and `reps`
/// timed ones. Leaves the launches on [`PromptKernel::Auto`] and the default passes.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn prompt_ms(
    backend: &mut Backend,
    types: KvTypes,
    heads: (i64, i64),
    n_ctx: usize,
    n_tok: usize,
    reps: usize,
    rounds: usize,
    layout: Layout<'_>,
    kernels: &[(PromptKernel, i32)],
) -> Vec<Timing> {
    use crate::ggml::ComputeAllocator;
    let (n_ctx, n_tok) = match layout {
        Layout::Real { rows, row } => {
            let last = (0..rows.len() / row)
                .map(|r| rows[r * row + rows[r * row].max(0) as usize])
                .max()
                .unwrap_or(0);
            (last as usize + 1, rows.len() / row)
        }
        _ => (n_ctx, n_tok),
    };
    let n_blocks = n_ctx / KV_BLOCK + 1;
    let (n_head, n_head_kv) = heads;
    let hp = hparams(256, n_head, n_head_kv);
    let kv = KvPool::new_ring(&hp, backend.buffer_type(), n_blocks, &[0], None, types).unwrap();
    let (kp, vp) = kv.pools(0);
    let fill = |t: Tensor<'_>, ty: KvType, seed: u64| {
        let x = noise(t.elements(), seed);
        if ty == KvType::F16 {
            t.set_bytes(&f16_bytes(&x));
        } else {
            t.set_bytes(&crate::ggml::quantize(ty.ggml(), &x, t.ne()[0] as usize));
        }
    };
    fill(kp, types.k, 1);
    fill(vp, types.v, 2);
    let ctx = Context::new(16, 16);
    let q = ctx
        .new_tensor(types::F32, &[256, n_head, n_tok as i64, 1])
        .as_input();
    let table = ctx.new_tensor(types::I32, &[n_blocks as i64, 1]).as_input();
    let cap = match layout {
        Layout::Real { row, .. } => row - 1,
        _ => 512 * 4 + 3,
    };
    let sel = ctx
        .new_tensor(types::I32, &[1 + cap as i64, n_tok as i64])
        .as_input();
    let att = attention(&ctx, q, kp, vp, table, sel).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(att);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    q.set_f32(&noise(q.elements(), 3));
    table.set_i32(&(0..n_blocks as i32).collect::<Vec<_>>());
    // Every token: its pools' members, then its tail.
    let rows = match layout {
        Layout::Real { rows, .. } => rows.to_vec(),
        _ => {
            let mut rows = Vec::with_capacity(n_tok * (1 + cap));
            let mut pools = prompt_pools(n_ctx, n_tok, !matches!(layout, Layout::Spread));
            if matches!(layout, Layout::Same) {
                let first = pools[0].clone();
                pools.iter_mut().for_each(|p| *p = first.clone());
            }
            for (t, pools) in pools.iter().enumerate() {
                let p = n_ctx - n_tok + t;
                let mut row: Vec<i32> = pools
                    .iter()
                    .flat_map(|&b| (0..4).map(move |k| (b * 4 + k) as i32))
                    .collect();
                row.extend(((p + 1) / 4 * 4..=p).map(|x| x as i32));
                let n = row.len();
                rows.push(n as i32);
                rows.extend(row);
                rows.resize(rows.len() + cap - n, -1);
            }
            rows
        }
    };
    let (mut keys, mut chunks) = (0u64, 0u64);
    for r in rows.chunks_exact(1 + cap) {
        keys += r[0] as u64;
        chunks += (r[0] as u64).div_ceil(32);
    }
    let (pair_rows, _) = super::sel_dump::pair_window(&rows, 1 + cap, n_tok);
    sel.set_i32(&rows);
    let mut out: Vec<Timing> = kernels
        .iter()
        .map(|&(kernel, pass)| Timing {
            kernel,
            pass,
            ms: f64::INFINITY,
            bits: 0,
            keys,
            chunks,
            pair_rows,
            ctx: n_ctx,
            tokens: n_tok,
        })
        .collect();
    for _ in 0..rounds.max(1) {
        for o in out.iter_mut() {
            set_prompt_kernel(o.kernel);
            set_pass_positions(o.pass);
            backend.compute(&graph).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                backend.compute(&graph).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64;
            o.ms = o.ms.min(ms);
            o.bits = bits_hash(&att.to_f32());
        }
    }
    set_prompt_kernel(PromptKernel::Auto);
    set_pass_positions(DEFAULT_PASS_POSITIONS);
    out
}
