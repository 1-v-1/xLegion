//! Heads of 512 at 8 query heads a kv head (Gemma 4's global layers) on the warp-pair kernel of
//! [`set_d512_pair`] (#1181) against `paged_prefill_mma`: the op over the same inputs with each
//! kernel choice for the calling thread ([`set_d512_pair_here`]), every output value compared bit
//! for bit, and the time of each; the split over the key blocks (`--paged-verify-split`, other
//! bits) is timed for reference. Used by `legion paged-qm-bench --d512`, which runs them from a
//! release build on the GPU it is given.

use super::qm_bench::{edge_cases, op};
use super::wmma_bench::Group;
use super::*;
use crate::ggml::Backend;
use crate::model::core::KvPool;

/// The kernel choices: `main` (`paged_prefill_mma`), `auto` ([`d512_pair_tokens`]' pick), `pair`
/// / `pair2` / `pair1` (the pair kernel at 4 / 2 / 1 tokens a CTA for every group, #1161), `split`
/// (over the key blocks).
pub const KERNELS: [&str; 6] = ["main", "auto", "pair", "pair2", "pair1", "split"];

/// `kernel`'s [`set_d512_pair_here`] mode, `None` for `split` or a name not in [`KERNELS`].
pub fn mode(kernel: &str) -> Option<i32> {
    match kernel {
        "main" => Some(0),
        "auto" => Some(-1),
        "pair" => Some(4),
        "pair2" => Some(2),
        "pair1" => Some(1),
        _ => None,
    }
}

/// Whether `kernel` runs `g` on the pair kernel on a GPU of `sms` SMs.
pub fn on_pair(g: &Group, kernel: &str, sms: usize) -> bool {
    match kernel {
        "auto" => d512_pair_tokens(g.n_tok, g.n_past.len(), g.heads.2, sms) > 0,
        "pair" | "pair2" | "pair1" => true,
        _ => false,
    }
}

/// One run of the op for `g` over `kv` with `kernel` ([`KERNELS`]): its output and its
/// milliseconds (best of `rounds` rounds of `reps` runs after the first; 0 without).
pub fn run(
    backend: &mut Backend,
    kv: &KvPool,
    g: &Group,
    kernel: &str,
    reps: usize,
    rounds: usize,
) -> (Vec<f32>, f64) {
    let (d, n_head, n_head_kv) = g.heads;
    let mut scratch = [1, 1, 1, 1];
    let mode = match kernel {
        "split" => {
            let (d, h, hk) = (d as i64, n_head as i64, n_head_kv as i64);
            scratch = split_scratch_shape(d, h, hk, g.n_tok, g.n_past.len());
            0
        }
        _ => mode(kernel).unwrap_or_else(|| panic!("no kernel {kernel}; one of {KERNELS:?}")),
    };
    set_d512_pair_here(Some(mode));
    let out = op(backend, kv, g, scratch, reps, rounds);
    set_d512_pair_here(None);
    out
}

/// `kernel`'s output for `g` against `paged_prefill_mma`'s: (values that differ, values
/// compared, whether the pair kernel ran on a GPU of `sms` SMs).
fn compare(
    b: &mut Backend,
    kv: &KvPool,
    g: &Group,
    kernel: &str,
    sms: usize,
) -> (usize, usize, bool) {
    let (a, _) = run(b, kv, g, "main", 0, 0);
    let (x, _) = run(b, kv, g, kernel, 0, 0);
    assert!(
        a.iter().chain(&x).all(|v| v.is_finite()),
        "non-finite output"
    );
    let differ = a
        .iter()
        .zip(&x)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    (differ, a.len(), on_pair(g, kernel, sms))
}

/// The edge cases ([`super::qm_bench::edges`]) at heads of 512, 32 / 4 and 16 / 2 query / kv
/// heads, then [`row_edges`], with `kernel` against `paged_prefill_mma`. Returns (cases, cases
/// the pair kernel ran on a GPU of `sms` SMs, values compared, values that differ), printing each
/// failing case.
pub fn edges(backend: &mut Backend, kernel: &str, sms: usize) -> (usize, usize, usize, usize) {
    let a = edge_cases(backend, 512, &[(32, 4), (16, 2)], |b, kv, g| {
        compare(b, kv, g, kernel, sms)
    });
    let r = row_edges(backend, kernel, sms);
    (a.0 + r.0, a.1 + r.1, a.2 + r.2, a.3 + r.3)
}

/// Verify-sized groups (#1161) at Gemma 4 31B's global heads (32 / 4): every group of 2 to 16
/// tokens whose last key sits on either side of a 64-key tile and of a page of the table (63 /
/// 64 / 65 keys, 127 / 128 / 129, 1023 / 1024 / 1025, 4095 / 4096 / 4097), one sequence and
/// three at mixed depths (one of them shorter than the group's first tile), without and with a
/// window of 1024 positions; `kernel` against `paged_prefill_mma` as [`edges`].
pub fn row_edges(backend: &mut Backend, kernel: &str, sms: usize) -> (usize, usize, usize, usize) {
    let heads = (512, 32, 4);
    let n_blocks = 160;
    let kv = super::wmma_bench::pool(backend, heads, n_blocks);
    let scale = 1.0 / (512f32).sqrt();
    let (mut cases, mut ran_cases, mut total, mut differ) = (0, 0, 0, 0);
    for n_tok in 2..=16usize {
        for keys in [
            63usize, 64, 65, 127, 128, 129, 1023, 1024, 1025, 4095, 4096, 4097,
        ] {
            let Some(p0) = keys.checked_sub(n_tok) else {
                continue;
            };
            for n_past in [vec![p0], vec![p0, p0 / 3 + 17, 1]] {
                for window in [0, 1024] {
                    let tables: Vec<Vec<u32>> = n_past
                        .iter()
                        .enumerate()
                        .map(|(s, &p)| {
                            let len = (p + n_tok).div_ceil(KV_BLOCK);
                            (0..len)
                                .map(|i| ((i * 37 + s * 11 + 5) % n_blocks) as u32)
                                .collect()
                        })
                        .collect();
                    let width = tables.iter().map(Vec::len).max().unwrap_or(1);
                    let g = Group {
                        heads,
                        n_tok,
                        n_past: &n_past,
                        tables: &tables,
                        width,
                        window,
                        ring: 0,
                        scale,
                    };
                    let (x, n, ran) = compare(backend, &kv, &g, kernel, sms);
                    cases += 1;
                    ran_cases += usize::from(ran);
                    total += n;
                    differ += x;
                    if x > 0 {
                        println!(
                            "DIFFER {x} of {n}: {n_tok} tokens, n_past {n_past:?}, window {window}"
                        );
                    }
                }
            }
        }
    }
    (cases, ran_cases, total, differ)
}
