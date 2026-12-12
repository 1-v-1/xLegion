//! cuBLAS MoE router logits in grid cells (#1375): with `--prompt-step-grid` a prompt step of
//! more tokens than the grid runs the router matmuls that ggml-cuda sends to cuBLAS once per
//! grid cell of the step's tokens (the cells from the step's first token, a last part of fewer
//! tokens on its own), and joins their logits.
//!
//! cuBLAS picks its Sgemm algorithm from the token count, so without this a token's router
//! logits depend on the size of the step it is in, and `--prompt-step-grid`'s bigger steps
//! moved the output (only `--legion-router`'s kernel kept the bits). Each cell's matmul is the
//! call a step of the grid's size makes over the same tokens: the same shapes, strides and
//! operands, so the same algorithm and the same bits. Steps of up to the grid's size, and every
//! step without a grid (the default), build the one matmul they built before.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ggml::{Context, Tensor};

#[cfg(test)]
mod tests;

/// The grid (tokens) graphs built from now on cut the cuBLAS router matmuls at; 0 (the
/// default): no cuts.
static CELL: AtomicUsize = AtomicUsize::new(0);

/// Graphs built from now on run the cuBLAS router matmuls of steps over `tokens` tokens once
/// per `tokens`-token cell (`legion serve --prompt-step-grid`); 0: one matmul per step.
pub fn set_router_cell(tokens: usize) {
    CELL.store(tokens, Ordering::Relaxed);
}

/// See [`set_router_cell`].
pub fn cell() -> usize {
    CELL.load(Ordering::Relaxed)
}

/// The smallest grid cell `--prompt-step-grid` takes (0 aside).
pub const MIN_CELL: usize = 256;

/// The most cells a step's router matmuls may run in: each cell adds a view, a matmul and a
/// join per MoE layer to the step's graph, whose context ([`super::graph_size`]) is sized by
/// its groups, not its cells (32 cells over 60 MoE layers: ~5,700 nodes more).
pub const MAX_CELLS: usize = 32;

/// Whether a grid of `cell` tokens (`--prompt-step-grid`; 0: none) fits steps of up to `step`
/// tokens: at least [`MIN_CELL`] tokens and at most [`MAX_CELLS`] cells per step. A tiny
/// cell would build more graph nodes than the step's context holds (ggml aborts then).
pub fn check_cell(cell: usize, step: usize) -> Result<(), String> {
    if cell == 0 {
        return Ok(());
    }
    if cell < MIN_CELL {
        return Err(format!(
            "--prompt-step-grid {cell}: at least {MIN_CELL} tokens (or 0 for none)"
        ));
    }
    let cells = step.div_ceil(cell);
    if cells > MAX_CELLS {
        return Err(format!(
            "--prompt-step-grid {cell}: steps of {step} tokens would run {cells} cells, at most \
             {MAX_CELLS} (a bigger grid or smaller steps)"
        ));
    }
    Ok(())
}

/// The token ranges `(first, count)` a step of `n` tokens takes its router matmuls in on a grid
/// of `cell` tokens: whole cells from the first token and the rest after them, or the whole step
/// where `cell` is 0 or the step is no bigger than a cell.
pub fn cuts(n: usize, cell: usize) -> Vec<(usize, usize)> {
    if cell == 0 || n <= cell {
        return vec![(0, n)];
    }
    (0..n).step_by(cell).map(|t| (t, cell.min(n - t))).collect()
}

/// `mm(x)` (a router's logits `[n_expert, n]` over `x` `[k, n]`), run per grid cell of `x`'s
/// tokens ([`cuts`]) and joined along the tokens where a grid is set ([`set_router_cell`]) and
/// `x` holds more tokens than a cell; else `mm(x)` as it is. `x`'s tokens must be contiguous
/// columns (`nb[1]` apart), which every cell's view keeps.
pub fn mul_mat<'a, E>(
    ctx: &'a Context,
    x: Tensor<'a>,
    mm: impl Fn(Tensor<'a>) -> Result<Tensor<'a>, E>,
) -> Result<Tensor<'a>, E> {
    let [k, n, x2, x3] = x.ne();
    let parts = cuts(n.max(0) as usize, cell());
    if parts.len() < 2 || x2 != 1 || x3 != 1 {
        return mm(x);
    }
    let nb1 = x.nb()[1];
    let mut out = parts
        .into_iter()
        .map(|(t, c)| mm(ctx.view_2d(x, [k, c as i64], nb1, t * nb1)))
        .collect::<Result<Vec<Tensor<'a>>, E>>()?;
    // Join pairwise (a balanced tree): each level copies the logits once.
    while out.len() > 1 {
        out = out
            .chunks(2)
            .map(|p| match p {
                [a, b] => ctx.concat(*a, *b, 1),
                [a] => *a,
                _ => unreachable!(),
            })
            .collect();
    }
    Ok(out[0])
}
