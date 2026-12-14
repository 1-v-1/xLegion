//! `--prompt-step-grid` (#1183): prompt chunks of a step bigger than the grid hold whole
//! multiples of it, and a prompt's last part past them runs as its own chunk, as it does in
//! steps of the grid's size. A prompt then has the same chunk boundaries it has in steps of the
//! grid, only fewer of them: an 8,240-token prompt in steps of 12,288 runs 8,192 + 48 tokens
//! (4,096 + 4,096 + 48 in steps of 4,096), not 8,240 at once. The prompt-step kernels give a
//! token the same bits whatever other whole grid cells share its step, so the output keeps the
//! grid-sized steps' bits while the bigger steps read each routed expert once for more tokens.
//! That holds for a prompt alone in its steps: decode rows or other prompts sharing a step take
//! some of its room, so its cuts (and the bits) can differ from those of grid-sized steps (with
//! eight decode rows, steps of 4,096 cut a 20,000-token prompt at 4,088 and 8,176; steps of
//! 12,288 on a 4,096 grid at 8,192).
//!
//! The fold (on a grid): where every MoE router of the main pass gets its logits from Legion's
//! kernel (`--legion-router`, [`crate::model::core::Model::routers_on_legion_kernel`]; an MTP
//! head's router only makes drafts, which the verify step checks), a last part of at least
//! [`FOLD_MIN_TOKENS`] tokens runs in the step of the whole cells before it, not alone
//! (32,738 tokens in steps of 12,288: 12,288 + 12,288 + 8,162, not 12,288 + 12,288 + 4,096 +
//! 4,066; one step fewer). A part that big takes the big-step kernels on its own too (the
//! small-step paths stop below it: the joined GEMMs at `--joined-prompt-min-tokens`, the BF16
//! hc down projection at 2,048 tokens, the grouped expert mv kernel at 32 pairs per expert),
//! so its tokens get the same bits beside the cells as alone. Without that kernel the router
//! logits of prompt steps come from cuBLAS, whose algorithm follows the step's token count; on
//! a grid those matmuls run once per cell and once for the last part
//! ([`crate::model::core::router_cells`], #1375), each as a step of only its tokens runs it, so
//! plain F32 / BF16 routers fold too ([`crate::model::core::Model::grid_router_miss`]). Other
//! routers' last part runs alone, as before.

/// The fewest tokens of a prompt's last part past the whole grid cells that the fold runs in
/// their step: the shortest step that takes every big-step prompt kernel (the BF16 hc down
/// projection starts at 2,048 tokens, the joined GEMMs at 1,024).
pub const FOLD_MIN_TOKENS: usize = 2048;

/// The prompt step [`big_steps_default`] takes (`--max-batch-tokens` and `--prefill-chunk`), on
/// a grid of [`super::MAX_BATCH_TOKENS_INTEGRATED`] tokens.
pub const BIG_STEP: usize = 16384;

/// Whether a model loaded with the serve defaults for its prompt steps
/// ([`super::LmConfig::prompt_steps_auto`]) takes [`BIG_STEP`]-token steps on a grid of
/// [`super::MAX_BATCH_TOKENS_INTEGRATED`] (#1375): a qwen4exp MoE model (`arch`, `n_expert`)
/// on one integrated GPU (GB10), not split (`gpus` 1, `tp` 1) and not over machines
/// (`remote`). A prompt alone in its steps then gets the 4,096-token steps' bits (the grid,
/// [`crate::model::core::router_cells`] for the routers' cuBLAS matmuls), and each step reads
/// every routed expert once for up to four times the tokens. A prompt's first chunk takes one
/// cell ([`first_take`]). Qwen4-35B-A3B NVFP4 on one GB10: prefill +2-3% at 32K / 123K for
/// ~9 GiB more step buffers.
pub(crate) fn big_steps_default(
    arch: Option<&str>,
    n_expert: i64,
    integrated: bool,
    gpus: usize,
    tp: usize,
    remote: bool,
) -> bool {
    integrated && arch == Some("qwen4exp") && n_expert > 0 && gpus <= 1 && tp <= 1 && !remote
}

/// The most tokens a prompt's chunk takes of `take` (the step's room) with
/// [`big_steps_default`]'s first-cell cap (`first_cell`, one grid cell; 0: none): a prompt's
/// first chunk (not `stepped` yet) at most one cell, later ones `take`. The first step only
/// waits for its own n-gram rows (a 16,384-token one waited for all of an 8K prompt's, read
/// from the file, where 4,096-token steps read the rest while the first one computes); the
/// cuts stay on the grid, so the bits are those of the grid's steps.
pub(crate) fn first_take(take: usize, first_cell: usize, stepped: bool) -> usize {
    if first_cell > 0 && !stepped {
        take.min(first_cell)
    } else {
        take
    }
}

/// A step's token budget (or prompt chunk) `tokens` under [`big_steps_default`]: a step shared
/// with decoding rows or other prompts (`shared`) takes at most one grid cell (`first_cell`,
/// the default step's size), so its prompts are cut where the default steps cut them (a
/// prompt beside 8 decoding rows takes 4,088 tokens, as before); a prompt alone keeps the big
/// steps. `first_cell` 0: `tokens`.
pub(crate) fn shared_step_cap(tokens: usize, first_cell: usize, shared: bool) -> usize {
    if first_cell > 0 && shared {
        tokens.min(first_cell)
    } else {
        tokens
    }
}

/// The tokens a prompt's next chunk is read ahead for (its n-gram rows, its graph) after a
/// chunk of `len` tokens: `len`, or with the first-cell cap (`first_cell` > 0) the step's
/// prompt chunk `chunk` when it is longer (the first chunk took one cell, the next a whole
/// step). Callers cap it at the prompt's end.
pub(crate) fn next_chunk_len(len: usize, chunk: usize, first_cell: usize) -> usize {
    if first_cell > 0 { len.max(chunk) } else { len }
}

/// The fold's floor for [`grid_take_folded`]:[`FOLD_MIN_TOKENS`] where every MoE router of the
/// main pass runs on Legion's kernel (`legion_router`), else 0 (no fold: the grid alone).
pub(crate) fn fold_min(legion_router: bool) -> usize {
    if legion_router { FOLD_MIN_TOKENS } else { 0 }
}

/// Why the fold is off where the model's MoE routers can sit on more than one rank: this
/// rank's miss (`own`, [`crate::model::core::Model::legion_router_miss`]), else the first other
/// rank's (`peers`, by rank, as their hellos said); `None` (fold on) only where every rank's
/// routers take Legion's kernel. Rank 1 of a model split by layers holds routers rank 0 never
/// sees, so rank 0's own yes is not enough.
pub(crate) fn router_miss(
    own: Option<String>,
    peers: &[(usize, Option<String>)],
) -> Option<String> {
    own.or_else(|| {
        peers
            .iter()
            .find_map(|(rank, why)| why.as_ref().map(|w| format!("rank {rank}: {w}")))
    })
}

/// Rank 0's check of another rank's router cell (`theirs`, its hello) against its own
/// (`ours`, [`crate::model::core::router_cells::cell`], #1375): a step bigger than one rank's
/// cell would run its router matmuls cut there and whole on the other, so a token could get
/// other logits (and experts) than on one machine. The ranks must take the same
/// `--prompt-step-grid`.
pub(crate) fn same_router_cell(rank: usize, theirs: u32, ours: usize) -> Result<(), String> {
    if theirs as usize == ours {
        Ok(())
    } else {
        Err(format!(
            "rank {rank} runs its MoE router matmuls in cells of {theirs} tokens, this rank in \
             {ours} (0: none): give every rank the same --prompt-step-grid"
        ))
    }
}

/// The tokens a prompt chunk of `len` tokens (as the step's room, the prompt's end and its save
/// points left it) takes on a grid of `grid` tokens: `len` up to the grid (the last part of the
/// prompt, or a step no bigger than the grid), else the most whole grid cells it holds.
/// `grid` 0: `len`.
pub(crate) fn grid_take(len: usize, grid: usize) -> usize {
    if grid == 0 || len <= grid {
        return len;
    }
    len / grid * grid
}

/// [`grid_take`] with the fold ([`fold_min`]): a chunk that ends the prompt
/// (`at_end`) takes its part past the whole cells too when that part holds `fold` tokens or
/// more. `fold` 0: never.
pub(crate) fn grid_take_folded(len: usize, grid: usize, fold: usize, at_end: bool) -> usize {
    let take = grid_take(len, grid);
    if at_end && fold > 0 && len - take >= fold {
        len
    } else {
        take
    }
}

#[cfg(test)]
mod tests;
