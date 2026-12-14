//! Prompt log probabilities (`SamplingParams::prompt_logprobs`, #1392): teacher-forced scoring
//! of a prompt's last tokens. The prompt chunks that hold rows of the scored tail return those
//! rows ([`Logits::Tail`]) instead of none (or only the last); each row scores the prompt token
//! after it. The rows come out of the same prompt steps as without scoring (the same chunks,
//! tokens and kernels), so what they score is what serving computes.

use crate::engine::{PromptLogprobs, PromptTokenLogprob};
use crate::model::core::Logits;

/// The rows a prompt chunk of `len` tokens ending at `end` of a `prompt_len`-token prompt
/// returns for `scored`: those of positions `p` whose next token (`p + 1`) is one of the last
/// `scored.last` prompt tokens, and the prompt's last position (the first output token's row).
/// They are always the chunk's last rows.
pub(super) fn rows(scored: PromptLogprobs, len: usize, end: usize, prompt_len: usize) -> usize {
    let first = prompt_len.saturating_sub(scored.last as usize).max(1) - 1;
    end.saturating_sub(first.max(end.saturating_sub(len)))
}

/// Of a chunk's [`rows`]: the position of the first and how many score prompt tokens (all but
/// the prompt's last position, whose row samples the first output token).
pub(super) fn scored_rows(
    scored: PromptLogprobs,
    len: usize,
    end: usize,
    prompt_len: usize,
) -> (usize, usize) {
    let n = rows(scored, len, end, prompt_len);
    (end - n, n - usize::from(n > 0 && end == prompt_len))
}

/// What a prompt chunk of `len` tokens ending at `end` returns: `last` (the sequence's kind of
/// row for its first output token) when it ends the prompt, nothing before that; with prompt
/// log probabilities its rows of the scored tail ([`rows`]).
pub(super) fn chunk_logits(
    last: Logits,
    scored: Option<PromptLogprobs>,
    len: usize,
    end: usize,
    prompt_len: usize,
) -> Logits {
    match scored.map_or(0, |s| rows(s, len, end, prompt_len)) {
        0 if end == prompt_len => last,
        0 => Logits::None,
        n => Logits::Tail(n),
    }
}

/// Prompt token `token` at position `pos` scored by the logits `row` of the position before
/// it, with the `top` most likely tokens (most likely first, the lower id first on ties).
/// The log-softmax is taken in F64.
pub(super) fn score(row: &[f32], pos: usize, token: u32, top: u32) -> PromptTokenLogprob {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = row
        .iter()
        .map(|&v| (v as f64 - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    let lp = |v: f32| (v as f64 - lse) as f32;
    let logprob = row
        .get(token as usize)
        .map_or(f32::NEG_INFINITY, |&v| lp(v));
    let k = (top as usize).min(row.len());
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let order = |a: &u32, b: &u32| (row[*b as usize].total_cmp(&row[*a as usize])).then(a.cmp(b));
    if k > 0 && k < ids.len() {
        ids.select_nth_unstable_by(k - 1, order);
    }
    ids.truncate(k);
    ids.sort_unstable_by(order);
    PromptTokenLogprob {
        pos: pos as u32,
        token,
        logprob,
        top: ids.into_iter().map(|i| (i, lp(row[i as usize]))).collect(),
    }
}

#[cfg(test)]
mod tests;
