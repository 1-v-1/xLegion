//! `qwen4exp` (Qwen3.8-Flash-Next, "a preview of the Qwen4 architecture"): the qwen35moe layer
//! stack (gated DeltaNet every layer but each `full_attention_interval`th, gated attention with
//! multi-section RoPE, 512-expert MoE plus a gated shared expert) with three changes, following
//! llama.cpp's `src/models/qwen4exp.cpp` (MIT) op for op:
//!
//! - **Hyper-connections** replace the residual stream and the pre-norms: the residual is `hc`
//!   parallel copies `[n_embd, hc, n]`. Before each block a low-rank gate mixes the RMS-normed
//!   streams into the block input ([`Model::hc_mix`]); the block output is added back to every
//!   stream with a learned per-stream weight ([`Model::hc_combine`]). The last mixer is the
//!   output norm.
//! - **Per-layer n-gram embedding (PLE)** in one layer: each token's bigram and trigram (with its
//!   predecessors, reset at EOS) are hashed into rows of a huge shared table (320M rows × 160 in
//!   the released model, 29 GB at IQ4_NL). The rows are gathered on the host straight from the
//!   mapped file ([`Model::fill_ple`]); a gate against the residual and a causal conv dilated
//!   by the n-gram size (state: the last `(kernel - 1) × n-gram` inputs) add them to the streams.
//! - The DeltaNet output gate is `sigmoid(z)`, not `silu(z)`.
//!
//! - **Sparse attention (QSA)** in the full-attention layers: a token attends to the keys of
//!   the `indexer.top_k / compress_ratio` best-scoring complete pools of `compress_ratio`
//!   consecutive positions, plus its own incomplete pool. A pool is scored by one key, the
//!   normed and rotated mean of its members' raw indexer keys, against the token's indexer query
//!   heads ([`Model::qsa_mask`]). Raw and pool keys are cached per cell next to K/V (see
//!   `KvPool`); a pool's key is computed once, in the step that completes it. Up to `top_k`
//!   tokens every visible key is selected, so the result equals dense attention.

pub mod cvec;
pub mod hc;
mod hc_chain;
pub mod hc_down;
pub mod hc_fp8;
pub(crate) use hc_chain::lo_act_scale;
pub use hc_chain::{set_hc_chain, set_inject_mv as set_hc_inject_mv};
mod hc_mix16;
pub mod hc_mv1;
pub use hc_mix16::{set_hc_pre, set_mix16, set_rebuild_bf16 as set_mix_rebuild_bf16};
mod hc_norm;
pub use hc_norm::lazy_bench as hc_lazy_bench;
pub(crate) use hc_norm::{
    FoldSum, compact_plan, fold_moe, fold_target, lazy_fold_target, lazy_parts, lazy_streams,
    moe_fold, set_compact, set_lazy_fold, set_no_res,
};
pub use hc_norm::{
    hc_fuse, set_fused_post_norm, set_generic_post_norm, set_hc_bf16, set_hc_fuse,
    set_hc_lazy_streams, set_moe_fold, set_norm_fma, set_streams_bf16, set_xn16, set_xn16_gpu,
};
mod hc_up_mix;
pub use hc_up_mix::bench as hc_up_mix_bench;
#[cfg(feature = "cuda")]
pub(crate) use hc_up_mix::launch_mix;
pub(crate) use hc_up_mix::{
    MixAudit, audit as mix_audit, is_bf16_mix, lazy_mix_target, mix_cast_reads, mix_cast_set,
    set_by_exchange as set_mix_by_exchange, set_lazy_streams, set_mix_cast, up_lob,
};
pub use hc_up_mix::{
    set_gpu as set_up_mix_gpu, set_rebuild as set_up_mix_rebuild, set_up_mix, set_up_mix_bf16,
    set_up_mix_ldmatrix, set_up_mix_stage,
};
mod mtp;
pub(crate) mod mtp_in;
mod ple_ahead;
pub(crate) use ple_ahead::PleAhead;
mod ple_fused;
pub(crate) use ple_fused::is_ple_conv;
pub(crate) use ple_fused::rewrite as ple_rewrite;
pub use ple_fused::set_fused_ple;
mod ple_late;
pub(crate) use ple_late::LateRows;
pub use ple_late::set_ple_early_reads;
pub(crate) mod qsa_attn;
pub(crate) mod qsa_slot;
pub use qsa_attn::DEFAULT_PASS_POSITIONS as QSA_PASS_POSITIONS;
pub use qsa_attn::PromptKernel;
#[cfg(feature = "cuda")]
pub use qsa_attn::bench as qsa_bench;
pub use qsa_attn::sel_dump as qsa_sel;
pub use qsa_attn::set_pass_positions as set_qsa_pass_positions;
#[cfg(test)]
mod tests;
pub mod tiny;
mod tp_overlap;

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::ggml::pinned_io::pools::{self, PoolSeq, PoolTables};
use crate::ggml::{Context, Graph, Tensor, types};
use crate::gguf::GgufFile;
use crate::model::core::arch::same_as;
use crate::model::core::mtp::MtpGraph;
use crate::model::core::pad_rows;
use crate::model::core::state::{KvPool, QSA_SCRATCH};
use crate::model::core::{
    Arch, ArchRef, Attention, Group, GroupShape, Hparams, InputSink, Inputs, Model, ModelError,
    Pass, SpecPool, StatePool, TokenConv, cols, concat_cols, mmq_preq, norm_rope,
};
use crate::model::dense_mv;
use crate::model::q8_mmq;

/// Threads gathering a step's per-layer embedding rows.
const PLE_GATHER_THREADS: usize = 8;

/// Rows per gather thread when they are read from the weights' own memory: page faults, which
/// several threads wait on at once.
const PLE_ROWS_PER_THREAD_MAPPED: usize = 64;

/// Rows per gather thread when the n-gram store already read them into RAM: dequantizing only
/// (~0.1 us a row). A decode step's rows (16 a token) stay on the engine thread: on the GB10 the
/// four threads of a 16-sequence step took 2-3.5 ms to start, map their malloc arenas and join,
/// with the GPU waiting for the rows (#823).
const PLE_ROWS_PER_THREAD_FETCHED: usize = 4096;

/// Threads [`Model::gather_ple`] dequantizes `rows` table rows on: one for a few, at most
/// [`PLE_GATHER_THREADS`]; `fetched` when the n-gram store read the rows (into RAM).
fn ple_gather_threads(rows: usize, fetched: bool) -> usize {
    let per = if fetched {
        PLE_ROWS_PER_THREAD_FETCHED
    } else {
        PLE_ROWS_PER_THREAD_MAPPED
    };
    (rows / per).clamp(1, PLE_GATHER_THREADS)
}

/// Hyper-connection shape.
#[derive(Debug, Clone, PartialEq)]
pub struct HcParams {
    /// Residual streams.
    pub n: i64,
    /// Rank of the gate projection.
    pub low_rank: i64,
}

/// The per-layer n-gram embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct PleParams {
    /// The layer it is added in (a DeltaNet layer).
    pub layer: usize,
    /// Longest n-gram hashed (bigrams up to this).
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: i64,
    /// Resets the n-gram window (and stands in for missing predecessors).
    pub eos: u32,
    /// Width of one table row.
    pub head_dim: i64,
    /// Hash multiplier per n-gram position (`ngram` of them).
    pub multipliers: Vec<u64>,
    /// Per head: first table row and number of rows (`n_heads()` of each).
    pub offsets: Vec<u32>,
    pub vocab_sizes: Vec<u32>,
    /// Where the table's row blocks are in the file, when not in row order (see
    /// [`PleBlocks`]); `None` for GGUF tables.
    pub blocks: Option<PleBlocks>,
    /// The table holds FP8 E4M3 bytes (an `I8` tensor) with this per-tensor scale, as a
    /// ModelOpt checkpoint ships it; `None` for ggml types.
    pub fp8_scale: Option<f32>,
    /// The table tensor's type, for a table the weights leave out
    /// ([`ngram_table_gathered`]); `None` without the tensor.
    pub table_type: Option<crate::ggml::ffi::ggml_type>,
}

/// Metadata keys of a table read from a safetensors checkpoint ([`crate::hf`]), which stores
/// it as shards of `block_rows` rows each, back to back but not necessarily in index order:
/// `block_order[i]` is the position in the file of the rows `i * block_rows ..`.
pub const KEY_PLE_BLOCK_ROWS: &str = "legion.ple.block_rows";
pub const KEY_PLE_BLOCK_ORDER: &str = "legion.ple.block_order";
/// The per-tensor scale of an FP8 E4M3 table (F32).
pub const KEY_PLE_FP8_SCALE: &str = "legion.ple.fp8_scale";

/// The table's rows in blocks stored out of order ([`KEY_PLE_BLOCK_ORDER`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PleBlocks {
    pub rows: u64,
    /// Per block in row order, its position in the file.
    pub position: Vec<u32>,
}

impl PleBlocks {
    /// The stored row of logical row `r`.
    pub fn physical(&self, r: u64) -> u64 {
        let (b, i) = (r / self.rows, r % self.rows);
        self.position[b as usize] as u64 * self.rows + i
    }
}

/// The per-layer n-gram table's tensor.
pub const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Whether `g`'s n-gram table is a gather of ranges over several files (a safetensors
/// checkpoint's shards spread over its files, [`crate::hf`]): the weights leave it out (they
/// would read it into memory), and only [`Model::ngram_table_info`]'s parts read it, in place.
pub fn ngram_table_gathered(g: &GgufFile) -> bool {
    g.tensor(NGRAM_TABLE).is_some()
        && matches!(g.recipe(NGRAM_TABLE), Some(crate::gguf::Recipe::Gather(_)))
}

/// One table row of `ty` (`dim` elements, `src` its bytes) as f32: E4M3 codes times
/// `fp8_scale` when the table is FP8, else ggml's dequantization.
pub fn ple_row_f32(
    ty: crate::ggml::ffi::ggml_type,
    fp8_scale: Option<f32>,
    src: &[u8],
    dim: usize,
) -> Vec<f32> {
    match fp8_scale {
        Some(s) if ty == types::I8 => src.iter().map(|&b| E4M3[b as usize] * s).collect(),
        _ => crate::ggml::dequantize(ty, src, dim),
    }
}

/// Every E4M3 code's value.
static E4M3: std::sync::LazyLock<[f32; 256]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|b| crate::hf::nvfp4::e4m3_to_f32(b as u8)));

impl PleParams {
    /// Table rows gathered per token.
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Conv history in tokens: `(kernel - 1)` taps dilated by the n-gram size.
    pub fn history(&self) -> i64 {
        (self.conv_kernel - 1) * self.ngram as i64
    }

    /// Appends the (stored, see [`PleBlocks`]) table rows of `token` given its predecessors `prev` (oldest first,
    /// `ngram - 1` of them, [`crate::model::core::state::NO_TOKEN`] before the sequence start), as llama.cpp's
    /// `llm_graph_input_qwen4exp_ple::set_input` hashes them: an EOS (or a missing token) cuts
    /// the window, and every position at or before the cut reads as EOS.
    pub fn rows(&self, token: u32, prev: &[u32], out: &mut Vec<i32>) {
        let n_prev = self.ngram - 1;
        debug_assert_eq!(prev.len(), n_prev);
        let mut ctx = vec![token as u64; self.ngram];
        let mut cut = false;
        for s in 1..self.ngram {
            let t = prev[n_prev - s];
            cut = cut || t == crate::model::core::state::NO_TOKEN || t == self.eos;
            ctx[s] = if cut { self.eos } else { t } as u64;
        }
        for n in 2..=self.ngram {
            // t[0]·m[0] ^ t[1]·m[1] ^ ... over the n-gram, products wrapping as in C.
            let mixed = ctx[..n]
                .iter()
                .zip(&self.multipliers)
                .map(|(&t, &m)| t.wrapping_mul(m))
                .fold(0, |acc, x| acc ^ x);
            let base = (n - 2) * self.heads_per_ngram;
            for h in base..base + self.heads_per_ngram {
                let r = mixed % self.vocab_sizes[h] as u64 + self.offsets[h] as u64;
                let r = match &self.blocks {
                    Some(b) => b.physical(r),
                    None => r,
                };
                out.push(r as i32);
            }
        }
    }
}

/// The sparse-attention indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaParams {
    pub n_head: i64,
    /// Indexer key (and query head) size.
    pub head_dim: i64,
    /// Keys a token may attend to (pools × pool size).
    pub top_k: usize,
    /// Pool size (the layers' compress ratio).
    pub kpool: usize,
    /// Per layer: its compress ratio, 0 for dense attention.
    pub ratios: Vec<u32>,
    /// The MTP head's layer index (`block_count` minus the MTP layers): the head attends
    /// sparsely when its ratio is above 0 (Qwen4-35B-A3B's; Flash-Next's head file has 0).
    pub head: usize,
}

impl QsaParams {
    /// Whether layer `il` attends sparsely.
    pub fn layer(&self, il: usize) -> bool {
        self.ratios.get(il).is_some_and(|&r| r > 0)
    }
}

/// qwen4exp's own hyperparameters, on top of the Qwen3-Next stack's in [`Hparams`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Params {
    /// Hyper-connection residual streams (and the sigmoid DeltaNet output gate with them).
    pub hc: HcParams,
    /// The per-layer n-gram embedding.
    pub ple: Option<PleParams>,
    /// Sparse attention (QSA) in the full-attention layers.
    pub qsa: Option<QsaParams>,
}

/// The qwen4exp hyperparameters of `hp`, if it is a qwen4exp model.
pub fn params(hp: &Hparams) -> Option<&Qwen4Params> {
    hp.arch.as_any().downcast_ref::<Qwen4Params>()
}

/// The hyperparameters of a `qwen4exp` GGUF: the Qwen3-Next MoE stack's plus
/// [`Qwen4Params`].
pub(crate) fn parse(g: &GgufFile, arch: &str) -> Result<Hparams, ModelError> {
    crate::model::qwen35::parse_next(g, arch, true, || Ok(ArchRef::new(parse_params(g, arch)?)))
}

/// Reads qwen4exp's hyper-connection, PLE and sparse-attention metadata.
fn parse_params(g: &GgufFile, arch: &str) -> Result<Qwen4Params, ModelError> {
    let key = |k: &str| format!("{arch}.{k}");
    let missing = |k: &str| ModelError::Metadata(key(k));
    let u = |k: &str| g.get_u64(&key(k)).ok_or_else(|| missing(k));
    let arr = |k: &str| -> Result<Vec<u64>, ModelError> {
        g.get(&key(k))
            .and_then(|v| {
                v.as_array()
                    .map(|a| a.iter().map(|x| x.as_u64()).collect::<Option<Vec<_>>>())
            })
            .flatten()
            .ok_or_else(|| missing(k))
    };
    let hc = HcParams {
        n: u("hyper_connection.count")? as i64,
        low_rank: u("hyper_connection.low_rank")? as i64,
    };
    if hc.n <= 1 || hc.low_rank == 0 {
        return Err(missing("hyper_connection.count"));
    }
    let ple = match g.get(&key("ple.layers")) {
        None => None,
        Some(_) => {
            let layers = arr("ple.layers")?;
            // llama.cpp supports exactly one PLE layer too (one set of hash constants).
            let [layer] = layers[..] else {
                return Err(missing("ple.layers"));
            };
            let ngram = u("ple.ngram_size")? as usize;
            let heads_per_ngram = u("ple.heads_per_ngram")? as usize;
            let n_heads = (ngram.max(1) - 1) * heads_per_ngram;
            let multipliers = arr("ple.layer_multipliers")?;
            let offsets = arr("ple.head_offsets")?;
            let sizes = arr("ple.head_vocab_sizes")?;
            let fits = |v: u64| u32::try_from(v).ok().filter(|&v| v <= i32::MAX as u32);
            let offsets: Option<Vec<u32>> =
                offsets.iter().take(n_heads).map(|&v| fits(v)).collect();
            let sizes: Option<Vec<u32>> = sizes.iter().take(n_heads).map(|&v| fits(v)).collect();
            let p = PleParams {
                layer: layer as usize,
                ngram,
                heads_per_ngram,
                conv_kernel: u("ple.conv_kernel")? as i64,
                eos: u("ple.eos_token_id")? as u32,
                head_dim: u("embedding_length_per_layer_input")? as i64,
                multipliers,
                offsets: offsets.ok_or_else(|| missing("ple.head_offsets"))?,
                vocab_sizes: sizes.ok_or_else(|| missing("ple.head_vocab_sizes"))?,
                blocks: ple_blocks(g)?,
                fp8_scale: match g.get(KEY_PLE_FP8_SCALE) {
                    None => None,
                    Some(v) => Some(
                        v.as_f64()
                            .ok_or_else(|| ModelError::Metadata(KEY_PLE_FP8_SCALE.into()))?
                            as f32,
                    ),
                },
                table_type: g.tensor(NGRAM_TABLE).map(|t| t.ggml_type),
            };
            if ngram < 2
                || n_heads == 0
                || p.conv_kernel < 1
                || p.multipliers.len() < ngram
                || p.offsets.len() < n_heads
                || p.vocab_sizes.len() < n_heads
                || p.vocab_sizes.contains(&0)
            {
                return Err(missing("ple.*"));
            }
            // Every row a head hashes to is in some block.
            let end = (0..n_heads)
                .map(|h| p.offsets[h] as u64 + p.vocab_sizes[h] as u64)
                .max()
                .unwrap_or(0);
            if p.blocks
                .as_ref()
                .is_some_and(|b| (b.position.len() as u64) * b.rows < end)
            {
                return Err(ModelError::Metadata(KEY_PLE_BLOCK_ORDER.into()));
            }
            Some(p)
        }
    };
    let qsa = match g.get(&key("attention.indexer.top_k")) {
        None => None,
        Some(_) => {
            let ratios: Vec<u32> = match g.get(&key("attention.compress_ratios")) {
                Some(_) => arr("attention.compress_ratios")?
                    .into_iter()
                    .map(|r| r as u32)
                    .collect(),
                None => Vec::new(),
            };
            // One pool size for the whole model, as llama.cpp requires.
            let mut kpool = 0;
            for &r in ratios.iter().filter(|&&r| r > 0) {
                if kpool != 0 && r != kpool {
                    return Err(missing("attention.compress_ratios"));
                }
                kpool = r;
            }
            let q = QsaParams {
                n_head: u("attention.indexer.head_count")? as i64,
                head_dim: u("attention.indexer.key_length")? as i64,
                top_k: u("attention.indexer.top_k")? as usize,
                kpool: kpool as usize,
                ratios,
                head: (u("block_count")?)
                    .saturating_sub(g.get_u64(&key("nextn_predict_layers")).unwrap_or(0))
                    as usize,
            };
            if q.n_head == 0 || q.head_dim == 0 || q.top_k == 0 {
                return Err(missing("attention.indexer.*"));
            }
            if q.kpool == 1 || (q.kpool > 0 && !q.top_k.is_multiple_of(q.kpool)) {
                return Err(missing("attention.compress_ratios"));
            }
            (q.kpool > 0).then_some(q)
        }
    };
    Ok(Qwen4Params { hc, ple, qsa })
}

/// The table's block order ([`KEY_PLE_BLOCK_ORDER`]), `None` when absent or the identity.
fn ple_blocks(g: &GgufFile) -> Result<Option<PleBlocks>, ModelError> {
    let (Some(rows), Some(order)) = (g.get(KEY_PLE_BLOCK_ROWS), g.get(KEY_PLE_BLOCK_ORDER)) else {
        return Ok(None);
    };
    let bad = || ModelError::Metadata(KEY_PLE_BLOCK_ORDER.into());
    let rows = rows.as_u64().filter(|&r| r > 0).ok_or_else(bad)?;
    let position: Vec<u32> = order
        .as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|v| v.as_u64().and_then(|p| u32::try_from(p).ok()))
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    // A permutation of the blocks.
    let mut seen = vec![false; position.len()];
    for &p in &position {
        let s = seen.get_mut(p as usize).ok_or_else(bad)?;
        if std::mem::replace(s, true) {
            return Err(bad());
        }
    }
    let identity = position.iter().enumerate().all(|(i, &p)| i == p as usize);
    Ok((!identity).then_some(PleBlocks { rows, position }))
}

/// Tokens per sequence from which a group counts as a prompt chunk for [`pools_listed`].
const PROMPT_POOL_TOKENS: usize = 512;
/// Prompt chunks pad their listed pools to a multiple of a quarter of them (a power of two, at
/// most this): consecutive chunks of a long prompt then share one graph shape, so its graph is
/// reused rather than rebuilt (and its compute buffer reallocated a few KB bigger) every chunk,
/// at the price of scoring up to that many masked pools per query.
const PROMPT_POOL_PAD: usize = 4096;

/// The rotary position of a pool whose first member is token `first` of a sequence with images
/// `media`, per section: that token's M-RoPE `[t, row, col]` and `t` again in the fourth, as
/// llama.cpp's `set_input_kpool` rotates a pooled key (`[p, p, p, p]` for text, #1370).
fn pool_rope(media: Option<&crate::model::core::Media>, first: usize) -> [i32; 4] {
    match media {
        Some(m) => {
            let [t, y, x, _] = m.rope(first);
            [t, y, x, t]
        }
        None => [first as i32; 4],
    }
}

/// Pools a group lists: every complete pool of its sequences, padded (as llama.cpp pads them,
/// to at least one spare entry and a multiple of 64; prompt chunks coarser, see
/// [`PROMPT_POOL_PAD`]).
pub(crate) fn pools_listed(g: &Group<'_>, kpool: usize) -> usize {
    if kpool == 0 {
        return 0;
    }
    let real: usize = g
        .seqs
        .iter()
        .map(|s| (s.n_past + s.tokens.len()) / kpool)
        .sum();
    let prompt = g.seqs.iter().any(|s| s.tokens.len() >= PROMPT_POOL_TOKENS);
    let pad = if prompt {
        (real / 4).next_power_of_two().clamp(64, PROMPT_POOL_PAD)
    } else {
        64
    };
    (real + 1).div_ceil(pad).max(1) * pad
}

/// The fewest tokens of a rank's share for the indexer to run on the shares
/// ([`qsa_attn::scores_exact_fit`]'s 8-token floor).
const QSA_SHARE_MIN: usize = 8;

/// The cut between two ranks' shares of a one-sequence group of `n_tok` tokens that lists
/// `n_pool` pools of `kpool` positions (#1176 r37, GLM's #560 r10 rule): a token's indexer
/// scores cost about its visible pools, one more every `kpool` tokens, so the later share costs
/// more (in a prompt's first chunk three times the earlier one with even shares). The cut
/// gives each rank about half the cost; only the shape goes in (a graph serves every step of
/// its shape), and a prompt chunk lists up to a quarter more pools than the last token sees
/// ([`pools_listed`]), so ~7/8 of them is the last token's. 0: the even shares.
pub(crate) fn qsa_share_cut(n_tok: usize, n_pool: usize, kpool: usize) -> usize {
    if kpool == 0 || n_tok < 2 * QSA_SHARE_MIN {
        return 0;
    }
    let last = n_pool as f64 * 7.0 / 8.0;
    let first = (last - (n_tok - 1) as f64 / kpool as f64).max(1.0);
    crate::tp_net::seq_par::cost_cut(n_tok, first, last.max(first), QSA_SHARE_MIN)
}

/// Most tokens of a prompt step whose indexer scores one graph computes at once (#1183): a
/// step of more scores, picks and selects its tokens in chunks of at most this many, one after
/// the other in the graph, so one chunk's scores (F32 `[n_pool, tokens]`, a byte per token of
/// context per token at a pool size of 4: 1 GiB for 4,096 tokens at 262K) are what the compute
/// buffer holds instead of the whole step's. The default step on a GPU sharing the host's
/// memory: steps of up to it keep the graph they had.
pub(crate) const QSA_SCORE_CHUNK: usize = 4096;

/// Tokens a [`QSA_SCORE_CHUNK`] chunk starts on a multiple of: the scores kernel's tile of
/// tokens ([`qsa_attn::scores_exact`]), so every chunk's tiles hold the same tokens as the
/// whole step's would.
pub(crate) const QSA_SCORE_ALIGN: usize = 64;

/// The chunks `(first, count)` a group of `n_tok` tokens scores its pools in
/// ([`QSA_SCORE_CHUNK`]), in order: one chunk up to it, else `ceil(n_tok / QSA_SCORE_CHUNK)`
/// chunks of the same multiple of [`QSA_SCORE_ALIGN`] tokens but the last, which is no bigger
/// (so the later chunks' scores fit in the first's memory). Up to 64K-token steps every chunk
/// holds over 1,000 tokens.
pub(crate) fn qsa_score_chunks(n_tok: usize) -> Vec<(usize, usize)> {
    if n_tok <= QSA_SCORE_CHUNK {
        return vec![(0, n_tok)];
    }
    let n = n_tok.div_ceil(QSA_SCORE_CHUNK);
    let size = n_tok.div_ceil(n).next_multiple_of(QSA_SCORE_ALIGN);
    if size * (n - 1) >= n_tok {
        // Too many chunks for the alignment to leave the last any tokens (not at any step
        // size a load allows): even chunks, the first ones a token bigger.
        let (size, more) = (n_tok / n, n_tok % n);
        let mut first = 0;
        return (0..n)
            .map(|i| {
                let count = size + usize::from(i < more);
                first += count;
                (first - count, count)
            })
            .collect();
    }
    (0..n)
        .map(|i| (i * size, size.min(n_tok - i * size)))
        .collect()
}

/// `legion serve --qsa-pool-pad-steps` (#858; 0, the default: off): decode and verify steps of
/// several sequences pad their listed pools to cover at least this many steps' growth. A step
/// of `t` tokens completes up to `t / kpool` pools, so at 64 pools a 16-sequence verify step
/// (48 tokens) changes shape every ~5 steps, and every change rebuilds the stages' graphs and
/// captures and instantiates their CUDA graphs again.
static STEP_POOL_STEPS: AtomicUsize = AtomicUsize::new(0);

/// Sets [`STEP_POOL_STEPS`] for graphs built from now on (0: off).
pub fn set_step_pool_steps(steps: usize) {
    STEP_POOL_STEPS.store(steps, Ordering::Relaxed);
}

/// qwen4exp's pools a group lists: [`pools_listed`], except that with `steps` > 0 a decode or
/// verify step (a verify group, or at most `kpool` tokens a sequence) pads to a power of two of at least `steps`
/// steps' new pools (at most [`PROMPT_POOL_PAD`]). One sequence keeps 64 at up to 64 steps (a
/// verify step of up to 4 tokens: 64 × 4 / 4 pools), so single-user decode lists what it did.
/// The padding is masked, so only the shape moves, not the bits: each pool's score depends on
/// its own key alone, the extra pools score -inf at the end of the listing, the selection keeps
/// the finite-scored picks only (sorted by position, ties at `top_k`'s threshold going to the
/// lowest index), and the attention splits a token's selection by its count, not by the row's
/// capacity. The price is scoring the extra pools.
pub(crate) fn step_pools_listed(g: &Group<'_>, kpool: usize, steps: usize) -> usize {
    let n = pools_listed(g, kpool);
    let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
    if kpool == 0 || steps == 0 || (n_tok > kpool && !g.verify) {
        return n;
    }
    let pad = (steps * g.seqs.len() * n_tok / kpool)
        .next_power_of_two()
        .clamp(64, PROMPT_POOL_PAD);
    if pad <= 64 {
        return n;
    }
    let real: usize = g
        .seqs
        .iter()
        .map(|s| (s.n_past + s.tokens.len()) / kpool)
        .sum();
    (real + 1).div_ceil(pad).max(1) * pad
}

/// [`Qwen4Params::group_depth`] for passes of `pass_r` positions: the passes of `pass_r` the
/// prompt attention of `g` needs at its deepest position (at least 1), 0 for a group of at most
/// [`qsa_attn::DECODE_TOKENS`] tokens (decode and verify kernels) or with the passes off.
pub(crate) fn pass_depth(g: &Group<'_>, pass_r: i32) -> usize {
    let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
    if pass_r <= 0 || (n_tok * g.seqs.len()) as i64 <= qsa_attn::DECODE_TOKENS {
        return 0;
    }
    let end = g.seqs.iter().map(|s| s.n_past + n_tok).max().unwrap_or(0);
    end.div_ceil(pass_r as usize).max(1)
}

/// Pool keys a group computes: the pools its tokens complete, padded to a bound that only
/// depends on the group's shape for decode and verify steps (`ceil(n_tok / kpool)` per
/// sequence), so a kept graph fits the next steps too.
pub(crate) fn pools_new(g: &Group<'_>, kpool: usize) -> usize {
    if kpool == 0 {
        return 0;
    }
    let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
    let real: usize = g
        .seqs
        .iter()
        .map(|s| (s.n_past + n_tok) / kpool - s.n_past / kpool)
        .sum();
    let bound = g.seqs.len() * n_tok.div_ceil(kpool);
    if n_tok <= kpool && bound < QSA_SCRATCH {
        bound
    } else {
        real.max(1)
    }
}

/// qwen4exp's pool keys a group computes: [`pools_new`], except that a verify group pads to the
/// same shape-only bound (`ceil(n_tok / kpool)` per sequence) when it has more than `kpool`
/// tokens a sequence too (#836). A 16-sequence MTP verify step of 9 rows completes 32-41 pools,
/// a different count almost every step, and each count was a new kept graph: built again
/// (~5 ms of host time before its first kernel on the GB10) and run without its CUDA graphs.
/// The padding goes to scratch rows of its own and each pool key is computed from its own
/// members alone (one block per key in `pool_key`, row-wise ops in the chain), so only the
/// shape moves, not the bits.
pub(crate) fn step_pools_new(g: &Group<'_>, kpool: usize) -> usize {
    let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
    if kpool == 0 || !g.verify || n_tok <= kpool {
        return pools_new(g, kpool);
    }
    let bound = g.seqs.len() * n_tok.div_ceil(kpool);
    if bound < QSA_SCRATCH {
        bound
    } else {
        pools_new(g, kpool)
    }
}

/// The layer whose block input a draft model's capture of layer `il` (of `n_layer`) is: the
/// next one (vLLM's `block_input` tap at aux layer `il + 1`, #1373), `None` for the last
/// layer (the final mixer's output). `LEGION_DEBUG_QWEN4_TAP_OWN=1`: layer `il`'s own block
/// input (a probe of the tap's offset).
fn tap_block(il: usize, n_layer: usize) -> Option<usize> {
    static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OWN.get_or_init(|| std::env::var("LEGION_DEBUG_QWEN4_TAP_OWN").is_ok_and(|v| v == "1")) {
        return Some(il);
    }
    (il + 1 < n_layer).then_some(il + 1)
}

/// Whether `--tp-overlap` may run a step's split layers in two micro-batches with this
/// rank's draft-model `taps` requested, `draft_taps` telling whether any rank's steps capture
/// them ([`crate::tp_net::micro::draft_taps`]): only when neither does, as the micro-batched
/// layers do not hand their block inputs out (#1373). Without `--tp-draft-split` only rank 0
/// holds the draft model and requests taps, so its own `taps` alone would split the
/// followers' steps but not rank 0's and the ranks' exchanges would differ; `draft_taps`
/// comes from the config every rank shares, so every rank makes the same choice. Steps of
/// servers without a block drafter (MTP's capture, plain steps) keep the micro-batches.
fn micro_with_taps(taps: &[usize], draft_taps: bool) -> bool {
    taps.is_empty() && !draft_taps
}

/// The per-layer embedding's conv history at a prompt group's captures
/// ([`crate::model::core::capture`]): the `hist` inputs of `x` (`[width, n_tok, ..]`) before
/// each, into its saved slot.
fn ple_captures<'a>(
    pass: &Pass<'a>,
    il: usize,
    sh: &crate::model::core::GroupShape,
    x: Tensor<'a>,
    hist: i64,
) {
    for c in &sh.captures {
        let saved = pass
            .saved
            .expect("a step with captures has the saved states");
        let to = saved.ple_slots(pass.ctx, il, c.saved, 1);
        crate::model::core::capture::history(pass.ctx, &pass.graph, x, c.at, hist, to);
    }
}

/// The history the next step starts from, out of the token-major window `padded` of a
/// one-token step: its last `hist` positions, back to `state`.
fn ple_keep_history<'a>(
    ctx: &'a Context,
    graph: &std::cell::RefCell<Graph<'a>>,
    padded: Tensor<'a>,
    state: Tensor<'a>,
    nt: i64,
    ple: &PleParams,
) {
    let [_, width, ns, _] = padded.ne();
    let pnb = padded.nb();
    let kept = ctx.view_3d(
        padded,
        [ple.history(), width, ns],
        [pnb[1], pnb[2]],
        nt as usize * padded.element_size(),
    );
    graph.borrow_mut().expand(ctx.cpy(kept, state));
}

/// The per-layer embedding's causal conv over a token-major window `padded` (`[hist + n_tok,
/// width, n_seqs]`, the history then the step's tokens), as verify groups and one-token steps
/// take it: `[width, n_tok * n_seqs]`.
fn ple_conv_time_major<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    padded: Tensor<'a>,
    nt: i64,
    ple: &PleParams,
) -> Tensor<'a> {
    let (kern, dil, hist) = (ple.conv_kernel, ple.ngram as i64, ple.history());
    let [_, width, ns, _] = padded.ne();
    let pnb = padded.nb();
    let es = padded.element_size();
    let window = |start: i64, len: i64| {
        ctx.view_3d(
            padded,
            [len, width, ns],
            [pnb[1], pnb[2]],
            start as usize * es,
        )
    };
    let mut conv: Option<Tensor<'a>> = None;
    for k in 0..kern {
        let start = hist - (kern - 1 - k) * dil;
        let shifted = ctx.cont(ctx.transpose(window(start, nt)));
        let term = ctx.mul(shifted, ple_conv_tap(ctx, w, k, width));
        conv = Some(match conv {
            Some(c) => ctx.add(c, term),
            None => term,
        });
    }
    ctx.reshape_2d(conv.expect("kernel size >= 1"), width, nt * ns)
}

/// Tap `k` of the per-layer embedding's depthwise conv weight `w` as an F32 row of `width`.
/// Whether [`Model::ple_ops`] said why it does not take a prompt step (once per process).
static PLE_OPS_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the MTP head said why its prompt take-ins keep ggml's input chain
/// ([`mtp_in`]; once per process).
static MTP_IN_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the MTP head said why its input op writes F32 for `eh_proj` rather than MMQ's
/// blocks ([`mtp_in::input_q8`]; once per process).
static MTP_IN_Q8_OFF: AtomicBool = AtomicBool::new(false);

/// Logs once (per `flag`) that `what` is off for prompt steps, and `why`.
fn off_once(flag: &AtomicBool, what: &str, why: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        tracing::info!("{what} off for prompt steps, ggml's chain instead: {why}");
    }
}

fn ple_conv_tap<'a>(ctx: &'a Context, w: Tensor<'a>, k: i64, width: i64) -> Tensor<'a> {
    ple_conv_tap_named(ctx, w, k, width, None)
}

/// [`ple_conv_tap`], its view of `w` named `name`.
fn ple_conv_tap_named<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    k: i64,
    width: i64,
    name: Option<&str>,
) -> Tensor<'a> {
    let wk = ctx.view_2d(w, [1, width], w.nb()[1], k as usize * w.nb()[0]);
    let wk = name.map_or(wk, |name| wk.named(name));
    let wk = ctx.cont_2d(wk, width, 1);
    if wk.ty() != types::F32 {
        ctx.cast(wk, types::F32)
    } else {
        wk
    }
}

/// The per-layer embedding's causal conv for a prompt chunk (a group of more than one token
/// that is not a verify): the history and `x` (`[width, n_tok, n_seqs]`) side by side in token
/// order, each tap a strided view of them at its shift; the history the next step starts from
/// goes back to `state` (`[hist, width, n_seqs]`). The products and their sums are
/// [`ple_conv_time_major`]'s, in the same order: only the copies differ. The token-major
/// window copies the chunk transposed into it and back once per tap, for a 4,096-token chunk
/// five copies of 160 MiB on qwen4exp's first pipeline stage, the slowest stage of a long
/// prompt (#462). `mark`: the history's copy and the first tap's view are named for the PLE
/// ops' rewrite ([`ple_fused::rewrite`]).
fn ple_conv_rows<'a>(
    ctx: &'a Context,
    graph: &std::cell::RefCell<Graph<'a>>,
    w: Tensor<'a>,
    state: Tensor<'a>,
    x: Tensor<'a>,
    ple: &PleParams,
    mark: bool,
) -> Tensor<'a> {
    let (kern, dil, hist) = (ple.conv_kernel, ple.ngram as i64, ple.history());
    let [width, nt, ns, _] = x.ne();
    let past = ctx.cont(ctx.transpose(state));
    let padded = ctx.concat(past, x, 1);
    let nb = padded.nb();
    let window = |start: i64, len: i64| {
        ctx.view_3d(
            padded,
            [width, len, ns],
            [nb[1], nb[2]],
            start as usize * nb[1],
        )
    };
    let keep = ctx.cpy(ctx.transpose(window(nt, hist)), state);
    let keep = if mark {
        keep.named(ple_fused::rewrite::KEEP)
    } else {
        keep
    };
    graph.borrow_mut().expand(keep);
    let mut conv: Option<Tensor<'a>> = None;
    for k in 0..kern {
        let start = hist - (kern - 1 - k) * dil;
        let name = (mark && k == 0).then_some(ple_fused::rewrite::TAP);
        let term = ctx.mul(
            window(start, nt),
            ple_conv_tap_named(ctx, w, k, width, name),
        );
        conv = Some(match conv {
            Some(c) => ctx.add(c, term),
            None => term,
        });
    }
    ctx.reshape_2d(conv.expect("kernel size >= 1"), width, nt * ns)
}

/// A group's sparse-attention tables, filled each step (the listed pools' on the device where
/// the sink can, [`pools`]). Positions in `pool_idxs`
/// and `tail_idxs` are in the sequence's attention span (its position), cells elsewhere are
/// rows of the indexer cache.
#[derive(Clone, Copy)]
pub(crate) struct QsaInputs<'a> {
    /// I32 `[n_pool]`: the cell holding each listed pool's key (its last member's).
    pub(crate) pool_cells: Tensor<'a>,
    /// I32 `[kpool, n_pool]`: each pool's member positions (`n_kv` for padding).
    pub(crate) pool_idxs: Tensor<'a>,
    /// I32 `[2, tokens]`: the listed pools the token sees, `first..end` (the indexer's mask is
    /// built from it on the device, see [`qsa_attn::pool_mask`]).
    pub(crate) pool_vis: Tensor<'a>,
    /// I32 `[kpool - 1, tokens]`: the token's own incomplete pool, itself first (`n_kv` past
    /// its start).
    pub(crate) tail_idxs: Tensor<'a>,
    /// I32 `[kpool × n_new]`: member cells of the pools to compute.
    pub(crate) new_idxs: Tensor<'a>,
    /// I64 `[n_new]`: the cell each computed pool key goes to.
    pub(crate) new_rep: Tensor<'a>,
    /// I32 `[4 × n_new]`: rotary position of each computed pool (its first member's), per
    /// section.
    pub(crate) new_pos: Tensor<'a>,
    /// F32 `[n_pool]`: a tie-break added to every listed pool's score, `index in its sequence
    /// × 1e-30` (0 for padding). The scores are sums of rectified head scores, so a pool
    /// scores exactly 0 whenever all its heads do, and `top_k` (a partial sort) breaks ties by
    /// where the pools sit in the listing: which of several zero-score pools a token attends
    /// to would depend on what else is in the batch. The bias makes the most recent of tied
    /// pools win, the same in every batch; it is far below any nonzero score's rounding step,
    /// so untied rankings stay as llama.cpp's.
    pub(crate) pool_bias: Tensor<'a>,
}

impl<'a> QsaInputs<'a> {
    pub(crate) fn new(ctx: &'a Context, kpool: usize, g: &GroupShape, i: usize) -> Self {
        let kpool = kpool as i64;
        let ng = g.tokens() as i64;
        let (n_pool, n_new) = (g.n_pool as i64, g.n_new as i64);
        let input = |ty, ne: &[i64], name: &str| {
            ctx.new_tensor(ty, ne)
                .named(&format!("{name}-{i}"))
                .as_input()
        };
        Self {
            pool_cells: input(types::I32, &[n_pool], "qsa_pool_cells"),
            pool_idxs: input(types::I32, &[kpool, n_pool], "qsa_pool_idxs"),
            pool_vis: input(types::I32, &[2, ng], "qsa_pool_vis"),
            tail_idxs: input(types::I32, &[kpool - 1, ng], "qsa_tail_idxs"),
            new_idxs: input(types::I32, &[kpool * n_new], "qsa_new_idxs"),
            new_rep: input(types::I64, &[n_new], "qsa_new_rep"),
            new_pos: input(types::I32, &[4 * n_new], "qsa_new_pos"),
            pool_bias: input(types::F32, &[n_pool], "qsa_pool_bias"),
        }
    }

    pub(crate) fn list(&self) -> [Tensor<'a>; 8] {
        [
            self.pool_cells,
            self.pool_idxs,
            self.pool_vis,
            self.tail_idxs,
            self.new_idxs,
            self.new_rep,
            self.new_pos,
            self.pool_bias,
        ]
    }

    /// A group's tables from its inputs in [`Self::list`]'s order.
    pub(crate) fn from_slice(t: &[Tensor<'a>]) -> Self {
        let mut it = t.iter().copied();
        let mut next = || it.next().expect("eight sparse-attention tables");
        Self {
            pool_cells: next(),
            pool_idxs: next(),
            pool_vis: next(),
            tail_idxs: next(),
            new_idxs: next(),
            new_rep: next(),
            new_pos: next(),
            pool_bias: next(),
        }
    }

    /// Fills the tables of group `g` (shape `sh`) of a step.
    pub(crate) fn fill(
        &self,
        kpool: usize,
        g: &Group<'_>,
        sh: &GroupShape,
        kv: &KvPool,
        sink: &mut dyn InputSink,
    ) {
        let block = crate::model::core::KV_BLOCK;
        // Past every key: the span's end for the gather path, which drops it through the
        // mask's dump rows; anything past the token for the paged op.
        let sentinel = if sh.n_kv > 0 {
            sh.n_kv as i32
        } else {
            i32::MAX
        };
        let cell =
            |blocks: &[u32], p: usize| (blocks[p / block] as usize * block + p % block) as i32;
        let mut new_idxs = Vec::with_capacity(sh.n_new * kpool);
        let mut new_rep: Vec<i64> = Vec::with_capacity(sh.n_new);
        // Each computed pool's rotary position: its first member's, per section.
        let mut new_first: Vec<[i32; 4]> = Vec::with_capacity(sh.n_new);
        // Per sequence: its first listed pool; and its listed pools (all its complete ones).
        let mut first_pool = Vec::with_capacity(g.seqs.len());
        let mut listed = Vec::with_capacity(g.seqs.len());
        let mut n_listed = 0;
        for s in &g.seqs {
            first_pool.push(n_listed);
            let end = s.n_past + sh.n_tok;
            listed.push(PoolSeq {
                blocks: s.blocks,
                n_pools: end / kpool,
            });
            n_listed += end / kpool;
            // The pools the step completes: those whose last member is at or past n_past.
            for b in (s.n_past + 1).saturating_sub(kpool) / kpool..end / kpool {
                let last = b * kpool + kpool - 1;
                if last >= s.n_past {
                    new_idxs.extend((0..kpool).map(|k| cell(s.blocks, b * kpool + k)));
                    new_rep.push(cell(s.blocks, last) as i64);
                    new_first.push(pool_rope(s.media, b * kpool));
                }
            }
        }
        assert!(n_listed < sh.n_pool && new_rep.len() <= sh.n_new);
        // Padding: listed pools read a scratch row (finite, never scored: masked); pool keys
        // to compute go to scratch rows of their own (so no two entries write one row).
        let pad = kv.scratch_cell(0) as i32;
        // The listed pools' tables: built on the device from the block tables where the sink
        // can (#1247), else here; the same bytes either way.
        let tables = PoolTables {
            cells: self.pool_cells,
            idxs: self.pool_idxs,
            bias: self.pool_bias,
            kpool,
            block,
            sentinel,
            pad,
            seqs: &listed,
        };
        if !sink.pools(&tables) {
            let (pool_cells, pool_idxs, pool_bias) =
                pools::host(&listed, kpool, block, sh.n_pool, sentinel, pad);
            sink.f32(self.pool_bias, &pool_bias);
            sink.i32(self.pool_cells, &pool_cells);
            sink.i32(self.pool_idxs, &pool_idxs);
        }
        let n_pad = sh.n_new - new_rep.len();
        assert!(n_pad < QSA_SCRATCH, "too many padded pool updates");
        for j in 0..n_pad {
            let c = kv.scratch_cell(j + 1);
            new_idxs.extend(std::iter::repeat_n(c as i32, kpool));
            new_rep.push(c as i64);
            new_first.push([0; 4]);
        }
        let mut new_pos = Vec::with_capacity(4 * sh.n_new);
        for k in 0..4 {
            new_pos.extend(new_first.iter().map(|r| r[k]));
        }

        let mut vis = Vec::with_capacity(2 * sh.tokens());
        let mut tail = Vec::with_capacity((kpool - 1) * sh.tokens());
        for (si, s) in g.seqs.iter().enumerate() {
            for t in 0..sh.n_tok {
                let p = s.n_past + t;
                // Pools ending at or before the token.
                let visible = (p + 1) / kpool;
                let p0 = first_pool[si];
                vis.extend([p0 as i32, (p0 + visible) as i32]);
                let n_tail = (p + 1) % kpool;
                tail.extend((0..kpool - 1).map(
                    |k| {
                        if k < n_tail { (p - k) as i32 } else { sentinel }
                    },
                ));
            }
        }
        let bytes = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        sink.bytes(self.pool_vis, &bytes(&vis));
        sink.bytes(self.tail_idxs, &bytes(&tail));
        sink.bytes(self.new_idxs, &bytes(&new_idxs));
        sink.bytes(
            self.new_rep,
            &new_rep
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        sink.bytes(self.new_pos, &bytes(&new_pos));
    }
}

impl Model {
    /// Mixes the `hc` streams of `x` (`[n_embd, hc, n]`) into one block input `[n_embd, n]`
    /// with the weights `{prefix}_{norm,down,up}` and, if `{prefix}_inject` is given, also
    /// returns the per-stream weights `[hc, n]` for [`Self::hc_combine`]. `fused` uses ggml's
    /// gated hc_pre op, as llama.cpp does for every layer's mixer but not the final one.
    fn hc_mix<'a>(
        &'a self,
        ctx: &'a Context,
        x: Tensor<'a>,
        prefix: &str,
        inject: bool,
        fused: bool,
    ) -> Result<(Tensor<'a>, Option<Tensor<'a>>), ModelError> {
        let hp = &self.hp;
        let hc = &self.qwen4().hc;
        let (e, n) = (hp.n_embd, x.ne()[2]);
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        // Small steps on a GPU: the whole mixer as one op (see [`hc`]).
        if fused {
            let (norm, down, up) = (w("norm")?, w("down")?, w("up")?);
            let inj = if inject { Some(w("inject")?) } else { None };
            if hc::fits(x, norm, down, up, inj) {
                return Ok(hc::mix(ctx, x, norm, down, up, inj, hp.rms_eps));
            }
        }
        // Grouped RMS norm: each stream normed on its own, one gamma per stream; with the
        // inject weights (the per-stream weights of hc_combine) in the same pass.
        // (The MTP head may store its weights quantized: ggml's chain takes them.)
        // On a GPU, not for steps of the small-step op's size: it takes them when it fits the
        // weights, and where it does not (BF16 mixer weights without --hc-mix-bf16, with
        // --hc-inject-f32), the
        // fused norm's one block per token is slower than ggml's chain.
        let small_gpu_step = !w("norm")?.is_host() && n <= hc::MAX_TOKENS;
        let fused_norm = inject
            && !small_gpu_step
            && hc.n <= hc_norm::HC_NORM_MAX
            && w("norm")?.ty() == types::F32
            && w("inject")?.ty() == types::F32;
        let (xn, inject) = if fused_norm {
            let x = if x.nb()[1] == e as usize * 4 {
                x
            } else {
                ctx.cont(x)
            };
            let (xn, inj) = hc_norm::hc_norm(ctx, x, w("norm")?, w("inject")?, hp.rms_eps);
            (xn, Some(inj))
        } else {
            // 1-8 tokens on a GB10 or an RTX 40, Q8_0 mixer weights: Legion's matvecs, ggml's
            // bits (#1228, #1371).
            let mv1 = self.hc_mv1_weight(prefix, inject, e * hc.n, n)?;
            let on_gpu = hc_chain::on_gpu(w("norm")?);
            // On a GPU one Legion op, ggml's bits (#836); for those matvecs it also writes the
            // normed streams' Q8_1 blocks they read (no quantize launch of their own).
            let xn = if mv1.is_some() && hc_chain::rms_mul_q8_fits(x, w("norm")?, on_gpu) {
                hc_chain::rms_mul_q8(ctx, x, w("norm")?, hp.rms_eps)
            } else {
                let xn = if hc_chain::rms_mul_fits(x, w("norm")?, on_gpu) {
                    hc_chain::rms_mul(ctx, x, w("norm")?, hp.rms_eps)
                } else {
                    ctx.mul(
                        ctx.rms_norm(x, hp.rms_eps),
                        ctx.reshape_2d(w("norm")?, e, hc.n),
                    )
                };
                ctx.reshape_2d(xn, e * hc.n, n)
            };
            if let Some(wd) = mv1
                && hc_mv1::down_fits(wd, w("down")?.ne()[1], xn)
            {
                return self.hc_mix_mv1(ctx, xn, wd, prefix, inject, fused);
            }
            // A GGUF's merged `hc_*_down_inject` (#1228): the down and inject matmuls as the one
            // matmul of the weight they were split from, each part's rows with its own bits.
            // (Not where ggml's chain would read the parts' strided rows, `--hc-chain-ggml`.)
            if inject
                && hc_chain::takes_merged(hc_chain::on_gpu(w("up")?), n)
                && let Some(&[lo, inj]) = self
                    .mm_merged(ctx, &[w("down")?, w("inject")?], xn, None)
                    .as_deref()
            {
                let mixed = self.hc_mix_tail(ctx, xn, Some(lo), prefix, fused, n)?;
                return Ok((mixed, Some(inj)));
            }
            let inject = if inject {
                Some(ctx.mul_mat(w("inject")?, xn))
            } else {
                None
            };
            (xn, inject)
        };
        Ok((self.hc_mix_tail(ctx, xn, None, prefix, fused, n)?, inject))
    }

    /// The weight [`Self::hc_mix_mv1`] reads for the mixer `prefix` at a step of `n` tokens of
    /// `k` normed values each, if it takes the step (#1228): [`hc_mv1`]'s ops on (a GB10 or an
    /// RTX 40, 1 to
    /// [`hc_mv1::MAX_TOKENS`] tokens), the Q8_0 down weight, or with `inject` the merged
    /// `hc_*_down_inject` weight a GGUF stored (down rows first), in shapes the ops take.
    fn hc_mv1_weight<'a>(
        &'a self,
        prefix: &str,
        inject: bool,
        k: i64,
        n: i64,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        // Not with `--hc-chain-ggml`: the down op applies the gate's scale and SiLU itself, and
        // that switch asks for ggml's.
        if !hc_mv1::enabled() || !hc_chain::on() || !(1..=hc_mv1::MAX_TOKENS).contains(&n) {
            return Ok(None);
        }
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        let down = w("down")?;
        let wd = if inject {
            match self.merged_weight(&[down, w("inject")?]) {
                Some(j) => j,
                None => return Ok(None),
            }
        } else {
            down
        };
        Ok(hc_mv1::down_fits_shape(wd, down.ne()[1], k, n).then_some(wd))
    }

    /// The mixer after its norm at a step of 1 to [`hc_mv1::MAX_TOKENS`] tokens on a GB10 or an
    /// RTX 40 with
    /// Q8_0 weights, on [`hc_mv1`]'s ops (#1228): the down projection by `wd`
    /// ([`Self::hc_mv1_weight`]) with the gate's activation (and a GGUF's merged inject rows) as
    /// one matvec, then the up projection and the gated mix as one where they fit. `(mixed,
    /// inject)` as [`Self::hc_mix`].
    fn hc_mix_mv1<'a>(
        &'a self,
        ctx: &'a Context,
        xn: Tensor<'a>,
        wd: Tensor<'a>,
        prefix: &str,
        inject: bool,
        fused: bool,
    ) -> Result<(Tensor<'a>, Option<Tensor<'a>>), ModelError> {
        let hc = self.qwen4().hc.n;
        let n = xn.ne()[1];
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        let up = w("up")?;
        let rank = w("down")?.ne()[1];
        let scale = 1.0 / hc as f32;
        let r = hc_mv1::down(ctx, wd, xn, rank, scale);
        let (rows, nb1) = (wd.ne()[1], r.nb()[1]);
        let lo = ctx.view_2d(r, [rank, n], nb1, 0);
        let inj = inject.then(|| ctx.view_2d(r, [rows - rank, n], nb1, rank as usize * 4));
        let mixed = if fused && hc_mv1::up_mix_fits(up, lo, xn, hc) {
            // Where the block input's Q8_0 matvecs read the mixer's Q8_1 blocks, the up-mix
            // writes them (#1371): no quantize launch after it.
            let q8 = crate::model::core::q8_group::enabled()
                && crate::model::core::q8_group::part(
                    "qwen4exp",
                    crate::model::core::q8_group::PART_HC,
                );
            hc_mv1::up_mix(ctx, up, lo, xn, hc, scale, q8)
        } else {
            self.hc_mix_up(ctx, xn, lo, prefix, fused, n)?
        };
        Ok((mixed, inj))
    }

    /// The mixer after its norm: from the normed streams `xn` (`[n_embd · hc, n]`), the
    /// low-rank gate and the gated mix of the streams into `[n_embd, n]`. `lo`: the down
    /// projection `mul_mat(down, xn)` if the caller has it from [`hc_norm::hc_post_norm`]'s
    /// extra outputs, the same bits (on a V100 the F16 GEMM from its F16 `xn` and weights,
    /// [`hc_norm::xn16_fits`]; on a GB10 MMQ from its quantized `xn`, [`mmq_preq::fits`]).
    fn hc_mix_tail<'a>(
        &'a self,
        ctx: &'a Context,
        xn: Tensor<'a>,
        lo: Option<Tensor<'a>>,
        prefix: &str,
        fused: bool,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let hc = &self.qwen4().hc;
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        let scale = 1.0 / hc.n as f32;
        // `--hc-fp8` (#1375): steps of 1-8 tokens that read the dense copies run the whole
        // mixer after its norm on the FP8 copies of its down and up matrices, one op.
        if lo.is_none()
            && let Some(down) = self.mixer_twin(&format!("{prefix}_down.weight"))
            && let Some(up) = self.mixer_twin(&format!("{prefix}_up.weight"))
            && hc_fp8::fits(down, up, xn, hc.n)
        {
            return Ok(hc_fp8::mix(ctx, down, up, xn, hc.n, scale));
        }
        let lo = match lo {
            Some(lo) => hc_chain::lo_act(ctx, lo, scale, hc_chain::on_gpu(w("up")?)),
            // Steps of 2-16 tokens on a GB10: Legion's dense matvec, ggml's bits (#860), with
            // the gate's scale and SiLU in its epilogue where `lo_act` would run that kernel:
            // its bits, one launch per mixer less (#1375).
            None if dense_mv::takes_small(&[w("down")?], xn)
                && w("down")?.ty() == types::BF16
                && dense_mv::chain_count(&[w("down")?], xn) == Some(0)
                && hc_chain::lo_act_on_gpu(hc_chain::on_gpu(w("up")?)) =>
            {
                dense_mv::mul_mat_act(ctx, w("down")?, xn, scale)
            }
            None if dense_mv::takes_small(&[w("down")?], xn) => {
                let lo = dense_mv::mul_mat(ctx, &[w("down")?], xn)[0];
                hc_chain::lo_act(ctx, lo, scale, hc_chain::on_gpu(w("up")?))
            }
            // Steps of 9-255 tokens of Q8_0 on a GB10: ggml's MMQ bits, no fixup launch (#836).
            None if q8_mmq::takes(w("down")?, xn) => {
                let lo = q8_mmq::mul_mat(ctx, w("down")?, xn);
                hc_chain::lo_act(ctx, lo, scale, hc_chain::on_gpu(w("up")?))
            }
            None => hc_chain::lo_act(
                ctx,
                ctx.mul_mat(w("down")?, xn),
                scale,
                hc_chain::on_gpu(w("up")?),
            ),
        };
        self.hc_mix_up(ctx, xn, lo, prefix, fused, n)
    }

    /// The mixer after its low-rank gate's activation `lo` (`silu(down · xn / hc)`): the up
    /// projection and the gated mix of the streams `xn` into `[n_embd, n]`.
    fn hc_mix_up<'a>(
        &'a self,
        ctx: &'a Context,
        xn: Tensor<'a>,
        lo: Tensor<'a>,
        prefix: &str,
        fused: bool,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let hc = &self.qwen4().hc;
        let e = self.hp.n_embd;
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        // On a GB10, the up matmul and the gated mix as one op: ggml's bits (#526).
        if fused && hc_up_mix::fits(w("up")?, lo, xn, hc.n) {
            let mixed = hc_up_mix::up_mix(ctx, w("up")?, lo, xn, hc.n, 1.0 / hc.n as f32);
            return Ok(mixed);
        }
        let gate = if q8_mmq::takes(w("up")?, lo) {
            q8_mmq::mul_mat(ctx, w("up")?, lo)
        } else {
            ctx.mul_mat(w("up")?, lo)
        };
        let mixed = if fused {
            let (x3, g3) = (
                ctx.reshape_3d(xn, e, hc.n, n),
                ctx.reshape_3d(gate, e, hc.n, n),
            );
            // On a GPU, ggml's gated hc_pre as Legion's op: the same bits (#836).
            if hc_mix16::pre_fits(x3, g3, !w("up")?.is_host()) {
                hc_mix16::hc_pre(ctx, x3, g3, 1.0 / hc.n as f32)
            } else {
                ctx.hc_pre_gated(x3, g3, 1.0 / hc.n as f32)
            }
        } else {
            let gated = ctx.reshape_3d(ctx.mul(xn, ctx.sigmoid(gate)), e, hc.n, n);
            let row = gated.nb()[1];
            let stream = |c: usize| ctx.view_2d(gated, [e, n], row * hc.n as usize, c * row);
            let mut m = ctx.cont(stream(0));
            for c in 1..hc.n as usize {
                m = ctx.add(m, stream(c));
            }
            ctx.scale(m, 1.0 / hc.n as f32)
        };
        Ok(mixed)
    }

    /// [`Self::hc_combine`] of `pending` (the previous block's output and inject, if any) into
    /// the streams `res`, then the `prefix` mixer with its inject: `(streams, mixed, inject)`.
    /// On a GPU, in a small step, one op does both (see [`hc`]). `bf16`: the step may keep the
    /// streams in BF16 ([`set_hc_bf16`], #1183; a prompt-only pass).
    fn hc_mix_after<'a>(
        &'a self,
        ctx: &'a Context,
        res: Tensor<'a>,
        pending: Option<(Tensor<'a>, Tensor<'a>)>,
        prefix: &str,
        bf16: bool,
    ) -> Result<(Tensor<'a>, Tensor<'a>, Tensor<'a>), ModelError> {
        let w = |s: &str| self.w(&format!("{prefix}_{s}.weight"));
        let (norm, down, up, inj) = (w("norm")?, w("down")?, w("up")?, w("inject")?);
        let rows_ok = |t: Tensor<'_>| t.ty() == types::F32 && t.nb()[0] == 4;
        // BF16 streams (`--hc-streams-bf16`, #826) only go into the rebuilt combine-and-norm
        // below; every other path gets them as F32.
        let f32_streams = |r: Tensor<'a>| {
            if r.ty() == types::BF16 {
                ctx.cast(r, types::F32)
            } else {
                r
            }
        };
        // (hc::fits takes F32 streams only; BF16 ones, from prompt steps, go on below.)
        if hc::fits(res, norm, down, up, Some(inj))
            && pending.is_none_or(|(o, i)| rows_ok(o) && rows_ok(i))
        {
            let (mixed, inject, res) = hc::combine_mix(
                ctx,
                res,
                pending,
                norm,
                down,
                up,
                Some(inj),
                self.hp.rms_eps,
            );
            return Ok((res, mixed, inject.expect("inject")));
        }
        // A prompt step: the combine and the mixer's norm in one pass over the streams.
        if let Some((out, inject)) = pending
            && self.post_norm_fits(res, out, inject, norm, inj)
        {
            let n = res.ne()[2];
            // V100, Q8_0 mixers: xn and the weight as F16; sm_80+, BF16 mixers (the NVFP4
            // checkpoints): xn as BF16 (#469). For ggml-cuda's own cuBLAS GEMM either way.
            let f16 = (hc_norm::xn16_fits(down, n) || hc_norm::xnb_fits(down, n)).then_some(down);
            // On a GB10, the down matmul's input quantized for ggml's MMQ by the same kernel
            // (#363).
            let quant =
                f16.is_none() && mmq_preq::fits(down, n) && (res.ne()[0] * res.ne()[1]) % 512 == 0;
            // And the up matmul and mix as one op that rebuilds xn from the streams and their
            // norm scales, so the norm does not write xn (#526).
            let hc_n = self.qwen4().hc.n;
            if quant
                && hc_up_mix::rebuild()
                && hc_up_mix::fits_up(up, n, hc_n)
                && hc_norm::rebuild_fits(res.ne()[0] * res.ne()[1], hc_n, n)
            {
                let bf16 = hc_norm::streams_bf16_fits(res, inj);
                let res = if bf16 { res } else { f32_streams(res) };
                let p = hc_norm::hc_post_norm_rebuilt(
                    ctx,
                    res,
                    out,
                    inject,
                    norm,
                    inj,
                    self.hp.rms_eps,
                    bf16,
                );
                let lo = mmq_preq::mul_mat_cols(ctx, down, p.xq, n);
                let lo = hc_chain::lo_act(ctx, lo, 1.0 / hc_n as f32, hc_chain::on_gpu(up));
                let scale = 1.0 / hc_n as f32;
                let mixed =
                    hc_up_mix::up_mix_rebuilt(ctx, up, lo, p.res, p.scales, norm, hc_n, scale);
                return Ok((p.res, mixed, p.inject));
            }
            // The BF16 mixers' rebuilt norm below takes this step (sm_80+, the NVFP4
            // checkpoints): with `bf16` (`--hc-bf16`, #1183) it reads and writes BF16 streams.
            let xnb_rebuilt = f16.is_some_and(|d| d.ty() == types::BF16)
                && !hc_mix16::on()
                && hc_up_mix::rebuild()
                && hc_up_mix::fits_up_bf16(up, n, hc_n)
                && hc_norm::rebuild_xnb_fits(res.ne()[0], hc_n, inj.ne()[1], n);
            // (The BF16-stream kernels, `hc_post_norm_b16_kernel`, take 2560- and, #1375,
            // 2048-wide streams.)
            let streams16 = bf16 && xnb_rebuilt && hc_norm::REG_WIDTHS.contains(&res.ne()[0]);
            let res = if streams16 { res } else { f32_streams(res) };
            // On a V100, the gated mix as one op that also writes the block input as F16, the
            // operand ggml-cuda's cuBLAS GEMMs convert it to in each of its Q8_0 projections, so
            // they take it instead (#774); and, where the norm can write the streams' scales
            // instead of xn, the op rebuilds xn itself (as #526 on a GB10).
            if let Some(down) = f16
                && hc_mix16::on()
            {
                let scale = 1.0 / hc_n as f32;
                let gate = |down16: Tensor<'a>, xn16: Tensor<'a>| {
                    let lo = hc_chain::lo_act(
                        ctx,
                        ctx.mul_mat(down16, xn16),
                        scale,
                        hc_chain::on_gpu(up),
                    );
                    ctx.mul_mat(up, lo)
                };
                let [e, _, _, _] = res.ne();
                let (res, (mixed, mixed16), inject) = if hc_up_mix::rebuild()
                    && hc_norm::rebuild16_fits(e, hc_n, inj.ne()[1], n)
                {
                    let p = hc_norm::hc_post_norm_rebuilt16(
                        ctx,
                        res,
                        out,
                        inject,
                        norm,
                        inj,
                        self.hp.rms_eps,
                        down,
                    );
                    let gate = gate(p.down16, p.xn16);
                    let mix = hc_mix16::mix_rebuilt(ctx, gate, p.res, p.scales, norm, hc_n, scale);
                    (p.res, mix, p.inject)
                } else {
                    let p = hc_norm::hc_post_norm(
                        ctx,
                        res,
                        out,
                        inject,
                        norm,
                        inj,
                        self.hp.rms_eps,
                        f16,
                        false,
                    );
                    let (down16, xn16) = p.down16.zip(p.xn16).expect("the F16 copies");
                    let mix = hc_mix16::mix(ctx, gate(down16, xn16), p.xn, hc_n, scale);
                    (p.res, mix, p.inject)
                };
                ctx.set_shared_cast(mixed, types::F16, mixed16);
                return Ok((res, mixed, inject));
            }
            // sm_80+, BF16 mixers (the NVFP4 checkpoints), where the BF16 up-mix takes the step:
            // the norm writes the streams' scales and the BF16 xn, not the F32 xn, and the up-mix
            // rebuilds xn from the streams with the norm's own two rounded multiplies (#836, as
            // #526 does for Q8_0 mixers). The norm's node keeps hc_post_norm's size and layout
            // and the up-mix's nodes keep theirs, and the down matmul and the activation are the
            // ones `hc_mix_tail` makes: the same bits, 40 KB a token less written by the norm
            // and none more read by the up-mix (the streams in place of xn). `legion serve
            // --hc-xn-written` keeps xn written and read.
            if let Some(down) = f16
                && xnb_rebuilt
            {
                let scale = 1.0 / hc_n as f32;
                // With BF16 streams (`--hc-bf16`) on a GB10, the norm does not write the BF16
                // xn and the down matmul rebuilds it from the streams (#1183): xn's bits, the
                // GEMM's sums in another order than cuBLAS's.
                let [e, _, _, _] = res.ne();
                if streams16 && hc_down::takes(down, norm, [e, hc_n, n, 1]) {
                    let p = hc_norm::hc_post_norm_b16_streams(
                        ctx,
                        res,
                        out,
                        inject,
                        norm,
                        inj,
                        self.hp.rms_eps,
                        down,
                    );
                    let lo = hc_down::mul_mat(ctx, down, p.res, p.scales, norm);
                    let lo = hc_chain::lo_act(ctx, lo, scale, hc_chain::on_gpu(up));
                    let mixed =
                        hc_up_mix::up_mix_rebuilt(ctx, up, lo, p.res, p.scales, norm, hc_n, scale);
                    return Ok((p.res, mixed, p.inject));
                }
                let p = hc_norm::hc_post_norm_rebuilt_xnb(
                    ctx,
                    res,
                    out,
                    inject,
                    norm,
                    inj,
                    self.hp.rms_eps,
                    down,
                    streams16,
                );
                let lo =
                    hc_chain::lo_act(ctx, ctx.mul_mat(down, p.xnb), scale, hc_chain::on_gpu(up));
                let mixed =
                    hc_up_mix::up_mix_rebuilt(ctx, up, lo, p.res, p.scales, norm, hc_n, scale);
                return Ok((p.res, mixed, p.inject));
            }
            // sm_80+, BF16 mixers (the NVFP4 checkpoints): the norm writes the BF16 xn and the
            // streams' scales, not the F32 xn, and the gated mix rebuilds xn (#836). The down and
            // up matmuls as `hc_mix_tail` makes them, and the norm's node in hc_post_norm's
            // layout (the BF16 xn where cuBLAS reads it without the switch), so the same bits.
            // Opt-in (`--hc-mix-rebuild-bf16`): greedy output still moved in serving tests.
            if let Some(down) = f16
                && hc_mix16::rebuild_bf16()
                && down.ty() == types::BF16
                && !hc_up_mix::fits_up(up, n, hc_n)
                // The BF16 up-mix (default on) takes these steps in `hc_mix_tail`.
                && !hc_up_mix::fits_up_bf16(up, n, hc_n)
                && hc_up_mix::rebuild()
                && hc_norm::rebuild16_fits(res.ne()[0], hc_n, inj.ne()[1], n)
            {
                let scale = 1.0 / hc_n as f32;
                let p = hc_norm::hc_post_norm_rebuilt_xnb(
                    ctx,
                    res,
                    out,
                    inject,
                    norm,
                    inj,
                    self.hp.rms_eps,
                    down,
                    false,
                );
                let lo =
                    hc_chain::lo_act(ctx, ctx.mul_mat(down, p.xnb), scale, hc_chain::on_gpu(up));
                let gate = if q8_mmq::takes(up, lo) {
                    q8_mmq::mul_mat(ctx, up, lo)
                } else {
                    ctx.mul_mat(up, lo)
                };
                let mixed =
                    hc_mix16::mix_rebuilt_f32(ctx, gate, p.res, p.scales, norm, hc_n, scale);
                return Ok((p.res, mixed, p.inject));
            }
            let p = hc_norm::hc_post_norm(
                ctx,
                res,
                out,
                inject,
                norm,
                inj,
                self.hp.rms_eps,
                f16,
                quant,
            );
            let lo = match (p.down16.zip(p.xn16), p.xq, p.xnb) {
                (Some((down16, xn16)), ..) => Some(ctx.mul_mat(down16, xn16)),
                (None, Some(xq), _) => Some(mmq_preq::mul_mat(ctx, down, xq, p.xn)),
                (None, None, Some(xnb)) => Some(ctx.mul_mat(down, xnb)),
                (None, None, None) => None,
            };
            let mixed = self.hc_mix_tail(ctx, p.xn, lo, prefix, true, n)?;
            return Ok((p.res, mixed, p.inject));
        }
        let res = f32_streams(res);
        // A small step on a GPU where the small-step op does not take the mixer (BF16 mixers
        // without --hc-mix-bf16): the combine and the norm `hc_mix` makes after it as one op
        // with their bits (#1375), then the rest of `hc_mix`'s chain as it makes it.
        if let Some((out, inject)) = pending
            && res.ne()[2] <= hc::MAX_TOKENS
            && !hc::fits(res, norm, down, up, Some(inj))
            && hc_chain::rms_mul_fits(res, norm, hc_chain::on_gpu(norm))
            && hc_chain::combine_rms_fits(out, res, inject, norm, hc_chain::on_gpu(up))
        {
            let [e, hc_n, n, _] = res.ne();
            // Q8_0 mixers (the GGUF's merged down + inject) on a GB10 or an RTX 40: the op also
            // writes xn's Q8_1 blocks and Legion's mixer matvecs take the rest, as `hc_mix` runs
            // them after its own norm (#1371; ggml's bits either way).
            if let Some(wd) = self.hc_mv1_weight(prefix, true, e * hc_n, n)?
                && hc_chain::combine_rms_q8_fits(out, res, inject, norm, hc_chain::on_gpu(up))
            {
                // On an RTX 40 the combine prefetches the mixer's matvec weights into L2 (#1371).
                let pf = if hc_mv1::on_gb10(wd) {
                    vec![]
                } else {
                    vec![up]
                };
                let (res, xn) =
                    hc_chain::combine_rms_q8(ctx, out, res, inject, norm, self.hp.rms_eps, &pf);
                if hc_mv1::down_fits(wd, down.ne()[1], xn) {
                    let (mixed, inject) = self.hc_mix_mv1(ctx, xn, wd, prefix, true, true)?;
                    return Ok((res, mixed, inject.expect("inject")));
                }
            }
            let (res, xn) = hc_chain::combine_rms(ctx, out, res, inject, norm, self.hp.rms_eps);
            let xn = ctx.reshape_2d(xn, e * hc_n, n);
            // (`--hc-inject-mv`: the inject matmul on Legion's kernel, ggml's mmvf arithmetic.)
            let inject = if hc_chain::inject_mv_fits(inj, xn, hc_chain::on_gpu(inj)) {
                hc_chain::inject_mv(ctx, inj, xn)
            } else {
                ctx.mul_mat(inj, xn)
            };
            let mixed = self.hc_mix_tail(ctx, xn, None, prefix, true, n)?;
            return Ok((res, mixed, inject));
        }
        let res = match pending {
            Some((out, inject)) => self.hc_combine(ctx, res, out, inject, hc_chain::on_gpu(up)),
            None => res,
        };
        let (mixed, inject) = self.hc_mix(ctx, res, prefix, true, true)?;
        Ok((res, mixed, inject.expect("inject")))
    }

    /// Whether [`hc_norm::hc_post_norm`] takes this combine and mixer: F32 everything, at most
    /// [`hc_norm::HC_NORM_MAX`] streams and inject outputs, the streams and rows contiguous, the
    /// weights in GPU memory.
    /// [`set_fused_post_norm`]`(false)` keeps ggml's combine and the separate norm (for A/B runs).
    fn post_norm_fits(
        &self,
        res: Tensor<'_>,
        out: Tensor<'_>,
        inject: Tensor<'_>,
        norm: Tensor<'_>,
        inj_w: Tensor<'_>,
    ) -> bool {
        let off = !hc_norm::fused_post_norm();
        let e = self.hp.n_embd;
        let hc = self.qwen4().hc.n;
        let f32_rows = |t: Tensor<'_>| t.ty() == types::F32 && t.nb()[0] == 4;
        // On a GPU only: the CPU graph stays ggml's chain (the reference path). Not for steps
        // the small-step op would take (one block per token: slower than the chain there).
        !off && cfg!(feature = "cuda")
            && res.ne()[2] > hc::MAX_TOKENS
            && !norm.is_host()
            && hc <= hc_norm::HC_NORM_MAX
            && inj_w.ne()[1] <= hc_norm::HC_NORM_MAX
            && norm.ty() == types::F32
            && inj_w.ty() == types::F32
            && norm.is_contiguous()
            && inj_w.is_contiguous()
            && (f32_rows(res) && res.nb()[1] == e as usize * 4
                // BF16 streams (#826): converted to F32 unless the rebuilt op takes them
                || res.ty() == types::BF16 && res.nb()[0] == 2 && res.nb()[1] == e as usize * 2)
            && f32_rows(out)
            && f32_rows(inject)
            && out.ne()[0] == e
            && inject.ne()[0] == hc
    }

    /// Adds the block output `out` (`[n_embd, n]`) to every stream of `res`, stream `h`
    /// scaled by `2 sigmoid(inject[h] / hc)`. `gpu`: the combine runs on one GPU
    /// ([`hc_chain::on_gpu`] of a mixer weight of its stage), where it is one Legion op, ggml's
    /// bits (#836).
    fn hc_combine<'a>(
        &'a self,
        ctx: &'a Context,
        res: Tensor<'a>,
        out: Tensor<'a>,
        inject: Tensor<'a>,
        gpu: bool,
    ) -> Tensor<'a> {
        let hc = self.qwen4().hc.n;
        if hc_chain::combine_fits(out, res, inject, gpu) {
            return hc_chain::combine(ctx, out, res, inject);
        }
        // (ggml-cuda's scale reads a flat array: a strided inject made contiguous first.)
        let inject = if inject.is_contiguous() {
            inject
        } else {
            ctx.cont(inject)
        };
        let w = ctx.scale(ctx.sigmoid(ctx.scale(inject, 1.0 / hc as f32)), 2.0);
        ctx.hc_post(out, res, w)
    }

    /// The decoder stack of a hyper-connection model, from the token embeddings `x`
    /// (`[n_embd, n]`). With logits to compute, the last layer runs its FFN on the output rows
    /// only and the result is the final mixer's output for those rows (`[n_embd, n_out]`);
    /// without, the residual streams. With `capture`, the last layer runs on every row and the
    /// second result is the residual streams of all of them, `[n_embd × hc, n]` (what an MTP
    /// head reads), before the output rows are cropped. The third is a draft model's `taps`
    /// (layers `il`, see [`Qwen4Params`]'s `layers`): layer `il + 1`'s block input for every row, or
    /// for the last layer the final mixer's output for every row, `[n_embd, n]` F32 each, in
    /// the order of `taps`. With the last layer among them, that layer runs on every row too.
    #[allow(clippy::type_complexity)]
    fn hc_layers<'a>(
        &'a self,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: bool,
        taps: &[usize],
        layers: std::ops::Range<usize>,
    ) -> Result<(Tensor<'a>, Option<Tensor<'a>>, Vec<(usize, Tensor<'a>)>), ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let hp = &self.hp;
        let q4 = self.qwen4();
        let hc = &q4.hc;
        let (e, mut n) = (hp.n_embd, pass.n);
        let n_out: i64 = pass.shape.iter().map(|g| g.out_rows() as i64).sum();
        // A later pipeline stage starts from the streams the previous one handed over.
        let mut res = if layers.start == 0 {
            ctx.repeat_4d(ctx.reshape_3d(x, e, 1, n), [e, hc.n, n, 1])
        } else {
            ctx.reshape_3d(x, e, hc.n, n)
        };
        let last = layers.end == hp.n_layer;
        // A draft model's taps: the block inputs this stage computes, then the final mixer's.
        let final_tap = last && taps.iter().any(|&t| tap_block(t, hp.n_layer).is_none());
        let mut tapped: Vec<(usize, Tensor<'a>)> = Vec::with_capacity(taps.len());
        let as_tap = |t: Tensor<'a>| {
            let t = if t.ty() == types::F32 {
                t
            } else {
                ctx.cast(t, types::F32)
            };
            if t.is_contiguous() { t } else { ctx.cont(t) }
        };
        // A block's output waits to be combined into the streams until the next mixer, which
        // does both in one op on a GPU (see `hc_mix_after`).
        let mut pending: Option<(Tensor<'a>, Tensor<'a>)> = None;
        // `--hc-streams-bf16` (#826): the mixers may hand BF16 streams on; every other reader
        // takes F32 ones.
        let f32_streams = |r: Tensor<'a>| {
            if r.ty() == types::BF16 {
                ctx.cast(r, types::F32)
            } else {
                r
            }
        };
        // Whether this stage's mixers run on one GPU (its first one's weights tell).
        let first = layers.start.min(hp.n_layer.saturating_sub(1));
        let gpu = hc_chain::on_gpu(self.w(&format!("blk.{first}.hc_attn_up.weight"))?);
        let flush = |res: Tensor<'a>, p: &mut Option<(Tensor<'a>, Tensor<'a>)>| {
            let res = f32_streams(res);
            match p.take() {
                Some((out, inject)) => self.hc_combine(ctx, res, out, inject, gpu),
                None => res,
            }
        };
        // `--tp-seq-par` (#751): in a big step, from the first layer after the PLE to the one
        // before the model's last, each rank keeps its share of the tokens' streams and runs
        // the mixers and combines on those only; each block's input is gathered from every
        // rank's share and its partial output reduce-scattered to them.
        let sp = if tap.on { None } else { self.tp_seq_par(n) };
        // `--hc-bf16` (#1183): BF16 streams between the mixers, in prompt-only passes without
        // the sequence-parallel split.
        let bf16 = hc_norm::hc_bf16() && pass.prompt_only() && sp.is_none() && !tap.on;
        let ple_layer = q4.ple.as_ref().map(|p| p.layer);
        let (mut split, n_all) = (false, n);
        // `--tp-overlap` (#758): the split layers in two micro-batches.
        let mut micro: Option<tp_overlap::Micro<'a>> = None;
        // Every rank's share of the streams, and the pending output combined into them.
        let gather = |res: Tensor<'a>, p: &mut Option<(Tensor<'a>, Tensor<'a>)>| {
            let (c, ..) = sp.expect("sequence parallel");
            let res = ctx.reshape_2d(flush(res, p), e * hc.n, res.ne()[2]);
            let res = crate::tp_net::seq_par::all_gather(ctx, c, res, n_all);
            ctx.reshape_3d(res, e, hc.n, n_all)
        };
        // A block input `h` gathered from every rank's share for layer `il`'s projection
        // `name` (its first; the others are of the same kind). Where its columns travel in BF16
        // and that projection takes a BF16 cast of its input (the NVFP4 checkpoints' BF16
        // projections, #469), the gather stays BF16 (#1176): the BF16 projections and the
        // experts read it as that cast, the values they would get from the F32 gather, and only
        // the F32 readers (the router) widen it, exactly.
        let gather_in = |h: Tensor<'a>, il: usize, name: &str| {
            let (c, ..) = sp.expect("sequence parallel");
            // (This rank's share of `h` has the gathered input's type and rows.)
            let takes = self
                .lw(il, name)
                .is_ok_and(|w| crate::model::core::bf16_join_fits(w, h));
            let bf16 = takes
                .then(|| crate::tp_net::seq_par::all_gather_bf16(ctx, c, h, n_all))
                .flatten();
            match bf16 {
                Some(g) => {
                    let h = ctx.cast(g, types::F32);
                    ctx.set_shared_cast(h, types::BF16, g);
                    h
                }
                None => crate::tp_net::seq_par::all_gather(ctx, c, h, n_all),
            }
        };
        for il in layers {
            let want = sp.is_some() && il + 1 < hp.n_layer && ple_layer.is_none_or(|p| p < il);
            if split && !want {
                if let Some(st) = micro.take() {
                    res = self.micro_join(pass, st);
                }
                res = gather(res, &mut pending);
                split = false;
            }
            if q4.ple.as_ref().is_some_and(|p| p.layer == il) {
                res = flush(res, &mut pending);
                res = self.ple(pass, il, res)?;
            }
            if want && !split {
                let (_, rank, ranks) = sp.expect("sequence parallel");
                let (a, m) = crate::tp_net::seq_par::share(n_all as usize, rank, ranks);
                let (a, m) = (a as i64, m as i64);
                // Columns `a..a + m` of a `[row, n]` tensor, contiguous.
                let cols = |t: Tensor<'a>| {
                    let t = if t.is_contiguous() { t } else { ctx.cont(t) };
                    let row = t.ne()[0];
                    let t = ctx.reshape_2d(t, row, n_all);
                    ctx.cont(ctx.view_2d(t, [row, m], t.nb()[1], a as usize * t.nb()[1]))
                };
                let flat = cols(ctx.reshape_2d(f32_streams(res), e * hc.n, n));
                res = ctx.reshape_3d(flat, e, hc.n, m);
                pending = pending.map(|(out, inject)| (cols(out), cols(inject)));
                split = true;
                let draft_taps = sp.is_some_and(|(c, ..)| crate::tp_net::micro::draft_taps(c));
                if micro_with_taps(taps, draft_taps) {
                    micro = self.micro_split(sp, n_all, res, &mut pending, ctx);
                }
            }
            if let Some(st) = micro.as_mut() {
                self.micro_layer(pass, il, st)?;
                continue;
            }
            let pre = format!("blk.{il}.hc_attn");
            let (r, h, mut inject) = self.hc_mix_after(ctx, res, pending.take(), &pre, bf16)?;
            res = r;
            let h = if !split {
                h
            } else if hp.is_recurrent(il) {
                gather_in(h, il, "attn_qkv.weight")
            } else {
                gather_in(h, il, "attn_q.weight")
            };
            for &t in taps {
                if tap_block(t, hp.n_layer) == Some(il) {
                    tapped.push((t, as_tap(h)));
                }
            }
            let mut attn = if hp.is_recurrent(il) {
                self.delta_net(pass, il, h)?
            } else {
                self.attention(pass, il, h)?
            };
            if il + 1 == hp.n_layer
                && !capture
                && !final_tap
                && let Some(rows) = pass.out_rows
            {
                // Everything below is per token: keep only the rows that produce logits.
                attn = ctx.get_rows(attn, rows);
                inject = ctx.get_rows(inject, rows);
                // (BF16 streams, #826: get_rows gives their rows as F32.)
                let flat = ctx.get_rows(ctx.reshape_2d(res, e * hc.n, n), rows);
                n = n_out;
                res = ctx.reshape_3d(flat, e, hc.n, n);
            }
            // A rank's share of the heads gives a partial output (`--tp-rank`, #733).
            let attn = self.tp_sum_split(ctx, attn, sp.filter(|_| split));
            pending = Some((attn, inject));
            let pre = format!("blk.{il}.hc_ffn");
            let (r, h, inject) = self.hc_mix_after(ctx, res, pending.take(), &pre, bf16)?;
            res = r;
            let h = if split {
                gather_in(h, il, "ffn_up_shexp.weight")
            } else {
                h
            };
            // A paired step's layer shares its experts with the stage GPU's pair (`--pair-tp`).
            let ffn = match self.pair_moe(pass, il, h, n)? {
                Some(ffn) => ffn,
                None => {
                    let rows = self.qwen4().moe_rows(pass);
                    self.moe_rows(ctx, tap, &pass.graph, il, h, n, rows, pass.prompt_only())?
                }
            };
            let ffn = self.tp_sum_split(ctx, ffn, sp.filter(|_| split));
            tap.tap("ffn_out", il, ffn);
            pending = Some((ffn, inject));
            // Speed projection (`--speed-projection`, [`cvec`]): this is the point right
            // after the layer's FFN write. The combine is deferred in this engine, so fold
            // it here and project the streams: the next mixer then reads the projected
            // streams, as in the engine this feature was ported from. (Layers a `--tp-overlap`
            // step runs through `micro_layer` take no projection; serve warns about the mix.)
            // The stream width goes with the layer: a bundled vector takes effect on the width
            // of the model that builds this graph.
            if cvec::steered(il, e as usize) {
                res = flush(res, &mut pending);
                let w = self.w(&format!("blk.{il}.hc_attn_up.weight"))?;
                res = cvec::project(ctx, il, res, w)?;
            }
            if tap.on {
                res = flush(res, &mut pending);
            }
            tap.tap("l_last", il, res);
        }
        if split {
            if let Some(st) = micro.take() {
                res = self.micro_join(pass, st);
            }
            res = gather(res, &mut pending);
        }
        res = flush(res, &mut pending);
        if final_tap {
            // The final mixer over every row for the drafter; the logits keep their own mixer
            // over the output rows below, so their bits do not depend on the tap.
            let mixed = self.hc_mix(ctx, res, "output_hc", false, false)?.0;
            tapped.push((hp.n_layer - 1, as_tap(mixed)));
        }
        if let Some(il) = taps.iter().find(|il| !tapped.iter().any(|(t, _)| t == *il)) {
            // (A tap of a layer this stage does not run, or one the loop above skipped.)
            return Err(ModelError::Unsupported(format!(
                "a draft model's tap of layer {il} (the next layer's block input) in this step"
            )));
        }
        tapped.sort_by_key(|(il, _)| taps.iter().position(|t| t == il));
        if !last {
            return Ok((ctx.reshape_2d(res, e * hc.n, n), None, tapped));
        }
        let all = capture.then(|| ctx.reshape_2d(res, e * hc.n, n));
        if n_out == 0 {
            return Ok((res, all, tapped));
        }
        if (capture || final_tap)
            && let Some(rows) = pass.out_rows
        {
            let flat = ctx.get_rows(ctx.reshape_2d(res, e * hc.n, n), rows);
            res = ctx.reshape_3d(flat, e, hc.n, n_out);
        }
        Ok((
            self.hc_mix(ctx, res, "output_hc", false, false)?.0,
            all,
            tapped,
        ))
    }

    /// Adds the per-layer n-gram embedding to the residual streams `res` in layer `il`.
    fn ple<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        res: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        let hp = &self.hp;
        let hc = self.qwen4().hc.n;
        let ple = self.qwen4().ple.as_ref().expect("per-layer embedding");
        let e = hp.n_embd;
        let hc_dim = hc * e;
        let emb = pass.ple.expect("per-layer embedding input");

        let key = ctx.mul_mat(self.lw(il, "ple_key.weight")?, emb);
        let value = ctx.mul_mat(self.lw(il, "ple_value.weight")?, emb);
        // Marked: the chain's nodes become the PLE ops once the graph is allocated as built.
        let mark = self.ple_ops(pass, il, res, key, value)?;
        let named = |t: Tensor<'a>, name: &str| if mark { t.named(name) } else { t };
        let (key, value) = (
            named(key, ple_fused::rewrite::KEY),
            named(value, ple_fused::rewrite::VALUE),
        );
        let gamma_names = ple_fused::rewrite::GAMMAS;
        // RMS norm per stream, one gamma per stream.
        let grouped_norm = |x: Tensor<'a>, w: &str, g: usize| -> Result<Tensor<'a>, ModelError> {
            let x = ctx.reshape_3d(x, e, hc, n);
            Ok(ctx.mul(
                ctx.rms_norm(x, hp.rms_eps),
                named(ctx.reshape_2d(self.lw(il, w)?, e, hc), gamma_names[g]),
            ))
        };
        let key = grouped_norm(key, "ple_norm_key.weight", 0)?;
        let query = grouped_norm(res, "ple_norm_query.weight", 1)?;
        // Per-stream dot product, signed square root, sigmoid.
        let s = ctx.sum_rows(ctx.mul(key, query));
        let s = ctx.scale(s, 1.0 / (e as f32).sqrt());
        let mag = ctx.sqrt(ctx.clamp(ctx.abs(s), 1e-6, f32::INFINITY));
        let gate = ctx.sigmoid(ctx.mul(ctx.sgn(s), mag));
        tap.tap("ple_gate", il, gate);
        let v3 = ctx.repeat_4d(ctx.reshape_3d(value, e, 1, n), [e, hc, n, 1]);
        let gated = ctx.mul(v3, gate);
        let normalized = grouped_norm(ctx.reshape_2d(gated, hc_dim, n), "ple_norm_conv.weight", 2)?;
        let normalized = ctx.reshape_2d(named(normalized, ple_fused::rewrite::XN), hc_dim, n);

        // Depthwise causal conv dilated by the n-gram size, as a sum of shifted copies over
        // [history | this chunk]; tap k reads (kernel - 1 - k) × n-gram positions back.
        let w = self.lw(il, "ple_conv1d.weight")?;
        let mut outs = Vec::new();
        for (off, sh) in pass.groups() {
            let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
            let x = ctx.reshape_3d(cols(ctx, normalized, off, nt * ns), hc_dim, nt, ns);
            let x = named(x, ple_fused::rewrite::X);
            let state = pass.rec.ple_slots(ctx, il, sh.slot, sh.n_seqs);
            ple_captures(pass, il, sh, x, ple.history());
            if !sh.verify && nt > 1 {
                outs.push(ple_conv_rows(ctx, &pass.graph, w, state, x, ple, mark));
                continue;
            }
            let padded = ctx.concat(state, ctx.transpose(x), 0);
            if sh.verify {
                // A verify group keeps its history; the commit takes the kept window.
                let spec = pass.spec.expect("checked in build");
                spec.store_ple(ctx, &mut pass.graph.borrow_mut(), sh.slot, padded);
            } else {
                ple_keep_history(ctx, &pass.graph, padded, state, nt, ple);
            }
            outs.push(ple_conv_time_major(ctx, w, padded, nt, ple));
        }
        let conv = ctx.silu(concat_cols(ctx, outs));
        let conv = ctx.reshape_3d(ctx.cont(conv), e, hc, n);
        tap.tap("ple_conv_out", il, conv);
        Ok(named(
            ctx.add(res, ctx.add(gated, conv)),
            ple_fused::rewrite::OUT,
        ))
    }

    /// Whether [`Self::ple`]'s chain after its two matmuls is marked to run as Legion's two ops
    /// ([`ple_fused`]: ggml-cuda's bits in two launches instead of about thirty nodes), for
    /// prompt steps on a GPU: one group, a prompt chunk (more than one token, not a verify),
    /// the weights and the history in GPU memory, no tensors tapped. On by default (#1183: ~85
    /// ms of ggml's chain per 12,288-token step on a GB10; `LEGION_DEBUG_PLE_OPS=0` keeps the
    /// chain but under `--dense-fp8-prompt`). The graph is built and allocated with the chain, so ggml-cuda fuses the MoE sums
    /// it fuses without the ops; the ops take the chain's nodes after that
    /// ([`ple_fused::rewrite`]). The first prompt step that keeps the chain logs why, once.
    fn ple_ops<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        res: Tensor<'a>,
        key: Tensor<'a>,
        value: Tensor<'a>,
    ) -> Result<bool, ModelError> {
        // Decode and verify steps keep ggml's chain by design (not logged).
        if !pass.groups().all(|(_, sh)| !sh.verify && sh.n_tok > 1) {
            return Ok(false);
        }
        // Not asked for (not logged: the reasons logged are of steps that asked).
        if !(ple_fused::fused_ple() || self.dense_fp8_mode() == 3) {
            return Ok(false);
        }
        let ctx = pass.ctx;
        let e = self.hp.n_embd;
        let hc = self.qwen4().hc.n;
        let ple = self.qwen4().ple.as_ref().expect("per-layer embedding");
        let gammas = [
            self.lw(il, "ple_norm_key.weight")?,
            self.lw(il, "ple_norm_query.weight")?,
            self.lw(il, "ple_norm_conv.weight")?,
        ];
        let w = self.lw(il, "ple_conv1d.weight")?;
        let on_gpu = |t: Tensor<'_>| !t.is_host() && !t.is_meta();
        let f32_rows = |t: Tensor<'_>| t.ty() == types::F32 && t.nb()[0] == 4;
        let states: Vec<_> = pass
            .groups()
            .map(|(_, sh)| pass.rec.ple_slots(ctx, il, sh.slot, sh.n_seqs))
            .collect();
        let weight_ok = |g: Tensor<'_>, bf16: bool| {
            (g.ty() == types::F32 || (bf16 && g.ty() == types::BF16))
                && g.is_contiguous()
                && on_gpu(g)
        };
        // Why the ops do not take this step, the first reason found.
        let why = if !cfg!(feature = "cuda") {
            Some("not a CUDA build".to_string())
        } else if states.len() != 1 {
            Some(format!(
                "{} groups in the step (the ops take one)",
                states.len()
            ))
        } else if pass.tap.on {
            Some("tensors are tapped".to_string())
        } else if hc != ple_fused::PLE_HC || e < ple_fused::PLE_MIN_E {
            Some(format!(
                "{hc} streams of {e} (the kernels take 4 of 1,024 or more)"
            ))
        } else if let Some(g) = gammas.iter().find(|&&g| !weight_ok(g, false)) {
            Some(format!(
                "{} is {} (contiguous F32 in GPU memory wanted)",
                g.name(),
                crate::ggml::type_name(g.ty())
            ))
        } else if !weight_ok(w, true) || w.ne()[0] != ple.conv_kernel {
            Some(format!(
                "{} is {} {:?} (contiguous F32 or BF16 [{}, e * hc] in GPU memory wanted)",
                w.name(),
                crate::ggml::type_name(w.ty()),
                w.ne(),
                ple.conv_kernel
            ))
        } else if !(f32_rows(res) && res.nb()[1] == e as usize * 4) {
            Some(format!(
                "the streams are {} with strides {:?}",
                crate::ggml::type_name(res.ty()),
                res.nb()
            ))
        } else if !(f32_rows(key) && f32_rows(value)) {
            Some(format!(
                "the key and value are {} and {}",
                crate::ggml::type_name(key.ty()),
                crate::ggml::type_name(value.ty())
            ))
        } else if !states.iter().all(|&s| on_gpu(s)) {
            Some("the conv histories are not in GPU memory".to_string())
        } else {
            None
        };
        if let Some(why) = why {
            off_once(&PLE_OPS_OFF, "PLE ops", &why);
            return Ok(false);
        }
        Ok(true)
    }

    /// Where the per-layer n-gram table is in the model's files, for [`Self::set_ngram_table`]:
    /// one range of one file, or (a safetensors checkpoint whose shards are spread over several
    /// files, [`ngram_table_gathered`]) the ranges of its gather, in order; `None` for models
    /// without one.
    pub fn ngram_table_info(
        gguf: &crate::gguf::GgufFile,
    ) -> Option<Vec<crate::residency::lookup_table::TableFile>> {
        use crate::residency::lookup_table::TableFile;
        let t = gguf.tensor(NGRAM_TABLE)?;
        let (dim, n_rows) = (*t.shape.first()?, *t.shape.get(1)?);
        let row_bytes = crate::ggml::row_size(t.ggml_type, dim as usize);
        let path = |file: usize| Some(gguf.shard_paths().nth(file)?.to_path_buf());
        match gguf.recipe(NGRAM_TABLE) {
            None => Some(vec![TableFile {
                path: path(t.file_index)?,
                offset: t.offset,
                n_rows,
                row_bytes,
            }]),
            Some(crate::gguf::Recipe::Gather(ranges)) => {
                let parts = ranges
                    .iter()
                    .map(|r| {
                        (row_bytes > 0 && r.len.is_multiple_of(row_bytes as u64)).then_some(())?;
                        Some(TableFile {
                            path: path(r.file)?,
                            offset: r.offset,
                            n_rows: r.len / row_bytes as u64,
                            row_bytes,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                (parts.iter().map(|p| p.n_rows).sum::<u64>() == n_rows).then_some(parts)
            }
            Some(crate::gguf::Recipe::Computed(_)) => None,
        }
    }

    /// Reads the per-layer n-gram table's rows through `table` (opened on
    /// [`Self::ngram_table_info`]) instead of the weights' host memory.
    pub fn set_ngram_table(&mut self, table: crate::residency::lookup_table::LookupTable) {
        self.ngram = Some(std::sync::Arc::new(table));
    }

    /// [`Self::ngram_table`], shared: tensor parallelism's rows connection reads it for the
    /// other ranks (rank 0), or makes it ask rank 0 (the others).
    pub fn ngram_table_shared(
        &self,
    ) -> Option<std::sync::Arc<crate::residency::lookup_table::LookupTable>> {
        self.ngram.clone()
    }

    /// Starts reading the n-gram rows of `tokens`, which follow `before` in a sequence (its
    /// prompt so far; empty at its start), so that their step finds them read: the next step's
    /// tokens. A hint (see [`crate::residency::lookup_table::LookupTable::prefetch`]).
    pub fn prefetch_ngram(&self, before: &[u32], tokens: &[u32]) {
        self.prefetch_ngram_for(before, tokens, false);
    }

    /// [`Self::prefetch_ngram`] of a prompt's next chunk, before the step of its current one:
    /// that step's fill does not wait for these reads, they run while it computes (see
    /// [`crate::residency::lookup_table::LookupTable::prefetch_next`]).
    pub fn prefetch_ngram_next(&self, before: &[u32], tokens: &[u32]) {
        self.prefetch_ngram_for(before, tokens, true);
    }

    /// [`Self::prefetch_ngram`] of several sequences' tokens at once (`(before, tokens)` each):
    /// one read-ahead batch for all of them, as a draft pass's tokens (#1176: one ask of rank
    /// 0 per pass instead of one per sequence).
    pub fn prefetch_ngram_seqs(&self, seqs: &[(&[u32], &[u32])]) {
        let ple = params(&self.hp).and_then(|p| p.ple.as_ref());
        let (Some(ple), Some(store)) = (ple, &self.ngram) else {
            return;
        };
        let mut rows = Vec::new();
        for &(before, tokens) in seqs {
            ngram_rows_after(ple, before, tokens, &mut rows);
        }
        if rows.is_empty() {
            return;
        }
        let rows: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
        store.prefetch(&rows);
    }

    /// Waits for the n-gram store's read-ahead still out and caches its rows
    /// ([`crate::residency::lookup_table::LookupTable::settle_prefetched`]); nothing without
    /// a store.
    pub fn settle_ngram(&self) {
        if let Some(store) = &self.ngram {
            store.settle_prefetched();
        }
    }

    fn prefetch_ngram_for(&self, before: &[u32], tokens: &[u32], next: bool) {
        let ple = params(&self.hp).and_then(|p| p.ple.as_ref());
        let (Some(ple), Some(store)) = (ple, &self.ngram) else {
            return;
        };
        let mut rows = Vec::new();
        ngram_rows_after(ple, before, tokens, &mut rows);
        let rows: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
        if next {
            store.prefetch_next(&rows);
        } else {
            store.prefetch(&rows);
        }
    }

    /// The store the n-gram rows come from, if one is set.
    pub fn ngram_table(&self) -> Option<&crate::residency::lookup_table::LookupTable> {
        self.ngram.as_deref()
    }

    /// Fills the per-layer embedding input of a step: hashes every token's n-grams (with the
    /// predecessors kept per slot in `rec`, which this advances; a verify group leaves them and
    /// records its tokens in `spec` for the commit) and dequantizes the table rows, fetched
    /// through the n-gram store when one is set, else read from the weights' host memory.
    fn fill_ple(
        &self,
        inputs: &Inputs<'_>,
        groups: &[Group<'_>],
        rec: &crate::model::core::StatePool,
        spec: Option<&crate::model::core::SpecPool>,
        sink: &mut dyn InputSink,
    ) {
        let ple = params(&self.hp).and_then(|p| p.ple.as_ref());
        let (Some(ple), Some(t)) = (ple, inputs.ple) else {
            return;
        };
        let rows = ngram_rows(ple, groups, |g, slot, tokens| {
            if g.verify {
                let spec = spec.expect("a verify group needs the replay pool");
                spec.record_fed(slot, tokens);
                rec.peek_tokens(slot)
            } else {
                rec.push_tokens(slot, tokens)
            }
        });
        // Rows read through a store from the SSD (its direct tier) wait for the step's compute
        // when it asked for them late (`Self::set_ple_late`); their reads are issued now
        // (`ple_late`). Rows the store holds in RAM are written now: splitting the step's launch
        // at the n-gram input cost more than the copy (an RTX 4090, Qwen4-35B-A3B: ~1.4 ms of
        // idle GPU per decode step at the split).
        let mut late = self.ple_late.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(store) = &self.ngram
            && late.0
            && store.reads_disk()
        {
            late.1 = Some(LateRows::new(rows, store));
            return;
        }
        drop(late);
        // Gathered while the round before computed (`Self::gather_ple_ahead`).
        let ahead = self
            .ple_ahead
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(&rows);
        match ahead {
            Some(values) => sink.f32(t, &values),
            None => sink.f32(t, &self.gather_ple(&rows)),
        }
    }

    /// Gathers the per-layer embedding rows of the next fill of `groups` (prompt groups of the
    /// slots whose token history `rec` holds) now, for that fill to write
    /// ([`ple_ahead`]): a pipelined prompt's next micro-chunk, while the stages compute.
    /// Nothing for a model without the embedding or for verify groups.
    pub(crate) fn gather_ple_ahead(&self, groups: &[Group<'_>], rec: &StatePool) {
        let Some(ple) = params(&self.hp).and_then(|p| p.ple.as_ref()) else {
            return;
        };
        if groups.iter().any(|g| g.verify) {
            return;
        }
        // The history the fill's `push_tokens` will return: the fill before it already ran.
        let rows = ngram_rows(ple, groups, |_, slot, _| rec.peek_tokens(slot));
        let values = self.gather_ple(&rows);
        self.ple_ahead
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(rows, values);
    }

    /// Fills so far that wrote rows gathered ahead ([`Self::gather_ple_ahead`]).
    #[cfg(test)]
    pub(crate) fn ple_ahead_hits(&self) -> u64 {
        self.ple_ahead
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hits()
    }

    /// While `on`, a step's fill leaves the per-layer n-gram rows it reads through the n-gram
    /// store for [`Self::take_ple_late`], whose caller writes them with [`Self::write_ple`]
    /// while the step's first layer computes: the newest draft's rows come from the SSD
    /// (~1 ms on the GB10), which the verify step waited for before it started. Turning it on
    /// drops rows a failed step left.
    pub(crate) fn set_ple_late(&self, on: bool) {
        let mut late = self.ple_late.lock().unwrap_or_else(|e| e.into_inner());
        late.0 = on;
        if on {
            late.1 = None;
        }
    }

    /// Whether the last fill left rows for its step's compute ([`Self::take_ple_late`]).
    pub(crate) fn ple_late_pending(&self) -> bool {
        self.ple_late
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .is_some()
    }

    /// The rows the last fill left for its step's compute ([`Self::set_ple_late`]).
    pub(crate) fn take_ple_late(&self) -> Option<LateRows> {
        self.ple_late
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .take()
    }

    /// Writes the per-layer embedding input `t` from the n-gram table's rows the fill left
    /// (see [`Self::fill_ple`]).
    pub(crate) fn write_ple(&self, t: Tensor<'_>, late: LateRows) {
        t.set_f32(&self.gather_ple_from(late));
    }

    /// The per-layer embedding input's values for the n-gram table's `rows` (see
    /// [`Self::fill_ple`]).
    fn gather_ple(&self, rows: &[i32]) -> Vec<f32> {
        self.gather_ple_rows(rows, None)
    }

    /// [`Self::gather_ple`] of the rows a fill left, their bytes from the reads it issued.
    fn gather_ple_from(&self, late: LateRows) -> Vec<f32> {
        let rows = late.rows.clone();
        self.gather_ple_rows(&rows, Some(late))
    }

    /// [`Self::gather_ple`], the store's bytes from `late`'s reads where given (`late` holds
    /// `rows`).
    fn gather_ple_rows(&self, rows: &[i32], late: Option<LateRows>) -> Vec<f32> {
        let ple = params(&self.hp)
            .and_then(|p| p.ple.as_ref())
            .expect("per-layer embedding");
        // A table the weights left out ([`ngram_table_gathered`]) is read through the store.
        let table = self.weights.get(NGRAM_TABLE);
        let (ty, n_rows) = match (table, &self.ngram) {
            (Some(t), _) => (t.ty(), t.ne()[1] as usize),
            (None, Some(store)) => (
                ple.table_type.expect("the n-gram table's type"),
                store.n_rows() as usize,
            ),
            (None, None) => panic!("{NGRAM_TABLE}: neither loaded nor read through a store"),
        };
        let dim = ple.head_dim as usize;
        let row_bytes = crate::ggml::row_size(ty, dim);
        assert!(
            rows.iter().all(|&r| (r as usize) < n_rows),
            "n-gram row outside the {n_rows}-row table"
        );
        // The rows' bytes: from the store (RAM, page cache or the SSD), or straight from the
        // weights' host memory.
        let fetched;
        let (bytes, at): (&[u8], Vec<usize>) = match &self.ngram {
            Some(store) => {
                fetched = match late {
                    Some(late) => late.bytes(store),
                    None => store.fetch(&ple_late::ids(rows)),
                }
                .unwrap_or_else(|e| panic!("reading the n-gram table: {e}"));
                (&fetched, (0..rows.len()).collect())
            }
            None => (
                table
                    .and_then(|t| t.host_bytes())
                    .expect("per_layer_token_embd.weight must be in host memory"),
                rows.iter().map(|&r| r as usize).collect(),
            ),
        };
        // Big steps dequantize on several threads; with the weights' own memory they also wait
        // on page faults at once.
        let mut out = vec![0f32; rows.len() * dim];
        let threads = ple_gather_threads(rows.len(), self.ngram.is_some());
        let per = rows.len().div_ceil(threads).max(1);
        let fp8 = ple.fp8_scale;
        let gather = |at: &[usize], out: &mut [f32]| {
            for (&r, dst) in at.iter().zip(out.chunks_mut(dim)) {
                let src = &bytes[r * row_bytes..][..row_bytes];
                dst.copy_from_slice(&ple_row_f32(ty, fp8, src, dim));
            }
        };
        if threads == 1 {
            // A decode step's few rows: starting a thread costs more than the work.
            gather(&at, &mut out);
        } else {
            // Off the engine thread's core (#250).
            let pin = &crate::hw::host_core::off_host_core(&[]);
            std::thread::scope(|scope| {
                for (at, out) in at.chunks(per).zip(out.chunks_mut(per * dim)) {
                    scope.spawn(move || {
                        crate::hw::host_core::pin_helper(pin);
                        gather(at, out)
                    });
                }
            });
        }
        out
    }
}

/// `w` times `h` as the indexer's projections take it: ggml's matmuls; from the F16 copy of
/// `h` the mixer wrote, where it did (#774), or the BF16 cast of `h` the step's projections
/// share, where there is one (#1176: a BF16 all-gather of `h`, so the widened `h` need not be
/// written for these).
fn qsa_mm<'a>(ctx: &'a Context, w: Tensor<'a>, h: Tensor<'a>) -> Tensor<'a> {
    match crate::model::core::f16_joined(ctx, w, h) {
        Some((w16, h16)) => ctx.mul_mat(w16, h16),
        None => match crate::model::core::bf16_cast_joined(ctx, w, h) {
            Some(hb) => ctx.mul_mat(w, hb),
            None => ctx.mul_mat(w, h),
        },
    }
}

/// Adds to `rows` the n-gram table rows of `tokens`, which follow `before` in a sequence (its
/// tokens so far; empty at its start).
fn ngram_rows_after(ple: &PleParams, before: &[u32], tokens: &[u32], rows: &mut Vec<i32>) {
    let n_prev = ple.ngram - 1;
    let mut prev: Vec<u32> = std::iter::repeat_n(crate::model::core::state::NO_TOKEN, n_prev)
        .chain(
            before[before.len().saturating_sub(n_prev)..]
                .iter()
                .copied(),
        )
        .collect();
    prev.drain(..prev.len() - n_prev);
    for &tok in tokens {
        ple.rows(tok, &prev, rows);
        prev.remove(0);
        prev.push(tok);
    }
}

/// The n-gram table rows of `groups`' tokens, in order: each sequence's tokens hashed with the
/// predecessors `history(group, slot, tokens)` returns for its slot (oldest first).
fn ngram_rows(
    ple: &PleParams,
    groups: &[Group<'_>],
    mut history: impl FnMut(&Group<'_>, usize, &[u32]) -> Vec<u32>,
) -> Vec<i32> {
    let mut rows = Vec::new();
    for g in groups {
        for (i, s) in g.seqs.iter().enumerate() {
            let mut prev = history(g, g.slot + i, s.tokens);
            for &tok in s.tokens {
                ple.rows(tok, &prev, &mut rows);
                prev.remove(0);
                prev.push(tok);
            }
        }
    }
    rows
}

impl Model {
    /// For a sparse-attention layer: caches this step's raw indexer keys (with a zero pool-key
    /// slot, as llama.cpp writes them) and returns every token's indexer query
    /// `[d, heads, n]`, normed and rotated. None for dense layers.
    fn qsa_prepare<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let Some(q) = self.qwen4().qsa.as_ref().filter(|q| q.layer(il)) else {
            return Ok(None);
        };
        let (ctx, n) = (pass.ctx, pass.n);
        let d = q.head_dim;
        self.qsa_raw_keys(pass, il, h)?;
        let qi = qsa_mm(ctx, self.lw(il, "indexer.q_proj.weight")?, h);
        let qi = ctx.reshape_3d(qi, d, q.n_head, n);
        let w = self.lw(il, "indexer.q_norm.weight")?;
        Ok(Some(self.norm_rope(ctx, qi, w, pass.pos)))
    }

    /// For sparse-attention layer `il`: caches this step's raw indexer keys of `h`'s tokens
    /// (with a zero pool-key slot, as llama.cpp writes them), [`Self::qsa_prepare`] without
    /// the query.
    fn qsa_raw_keys<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<(), ModelError> {
        let q = self.qwen4().qsa.as_ref().expect("sparse attention");
        let (ctx, n) = (pass.ctx, pass.n);
        let d = q.head_dim;
        let k_raw = qsa_mm(ctx, self.lw(il, "indexer.k_proj.weight")?, h);
        let direct = pass
            .kv
            .direct_idx(il)
            .filter(|&c| norm_rope::idx_append_fits(k_raw, c, pass.cells));
        if let Some(cache) = direct {
            // One launch, the same bits.
            let node = norm_rope::idx_append(ctx, k_raw, cache, pass.cells);
            pass.graph.borrow_mut().expand(node);
        } else {
            let zeros = ctx.fill(ctx.new_tensor(types::F32, &[d, n]), 0.0);
            let rows = ctx.concat(k_raw, zeros, 0);
            pass.kv
                .idx_write(ctx, &mut pass.graph.borrow_mut(), il, rows, pass.cells);
        }
        Ok(())
    }

    /// A take-in pass of the sparse MTP head's layer `il` (no output rows, so no attention):
    /// what its attention would leave in the indexer cache, its rows' raw keys
    /// ([`Self::qsa_raw_keys`]) and the pool keys of the pools it completes
    /// ([`Self::qsa_pool_keys`], every group), for later draft passes to score and pool.
    fn qsa_take_in<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<(), ModelError> {
        self.qsa_raw_keys(pass, il, h)?;
        for gi in 0..pass.group.len() {
            self.qsa_pool_keys(pass, il, gi)?;
        }
        Ok(())
    }

    /// Group `gi`'s pool keys in sparse-attention layer `il`: those of the pools this step
    /// completes, computed and cached (the graph expands their writes). Returns the pool-key
    /// cache rows.
    fn qsa_pool_keys<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
    ) -> Result<Tensor<'a>, ModelError> {
        let hp = &self.hp;
        let q = self.qwen4().qsa.as_ref().expect("sparse attention");
        let ctx = pass.ctx;
        let inp = QsaInputs::from_slice(&pass.group[gi]);
        let (d, kpool) = (q.head_dim, q.kpool as i64);
        let n_new = pass.groups().nth(gi).expect("group index").1.n_new as i64;
        let (raw, pooled) = pass.kv.idx_rows(ctx, il);

        // Pool keys of the pools this step completes: mean of the members' raw keys, normed,
        // rotated to the first member's position; stored in the last member's row. One launch
        // where it fits (the same bits as the chain; the graph runs its nodes in order, so the
        // keys are in place before any later node reads them).
        let k_norm = self.lw(il, "indexer.k_norm.weight")?;
        let rope = self.rope_params();
        let (members, new_pos, new_rep) = (inp.new_idxs, inp.new_pos, inp.new_rep);
        let written =
            if norm_rope::pool_key_fits(raw, pooled, members, new_pos, new_rep, k_norm, &rope) {
                norm_rope::pool_key(
                    ctx, raw, pooled, members, new_pos, new_rep, k_norm, hp.rms_eps, &rope,
                )
            } else {
                let rows = ctx.reshape_3d(ctx.get_rows(raw, members), d, kpool, n_new);
                let rnb = rows.nb();
                let slice = |i: i64| ctx.view_2d(rows, [d, n_new], rnb[2], i as usize * rnb[1]);
                let mut sum = ctx.cont(slice(0));
                for i in 1..kpool {
                    sum = ctx.add(sum, slice(i));
                }
                let pk = ctx.scale(sum, 1.0 / kpool as f32);
                let pk = ctx.mul(ctx.rms_norm(pk, hp.rms_eps), k_norm);
                let pk = ctx.reshape_3d(pk, d, 1, n_new);
                let pk = ctx.reshape_2d(self.rope(ctx, pk, new_pos), d, n_new);
                pass.kv.set_pool_keys(ctx, il, pk, new_rep)
            };
        pass.graph.borrow_mut().expand(written);
        Ok(pooled)
    }

    /// Group `gi`'s pool selection in sparse-attention layer `il`: computes and caches the pool
    /// keys this step completes, scores every listed pool with the indexer queries `iq` and
    /// picks the best `top_k / kpool`. Returns the scores (F32 `[n_pool, tokens]`, -inf for
    /// pools a token does not see) and the picks (I32 `[n_top, tokens]`, in no order). Follows
    /// llama.cpp's `build_qsa_sel` (src/models/qwen4exp.cpp) op for op, except that with
    /// `own_top` (the CUDA paged path) the scores come from [`qsa_attn::scores_exact`] (ggml's
    /// bits, one op) and the picks from [`qsa_attn::top_k`] (one launch; the same pools but for
    /// exact ties at the threshold; `legion serve --qsa-topk-ggml` keeps ggml's `top_k`).
    /// With `share` (`(first, count)` of the group's tokens, [`Self::qsa_share`]) only those
    /// tokens' scores and picks, the same columns as the whole group's.
    fn qsa_top<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        own_top: bool,
        share: Option<(i64, i64)>,
    ) -> Result<(Tensor<'a>, Tensor<'a>), ModelError> {
        let (off, sh) = pass.groups().nth(gi).expect("group index");
        let q = self.qwen4().qsa.as_ref().expect("sparse attention");
        let ctx = pass.ctx;
        let inp = QsaInputs::from_slice(&pass.group[gi]);
        let (d, kpool) = (q.head_dim, q.kpool as i64);
        let n_pool = sh.n_pool as i64;
        let pooled = self.qsa_pool_keys(pass, il, gi)?;
        // Only prompt groups may take the tensor-core scores (--qsa-scores-mma); decode and
        // verify steps keep the exact ones.
        let prompt = sh.n_tok > 1 && !sh.verify;
        let keys = || ctx.reshape_3d(ctx.get_rows(pooled, inp.pool_cells), d, 1, n_pool);
        // The exact scores read the F16 pool keys in place where they can (#1248).
        let exact_keys = || {
            if qsa_attn::scores_keys_in_place(pooled) {
                (pooled, Some(inp.pool_cells))
            } else {
                (keys(), None)
            }
        };
        if let Some((a, ng)) = share {
            // A rank's share (#1176 r37): ggml's CUDA scores for the share's columns (each
            // token's an FMA chain of its own) and their picks.
            let qnb = iq.nb();
            let qg = ctx.view_3d(
                iq,
                [d, q.n_head, ng],
                [qnb[1], qnb[2]],
                (off as i64 + a) as usize * qnb[2],
            );
            let w = ctx.fill(
                ctx.new_tensor(types::F32, &[q.n_head, ng]),
                1.0 / (d as f32).sqrt(),
            );
            let vis = crate::model::core::cols(ctx, inp.pool_vis, a, ng);
            let (k, c) = exact_keys();
            let score = qsa_attn::scores_exact(ctx, qg, k, c, w, vis, inp.pool_bias, prompt);
            let n_top = n_pool.min(q.top_k as i64 / kpool);
            return Ok((score, qsa_attn::top_k(ctx, score, n_top)));
        }
        let ng = sh.tokens() as i64;

        // Score: unweighted sum of the rectified head scores, scaled by 1/sqrt(d).
        let qnb = iq.nb();
        let qg = ctx.view_3d(
            iq,
            [d, q.n_head, ng],
            [qnb[1], qnb[2]],
            off as usize * qnb[2],
        );
        let w = ctx.fill(
            ctx.new_tensor(types::F32, &[q.n_head, ng]),
            1.0 / (d as f32).sqrt(),
        );
        let score = if qsa_attn::scores_fit(q.n_head, d, ng) {
            // On Volta's tensor cores (from Strata-AC922 52a35fe): the key gather, mask and
            // bias in the op.
            qsa_attn::scores(
                ctx,
                qg,
                pooled,
                w,
                inp.pool_vis,
                Some(inp.pool_bias),
                Some(inp.pool_cells),
            )
        } else if own_top && qsa_attn::scores_exact_fit(q.n_head, d, ng) {
            // ggml's CUDA scores, mask and bias, bit for bit, in one op.
            let (k, c) = exact_keys();
            qsa_attn::scores_exact(ctx, qg, k, c, w, inp.pool_vis, inp.pool_bias, prompt)
        } else if own_top
            && crate::model::cluster_select::on_cuda()
            && qsa_attn::scores_dec_fit(q.n_head, d, ng, pooled)
        {
            // Decode steps (#1245): ggml's chain bit for bit in one op that reads the F16 pool
            // keys in place (the chain's F32 copy of every listed key grew with the context).
            qsa_attn::scores_dec(
                ctx,
                qg,
                pooled,
                inp.pool_cells,
                w,
                inp.pool_vis,
                inp.pool_bias,
            )
        } else {
            let mask = qsa_attn::pool_mask(ctx, inp.pool_vis, n_pool);
            ctx.add(ctx.lightning_indexer(qg, keys(), w, mask), inp.pool_bias)
        };
        pass.tap.tap("indexer_score", il, score);

        let n_top = n_pool.min(q.top_k as i64 / kpool);
        let top = if own_top && qsa_attn::own_top_k() {
            if crate::model::cluster_select::takes_top_k(score, n_top) {
                // Decode steps: the same picks on thread-block clusters (#554).
                crate::model::cluster_select::top_k(ctx, score, n_top)
            } else {
                qsa_attn::top_k(ctx, score, n_top)
            }
        } else {
            ctx.top_k(score, n_top as i32)
        };
        Ok((score, top))
    }

    /// Group `gi`'s selected positions in sparse-attention layer `il`, for the paged op (see
    /// [`qsa_attn::select`]).
    fn qsa_select<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (_, sh) = pass.groups().nth(gi).expect("group index");
        let inp = QsaInputs::from_slice(&pass.group[gi]);
        let ng = sh.tokens();
        // No positions for the tail: the tables list each token's incomplete pool up to
        // itself in sequence order (`QsaInputs::fill`), which is what it sees, as llama.cpp's
        // causal mask in token order. The first section of `pass.pos` is the M-RoPE position,
        // below the token's index for an image's tokens and the text after it (#1370).
        let pos = None;
        if sh.pick_all && !pass.tap.on {
            // Every token attends to every pool it sees: no indexer query, scores or top_k
            // (the same selection; the pool keys are still cached for later steps).
            let q = self.qwen4().qsa.as_ref().expect("sparse attention");
            self.qsa_pool_keys(pass, il, gi)?;
            let n_top = (sh.n_pool as i64).min((q.top_k / q.kpool) as i64);
            return Ok(qsa_attn::select_all(
                pass.ctx,
                inp.pool_vis,
                n_top,
                inp.pool_idxs,
                inp.tail_idxs,
                pos,
            ));
        }
        if let Some((c, cut, a, m)) = self.qsa_share(pass, il, gi) {
            // `--tp-seq-par` (#1176 r37, GLM's #560 r9-r12): each rank scores the pools and
            // picks the best for its share of the group's tokens only (the indexer has one key
            // head, so the mirrored graph did this for every token on every rank), then the
            // ranks all-gather the picks, exactly (I32), and select for every token from them
            // and the tokens' visible pools: the same rows as without.
            let (_, top) = self.qsa_top(pass, il, gi, iq, true, Some((a, m)))?;
            let top = crate::tp_net::seq_par::all_gather_i32(pass.ctx, c, top, ng as i64, cut);
            return Ok(qsa_attn::select_vis(
                pass.ctx,
                top,
                inp.pool_vis,
                inp.pool_idxs,
                inp.tail_idxs,
                pos,
            ));
        }
        let chunks = qsa_score_chunks(ng);
        let smallest = chunks.iter().map(|c| c.1).min().unwrap_or(0);
        if chunks.len() > 1
            && chunks.iter().all(|c| c.0 % QSA_SCORE_ALIGN == 0)
            && !pass.tap.on
            && self.qsa_takes_own(ng, sh.n_pool)
            && self.qsa_takes_own(smallest, sh.n_pool)
        {
            return self.qsa_select_chunked(pass, il, gi, iq, &chunks);
        }
        let (score, top) = self.qsa_top(pass, il, gi, iq, true, None)?;
        Ok(qsa_attn::select(
            pass.ctx,
            top,
            score,
            inp.pool_idxs,
            inp.tail_idxs,
            pos,
        ))
    }

    /// Whether a group of `tokens` tokens listing `n_pool` pools takes
    /// [`qsa_attn::scores_exact`] and [`qsa_attn::top_k`] in [`Self::qsa_top`] on the CUDA
    /// paged path: no tensor-core scores, at least the exact scores' tokens, the own `top_k`
    /// and more rows than the cluster `top_k` takes. Those ops give each token the same bits
    /// whatever tokens share its graph (its scores one FMA chain over the dims and heads in
    /// order, its picks one CTA's), which [`Self::qsa_share`] and [`Self::qsa_select_chunked`]
    /// rely on.
    fn qsa_takes_own(&self, tokens: usize, n_pool: usize) -> bool {
        let Some(q) = self.qwen4().qsa.as_ref() else {
            return false;
        };
        let (ng, np) = (tokens as i64, n_pool as i64);
        let n_top = np.min(q.top_k as i64 / q.kpool as i64);
        let row = 4 * n_pool;
        let nb = [4, row, row * tokens, row * tokens];
        !qsa_attn::scores_fit(q.n_head, q.head_dim, ng)
            && qsa_attn::scores_exact_fit(q.n_head, q.head_dim, ng)
            && qsa_attn::own_top_k()
            && !crate::model::cluster_select::topk_fits(types::F32, [np, ng, 1, 1], nb, n_top)
    }

    /// [`Self::qsa_select`] of a prompt group of more than [`QSA_SCORE_CHUNK`] tokens, chunk by
    /// chunk (#1183): each chunk of [`qsa_score_chunks`] scores the pools for its tokens, picks
    /// the best and selects into its tokens' rows of the group's selection
    /// ([`qsa_attn::select_rows`], then [`qsa_attn::select_into`] in place). The scores (F32 `[n_pool,
    /// tokens]`, the step's one buffer that grows with tokens times context) are freed after
    /// their chunk's select, so the chunks reuse one chunk's memory: the step's compute buffer
    /// grows about linearly in its tokens instead of with tokens times context.
    ///
    /// The same rows, bit for bit, as the whole group's [`qsa_attn::scores_exact`],
    /// [`qsa_attn::top_k`] and [`qsa_attn::select`] ([`Self::qsa_takes_own`] holds for the
    /// group and every chunk): a token's scores are one FMA chain of its own query over the
    /// dims and heads in order plus its mask and the pool's bias, in a tile of the same 64
    /// tokens (chunks start on multiples of [`QSA_SCORE_ALIGN`]); its picks are one CTA's
    /// over its row; its selection reads only its own picks, scores, tail and position. The
    /// pooled keys, bias and pool members are the group's, shared by every chunk.
    fn qsa_select_chunked<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        chunks: &[(usize, usize)],
    ) -> Result<Tensor<'a>, ModelError> {
        let (off, sh) = pass.groups().nth(gi).expect("group index");
        let q = self.qwen4().qsa.as_ref().expect("sparse attention");
        let ctx = pass.ctx;
        let inp = QsaInputs::from_slice(&pass.group[gi]);
        let (d, kpool) = (q.head_dim, q.kpool as i64);
        let n_pool = sh.n_pool as i64;
        let n_top = n_pool.min(q.top_k as i64 / kpool);
        let pooled = self.qsa_pool_keys(pass, il, gi)?;
        // The F16 pool keys in place where they can be (#1248), else one F32 copy for every
        // chunk.
        let (keys, cells) = if qsa_attn::scores_keys_in_place(pooled) {
            (pooled, Some(inp.pool_cells))
        } else {
            let keys = ctx.reshape_3d(ctx.get_rows(pooled, inp.pool_cells), d, 1, n_pool);
            (keys, None)
        };
        let qnb = iq.nb();
        let ng = chunks.iter().map(|c| c.0 + c.1).max().unwrap_or(0) as i64;
        // As in qsa_top: the tensor-core scores for prompt groups only.
        let prompt = sh.n_tok > 1 && !sh.verify;
        // The first chunk's select makes the group's rows, each later one writes its rows over
        // them in place (no concat: the rows are written once).
        let mut rows: Option<Tensor<'a>> = None;
        for &(a, m) in chunks {
            let (a, m) = (a as i64, m as i64);
            let first = off as usize + a as usize;
            let qg = ctx.view_3d(iq, [d, q.n_head, m], [qnb[1], qnb[2]], first * qnb[2]);
            let w = ctx.fill(
                ctx.new_tensor(types::F32, &[q.n_head, m]),
                1.0 / (d as f32).sqrt(),
            );
            let vis = crate::model::core::cols(ctx, inp.pool_vis, a, m);
            let score = qsa_attn::scores_exact(ctx, qg, keys, cells, w, vis, inp.pool_bias, prompt);
            let top = qsa_attn::top_k(ctx, score, n_top);
            let tail = crate::model::core::cols(ctx, inp.tail_idxs, a, m);
            // No positions for the tail, as in `qsa_select` (#1370).
            let pos = None;
            let pidx = inp.pool_idxs;
            rows = Some(match rows {
                None => qsa_attn::select_rows(ctx, top, score, pidx, tail, pos, ng),
                Some(r) => qsa_attn::select_into(ctx, r, a, top, score, pidx, tail, pos),
            });
        }
        Ok(rows.expect("no chunks"))
    }

    /// Where group `gi` of sparse-attention layer `il` runs its indexer on this rank's share of
    /// its tokens (#1176 r37): under `--tp-seq-par` in a group of at least its tokens, in the
    /// model's own layers (not the MTP head's) without a trace, where the whole group would
    /// take [`qsa_attn::scores_exact`] and [`qsa_attn::top_k`] and so would every share (each
    /// token's scores and picks then the same bits whatever the columns around it). Returns
    /// the communicator, the cut between the shares ([`qsa_share_cut`]) and this rank's share
    /// `(first, count)` of the group's tokens. `LEGION_DEBUG_QWEN4_QSA_SHARE=0`: never (every
    /// rank scores every token, the way before), for A/B runs.
    fn qsa_share(&self, pass: &Pass<'_>, il: usize, gi: usize) -> Option<(i32, usize, i64, i64)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            std::env::var_os("LEGION_DEBUG_QWEN4_QSA_SHARE").is_none_or(|v| v != "0")
        });
        if !on || pass.tap.on || il >= self.hp.n_layer {
            return None;
        }
        let (_, sh) = pass.groups().nth(gi).expect("group index");
        let q = self.qwen4().qsa.as_ref()?;
        let ng = sh.tokens();
        let (c, rank, ranks) = self.tp_seq_par(ng as i64)?;
        let cut = if sh.n_seqs == 1 {
            qsa_share_cut(ng, sh.n_pool, q.kpool)
        } else {
            0
        };
        let fewest = (0..ranks)
            .map(|r| crate::tp_net::seq_par::share_cut(ng, r, ranks, cut).1)
            .min()
            .unwrap_or(0) as i64;
        if !self.qsa_takes_own(ng, sh.n_pool)
            || !qsa_attn::scores_exact_fit(q.n_head, q.head_dim, fewest)
        {
            return None;
        }
        let (a, m) = crate::tp_net::seq_par::share_cut(ng, rank, ranks, cut);
        Some((c, cut, a as i64, m as i64))
    }

    /// The attention mask of group `gi` in sparse-attention layer `il` for the gather path: its
    /// causal mask `mask` plus -inf on every key not selected ([`Self::qsa_top`]'s pools plus
    /// the token's incomplete pool), as llama.cpp's `build_qsa_sel` builds it.
    fn qsa_mask<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        mask: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (score, top) = self.qsa_top(pass, il, gi, iq, false, None)?;
        let (_, sh) = pass.groups().nth(gi).expect("group index");
        let q = self.qwen4().qsa.as_ref().expect("sparse attention");
        let ctx = pass.ctx;
        let inp = QsaInputs::from_slice(&pass.group[gi]);
        let kpool = q.kpool as i64;
        let n_pool = sh.n_pool as i64;
        let ng = sh.tokens() as i64;
        let n_kv = sh.n_kv as i64;
        let n_top = top.ne()[0];
        // The top pools' members, then the tail (n_kv for missing cells).
        let sel_idx = ctx.get_rows(inp.pool_idxs, ctx.reshape_1d(top, n_top * ng));
        let sel_idx = ctx.reshape_2d(sel_idx, kpool * n_top, ng);
        let sel_idx = ctx.concat(sel_idx, inp.tail_idxs, 0);
        let n_sel = sel_idx.ne()[0];

        // Scatter zeros for the selected cells into an all -inf row; every dead slot (an
        // invisible pool, a missing tail cell) goes to its own dump row n_kv + slot.
        let mask_all = ctx.fill(
            ctx.new_tensor(types::F32, &[n_kv + n_sel, 1, 1, 1]),
            f32::NEG_INFINITY,
        );
        let mask_all = ctx.repeat_4d(mask_all, [n_kv + n_sel, ng, 1, 1]);
        let mask_all = ctx.reshape_3d(mask_all, 1, n_kv + n_sel, ng);
        let zeros = ctx.fill(ctx.new_tensor(types::F32, &[n_sel, 1, 1, 1]), 0.0);
        let zeros = ctx.reshape_3d(ctx.repeat_4d(zeros, [n_sel, ng, 1, 1]), 1, n_sel, ng);
        let top_score = ctx.get_rows(ctx.reshape_3d(score, 1, n_pool, ng), top);
        let live_pool = ctx.clamp(ctx.scale_bias(top_score, 1.0, 1.0), 0.0, 1.0);
        let live_pool = ctx.reshape_2d(
            ctx.repeat_4d(live_pool, [kpool, n_top, ng, 1]),
            kpool * n_top,
            ng,
        );
        let live_tail = ctx.cast(inp.tail_idxs, types::F32);
        let live_tail = ctx.clamp(ctx.scale_bias(live_tail, -1.0, n_kv as f32), 0.0, 1.0);
        let live = ctx.concat(live_pool, live_tail, 0);
        let dump = ctx.scale_bias(ctx.cumsum(ctx.fill(live, 1.0)), 1.0, (n_kv - 1) as f32);
        let idx_f = ctx.cast(sel_idx, types::F32);
        let idx_f = ctx.add(ctx.mul(ctx.sub(idx_f, dump), live), dump);
        let sel_idx = ctx.cast(idx_f, types::I32);
        let sel = ctx.set_rows(mask_all, zeros, ctx.reshape_3d(sel_idx, n_sel, ng, 1));
        let row = sel.nb()[2];
        let [_, mt, m2, m3] = mask.ne();
        let sel = ctx.view_4d(
            sel,
            [n_kv, mt, m2, m3],
            [row, row * mt as usize, row * (mt * m2) as usize],
            0,
        );
        Ok(ctx.add(sel, mask))
    }
}

impl Model {
    /// The qwen4exp hyperparameters of this model.
    fn qwen4(&self) -> &Qwen4Params {
        params(&self.hp).expect("a qwen4exp model")
    }

    /// The indexer's `top_k` (cells per token), for the slot cache's sizing guard
    /// (`slot_cache::guard_tokens`); 0 without sparse attention. Safe on every model: the
    /// load path asks this before knowing whether the model is qwen4exp at all, so a
    /// non-qwen4exp model answers 0 instead of panicking in `qwen4()`.
    pub fn qsa_top_k(&self) -> usize {
        params(&self.hp)
            .and_then(|q| q.qsa.as_ref())
            .map_or(0, |q| q.top_k)
    }
}

impl Qwen4Params {
    /// The sparse-attention tables of a group's inputs (the first ones).
    fn qsa_inputs_len(&self) -> usize {
        if self.qsa.is_some() { 8 } else { 0 }
    }

    /// The MoE row map of a pass that is one verify group ([`pad_rows`]); `None` otherwise.
    fn moe_rows<'a>(&self, pass: &Pass<'a>) -> Option<Tensor<'a>> {
        match (pass.group.as_slice(), pass.shape) {
            ([g], [sh]) if sh.verify => g.get(self.qsa_inputs_len()).copied(),
            _ => None,
        }
    }
}

impl Arch for Qwen4Params {
    fn name(&self) -> &'static str {
        "qwen4exp"
    }

    /// The head's layer is a sparse-attention layer (its ratio above 0): its passes take the
    /// per-group inputs as the target's sparse layers do.
    fn mtp_sparse(&self) -> bool {
        self.qsa.as_ref().is_some_and(|q| q.layer(q.head))
    }

    fn default_spec_k(&self) -> Option<usize> {
        // MTP verify steps read the experts of every drafted token; two drafts performed
        // better than one, three or four in measured chats.
        Some(2)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn same(&self, other: &dyn Arch) -> bool {
        same_as(self, other)
    }

    fn is_recurrent(&self, hp: &Hparams, il: usize) -> bool {
        crate::model::qwen35::is_delta_net(hp, il)
    }

    fn state_captures(&self) -> bool {
        true
    }

    fn sigmoid_gate(&self) -> bool {
        true
    }

    fn residual_streams(&self) -> i64 {
        self.hc.n
    }

    fn token_rows(&self, _hp: &Hparams, layers: &Range<usize>) -> i64 {
        self.ple
            .as_ref()
            .filter(|p| layers.contains(&p.layer))
            .map_or(0, |p| p.head_dim * p.n_heads() as i64)
    }

    fn token_conv(&self, hp: &Hparams) -> Option<TokenConv> {
        self.ple.as_ref().map(|p| TokenConv {
            layer: p.layer,
            history: p.history(),
            width: self.hc.n * hp.n_embd,
            n_hist: p.ngram - 1,
        })
    }

    fn ngram_table(&self) -> bool {
        self.ple.is_some()
    }

    /// The sparse-attention tables, then the MoE row map ([`pad_rows`], I32 `[tokens]`).
    fn group_inputs_len(&self) -> usize {
        self.qsa_inputs_len() + pad_rows::on() as usize
    }

    fn group_inputs<'a>(&self, ctx: &'a Context, g: &GroupShape, i: usize) -> Vec<Tensor<'a>> {
        let mut v = match &self.qsa {
            Some(q) => QsaInputs::new(ctx, q.kpool, g, i).list().to_vec(),
            None => Vec::new(),
        };
        if pad_rows::on() {
            let rows = ctx.new_tensor(types::I32, &[g.tokens() as i64]);
            v.push(rows.named(&format!("moe_rows-{i}")).as_input());
        }
        v
    }

    fn verify_row_map<'a>(&self, pass: &Pass<'a>) -> Option<Tensor<'a>> {
        self.moe_rows(pass)
    }

    fn group_pools(&self, g: &Group<'_>) -> (usize, usize) {
        let kpool = self.qsa.as_ref().map_or(0, |q| q.kpool);
        (
            step_pools_listed(g, kpool, STEP_POOL_STEPS.load(Ordering::Relaxed)),
            step_pools_new(g, kpool),
        )
    }

    /// A token sees at most its sequence's complete pools, `(n_past + n_tok) / kpool` at the
    /// step's end; when no sequence has more than the indexer picks (`top_k / kpool`: contexts
    /// up to `top_k` positions), `top_k` keeps every visible pool.
    fn group_picks_all(&self, g: &Group<'_>) -> bool {
        let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
        self.qsa.as_ref().is_some_and(|q| {
            qsa_attn::pick_all()
                && q.kpool > 0
                && g.seqs
                    .iter()
                    .all(|s| (s.n_past + n_tok) / q.kpool <= q.top_k / q.kpool)
        })
    }

    /// How many position passes the prompt attention of a group of more than
    /// [`qsa_attn::DECODE_TOKENS`] tokens needs at its deepest position
    /// ([`qsa_attn::pass_positions`] each, at least 1; #1375): the launcher takes the passes
    /// past one, instead of keying them on the block table's width (the context size). 0 for
    /// smaller groups and with the passes off.
    fn group_depth(&self, g: &Group<'_>) -> usize {
        if self.qsa.is_none() {
            return 0;
        }
        pass_depth(g, qsa_attn::pass_positions())
    }

    /// The sparse-attention tables and the per-layer embedding rows.
    fn fill_inputs(
        &self,
        m: &Model,
        inputs: &Inputs<'_>,
        groups: &[Group<'_>],
        shape: &[GroupShape],
        rec: &StatePool,
        kv: &KvPool,
        spec: Option<&SpecPool>,
        sink: &mut dyn InputSink,
    ) {
        if let Some(q) = &self.qsa {
            for ((g, sh), t) in groups.iter().zip(shape).zip(&inputs.group) {
                QsaInputs::from_slice(t).fill(q.kpool, g, sh, kv, sink);
            }
        }
        for ((g, sh), t) in groups.iter().zip(shape).zip(&inputs.group) {
            if let Some(&rows) = t.get(self.qsa_inputs_len()) {
                let map = if sh.verify {
                    pad_rows::map(g.seqs.iter().map(|s| s.tokens), sh.n_tok)
                } else {
                    (0..sh.tokens() as i32).collect()
                };
                sink.i32(rows, &map);
            }
        }
        m.fill_ple(inputs, groups, rec, spec, sink);
    }

    fn index_dim(&self) -> i64 {
        self.qsa.as_ref().map_or(0, |q| q.head_dim)
    }

    fn indexed(&self, il: usize) -> bool {
        self.qsa.as_ref().is_some_and(|q| q.layer(il))
    }

    fn pool_key_rows(&self) -> usize {
        self.qsa.as_ref().map_or(0, |q| q.kpool)
    }

    fn chunks_step_scores(&self, hp: &Hparams, tokens: usize) -> bool {
        // `qsa_select`'s chunks (#1183) on the CUDA paged path: [`QSA_SCORE_CHUNK`] tokens at
        // most, with the exact scores and the own `top_k` (not ggml's, nor Volta's
        // tensor-core scores).
        let chunk = QSA_SCORE_CHUNK as i64;
        tokens >= QSA_SCORE_CHUNK
            && self.qsa.as_ref().is_some_and(|q| {
                // The sparse layers take the paged op at all ([`Self::paged_for`]'s Auto rule).
                qsa_attn::supported(hp.head_dim, hp.n_head, hp.n_head_kv)
                    && q.top_k / q.kpool <= qsa_attn::CUDA_MAX_TOP
                    && !qsa_attn::scores_fit(q.n_head, q.head_dim, chunk)
                    && qsa_attn::scores_exact_fit(q.n_head, q.head_dim, chunk)
                    && qsa_attn::own_top_k()
            })
    }

    /// The sparse attention kernels read F16, or q8_0 / q4_0 K and V (#263); dense attention
    /// layers (none in Qwen3.8-Flash-Next) what the paged kernels read.
    fn sparse_reads(&self, hp: &Hparams, types: crate::model::core::KvTypes) -> bool {
        let dense = (0..hp.n_layer)
            .filter(|&il| hp.is_attention(il))
            .any(|il| !self.qsa.as_ref().is_some_and(|q| q.layer(il)));
        qsa_attn::reads_types(types) && (!dense || crate::model::core::paged::reads_types(types))
    }

    fn sparse_keys(&self) -> Option<(usize, usize)> {
        self.qsa.as_ref().map(|q| (q.top_k, q.kpool))
    }

    /// Sparse attention decides per step ([`Self::paged_for`]), so with it this is false.
    fn paged(&self, m: &Model, kv: &KvPool) -> bool {
        if self.qsa.is_some() {
            return false;
        }
        m.paged_default(kv)
    }

    /// For sparse attention the paged path is the [`qsa_attn`] op, which reads each query's
    /// selected keys only; the gather path computes dense attention over the span and masks
    /// it, which needs `span × tokens × heads` scores (gigabytes per layer for a decode batch
    /// at long context). With [`Attention::Auto`] every step pages on CUDA: prompt chunks one
    /// CTA per token and kv head, decode and verify steps with each token's selection split
    /// over several CTAs (see [`qsa_attn::attention`]).
    fn paged_for(&self, m: &Model, kv: &KvPool, _groups: &[Group<'_>]) -> bool {
        let hp = &m.hp;
        let Some(q) = self.qsa.as_ref() else {
            return self.paged(m, kv);
        };
        match m.attention_mode() {
            Attention::Gather => false,
            Attention::Paged => true,
            Attention::Auto => {
                // Dense attention layers (if any) would take the paged kernels.
                let layers_ok = (0..hp.n_layer).filter(|&il| hp.is_attention(il)).all(|il| {
                    q.layer(il)
                        || (crate::model::core::paged::supported(
                            hp.head_dim,
                            hp.n_head,
                            hp.n_head_kv,
                        ) && crate::model::core::paged::reads_types(kv.types()))
                });
                cfg!(feature = "cuda")
                    && !kv.is_host()
                    && layers_ok
                    && qsa_attn::supported(hp.head_dim, hp.n_head, hp.n_head_kv)
                    && q.top_k / q.kpool <= qsa_attn::CUDA_MAX_TOP
            }
        }
    }

    fn index_query<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        m.qsa_prepare(pass, il, h)
    }

    fn sparse_paged<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        [q, k, v]: [Tensor<'a>; 3],
        table: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let sel = m.qsa_select(pass, il, gi, iq)?;
        let depth = pass.groups().nth(gi).map_or(0, |(_, sh)| sh.depth);
        let span = depth as i64 * qsa_attn::pass_positions() as i64;
        let span = span.min(i32::MAX as i64) as i32;
        // The slot cache (docs/kv-slot-cache.md §4.5): the decode and verify steps resolve
        // before the attention reads, and the attention reads what the resolve placed; the
        // prompt steps bypass (§4.6) and read the pools alone.
        let tokens = q.ne()[2] * q.ne()[3];
        // With the pool's authoritative copy entirely in the host tier (device span zero,
        // docs §4.2) the streaming path serves every step, prompt included — there is no
        // device-resident pool to read directly. And while the runtime bypass stands
        // (§4.6), the machinery is down and the attention reads the pools.
        let streamed = pass.kv.hbm_blocks() == 0;
        let resolve = if !pass.kv.slot_bypass() && (streamed || tokens <= qsa_attn::DECODE_TOKENS) {
            qsa_slot::resolve(
                pass.ctx,
                pass.kv,
                il,
                sel,
                table,
                k,
                v,
                !m.hp.kv_has_v(il),
                pass.kv.take_slot_clear(),
                pass.kv_mirror.borrow().clone(),
            )
        } else {
            None
        };
        let resolved = resolve.is_some();
        let slots = if resolved {
            // A K-only layer's slots have no V: the attention never reads one, and the resolve
            // copies no V run for it (`k_only`).
            pass.kv
                .slot_tensors(il)
                .map(|(sk, sv, map)| (sk, sv.unwrap_or(sk), map))
        } else {
            None
        };
        Ok(qsa_attn::attention_resolved(
            pass.ctx, q, k, v, table, sel, span, slots, resolve,
        ))
    }

    fn sparse_mask<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        mask: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        m.qsa_mask(pass, il, gi, iq, mask)
    }

    /// The hyper-connection stack ([`Model::hc_layers`]). For an MTP head (`pass.mtp`) a
    /// capture is the residual streams of the last layer, which is what that head reads. For
    /// a draft model (DFlash, #1373) a capture of layer `il` is the next layer's block input
    /// (its attention mixer's output, after the per-layer embedding), and of the last layer
    /// the final mixer's output, `[n_embd, n]` each: the `block_input` tap of vLLM's Qwen4Exp
    /// (vllm#72364, its aux layer `il + 1`), which RadixArk's Qwen4-35B-A3B DFlash 2 drafter
    /// reads.
    fn layers<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: &[usize],
        layers: Range<usize>,
    ) -> Result<(Tensor<'a>, Vec<(usize, Tensor<'a>)>), ModelError> {
        let n_layer = m.hp.n_layer;
        let last = layers.end == n_layer;
        if pass.mtp {
            assert!(
                capture.iter().all(|&il| il + 1 == n_layer),
                "an MTP head reads the last layer only"
            );
            let (out, all, _) = m.hc_layers(pass, x, last && !capture.is_empty(), &[], layers)?;
            return Ok((out, all.map(|r| (n_layer - 1, r)).into_iter().collect()));
        }
        let (out, _, taps) = m.hc_layers(pass, x, false, capture, layers)?;
        Ok((out, taps))
    }

    /// A draft model's capture of layer `il` is the next layer's block input
    /// ([`Self::layers`]), of the last layer the final mixer's output.
    fn capture_runs_in(&self, il: usize, n_layer: usize) -> usize {
        tap_block(il, n_layer).unwrap_or(n_layer.saturating_sub(1))
    }

    /// The last layer ends in the final mixer over the output rows.
    fn output_ready(&self) -> bool {
        true
    }

    /// Two DGX Sparks, the NVFP4 checkpoint's BF16 head: the same text split, 1 to 16 users
    /// (#1176).
    fn head_splits(&self) -> bool {
        true
    }

    fn mtp(&self) -> bool {
        true
    }

    fn mtp_head(&self, hp: &Hparams, gguf: &GgufFile) -> Result<ArchRef, ModelError> {
        self.check_mtp_head(hp, gguf)
    }

    fn build_mtp<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        kv: &'a KvPool,
        rec: &'a StatePool,
        shape: &'a [GroupShape],
    ) -> Result<(Graph<'a>, MtpGraph<'a>), ModelError> {
        m.build_mtp_qwen4(ctx, kv, rec, shape)
    }
}
