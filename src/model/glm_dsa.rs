//! `glm-dsa` (GLM-5, GLM-5.1 and, as published so far, GLM-5.4; text model), following
//! llama.cpp's `src/models/glm-dsa.cpp` (MIT) and the Apache-2.0 `GlmMoeDsa` modeling code
//! (read for the math):
//!
//! - **Attention**: multi-head latent attention. Low-rank queries (`attn_q_a` → RMS norm →
//!   `attn_q_b`, heads of `k_nope + k_rot`), one cached row per position of the normed
//!   latent (`kv_lora`) and a shared key (`k_rot`), both from `attn_kv_a_mqa`. RoPE on the
//!   last `k_rot` dimensions of the query heads and of the shared key, rotating adjacent pairs
//!   (`rope_interleave`). The queries' first `k_nope` dimensions are absorbed into the latent
//!   space per head (`attn_k_b`), so every head attends over the cached rows as they are; the
//!   values are the latents, taken back out per head by `attn_v_b`, then `attn_output`.
//! - **DSA**: a lightning indexer picks the `index_topk` positions each token attends to. While
//!   a sequence has at most that many positions, it picks all of them, and the attention is
//!   exactly the dense one this module runs. Longer contexts need the indexer's selection,
//!   which is not here yet: the native context is capped at `index_topk` and a step past it is
//!   refused ([`GlmDsaParams::top_k`]). The indexer's weights load with the rest.
//! - **MoE**: after the first `leading_dense_block_count` dense SwiGLU layers, a sigmoid router
//!   with a selection bias (`noaux_tc`, one group), the chosen weights normalized and scaled,
//!   SwiGLU experts, one shared expert.
//! - **Loop (GLM-5.4)**: as described so far (no config is public yet), GLM-5.4 is the GLM-5
//!   stack whose blocks `start..end` run `count` times per token. Every run of a block is a
//!   layer slot of its own (its own KV cache); the slots run in order, slot `il` with the
//!   weights of block [`GlmDsaParams::phys`]`(il)`. The loop comes from the checkpoint
//!   (`loop.*` keys, which [`crate::hf`] fills from a few plausible config spellings) or from
//!   `legion serve --glm-loop START:END:COUNT` ([`set_loop_override`]); a checkpoint named
//!   GLM-5.4 without either is refused.
//!
//! Every computation is a Legion op: GLM-5.3-Flash's [`glm_ops`] (linear, norms, router, GLU),
//! DeepSeek-V4.1's RoPE ([`ds41_ops::rope`]), Kimi-K3's MLA attention ([`kimi_ops::attn`]),
//! Inkling-2's or the fused MoE op's expert products, and [`ops::rows_cat`]. Not yet: the
//! indexer's sparse selection past `index_topk`, the MTP head, pipeline stages, tensor
//! parallelism, host-resident experts, the vision tower.

pub mod ops;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tiny;

use std::ops::Range;
use std::sync::Mutex;

use crate::ggml::{Context, Tensor, types};
use crate::gguf::GgufFile;
use crate::model::core::arch::same_as;
use crate::model::core::state::KvPool;
use crate::model::core::{
    Arch, ArchRef, Attention, AttnInputs, Group, Hparams, KV_BLOCK, Model, ModelError, Pass,
};
use crate::model::deepseek41::ops as ds41_ops;
use crate::model::glm5next::ops as glm_ops;
use crate::model::inkling2::ops as ink_ops;
use crate::model::kimik3::ops as kimi_ops;
use crate::model::{moe_ffn, nvfp4_mm};

/// The GGUF architecture (llama.cpp's).
pub const ARCH: &str = "glm-dsa";

/// A looped block range: blocks `start..end` run `count` times per token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmLoop {
    pub start: usize,
    /// One past the last looped block.
    pub end: usize,
    pub count: usize,
}

impl GlmLoop {
    /// `START:END:COUNT` with `END` the last looped block (inclusive, as the published
    /// "layers 27-54 run twice" reads: `27:54:2`).
    pub fn parse_arg(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.split(':').map(str::trim).collect();
        let [a, b, c] = parts[..] else {
            return Err(format!("`{s}`: expected START:END:COUNT, e.g. 27:54:2"));
        };
        let num = |v: &str| {
            v.parse::<usize>()
                .map_err(|_| format!("`{s}`: `{v}` is not a number"))
        };
        let (start, last, count) = (num(a)?, num(b)?, num(c)?);
        if last < start || count < 1 {
            return Err(format!(
                "`{s}`: END must be at least START and COUNT at least 1"
            ));
        }
        Ok(Self {
            start,
            end: last + 1,
            count,
        })
    }
}

/// [`set_loop_override`]'s value.
static LOOP_OVERRIDE: Mutex<Option<GlmLoop>> = Mutex::new(None);

/// The loop that `glm-dsa` checkpoints loaded from now on run, whatever their own keys say
/// (`legion serve --glm-loop`); `None`: the checkpoint's. `count` 1 runs the plain stack.
pub fn set_loop_override(l: Option<GlmLoop>) {
    *LOOP_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = l;
}

fn loop_override() -> Option<GlmLoop> {
    *LOOP_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a model name says GLM-5.4 (`GLM-5.4`, `glm_5.4`, `GLM5.4-FP8`, ...), whose
/// checkpoints must carry a loop.
pub fn named_glm54(name: &str) -> bool {
    let n: String = name
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .collect();
    n.contains("glm5.4")
}

/// The GLM-5 hyperparameters beyond [`Hparams`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlmDsaParams {
    /// Blocks (weights) of the decoder, the MTP block not counted.
    pub n_phys: usize,
    /// The looped blocks, if any (`count` ≥ 2).
    pub looped: Option<GlmLoop>,
    /// Leading blocks with a dense FFN.
    pub n_dense: usize,
    pub q_lora: i64,
    pub kv_lora: i64,
    /// Query and key widths without RoPE (`qk_nope_head_dim`) and with (`qk_rope_head_dim`),
    /// and the value width per head.
    pub k_nope: i64,
    pub k_rot: i64,
    pub v_head: i64,
    pub rope_base: f32,
    /// The indexer's budget: positions a token attends to (all of them up to this many).
    pub top_k: usize,
    pub weights_norm: bool,
    pub weights_scale: f32,
}

impl GlmDsaParams {
    /// Layer slots: every block once, the looped ones `count` times.
    pub fn n_slots(&self) -> usize {
        match self.looped {
            Some(l) => self.n_phys + (l.count - 1) * (l.end - l.start),
            None => self.n_phys,
        }
    }

    /// The block slot `il` runs: slots in the order a token goes through them (the blocks
    /// before the loop, the looped ones pass after pass, the rest).
    pub fn phys(&self, il: usize) -> usize {
        let Some(l) = self.looped else {
            return il;
        };
        let span = l.end - l.start;
        let looped_end = l.start + l.count * span;
        if il < l.start {
            il
        } else if il < looped_end {
            l.start + (il - l.start) % span
        } else {
            il - (l.count - 1) * span
        }
    }

    /// The pass (0-based) slot `il` is of its block's runs.
    pub fn pass_of(&self, il: usize) -> usize {
        match self.looped {
            Some(l) if il >= l.start && il < l.start + l.count * (l.end - l.start) => {
                (il - l.start) / (l.end - l.start)
            }
            _ => 0,
        }
    }
}

/// The GLM-5 parameters of `hp`, if it is a `glm-dsa` model.
pub fn params(hp: &Hparams) -> Option<&GlmDsaParams> {
    hp.arch.as_any().downcast_ref::<GlmDsaParams>()
}

/// The loop of a `glm-dsa` GGUF: `over` ([`loop_override`]), else its `loop.start` / `loop.end`
/// (exclusive) / `loop.count` keys, else none; a model named GLM-5.4 without either is an
/// error.
fn read_loop(
    g: &GgufFile,
    n_phys: usize,
    over: Option<GlmLoop>,
) -> Result<Option<GlmLoop>, ModelError> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let keys = ["loop.start", "loop.end", "loop.count"].map(|k| g.get_u64(&key(k)));
    let named = ["general.name", "general.basename", "general.finetune"]
        .iter()
        .filter_map(|k| g.get_str(k))
        .find(|n| named_glm54(n));
    let l = match (over, keys) {
        (Some(l), _) => l,
        (None, [Some(s), Some(e), Some(c)]) => GlmLoop {
            start: s as usize,
            end: e as usize,
            count: c as usize,
        },
        (None, [None, None, None]) => {
            if let Some(name) = named {
                return Err(ModelError::Unsupported(format!(
                    "`{name}` without its loop: a GLM-5.4 checkpoint needs the looped layers \
                     (`{ARCH}.loop.start` / `loop.end` / `loop.count`, or from safetensors \
                     the config's loop keys); pass `--glm-loop START:END:COUNT` (e.g. \
                     27:54:2) until its config is known, and running it as plain GLM-5"
                )));
            }
            return Ok(None);
        }
        (None, _) => {
            return Err(ModelError::Metadata(key(
                "loop.start / loop.end / loop.count (all three or none)",
            )));
        }
    };
    if l.count == 0 || l.start >= l.end || l.end > n_phys {
        return Err(ModelError::Layout(format!(
            "glm-dsa: a loop over blocks {}..{} ({} times) of {n_phys}",
            l.start, l.end, l.count
        )));
    }
    Ok((l.count > 1).then_some(l))
}

/// Warns once that the context is capped at the indexer's budget.
fn warn_cap(native: u64, top_k: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            native,
            top_k,
            "glm-dsa: the DSA indexer's sparse selection is not in Legion yet: the context is \
             capped at index_topk, where every position is selected (exactly the dense \
             attention)"
        );
    });
}

pub(crate) fn parse(g: &GgufFile) -> Result<Hparams, ModelError> {
    parse_with(g, loop_override())
}

/// [`parse`] with the loop `over` in place of the checkpoint's, if given.
pub(crate) fn parse_with(g: &GgufFile, over: Option<GlmLoop>) -> Result<Hparams, ModelError> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let u = |k: &str| -> Result<u64, ModelError> {
        g.get_u64(&key(k))
            .ok_or_else(|| ModelError::Metadata(key(k)))
    };
    let f = |k: &str| -> Result<f32, ModelError> {
        g.get(&key(k))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .ok_or_else(|| ModelError::Metadata(key(k)))
    };
    let flag = |k: &str| g.get(&key(k)).and_then(|v| v.as_bool()).unwrap_or(false);
    let unsupported = |what: String| Err(ModelError::Unsupported(what));

    if let Some(types) = g.get(&key("attention.indexer.types"))
        && !types
            .as_array()
            .is_some_and(|a| a.iter().all(|v| v.as_bool() != Some(false)))
    {
        return unsupported("GLM-5's shared indexer layers (attention.indexer.types)".into());
    }
    let n_all = u("block_count")? as usize;
    let nextn = g.get_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    let n_phys = n_all
        .checked_sub(nextn)
        .filter(|&n| n > 0)
        .ok_or_else(|| ModelError::Metadata(key("nextn_predict_layers")))?;
    let looped = read_loop(g, n_phys, over)?;
    if g.get_u64(&key("expert_gating_func")).unwrap_or(2) != 2 {
        return unsupported("a GLM-5 router other than sigmoid".into());
    }
    if g.get_u64(&key("expert_group_count")).unwrap_or(1) > 1 {
        return unsupported("GLM-5 with group-limited routing".into());
    }
    if g.get_u64(&key("expert_shared_count")).unwrap_or(1) > 1 {
        return unsupported("GLM-5 with more than one shared expert".into());
    }
    let kv_lora = u("attention.kv_lora_rank")? as i64;
    let k_rot = u("rope.dimension_count")? as i64;
    let k_mla = u("attention.key_length_mla")? as i64;
    let k_nope = k_mla - k_rot;
    if k_rot <= 0 || k_rot % 2 != 0 || k_nope <= 0 {
        return unsupported(format!(
            "GLM-5 MLA with {k_rot} rotated of {k_mla} key dimensions"
        ));
    }
    if kv_lora + k_rot > kimi_ops::ATTN_MAX_D {
        return unsupported(format!("an MLA cache row of {} values", kv_lora + k_rot));
    }
    if g.get(&key("rope.scaling.type")).is_some()
        || g.get(&key("rope.scaling.yarn_log_multiplier")).is_some()
    {
        return unsupported("GLM-5 with scaled RoPE (YaRN)".into());
    }
    let tensor = |name: &str| {
        g.tensor(name)
            .ok_or_else(|| ModelError::Tensor(name.into()))
    };
    let n_vocab = tensor("token_embd.weight")?
        .shape
        .get(1)
        .copied()
        .unwrap_or(1) as i64;
    let params = GlmDsaParams {
        n_phys,
        looped,
        n_dense: g.get_u64(&key("leading_dense_block_count")).unwrap_or(0) as usize,
        q_lora: u("attention.q_lora_rank")? as i64,
        kv_lora,
        k_nope,
        k_rot,
        v_head: u("attention.value_length_mla")? as i64,
        rope_base: f("rope.freq_base").unwrap_or(10_000.0),
        top_k: u("attention.indexer.top_k")? as usize,
        weights_norm: flag("expert_weights_norm"),
        weights_scale: f("expert_weights_scale").unwrap_or(1.0),
    };
    let n_expert = u("expert_count")? as i64;
    let n_expert_used = u("expert_used_count")? as i64;
    if params.n_dense < n_phys && !(1..=n_expert).contains(&n_expert_used) {
        return Err(ModelError::Layout(format!(
            "glm-dsa: {n_expert_used} experts per token of {n_expert} (`{}`)",
            key("expert_used_count")
        )));
    }
    if params.top_k == 0 {
        return Err(ModelError::Metadata(key("attention.indexer.top_k")));
    }
    let native = u("context_length")?;
    if native > params.top_k as u64 {
        warn_cap(native, params.top_k);
    }
    let n_layer = params.n_slots();
    if let Some(l) = looped {
        tracing::debug!(
            blocks = n_phys,
            loop_start = l.start,
            loop_end = l.end,
            passes = l.count,
            slots = n_layer,
            "glm-dsa: looped blocks, each pass a layer slot with its own KV cache"
        );
    }
    Ok(Hparams {
        n_layer,
        n_embd: u("embedding_length")? as i64,
        n_head: u("attention.head_count")? as i64,
        // MLA: one row per position, the latent and the shared rotated key.
        n_head_kv: 1,
        head_dim: kv_lora + k_rot,
        // The RoPE is the graph's own (on the queries' and the shared key's last dimensions).
        n_rot: 0,
        rope_sections: [0; 4],
        rope_freq_base: params.rope_base,
        n_ctx_train: native.min(params.top_k as u64).min(i32::MAX as u64) as i32,
        rms_eps: f("attention.layer_norm_rms_epsilon")?,
        moe: true,
        n_expert,
        n_expert_used,
        // No recurrent layers.
        full_attention_interval: 1,
        ssm_d_conv: 0,
        ssm_d_state: 0,
        ssm_n_group: 0,
        ssm_dt_rank: 1,
        ssm_d_inner: 0,
        n_vocab,
        arch: ArchRef::new(params),
    })
}

impl Arch for GlmDsaParams {
    fn name(&self) -> &'static str {
        ARCH
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn same(&self, other: &dyn Arch) -> bool {
        same_as(self, other)
    }

    fn is_recurrent(&self, _hp: &Hparams, _il: usize) -> bool {
        false
    }

    fn kv_dims(&self, hp: &Hparams, _il: usize) -> (i64, i64) {
        (hp.head_dim, 1)
    }

    /// The values are the latents of the key rows.
    fn kv_has_v(&self, _hp: &Hparams, _il: usize) -> bool {
        false
    }

    /// The attention op reads the rows in place through the block tables; an explicit
    /// `--attention gather` builds gather inputs, which [`Model::dsa_attn`] refuses.
    fn paged(&self, m: &Model, _kv: &KvPool) -> bool {
        m.attention_mode() != Attention::Gather
    }

    fn paged_for(&self, m: &Model, kv: &KvPool, _groups: &[Group<'_>]) -> bool {
        self.paged(m, kv)
    }

    /// Every sequence of the group within the indexer's budget: the selection is every
    /// position, which is what the dense attention computes.
    fn group_picks_all(&self, g: &Group<'_>) -> bool {
        let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
        g.seqs.iter().all(|s| s.n_past + n_tok <= self.top_k)
    }

    fn embed_tokens<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        tokens: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        Ok(Some(glm_ops::embed(
            ctx,
            m.w("token_embd.weight")?,
            tokens,
            1,
        )))
    }

    fn layers<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: &[usize],
        layers: Range<usize>,
    ) -> Result<(Tensor<'a>, Vec<(usize, Tensor<'a>)>), ModelError> {
        if !capture.is_empty() || layers != (0..m.hp.n_layer) {
            return Err(ModelError::Unsupported(format!(
                "GLM-5 over layers {layers:?} with captures {capture:?} (one stage, no captures)"
            )));
        }
        if let Some(sh) = pass.shape.iter().find(|sh| !sh.pick_all) {
            return Err(ModelError::Unsupported(format!(
                "GLM-5 past the indexer's {} positions (a step of {} x {} tokens): its sparse \
                 selection is not in Legion yet; keep --ctx-size at most {}",
                self.top_k, sh.n_seqs, sh.n_tok, self.top_k
            )));
        }
        Ok((m.dsa_layers(pass, x)?, Vec::new()))
    }

    /// The layers end in the output norm at the output rows.
    fn output_ready(&self) -> bool {
        true
    }

    fn head<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        x: Tensor<'a>,
    ) -> Result<Option<(Tensor<'a>, Tensor<'a>)>, ModelError> {
        let logits = m.glm_mm(ctx, "output.weight", x)?;
        Ok(Some((logits, glm_ops::argmax_wide(ctx, logits))))
    }

    /// Not wired to speculative verify steps yet.
    fn external_drafters(&self) -> bool {
        false
    }

    /// [`glm_ops::argmax_wide`] takes the first of the largest.
    fn argmax_first_of_ties(&self) -> bool {
        true
    }
}

impl Model {
    fn dsa(&self) -> &GlmDsaParams {
        params(&self.hp).expect("a glm-dsa model")
    }

    /// `blk.{ip}.{name}` (block `ip`'s weight) @ `x` by the weight's format
    /// ([`Model::glm_mm`]).
    fn dsa_mm<'a>(
        &'a self,
        ctx: &'a Context,
        ip: usize,
        name: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.glm_mm(ctx, &format!("blk.{ip}.{name}"), x)
    }

    /// Rows `rows` of block `ip`'s weight `name` (`[k, m]`) @ `x`: a view of the rows, whose
    /// values are contiguous ([`Model::glm_mm_w`]). A per-row scale is cut to the rows.
    fn dsa_mm_rows<'a>(
        &'a self,
        ctx: &'a Context,
        ip: usize,
        name: &str,
        rows: Range<i64>,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let full = format!("blk.{ip}.{name}");
        let w = self.w(&full)?;
        let scale = full
            .strip_suffix(".weight")
            .and_then(|b| self.w(&format!("{b}.scale")).ok());
        let n = rows.end - rows.start;
        let wv = ctx.view_2d(
            w,
            [w.ne()[0], n],
            w.nb()[1],
            rows.start as usize * w.nb()[1],
        );
        let ws = match scale {
            Some(s) if s.elements() == 1 => Some(s),
            Some(s) if s.elements() as i64 == w.ne()[1] && s.is_contiguous() => {
                Some(ctx.view_1d(s, n, rows.start as usize * s.element_size()))
            }
            Some(_) => {
                return Err(ModelError::Layout(format!("`{full}`: its scale's shape")));
            }
            None => None,
        };
        self.glm_mm_w(ctx, &full, wv, ws, x, None)
    }

    /// The layer slots over the embeddings `x` (`[n_embd, 1, n]`): the head's input, normed,
    /// at the output rows.
    fn dsa_layers<'a>(&'a self, pass: &Pass<'a>, x: Tensor<'a>) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.dsa();
        let hp = &self.hp;
        let eps = hp.rms_eps;
        let mut h = ctx.reshape_2d(x, hp.n_embd, pass.n);
        for il in 0..hp.n_layer {
            let ip = p.phys(il);
            let norm = |t, name: &str| -> Result<Tensor<'a>, ModelError> {
                Ok(glm_ops::rms_norm(
                    ctx,
                    t,
                    Some(self.w(&format!("blk.{ip}.{name}"))?),
                    eps,
                ))
            };
            let a = self.dsa_attn(pass, il, ip, norm(h, "attn_norm.weight")?)?;
            tap.tap("attn_out", il, a);
            let h1 = glm_ops::add(ctx, h, a);
            let hn = norm(h1, "ffn_norm.weight")?;
            let f = if ip < p.n_dense {
                self.dsa_mlp(ctx, ip, "", hn)?
            } else {
                self.dsa_moe(pass, il, ip, hn)?
            };
            tap.tap("ffn_out", il, f);
            h = glm_ops::add(ctx, h1, f);
            tap.tap("l_out", il, h);
        }
        let h = match pass.out_rows {
            Some(rows) => glm_ops::get_cols(ctx, h, rows),
            None => h,
        };
        Ok(glm_ops::rms_norm(
            ctx,
            h,
            Some(self.w("output_norm.weight")?),
            eps,
        ))
    }

    /// A SwiGLU MLP of block `ip`: the dense one (`suffix` "") or the shared expert's
    /// ("_shexp").
    fn dsa_mlp<'a>(
        &'a self,
        ctx: &'a Context,
        ip: usize,
        suffix: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let g = self.dsa_mm(ctx, ip, &format!("ffn_gate{suffix}.weight"), x)?;
        let u = self.dsa_mm(ctx, ip, &format!("ffn_up{suffix}.weight"), x)?;
        let a = glm_ops::glu(ctx, g, u, 0.0);
        self.dsa_mm(ctx, ip, &format!("ffn_down{suffix}.weight"), a)
    }

    /// The routed experts of block `ip` (slot `il`, for the taps) over the normed input `x`
    /// (`[n_embd, n]`), plus the shared expert.
    fn dsa_moe<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        ip: usize,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.dsa();
        let hp = &self.hp;
        let n = x.ne()[1];
        let logits = self.dsa_mm(ctx, ip, "ffn_gate_inp.weight", x)?;
        let bias = self.w(&format!("blk.{ip}.exp_probs_b.bias"))?;
        if logits.ne()[0] != hp.n_expert || bias.elements() as i64 != hp.n_expert {
            return Err(ModelError::Layout(format!(
                "glm-dsa: block {ip}'s router has {} experts and {} biases, want {}",
                logits.ne()[0],
                bias.elements(),
                hp.n_expert
            )));
        }
        let k = hp.n_expert_used;
        let ids = glm_ops::router_ids(ctx, logits, bias, k);
        tap.tap("ffn_moe_topk", il, ids);
        let norm = if p.weights_norm {
            glm_ops::RouterNorm::Clamped
        } else {
            glm_ops::RouterNorm::Off
        };
        let w = glm_ops::router_w_norm(ctx, logits, ids, norm, p.weights_scale);
        tap.tap("ffn_moe_weights", il, w);
        let stack = |base: &str| self.w(&format!("blk.{ip}.{base}.weight"));
        let refs = moe_ffn::ExpertRefs {
            up: stack("ffn_up_exps")?,
            gate: stack("ffn_gate_exps")?,
            down: stack("ffn_down_exps")?,
            table: None,
        };
        let y = if moe_ffn::supported_glm(&refs) {
            // GGUF quants all in device memory: the fused op (router weights and sum in it).
            moe_ffn::moe_ffn(ctx, x, ids, w, refs, moe_ffn::PairOut::F32)
        } else {
            let x3 = ctx.reshape_3d(x, hp.n_embd, 1, n);
            let g = self.dsa_experts(ctx, ip, "ffn_gate_exps", x3, ids)?;
            let u = self.dsa_experts(ctx, ip, "ffn_up_exps", x3, ids)?;
            let a = glm_ops::glu(ctx, g, u, 0.0);
            let y = self.dsa_experts(ctx, ip, "ffn_down_exps", a, ids)?;
            glm_ops::weighted_sum(ctx, y, w)
        };
        tap.tap("ffn_moe_out", il, y);
        let s = self.dsa_mlp(ctx, ip, "_shexp", x)?;
        Ok(glm_ops::add(ctx, y, s))
    }

    /// `mul_mat_id` of block `ip`'s expert stack `base` over `x` (F32 `[k, 1 or n_used, n]`)
    /// for the choices `ids`: F32 `[m, n_used, n]`. NVFP4 stacks (with their per-expert
    /// `.scale`) take BF16 activations ([`nvfp4_mm::mul_mat_id`]), the rest Inkling-2's
    /// [`ink_ops::mm_id`].
    fn dsa_experts<'a>(
        &'a self,
        ctx: &'a Context,
        ip: usize,
        base: &str,
        x: Tensor<'a>,
        ids: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let name = format!("blk.{ip}.{base}.weight");
        let w = self.w(&name)?;
        let scale = self.w(&format!("blk.{ip}.{base}.scale")).ok();
        if w.ty() == types::NVFP4 {
            let bad_scale = |s: Tensor<'_>| s.ty() != types::F32 || s.ne() != [w.ne()[2], 1, 1, 1];
            if !nvfp4_mm::supports(w) || scale.is_some_and(bad_scale) {
                return Err(ModelError::Unsupported(format!(
                    "`{name}`: NVFP4 experts {:?} on this device",
                    w.ne()
                )));
            }
            return Ok(nvfp4_mm::mul_mat_id(
                ctx,
                w,
                glm_ops::bf16(ctx, x),
                ids,
                scale,
            ));
        }
        if !ink_ops::mm_id_takes(w, scale) {
            return Err(ModelError::Unsupported(format!(
                "`{name}`: GLM-5 experts of type {} {:?}",
                crate::ggml::type_name(w.ty()),
                w.ne()
            )));
        }
        Ok(ink_ops::mm_id(ctx, w, scale, x, ids))
    }

    /// The MLA of slot `il` (block `ip`'s weights, the slot's own cache) over the normed input
    /// `x` (`[n_embd, n]`): this step's latents and rotated keys cached, then per group the
    /// causal attention over its sequences' rows.
    fn dsa_attn<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        ip: usize,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.dsa();
        let hp = &self.hp;
        let n = pass.n;
        if pass.kv.types().k.ggml() != types::F16 {
            return Err(ModelError::Unsupported(
                "GLM-5's MLA rows in a cache type other than F16".into(),
            ));
        }
        let (nh, dq, dr) = (hp.n_head, p.k_nope + p.k_rot, p.kv_lora + p.k_rot);
        let es = pass.pos.element_size();
        let pos_all = ctx.view_2d(pass.pos, [n, 1], n as usize * es, 0);
        let rope = ds41_ops::Rope::plain(p.k_rot, p.rope_base);
        let mm = |name: &str, x| self.dsa_mm(ctx, ip, name, x);
        let w = |name: &str| self.w(&format!("blk.{ip}.{name}"));

        // Queries: [k_nope | k_rot] per head, the last k_rot rotated.
        let qr = glm_ops::rms_norm(
            ctx,
            mm("attn_q_a.weight", x)?,
            Some(w("attn_q_a_norm.weight")?),
            hp.rms_eps,
        );
        let q = ctx.reshape_3d(mm("attn_q_b.weight", qr)?, dq, nh, n);
        let q = ds41_ops::rope(ctx, q, pos_all, &rope, 0, false);
        let qnb = q.nb();
        let q_nope = ctx.view_3d(q, [p.k_nope, nh, n], [qnb[1], qnb[2]], 0);
        let q_rot = ctx.view_3d(
            q,
            [p.k_rot, nh, n],
            [qnb[1], qnb[2]],
            p.k_nope as usize * q.element_size(),
        );
        // Absorbed: [kv_lora | k_rot] per head, against the cached rows.
        let q = ops::rows_cat(ctx, mm("attn_k_b.weight", q_nope)?, q_rot);
        tap.tap("mla_q", il, q);

        // This step's rows: the normed latent and the rotated shared key.
        let lat = glm_ops::rms_norm(
            ctx,
            self.dsa_mm_rows(ctx, ip, "attn_kv_a_mqa.weight", 0..p.kv_lora, x)?,
            Some(w("attn_kv_a_norm.weight")?),
            hp.rms_eps,
        );
        let kr = self.dsa_mm_rows(ctx, ip, "attn_kv_a_mqa.weight", p.kv_lora..dr, x)?;
        let kr = ds41_ops::rope(
            ctx,
            ctx.reshape_3d(kr, p.k_rot, 1, n),
            pos_all,
            &rope,
            0,
            false,
        );
        let kr = ctx.reshape_2d(kr, p.k_rot, n);
        let cache = pass.kv.pools(il).0;
        let cells = pass.write_cells(il);
        let w_lat = glm_ops::cache_rows(ctx, cache, lat, cells, 0);
        let w_rot = glm_ops::cache_rows(ctx, cache, kr, cells, p.kv_lora);
        {
            let mut graph = pass.graph.borrow_mut();
            graph.expand(w_lat);
            graph.expand(w_rot);
        }
        let scale = 1.0 / (dq as f32).sqrt();
        let qb = q.nb();
        let mut outs = Vec::new();
        for (gi, (off, sh)) in pass.groups().enumerate() {
            let AttnInputs::Paged { table, .. } = pass.attn[gi] else {
                return Err(ModelError::Unsupported(
                    "GLM-5's MLA on the gather path (--attention gather; use auto or paged)".into(),
                ));
            };
            let ng = sh.tokens() as i64;
            let pos = ctx.view_2d(pass.pos, [ng, 1], ng as usize * es, off as usize * es);
            let qg = ctx.view_3d(q, [dr, nh, ng], [qb[1], qb[2]], off as usize * qb[2]);
            let o = kimi_ops::attn(
                ctx,
                qg,
                cache,
                table,
                pos,
                sh.n_tok as i64,
                p.kv_lora,
                scale,
                KV_BLOCK as i64,
                &[w_lat, w_rot],
            );
            outs.push(ctx.reshape_2d(o, p.kv_lora * nh, ng));
        }
        let o = glm_ops::join_cols(ctx, &outs);
        let o = ctx.reshape_3d(o, p.kv_lora, nh, n);
        let o = mm("attn_v_b.weight", o)?;
        let o = ctx.reshape_2d(o, p.v_head * nh, n);
        mm("attn_output.weight", o)
    }
}
