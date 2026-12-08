//! `kimi-k3` (Kimi-K3, text): Moonshot's Kimi-Linear stack at scale, after its reference
//! `modeling_kimi_linear.py` (read as a spec):
//!
//! - **Layers**: Kimi delta attention (KDA) layers with a multi-head latent attention (MLA)
//!   layer every few (`full_attn_layers`), a dense SITU MLP in the first layers and a latent
//!   MoE after them.
//! - **Attention residuals**: no plain residual stream. Every `attn_res_block_size`-th layer
//!   saves the running sum of its sublayer outputs as a block and starts the sum again; the
//!   attention and FFN inputs (and the head's) are softmax mixes over the blocks and the
//!   current sum, scored by one learned vector each ([`ops::res_mix`]).
//! - **KDA**: q, k and v through causal short convs and SiLU, the decay gate `lower ·
//!   sigmoid(exp(A_log) · (f_b f_a x + dt_bias))`, the gated delta rule, an RMS norm gated by
//!   `sigmoid(g x)` (a full-rank gate). GLM-5.3-Flash's ops ([`glm_ops`]) run it.
//! - **MLA**: no RoPE (`mla_use_nope`): the latent and the shared "rotary" key are cached as
//!   one F16 row of `kv_lora + rope` values, the queries absorbed into that space
//!   (`attn_k_b` carries the nope rows of `kv_b` transposed and an identity for the rotary
//!   ones), causal attention over the row ([`ops::attn`]), the values out of the latent sum
//!   (`attn_v_b`), a sigmoid output gate.
//! - **Latent MoE**: sigmoid router with a selection bias (`noaux_tc`, one group), top-k
//!   weights renormalized and scaled; the routed experts work in a narrower latent space
//!   (down-projected, the experts, an RMS norm, up-projected), two shared experts on the
//!   input. SITU (`beta · tanh(g / beta) · sigmoid(g) · lbeta · tanh(u / lbeta)`) everywhere.
//!
//! Every computation is a Legion op: [`ops`], GLM's [`glm_ops`], Inkling-2's sigmoid gate and
//! expert products and the NVFP4 matmuls ([`nvfp4_mm`]). ggml holds the tensors and views.
//! Not yet: the vision tower, the MTP head, speculative verify steps, pipeline stages and
//! tensor parallelism, host-resident (streamed) experts.

pub mod ops;

use std::ops::Range;

use crate::ggml::{Context, Tensor, types};
use crate::gguf::GgufFile;
use crate::model::core::arch::same_as;
use crate::model::core::state::KvPool;
use crate::model::core::{
    Arch, ArchRef, Attention, AttnInputs, Group, Hparams, KV_BLOCK, Model, ModelError, Pass,
    Recurrent, cols,
};
use crate::model::glm5next::ops as glm_ops;
use crate::model::inkling2::ops as ink_ops;
use crate::model::nvfp4_mm;

/// The GGUF architecture.
pub const ARCH: &str = "kimi-k3";

/// The Kimi-K3 hyperparameters beyond [`Hparams`].
#[derive(Debug, Clone, PartialEq)]
pub struct KimiParams {
    /// Per layer: an MLA layer (else KDA).
    pub mla: Vec<bool>,
    /// Leading layers with a dense MLP.
    pub n_dense: usize,
    pub q_lora: i64,
    pub kv_lora: i64,
    /// MLA key widths: the part from `kv_b` (`qk_nope_head_dim`) and the shared one
    /// (`qk_rope_head_dim`, no RoPE), and the value width.
    pub k_nope: i64,
    pub k_rot: i64,
    pub v_head: i64,
    /// The MLA norms' epsilon (the reference's `KimiRMSNorm` default).
    pub mla_eps: f32,
    pub kda_head: i64,
    pub kda_lower: f32,
    /// Shared experts and the routed experts' latent width.
    pub n_shared: i64,
    pub latent: i64,
    pub weights_norm: bool,
    pub weights_scale: f32,
    pub res_block: usize,
    pub situ_beta: f32,
    pub situ_lbeta: f32,
}

/// The Kimi-K3 parameters of `hp`, if it is a Kimi-K3 model.
pub fn params(hp: &Hparams) -> Option<&KimiParams> {
    hp.arch.as_any().downcast_ref::<KimiParams>()
}

pub(crate) fn parse(g: &GgufFile) -> Result<Hparams, ModelError> {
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
    let flag = |k: &str, default: bool| g.get(&key(k)).and_then(|v| v.as_bool()).unwrap_or(default);
    let unsupported = |what: String| Err(ModelError::Unsupported(what));

    let n_layer = u("block_count")? as usize;
    let mla_key = key("attention.layer_mla");
    let mla: Vec<bool> = g
        .get(&mla_key)
        .and_then(|v| {
            v.as_array()
                .map(|a| a.iter().map(|v| v.as_bool() == Some(true)).collect())
        })
        .ok_or_else(|| ModelError::Metadata(mla_key.clone()))?;
    if mla.len() != n_layer {
        return Err(ModelError::Metadata(key("attention.layer_mla")));
    }
    if u("ssm.conv_kernel")? != 4 {
        return unsupported("a KDA conv kernel other than 4".into());
    }
    let tensor = |name: &str| {
        g.tensor(name)
            .ok_or_else(|| ModelError::Tensor(name.into()))
    };
    let n_vocab = tensor("token_embd.weight")?.shape[1] as i64;
    let kda_head = u("kda.head_dim")? as i64;
    let n_kda_head = u("kda.head_count")? as i64;
    let res_block = u("attn_res.block_size")? as usize;
    if res_block == 0 {
        return unsupported("Kimi-K3 without attention residuals".into());
    }
    // The head's mix reads every block and the running sum.
    if n_layer.div_ceil(res_block) as i64 + 1 > ops::MIX_MAX {
        return unsupported(format!(
            "{} attention-residual blocks (at most {})",
            n_layer.div_ceil(res_block),
            ops::MIX_MAX - 1
        ));
    }
    let params = KimiParams {
        mla: mla.clone(),
        n_dense: u("leading_dense_block_count")? as usize,
        q_lora: u("attention.q_lora_rank")? as i64,
        kv_lora: u("attention.kv_lora_rank")? as i64,
        k_nope: u("attention.key_length_nope")? as i64,
        k_rot: u("attention.key_length_shared")? as i64,
        v_head: u("attention.value_length")? as i64,
        mla_eps: f("attention.mla_norm_epsilon")?,
        kda_head,
        kda_lower: f("kda.gate_lower_bound")?,
        n_shared: u("expert_shared_count")? as i64,
        latent: u("expert_latent_length")? as i64,
        weights_norm: flag("expert_weights_norm", true),
        weights_scale: f("expert_weights_scale").unwrap_or(1.0),
        res_block,
        // `beta or 1.0`, as the reference: zero is 1.
        situ_beta: match f("situ.beta")? {
            0.0 => 1.0,
            b => b,
        },
        situ_lbeta: f("situ.lbeta")?,
    };
    if params.kv_lora + params.k_rot > ops::ATTN_MAX_D {
        return unsupported(format!(
            "an MLA cache row of {} values",
            params.kv_lora + params.k_rot
        ));
    }
    let n_expert = u("expert_count")? as i64;
    let n_expert_used = u("expert_used_count")? as i64;
    if params.n_dense < n_layer && !(1..=n_expert).contains(&n_expert_used) {
        return Err(ModelError::Layout(format!(
            "kimi-k3: {n_expert_used} experts per token of {n_expert} (`{}`)",
            key("expert_used_count")
        )));
    }
    Ok(Hparams {
        n_layer,
        n_embd: u("embedding_length")? as i64,
        n_head: u("attention.head_count")? as i64,
        // MLA: one row per position, the latent and the shared key.
        n_head_kv: 1,
        head_dim: params.kv_lora + params.k_rot,
        n_rot: 0,
        rope_sections: [0; 4],
        rope_freq_base: 10_000.0,
        n_ctx_train: u("context_length")? as i32,
        rms_eps: f("attention.layer_norm_rms_epsilon")?,
        moe: true,
        n_expert,
        n_expert_used,
        // Unused: `mla` says which layers are which.
        full_attention_interval: 1,
        ssm_d_conv: 4,
        // As GLM-5.3-Flash's KDA: a [kda_head, kda_head] state per head, the conv state of q,
        // k and v (3 × d_inner channels).
        ssm_d_state: kda_head,
        ssm_n_group: n_kda_head,
        ssm_dt_rank: n_kda_head,
        ssm_d_inner: kda_head * n_kda_head,
        n_vocab,
        arch: ArchRef::new(params),
    })
}

impl Arch for KimiParams {
    fn name(&self) -> &'static str {
        ARCH
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn same(&self, other: &dyn Arch) -> bool {
        same_as(self, other)
    }

    fn is_recurrent(&self, _hp: &Hparams, il: usize) -> bool {
        !self.mla.get(il).copied().unwrap_or(true)
    }

    fn kv_dims(&self, hp: &Hparams, _il: usize) -> (i64, i64) {
        (hp.head_dim, 1)
    }

    /// The values are the latents of the key rows.
    fn kv_has_v(&self, _hp: &Hparams, _il: usize) -> bool {
        false
    }

    fn recurrent(&self) -> Recurrent {
        Recurrent::Kda
    }

    /// The attention op reads the rows in place through the block tables; an explicit
    /// `--attention gather` builds gather inputs, which [`Model::kimi_mla`] refuses.
    fn paged(&self, m: &Model, _kv: &KvPool) -> bool {
        m.attention_mode() != Attention::Gather
    }

    fn paged_for(&self, m: &Model, kv: &KvPool, _groups: &[Group<'_>]) -> bool {
        self.paged(m, kv)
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
        // The attention residuals' blocks would have to cross a pipeline stage: one stage only.
        if !capture.is_empty() || layers != (0..m.hp.n_layer) {
            return Err(ModelError::Unsupported(format!(
                "Kimi-K3 over layers {layers:?} with captures {capture:?} (one stage, no captures)"
            )));
        }
        Ok((m.kimi_layers(pass, x)?, Vec::new()))
    }

    /// The layers end in the head's mix, normed, at the output rows.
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

    /// Verify steps would need the KDA layers' replay: not yet.
    fn external_drafters(&self) -> bool {
        false
    }
}

impl Model {
    fn kimi(&self) -> &KimiParams {
        params(&self.hp).expect("a Kimi-K3 model")
    }

    /// `blk.{il}.{name}` @ `x` by the weight's format ([`Model::glm_mm`]).
    fn kimi_mm<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.glm_mm(ctx, &format!("blk.{il}.{name}"), x)
    }

    /// The layers over the embeddings `x` (`[n_embd, 1, n]`): the head's input, normed, at the
    /// output rows.
    fn kimi_layers<'a>(&'a self, pass: &Pass<'a>, x: Tensor<'a>) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.kimi();
        let hp = &self.hp;
        let eps = hp.rms_eps;
        let n = pass.n;
        let mut prefix = ctx.reshape_2d(x, hp.n_embd, n);
        let mut blocks: Option<Tensor<'a>> = None;
        for il in 0..hp.n_layer {
            // The attention's input: the mix over the blocks and the running sum, once there
            // are blocks.
            let h = match blocks {
                Some(b) => ops::res_mix(
                    ctx,
                    self.lw(il, "attn_res_score.weight")?,
                    prefix,
                    Some(b),
                    eps,
                ),
                None => prefix,
            };
            // A new block: the sum so far, which restarts from this layer's attention output.
            let mut sum = Some(prefix);
            if il % p.res_block == 0 {
                blocks = Some(ops::res_push(ctx, blocks, prefix));
                sum = None;
            }
            let hn = glm_ops::rms_norm(ctx, h, Some(self.lw(il, "attn_norm.weight")?), eps);
            let a = if p.mla[il] {
                self.kimi_mla(pass, il, hn)?
            } else {
                self.kimi_kda(pass, il, hn)?
            };
            tap.tap("attn_out", il, a);
            let s = match sum {
                Some(s) => glm_ops::add(ctx, s, a),
                None => a,
            };
            let h = ops::res_mix(ctx, self.lw(il, "ffn_res_score.weight")?, s, blocks, eps);
            let hn = glm_ops::rms_norm(ctx, h, Some(self.lw(il, "ffn_norm.weight")?), eps);
            let f = if il < p.n_dense {
                self.kimi_mlp(ctx, il, "", hn)?
            } else {
                self.kimi_moe(pass, il, hn)?
            };
            tap.tap("ffn_out", il, f);
            prefix = glm_ops::add(ctx, s, f);
            tap.tap("l_out", il, prefix);
        }
        let h = ops::res_mix(ctx, self.w("output_res_score.weight")?, prefix, blocks, eps);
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

    /// A SITU MLP: the dense one (`suffix` "") or the shared experts' ("_shexp").
    fn kimi_mlp<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        suffix: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let p = self.kimi();
        let g = self.kimi_mm(ctx, il, &format!("ffn_gate{suffix}.weight"), x)?;
        let u = self.kimi_mm(ctx, il, &format!("ffn_up{suffix}.weight"), x)?;
        let a = ops::situ(ctx, g, u, p.situ_beta, p.situ_lbeta);
        self.kimi_mm(ctx, il, &format!("ffn_down{suffix}.weight"), a)
    }

    /// The latent MoE over the normed input `x` (`[n_embd, n]`) plus the shared experts.
    fn kimi_moe<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.kimi();
        let hp = &self.hp;
        let n = x.ne()[1];
        let logits = self.kimi_mm(ctx, il, "ffn_gate_inp.weight", x)?;
        let bias = self.lw(il, "exp_probs_b.bias")?;
        if logits.ne()[0] != hp.n_expert || bias.elements() as i64 != hp.n_expert {
            return Err(ModelError::Layout(format!(
                "kimi-k3: layer {il}'s router has {} experts and {} biases, want {}",
                logits.ne()[0],
                bias.elements(),
                hp.n_expert
            )));
        }
        let k = hp.n_expert_used;
        let ids = glm_ops::router_ids(ctx, logits, bias, k);
        tap.tap("ffn_moe_topk", il, ids);
        // Kimi's denominator: the sum plus 1e-20, not GLM's clamp at 2^-14.
        let norm = if p.weights_norm && k > 1 {
            glm_ops::RouterNorm::SumPlusTiny
        } else {
            glm_ops::RouterNorm::Off
        };
        let w = glm_ops::router_w_norm(ctx, logits, ids, norm, p.weights_scale);
        tap.tap("ffn_moe_weights", il, w);
        let xl = self.kimi_mm(ctx, il, "ffn_latent_down.weight", x)?;
        let xl = ctx.reshape_3d(xl, p.latent, 1, n);
        let g = self.kimi_experts(ctx, il, "ffn_gate_exps", xl, ids)?;
        let u = self.kimi_experts(ctx, il, "ffn_up_exps", xl, ids)?;
        let a = ops::situ(ctx, g, u, p.situ_beta, p.situ_lbeta);
        let y = self.kimi_experts(ctx, il, "ffn_down_exps", a, ids)?;
        let y = glm_ops::weighted_sum(ctx, y, w);
        let y = glm_ops::rms_norm(
            ctx,
            y,
            Some(self.lw(il, "ffn_latent_norm.weight")?),
            hp.rms_eps,
        );
        let y = self.kimi_mm(ctx, il, "ffn_latent_up.weight", y)?;
        tap.tap("ffn_moe_out", il, y);
        if p.n_shared == 0 {
            return Ok(y);
        }
        let s = self.kimi_mlp(ctx, il, "_shexp", x)?;
        Ok(glm_ops::add(ctx, y, s))
    }

    /// `mul_mat_id` of layer `il`'s expert stack `base` over `x` (F32 `[k, 1 or n_used, n]`)
    /// for the choices `ids`: F32 `[m, n_used, n]`. NVFP4 stacks (with their per-expert
    /// `.scale`) take BF16 activations ([`nvfp4_mm::mul_mat_id`]), the rest Inkling-2's
    /// [`ink_ops::mm_id`].
    fn kimi_experts<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        base: &str,
        x: Tensor<'a>,
        ids: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let name = format!("blk.{il}.{base}.weight");
        let w = self.w(&name)?;
        let scale = self.w(&format!("blk.{il}.{base}.scale")).ok();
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
                "`{name}`: experts of type {} {:?}",
                crate::ggml::type_name(w.ty()),
                w.ne()
            )));
        }
        Ok(ink_ops::mm_id(ctx, w, scale, x, ids))
    }

    /// A KDA layer over the normed input `x` (`[n_embd, n]`), as GLM-5.3-Flash's
    /// (`glm_kda_on`) with a full-rank output gate and no verify steps.
    fn kimi_kda<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.kimi();
        let hp = &self.hp;
        let (d, c) = (p.kda_head, hp.ssm_d_inner);
        let h = c / d;
        let mm = |name: &str, x| self.kimi_mm(ctx, il, name, x);
        let q = mm("attn_q.weight", x)?;
        let k = mm("attn_k.weight", x)?;
        let v = mm("attn_v.weight", x)?;
        let z = mm("ssm_f_b.weight", mm("ssm_f_a.weight", x)?)?;
        let g = glm_ops::kda_gate(
            ctx,
            z,
            self.lw(il, "ssm_dt.bias")?,
            self.lw(il, "ssm_a")?,
            p.kda_lower,
        );
        let beta = glm_ops::sigmoid(ctx, mm("ssm_beta.weight", x)?);
        tap.tap("kda_g", il, g);
        tap.tap("kda_beta", il, beta);
        let conv_w = |w: &str| self.lw(il, &format!("ssm_conv1d_{w}.weight"));
        let (wq, wk, wv) = (conv_w("q")?, conv_w("k")?, conv_w("v")?);
        let mut outs = Vec::new();
        for (off, sh) in pass.groups() {
            if sh.verify {
                return Err(ModelError::Unsupported(
                    "speculative verify steps of Kimi-K3".into(),
                ));
            }
            let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
            let ng = nt * ns;
            let state = pass.rec.conv_slots(ctx, il, sh.slot, sh.n_seqs);
            let conv = |t: Tensor<'a>, w: Tensor<'a>, ch: i64| {
                let y = glm_ops::kda_conv(ctx, cols(ctx, t, off, ng), w, state, ch, nt);
                ctx.reshape_3d(y, d, h, ng)
            };
            let (qc, kc, vc) = (conv(q, wq, 0), conv(k, wk, c), conv(v, wv, 2 * c));
            let gg = ctx.reshape_3d(cols(ctx, g, off, ng), d, h, ng);
            let bg = cols(ctx, beta, off, ng);
            let ssm = pass.rec.ssm_slots(ctx, il, sh.slot, sh.n_seqs);
            outs.push(glm_ops::kda_scan(ctx, qc, kc, vc, gg, bg, ssm, nt));
        }
        let o = glm_ops::join_cols(ctx, &outs);
        let o = ctx.reshape_2d(o, d, h * pass.n);
        let gate = ctx.reshape_2d(mm("ssm_g.weight", x)?, d, h * pass.n);
        let o = glm_ops::gated_rms(
            ctx,
            o,
            self.lw(il, "ssm_norm.weight")?,
            Some(gate),
            hp.rms_eps,
        );
        mm("attn_output.weight", ctx.reshape_2d(o, c, pass.n))
    }

    /// An MLA layer over the normed input `x` (`[n_embd, n]`): this step's rows cached, then
    /// per group the causal attention over its sequences' rows.
    fn kimi_mla<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let p = self.kimi();
        let hp = &self.hp;
        let n = pass.n;
        if pass.kv.types().k.ggml() != types::F16 {
            return Err(ModelError::Unsupported(
                "Kimi-K3's MLA rows in a cache type other than F16".into(),
            ));
        }
        let (nh, dq, dr) = (hp.n_head, p.k_nope + p.k_rot, p.kv_lora + p.k_rot);
        let mm = |name: &str, x| self.kimi_mm(ctx, il, name, x);
        let qr = glm_ops::rms_norm(
            ctx,
            mm("attn_q_a.weight", x)?,
            Some(self.lw(il, "attn_q_a_norm.weight")?),
            p.mla_eps,
        );
        let q = ctx.reshape_3d(mm("attn_q_b.weight", qr)?, dq, nh, n);
        // Absorbed: [kv_lora + rot, n_head, n] against the cached rows.
        let q = mm("attn_k_b.weight", q)?;
        tap.tap("mla_q", il, q);
        let lat = glm_ops::rms_norm(
            ctx,
            mm("attn_kv_a_mqa.weight", x)?,
            Some(self.lw(il, "attn_kv_a_norm.weight")?),
            p.mla_eps,
        );
        let kr = mm("attn_k_rot.weight", x)?;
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
        let es = pass.pos.element_size();
        let qb = q.nb();
        let mut outs = Vec::new();
        for (gi, (off, sh)) in pass.groups().enumerate() {
            let AttnInputs::Paged { table, .. } = pass.attn[gi] else {
                return Err(ModelError::Unsupported(
                    "Kimi-K3's MLA on the gather path (--attention gather; use auto or paged)"
                        .into(),
                ));
            };
            let ng = sh.tokens() as i64;
            let pos = ctx.view_2d(pass.pos, [ng, 1], ng as usize * es, off as usize * es);
            let qg = ctx.view_3d(q, [dr, nh, ng], [qb[1], qb[2]], off as usize * qb[2]);
            let o = ops::attn(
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
        let gate = mm("attn_gate.weight", x)?;
        let o = ink_ops::sigmul(ctx, o, gate);
        mm("attn_output.weight", o)
    }
}
