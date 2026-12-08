//! Kimi-K3 (`kimi_k3` with a `kimi_linear` text model, or `kimi_linear` alone) as the
//! `kimi-k3` GGUF of [`crate::model::kimik3`]: the text model only (`language_model.*`), the
//! vision tower and projector left out.
//!
//! - **Routed experts** in four layouts, stacked per layer as `ffn_{gate,up,down}_exps`:
//!   compressed-tensors NVFP4 (`weight_packed` / E4M3 `weight_scale` / `weight_global_scale`,
//!   RedHatAI's release) and the `quant_method: nvfp4` one (`weight` F4 / `weight_scale_inv` /
//!   `weight_scale_global`), both repacked into ggml's NVFP4 with the per-expert global scale
//!   as `.scale`; compressed-tensors MXFP4 (E8M0 group-32 scales), repacked into NVFP4 exactly
//!   (each power-of-two scale an E4M3 one, shifted by a per-expert power of two); BF16 / F16 /
//!   F32 as shipped.
//! - **KDA**: `A_log` is one decay per channel of a head, shared by all heads, in the released
//!   checkpoint (`[head_dim]`), or one per head (`[num_heads]`); either becomes the per-channel
//!   `ssm_a = -exp(A_log)` GLM-5.3-Flash's gate op reads.
//! - **MLA** without RoPE: `kv_a_proj_with_mqa` split into the latent and the shared key rows,
//!   `kv_b_proj` absorbed into `attn_k_b` (per head, the nope rows transposed plus an identity
//!   for the shared key) and `attn_v_b`.
//! - **Attention residuals**: each mix's `norm.weight · proj.weight` as one F32 score vector.
//! - **Vocabulary**: `tiktoken.model` as GPT-2 byte-level BPE (merges recovered from the ranks
//!   as llama.cpp's converter does), 256 reserved special ids after the base ranks, the chat
//!   template written here after `encoding_k3.py`.

use std::collections::HashMap;
use std::sync::Arc;

use base64::Engine;
use serde_json::Value as Json;

use super::{Builder, ggml_shape, num_f, num_u};
use crate::ggml::types;
use crate::gguf::{Compute, Recipe, Value};
use crate::safetensors::Dtype;

const ARCH: &str = "kimi-k3";

/// The tokens after the tiktoken ranks that the tokenizer reserves for specials.
const N_RESERVED: u64 = 256;

pub(super) fn build(b: &mut Builder, config: &Json) -> Result<(), String> {
    let tc = config.get("text_config").unwrap_or(config);
    let k = |s: &str| format!("{ARCH}.{s}");
    let u = |v: u64| Value::U32(v as u32);
    let f = |v: f64| Value::F32(v as f32);
    let la = tc
        .get("linear_attn_config")
        .ok_or("config.json: no `linear_attn_config`")?;
    let n_layer = num_u(tc, "num_hidden_layers")?;
    let n_embd = num_u(tc, "hidden_size")?;
    let n_head = num_u(tc, "num_attention_heads")?;
    let kda_layers: Vec<u64> = la
        .get("kda_layers")
        .and_then(Json::as_array)
        .ok_or("config.json: no `linear_attn_config.kda_layers`")?
        .iter()
        .map(|v| v.as_u64().ok_or("config.json: `kda_layers`"))
        .collect::<Result<_, _>>()?;
    // 1-based layer numbers; every other layer is an MLA layer.
    let mla: Vec<bool> = (0..n_layer)
        .map(|il| !kda_layers.contains(&(il + 1)))
        .collect();
    let kda_head = num_u(la, "head_dim")?;
    let n_kda_head = num_u(la, "num_heads")?;
    if la.get("use_full_rank_gate").and_then(Json::as_bool) != Some(true) {
        return Err("Kimi-K3 with a low-rank KDA output gate is not supported".into());
    }
    let conv = num_u(la, "short_conv_kernel_size")?;
    let lower = la
        .get("gate_lower_bound")
        .and_then(Json::as_f64)
        .ok_or("config.json: no `gate_lower_bound` (an unbounded KDA gate is not supported)")?;
    for (key, want) in [
        ("mla_use_nope", true),
        ("mla_use_output_gate", true),
        ("latent_moe_use_norm", true),
    ] {
        if tc.get(key).and_then(Json::as_bool) != Some(want) {
            return Err(format!("Kimi-K3 without `{key}` is not supported"));
        }
    }
    if num_u(tc, "num_expert_group").unwrap_or(1) > 1 {
        return Err("Kimi-K3 with grouped expert selection is not supported".into());
    }
    if tc.get("moe_router_activation_func").and_then(Json::as_str) != Some("sigmoid") {
        return Err("Kimi-K3 with a router other than sigmoid is not supported".into());
    }
    if num_u(tc, "moe_layer_freq").unwrap_or(1) != 1 {
        return Err("Kimi-K3 with dense layers between the MoE ones is not supported".into());
    }
    if num_u(tc, "num_nextn_predict_layers").unwrap_or(0) != 0 {
        tracing::info!("kimi-k3: the MTP layers are not loaded (not supported yet)");
    }
    let q_lora = num_u(tc, "q_lora_rank")?;
    let kv_lora = num_u(tc, "kv_lora_rank")?;
    let nope = num_u(tc, "qk_nope_head_dim")?;
    let rot = num_u(tc, "qk_rope_head_dim")?;
    let v_dim = num_u(tc, "v_head_dim")?;
    let n_expert = num_u(tc, "num_experts")?;
    let latent = num_u(tc, "routed_expert_hidden_size")?;
    let moe_ff = num_u(tc, "moe_intermediate_size")?;
    let n_dense = num_u(tc, "first_k_dense_replace")?;
    let n_shared = num_u(tc, "num_shared_experts").unwrap_or(0);
    let n_used = num_u(tc, "num_experts_per_token")?;
    if n_dense < n_layer && (n_used == 0 || n_used > n_expert) {
        return Err(format!(
            "config.json: {n_used} experts per token of {n_expert} (`num_experts_per_token`, \
             `num_experts`) with MoE layers"
        ));
    }
    let vocab_size = num_u(tc, "vocab_size")?;

    b.set("general.architecture", Value::String(ARCH.into()))?;
    b.set(&k("block_count"), u(n_layer))?;
    b.set(
        &k("context_length"),
        u(num_u(tc, "max_position_embeddings")?),
    )?;
    b.set(&k("embedding_length"), u(n_embd))?;
    b.set(
        &k("feed_forward_length"),
        u(num_u(tc, "intermediate_size")?),
    )?;
    b.set(&k("expert_feed_forward_length"), u(moe_ff))?;
    b.set(&k("attention.head_count"), u(n_head))?;
    b.set(
        &k("attention.layer_norm_rms_epsilon"),
        f(num_f(tc, "rms_norm_eps")?),
    )?;
    // `KimiRMSNorm`'s default: the MLA norms are built without the config's epsilon.
    b.set(&k("attention.mla_norm_epsilon"), f(1e-6))?;
    b.set(
        &k("attention.layer_mla"),
        Value::Array(mla.iter().map(|&m| Value::Bool(m)).collect()),
    )?;
    b.set(&k("attention.q_lora_rank"), u(q_lora))?;
    b.set(&k("attention.kv_lora_rank"), u(kv_lora))?;
    b.set(&k("attention.key_length_nope"), u(nope))?;
    b.set(&k("attention.key_length_shared"), u(rot))?;
    b.set(&k("attention.value_length"), u(v_dim))?;
    b.set(&k("ssm.conv_kernel"), u(conv))?;
    b.set(&k("kda.head_dim"), u(kda_head))?;
    b.set(&k("kda.head_count"), u(n_kda_head))?;
    b.set(&k("kda.gate_lower_bound"), f(lower))?;
    b.set(&k("expert_count"), u(n_expert))?;
    b.set(&k("expert_used_count"), u(n_used))?;
    b.set(&k("expert_shared_count"), u(n_shared))?;
    b.set(&k("expert_latent_length"), u(latent))?;
    b.set(&k("leading_dense_block_count"), u(n_dense))?;
    b.set(
        &k("expert_weights_norm"),
        // KimiLinearConfig's default: renormalized.
        Value::Bool(
            tc.get("moe_renormalize")
                .and_then(Json::as_bool)
                .unwrap_or(true),
        ),
    )?;
    b.set(
        &k("expert_weights_scale"),
        f(num_f(tc, "routed_scaling_factor").unwrap_or(1.0)),
    )?;
    b.set(
        &k("attn_res.block_size"),
        u(num_u(tc, "attn_res_block_size")?),
    )?;
    // `beta or 1.0`, as `_get_situ_activation_params`: unset or zero is 1.
    let beta = num_f(tc, "activation_situ_beta").unwrap_or(0.0);
    b.set(&k("situ.beta"), f(if beta == 0.0 { 1.0 } else { beta }))?;
    b.set(
        &k("situ.lbeta"),
        f(num_f(tc, "activation_situ_linear_beta")?),
    )?;
    b.set(&k("vocab_size"), u(vocab_size))?;

    let dir = b.ckpt.dir().to_path_buf();
    vocab(b, &dir, vocab_size)?;

    // Tensors: `language_model.` in front of the multimodal checkpoint's text model.
    let pre = if b.has("language_model.model.embed_tokens.weight") {
        "language_model."
    } else {
        ""
    };
    let g = |t: &str| format!("{pre}model.{t}");
    b.direct("token_embd.weight", &g("embed_tokens.weight"), None)?;
    let head = format!("{pre}lm_head.weight");
    // Untied unless the config says tied (the reference's default).
    let tied = [tc, config]
        .iter()
        .find_map(|c| c.get("tie_word_embeddings").and_then(Json::as_bool))
        .unwrap_or(false);
    if b.has(&head) {
        b.direct("output.weight", &head, None)?;
    } else if tied {
        b.direct("output.weight", &g("embed_tokens.weight"), None)?;
    } else {
        return Err(format!(
            "no `{head}` and `tie_word_embeddings` is not true: the output head is missing"
        ));
    }
    f32_tensor(b, "output_norm.weight", &g("norm.weight"), None)?;
    score(
        b,
        "output_res_score.weight",
        &g("output_attn_res_norm.weight"),
        &g("output_attn_res_proj.weight"),
    )?;
    let mla_dims = Mla {
        n_head,
        kv_lora,
        nope,
        rot,
        v_dim,
    };
    for il in 0..n_layer {
        let s = |t: &str| format!("{pre}model.layers.{il}.{t}");
        let d = |t: &str| format!("blk.{il}.{t}");
        f32_tensor(
            b,
            &d("attn_norm.weight"),
            &s("input_layernorm.weight"),
            None,
        )?;
        f32_tensor(
            b,
            &d("ffn_norm.weight"),
            &s("post_attention_layernorm.weight"),
            None,
        )?;
        score(
            b,
            &d("attn_res_score.weight"),
            &s("self_attention_res_norm.weight"),
            &s("self_attention_res_proj.weight"),
        )?;
        score(
            b,
            &d("ffn_res_score.weight"),
            &s("mlp_res_norm.weight"),
            &s("mlp_res_proj.weight"),
        )?;
        let a = |t: &str| s(&format!("self_attn.{t}"));
        if mla[il as usize] {
            mla_attention(b, &a, &d, &mla_dims)?;
        } else {
            kda(b, &a, &d, kda_head, n_kda_head, conv)?;
        }
        b.direct(&d("attn_output.weight"), &a("o_proj.weight"), None)?;
        if il < n_dense {
            for (to, from) in [
                ("ffn_gate", "gate_proj"),
                ("ffn_up", "up_proj"),
                ("ffn_down", "down_proj"),
            ] {
                b.direct(
                    &d(&format!("{to}.weight")),
                    &s(&format!("mlp.{from}.weight")),
                    None,
                )?;
            }
            continue;
        }
        let m = |t: &str| s(&format!("block_sparse_moe.{t}"));
        // The router in F32, as the reference computes it.
        f32_tensor(b, &d("ffn_gate_inp.weight"), &m("gate.weight"), None)?;
        f32_tensor(
            b,
            &d("exp_probs_b.bias"),
            &m("gate.e_score_correction_bias"),
            None,
        )?;
        b.direct(
            &d("ffn_latent_down.weight"),
            &m("routed_expert_down_proj.weight"),
            None,
        )?;
        b.direct(
            &d("ffn_latent_up.weight"),
            &m("routed_expert_up_proj.weight"),
            None,
        )?;
        f32_tensor(
            b,
            &d("ffn_latent_norm.weight"),
            &m("routed_expert_norm.weight"),
            None,
        )?;
        for (to, from, kk, rows) in [
            ("ffn_gate_exps", "w1", latent, moe_ff),
            ("ffn_up_exps", "w3", latent, moe_ff),
            ("ffn_down_exps", "w2", moe_ff, latent),
        ] {
            let srcs: Vec<String> = (0..n_expert)
                .map(|e| m(&format!("experts.{e}.{from}")))
                .collect();
            experts(b, &d(&format!("{to}.weight")), &srcs, [kk, rows, n_expert])?;
        }
        if n_shared > 0 {
            for (to, from) in [
                ("ffn_gate_shexp", "gate_proj"),
                ("ffn_up_shexp", "up_proj"),
                ("ffn_down_shexp", "down_proj"),
            ] {
                b.direct(
                    &d(&format!("{to}.weight")),
                    &m(&format!("shared_experts.{from}.weight")),
                    None,
                )?;
            }
        }
    }
    Ok(())
}

/// `src` as F32 (BF16 / F16 widened exactly), ggml `shape` (default its own).
fn f32_tensor(
    b: &mut Builder,
    name: &str,
    src: &str,
    shape: Option<Vec<u64>>,
) -> Result<(), String> {
    let (_, t) = b.source(src)?;
    let shape = shape.unwrap_or_else(|| ggml_shape(&t.shape));
    if t.dtype == Dtype::F32 {
        return b.direct(name, src, Some(shape));
    }
    b.computed_f32(name, src, shape, |x| x)
}

/// A float source tensor's values.
fn floats(b: &Builder, src: &str) -> Result<Vec<f32>, String> {
    let (_, t) = b.source(src)?;
    let bytes = b.ckpt.data(src).map_err(|e| e.to_string())?;
    super::to_f32(&t.dtype, bytes).ok_or_else(|| format!("`{src}`: not a float tensor"))
}

/// An attention-residual mix's score vector: `norm.weight · proj.weight` (F32 `[n_embd]`),
/// what the reference's RMS-normed keys are dotted with.
fn score(b: &mut Builder, name: &str, norm: &str, proj: &str) -> Result<(), String> {
    let (w, p) = (floats(b, norm)?, floats(b, proj)?);
    if w.len() != p.len() {
        return Err(format!(
            "`{norm}` ({}) and `{proj}` ({}) differ in width",
            w.len(),
            p.len()
        ));
    }
    b.constant_f32(name, w.iter().zip(&p).map(|(a, c)| a * c).collect())
}

/// A KDA layer: projections, convolutions (F32 `[kernel, 1, channels]`), the gate's per-channel
/// `ssm_a` and `dt_bias`, the output norm and full-rank gate.
fn kda(
    b: &mut Builder,
    a: &dyn Fn(&str) -> String,
    d: &dyn Fn(&str) -> String,
    head: u64,
    n_head: u64,
    conv: u64,
) -> Result<(), String> {
    let c = head * n_head;
    for (g, h) in [
        ("attn_q", "q_proj"),
        ("attn_k", "k_proj"),
        ("attn_v", "v_proj"),
        ("ssm_beta", "b_proj"),
        ("ssm_f_a", "f_a_proj"),
        ("ssm_f_b", "f_b_proj"),
        ("ssm_g", "g_proj"),
    ] {
        b.direct(&d(&format!("{g}.weight")), &a(&format!("{h}.weight")), None)?;
    }
    for x in ["q", "k", "v"] {
        let src = a(&format!("{x}_conv1d.weight"));
        let (_, t) = b.source(&src)?;
        if t.shape != [c as usize, 1, conv as usize] {
            return Err(format!("`{src}`: conv taps of shape {:?}", t.shape));
        }
        f32_tensor(
            b,
            &d(&format!("ssm_conv1d_{x}.weight")),
            &src,
            Some(vec![conv, 1, c]),
        )?;
    }
    // One decay per channel of a head, shared by the heads (the released checkpoint), or one
    // per head: per channel either way.
    let (_, t) = b.source(&a("A_log"))?;
    let n = t.numel() as u64;
    // With as many heads as channels a head, the count does not say which, and the checkpoint
    // carries nothing else that does.
    if head == n_head {
        return Err(format!(
            "`{}`: {n} values, per head or per channel is ambiguous with {n_head} heads of {head}",
            a("A_log")
        ));
    }
    let per_channel = if n == head {
        true
    } else if n == n_head {
        false
    } else {
        return Err(format!(
            "`{}`: {n} values for {n_head} heads of {head}",
            a("A_log")
        ));
    };
    let a_log = floats(b, &a("A_log"))?;
    let ssm_a: Vec<f32> = (0..c as usize)
        .map(|ch| {
            let i = if per_channel {
                ch % head as usize
            } else {
                ch / head as usize
            };
            -a_log[i].exp()
        })
        .collect();
    b.constant_f32(&d("ssm_a"), ssm_a)?;
    let (_, t) = b.source(&a("dt_bias"))?;
    if t.numel() as u64 != c {
        return Err(format!(
            "`{}`: {} values for {c} channels",
            a("dt_bias"),
            t.numel()
        ));
    }
    f32_tensor(b, &d("ssm_dt.bias"), &a("dt_bias"), Some(vec![c]))?;
    f32_tensor(b, &d("ssm_norm.weight"), &a("o_norm.weight"), None)
}

struct Mla {
    n_head: u64,
    kv_lora: u64,
    nope: u64,
    rot: u64,
    v_dim: u64,
}

/// An MLA layer without RoPE: the low-rank q path, the latent and shared key rows, the
/// absorbed `attn_k_b` / `attn_v_b`, the output gate.
fn mla_attention(
    b: &mut Builder,
    a: &dyn Fn(&str) -> String,
    d: &dyn Fn(&str) -> String,
    m: &Mla,
) -> Result<(), String> {
    b.direct(&d("attn_q_a.weight"), &a("q_a_proj.weight"), None)?;
    b.direct(&d("attn_q_b.weight"), &a("q_b_proj.weight"), None)?;
    b.direct(&d("attn_gate.weight"), &a("g_proj.weight"), None)?;
    f32_tensor(
        b,
        &d("attn_q_a_norm.weight"),
        &a("q_a_layernorm.weight"),
        None,
    )?;
    f32_tensor(
        b,
        &d("attn_kv_a_norm.weight"),
        &a("kv_a_layernorm.weight"),
        None,
    )?;
    let kv_a = a("kv_a_proj_with_mqa.weight");
    let (_, t) = b.source(&kv_a)?;
    if t.shape.len() != 2 || t.shape[0] as u64 != m.kv_lora + m.rot {
        return Err(format!("`{kv_a}`: shape {:?}", t.shape));
    }
    let e = t.shape[1] as u64;
    b.gather_rows(
        &d("attn_kv_a_mqa.weight"),
        &kv_a,
        &[(0, m.kv_lora)],
        vec![e, m.kv_lora],
    )?;
    b.gather_rows(
        &d("attn_k_rot.weight"),
        &kv_a,
        &[(m.kv_lora, m.rot)],
        vec![e, m.rot],
    )?;
    let kv_b = a("kv_b_proj.weight");
    let (_, t) = b.source(&kv_b)?;
    let per = m.nope + m.v_dim;
    if t.shape != [(m.n_head * per) as usize, m.kv_lora as usize] {
        return Err(format!("`{kv_b}`: shape {:?}", t.shape));
    }
    let es = match t.dtype {
        Dtype::BF16 | Dtype::F16 => 2,
        Dtype::F32 => 4,
        _ => return Err(format!("`{kv_b}`: dtype {}", t.dtype.name())),
    };
    let one: Vec<u8> = match t.dtype {
        Dtype::BF16 => 0x3f80u16.to_le_bytes().to_vec(),
        Dtype::F16 => 0x3c00u16.to_le_bytes().to_vec(),
        _ => 1f32.to_le_bytes().to_vec(),
    };
    // attn_k_b `[nope + rot, kv_lora + rot, n_head]`: element (i, j, h) is kv_b's row
    // h·per + i, column j, for i < nope and j < kv_lora; 1 where i - nope == j - kv_lora.
    let (h, nope, rot, lora) = (
        m.n_head as usize,
        m.nope as usize,
        m.rot as usize,
        m.kv_lora as usize,
    );
    let (dq, dr, per) = (nope + rot, lora + rot, per as usize);
    b.computed_raw(
        &d("attn_k_b.weight"),
        &kv_b,
        vec![dq as u64, dr as u64, m.n_head],
        move |src| {
            let mut out = vec![0u8; dq * dr * h * es];
            for hd in 0..h {
                for j in 0..lora {
                    for i in 0..nope {
                        let from = ((hd * per + i) * lora + j) * es;
                        let to = ((hd * dr + j) * dq + i) * es;
                        out[to..to + es].copy_from_slice(&src[from..from + es]);
                    }
                }
                for r in 0..rot {
                    let to = ((hd * dr + lora + r) * dq + nope + r) * es;
                    out[to..to + es].copy_from_slice(&one);
                }
            }
            out
        },
    )?;
    let rows: Vec<(u64, u64)> = (0..m.n_head)
        .map(|hd| (hd * per as u64 + m.nope, m.v_dim))
        .collect();
    b.gather_rows(
        &d("attn_v_b.weight"),
        &kv_b,
        &rows,
        vec![m.kv_lora, m.v_dim, m.n_head],
    )
}

/// The routed experts `srcs` (`...experts.{e}.w{1,2,3}`, in expert order) stacked as `name`
/// (ggml `[k, rows, n_expert]`).
fn experts(b: &mut Builder, name: &str, srcs: &[String], shape: [u64; 3]) -> Result<(), String> {
    let [k, rows, n] = shape;
    let plain: Vec<String> = srcs.iter().map(|s| format!("{s}.weight")).collect();
    let packed = format!("{}.weight_packed", srcs[0]);
    if b.has(&packed) {
        let (_, sc) = b.source(&format!("{}.weight_scale", srcs[0]))?;
        let global = format!("{}.weight_global_scale", srcs[0]);
        return match sc.dtype {
            Dtype::F8E4M3 if b.has(&global) => nvfp4_experts(b, name, srcs, shape, Layout::Ct),
            Dtype::U8 | Dtype::F8E8M0 if sc.shape.last() == Some(&(k as usize / 32)) => {
                mxfp4_experts(b, name, srcs, shape)
            }
            _ => Err(format!(
                "`{}`: experts with {} scales {:?}",
                srcs[0],
                sc.dtype.name(),
                sc.shape
            )),
        };
    }
    if b.has(&format!("{}.weight_scale_inv", srcs[0])) {
        return nvfp4_experts(b, name, srcs, shape, Layout::Nvfp4);
    }
    let (_, t) = b.source(&plain[0])?;
    match t.dtype {
        Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
            for src in &plain {
                let (_, t) = b.source(src)?;
                if t.shape != [rows as usize, k as usize] {
                    return Err(format!("`{src}`: shape {:?}, want [{rows}, {k}]", t.shape));
                }
            }
            b.stack(name, &plain, vec![k, rows, n])
        }
        _ => Err(format!(
            "`{}`: experts of dtype {} are not supported",
            plain[0],
            t.dtype.name()
        )),
    }
}

/// The NVFP4 expert layouts.
#[derive(Clone, Copy)]
enum Layout {
    /// compressed-tensors: `weight_packed`, `weight_scale`, `weight_global_scale` (a value is
    /// `code · scale / global`).
    Ct,
    /// `quant_method: nvfp4`: `weight` (F4), `weight_scale_inv`, `weight_scale_global`, read as
    /// multipliers (`code · scale_inv · global`).
    Nvfp4,
}

impl Layout {
    fn names(self) -> [&'static str; 3] {
        match self {
            Layout::Ct => ["weight_packed", "weight_scale", "weight_global_scale"],
            Layout::Nvfp4 => ["weight", "weight_scale_inv", "weight_scale_global"],
        }
    }
}

/// NVFP4 experts repacked into ggml's NVFP4 back to back; the per-expert global scales become
/// `<name>.scale` `[n_expert]` (left out when all are 1) and the stack's per-expert sources
/// are listed ([`crate::gguf::Nvfp4Stack`]).
fn nvfp4_experts(
    b: &mut Builder,
    name: &str,
    srcs: &[String],
    [k, rows, n]: [u64; 3],
    layout: Layout,
) -> Result<(), String> {
    let (k, rows) = (k as usize, rows as usize);
    if !k.is_multiple_of(64) {
        return Err(format!("`{name}`: NVFP4 rows of {k}, not a multiple of 64"));
    }
    let [wn, sn, gn] = layout.names();
    let range = |file: usize, t: &crate::safetensors::TensorInfo| crate::gguf::FileRange {
        file,
        offset: t.data_range.start as u64,
        len: t.data_range.len() as u64,
    };
    let mut scales = Vec::with_capacity(srcs.len());
    let mut sources = Vec::with_capacity(srcs.len());
    for src in srcs {
        let (wf, w) = b.source(&format!("{src}.{wn}"))?;
        let (sf, sc) = b.source(&format!("{src}.{sn}"))?;
        if w.data_range.len() != rows * k / 2
            || sc.dtype != Dtype::F8E4M3
            || sc.shape != [rows, k / 16]
        {
            return Err(format!(
                "`{src}`: NVFP4 weight {} {:?} / scales {} {:?} for {rows} x {k}",
                w.dtype.name(),
                w.shape,
                sc.dtype.name(),
                sc.shape
            ));
        }
        sources.push((range(wf, &w), range(sf, &sc)));
        let g = super::nvfp4::scalar(&b.ckpt, &format!("{src}.{gn}"))?;
        scales.push(match layout {
            Layout::Ct => 1.0 / g,
            Layout::Nvfp4 => g,
        });
    }
    let stack = crate::gguf::Nvfp4Stack {
        rows,
        k,
        experts: sources
            .into_iter()
            .zip(&scales)
            .map(|((weight, scale), &scale2)| crate::gguf::Nvfp4Source {
                weight,
                scale,
                scale2,
            })
            .collect(),
    };
    b.stacks.insert(name.to_string(), Arc::new(stack));
    let ckpt = b.ckpt.clone();
    let srcs = srcs.to_vec();
    let compute: Compute = Arc::new(move || {
        let per = rows * k / 64 * 36;
        let mut out = vec![0u8; per * srcs.len()];
        for (src, o) in srcs.iter().zip(out.chunks_exact_mut(per)) {
            let w = ckpt
                .data(&format!("{src}.{wn}"))
                .map_err(|e| e.to_string())?;
            let s = ckpt
                .data(&format!("{src}.{sn}"))
                .map_err(|e| e.to_string())?;
            super::nvfp4::repack_nvfp4_into(w, s, rows, k, o);
        }
        Ok(out)
    });
    b.push(name, types::NVFP4, vec![k as u64, rows as u64, n], 0, 0);
    b.recipes
        .insert(name.to_string(), Recipe::Computed(compute));
    expert_scales(b, name, &scales)
}

/// `<name>.scale`: the experts' global scales, when any is not 1.
fn expert_scales(b: &mut Builder, name: &str, scales: &[f32]) -> Result<(), String> {
    if scales.iter().all(|&v| (v - 1.0).abs() < 1e-6) {
        return Ok(());
    }
    let scale = name
        .strip_suffix(".weight")
        .map(|b| format!("{b}.scale"))
        .ok_or_else(|| format!("`{name}`: no .weight"))?;
    let bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    let n = scales.len() as u64;
    b.push(&scale, types::F32, vec![n], 0, 0);
    b.recipes
        .insert(scale, Recipe::Computed(Arc::new(move || Ok(bytes.clone()))));
    Ok(())
}

/// The E4M3 byte of `2^p`, for `p` in -9..=8.
fn e4m3_pow2(p: i32) -> u8 {
    if p >= -6 {
        ((p + 7) as u8) << 3
    } else {
        1u8 << (p + 9)
    }
}

/// compressed-tensors MXFP4 experts (E2M1 codes, an E8M0 scale per 32) as ggml NVFP4: each
/// group's power of two becomes the E4M3 scale of its two 16-blocks, shifted by a per-expert
/// power of two (`<name>.scale`) that puts the expert's largest scale at E4M3's 2^8. A group
/// more than 2^17 below its expert's largest has no E4M3 power of two and is written as zero
/// (its values are below the expert's precision anyway); the count is logged.
fn mxfp4_experts(
    b: &mut Builder,
    name: &str,
    srcs: &[String],
    [k, rows, n]: [u64; 3],
) -> Result<(), String> {
    let (k, rows) = (k as usize, rows as usize);
    if !k.is_multiple_of(64) {
        return Err(format!("`{name}`: MXFP4 rows of {k}, not a multiple of 64"));
    }
    let mut shifts = Vec::with_capacity(srcs.len());
    for src in srcs {
        let (_, w) = b.source(&format!("{src}.weight_packed"))?;
        let (_, sc) = b.source(&format!("{src}.weight_scale"))?;
        if w.data_range.len() != rows * k / 2
            || !matches!(sc.dtype, Dtype::U8 | Dtype::F8E8M0)
            || sc.shape != [rows, k / 32]
        {
            return Err(format!(
                "`{src}`: MXFP4 weight {:?} / scales {} {:?} for {rows} x {k}",
                w.shape,
                sc.dtype.name(),
                sc.shape
            ));
        }
        let s = b
            .ckpt
            .data(&format!("{src}.weight_scale"))
            .map_err(|e| e.to_string())?;
        if s.contains(&255) {
            return Err(format!("`{src}.weight_scale`: a NaN scale"));
        }
        let max = s.iter().copied().max().unwrap_or(127) as i32 - 127;
        shifts.push(max - 8);
    }
    let ckpt = b.ckpt.clone();
    let srcs = srcs.to_vec();
    let shift = shifts.clone();
    let compute: Compute = Arc::new(move || {
        let per = rows * k / 64 * 36;
        let mut out = vec![0u8; per * srcs.len()];
        let mut flushed = 0usize;
        for ((src, o), &c) in srcs.iter().zip(out.chunks_exact_mut(per)).zip(&shift) {
            let w = ckpt
                .data(&format!("{src}.weight_packed"))
                .map_err(|e| e.to_string())?;
            let s = ckpt
                .data(&format!("{src}.weight_scale"))
                .map_err(|e| e.to_string())?;
            let s16: Vec<u8> = s
                .iter()
                .flat_map(|&e| {
                    let p = e as i32 - 127 - c;
                    let v = if p < -9 {
                        flushed += 1;
                        0
                    } else {
                        e4m3_pow2(p)
                    };
                    [v, v]
                })
                .collect();
            super::nvfp4::repack_nvfp4_into(w, &s16, rows, k, o);
        }
        if flushed > 0 {
            tracing::warn!("kimi-k3: {flushed} MXFP4 scale groups below E4M3's range, zeroed");
        }
        Ok(out)
    });
    b.push(name, types::NVFP4, vec![k as u64, rows as u64, n], 0, 0);
    b.recipes
        .insert(name.to_string(), Recipe::Computed(compute));
    let scales: Vec<f32> = shifts.iter().map(|&c| 2f32.powi(c)).collect();
    expert_scales(b, name, &scales)
}

/// The GPT-2 byte-to-unicode map (`bytes_to_unicode`).
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

/// The two parts BPE over the ranks `ranks` (merges below `max` only) splits `token` into, as
/// llama.cpp's converter recovers a tiktoken vocabulary's merges.
fn bpe_parts(ranks: &HashMap<&[u8], u32>, token: &[u8], max: u32) -> Vec<(usize, usize)> {
    let mut parts: Vec<(usize, usize)> = (0..token.len()).map(|i| (i, i + 1)).collect();
    loop {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..parts.len().saturating_sub(1) {
            let pair = &token[parts[i].0..parts[i + 1].1];
            if let Some(&r) = ranks.get(pair)
                && r < max
                && best.is_none_or(|(b, _)| r < b)
            {
                best = Some((r, i));
            }
        }
        let Some((_, i)) = best else { break };
        parts[i].1 = parts[i + 1].1;
        parts.remove(i + 1);
    }
    parts
}

/// The tokens of `tiktoken.model` (base64 token, rank per line) and the reserved specials as
/// GPT-2 byte-level BPE metadata, the template after `encoding_k3.py`.
fn vocab(b: &mut Builder, dir: &std::path::Path, vocab_size: u64) -> Result<(), String> {
    let path = dir.join("tiktoken.model");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut base: Vec<(Vec<u8>, u32)> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (tok, rank) = line
            .split_once(' ')
            .ok_or_else(|| format!("tiktoken.model line {}: no rank", i + 1))?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(tok)
            .map_err(|e| format!("tiktoken.model line {}: {e}", i + 1))?;
        let rank: u32 = rank
            .parse()
            .map_err(|e| format!("tiktoken.model line {}: {e}", i + 1))?;
        base.push((bytes, rank));
    }
    base.sort_by_key(|&(_, r)| r);
    let n_base = base.len() as u64;
    if base.iter().enumerate().any(|(i, &(_, r))| r as usize != i) {
        return Err("tiktoken.model: ranks are not 0..n".into());
    }
    if n_base + N_RESERVED > vocab_size {
        return Err(format!(
            "tiktoken.model: {n_base} ranks and {N_RESERVED} specials beyond vocab_size {vocab_size}"
        ));
    }
    let chars = byte_chars();
    let enc = |b: &[u8]| -> String { b.iter().map(|&x| chars[x as usize]).collect() };
    let ranks: HashMap<&[u8], u32> = base.iter().map(|(t, r)| (t.as_slice(), *r)).collect();
    let mut merges = Vec::new();
    for (tok, rank) in &base {
        if tok.len() < 2 {
            continue;
        }
        let parts = bpe_parts(&ranks, tok, *rank);
        if parts.len() != 2 {
            return Err(format!(
                "tiktoken.model: rank {rank} is no merge of two ranks"
            ));
        }
        merges.push(Value::String(format!(
            "{} {}",
            enc(&tok[parts[0].0..parts[0].1]),
            enc(&tok[parts[1].0..parts[1].1])
        )));
    }

    // The specials: names from tokenizer_config.json's added tokens, else reserved. The chat
    // template's markers must be among them.
    let path = dir.join("tokenizer_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path:?}: {e}"))?;
    let tc: Json =
        serde_json::from_str(&text).map_err(|e| format!("tokenizer_config.json: {e}"))?;
    let mut named: HashMap<u64, String> = HashMap::new();
    if let Some(added) = tc.get("added_tokens_decoder").and_then(Json::as_object) {
        for (id, v) in added {
            let (Ok(id), Some(content)) =
                (id.parse::<u64>(), v.get("content").and_then(Json::as_str))
            else {
                continue;
            };
            // Ids past the model's vocabulary (chat tokens of other releases) have no row.
            if id < vocab_size {
                named.insert(id, content.to_string());
            }
        }
    }
    let mut tokens = Vec::with_capacity(vocab_size as usize);
    let mut kinds = Vec::with_capacity(vocab_size as usize);
    for (tok, _) in &base {
        tokens.push(Value::String(enc(tok)));
        kinds.push(Value::I32(1));
    }
    let mut ids: HashMap<String, u64> = HashMap::new();
    for i in n_base..vocab_size {
        let name = named.get(&i).cloned().unwrap_or_else(|| {
            if i < n_base + N_RESERVED {
                format!("<|reserved_token_{i}|>")
            } else {
                format!("[PAD{i}]")
            }
        });
        ids.insert(name.clone(), i);
        tokens.push(Value::String(name));
        // Control: matched in prompts as specials, printed only where a format shows them.
        kinds.push(Value::I32(if i < n_base + N_RESERVED { 3 } else { 5 }));
    }
    b.set("tokenizer.ggml.model", Value::String("gpt2".into()))?;
    b.set("tokenizer.ggml.pre", Value::String("kimi-k2".into()))?;
    b.set("tokenizer.ggml.tokens", Value::Array(tokens))?;
    b.set("tokenizer.ggml.token_type", Value::Array(kinds))?;
    b.set("tokenizer.ggml.merges", Value::Array(merges))?;
    let special = |key: &str| -> Option<u64> {
        let content = match tc.get(key)? {
            Json::String(s) => s.clone(),
            Json::Object(o) => o.get("content")?.as_str()?.to_string(),
            _ => return None,
        };
        ids.get(&content).copied()
    };
    for (key, stem) in [
        ("bos_token", "bos_token_id"),
        ("eos_token", "eos_token_id"),
        ("pad_token", "padding_token_id"),
        ("unk_token", "unknown_token_id"),
    ] {
        if let Some(id) = special(key) {
            b.set(&format!("tokenizer.ggml.{stem}"), Value::U32(id as u32))?;
        }
    }
    b.set("tokenizer.ggml.add_bos_token", Value::Bool(false))?;
    b.set("tokenizer.ggml.add_eos_token", Value::Bool(false))?;
    // Only ids n_base..n_base + N_RESERVED are control tokens the prompt tokenizer matches.
    for marker in CHAT_MARKERS {
        match ids.get(marker) {
            None => {
                return Err(format!(
                    "tokenizer_config.json: no `{marker}` in `added_tokens_decoder` within \
                     vocab_size {vocab_size} (the chat template's markers)"
                ));
            }
            Some(&id) if id >= n_base + N_RESERVED => {
                return Err(format!(
                    "tokenizer_config.json: `{marker}` is id {id}, past the control tokens \
                     {n_base}..{}",
                    n_base + N_RESERVED
                ));
            }
            Some(_) => {}
        }
    }
    // `<|end_of_msg|>` (config.json's eos_token_id) ends every message, the reply's too.
    b.set(
        "tokenizer.ggml.eot_token_id",
        Value::U32(ids["<|end_of_msg|>"] as u32),
    )?;
    b.set(
        "tokenizer.chat_template",
        Value::String(CHAT_TEMPLATE.into()),
    )?;
    Ok(())
}

/// The control tokens [`CHAT_TEMPLATE`] writes.
const CHAT_MARKERS: [&str; 4] = ["<|open|>", "<|sep|>", "<|close|>", "<|end_of_msg|>"];

/// `encoding_k3.py`'s `build_chat_segments` for text messages: user, system, assistant (with
/// its thinking channel when thinking is on, and its tool calls), tool results, the tool
/// declaration. `thinking` (or `enable_thinking`) turns the channel off when false. A run of
/// tool results whose every `tool_call_id` names one of the last assistant's calls is put in
/// the calls' order first, each named after its call (`normalize_xtml_tool_result_messages`).
pub(super) const CHAT_TEMPLATE: &str = r#"{%- set thinking = thinking if thinking is defined else (enable_thinking if enable_thinking is defined else true) -%}
{%- macro attr(key, value) -%}{{ ' ' ~ key ~ '="' ~ (value | string | replace('&', '&amp;') | replace('"', '&quot;')) ~ '"' }}{%- endmacro -%}
{%- macro content(c) -%}
{%- if c is string -%}{{ c }}{%- elif c is not none -%}{%- for p in c -%}{%- if p.type == 'text' -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}
{%- endmacro -%}
{%- if tools -%}
<|open|>message{{ attr('role', 'system') }}{{ attr('type', 'tool-declare') }}<|sep|># Tools
Here are the available tools, described in JSONSchema.

```json
{{ tools | tojson(sort_keys=true, separators=(',', ':')) }}
```<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}
{%- set ns = namespace(index=0, calls=none, name=none, sorted=false) -%}
{%- for m in messages -%}
{%- if m.role == 'user' or m.role == 'system' -%}
<|open|>message{{ attr('role', m.role) }}{% if m.name %}{{ attr('name', m.name) }}{% endif %}<|sep|>{{ content(m.content) }}<|close|>message<|sep|><|end_of_msg|>
{%- elif m.role == 'tool' -%}
{%- if loop.first or loop.previtem.role != 'tool' -%}
{%- set run = namespace(items=[], ok=true if ns.calls else false) -%}
{%- for r in messages[loop.index0:] -%}
{%- if r.role != 'tool' -%}{%- break -%}{%- endif -%}
{%- set f = namespace(at=0) -%}
{%- for c in ns.calls or [] -%}{%- if f.at == 0 and r.tool_call_id and c.id == r.tool_call_id -%}{%- set f.at = loop.index -%}{%- endif -%}{%- endfor -%}
{%- if f.at == 0 -%}{%- set run.ok = false -%}{%- endif -%}
{%- set run.items = run.items + [[f.at, r]] -%}
{%- endfor -%}
{%- set ns.sorted = run.ok -%}
{%- if run.ok -%}
{%- for c in ns.calls -%}{%- set p = loop.index -%}{%- for it in run.items -%}{%- if it[0] == p -%}
{%- set ns.index = ns.index + 1 -%}
<|open|>message{{ attr('role', 'tool') }}{{ attr('tool', (c.function or c).name) }}{{ attr('index', ns.index) }}<|sep|>{{ content(it[1].content) }}<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}{%- endfor -%}{%- endfor -%}
{%- endif -%}
{%- endif -%}
{%- if not ns.sorted -%}
{%- set ns.index = ns.index + 1 -%}
{%- set ns.name = m.tool or m.name -%}
{%- if not ns.name and ns.calls -%}
{%- for c in ns.calls -%}{%- if m.tool_call_id and c.id == m.tool_call_id -%}{%- set ns.name = (c.function or c).name -%}{%- endif -%}{%- endfor -%}
{%- if not ns.name and ns.index <= ns.calls | length -%}{%- set ns.name = (ns.calls[ns.index - 1].function or ns.calls[ns.index - 1]).name -%}{%- endif -%}
{%- endif -%}
<|open|>message{{ attr('role', 'tool') }}{{ attr('tool', ns.name) }}{{ attr('index', ns.index) }}<|sep|>{{ content(m.content) }}<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}
{%- elif m.role == 'assistant' -%}
{%- set ns.calls = m.tool_calls -%}
{%- set ns.index = 0 -%}
<|open|>message{{ attr('role', 'assistant') }}{% if m.name %}{{ attr('name', m.name) }}{% endif %}<|sep|>
{%- if thinking -%}
{%- set r = m.reasoning_content or m.reasoning -%}
<|open|>think<|sep|>{% if r and r | trim %}{{ r }}{% endif %}<|close|>think<|sep|>
{%- endif -%}
<|open|>response<|sep|>{{ content(m.content) }}<|close|>response<|sep|>
{%- if m.tool_calls -%}
<|open|>tools<|sep|>
{%- for tc in m.tool_calls -%}
{%- set fn = tc.function or tc -%}
<|open|>call{{ attr('tool', fn.name) }}{{ attr('index', loop.index) }}<|sep|>
{%- if fn.arguments is mapping -%}
{%- for key, value in fn.arguments | items -%}
{%- if value is string -%}{%- set t = 'string' -%}{%- elif value is boolean -%}{%- set t = 'boolean' -%}{%- elif value is none -%}{%- set t = 'null' -%}{%- elif value is number -%}{%- set t = 'number' -%}{%- elif value is mapping -%}{%- set t = 'object' -%}{%- else -%}{%- set t = 'array' -%}{%- endif -%}
<|open|>argument{{ attr('key', key) }}{{ attr('type', t) }}<|sep|>{% if value is string %}{{ value }}{% else %}{{ value | tojson(separators=(', ', ': ')) }}{% endif %}<|close|>argument<|sep|>
{%- endfor -%}
{%- endif -%}
<|close|>call<|sep|>
{%- endfor -%}
<|close|>tools<|sep|>
{%- endif -%}
<|close|>message<|sep|><|end_of_msg|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|open|>message{{ attr('role', 'assistant') }}<|sep|>{% if thinking %}<|open|>think<|sep|>{% else %}<|open|>response<|sep|>{% endif %}
{%- endif -%}"#;

#[cfg(test)]
mod tests;
