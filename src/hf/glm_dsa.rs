//! GLM-5 checkpoints (`glm_moe_dsa`, `GlmMoeDsaForCausalLM`: GLM-5, GLM-5.1, and GLM-5.4 as
//! described so far) as the `glm-dsa` GGUF llama.cpp's converter writes
//! (`GlmMoeDsaModel` on `DeepseekV2Model`):
//!
//! - norms and biases F32 (BF16 widened exactly), the router and the indexer's head weights
//!   F32, the projections as shipped;
//! - `kv_b_proj` split per head into `attn_k_b` and `attn_v_b`
//!   ([`super::glm5next::kv_b_split`]);
//! - the routed experts stacked, the shared expert and the leading dense MLPs as they are.
//!
//! The MTP block (`num_nextn_predict_layers`) is not opened: Legion does not draft with it yet.
//!
//! GLM-5.4's loop: no config of it is public, so the loop's keys are guesses. Any of these
//! spellings, at the top level, in `text_config` or in a `loop_config` object, gives it (the
//! first and last looped layer, both included, and the passes): `loop_start_layer` /
//! `loop_start` / `loop_layer_start` / `start_layer`, `loop_end_layer` / `loop_end` /
//! `loop_layer_end` / `end_layer`, or a `loop_layers` / `looped_layers` / `loop_range` pair;
//! `num_loops` / `loop_count` / `loop_iterations` / `num_loop_iterations` / `loop_times` /
//! `num_iterations`. They become the GGUF's `glm-dsa.loop.start`, `loop.end` (one past the
//! last) and `loop.count`. `legion serve --glm-loop` overrides them
//! ([`crate::model::glm_dsa::set_loop_override`]).

use serde_json::Value as Json;

use super::glm5next::{kv_b_split, moe, widen};
use super::qwen35::text_config;
use super::{Builder, num_f, num_u};
use crate::gguf::Value;

const ARCH: &str = "glm-dsa";

/// The config objects the loop keys may sit in: `text_config` (or the config), the config
/// itself, and a `loop_config` object of either.
fn loop_scopes(config: &Json) -> Vec<&Json> {
    let tc = text_config(config);
    let mut out = vec![tc, config];
    for c in [tc, config] {
        if let Some(l) = c.get("loop_config").filter(|l| l.is_object()) {
            out.push(l);
        }
    }
    out
}

/// The first of `names` the first scope that has one holds, with its name.
fn find_key<'j>(scopes: &[&'j Json], names: &[&str]) -> Option<(String, &'j Json)> {
    scopes.iter().find_map(|s| {
        names
            .iter()
            .find_map(|n| s.get(*n).map(|v| (n.to_string(), v)))
    })
}

/// A loop key's whole number.
fn int((name, v): (String, &Json)) -> Result<u64, String> {
    v.as_u64()
        .ok_or_else(|| format!("config.json: `{name}` is not a whole number"))
}

/// GLM-5.4's loop from the config, as `(first, last, passes)` with `last` included; `None`
/// when no loop key is there. A loop given in part is an error.
pub(super) fn config_loop(config: &Json) -> Result<Option<(u64, u64, u64)>, String> {
    let scopes = loop_scopes(config);
    let find = |names: &[&str]| find_key(&scopes, names);
    let start = find(&[
        "loop_start_layer",
        "loop_start",
        "loop_layer_start",
        "start_layer",
    ]);
    let end = find(&["loop_end_layer", "loop_end", "loop_layer_end", "end_layer"]);
    let range = find(&["loop_layers", "looped_layers", "loop_range"]);
    let count = find(&[
        "num_loops",
        "loop_count",
        "loop_iterations",
        "num_loop_iterations",
        "loop_times",
        "num_iterations",
    ]);
    if start.is_none() && end.is_none() && range.is_none() && count.is_none() {
        return Ok(None);
    }
    let (first, last) = match (start, end, range) {
        (Some(s), Some(e), None) => (int(s)?, int(e)?),
        (None, None, Some((name, v))) => {
            let pair: Option<Vec<u64>> = v
                .as_array()
                .and_then(|a| a.iter().map(Json::as_u64).collect());
            match pair.as_deref() {
                Some([a, b]) => (*a, *b),
                _ => return Err(format!("config.json: `{name}` is not a [first, last] pair")),
            }
        }
        _ => {
            return Err(
                "config.json: a loop needs its first and last layer (once) and its passes".into(),
            );
        }
    };
    let Some(count) = count else {
        return Err("config.json: the loop's layers without its number of passes".into());
    };
    let count = int(count)?;
    if last < first || count == 0 {
        return Err(format!(
            "config.json: a loop over layers {first}..={last}, {count} times"
        ));
    }
    Ok(Some((first, last, count)))
}

pub(super) fn build(b: &mut Builder, config: &Json) -> Result<(), String> {
    let tc = text_config(config);
    let n_layer = num_u(tc, "num_hidden_layers")?;
    let n_embd = num_u(tc, "hidden_size")?;
    let n_head = num_u(tc, "num_attention_heads")?;
    let n_expert = num_u(tc, "n_routed_experts")?;
    let ff_exp = num_u(tc, "moe_intermediate_size")?;
    let kv_lora = num_u(tc, "kv_lora_rank")?;
    let k_nope = num_u(tc, "qk_nope_head_dim")?;
    let k_rope = num_u(tc, "qk_rope_head_dim")?;
    let v_dim = num_u(tc, "v_head_dim")?;
    let first_dense = tc
        .get("first_k_dense_replace")
        .and_then(Json::as_u64)
        .unwrap_or(0);
    if tc.get("rope_interleave").and_then(Json::as_bool) == Some(false) {
        return Err("only interleaved RoPE (`rope_interleave`) is supported".into());
    }
    let rope = tc.get("rope_parameters").or_else(|| tc.get("rope_scaling"));
    if let Some(t) = rope
        .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
        .and_then(Json::as_str)
        && t != "default"
    {
        return Err(format!(
            "rope_type `{t}`: only the default RoPE is supported"
        ));
    }
    let rope_base = rope
        .and_then(|r| r.get("rope_theta"))
        .or_else(|| tc.get("rope_theta"))
        .and_then(Json::as_f64)
        .unwrap_or(10_000.0);
    if let Some(types) = tc.get("indexer_types").and_then(Json::as_array)
        && types.iter().any(|t| t.as_str() != Some("full"))
    {
        return Err("only `full` indexer_types are supported".into());
    }
    let looped = config_loop(config)?;
    if let Some((first, last, _)) = looped
        && last >= n_layer
    {
        return Err(format!(
            "config.json: a loop over layers {first}..={last} of {n_layer}"
        ));
    }
    let prefix = if b.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };

    // Metadata: what llama.cpp's converter writes (no MTP block), plus the loop.
    let u = |v: u64| Value::U32(v as u32);
    let f = |v: f64| Value::F32(v as f32);
    let k = |s: &str| format!("{ARCH}.{s}");
    b.set("general.architecture", Value::String(ARCH.into()))?;
    let dir = b.ckpt.dir().to_path_buf();
    if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
        b.set("general.name", Value::String(name.into()))?;
    }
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
    b.set(&k("attention.head_count"), u(n_head))?;
    b.set(&k("attention.head_count_kv"), u(1))?;
    b.set(&k("rope.freq_base"), f(rope_base))?;
    b.set(
        &k("attention.layer_norm_rms_epsilon"),
        f(num_f(tc, "rms_norm_eps")?),
    )?;
    b.set(&k("expert_count"), u(n_expert))?;
    b.set(
        &k("expert_used_count"),
        u(num_u(tc, "num_experts_per_tok")?),
    )?;
    if let Some(g) = tc.get("n_group").and_then(Json::as_u64) {
        b.set(&k("expert_group_count"), u(g))?;
    }
    if let Some(g) = tc.get("topk_group").and_then(Json::as_u64) {
        b.set(&k("expert_group_used_count"), u(g))?;
    }
    match tc.get("scoring_func").and_then(Json::as_str) {
        Some("sigmoid") | None => b.set(&k("expert_gating_func"), u(2))?,
        Some(other) => return Err(format!("scoring_func `{other}`: only sigmoid is supported")),
    }
    let vocab_size = num_u(tc, "vocab_size")?;
    b.set(&k("vocab_size"), u(vocab_size))?;
    b.set(&k("leading_dense_block_count"), u(first_dense))?;
    b.set(&k("attention.q_lora_rank"), u(num_u(tc, "q_lora_rank")?))?;
    b.set(&k("attention.kv_lora_rank"), u(kv_lora))?;
    b.set(&k("attention.key_length"), u(kv_lora + k_rope))?;
    b.set(&k("attention.value_length"), u(kv_lora))?;
    b.set(&k("attention.key_length_mla"), u(k_nope + k_rope))?;
    b.set(&k("attention.value_length_mla"), u(v_dim))?;
    b.set(&k("expert_feed_forward_length"), u(ff_exp))?;
    b.set(
        &k("expert_shared_count"),
        u(tc.get("n_shared_experts")
            .and_then(Json::as_u64)
            .unwrap_or(0)),
    )?;
    if let Some(s) = tc.get("routed_scaling_factor").and_then(Json::as_f64) {
        b.set(&k("expert_weights_scale"), f(s))?;
    }
    if tc.get("norm_topk_prob").and_then(Json::as_bool) == Some(true) {
        b.set(&k("expert_weights_norm"), Value::Bool(true))?;
    }
    b.set(&k("rope.dimension_count"), u(k_rope))?;
    b.set(
        &k("attention.indexer.head_count"),
        u(num_u(tc, "index_n_heads")?),
    )?;
    b.set(
        &k("attention.indexer.key_length"),
        u(num_u(tc, "index_head_dim")?),
    )?;
    b.set(&k("attention.indexer.top_k"), u(num_u(tc, "index_topk")?))?;
    b.set(&k("nextn_predict_layers"), u(0))?;
    if let Some((first, last, count)) = looped {
        b.set(&k("loop.start"), u(first))?;
        b.set(&k("loop.end"), u(last + 1))?;
        b.set(&k("loop.count"), u(count))?;
    }

    super::vocab::gpt2(b, &dir, config, vocab_size, "glm4")?;
    // A turn ends where the next user turn would start, as llama.cpp's GLM converter sets it.
    if let Some(id) = super::vocab::added_token_id(&dir, "<|user|>")? {
        b.set("tokenizer.ggml.eot_token_id", u(id))?;
    }

    // Tensors.
    let embd = format!("{prefix}embed_tokens.weight");
    b.direct("token_embd.weight", &embd, None)?;
    let tied = tc
        .get("tie_word_embeddings")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let head = if b.has("lm_head.weight") && !tied {
        "lm_head.weight".to_string()
    } else {
        embd
    };
    b.direct("output.weight", &head, None)?;
    widen(b, "output_norm.weight", &format!("{prefix}norm.weight"))?;
    for il in 0..n_layer {
        let src = format!("{prefix}layers.{il}.");
        let blk = format!("blk.{il}.");
        let s = |t: &str| format!("{src}{t}");
        let d = |t: &str| format!("{blk}{t}");
        let a = |t: &str| s(&format!("self_attn.{t}"));
        widen(b, &d("attn_norm.weight"), &s("input_layernorm.weight"))?;
        widen(
            b,
            &d("ffn_norm.weight"),
            &s("post_attention_layernorm.weight"),
        )?;
        for (g, h) in [
            ("attn_q_a", "q_a_proj"),
            ("attn_q_b", "q_b_proj"),
            ("attn_kv_a_mqa", "kv_a_proj_with_mqa"),
            ("attn_output", "o_proj"),
        ] {
            b.direct(&d(&format!("{g}.weight")), &a(&format!("{h}.weight")), None)?;
        }
        for (g, h) in [
            ("attn_q_a_norm", "q_a_layernorm"),
            ("attn_kv_a_norm", "kv_a_layernorm"),
        ] {
            widen(b, &d(&format!("{g}.weight")), &a(&format!("{h}.weight")))?;
        }
        kv_b_split(
            b,
            &a("kv_b_proj.weight"),
            &d,
            n_head,
            kv_lora,
            k_nope,
            v_dim,
        )?;
        // The lightning indexer (loaded; its selection is every position within its budget).
        if b.has(&a("indexer.wk.weight")) {
            b.direct(&d("indexer.attn_k.weight"), &a("indexer.wk.weight"), None)?;
            b.direct(
                &d("indexer.attn_q_b.weight"),
                &a("indexer.wq_b.weight"),
                None,
            )?;
            for (g, h) in [
                ("indexer.k_norm.weight", "indexer.k_norm.weight"),
                ("indexer.k_norm.bias", "indexer.k_norm.bias"),
                ("indexer.proj.weight", "indexer.weights_proj.weight"),
            ] {
                widen(b, &d(g), &a(h))?;
            }
        }
        if il < first_dense {
            for (g, h) in [
                ("ffn_gate", "gate_proj"),
                ("ffn_up", "up_proj"),
                ("ffn_down", "down_proj"),
            ] {
                b.direct(
                    &d(&format!("{g}.weight")),
                    &s(&format!("mlp.{h}.weight")),
                    None,
                )?;
            }
        } else {
            moe(b, &s, &d, n_embd, n_expert, ff_exp, false)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
