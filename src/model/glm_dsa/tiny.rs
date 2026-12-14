//! A tiny GLM-5 with random F32 weights: [`N_PHYS`] blocks (the first dense, the rest MoE of
//! [`N_EXPERT`] experts, [`N_USED`] a token, one shared expert), MLA with a latent of
//! [`KV_LORA`] and [`K_ROT`] rotated dimensions, the indexer's weights. Its weights are made
//! once as a checkpoint's ([`hf_tensors`], Hugging Face names and row-major shapes), then
//! written as a `glm-dsa` GGUF ([`write_gguf`], byte tokenizer) in one of three [`Form`]s:
//! plain GLM-5, GLM-5.4 with blocks [`LOOP`] run twice, or that loop unrolled into blocks of
//! their own; or as a safetensors checkpoint ([`write_hf`]).

use std::path::Path;

use serde_json::json;

use crate::engine::sampling::Rng;
use crate::ggml::types;
use crate::gguf::{GgufError, GgufWriter, Value};
use crate::model::qwen35::tiny::{SPECIAL_TOKENS, byte_tokenizer_with};

use super::{ARCH, GlmLoop};

pub const E: i64 = 64;
pub const N_HEAD: i64 = 2;
pub const Q_LORA: i64 = 32;
pub const KV_LORA: i64 = 32;
pub const K_NOPE: i64 = 32;
pub const K_ROT: i64 = 16;
pub const V_HEAD: i64 = 32;
pub const FF: i64 = 64;
pub const FF_EXP: i64 = 32;
pub const N_EXPERT: i64 = 8;
pub const N_USED: i64 = 2;
pub const N_PHYS: usize = 6;
pub const N_DENSE: usize = 1;
/// GLM-5.4's loop at this scale: blocks 2 and 3 twice (slots 0, 1, 2, 3, 2, 3, 4, 5).
pub const LOOP: GlmLoop = GlmLoop {
    start: 2,
    end: 4,
    count: 2,
};
pub const IDX_HEADS: i64 = 2;
pub const IDX_DIM: i64 = 32;
/// The indexer's budget: past every prompt of the tests.
pub const TOP_K: u32 = 256;
pub const CTX: u32 = 256;
pub const RMS_EPS: f32 = 1e-5;
pub const ROPE_BASE: f32 = 10_000.0;
pub const WEIGHTS_SCALE: f32 = 2.5;

/// The chat template of the GGUFs (for a `legion serve` run).
const TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}\
     <|im_end|>\n{% endfor %}<|im_start|>assistant\n";

/// The vocabulary of the byte tokenizer.
pub fn n_vocab() -> i64 {
    (256 + SPECIAL_TOKENS.len()) as i64
}

/// How [`write_gguf`] lays the blocks out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// GLM-5: the blocks once.
    Plain,
    /// GLM-5.4: the blocks with the `loop.*` keys of [`LOOP`].
    Looped,
    /// [`Form::Looped`]'s slots as blocks of their own (the looped blocks' weights copied).
    Unrolled,
    /// GLM-5.4 by name, without its loop keys (refused unless the loop is given).
    NamedNoLoop,
}

/// A checkpoint tensor: name, row-major shape (outermost first) and F32 values.
pub struct HfTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// The checkpoint's tensors for `seed` (layers `0..N_PHYS`).
pub fn hf_tensors(seed: u64) -> Vec<HfTensor> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    let mut add = |name: String, shape: &[i64], scale: f32, bias: f32| {
        let n: i64 = shape.iter().product();
        let values = (0..n)
            .map(|_| bias + scale * (rng.next_f64() as f32 * 2.0 - 1.0))
            .collect();
        out.push(HfTensor {
            name,
            shape: shape.iter().map(|&d| d as usize).collect(),
            values,
        });
    };
    // A weight with `n_in` inputs scaled for unit-variance outputs.
    let w = |n_in: i64| (3.0 / n_in as f32).sqrt();
    let nv = n_vocab();
    let dq = K_NOPE + K_ROT;
    add("model.embed_tokens.weight".into(), &[nv, E], 0.5, 0.0);
    add("model.norm.weight".into(), &[E], 0.1, 1.0);
    add("lm_head.weight".into(), &[nv, E], w(E), 0.0);
    for il in 0..N_PHYS {
        let l = |s: &str| format!("model.layers.{il}.{s}");
        add(l("input_layernorm.weight"), &[E], 0.1, 1.0);
        add(l("post_attention_layernorm.weight"), &[E], 0.1, 1.0);
        let a = |s: &str| l(&format!("self_attn.{s}"));
        add(a("q_a_proj.weight"), &[Q_LORA, E], w(E), 0.0);
        add(a("q_a_layernorm.weight"), &[Q_LORA], 0.1, 1.0);
        add(a("q_b_proj.weight"), &[N_HEAD * dq, Q_LORA], w(Q_LORA), 0.0);
        add(
            a("kv_a_proj_with_mqa.weight"),
            &[KV_LORA + K_ROT, E],
            w(E),
            0.0,
        );
        add(a("kv_a_layernorm.weight"), &[KV_LORA], 0.1, 1.0);
        add(
            a("kv_b_proj.weight"),
            &[N_HEAD * (K_NOPE + V_HEAD), KV_LORA],
            w(KV_LORA),
            0.0,
        );
        add(
            a("o_proj.weight"),
            &[E, N_HEAD * V_HEAD],
            w(N_HEAD * V_HEAD),
            0.0,
        );
        add(
            a("indexer.wq_b.weight"),
            &[IDX_HEADS * IDX_DIM, Q_LORA],
            w(Q_LORA),
            0.0,
        );
        add(a("indexer.wk.weight"), &[IDX_DIM, E], w(E), 0.0);
        add(a("indexer.k_norm.weight"), &[IDX_DIM], 0.1, 1.0);
        add(a("indexer.k_norm.bias"), &[IDX_DIM], 0.1, 0.0);
        add(a("indexer.weights_proj.weight"), &[IDX_HEADS, E], w(E), 0.0);
        if il < N_DENSE {
            add(l("mlp.gate_proj.weight"), &[FF, E], w(E), 0.0);
            add(l("mlp.up_proj.weight"), &[FF, E], w(E), 0.0);
            add(l("mlp.down_proj.weight"), &[E, FF], w(FF), 0.0);
        } else {
            add(l("mlp.gate.weight"), &[N_EXPERT, E], 2.0 * w(E), 0.0);
            add(l("mlp.gate.e_score_correction_bias"), &[N_EXPERT], 0.2, 0.0);
            for e in 0..N_EXPERT {
                let x = |s: &str| l(&format!("mlp.experts.{e}.{s}"));
                add(x("gate_proj.weight"), &[FF_EXP, E], w(E), 0.0);
                add(x("up_proj.weight"), &[FF_EXP, E], w(E), 0.0);
                add(x("down_proj.weight"), &[E, FF_EXP], w(FF_EXP), 0.0);
            }
            let x = |s: &str| l(&format!("mlp.shared_experts.{s}"));
            add(x("gate_proj.weight"), &[FF_EXP, E], w(E), 0.0);
            add(x("up_proj.weight"), &[FF_EXP, E], w(E), 0.0);
            add(x("down_proj.weight"), &[E, FF_EXP], w(FF_EXP), 0.0);
        }
    }
    out
}

/// The checkpoint's tensors by name.
fn by_name(ts: &[HfTensor]) -> std::collections::HashMap<&str, &HfTensor> {
    ts.iter().map(|t| (t.name.as_str(), t)).collect()
}

/// The checkpoint layers [`write_gguf`]'s blocks come from in `form`.
pub fn block_layers(form: Form) -> Vec<usize> {
    match form {
        Form::Unrolled => {
            let mut v: Vec<usize> = (0..LOOP.end).collect();
            for _ in 1..LOOP.count {
                v.extend(LOOP.start..LOOP.end);
            }
            v.extend(LOOP.end..N_PHYS);
            v
        }
        _ => (0..N_PHYS).collect(),
    }
}

/// Writes the tiny model to `path` as a `glm-dsa` GGUF in `form`.
pub fn write_gguf(path: impl AsRef<Path>, seed: u64, form: Form) -> Result<(), GgufError> {
    let ts = hf_tensors(seed);
    let t = by_name(&ts);
    let blocks = block_layers(form);
    let mut g = GgufWriter::new();
    g.set("general.architecture", &Value::String(ARCH.into()))?;
    let name = match form {
        Form::Plain | Form::Unrolled => "tiny-GLM-5",
        Form::Looped | Form::NamedNoLoop => "tiny-GLM-5.4",
    };
    g.set("general.name", &Value::String(name.into()))?;
    byte_tokenizer_with(&mut g, &[], Some(TEMPLATE))?;
    let u = Value::U32;
    let mut key = |k: &str, v: Value| g.set(&format!("{ARCH}.{k}"), &v).map(|_| ());
    key("block_count", u(blocks.len() as u32))?;
    key("context_length", u(CTX))?;
    key("embedding_length", u(E as u32))?;
    key("feed_forward_length", u(FF as u32))?;
    key("attention.head_count", u(N_HEAD as u32))?;
    key("attention.head_count_kv", u(1))?;
    key("rope.freq_base", Value::F32(ROPE_BASE))?;
    key("attention.layer_norm_rms_epsilon", Value::F32(RMS_EPS))?;
    key("expert_count", u(N_EXPERT as u32))?;
    key("expert_used_count", u(N_USED as u32))?;
    key("expert_gating_func", u(2))?;
    key("expert_shared_count", u(1))?;
    key("leading_dense_block_count", u(N_DENSE as u32))?;
    key("expert_feed_forward_length", u(FF_EXP as u32))?;
    key("expert_weights_scale", Value::F32(WEIGHTS_SCALE))?;
    key("expert_weights_norm", Value::Bool(true))?;
    key("attention.q_lora_rank", u(Q_LORA as u32))?;
    key("attention.kv_lora_rank", u(KV_LORA as u32))?;
    key("attention.key_length", u((KV_LORA + K_ROT) as u32))?;
    key("attention.value_length", u(KV_LORA as u32))?;
    key("attention.key_length_mla", u((K_NOPE + K_ROT) as u32))?;
    key("attention.value_length_mla", u(V_HEAD as u32))?;
    key("rope.dimension_count", u(K_ROT as u32))?;
    key("attention.indexer.head_count", u(IDX_HEADS as u32))?;
    key("attention.indexer.key_length", u(IDX_DIM as u32))?;
    key("attention.indexer.top_k", u(TOP_K))?;
    key("vocab_size", u(n_vocab() as u32))?;
    if form == Form::Looped {
        key("loop.start", u(LOOP.start as u32))?;
        key("loop.end", u(LOOP.end as u32))?;
        key("loop.count", u(LOOP.count as u32))?;
    }
    let mut add = |name: String, shape: Vec<i64>, v: &[f32]| {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        g.add_tensor(&name, types::F32, &shape, &bytes).map(|_| ())
    };
    // A checkpoint tensor as is: its row-major dims reversed.
    let direct = |add: &mut dyn FnMut(String, Vec<i64>, &[f32]) -> Result<(), GgufError>,
                  name: &str,
                  src: &str|
     -> Result<(), GgufError> {
        let s = t[src];
        let shape = s.shape.iter().rev().map(|&d| d as i64).collect();
        add(name.into(), shape, &s.values)
    };
    direct(&mut add, "token_embd.weight", "model.embed_tokens.weight")?;
    direct(&mut add, "output.weight", "lm_head.weight")?;
    direct(&mut add, "output_norm.weight", "model.norm.weight")?;
    for (ib, &il) in blocks.iter().enumerate() {
        let d = |s: &str| format!("blk.{ib}.{s}");
        let l = |s: &str| format!("model.layers.{il}.{s}");
        let a = |s: &str| l(&format!("self_attn.{s}"));
        for (dst, src) in [
            ("attn_norm.weight", l("input_layernorm.weight")),
            ("ffn_norm.weight", l("post_attention_layernorm.weight")),
            ("attn_q_a.weight", a("q_a_proj.weight")),
            ("attn_q_a_norm.weight", a("q_a_layernorm.weight")),
            ("attn_q_b.weight", a("q_b_proj.weight")),
            ("attn_kv_a_mqa.weight", a("kv_a_proj_with_mqa.weight")),
            ("attn_kv_a_norm.weight", a("kv_a_layernorm.weight")),
            ("attn_output.weight", a("o_proj.weight")),
            ("indexer.attn_q_b.weight", a("indexer.wq_b.weight")),
            ("indexer.attn_k.weight", a("indexer.wk.weight")),
            ("indexer.k_norm.weight", a("indexer.k_norm.weight")),
            ("indexer.k_norm.bias", a("indexer.k_norm.bias")),
            ("indexer.proj.weight", a("indexer.weights_proj.weight")),
        ] {
            direct(&mut add, &d(dst), &src)?;
        }
        // kv_b per head: K_NOPE key rows, then V_HEAD value rows, of KV_LORA values.
        let kvb = &t[a("kv_b_proj.weight").as_str()].values;
        let (per, kl) = ((K_NOPE + V_HEAD) as usize, KV_LORA as usize);
        let mut kb = Vec::new();
        let mut vb = Vec::new();
        for h in 0..N_HEAD as usize {
            for c in 0..kl {
                for r in 0..K_NOPE as usize {
                    kb.push(kvb[(h * per + r) * kl + c]);
                }
            }
            let v0 = (h * per + K_NOPE as usize) * kl;
            vb.extend_from_slice(&kvb[v0..v0 + V_HEAD as usize * kl]);
        }
        add(d("attn_k_b.weight"), vec![K_NOPE, KV_LORA, N_HEAD], &kb)?;
        add(d("attn_v_b.weight"), vec![KV_LORA, V_HEAD, N_HEAD], &vb)?;
        if il < N_DENSE {
            for (dst, src) in [
                ("ffn_gate", "gate_proj"),
                ("ffn_up", "up_proj"),
                ("ffn_down", "down_proj"),
            ] {
                direct(
                    &mut add,
                    &d(&format!("{dst}.weight")),
                    &l(&format!("mlp.{src}.weight")),
                )?;
            }
        } else {
            direct(&mut add, &d("ffn_gate_inp.weight"), &l("mlp.gate.weight"))?;
            direct(
                &mut add,
                &d("exp_probs_b.bias"),
                &l("mlp.gate.e_score_correction_bias"),
            )?;
            for (dst, src, shape) in [
                ("ffn_gate_exps", "gate_proj", [E, FF_EXP, N_EXPERT]),
                ("ffn_up_exps", "up_proj", [E, FF_EXP, N_EXPERT]),
                ("ffn_down_exps", "down_proj", [FF_EXP, E, N_EXPERT]),
            ] {
                let v: Vec<f32> = (0..N_EXPERT)
                    .flat_map(|e| {
                        t[l(&format!("mlp.experts.{e}.{src}.weight")).as_str()]
                            .values
                            .iter()
                            .copied()
                    })
                    .collect();
                add(d(&format!("{dst}.weight")), shape.to_vec(), &v)?;
            }
            for (dst, src) in [
                ("ffn_gate_shexp", "gate_proj"),
                ("ffn_up_shexp", "up_proj"),
                ("ffn_down_shexp", "down_proj"),
            ] {
                direct(
                    &mut add,
                    &d(&format!("{dst}.weight")),
                    &l(&format!("mlp.shared_experts.{src}.weight")),
                )?;
            }
        }
    }
    g.write(path)
}

/// Writes the tiny model as a safetensors checkpoint into `dir` (`config.json`, one F32
/// shard, a small BPE `tokenizer.json`), with GLM-5.4's loop in the config when `looped`.
pub fn write_hf(dir: &Path, seed: u64, looped: bool) -> std::io::Result<()> {
    let ts = hf_tensors(seed);
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for t in &ts {
        let bytes: Vec<u8> = t.values.iter().flat_map(|x| x.to_le_bytes()).collect();
        header.insert(
            t.name.clone(),
            json!({"dtype": "F32", "shape": t.shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
        );
        data.extend(bytes);
    }
    let mut h = serde_json::to_vec(&header)?;
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(dir.join("model.safetensors"), out)?;
    let mut config = json!({
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": N_PHYS,
        "hidden_size": E,
        "intermediate_size": FF,
        "moe_intermediate_size": FF_EXP,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_HEAD,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": K_NOPE,
        "qk_rope_head_dim": K_ROT,
        "qk_head_dim": K_NOPE + K_ROT,
        "v_head_dim": V_HEAD,
        "head_dim": K_ROT,
        "n_routed_experts": N_EXPERT,
        "n_shared_experts": 1,
        "num_experts_per_tok": N_USED,
        "first_k_dense_replace": N_DENSE,
        "moe_layer_freq": 1,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": WEIGHTS_SCALE,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "index_n_heads": IDX_HEADS,
        "index_head_dim": IDX_DIM,
        "index_topk": TOP_K,
        "indexer_rope_interleave": true,
        "rope_interleave": true,
        "rope_parameters": {"rope_theta": ROPE_BASE, "rope_type": "default"},
        "max_position_embeddings": CTX,
        "rms_norm_eps": RMS_EPS,
        "vocab_size": n_vocab(),
        "tie_word_embeddings": false,
        "num_nextn_predict_layers": 0
    });
    if looped {
        config["loop_layers"] = json!([LOOP.start, LOOP.end - 1]);
        config["num_loops"] = json!(LOOP.count);
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
            "added_tokens": [
                {"id": 256, "content": "<|endoftext|>", "special": true},
                {"id": 257, "content": "<|user|>", "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": {"type": "ByteLevel"}
        }))?,
    )?;
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "eos_token": "<|endoftext|>",
            "chat_template": "{{ messages[0]['content'] }}"
        }))?,
    )?;
    Ok(())
}
