//! The Kimi-K3 converter's own transforms on fake checkpoints: the per-channel KDA decay, the
//! absorbed MLA matrices, the MXFP4 scales as E4M3 powers of two, the tiktoken merges.

use std::path::Path;
use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::safetensors::Checkpoint;

/// A one-file safetensors checkpoint of `(name, dtype, shape, bytes)`.
fn write_checkpoint(dir: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
        );
        data.extend_from_slice(bytes);
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `n` values `base + i` as BF16 bytes (exact for small `n`).
fn bf16s(n: usize, base: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (((base + i as f32).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn as_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn as_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

fn computed(b: &Builder, name: &str) -> Vec<u8> {
    match b.recipes.get(name) {
        Some(Recipe::Computed(f)) => f().unwrap(),
        r => panic!("{name}: {r:?}"),
    }
}

fn shape_of(b: &Builder, name: &str) -> Vec<u64> {
    b.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap()
        .shape
        .clone()
}

#[test]
fn e4m3_powers_of_two_are_exact() {
    for p in -9..=8 {
        let v = super::super::nvfp4::e4m3_to_f32(e4m3_pow2(p));
        assert_eq!(v, 2f32.powi(p), "2^{p}");
    }
}

#[test]
fn byte_chars_are_gpt2s() {
    let c = byte_chars();
    assert_eq!(c[b'a' as usize], 'a');
    assert_eq!(c[b' ' as usize], 'Ġ');
    assert_eq!(c[b'\n' as usize], 'Ċ');
    let mut all: Vec<char> = c.to_vec();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 256);
}

#[test]
fn bpe_parts_split_at_the_last_merge() {
    // a, b, c, ab, abc: "abc" is ab + c, "ab" a + b.
    let toks: Vec<&[u8]> = vec![b"a", b"b", b"c", b"ab", b"abc"];
    let ranks: HashMap<&[u8], u32> = toks
        .iter()
        .enumerate()
        .map(|(i, t)| (*t, i as u32))
        .collect();
    assert_eq!(bpe_parts(&ranks, b"abc", 4), [(0, 2), (2, 3)]);
    assert_eq!(bpe_parts(&ranks, b"ab", 3), [(0, 1), (1, 2)]);
}

/// The vocab of a two-rank tiktoken (`a`, `b`) and 260 rows with the chat markers at
/// `marker_ids`: ids 2..258 are the control tokens, 258 and 259 unused padding.
fn vocab_with_markers(marker_ids: [u64; 4]) -> Result<(), String> {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(dir.path(), &[]);
    std::fs::write(dir.path().join("tiktoken.model"), "YQ== 0\nYg== 1\n").unwrap();
    let added: serde_json::Map<String, serde_json::Value> = CHAT_MARKERS
        .iter()
        .zip(marker_ids)
        .map(|(m, id)| (id.to_string(), json!({"content": m})))
        .collect();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"added_tokens_decoder": added}).to_string(),
    )
    .unwrap();
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    vocab(&mut b, dir.path(), 260)
}

/// The chat markers must be control tokens: one in the unused padding range is refused.
#[test]
fn chat_markers_must_be_control_tokens() {
    vocab_with_markers([2, 3, 4, 5]).unwrap();
    let Err(err) = vocab_with_markers([2, 3, 4, 259]) else {
        panic!("accepted")
    };
    assert!(
        err.contains("<|end_of_msg|>") && err.contains("259"),
        "{err}"
    );
}

/// A KDA layer `l.*` of `n_head` heads of `head` with the decay `A_log = ln(logs)`, converted
/// as `blk.0.*`.
fn kda_layer(head: usize, n_head: usize, conv: usize, logs: &[f32]) -> Result<Builder, String> {
    let c = head * n_head;
    let dir = tempfile::tempdir().unwrap();
    let a = |t: &str| format!("l.{t}");
    let mut ts: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for p in ["q", "k", "v", "b", "f_a", "f_b", "g"] {
        ts.push((
            a(&format!("{p}_proj.weight")),
            "BF16",
            vec![2, 2],
            bf16s(4, 0.0),
        ));
    }
    for x in ["q", "k", "v"] {
        ts.push((
            a(&format!("{x}_conv1d.weight")),
            "BF16",
            vec![c, 1, conv],
            bf16s(c * conv, 0.0),
        ));
    }
    let logs: Vec<f32> = logs.iter().map(|v| v.ln()).collect();
    ts.push((a("A_log"), "F32", vec![logs.len()], f32s(&logs)));
    ts.push((a("dt_bias"), "F32", vec![c], f32s(&vec![0.5; c])));
    ts.push((a("o_norm.weight"), "BF16", vec![head], bf16s(head, 1.0)));
    write_checkpoint(dir.path(), &ts);
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    let d = |t: &str| format!("blk.0.{t}");
    kda(&mut b, &a, &d, head as u64, n_head as u64, conv as u64)?;
    Ok(b)
}

/// The KDA decay: one value per channel of a head (shared by the heads), or one per head.
#[test]
fn kda_decay_is_per_channel() {
    let (head, n_head, conv) = (2usize, 3usize, 4usize);
    let c = head * n_head;
    for (n, want) in [
        // per channel: a[h·d + i] = A[i]
        (head, vec![0f32, 1., 0., 1., 0., 1.]),
        // per head: each repeated d times
        (n_head, vec![0f32, 0., 1., 1., 2., 2.]),
    ] {
        let logs: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b = kda_layer(head, n_head, conv, &logs).unwrap();
        let got = as_f32(&computed(&b, "blk.0.ssm_a"));
        // exp(A_log) is the index: ssm_a = -index.
        let want: Vec<f32> = want.iter().map(|&i| -i).collect();
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() < 1e-5 * w.abs().max(1.0),
                "{got:?} vs {want:?}"
            );
        }
        assert_eq!(
            shape_of(&b, "blk.0.ssm_conv1d_q.weight"),
            [conv as u64, 1, c as u64]
        );
    }
}

/// As many heads as channels a head: the decay's layout is ambiguous, refused rather than
/// guessed (per-head values `[1, 2]` would otherwise come out per channel as `[1, 2, 1, 2]`).
#[test]
fn kda_decay_with_equal_dims_is_refused() {
    let Err(err) = kda_layer(2, 2, 4, &[1.0, 2.0]) else {
        panic!("accepted")
    };
    assert!(err.contains("ambiguous"), "{err}");
}

/// Plain experts must each be `[rows, k]`: two of `[1, 64]` and `[3, 64]` add up to the bytes
/// of two `[2, 64]` but are refused.
#[test]
fn plain_experts_check_each_shape() {
    let dir = tempfile::tempdir().unwrap();
    let ts = vec![
        (
            "e.0.w1.weight".to_string(),
            "BF16",
            vec![1, 64],
            bf16s(64, 0.0),
        ),
        (
            "e.1.w1.weight".to_string(),
            "BF16",
            vec![3, 64],
            bf16s(192, 0.0),
        ),
    ];
    write_checkpoint(dir.path(), &ts);
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    let srcs = ["e.0.w1".to_string(), "e.1.w1".to_string()];
    let err = experts(&mut b, "blk.0.ffn_gate_exps.weight", &srcs, [64, 2, 2]).unwrap_err();
    assert!(err.contains("e.0.w1.weight"), "{err}");
}

/// `attn_k_b`: per head, kv_b's nope rows transposed, the shared key passed through by an
/// identity; `attn_v_b` the value rows.
#[test]
fn mla_absorbs_kv_b() {
    let m = Mla {
        n_head: 2,
        kv_lora: 3,
        nope: 2,
        rot: 1,
        v_dim: 2,
    };
    let (h, lora, nope, rot, vd) = (2usize, 3usize, 2usize, 1usize, 2usize);
    let e = 4usize;
    let per = nope + vd;
    let dir = tempfile::tempdir().unwrap();
    let a = |t: &str| format!("l.{t}");
    let mut ts: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for p in ["q_a_proj", "q_b_proj", "g_proj"] {
        ts.push((a(&format!("{p}.weight")), "BF16", vec![2, 2], bf16s(4, 0.0)));
    }
    for p in ["q_a_layernorm", "kv_a_layernorm"] {
        ts.push((a(&format!("{p}.weight")), "BF16", vec![2], bf16s(2, 1.0)));
    }
    ts.push((
        a("kv_a_proj_with_mqa.weight"),
        "BF16",
        vec![lora + rot, e],
        bf16s((lora + rot) * e, 0.0),
    ));
    ts.push((
        a("kv_b_proj.weight"),
        "BF16",
        vec![h * per, lora],
        bf16s(h * per * lora, 1.0),
    ));
    write_checkpoint(dir.path(), &ts);
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    let d = |t: &str| format!("blk.0.{t}");
    mla_attention(&mut b, &a, &d, &m).unwrap();
    let (dq, dr) = (nope + rot, lora + rot);
    assert_eq!(
        shape_of(&b, "blk.0.attn_k_b.weight"),
        [dq as u64, dr as u64, h as u64]
    );
    let kb = as_bf16(&computed(&b, "blk.0.attn_k_b.weight"));
    let kv_b = |row: usize, col: usize| 1.0 + (row * lora + col) as f32;
    for hd in 0..h {
        for j in 0..dr {
            for i in 0..dq {
                let want = if i < nope && j < lora {
                    kv_b(hd * per + i, j)
                } else if i >= nope && j >= lora && i - nope == j - lora {
                    1.0
                } else {
                    0.0
                };
                assert_eq!(kb[(hd * dr + j) * dq + i], want, "({i}, {j}, {hd})");
            }
        }
    }
    assert_eq!(
        shape_of(&b, "blk.0.attn_v_b.weight"),
        [lora as u64, vd as u64, h as u64]
    );
    assert_eq!(
        shape_of(&b, "blk.0.attn_kv_a_mqa.weight"),
        [e as u64, lora as u64]
    );
    assert_eq!(
        // `[e, rot]` with the trailing 1 of rot trimmed, as GGUF readers see it.
        shape_of(&b, "blk.0.attn_k_rot.weight"),
        [e as u64]
    );
}

/// The template against `encoding_k3.py`'s `build_chat_segments` (the texts it renders, as
/// reference strings) on a chat with tools, a call, its result and thinking on and off.
#[test]
fn chat_template_matches_encoding_k3() {
    use crate::engine::{Message, Role, Tool, ToolCall};
    let tpl = crate::chat_template::ChatTemplate::new(CHAT_TEMPLATE, "[BOS]", "[EOS]").unwrap();
    let tools = [Tool {
        name: "get_weather".into(),
        description: Some("Weather & \"forecast\"".into()),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}),
        strict: false,
    }];
    let msg = |role, content: &str| Message {
        role: Some(role),
        content: content.into(),
        ..Default::default()
    };
    let messages = [
        msg(Role::System, "Be brief."),
        msg(Role::User, "Weather in Paris?"),
        Message {
            reasoning: Some("Need the tool.".into()),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris","days":2,"opts":{"u":"C"}}"#.into(),
            }],
            ..msg(Role::Assistant, "")
        },
        Message {
            tool_call_id: Some("c1".into()),
            ..msg(Role::Tool, "Sunny")
        },
        Message {
            reasoning: Some("ok".into()),
            ..msg(Role::Assistant, "Sunny.")
        },
        msg(Role::User, "Thanks"),
    ];
    for (thinking, want) in [(true, THINKING_ON), (false, THINKING_OFF)] {
        let mut kwargs = serde_json::Map::new();
        kwargs.insert("enable_thinking".into(), json!(thinking));
        let got = tpl.render(None, &messages, &tools, true, &kwargs).unwrap();
        assert_eq!(got, want, "thinking {thinking}");
    }
}

/// Tool results given out of call order are rendered in it, indexed and named by their calls
/// (`normalize_xtml_tool_result_messages`); a run with an unknown id stays as given.
#[test]
fn chat_template_orders_tool_results_by_call() {
    use crate::engine::{Message, Role, ToolCall};
    let tpl = crate::chat_template::ChatTemplate::new(CHAT_TEMPLATE, "[BOS]", "[EOS]").unwrap();
    let msg = |role, content: &str| Message {
        role: Some(role),
        content: content.into(),
        ..Default::default()
    };
    let call = |id: &str, name: &str| ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: "{}".into(),
    };
    let result = |id: &str, content: &str| Message {
        tool_call_id: Some(id.into()),
        ..msg(Role::Tool, content)
    };
    let render = |results: Vec<Message>| {
        let mut messages = vec![
            msg(Role::User, "Go"),
            Message {
                tool_calls: vec![call("a1", "alpha"), call("b2", "beta")],
                ..msg(Role::Assistant, "")
            },
        ];
        messages.extend(results);
        let mut kwargs = serde_json::Map::new();
        kwargs.insert("enable_thinking".into(), json!(false));
        let got = tpl.render(None, &messages, &[], false, &kwargs).unwrap();
        got[got.find("<|close|>tools").unwrap()..].to_string()
    };
    let tool = |name: &str, index: u32, content: &str| {
        format!(
            "<|open|>message role=\"tool\" tool=\"{name}\" index=\"{index}\"<|sep|>{content}<|close|>message<|sep|><|end_of_msg|>"
        )
    };
    let in_order = format!("{}{}", tool("alpha", 1, "A"), tool("beta", 2, "B"));
    assert!(render(vec![result("b2", "B"), result("a1", "A")]).ends_with(&in_order));
    assert!(render(vec![result("a1", "A"), result("b2", "B")]).ends_with(&in_order));
    // An id that names no call: as given, numbered in that order (the unknown one named by
    // its position).
    let as_given = format!("{}{}", tool("beta", 1, "B"), tool("beta", 2, "X"));
    let got = render(vec![result("b2", "B"), result("zz", "X")]);
    assert!(got.ends_with(&as_given), "{got}");
}

const THINKING_ON: &str = r#"<|open|>message role="system" type="tool-declare"<|sep|># Tools
Here are the available tools, described in JSONSchema.

```json
[{"function":{"description":"Weather & \"forecast\"","name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"type":"object"}},"type":"function"}]
```<|close|>message<|sep|><|end_of_msg|><|open|>message role="system"<|sep|>Be brief.<|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>Weather in Paris?<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>Need the tool.<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="get_weather" index="1"<|sep|><|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|><|open|>argument key="days" type="number"<|sep|>2<|close|>argument<|sep|><|open|>argument key="opts" type="object"<|sep|>{"u": "C"}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="get_weather" index="1"<|sep|>Sunny<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>ok<|close|>think<|sep|><|open|>response<|sep|>Sunny.<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>Thanks<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>"#;
const THINKING_OFF: &str = r#"<|open|>message role="system" type="tool-declare"<|sep|># Tools
Here are the available tools, described in JSONSchema.

```json
[{"function":{"description":"Weather & \"forecast\"","name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"type":"object"}},"type":"function"}]
```<|close|>message<|sep|><|end_of_msg|><|open|>message role="system"<|sep|>Be brief.<|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>Weather in Paris?<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="get_weather" index="1"<|sep|><|open|>argument key="city" type="string"<|sep|>Paris<|close|>argument<|sep|><|open|>argument key="days" type="number"<|sep|>2<|close|>argument<|sep|><|open|>argument key="opts" type="object"<|sep|>{"u": "C"}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="get_weather" index="1"<|sep|>Sunny<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>response<|sep|>Sunny.<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>Thanks<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>response<|sep|>"#;
