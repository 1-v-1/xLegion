use super::super::chat_format::ChatFormat;
use super::*;
use crate::engine::tool_parser::{inkling, muse};
use crate::gguf::{GgufFile, GgufWriter, Value};
use crate::tokenizer::Tokenizer;

fn shipped(file: &str) -> Tokenizer {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

/// A byte-level vocabulary of `special` control tokens, then `plain` ones.
fn tokenizer(special: &[&str], plain: &[&str], pre: &str) -> Tokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.gguf");
    let tokens: Vec<&str> = special.iter().chain(plain).copied().collect();
    let types = (0..tokens.len())
        .map(|i| Value::I32(if i < special.len() { 3 } else { 1 }))
        .collect();
    let mut writer = GgufWriter::new();
    for (key, value) in [
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String(pre.into())),
        (
            "tokenizer.ggml.tokens",
            Value::Array(tokens.iter().map(|t| Value::String((*t).into())).collect()),
        ),
        ("tokenizer.ggml.token_type", Value::Array(types)),
        ("tokenizer.ggml.merges", Value::Array(vec![])),
    ] {
        writer.set(key, &value).unwrap();
    }
    writer.write(&path).unwrap();
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

/// A Qwen3.5 vocabulary's control tokens (Fara1.5's): `<think>`/`</think>`, and both
/// `<|im_end|>` and `<|endoftext|>`.
fn qwen() -> Tokenizer {
    tokenizer(
        &[
            "<|endoftext|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ],
        &["Ċ", "a", "answer"],
        "qwen2",
    )
}

fn id(tok: &Tokenizer, t: &str) -> u32 {
    tok.token_id(t).unwrap_or_else(|| panic!("no token {t:?}"))
}

/// The `--stop-on-reasoning-close` markers of `tok`'s format.
fn marks(tok: &Tokenizer) -> (u32, u32) {
    (ChatFormat::detect(tok).with_reasoning_stop(true))
        .reasoning_stop()
        .unwrap()
}

/// The tokens of `reply` a sequence keeps before it ends, and whether it ended.
fn run(stop: &mut ReasoningStop, reply: &[u32]) -> (Vec<u32>, bool) {
    let mut kept = Vec::new();
    for &t in reply {
        if stop.ends(t) {
            return (kept, true);
        }
        stop.accept(t);
        kept.push(t);
    }
    (kept, false)
}

#[test]
fn off_by_default_and_on_for_think_tags() {
    let tok = qwen();
    let format = ChatFormat::detect(&tok);
    assert_eq!(format.reasoning_stop(), None);
    assert_eq!(
        format.clone().with_reasoning_stop(false).reasoning_stop(),
        None
    );
    assert_eq!(
        format.with_reasoning_stop(true).reasoning_stop(),
        Some((id(&tok, "<think>"), id(&tok, "</think>")))
    );
}

#[test]
fn endoftext_already_ends_a_qwen_reply() {
    // Fara1.5 ends a reply with `</think><|endoftext|>`: the second one is a stop token anyway.
    let tok = qwen();
    let stops = ChatFormat::detect(&tok).stop_tokens(&tok);
    assert!(stops.contains(&id(&tok, "<|endoftext|>")));
    assert!(stops.contains(&id(&tok, "<|im_end|>")));
    assert!(!stops.contains(&id(&tok, "</think>")));
}

#[test]
fn thinking_on_ends_on_the_second_close() {
    let tok = qwen();
    let close = id(&tok, "</think>");
    let hello = vec![id(&tok, "answer"), id(&tok, "Ċ")];
    let mut reply = hello.clone();
    reply.push(close);
    reply.extend(&hello);
    reply.push(close);
    reply.extend(&hello);
    // The prompt opened `<think>\n`.
    let mut stop = ReasoningStop::new(marks(&tok), true);
    let (kept, ended) = run(&mut stop, &reply);
    assert!(ended);
    let mut want = hello.clone();
    want.push(close);
    want.extend(&hello);
    assert_eq!(kept, want);
}

#[test]
fn thinking_off_ends_on_any_close() {
    let tok = qwen();
    let close = id(&tok, "</think>");
    let hello = vec![id(&tok, "answer"), id(&tok, "Ċ")];
    let mut reply = hello.clone();
    reply.push(close);
    reply.extend(&hello);
    // The template closed an empty think block.
    let mut stop = ReasoningStop::new(marks(&tok), false);
    assert_eq!(run(&mut stop, &reply), (hello, true));
}

#[test]
fn reasoning_the_model_opens_closes_without_ending() {
    let tok = qwen();
    let (open, close) = marks(&tok);
    let a = id(&tok, "a");
    // Thinking in content, twice (interleaved thinking after a tool call), then a stray close.
    let natural = vec![open, a, close, a, open, a, close, a];
    let mut reply = natural.clone();
    reply.extend([close, a]);
    let mut stop = ReasoningStop::new((open, close), false);
    assert_eq!(run(&mut stop, &reply), (natural.clone(), true));
    // A reply with no stray close keeps every token.
    let mut stop = ReasoningStop::new((open, close), false);
    assert_eq!(run(&mut stop, &natural), (natural.clone(), false));
}

#[test]
fn gemma4_follows_its_channel() {
    let tok = shipped("ggml-vocab-gemma-4.gguf");
    let marks = marks(&tok);
    assert_eq!(marks, (id(&tok, "<|channel>"), id(&tok, "<channel|>")));
    let (open, close) = marks;
    let thought = tok.encode_with("thought", false, false);
    let a = tok.encode_with("a", false, false);
    let mut reply = vec![open];
    reply.extend(&thought);
    reply.extend(&a);
    reply.push(close);
    reply.extend(&a);
    let natural = reply.clone();
    reply.push(close);
    let mut stop = ReasoningStop::new(marks, false);
    assert_eq!(run(&mut stop, &reply), (natural, true));
}

#[test]
fn message_formats_have_no_stray_close() {
    // Their close ends every message, not only the reasoning.
    let ink = tokenizer(&inkling::MARKUP, &["a"], "inkling2");
    assert_eq!(
        (ChatFormat::detect(&ink).with_reasoning_stop(true)).reasoning_stop(),
        None
    );
    let m = tokenizer(&muse::MARKUP, &["a"], "llama4");
    assert_eq!(
        (ChatFormat::detect(&m).with_reasoning_stop(true)).reasoning_stop(),
        None
    );
    // No reasoning markers: nothing to follow.
    let plain = tokenizer(&["<|im_end|>"], &["a"], "qwen2");
    assert_eq!(
        (ChatFormat::detect(&plain).with_reasoning_stop(true)).reasoning_stop(),
        None
    );
}
