use super::*;
use crate::engine::reasoning::ReasoningParser;
use crate::engine::tool_parser::ToolParser;
use serde_json::json;

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "get_weather".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        strict: false,
    }]
}

/// The reply through the reasoning parser (`inside`: the prompt opened the thinking channel)
/// and this one, one piece at a time: the thinking, the text and the calls.
fn run(pieces: &[&str], tools: &[Tool], inside: bool) -> (String, String, Vec<(String, Value)>) {
    let mut reasoning = ReasoningParser::new(THINK_OPEN, THINK_CLOSE, inside);
    let mut parser = KimiParser::new(tools, false);
    let mut events = Vec::new();
    for p in pieces {
        for ev in reasoning.push(p) {
            match ev {
                TokenEvent::Text(t) => events.extend(parser.push(&t)),
                other => events.push(other),
            }
        }
    }
    for ev in reasoning.finish() {
        match ev {
            TokenEvent::Text(t) => events.extend(parser.push(&t)),
            other => events.push(other),
        }
    }
    events.extend(parser.finish());
    let (mut thought, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    for ev in events {
        match ev {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => text.push_str(&t),
            TokenEvent::ToolCall(c) => {
                calls.push((c.name, serde_json::from_str(&c.arguments).unwrap()))
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    (thought, text, calls)
}

/// Token-sized pieces: the control tokens alone, the text a few bytes at a time.
fn pieces(reply: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = reply;
    while !rest.is_empty() {
        if let Some(t) = MARKUP.iter().find(|t| rest.starts_with(*t)) {
            out.push(t.to_string());
            rest = &rest[t.len()..];
            continue;
        }
        let mut n = rest.len().min(3);
        while !rest.is_char_boundary(n) {
            n += 1;
        }
        let cut = MARKUP
            .iter()
            .filter_map(|t| rest[..n].find(t))
            .min()
            .unwrap_or(n);
        let n = if cut == 0 { n } else { cut };
        out.push(rest[..n].to_string());
        rest = &rest[n..];
    }
    out
}

fn split(reply: &str, tools: &[Tool], inside: bool) -> (String, String, Vec<(String, Value)>) {
    let p = pieces(reply);
    let refs: Vec<&str> = p.iter().map(String::as_str).collect();
    run(&refs, tools, inside)
}

#[test]
fn thinking_then_response() {
    let reply = "Let me think.<|close|>think<|sep|><|open|>response<|sep|>Hello, world!\
                 <|close|>response<|sep|><|close|>message<|sep|>";
    let (thought, text, calls) = split(reply, &tools(), true);
    assert_eq!(thought, "Let me think.");
    assert_eq!(text, "Hello, world!");
    assert!(calls.is_empty());
}

#[test]
fn response_with_thinking_off() {
    let reply = "Hi there<|close|>response<|sep|><|close|>message<|sep|>";
    let (thought, text, calls) = split(reply, &tools(), false);
    assert_eq!(thought, "");
    assert_eq!(text, "Hi there");
    assert!(calls.is_empty());
}

#[test]
fn tool_calls_with_typed_arguments() {
    let mut tools = tools();
    tools.push(Tool {
        name: "plan".into(),
        description: None,
        parameters: json!({"type": "object"}),
        strict: false,
    });
    let reply = "ok<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>\
        <|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>\
        <|open|>argument key=\"city\" type=\"string\"<|sep|>Paris \"&amp;\" 12<|close|>argument<|sep|>\
        <|close|>call<|sep|><|open|>call tool=\"plan\" index=\"2\"<|sep|>\
        <|open|>argument key=\"days\" type=\"number\"<|sep|>2<|close|>argument<|sep|>\
        <|open|>argument key=\"a&quot;b\" type=\"object\"<|sep|>{\"u\": [1, true]}<|close|>argument<|sep|>\
        <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>";
    let (thought, text, calls) = split(reply, &tools, true);
    assert_eq!(thought, "ok");
    assert_eq!(text, "");
    assert_eq!(
        calls,
        [
            (
                "get_weather".to_string(),
                json!({"city": "Paris \"&amp;\" 12"})
            ),
            (
                "plan".to_string(),
                json!({"days": 2, "a\"b": {"u": [1, true]}})
            ),
        ]
    );
}

#[test]
fn undeclared_call_stays_text() {
    let reply = "<|open|>tools<|sep|><|open|>call tool=\"nope\" index=\"1\"<|sep|>\
        <|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>";
    let (_, text, calls) = split(reply, &tools(), false);
    assert!(calls.is_empty());
    assert_eq!(
        text,
        "<|open|>call tool=\"nope\" index=\"1\"<|sep|><|close|>call<|sep|>"
    );
}
