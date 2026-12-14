//! Kimi-K3 replies (`encoding_k3.py`'s XTML): after the thinking channel the reasoning parser
//! takes out (`<|open|>think<|sep|>` ... `<|close|>think<|sep|>`),
//!
//! ```text
//! <|open|>response<|sep|>ANSWER<|close|>response<|sep|>
//! <|open|>tools<|sep|><|open|>call tool="NAME" index="1"<|sep|>
//! <|open|>argument key="KEY" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>...
//! <|close|>call<|sep|>...<|close|>tools<|sep|>
//! <|close|>message<|sep|>
//! ```
//!
//! (no newlines between the pieces; `<|open|>`, `<|close|>` and `<|sep|>` are control tokens
//! the detokenizer prints for this parser). The response's text streams, the framing is
//! dropped, each call becomes a tool call when it closes. An argument's `type` says how its
//! value was written: `string` as is, anything else as JSON. Attribute values have `&` and `"`
//! escaped (`&amp;`, `&quot;`).

use serde_json::{Map, Value};

use super::{Tool, ToolCall, call_id};
use crate::engine::TokenEvent;
use crate::engine::reasoning::longest_suffix_prefix;

pub const OPEN: &str = "<|open|>";
pub const CLOSE: &str = "<|close|>";
pub const SEP: &str = "<|sep|>";
/// The end of every message (a stop token: never reaches the parser).
pub const END_OF_MSG: &str = "<|end_of_msg|>";
pub const THINK_OPEN: &str = "<|open|>think<|sep|>";
pub const THINK_CLOSE: &str = "<|close|>think<|sep|>";
const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";
const ARG_CLOSE: &str = "<|close|>argument<|sep|>";
const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";

/// The control tokens the detokenizer prints for the parsers.
pub const MARKUP: [&str; 3] = [OPEN, CLOSE, SEP];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// The response (or a reply without framing): streamed as text.
    Text,
    /// In the tools block: each call held until it closes.
    Tools,
    /// After the message's close: nothing more is the reply.
    Done,
}

pub struct KimiParser {
    tools: Vec<Tool>,
    call_undeclared: bool,
    state: State,
    held: String,
    had_calls: bool,
}

impl KimiParser {
    pub fn new(tools: &[Tool], call_undeclared: bool) -> Self {
        Self {
            tools: tools.to_vec(),
            call_undeclared,
            state: State::Text,
            held: String::new(),
            had_calls: false,
        }
    }

    /// The first of `tags` in the held text: its offset and the tag.
    fn first(&self, tags: &[&'static str]) -> Option<(usize, &'static str)> {
        tags.iter()
            .filter_map(|t| self.held.find(t).map(|at| (at, *t)))
            .min_by_key(|&(at, _)| at)
    }

    /// The held text that cannot start any of `tags`, taken out.
    fn release(&mut self, tags: &[&str]) -> String {
        let keep = tags
            .iter()
            .map(|t| longest_suffix_prefix(&self.held, t))
            .max()
            .unwrap_or(0);
        self.held.drain(..self.held.len() - keep).collect()
    }

    fn text(events: &mut Vec<TokenEvent>, text: String) {
        if !text.is_empty() {
            events.push(TokenEvent::Text(text));
        }
    }

    /// A call (`<|open|>call tool=... <|sep|>` through its arguments, without its close) as
    /// an event: a tool call of a known tool (or any, with `call_undeclared`), else its text.
    fn call(&mut self, body: &str) -> TokenEvent {
        match parse_call(body, &self.tools, self.call_undeclared) {
            Some((name, arguments)) => {
                self.had_calls = true;
                TokenEvent::ToolCall(ToolCall {
                    id: call_id(),
                    name,
                    arguments,
                })
            }
            None => TokenEvent::Text(format!("{body}{CALL_CLOSE}")),
        }
    }
}

/// `&amp;` / `&quot;` back to `&` / `"`.
fn unescape(v: &str) -> String {
    v.replace("&quot;", "\"").replace("&amp;", "&")
}

/// The `key="value"` attributes of a tag's header (`call tool="x" index="1"`), after its name.
fn attrs(header: &str, name: &str) -> Option<Vec<(String, String)>> {
    let mut rest = header.strip_prefix(name)?;
    let mut out = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return Some(out);
        }
        let eq = rest.find("=\"")?;
        let key = rest[..eq].trim().to_string();
        let after = &rest[eq + 2..];
        let end = after.find('"')?;
        out.push((key, unescape(&after[..end])));
        rest = &after[end + 1..];
    }
}

fn attr<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// One call's body into `(name, arguments json)`.
fn parse_call(body: &str, tools: &[Tool], call_undeclared: bool) -> Option<(String, String)> {
    let body = body.trim();
    let header = body.strip_prefix(OPEN)?;
    let sep = header.find(SEP)?;
    let call = attrs(&header[..sep], "call")?;
    let name = attr(&call, "tool")?.to_string();
    if name.is_empty() || (!call_undeclared && !tools.iter().any(|t| t.name == name)) {
        return None;
    }
    let mut rest = &header[sep + SEP.len()..];
    let mut args = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let head = rest.strip_prefix(OPEN)?;
        let sep = head.find(SEP)?;
        let arg = attrs(&head[..sep], "argument")?;
        let key = attr(&arg, "key")?.to_string();
        let after = &head[sep + SEP.len()..];
        let close = after.find(ARG_CLOSE)?;
        let raw = &after[..close];
        let value = match attr(&arg, "type") {
            Some("string") | None => Value::String(raw.to_string()),
            Some(_) => {
                serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
            }
        };
        args.insert(key, value);
        rest = &after[close + ARG_CLOSE.len()..];
    }
    Some((name, serde_json::to_string(&Value::Object(args)).ok()?))
}

impl super::ToolParser for KimiParser {
    fn push(&mut self, piece: &str) -> Vec<TokenEvent> {
        self.held.push_str(piece);
        let mut events = Vec::new();
        loop {
            match self.state {
                State::Text => {
                    const TAGS: [&str; 4] =
                        [RESPONSE_OPEN, RESPONSE_CLOSE, TOOLS_OPEN, MESSAGE_CLOSE];
                    let Some((at, tag)) = self.first(&TAGS) else {
                        let out = self.release(&TAGS);
                        Self::text(&mut events, out);
                        return events;
                    };
                    let before: String = self.held.drain(..at).collect();
                    Self::text(&mut events, before);
                    self.held.drain(..tag.len());
                    match tag {
                        TOOLS_OPEN => self.state = State::Tools,
                        MESSAGE_CLOSE => self.state = State::Done,
                        _ => {}
                    }
                }
                State::Tools => {
                    let Some((at, tag)) = self.first(&[CALL_CLOSE, TOOLS_CLOSE]) else {
                        return events;
                    };
                    let body: String = self.held.drain(..at).collect();
                    self.held.drain(..tag.len());
                    if tag == CALL_CLOSE {
                        let ev = self.call(&body);
                        events.push(ev);
                    } else {
                        // Text after the last call (none from the template) is kept.
                        Self::text(&mut events, body.trim().to_string());
                        self.state = State::Text;
                    }
                }
                State::Done => {
                    self.held.clear();
                    return events;
                }
            }
        }
    }

    fn finish(&mut self) -> Vec<TokenEvent> {
        let rest = std::mem::take(&mut self.held);
        let mut events = Vec::new();
        match self.state {
            // An unfinished call is text, as in the other formats.
            State::Text | State::Tools => Self::text(&mut events, rest),
            State::Done => {}
        }
        self.state = State::Text;
        events
    }

    fn had_calls(&self) -> bool {
        self.had_calls
    }
}

#[cfg(test)]
mod tests;
