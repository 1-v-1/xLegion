//! Streaming `<think>...</think>` splitter: turns model text into [`TokenEvent::Reasoning`] and
//! [`TokenEvent::Text`] events.
//!
//! Like [`super::stop::StopMatcher`], text that could still be the start of the tag we are
//! waiting for is held back until it either completes the tag (and is dropped) or can no longer
//! match (and is released).
//!
//! Tool calls left in the reasoning ([`ReasoningParser::with_calls`], #1267): some models
//! (Fara1.5-4B, a Qwen3.5 fine-tune) write their `<tool_call>` blocks inside the think block and
//! end the reply without closing it. When the request declares tools, complete call blocks in the
//! open reasoning are held back; if the reply ends right after them (only whitespace between
//! and after), the reasoning ends where the first block starts and the blocks go out as text,
//! for the tool parser. Anything else after a block (more reasoning, `</think>`, a cut-off
//! block) releases it as reasoning, as before, so a reply that closes its reasoning is split
//! as it always was. llama.cpp's Qwen3-Coder parser and vLLM's qwen3 parser end the reasoning
//! at a `<tool_call>` too (MIT / Apache-2.0); this keeps the narrower case of a reply that
//! never closes it.

use super::TokenEvent;

#[derive(Debug, Clone)]
pub struct ReasoningParser {
    start_tag: String,
    end_tag: String,
    inside: bool,
    strip_newline: bool,
    /// A tag was just consumed: drop one `\n` if it comes next.
    strip_pending: bool,
    held: String,
    /// The open and close tags of a tool call that ends the reasoning when the reply ends
    /// after it ([`Self::with_calls`]); `None`: calls in the reasoning stay reasoning.
    calls: Option<(String, String)>,
}

/// What the held text, starting with a call's open tag, is ([`ReasoningParser::call_run`]).
#[derive(Debug, PartialEq)]
enum Run {
    /// Calls that may still end the reasoning: held. `complete`: every block is closed and only
    /// whitespace follows them.
    Hold { complete: bool },
    /// Not calls that end the reasoning: the first `n` bytes are reasoning.
    Reasoning(usize),
}

impl ReasoningParser {
    /// `starts_inside`: the prompt already opened the reasoning block (Qwen3 thinking
    /// templates), so generation starts in reasoning and only the end tag appears.
    pub fn new(
        start_tag: impl Into<String>,
        end_tag: impl Into<String>,
        starts_inside: bool,
    ) -> Self {
        Self {
            start_tag: start_tag.into(),
            end_tag: end_tag.into(),
            inside: starts_inside,
            strip_newline: true,
            strip_pending: false,
            held: String::new(),
            calls: None,
        }
    }

    /// Complete `open`...`close` blocks at the end of a reply whose reasoning never closed end
    /// the reasoning: they go out as text, for the tool parser (see the module docs).
    pub fn with_calls(mut self, open: impl Into<String>, close: impl Into<String>) -> Self {
        self.calls = Some((open.into(), close.into()));
        self
    }

    /// Whether a single newline right after a tag is dropped (default `true`).
    pub fn with_strip_newline(mut self, strip: bool) -> Self {
        self.strip_newline = strip;
        self
    }

    /// Whether the text pushed so far ends inside the reasoning block (its closing tag not seen).
    pub fn inside(&self) -> bool {
        self.inside
    }

    pub fn push(&mut self, piece: &str) -> Vec<TokenEvent> {
        self.held.push_str(piece);
        let mut events = Vec::new();
        loop {
            if self.strip_pending && !self.held.is_empty() {
                self.strip_pending = false;
                if self.held.starts_with('\n') {
                    self.held.drain(..1);
                }
            }
            // A call in the open reasoning, before any close: the reasoning before it goes
            // out, the call is held while it may still end the reply ([`Self::call_run`]).
            if let Some(at) = self.call_start() {
                let before: String = self.held.drain(..at).collect();
                self.emit(&mut events, before);
                match self.call_run() {
                    Run::Hold { .. } => return events,
                    Run::Reasoning(n) => {
                        let text: String = self.held.drain(..n).collect();
                        self.emit(&mut events, text);
                        continue;
                    }
                }
            }
            let tag = if self.inside {
                &self.end_tag
            } else {
                &self.start_tag
            };
            // An empty tag can never match; treat the text as plain.
            if !tag.is_empty()
                && let Some(at) = self.held.find(tag.as_str())
            {
                let end = at + tag.len();
                let before: String = self.held[..at].to_string();
                self.held.drain(..end);
                self.emit(&mut events, before);
                self.inside = !self.inside;
                self.strip_pending = self.strip_newline;
                continue;
            }
            let keep = if tag.is_empty() || self.strip_pending {
                0
            } else {
                let call = match &self.calls {
                    Some((open, _)) if self.inside => longest_suffix_prefix(&self.held, open),
                    _ => 0,
                };
                longest_suffix_prefix(&self.held, tag).max(call)
            };
            let cut = self.held.len() - keep;
            let out: String = self.held.drain(..cut).collect();
            self.emit(&mut events, out);
            return events;
        }
    }

    /// Where a call's open tag starts in the held text, when the reasoning is open, calls end
    /// it ([`Self::with_calls`]) and no close comes before the tag.
    fn call_start(&self) -> Option<usize> {
        let (open, _) = self.calls.as_ref().filter(|_| self.inside)?;
        let at = self.held.find(open.as_str())?;
        let close = self.held.find(self.end_tag.as_str());
        close.is_none_or(|c| at < c).then_some(at)
    }

    /// What the held text, which starts with a call's open tag, is: calls that may still end
    /// the reasoning (closed blocks with only whitespace between them, then nothing, more
    /// whitespace or the start of another open tag), or reasoning up to where that stops
    /// (the reasoning's close inside a block, or other text after one).
    fn call_run(&self) -> Run {
        let Some((open, close)) = &self.calls else {
            return Run::Reasoning(self.held.len());
        };
        let text = self.held.as_str();
        let mut at = 0;
        loop {
            let body = at + open.len();
            let end = text[body..].find(self.end_tag.as_str()).map(|e| body + e);
            match text[body..].find(close.as_str()).map(|k| body + k) {
                Some(k) if end.is_none_or(|e| k < e) => at = k + close.len(),
                _ => {
                    return match end {
                        Some(e) => Run::Reasoning(e),
                        None => Run::Hold { complete: false },
                    };
                }
            }
            let rest = text[at..].trim_start();
            if rest.is_empty() {
                return Run::Hold { complete: true };
            }
            if rest.starts_with(open.as_str()) {
                at = text.len() - rest.len();
            } else if open.starts_with(rest) {
                return Run::Hold { complete: false };
            } else {
                return Run::Reasoning(at);
            }
        }
    }

    /// End of generation: release whatever was held back. Unterminated reasoning stays
    /// `Reasoning`, except complete calls that end it ([`Self::with_calls`]): they are `Text`.
    pub fn finish(&mut self) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        if self.call_start() == Some(0) && self.call_run() == (Run::Hold { complete: true }) {
            self.inside = false;
        }
        let rest = std::mem::take(&mut self.held);
        self.emit(&mut events, rest);
        self.strip_pending = false;
        events
    }

    fn emit(&self, events: &mut Vec<TokenEvent>, text: String) {
        if text.is_empty() {
            return;
        }
        events.push(if self.inside {
            TokenEvent::Reasoning(text)
        } else {
            TokenEvent::Text(text)
        });
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`, on char boundaries.
pub(super) fn longest_suffix_prefix(text: &str, tag: &str) -> usize {
    let max = text.len().min(tag.len().saturating_sub(1));
    (1..=max)
        .rev()
        .find(|&n| {
            let start = text.len() - n;
            text.is_char_boundary(start) && tag.is_char_boundary(n) && text[start..] == tag[..n]
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests;
