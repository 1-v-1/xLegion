//! `--stop-on-reasoning-close`: a reply ends when the model writes its chat format's end of
//! reasoning (`</think>`, Gemma 4's `<channel|>`) where no reasoning is open: after its reasoning
//! has closed, or in content with thinking off.
//!
//! Some checkpoints end a reply with `</think>` before their end-of-turn token (Fara1.5's
//! `...</think><|endoftext|>`). Greedy picks the end token after it, but sampling often skips
//! it, and the reply runs on as a string of answers that each end in `</think>`, up to
//! `max_tokens`. The stray close then ends the reply as an end-of-turn token would: finish
//! reason `stop`, the token not in the text.
//!
//! It follows the tokens a sequence keeps, as the thinking budget does ([`super::think_budget`]):
//! an opener (`<think>`, `<|channel>`) opens the reasoning, a close closes it, and a close with
//! none open is the end. Formats whose close also ends other messages (Inkling-2's and Muse
//! Glimmer's end of a message) have no stray close, so the flag does nothing for them.

/// One sequence's reasoning, open or not, as its kept tokens say.
#[derive(Clone, Debug)]
pub(super) struct ReasoningStop {
    open: u32,
    close: u32,
    inside: bool,
}

impl ReasoningStop {
    /// The reasoning between `open` and `close`; `inside`: the prompt opened it
    /// (`Job::reasoning`).
    pub(super) fn new((open, close): (u32, u32), inside: bool) -> Self {
        Self {
            open,
            close,
            inside,
        }
    }

    /// Whether `token` ends the reply: a close with no reasoning open.
    pub(super) fn ends(&self, token: u32) -> bool {
        token == self.close && !self.inside
    }

    /// The sequence kept `token`.
    pub(super) fn accept(&mut self, token: u32) {
        if token == self.open {
            self.inside = true;
        } else if token == self.close {
            self.inside = false;
        }
    }
}

#[cfg(test)]
mod tests;
