//! `--deterministic` admission (#836): requests are admitted in waves, in a fixed order.
//!
//! Requests decoded together share steps, and a step's size and rows move the sums (#49), so
//! concurrent output follows which step each request joined, i.e. arrival timing. Under
//! `--deterministic` the engine therefore starts a wave only when it is idle: it waits until
//! no request has arrived for the gather window, orders what it holds by content (prompt,
//! then limits and effective generation fields; arrival order among equal ones), and admits
//! those. Requests that arrive while a wave runs are held until the engine is idle again.
//! Repeatability requires the same wave membership and configuration.

use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use super::ReplyStart;
use crate::engine::queue::ShareKey;
use crate::engine::{GenerateRequest, Prompt, ResponseFormat, SamplingParams};

/// The fields missing from the original prompt-and-limits key. Built only for deterministic
/// waves, after template rendering resolves the effective inputs. The prompt (with its
/// images' hashes) is [`WaveKey::prompt`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RequestKey {
    sampling: SamplingKey,
    stop: Vec<String>,
    format: Option<(u8, Vec<u8>)>,
    reasoning: Option<bool>,
    trim_content: bool,
    budget: Option<u32>,
    tools: Vec<(String, Option<String>, Vec<u8>, bool)>,
    priority: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SamplingKey {
    seed: Option<u64>,
    temperature: u32,
    top_p: u32,
    top_k: u32,
    min_p: u32,
    presence_penalty: u32,
    frequency_penalty: u32,
    repetition_penalty: u32,
    logprobs: Option<u32>,
    prompt_logprobs: Option<crate::engine::PromptLogprobs>,
}

/// Float bits in total order, including signed zeros and distinct NaN payloads.
fn float_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

impl RequestKey {
    pub(super) fn new(req: &GenerateRequest, start: ReplyStart, budget: Option<u32>) -> Self {
        // Exhaustive: new request or sampling fields must be considered here too. The
        // template's effects are in the prompt (WaveKey's), start and budget, the model is
        // fixed by this worker, and cancellation is external state. Limits precede this key in WaveKey; fair-share
        // membership is compared by order, without comparing randomized identity hashes.
        let GenerateRequest {
            model: _,
            prompt: input,
            sampling,
            max_tokens: _,
            stop,
            ignore_eos: _,
            min_tokens: _,
            thinking: _,
            response_format,
            template_kwargs: _,
            cancel: _,
            scheduling,
        } = req;
        let SamplingParams {
            seed,
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            logprobs,
            prompt_logprobs,
        } = *sampling;
        // Preserve JSON object order: the grammar emits schema properties in that order.
        let json = |v: &serde_json::Value| serde_json::to_vec(v).expect("JSON value");
        let tools = match input {
            Prompt::Chat { tools, .. } => tools
                .iter()
                .map(|t| {
                    (
                        t.name.clone(),
                        t.description.clone(),
                        json(&t.parameters),
                        t.strict,
                    )
                })
                .collect(),
            Prompt::Text(_) => Vec::new(),
        };
        Self {
            sampling: SamplingKey {
                seed,
                temperature: float_key(temperature),
                top_p: float_key(top_p),
                top_k,
                min_p: float_key(min_p),
                presence_penalty: float_key(presence_penalty),
                frequency_penalty: float_key(frequency_penalty),
                repetition_penalty: float_key(repetition_penalty),
                logprobs,
                prompt_logprobs,
            },
            stop: stop.clone(),
            format: response_format.as_ref().map(|f| match f {
                ResponseFormat::JsonObject => (0, Vec::new()),
                ResponseFormat::JsonSchema(schema) => (1, json(schema)),
            }),
            reasoning: start.reasoning,
            trim_content: start.trim_content,
            budget,
            tools,
            priority: scheduling.priority,
        }
    }
}

/// The gather window's cap, in windows: a client that keeps sending at shorter gaps than the
/// window still starts after this many.
pub(super) const MAX_WINDOWS: u32 = 20;

/// Receives from `rx` into `held` until nothing arrived for `quiet` (or `quiet` times
/// [`MAX_WINDOWS`] passed). False once the sender is gone.
pub(super) fn gather<T>(rx: &Receiver<T>, quiet: Duration, held: &mut Vec<T>) -> bool {
    let end = Instant::now() + quiet * MAX_WINDOWS;
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        match rx.recv_timeout(quiet.min(left)) {
            Ok(item) => held.push(item),
            Err(RecvTimeoutError::Timeout) => return true,
            Err(RecvTimeoutError::Disconnected) => return false,
        }
    }
}

/// Takes what is in `rx` now into `held`, without waiting: how many, and false once the
/// sender is gone.
pub(super) fn drain<T>(rx: &Receiver<T>, held: &mut Vec<T>) -> (usize, bool) {
    let mut n = 0;
    loop {
        match rx.try_recv() {
            Ok(item) => {
                held.push(item);
                n += 1;
            }
            Err(TryRecvError::Empty) => return (n, true),
            Err(TryRecvError::Disconnected) => return (n, false),
        }
    }
}

/// The original prompt/limits order stays first; only old ties use the additional fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WaveKey<'a> {
    pub prompt: &'a [u32],
    pub max_tokens: u32,
    pub min_tokens: u32,
    pub ignore_eos: bool,
    pub request: Option<&'a RequestKey>,
}

/// Sorts a wave by `key`, stably (equal keys keep their arrival order).
pub(super) fn order<T>(
    held: &mut [T],
    key: impl Fn(&T) -> WaveKey<'_>,
    share: impl Fn(&T) -> Option<ShareKey>,
) {
    // A fair-share identity is salted per process. Describe each group by its members'
    // sorted content ranks instead, so those hashes never decide the order. Groups with
    // identical contents remain indistinguishable, like identical duplicate requests.
    let mut keys: Vec<_> = held.iter().map(&key).collect();
    keys.sort();
    keys.dedup();
    let mut groups = std::collections::HashMap::<_, Vec<usize>>::new();
    for item in held.iter() {
        groups
            .entry(share(item))
            .or_default()
            .push(keys.binary_search(&key(item)).expect("wave member"));
    }
    for members in groups.values_mut() {
        members.sort_unstable();
    }
    drop(keys);
    held.sort_by(|a, b| {
        key(a).cmp(&key(b)).then_with(|| {
            let (a, b) = (share(a), share(b));
            (a.is_some(), &groups[&a]).cmp(&(b.is_some(), &groups[&b]))
        })
    });
}

#[cfg(test)]
mod tests;
