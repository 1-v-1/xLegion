//! `prompt_logprobs` / `prompt_logprobs_last` on `/v1/completions` (#1392). Async tests: the mock
//! engine starts its loop on the Tokio runtime.

use std::sync::Arc;

use serde_json::{Value, json};

use super::*;
use crate::engine::mock::{MockConfig, MockEngine};

fn convert(extra: Value) -> Result<SamplingParams, ApiError> {
    let state = AppState::new(Arc::new(MockEngine::new(MockConfig::default())));
    let mut body = json!({"model": "mock", "prompt": "hi"});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let req: openai::CompletionRequest = serde_json::from_value(body).unwrap();
    completion_request(&state, &req).map(|r| r.sampling)
}

fn param(r: Result<SamplingParams, ApiError>) -> Option<String> {
    r.err().and_then(|e| e.param)
}

#[tokio::test]
async fn off_unless_asked() {
    assert_eq!(convert(json!({})).unwrap().prompt_logprobs, None);
}

#[tokio::test]
async fn takes_top_and_last() {
    let s = convert(json!({"prompt_logprobs": 64, "prompt_logprobs_last": 256})).unwrap();
    assert_eq!(
        s.prompt_logprobs,
        Some(PromptLogprobs { last: 256, top: 64 })
    );
    let s = convert(json!({"prompt_logprobs": 0})).unwrap();
    assert_eq!(
        s.prompt_logprobs,
        Some(PromptLogprobs {
            last: MAX_PROMPT_LOGPROBS_LAST,
            top: 0
        })
    );
    // The other sampling fields are the request's as before.
    let s = convert(json!({"prompt_logprobs": 1, "temperature": 0.0, "logprobs": 2})).unwrap();
    assert_eq!((s.temperature, s.logprobs), (0.0, Some(2)));
}

#[tokio::test]
async fn rejects_out_of_range_and_streaming() {
    let top = MAX_PROMPT_LOGPROBS_TOP + 1;
    assert_eq!(
        param(convert(json!({"prompt_logprobs": top}))).as_deref(),
        Some("prompt_logprobs")
    );
    for last in [0, MAX_PROMPT_LOGPROBS_LAST + 1] {
        assert_eq!(
            param(convert(
                json!({"prompt_logprobs": 1, "prompt_logprobs_last": last})
            ))
            .as_deref(),
            Some("prompt_logprobs_last")
        );
    }
    assert_eq!(
        param(convert(json!({"prompt_logprobs_last": 8}))).as_deref(),
        Some("prompt_logprobs_last")
    );
    assert_eq!(
        param(convert(json!({"prompt_logprobs": 1, "stream": true}))).as_deref(),
        Some("prompt_logprobs")
    );
}
