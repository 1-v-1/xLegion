use super::*;
use crate::chat_template::ChatTemplate;
use crate::engine::lm::LmEngine;
use crate::engine::{GenerateRequest, ModelInfo, Prompt, SamplingParams};
use crate::gguf::GgufFile;
use std::sync::{Arc, Mutex};

#[test]
fn deterministic_wave_key_is_opt_in_and_survives_queueing() {
    let mut e = engine(Some("qwen35"));
    let req = request();
    assert!(e.prepare(req.clone()).unwrap().wave_key.is_none());
    e.deterministic_waves = true;
    let prepared = e.prepare(req.clone()).unwrap();
    let expected = prepared.wave_key.clone();
    assert!(expected.is_some());
    let mut other = req;
    other.sampling.seed = Some(42);
    assert_ne!(expected, e.prepare(other).unwrap().wave_key);
    let (tx, rx) = std::sync::mpsc::channel();
    e.submit = Some(tx);
    let _stream = e.submit_prepared(prepared).ok().unwrap();
    assert_eq!(rx.recv().unwrap().wave_key, expected);
}

#[test]
fn json_overrides_thinking_and_template_kwargs() {
    let engine = engine(None);
    let mut req = request();
    assert_eq!(
        engine.render(&req).unwrap(),
        ("<think></think>".into(), None)
    );
    req.response_format = None;
    assert_eq!(engine.render(&req).unwrap().0, "<think>");
}

/// A Qwen model's reply right after the think block its template closed (thinking off, or a
/// JSON reply) starts with its content's leading whitespace trimmed; with thinking on, a raw
/// completion or another architecture, the content is as the model writes it.
#[test]
fn thinking_off_trims_the_qwen_reply_content() {
    let think = think_vocab();
    let qwen = engine_over(Some("qwen35"), think.clone());
    let mut req = request();
    // JSON: thinking off.
    assert!(qwen.prompt(&req).unwrap().1.trim_content);
    req.response_format = None;
    req.template_kwargs = Default::default();
    req.thinking = Some(false);
    let (_, start, _) = qwen.prompt(&req).unwrap();
    assert!(start.trim_content);
    assert_eq!(start.reasoning, Some(false));
    req.thinking = Some(true);
    let (_, start, _) = qwen.prompt(&req).unwrap();
    assert!(!start.trim_content);
    assert_eq!(start.reasoning, Some(true));
    req.thinking = Some(false);
    req.prompt = Prompt::Text("<think></think>".into());
    assert!(!qwen.prompt(&req).unwrap().1.trim_content);
    req.prompt = request().prompt;
    for arch in [None, Some("nemotron_h")] {
        assert!(
            !engine_over(arch, think.clone())
                .prompt(&req)
                .unwrap()
                .1
                .trim_content,
            "{arch:?}"
        );
    }
}

/// A JSON-mode chat with thinking asked for both ways.
fn request() -> GenerateRequest {
    GenerateRequest {
        model: String::new(),
        prompt: Prompt::Chat {
            system: None,
            messages: vec![],
            tools: vec![],
        },
        sampling: SamplingParams::default(),
        max_tokens: 32,
        stop: vec![],
        ignore_eos: false,
        min_tokens: 0,
        thinking: Some(true),
        response_format: Some(ResponseFormat::JsonObject),
        template_kwargs: serde_json::from_value(serde_json::json!({"enable_thinking":true}))
            .unwrap(),
        cancel: Default::default(),
        scheduling: Default::default(),
    }
}

/// An engine over the Qwen3.5 test vocabulary whose template opens or closes a think block,
/// with the chat format of architecture `arch`.
fn engine(arch: Option<&str>) -> LmEngine {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ggml-vocab-qwen35.gguf");
    engine_over(
        arch,
        Arc::new(Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()),
    )
}

/// The test vocabulary with `<think>` and `</think>` in its last two (padding) slots. The
/// fixture is a Qwen2 vocabulary without them, so a chat format over it has no reasoning at
/// all (and nothing to trim after).
fn think_vocab() -> Arc<Tokenizer> {
    use crate::gguf::{GgufWriter, Value as GgufValue};
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ggml-vocab-qwen35.gguf");
    let mut writer = GgufWriter::new();
    for (key, mut value) in GgufFile::open(path).unwrap().metadata() {
        if key == "tokenizer.ggml.tokens"
            && let GgufValue::Array(tokens) = &mut value
        {
            let n = tokens.len();
            tokens[n - 2] = GgufValue::String("<think>".into());
            tokens[n - 1] = GgufValue::String("</think>".into());
        }
        writer.set(&key, &value).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("vocab.gguf");
    writer.write(&out).unwrap();
    Arc::new(Tokenizer::from_gguf(&GgufFile::open(out).unwrap()).unwrap())
}

/// [`engine`] over `tokenizer`.
fn engine_over(arch: Option<&str>, tokenizer: Arc<Tokenizer>) -> LmEngine {
    LmEngine {
        deterministic_waves: false,
        vision: None,
        info: ModelInfo::default(),
        chat_format: super::super::chat_format::ChatFormat::detect(&tokenizer).for_arch(arch),
        effort_switch: super::super::think_budget::Switch::None,
        undeclared_tool_calls: false,
        tokenizer,
        template: Some(
            ChatTemplate::new(
                "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}",
                "",
                "",
            )
            .unwrap(),
        ),
        grammars: Mutex::new(GrammarCache::default()),
        ctx_size: 128,
        kv_blocks: 2,
        spec_k: 0,
        max_waiting: 1,
        queued: Default::default(),
        live: Default::default(),
        warming: Default::default(),
        stats: Default::default(),
        submit: None,
        worker: None,
        load_report: Default::default(),
        split_probe: None,
        _tier_plan: None,
    }
}

fn vocab() -> &'static Tokenizer {
    static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/ggml-vocab-qwen35.gguf");
        Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
    })
}

fn compiler() -> &'static crate::grammar::GrammarCompiler {
    static C: std::sync::OnceLock<crate::grammar::GrammarCompiler> = std::sync::OnceLock::new();
    C.get_or_init(|| crate::grammar::GrammarCompiler::new(vocab()))
}

/// The ids `mask` leaves finite in a row of `n` zero logits.
fn kept(c: &mut Constraint, n: usize) -> Vec<u32> {
    let mut logits = vec![0.0f32; n];
    c.mask(&mut logits);
    (0..n as u32)
        .filter(|&i| logits[i as usize].is_finite())
        .collect()
}

fn allowed(m: &crate::grammar::Matcher) -> Vec<u32> {
    let mut words = vec![0u32; m.mask_words()];
    m.fill_mask(&mut words);
    (0..(words.len() * 32) as u32)
        .filter(|&i| words[i as usize / 32] >> (i % 32) & 1 == 1)
        .collect()
}

#[test]
fn apply_mask_keeps_only_allowed_ids() {
    let mask = [0b101u32, 0, 1 << 31];
    let mut logits: Vec<f32> = (0..100).map(|i| i as f32).collect();
    assert!(apply_mask(&mask, &mut logits));
    for (i, l) in logits.iter().enumerate() {
        // Ids past the mask (96..100) are not allowed either.
        let keep = matches!(i, 0 | 2 | 95);
        assert_eq!(l.is_finite(), keep, "id {i}");
        if keep {
            assert_eq!(*l, i as f32);
        }
    }
    // Allowed ids already at minus infinity (min_tokens masking): nothing left.
    let mut logits = vec![0.0f32; 64];
    logits[0] = f32::NEG_INFINITY;
    logits[2] = f32::NEG_INFINITY;
    assert!(!apply_mask(&[0b101], &mut logits));
    assert!(logits.iter().all(|l| *l == f32::NEG_INFINITY));
    assert!(!apply_mask(&[], &mut [1.0, 2.0]));
}

/// The mask threads give the masks the engine thread would find itself, token after token.
#[test]
fn mask_threads_match_inline_masks() {
    let g = compiler()
        .compile_json_schema(&serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"enum": ["x", "y"]}},
            "required": ["a", "b"]
        }))
        .unwrap();
    let n = vocab().vocab_size() + 7;
    let ids = vocab().encode(r#"{"a": 12, "b": "y"}"#, false);
    let inline = MaskPool::new(0);
    for threads in [1, 2, 4] {
        let pool = MaskPool::new(threads);
        let (mut a, mut b) = (
            Constraint::format(&g, &pool),
            Constraint::format(&g, &inline),
        );
        let mut m = g.matcher();
        for &id in &ids {
            assert!(a.active() && a.trigger().is_none());
            let want = allowed(&m);
            assert_eq!(kept(&mut a, n), want);
            assert_eq!(kept(&mut b, n), want);
            m.accept_token(id).unwrap();
            assert_eq!(a.accept(id, false), Ok(false));
            assert_eq!(b.accept(id, false), Ok(false));
        }
        let eos = vocab().eos_id().unwrap();
        assert!(kept(&mut a, n).contains(&eos));
        assert_eq!(a.accept(eos, false), Ok(true));
        // A token off the grammar is an error.
        let mut c = Constraint::format(&g, &pool);
        assert!(c.accept(vocab().encode("]", false)[0], false).is_err());
    }
}

/// Many sequences' masks at once over a few threads.
#[test]
fn mask_threads_serve_many_sequences() {
    let g = compiler()
        .compile_json_schema(&serde_json::json!({"type": "array", "items": {"type": "boolean"}}))
        .unwrap();
    let pool = MaskPool::new(2);
    let n = vocab().vocab_size();
    let ids = vocab().encode("[true, false, true]", false);
    let mut seqs: Vec<Constraint> = (0..32).map(|_| Constraint::format(&g, &pool)).collect();
    let mut m = g.matcher();
    for &id in &ids {
        let want = allowed(&m);
        for c in &mut seqs {
            assert_eq!(kept(c, n), want);
            c.accept(id, false).unwrap();
        }
        m.accept_token(id).unwrap();
    }
}

#[test]
fn strict_tools_constrain_only_inside_a_call() {
    let open = vocab().token_id("<|endoftext|>").unwrap();
    let end = vocab().token_id("<|im_start|>").unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"unit": {"enum": ["c", "f"]}},
        "required": ["unit"]
    });
    let g = compiler()
        .compile_tool_calls(
            &[crate::grammar::ToolSpec {
                name: "w",
                strict: Some(&schema),
            }],
            end,
            false,
        )
        .unwrap();
    let n = vocab().vocab_size();
    for threads in [0, 2] {
        let pool = MaskPool::new(threads);
        let mut c = Constraint::tools(&g, open, &pool);
        let free = vocab().encode("Let me check.", false);
        for _ in 0..2 {
            // Free text, and the open token inside reasoning, leave it unconstrained.
            for &id in free.iter().chain([&open]) {
                assert!(!c.active());
                assert_eq!(c.trigger(), Some(open));
                assert_eq!(c.accept(id, true), Ok(false));
            }
            for &id in &free {
                assert_eq!(c.accept(id, false), Ok(false));
            }
            assert_eq!(c.accept(open, false), Ok(false));
            assert!(c.active());
            assert_eq!(c.trigger(), None);
            let body = vocab().encode(
                "\n<function=w>\n<parameter=unit>\nf\n</parameter>\n</function>\n",
                false,
            );
            let mut m = g.matcher();
            for &id in &body {
                assert_eq!(kept(&mut c, n), allowed(&m));
                assert_eq!(c.accept(id, false), Ok(false));
                m.accept_token(id).unwrap();
            }
            assert_eq!(kept(&mut c, n), vec![end]);
            // The call's end: free text again, for the next call.
            assert_eq!(c.accept(end, false), Ok(false));
            assert!(!c.active());
        }
        // Inside a call, a token off the grammar is an error.
        c.accept(open, false).unwrap();
        assert!(c.accept(vocab().encode("x", false)[0], false).is_err());
    }
}
