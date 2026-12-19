use super::*;
use std::sync::mpsc::channel;

fn request() -> GenerateRequest {
    GenerateRequest {
        model: String::new(),
        prompt: Prompt::Text("same prompt".into()),
        sampling: SamplingParams::default(),
        max_tokens: 16,
        stop: vec![],
        ignore_eos: false,
        min_tokens: 0,
        thinking: None,
        response_format: None,
        template_kwargs: Default::default(),
        cancel: Default::default(),
        scheduling: Default::default(),
    }
}

fn request_key(req: &GenerateRequest) -> RequestKey {
    RequestKey::new(req, ReplyStart::default(), None)
}

fn request_wave_key(p: &(RequestKey, usize)) -> WaveKey<'_> {
    WaveKey {
        prompt: &[7],
        max_tokens: 16,
        min_tokens: 0,
        ignore_eos: false,
        request: Some(&p.0),
    }
}

#[test]
fn generation_fields_break_old_ties_independent_of_arrival() {
    let mutations: &[fn(&mut GenerateRequest)] = &[
        |r| r.sampling.seed = Some(1),
        |r| r.sampling.temperature = 0.5,
        |r| r.sampling.top_p = 0.9,
        |r| r.sampling.top_k = 20,
        |r| r.sampling.min_p = 0.1,
        |r| r.sampling.presence_penalty = -0.5,
        |r| r.sampling.frequency_penalty = 0.5,
        |r| r.sampling.repetition_penalty = 1.1,
        |r| r.sampling.logprobs = Some(0),
        |r| r.stop = vec!["end".into()],
        |r| r.response_format = Some(ResponseFormat::JsonObject),
        |r| {
            r.response_format = Some(ResponseFormat::JsonSchema(
                serde_json::json!({"type": "string"}),
            ))
        },
        |r| r.scheduling.priority = 1,
    ];
    let base = request_key(&request());
    let mut held = vec![(base.clone(), 0)];
    for (i, mutate) in mutations.iter().enumerate() {
        let mut req = request();
        mutate(&mut req);
        let key = request_key(&req);
        assert_ne!(base, key, "field {i}");
        held.push((key, i + 1));
    }
    let mut reversed = held.clone();
    reversed.reverse();
    order(&mut held, request_wave_key, |_| None);
    order(&mut reversed, request_wave_key, |_| None);
    // A wave larger than the available slots must have the same admission companions.
    for (a, b) in held.chunks(2).zip(reversed.chunks(2)) {
        assert_eq!(a, b);
    }
}

#[test]
fn resolved_reasoning_tools_and_schema_order_are_in_the_key() {
    let req = request();
    let base = request_key(&req);
    for start in [
        ReplyStart {
            reasoning: Some(false),
            trim_content: false,
        },
        ReplyStart {
            reasoning: Some(true),
            trim_content: false,
        },
        ReplyStart {
            reasoning: None,
            trim_content: true,
        },
    ] {
        assert_ne!(base, RequestKey::new(&req, start, None));
    }
    assert_ne!(base, RequestKey::new(&req, ReplyStart::default(), Some(0)));
    let mut a = req.clone();
    a.prompt = Prompt::Chat {
        system: None,
        messages: vec![],
        tools: vec![crate::engine::Tool {
            name: "lookup".into(),
            description: None,
            parameters: serde_json::json!({"type": "object"}),
            strict: false,
        }],
    };
    assert_ne!(base, request_key(&a));
    let mut b = a.clone();
    let Prompt::Chat { tools, .. } = &mut b.prompt else {
        unreachable!()
    };
    tools[0].strict = true;
    assert_ne!(request_key(&a), request_key(&b));
    let Prompt::Chat { tools, .. } = &mut b.prompt else {
        unreachable!()
    };
    tools[0].parameters = serde_json::json!({"type": "string"});
    assert_ne!(request_key(&a), request_key(&b));
    // Property insertion order is effective grammar behavior; do not sort JSON keys.
    a.response_format = Some(ResponseFormat::JsonSchema(
        serde_json::from_str(
            r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}}"#,
        )
        .unwrap(),
    ));
    b = a.clone();
    b.response_format = Some(ResponseFormat::JsonSchema(
        serde_json::from_str(
            r#"{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"string"}}}"#,
        )
        .unwrap(),
    ));
    assert_ne!(request_key(&a), request_key(&b));
}

#[test]
fn float_keys_preserve_total_bit_order() {
    let values = [
        f32::from_bits(0xffc0_0001),
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        1.0,
        f32::INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0x7fc0_0002),
    ];
    for pair in values.windows(2) {
        assert!(float_key(pair[0]) < float_key(pair[1]));
        assert!(pair[0].total_cmp(&pair[1]).is_lt());
    }
}

#[test]
fn fair_share_ties_use_group_contents_not_identity_hashes() {
    let run = |a: &str, b: &str, reverse: bool| {
        let mut held = vec![
            (vec![3], 16, 0, Some(ShareKey::of(a))),
            (vec![3], 16, 1, Some(ShareKey::of(b))),
            (vec![1], 16, 2, Some(ShareKey::of(a))),
            (vec![2], 16, 3, Some(ShareKey::of(b))),
        ];
        if reverse {
            held.reverse();
        }
        order(
            &mut held,
            |p| WaveKey {
                prompt: &p.0,
                max_tokens: p.1,
                min_tokens: 0,
                ignore_eos: false,
                request: None,
            },
            |p| p.3,
        );
        held.iter().map(|p| p.2).collect::<Vec<_>>()
    };
    assert_eq!(run("a", "b", false), vec![2, 3, 0, 1]);
    assert_eq!(run("a", "b", false), run("c", "d", true));
}

fn key(p: &(Vec<u32>, u32, usize)) -> WaveKey<'_> {
    WaveKey {
        prompt: &p.0,
        max_tokens: p.1,
        min_tokens: 0,
        ignore_eos: false,
        request: None,
    }
}

#[test]
fn order_is_by_content_then_arrival() {
    // (prompt, max_tokens, arrival)
    let mut held = vec![
        (vec![5, 1], 16, 0),
        (vec![2, 9, 9], 16, 1),
        (vec![5, 1], 8, 2),
        (vec![2, 9, 9], 16, 3),
        (vec![2, 9], 16, 4),
    ];
    order(&mut held, key, |_| None);
    let arrival: Vec<usize> = held.iter().map(|h| h.2).collect();
    assert_eq!(arrival, vec![4, 1, 3, 2, 0]);
}

#[test]
fn order_does_not_follow_arrival() {
    let a = vec![(vec![3], 4, 0), (vec![1], 4, 1), (vec![2], 4, 2)];
    let mut b = a.clone();
    b.reverse();
    let mut a = a;
    order(&mut a, key, |_| None);
    order(&mut b, key, |_| None);
    let pa: Vec<&Vec<u32>> = a.iter().map(|h| &h.0).collect();
    let pb: Vec<&Vec<u32>> = b.iter().map(|h| &h.0).collect();
    assert_eq!(pa, pb);
}

#[test]
fn gather_takes_what_is_queued_and_stops_when_quiet() {
    let (tx, rx) = channel();
    for i in 0..5 {
        tx.send(i).unwrap();
    }
    let mut held = vec![-1];
    let t = Instant::now();
    assert!(gather(&rx, Duration::from_millis(20), &mut held));
    assert_eq!(held, vec![-1, 0, 1, 2, 3, 4]);
    // One quiet window after the last one, well short of the cap.
    assert!(t.elapsed() < Duration::from_millis(20) * MAX_WINDOWS);
}

#[test]
fn gather_waits_for_late_arrivals_within_the_window() {
    let (tx, rx) = channel();
    let sender = std::thread::spawn(move || {
        for i in 0..3 {
            std::thread::sleep(Duration::from_millis(5));
            tx.send(i).unwrap();
        }
        // Keep the channel open past the gather.
        std::thread::sleep(Duration::from_millis(300));
    });
    let mut held = Vec::new();
    assert!(gather(&rx, Duration::from_millis(100), &mut held));
    assert_eq!(held, vec![0, 1, 2]);
    sender.join().unwrap();
}

#[test]

/// Parallel full-suite runs corrupt this test's tensors through the process-wide
/// meta-buffer pool (garbage only under parallelism); serialize it like the qsa_slot rigs.
static WAVE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gather_stops_at_the_cap() {
    let _wave = WAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (tx, rx) = channel();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let s = stop.clone();
    let sender = std::thread::spawn(move || {
        // A request every 2 ms, faster than the 10 ms window, until told to stop.
        while !s.load(std::sync::atomic::Ordering::Relaxed) {
            if tx.send(0).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    let mut held = Vec::new();
    let t = Instant::now();
    assert!(gather(&rx, Duration::from_millis(10), &mut held));
    let took = t.elapsed();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    sender.join().unwrap();
    assert!(took >= Duration::from_millis(10) * MAX_WINDOWS);
    assert!(took < Duration::from_millis(10) * MAX_WINDOWS * 5);
    assert!(!held.is_empty());
}

#[test]
fn drain_takes_only_what_is_queued() {
    let (tx, rx) = channel();
    let mut held = Vec::new();
    assert_eq!(drain(&rx, &mut held), (0, true));
    tx.send(1).unwrap();
    tx.send(2).unwrap();
    let t = Instant::now();
    assert_eq!(drain(&rx, &mut held), (2, true));
    assert!(t.elapsed() < Duration::from_millis(100));
    assert_eq!(held, vec![1, 2]);
    tx.send(3).unwrap();
    drop(tx);
    assert_eq!(drain(&rx, &mut held), (1, false));
    assert_eq!(held, vec![1, 2, 3]);
}

#[test]
fn gather_reports_a_closed_channel() {
    let (tx, rx) = channel::<u32>();
    tx.send(7).unwrap();
    drop(tx);
    let mut held = Vec::new();
    assert!(!gather(&rx, Duration::from_millis(10), &mut held));
    assert_eq!(held, vec![7]);
}
