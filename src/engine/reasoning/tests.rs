use super::*;
use proptest::prelude::*;

/// Runs the pieces through a parser and merges adjacent events of the same kind into
/// `(reasoning, text)` strings.
fn collect(p: &mut ReasoningParser, pieces: &[&str]) -> (String, String) {
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(p.push(piece));
    }
    events.extend(p.finish());
    let (mut r, mut t) = (String::new(), String::new());
    for e in events {
        match e {
            TokenEvent::Reasoning(s) => r.push_str(&s),
            TokenEvent::Text(s) => t.push_str(&s),
            other => panic!("unexpected event {other:?}"),
        }
    }
    (r, t)
}

fn think(inside: bool) -> ReasoningParser {
    ReasoningParser::new("<think>", "</think>", inside)
}

fn s(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

#[test]
fn normal() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["<think>\nhmm</think>\n\nanswer"]),
        s("hmm", "\nanswer")
    );
}

#[test]
fn events_are_typed_and_ordered() {
    let mut p = think(false);
    let mut ev = p.push("hi <think>a</think>b");
    ev.extend(p.finish());
    assert_eq!(
        ev,
        vec![
            TokenEvent::Text("hi ".into()),
            TokenEvent::Reasoning("a".into()),
            TokenEvent::Text("b".into()),
        ]
    );
}

#[test]
fn starts_inside() {
    let mut p = think(true);
    assert_eq!(
        collect(&mut p, &["step one", " two</think>\n\nanswer"]),
        s("step one two", "\nanswer")
    );
}

#[test]
fn no_tags() {
    let mut p = think(false);
    assert_eq!(collect(&mut p, &["plain ", "text"]), s("", "plain text"));
}

#[test]
fn tags_split_at_every_byte_position() {
    let input = "pre <think>\nréflexion</think>\n\nréponse";
    for inside_input in [false, true] {
        let input = if inside_input {
            &input["pre <think>\n".len()..]
        } else {
            input
        };
        let expected = if inside_input {
            s("réflexion", "\nréponse")
        } else {
            s("réflexion", "pre \nréponse")
        };
        for cut in 0..=input.len() {
            if !input.is_char_boundary(cut) {
                continue;
            }
            let mut p = think(inside_input);
            let got = collect(&mut p, &[&input[..cut], &input[cut..]]);
            assert_eq!(got, expected, "cut at {cut}");
        }
    }
}

#[test]
fn one_byte_at_a_time() {
    let input = "a<think>\nb</think>\nc<d";
    let mut p = think(false);
    let mut events = Vec::new();
    for ch in input.chars() {
        events.extend(p.push(&ch.to_string()));
    }
    events.extend(p.finish());
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            TokenEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "ac<d");
}

#[test]
fn lookalike_is_released() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["a <thi", "s is fine"]),
        s("", "a <this is fine")
    );
    let mut p = think(false);
    assert_eq!(collect(&mut p, &["tail <th"]), s("", "tail <th"));
}

#[test]
fn partial_tag_is_held_back() {
    let mut p = think(false);
    assert_eq!(p.push("x <th"), vec![TokenEvent::Text("x ".into())]);
    assert_eq!(p.push("ink>r"), vec![TokenEvent::Reasoning("r".into())]);
}

#[test]
fn unterminated_reasoning_is_flushed_as_reasoning() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["<think>still going </thi"]),
        s("still going </thi", "")
    );
    let mut p = think(true);
    assert_eq!(collect(&mut p, &["never closed"]), s("never closed", ""));
}

#[test]
fn multibyte_around_tags() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["日本<think>", "é思", "考</think>", "語😀"]),
        s("é思考", "日本語😀")
    );
}

#[test]
fn only_one_newline_is_stripped() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["<think>\n\nx</think>\n\ny"]),
        s("\nx", "\ny")
    );
}

#[test]
fn newline_strip_can_be_disabled() {
    let mut p = think(false).with_strip_newline(false);
    assert_eq!(collect(&mut p, &["<think>\nx</think>\ny"]), s("\nx", "\ny"));
}

#[test]
fn newline_strip_works_across_pieces() {
    let mut p = think(false);
    assert_eq!(
        collect(&mut p, &["<think>", "\n", "x</think>", "\n", "y"]),
        s("x", "y")
    );
}

#[test]
fn custom_tags() {
    let mut p = ReasoningParser::new("[[", "]]", false);
    assert_eq!(collect(&mut p, &["a[[b]]c"]), s("b", "ac"));
}

fn char_cuts(input: &str, mut cuts: Vec<usize>) -> Vec<&str> {
    cuts = cuts.into_iter().map(|c| c % (input.len() + 1)).collect();
    cuts.sort();
    let mut pieces = Vec::new();
    let mut last = 0;
    for c in cuts {
        let mut c = c;
        while !input.is_char_boundary(c) {
            c += 1;
        }
        if c > last {
            pieces.push(&input[last..c]);
            last = c;
        }
    }
    pieces.push(&input[last..]);
    pieces
}

proptest! {
    /// Output equals the input minus the tags and the one stripped newline after each,
    /// however the input is chunked.
    #[test]
    fn output_is_input_minus_tags(
        pre in "[abcé <>/\n]{0,12}",
        r in "[abcé <>/\n]{0,12}",
        a in "[abcé <>/\n]{0,12}",
        inside in any::<bool>(),
        cuts in proptest::collection::vec(0usize..100, 0..8),
    ) {
        let (input, exp_r, exp_t) = if inside {
            (format!("{r}</think>{a}"), r.clone(), a.strip_prefix('\n').unwrap_or(&a).to_string())
        } else {
            (
                format!("{pre}<think>{r}</think>{a}"),
                r.strip_prefix('\n').unwrap_or(&r).to_string(),
                format!("{pre}{}", a.strip_prefix('\n').unwrap_or(&a)),
            )
        };
        let pieces = char_cuts(&input, cuts);
        let mut p = think(inside);
        let (got_r, got_t) = collect(&mut p, &pieces);
        prop_assert_eq!(got_r, exp_r);
        prop_assert_eq!(got_t, exp_t);
    }

    /// Without tags in the input, nothing is lost or changed.
    #[test]
    fn tagless_input_passes_through(
        input in "[abcé <>/\n]{0,30}",
        cuts in proptest::collection::vec(0usize..100, 0..8),
    ) {
        let pieces = char_cuts(&input, cuts);
        let mut p = think(false);
        prop_assert_eq!(collect(&mut p, &pieces), (String::new(), input.clone()));
    }
}

/// #1267: the parser of a reply with tools, its reasoning opened by the prompt.
fn with_calls(inside: bool) -> ReasoningParser {
    think(inside).with_calls("<tool_call>", "</tool_call>")
}

const CALL: &str =
    "<tool_call>\n<function=get>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>";

/// `text` through `p` in pieces cut at every char boundary pair `(cut, cut + 3)`, and whole.
fn every_cut(p: &ReasoningParser, text: &str) -> (String, String) {
    let whole = collect(&mut p.clone(), &[text]);
    for cut in 0..=text.len() {
        if !text.is_char_boundary(cut) {
            continue;
        }
        let mut pieces = vec![&text[..cut]];
        let rest = &text[cut..];
        let mid = (3..=rest.len()).find(|&n| rest.is_char_boundary(n));
        match mid {
            Some(n) => pieces.extend([&rest[..n], &rest[n..]]),
            None => pieces.push(rest),
        }
        assert_eq!(collect(&mut p.clone(), &pieces), whole, "cut at {cut}");
    }
    whole
}

/// Fara1.5-4B's reply: a call, then the end, with the reasoning never closed. The reasoning
/// ends where the call starts and the call goes out as text, for the tool parser.
#[test]
fn calls_that_end_open_reasoning_end_it() {
    let reply = format!("I will call get.\n{CALL}\n");
    assert_eq!(
        every_cut(&with_calls(true), &reply),
        s("I will call get.\n", &format!("{CALL}\n"))
    );
    // Without tools (no `with_calls`) it all stays reasoning, as before.
    assert_eq!(every_cut(&think(true), &reply), s(&reply, ""));
    // Two calls with whitespace between them.
    let two = format!("plan\n{CALL}\n\n{CALL}");
    assert_eq!(
        every_cut(&with_calls(true), &two),
        s("plan\n", &format!("{CALL}\n\n{CALL}"))
    );
    // The model opened the think block itself.
    let opened = format!("<think>\nplan\n{CALL}");
    assert_eq!(every_cut(&with_calls(false), &opened), s("plan\n", CALL));
}

/// A call in reasoning that closes, more reasoning after a call, a cut-off call or the close
/// inside a call: the split is the one without tools.
#[test]
fn calls_in_reasoning_that_goes_on_stay_reasoning() {
    for reply in [
        format!("plan\n{CALL}\n</think>\n\n{CALL}"),
        format!("plan\n{CALL}</think>answer"),
        format!("plan\n{CALL}\nso then I answer"),
        format!("plan\n{CALL}\nmore</think>answer"),
        format!("plan\n{CALL}\n<tool"),
        format!("plan\n{CALL}\n<tool_call>\n<function=get>"),
        "plan <tool_call> mention </think>\n\nanswer".to_string(),
        "plan <tool_call> x </think> y </tool_call>".to_string(),
        "plan <tool_call> never closed".to_string(),
        format!("plan\n{CALL}\n</thi"),
    ] {
        assert_eq!(
            every_cut(&with_calls(true), &reply),
            every_cut(&think(true), &reply),
            "{reply:?}"
        );
    }
}

/// Once the reasoning closed, calls are the tool parser's, as before.
#[test]
fn calls_after_the_close_are_text() {
    let reply = format!("plan</think>\n{CALL}");
    assert_eq!(every_cut(&with_calls(true), &reply), s("plan", CALL));
}

/// The reasoning before a held call still streams: only the call waits for the end.
#[test]
fn reasoning_before_a_call_streams() {
    let mut p = with_calls(true);
    assert_eq!(
        p.push("plan\n<tool_call>\n<function"),
        vec![TokenEvent::Reasoning("plan\n".into())]
    );
    assert!(p.push("=get>\n</function>\n</tool_call>").is_empty());
    assert!(p.inside());
    assert_eq!(
        p.finish(),
        vec![TokenEvent::Text(
            "<tool_call>\n<function=get>\n</function>\n</tool_call>".into()
        )]
    );
    assert!(!p.inside());
}

proptest! {
    /// A reply whose reasoning closes is split as it is without tools, however it is chunked.
    #[test]
    fn closed_reasoning_splits_as_without_tools(
        parts in proptest::collection::vec(
            prop_oneof![
                Just("<tool_call>"), Just("</tool_call>"), Just("\n"), Just(" "), Just("a"),
                Just("é"), Just("<"), Just("</think>"), Just("<think>"),
            ],
            0..14,
        ),
        inside in any::<bool>(),
        cuts in proptest::collection::vec(0usize..100, 0..8),
    ) {
        let mut input: String = parts.concat();
        input.push_str("</think>tail");
        let pieces = char_cuts(&input, cuts);
        let got = collect(&mut with_calls(inside), &pieces);
        let want = collect(&mut think(inside), &[&input]);
        prop_assert_eq!(got, want);
    }

    /// With tools, the split never depends on the chunking.
    #[test]
    fn calls_split_the_same_however_chunked(
        parts in proptest::collection::vec(
            prop_oneof![
                Just("<tool_call>"), Just("</tool_call>"), Just("\n"), Just(" "), Just("a"),
                Just("</think>"), Just("<think>"),
            ],
            0..14,
        ),
        inside in any::<bool>(),
        cuts in proptest::collection::vec(0usize..100, 0..8),
    ) {
        let input: String = parts.concat();
        let pieces = char_cuts(&input, cuts);
        let got = collect(&mut with_calls(inside), &pieces);
        let want = collect(&mut with_calls(inside), &[&input]);
        prop_assert_eq!(got, want);
    }
}
