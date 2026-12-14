use super::*;

#[test]
fn parse_skips_comments_and_sorts_ids_once() {
    let ids = parse("# a list\n5 3 3\n  1 # one\n\n9\t2\n").unwrap();
    assert_eq!(ids, vec![1, 2, 3, 5, 9]);
}

#[test]
fn parse_rejects_words_that_are_not_ids() {
    let e = parse("1 2\n3 x 4\n").unwrap_err();
    assert!(e.contains("line 2"), "{e}");
    assert!(parse("-1").is_err());
}

#[test]
fn builtin_is_basalts_qwen4_list() {
    let ids = load(BUILTIN, QWEN4_VOCAB).unwrap();
    assert_eq!(ids.len(), 24_000);
    assert!(ids.windows(2).all(|p| p[0] < p[1]));
    assert_eq!(ids[0], 0);
    assert!((*ids.last().unwrap() as usize) < QWEN4_VOCAB);
}

#[test]
fn builtin_needs_a_qwen4_vocabulary() {
    assert!(load(BUILTIN, 262_144).unwrap_err().contains("pass a file"));
}

#[test]
fn check_rejects_ids_past_the_vocabulary_and_whole_or_empty_lists() {
    assert!(check(vec![0, 10], 10).unwrap_err().contains("past"));
    assert!(check((0..10).collect(), 10).unwrap_err().contains("whole"));
    assert!(check(Vec::new(), 10).is_err());
    assert_eq!(check(vec![0, 9], 10).unwrap(), vec![0, 9]);
}

#[test]
fn load_reads_a_file() {
    let dir = std::env::temp_dir().join(format!("legion-draft-vocab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("list.txt");
    std::fs::write(&path, "# test\n4 0 7\n").unwrap();
    let ids = load(path.to_str().unwrap(), 8).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(ids, vec![0, 4, 7]);
    assert!(
        load("/nonexistent/list.txt", 8)
            .unwrap_err()
            .contains("reading")
    );
}

#[test]
fn rows_adds_the_first_tokens() {
    assert_eq!(rows(vec![2, 5, 9], 0, 12), Some(vec![2, 5, 9]));
    assert_eq!(rows(vec![2, 5, 9], 4, 12), Some(vec![0, 1, 2, 3, 5, 9]));
}

#[test]
fn rows_of_the_whole_vocabulary_are_none() {
    // The first tokens at or past the vocabulary: none, without building them (a count past
    // u32 must not wrap to an empty list).
    assert_eq!(rows(vec![2, 5], 10, 10), None);
    assert_eq!(rows(vec![2, 5], usize::MAX, 10), None);
    assert_eq!(rows(vec![2, 5], 1 << 32, 10), None);
    // The list and the first tokens together cover every token.
    assert_eq!(rows((4..10).collect(), 4, 10), None);
    assert_eq!(
        rows((4..10).collect(), 3, 10),
        Some(vec![0, 1, 2, 4, 5, 6, 7, 8, 9])
    );
}
