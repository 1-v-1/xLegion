use super::*;

#[test]
fn added_tokens_are_found_by_content() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 7, "content": "<|endoftext|>"}, {"id": 9, "content": "<|user|>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<|user|>").unwrap(), Some(9));
    assert_eq!(added_token_id(dir.path(), "<|observation|>").unwrap(), None);
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(added_token_id(empty.path(), "<|user|>").unwrap(), None);
}

#[test]
fn the_compat_tokenizer_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/tokenizer.json"),
        r#"{"added_tokens": [{"id": 3, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(3));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 5, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(5));
}

#[test]
fn the_compat_chat_template_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(template_file(dir.path(), true).unwrap(), None);
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/chat_template.jinja"),
        "compat",
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("compat")
    );
    // Other checkpoints never read it.
    assert_eq!(template_file(dir.path(), false).unwrap(), None);
    std::fs::write(
        dir.path().join("chat_template.json"),
        r#"{"chat_template": "json"}"#,
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("json")
    );
    std::fs::write(dir.path().join("chat_template.jinja"), "top").unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("top")
    );
}
