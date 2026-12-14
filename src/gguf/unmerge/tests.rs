use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::ggml::{self, types};
use crate::gguf::{GgufFile, GgufWriter, TensorInfo, Value};

const COLS: i64 = 64;

/// `rows` Q8_0 rows of `COLS` columns, every byte numbered by its row (scales included).
fn q8_rows(rows: i64) -> Vec<u8> {
    let row = ggml::row_size(types::Q8_0, COLS as usize);
    (0..rows as usize)
        .flat_map(|r| std::iter::repeat_n(r as u8 + 1, row))
        .collect()
}

/// A `qwen4exp` file with layer 0's GDN projections and attention mixer merged
/// (`inner_size` 6, 2 value heads, 3 streams of a 5-row down projection).
fn write(path: &Path, arch: &str) {
    let mut g = GgufWriter::new();
    g.set("general.architecture", &Value::String(arch.into()))
        .unwrap();
    g.set(&format!("{arch}.ssm.inner_size"), &Value::U32(6))
        .unwrap();
    g.set(&format!("{arch}.hyper_connection.count"), &Value::U32(3))
        .unwrap();
    for (name, rows) in [
        ("blk.0.attn_qkv_gate.weight", 10 + 6),
        ("blk.0.ssm_beta_alpha.weight", 2 + 2),
        ("blk.0.hc_attn_down_inject.weight", 5 + 3),
        ("blk.0.ssm_out.weight", 4),
    ] {
        g.add_tensor(name, types::Q8_0, &[COLS, rows], &q8_rows(rows))
            .unwrap();
    }
    g.write(path).unwrap();
}

fn bytes(path: &Path, t: &TensorInfo) -> Vec<u8> {
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(t.offset)).unwrap();
    let mut b = vec![0; t.size as usize];
    f.read_exact(&mut b).unwrap();
    b
}

#[test]
fn merged_weights_open_as_their_parts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    write(&path, "qwen4exp");
    let g = GgufFile::open(&path).unwrap();
    let row = ggml::row_size(types::Q8_0, COLS as usize);
    // (name, rows, the first row's number in the merged weight)
    for (name, rows, first) in [
        ("blk.0.attn_qkv.weight", 10, 1),
        ("blk.0.attn_gate.weight", 6, 11),
        ("blk.0.ssm_beta.weight", 2, 1),
        ("blk.0.ssm_alpha.weight", 2, 3),
        ("blk.0.hc_attn_down.weight", 5, 1),
        ("blk.0.hc_attn_inject.weight", 3, 6),
        ("blk.0.ssm_out.weight", 4, 1),
    ] {
        let t = g.tensor(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(t.shape, [COLS as u64, rows], "{name}");
        assert_eq!(t.size, rows * row as u64, "{name}");
        let want: Vec<u8> = (0..rows as usize)
            .flat_map(|r| std::iter::repeat_n((first + r) as u8, row))
            .collect();
        assert_eq!(bytes(&path, &t), want, "{name}");
    }
    for merged in [
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.hc_attn_down_inject.weight",
    ] {
        assert!(g.tensor(merged).is_none(), "{merged}");
    }
    assert_eq!(g.tensor_count(), 7);
    assert_eq!(g.tensors().len(), 7);
    assert_eq!(g.shard_count(), 1);
}

#[test]
fn other_architectures_keep_their_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    write(&path, "qwen35moe");
    let g = GgufFile::open(&path).unwrap();
    assert!(g.tensor("blk.0.attn_qkv_gate.weight").is_some());
    assert!(g.tensor("blk.0.attn_qkv.weight").is_none());
    assert!(!g.is_synthetic());
}
