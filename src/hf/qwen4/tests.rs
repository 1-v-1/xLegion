//! How the converter describes the n-gram table: one file range when the shards lie back to
//! back in one file (Flash-Next's checkpoint), a gather of file ranges when they are spread
//! over several files (Qwen4-35B-A3B's), with the block order of the shards stored out of index
//! order either way.

use std::path::Path;
use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::gguf::{GgufFile, Recipe};
use crate::safetensors::Checkpoint;

const BASE: &str = "model.language_model.layers.1.ple.ple_embedding.";
const PARTS: usize = 6;
const ROWS: usize = 5;
const DIM: usize = 8;

/// A safetensors file of `(name, dtype, shape, bytes)`, in that order.
fn write_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape,
                   "data_offsets": [data.len(), data.len() + bytes.len()]}),
        );
        data.extend_from_slice(bytes);
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

fn shard(i: usize) -> (String, &'static str, Vec<usize>, Vec<u8>) {
    (
        format!("{BASE}ngram_embedding.shard_{i}.weight"),
        "F8_E4M3",
        vec![ROWS, DIM],
        (0..ROWS * DIM).map(|j| (i * 64 + j) as u8).collect(),
    )
}

/// A checkpoint whose files hold `files[f]`'s shards in that order (the first file also the
/// hash constants and the scale, a filler tensor between its first two shards), its n-gram
/// table converted alone.
fn convert(dir: &Path, files: &[&[usize]]) -> GgufFile {
    let ints = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut index = serde_json::Map::new();
    for (f, shards) in files.iter().enumerate() {
        let name = format!("model-{:05}-of-{:05}.safetensors", f + 1, files.len());
        let mut tensors = Vec::new();
        if f == 0 {
            for (key, v) in [
                ("layer_multipliers", ints(&[3, 5, 7])),
                ("ngram_heads_offsets", ints(&[0, 7, 14, 21])),
                ("ngram_heads_vocab_sizes", ints(&[7, 7, 7, 7])),
            ] {
                let n = v.len() / 8;
                tensors.push((format!("{BASE}{key}"), "I64", vec![n], v));
            }
            tensors.push((
                format!("{BASE}ngram_embedding.weight_scale"),
                "F32",
                vec![],
                0.5f32.to_le_bytes().to_vec(),
            ));
        }
        for (k, &i) in shards.iter().enumerate() {
            if f == 0 && k == 1 {
                tensors.push((format!("filler_{f}"), "F32", vec![3], vec![0; 12]));
            }
            tensors.push(shard(i));
        }
        for t in &tensors {
            index.insert(t.0.clone(), json!(name));
        }
        write_file(&dir.join(&name), &tensors);
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": index})).unwrap(),
    )
    .unwrap();
    let tc = json!({
        "ngram_size": 3, "heads_per_ngram": 2, "ple_conv_kernel_size": 4,
        "eos_token_id": 3, "split_ngram_parts": PARTS
    });
    let ckpt = Arc::new(Checkpoint::open(dir).unwrap());
    let mut b = Builder::new(ckpt.clone());
    ple(&mut b, &tc, &json!({}), "model.language_model.", &[2]).unwrap();
    let files = ckpt
        .shards()
        .iter()
        .map(|s| s.path().to_path_buf())
        .collect();
    GgufFile::synthetic(b.meta, dir.to_path_buf(), files, b.tensors, b.recipes).unwrap()
}

/// The table's bytes as `g` describes them: its file range, or its gather's ranges back to
/// back.
fn table_bytes(g: &GgufFile) -> Vec<u8> {
    let t = g.tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(t.ggml_type, types::I8);
    assert_eq!(t.shape, [DIM as u64, (ROWS * PARTS) as u64]);
    let files: Vec<_> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let read = |file: usize, offset: u64, len: u64| {
        std::fs::read(&files[file]).unwrap()[offset as usize..][..len as usize].to_vec()
    };
    match g.recipe("per_layer_token_embd.weight") {
        None => read(t.file_index, t.offset, t.size),
        Some(Recipe::Gather(ranges)) => ranges
            .iter()
            .flat_map(|r| read(r.file, r.offset, r.len))
            .collect(),
        Some(r) => panic!("{r:?}"),
    }
}

/// The block order, if any.
fn order(g: &GgufFile) -> Option<Vec<u64>> {
    let v = g.get(KEY_PLE_BLOCK_ORDER)?;
    Some(
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect(),
    )
}

/// Shard `i`'s rows in the described table, through the block order.
fn logical_shard(g: &GgufFile, bytes: &[u8], i: usize) -> Vec<u8> {
    let p = order(g).map_or(i, |o| o[i] as usize);
    bytes[p * ROWS * DIM..][..ROWS * DIM].to_vec()
}

#[test]
fn shards_over_several_files_are_a_gather_of_their_ranges() {
    let dir = tempfile::tempdir().unwrap();
    // Three files; the first out of order with a filler between its first two shards.
    let g = convert(dir.path(), &[&[2, 0, 1], &[3, 4], &[5]]);
    let Some(Recipe::Gather(ranges)) = g.recipe("per_layer_token_embd.weight") else {
        panic!("not a gather");
    };
    let shard_bytes = (ROWS * DIM) as u64;
    assert_eq!(
        ranges
            .iter()
            .map(|r| (r.file, r.len / shard_bytes))
            .collect::<Vec<_>>(),
        [(0, 1), (0, 2), (1, 2), (2, 1)]
    );
    let bytes = table_bytes(&g);
    for i in 0..PARTS {
        assert_eq!(logical_shard(&g, &bytes, i), shard(i).3, "shard {i}");
    }
    assert_eq!(order(&g).unwrap(), [1, 2, 0, 3, 4, 5]);
    assert_eq!(g.get_u64(KEY_PLE_BLOCK_ROWS), Some(ROWS as u64));
}

/// Flash-Next's layout: every shard back to back in one file, out of index order. One file
/// range, as before (no gather), with its block order.
#[test]
fn shards_back_to_back_in_one_file_are_one_range() {
    let dir = tempfile::tempdir().unwrap();
    // No filler: the first file's second shard comes right after its first.
    let g = convert(dir.path(), &[&[], &[4, 1, 0, 5, 3, 2]]);
    assert!(g.recipe("per_layer_token_embd.weight").is_none());
    assert_eq!(
        g.tensor("per_layer_token_embd.weight").unwrap().file_index,
        1
    );
    let bytes = table_bytes(&g);
    for i in 0..PARTS {
        assert_eq!(logical_shard(&g, &bytes, i), shard(i).3, "shard {i}");
    }
    assert_eq!(order(&g).unwrap(), [2, 1, 5, 4, 0, 3]);
    // In index order: no block order at all.
    let dir = tempfile::tempdir().unwrap();
    let g = convert(dir.path(), &[&[], &[0, 1, 2, 3, 4, 5]]);
    assert!(g.recipe("per_layer_token_embd.weight").is_none());
    assert!(order(&g).is_none());
}

#[test]
fn ngram_runs_join_back_to_back_shards_of_a_file() {
    // (file, offset, bytes) per shard in index order.
    let (position, runs) = ngram_runs(
        [
            (1, 100, 10),
            (0, 20, 10),
            (1, 110, 10),
            (0, 10, 10),
            (1, 130, 10),
        ]
        .into_iter(),
    );
    assert_eq!(position, [2, 1, 3, 0, 4]);
    let r = |file, offset, len| FileRange { file, offset, len };
    assert_eq!(runs, [r(0, 10, 20), r(1, 100, 20), r(1, 130, 10)]);
}

const E: usize = 3;
const FF: usize = 2;
const N: usize = 4;

/// BF16 bytes of `rows x cols` distinct values, `tag` apart per tensor.
fn bf16(tag: u16, rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|i| (tag * 256 + i as u16).to_le_bytes())
        .collect()
}

/// A one-file checkpoint of `tensors` plus the MoE block's router and shared expert, its
/// block converted alone.
fn convert_moe(dir: &Path, mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>) -> GgufFile {
    let p = "mtp.layers.0.mlp.";
    for (name, shape, tag) in [
        ("gate.weight", vec![E, N], 40),
        ("shared_expert.gate_proj.weight", vec![FF, N], 41),
        ("shared_expert.up_proj.weight", vec![FF, N], 42),
        ("shared_expert.down_proj.weight", vec![N, FF], 43),
        ("shared_expert_gate.weight", vec![1, N], 44),
    ] {
        let bytes = bf16(tag, shape[0], shape[1]);
        tensors.push((format!("{p}{name}"), "BF16", shape, bytes));
    }
    let file = "model-00001-of-00001.safetensors";
    write_file(&dir.join(file), &tensors);
    let index: serde_json::Map<_, _> = tensors.iter().map(|t| (t.0.clone(), json!(file))).collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": index})).unwrap(),
    )
    .unwrap();
    let ckpt = Arc::new(Checkpoint::open(dir).unwrap());
    let mut b = Builder::new(ckpt.clone());
    let s = |t: &str| format!("mtp.layers.0.{t}");
    let d = |t: &str| format!("blk.9.{t}");
    moe(&mut b, &s, &d, N as u64, E as u64, FF as u64).unwrap();
    let files = ckpt
        .shards()
        .iter()
        .map(|s| s.path().to_path_buf())
        .collect();
    GgufFile::synthetic(b.meta, dir.to_path_buf(), files, b.tensors, b.recipes).unwrap()
}

/// `name`'s type, shape and bytes as `g` describes them (one range or a gather).
fn described(g: &GgufFile, name: &str) -> (crate::ggml::ffi::ggml_type, Vec<u64>, Vec<u8>) {
    let t = g.tensor(name).unwrap();
    let files: Vec<_> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let read = |file: usize, offset: u64, len: u64| {
        std::fs::read(&files[file]).unwrap()[offset as usize..][..len as usize].to_vec()
    };
    let bytes = match g.recipe(name) {
        None => read(t.file_index, t.offset, t.size),
        Some(Recipe::Gather(ranges)) => ranges
            .iter()
            .flat_map(|r| read(r.file, r.offset, r.len))
            .collect(),
        Some(r) => panic!("{r:?}"),
    };
    (t.ggml_type, t.shape.clone(), bytes)
}

/// Qwen4-35B-A3B's MTP head: routed experts fused (`experts.gate_up_proj`, each expert's gate
/// rows then its up rows, and `experts.down_proj`) load as the same stacked tensors, byte for
/// byte, as the per-expert layout Flash-Next ships, with no copy of the weights.
#[test]
fn fused_head_experts_load_as_the_per_expert_layout() {
    let p = "mtp.layers.0.mlp.experts.";
    let (gate, up, down) = (
        |e: usize| bf16(e as u16, FF, N),
        |e: usize| bf16(10 + e as u16, FF, N),
        |e: usize| bf16(20 + e as u16, N, FF),
    );
    let mut split = Vec::new();
    for e in 0..E {
        for (h, shape, bytes) in [
            ("gate_proj", vec![FF, N], gate(e)),
            ("up_proj", vec![FF, N], up(e)),
            ("down_proj", vec![N, FF], down(e)),
        ] {
            split.push((format!("{p}{e}.{h}.weight"), "BF16", shape, bytes));
        }
    }
    let gate_up: Vec<u8> = (0..E).flat_map(|e| [gate(e), up(e)].concat()).collect();
    let downs: Vec<u8> = (0..E).flat_map(down).collect();
    let fused = vec![
        (
            format!("{p}gate_up_proj"),
            "BF16",
            vec![E, 2 * FF, N],
            gate_up,
        ),
        (format!("{p}down_proj"), "BF16", vec![E, N, FF], downs),
    ];
    let (d1, d2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (a, b) = (convert_moe(d1.path(), split), convert_moe(d2.path(), fused));
    for g in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        let name = format!("blk.9.{g}.weight");
        let (want, got) = (described(&a, &name), described(&b, &name));
        assert_eq!(want.0, types::BF16, "{name}");
        assert_eq!(want, got, "{name}");
    }
    assert_eq!(
        described(&b, "blk.9.ffn_gate_exps.weight").1,
        [N as u64, FF as u64, E as u64]
    );
    // The down projection is the fused tensor itself, a direct range.
    assert!(b.recipe("blk.9.ffn_down_exps.weight").is_none());
}

/// A fused tensor of the wrong shape is refused with its name.
#[test]
fn fused_head_experts_of_the_wrong_shape_are_refused() {
    let p = "mtp.layers.0.mlp.experts.";
    let dir = tempfile::tempdir().unwrap();
    let file = "model-00001-of-00001.safetensors";
    let tensors = vec![
        (
            format!("{p}gate_up_proj"),
            "BF16",
            vec![E, FF, N],
            bf16(1, E * FF, N),
        ),
        (
            format!("{p}down_proj"),
            "BF16",
            vec![E, N, FF],
            bf16(2, E * N, FF),
        ),
    ];
    write_file(&dir.path().join(file), &tensors);
    let index: serde_json::Map<_, _> = tensors.iter().map(|t| (t.0.clone(), json!(file))).collect();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": index})).unwrap(),
    )
    .unwrap();
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    let s = |t: &str| format!("mtp.layers.0.{t}");
    let d = |t: &str| format!("blk.9.{t}");
    let err = fused_experts(&mut b, &s, &d, N as u64, E as u64, FF as u64).unwrap_err();
    assert!(err.contains("gate_up_proj"), "{err}");
}
