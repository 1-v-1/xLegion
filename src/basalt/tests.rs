//! The pack container, the section parsers and a tiny Qwen4 pack opened end to end.

use std::path::Path;

use serde_json::json;

use super::qwen4::{
    e4m3_rows_bf16, order_key, parse_dense_index, parse_expert_layout, q8_0_rows, widen,
};
use super::*;
use crate::ggml::{row_size, types};
use crate::gguf::Recipe;

/// A pack of `sections` (name, bytes), each at a multiple of 4096.
fn write_pack(path: &Path, sections: &[(&str, Vec<u8>)]) {
    let mut h = vec![0u8; HEADER_BYTES];
    let mut at = HEADER_BYTES as u64;
    let mut body = Vec::new();
    for (i, (name, bytes)) in sections.iter().enumerate() {
        let o = 64 + i * 128;
        h[o..o + name.len()].copy_from_slice(name.as_bytes());
        h[o + 64..o + 72].copy_from_slice(&at.to_le_bytes());
        h[o + 72..o + 80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        let pad = (4096 - bytes.len() % 4096) % 4096;
        body.extend_from_slice(bytes);
        body.resize(body.len() + pad, 0);
        at += (bytes.len() + pad) as u64;
    }
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    h[16..24].copy_from_slice(&at.to_le_bytes());
    h.extend(body);
    std::fs::write(path, h).unwrap();
}

#[test]
fn header_lists_sections_and_refuses_bad_files() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("a.basalt");
    write_pack(&p, &[("meta", b"{}".to_vec()), ("dense", vec![7; 10])]);
    let pack = Pack::open(&p).unwrap();
    let names: Vec<&str> = pack.sections().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["meta", "dense"]);
    assert_eq!(pack.read("dense").unwrap(), vec![7; 10]);
    assert_eq!(pack.read("meta").unwrap(), b"{}");
    assert!(pack.need("experts").is_err());
    assert_eq!(
        crate::model_file::detect(&p),
        crate::model_file::Format::Basalt
    );

    let h = std::fs::read(&p).unwrap();
    let len = h.len() as u64;
    assert!(parse_header(&h, len - 1).is_err(), "truncated");
    let mut bad = h.clone();
    bad[0] = b'X';
    assert!(parse_header(&bad, len).is_err(), "magic");
    let mut v1 = h.clone();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert!(parse_header(&v1, len).unwrap_err().contains("version 1"));
    let mut past = h;
    past[64 + 128 + 72..64 + 128 + 80].copy_from_slice(&len.to_le_bytes());
    assert!(parse_header(&past, len).is_err(), "a section past the end");
}

#[test]
fn kv_values_take_the_converters_types() {
    assert_eq!(kv_value(&json!(40)), Some(Value::U32(40)));
    assert_eq!(kv_value(&json!(1u64 << 40)), Some(Value::U64(1 << 40)));
    assert_eq!(kv_value(&json!(-1)), Some(Value::I32(-1)));
    assert_eq!(kv_value(&json!(1e-6)), Some(Value::F32(1e-6)));
    assert_eq!(kv_value(&json!(true)), Some(Value::Bool(true)));
    assert_eq!(
        kv_value(&json!([11, 11, 10, 0])),
        Some(Value::Array(vec![
            Value::I32(11),
            Value::I32(11),
            Value::I32(10),
            Value::I32(0)
        ]))
    );
    assert_eq!(
        kv_value(&json!([23703573157769u64, 3])),
        Some(Value::Array(vec![
            Value::U64(23703573157769),
            Value::U64(3)
        ]))
    );
    assert_eq!(
        kv_value(&json!(["a", "b"])),
        Some(Value::Array(vec![
            Value::String("a".into()),
            Value::String("b".into())
        ]))
    );
    assert_eq!(
        kv_value(&json!([0.5, 1])),
        Some(Value::Array(vec![Value::F32(0.5), Value::F32(1.0)]))
    );
    assert_eq!(kv_value(&json!({"a": 1})), None);
    assert_eq!(kv_value(&json!([1, "a"])), None);
}

#[test]
fn int8_rows_become_q8_0_blocks_with_f16_row_scales() {
    let k = 64;
    let codes: Vec<u8> = (0..2 * k)
        .map(|i| (i as i8).wrapping_sub(60) as u8)
        .collect();
    let scales = [0.5f32, 1.0 / 3.0];
    let q = q8_0_rows(&codes, &scales, k);
    assert_eq!(q.len(), 2 * row_size(types::Q8_0, k));
    for (r, &s) in scales.iter().enumerate() {
        for b in 0..2 {
            let blk = &q[(r * 2 + b) * 34..(r * 2 + b + 1) * 34];
            let d = u16::from_le_bytes([blk[0], blk[1]]);
            assert_eq!(d, crate::cpu::gpu_exact::f32_to_f16(s));
            assert_eq!(&blk[2..], &codes[r * k + b * 32..r * k + b * 32 + 32]);
        }
    }
    // 0.5 is exact in F16; 1/3 rounds to the nearest F16.
    assert_eq!(
        crate::cpu::gpu_exact::f16_to_f32(u16::from_le_bytes([q[0], q[1]])),
        0.5
    );
}

#[test]
fn e4m3_rows_times_bf16_scales_round_once_to_bf16() {
    // 0x38 = 1.0, 0x40 = 2.0, 0xb8 = -1.0, 0x01 = 2^-9 (smallest subnormal).
    let codes = [0x38u8, 0x40, 0xb8, 0x01];
    // Row scales 0.5 and 3.0 (BF16 0x3f00, 0x4040).
    let scales = [0x00, 0x3f, 0x40, 0x40];
    let out = e4m3_rows_bf16(&codes, &scales, 2);
    let got: Vec<f32> = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
        .collect();
    assert_eq!(got, [0.5, 1.0, -3.0, 3.0 * 2f32.powi(-9)]);
}

#[test]
fn widening_is_exact() {
    let bf16 = [0x80u8, 0x3f, 0x00, 0xc0]; // 1.0, -2.0
    let f: Vec<f32> = widen(&bf16, true)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(f, [1.0, -2.0]);
    let f16 = [0x00u8, 0x3c, 0x01, 0x00]; // 1.0, 2^-24
    let f: Vec<f32> = widen(&f16, false)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(f, [1.0, 2f32.powi(-24)]);
}

#[test]
fn index_and_layout_parse() {
    let idx = "# dense index v3\n# align 64 pool 128 tensors 2\n\
               blk.0.hc_attn_norm.weight 0 2 0 32 0 32 8 0 0 0 1 0 0 0 0 0 0 0\n\
               blk.0.attn_q.weight 0 0 0 0 64 0 2048 8192 8 0 32 0 0 0 0 0 0 0\n";
    let rows = parse_dense_index(idx).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (rows[0].kind, rows[0].src_bytes, rows[0].ne0, rows[0].ne1),
        (2, 32, 8, 0)
    );
    assert_eq!((rows[1].kind, rows[1].ne0, rows[1].ne1), (0, 2048, 8192));
    assert!(parse_dense_index("# dense index v2\n").is_err());
    assert!(parse_dense_index("# dense index v3\nx 0 2\n").is_err());

    let lay = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 256, total 9); an \
               NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n0 40 40 0 1769488\n1 40 40 \
               452988928 1769488\n";
    let (v, n, layers) = parse_expert_layout(lay).unwrap();
    assert_eq!((v, n, layers.len()), (6, 256, 2));
    assert_eq!(
        (
            layers[1].layer,
            layers[1].gu_type,
            layers[1].offset,
            layers[1].blob
        ),
        (1, 40, 452988928, 1769488)
    );
    assert!(parse_expert_layout("# experts v8\n").is_err());
}

#[test]
fn layer_order_keeps_pairs_together() {
    let mut names = vec![
        "blk.1.ffn_up_shexp.weight",
        "per_layer_token_embd.weight",
        "blk.0.ffn_gate_inp_shexp.weight",
        "output.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_a",
        "blk.0.attn_qkv.weight",
        "token_embd.weight",
        "blk.1.ffn_gate_shexp.weight",
    ];
    names.sort_by_key(|n| order_key(n));
    assert_eq!(
        names,
        [
            "token_embd.weight",
            "blk.0.attn_qkv.weight",
            "blk.0.ssm_alpha.weight",
            "blk.0.ssm_a",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_inp_shexp.weight",
            "blk.1.ffn_gate_shexp.weight",
            "blk.1.ffn_up_shexp.weight",
            "output.weight",
            "per_layer_token_embd.weight",
        ]
    );
}

/// A tiny `qwen4exp` pack: one layer of 2 NVFP4 experts (64 x 64), an int8 projection, an int8
/// head, an FP8 mixer matrix, pool tensors and a Q8_0 embedding.
#[test]
fn tiny_pack_opens_as_a_qwen4exp_model() {
    const E: u64 = 64; // n_embd and ff
    const N_EXP: u64 = 2;
    const VOCAB: u64 = 4;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("tiny.basalt");

    // Pool: an F32 norm, a BF16 router (widened), a BF16 alpha (kept).
    let mut pool = Vec::new();
    pool.extend((0..E).flat_map(|i| (i as f32).to_le_bytes()));
    let router_at = pool.len();
    pool.extend((0..E * N_EXP).flat_map(|_| [0x80u8, 0x3f])); // BF16 1.0
    let alpha_at = pool.len();
    pool.extend((0..E * 2).flat_map(|_| [0x00u8, 0x40])); // BF16 2.0
    let index = format!(
        "# dense index v3\n# align 64 pool {} tensors 4\n\
         blk.0.hc_attn_norm.weight 0 2 0 {} 0 0 {E} 0 0 0 1 0 0 0 0 0 0 0\n\
         blk.0.ffn_gate_inp.weight 0 4 {router_at} {} 0 0 {E} {N_EXP} 0 0 1 0 0 0 0 0 0 0\n\
         blk.0.ssm_alpha.weight 0 4 {alpha_at} {} 0 0 {E} 2 0 0 1 0 0 0 0 0 0 0\n\
         blk.0.attn_qkv.weight 0 0 0 0 0 0 {E} 3 8 0 32 0 0 0 0 0 0 0\n",
        pool.len(),
        E * 4,
        E * N_EXP * 2,
        E * 2 * 2,
    );

    // Experts: per expert gate | up | down rows (NVFP4) then the FP32 tail.
    let g = E * row_size(types::NVFP4, E as usize) as u64;
    let blob = 3 * g + 16;
    let mut experts = Vec::new();
    for e in 0..N_EXP {
        experts.extend((0..3 * g).map(|i| (i + e) as u8 & 0x7f));
        for s in [1.5f32 + e as f32, 2.5, 3.5, 0.0] {
            experts.extend(s.to_le_bytes());
        }
    }
    let layout = format!(
        "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {N_EXP}, total {}); an \
         NVFP4 blob ends in FP32 {{s_gate, s_up, s_down, 0}}\n0 40 40 0 {blob}\n",
        experts.len()
    );

    // dense_i8: attn_qkv, 3 rows of E codes, then 3 FP32 scales.
    let mut i8s: Vec<u8> = (0..3 * E).map(|i| i as u8).collect();
    i8s.extend([0.25f32, 0.5, 1.0].iter().flat_map(|s| s.to_le_bytes()));
    // head_i8: VOCAB rows of E codes, then the scales.
    let mut head: Vec<u8> = (0..VOCAB * E).map(|i| (i % 7) as u8).collect();
    head.extend((0..VOCAB).flat_map(|r| (r as f32 + 1.0).to_le_bytes()));
    // hc_fp8: output_hc_down, 2 rows of E codes (1.0), then 2 BF16 scales (0.5).
    let mut hc: Vec<u8> = vec![0x38; 2 * E as usize];
    hc.extend([0x00, 0x3f, 0x00, 0x3f]);
    // gguf: the Q8_0 token embedding.
    let emb = vec![0u8; VOCAB as usize * row_size(types::Q8_0, E as usize)];

    let meta = json!({
        "format": "basalt", "version": 2, "name": "Tiny",
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 1,
            "qwen4exp.embedding_length": E,
            "qwen4exp.expert_feed_forward_length": E,
            "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        },
        "tensors": {"token_embd.weight": {"type": "Q8_0", "type_id": 8, "shape": [E, VOCAB],
                    "bytes": emb.len(), "offset": 0}},
        "dense_i8": {"tensors": {"blk.0.attn_qkv.weight":
            {"offset": 0, "in": E, "out": 3, "scales_offset": 3 * E, "scales_zero": 0}}},
        "head_i8": {"in": E, "out": VOCAB, "scales_offset": VOCAB * E},
        "hc_fp8": {"tensors": {"output_hc_down.weight": {"rows": 2, "cols": E, "codes": 0,
                    "scales": 2 * E},
                    "mtp.x.weight": {"rows": 2, "cols": E, "codes": 0, "scales": 2 * E}}},
    });
    write_pack(
        &p,
        &[
            ("meta", serde_json::to_vec(&meta).unwrap()),
            ("dense", pool),
            ("dense.index", index.into_bytes()),
            ("experts", experts),
            ("experts.layout", layout.into_bytes()),
            ("gguf", emb),
            ("dense_i8", i8s.clone()),
            ("head_i8", head),
            ("hc_fp8", hc),
            ("mtp/dense", vec![1, 2, 3]),
        ],
    );

    let g_file = crate::gguf::GgufFile::open(&p).unwrap();
    assert_eq!(g_file.architecture().as_deref(), Some("qwen4exp"));
    assert_eq!(g_file.get_str("general.name").as_deref(), Some("Tiny"));
    let ty = |n: &str| g_file.tensor(n).map(|t| (t.ggml_type, t.shape));
    assert_eq!(ty("blk.0.hc_attn_norm.weight"), Some((types::F32, vec![E])));
    assert_eq!(
        ty("blk.0.ffn_gate_inp.weight"),
        Some((types::F32, vec![E, N_EXP]))
    );
    assert_eq!(
        ty("blk.0.ssm_alpha.weight"),
        Some((types::BF16, vec![E, 2]))
    );
    assert_eq!(ty("blk.0.attn_qkv.weight"), Some((types::Q8_0, vec![E, 3])));
    assert_eq!(ty("output.weight"), Some((types::Q8_0, vec![E, VOCAB])));
    assert_eq!(ty("output_hc_down.weight"), Some((types::BF16, vec![E, 2])));
    assert_eq!(ty("token_embd.weight"), Some((types::Q8_0, vec![E, VOCAB])));
    assert_eq!(
        ty("blk.0.ffn_down_exps.weight"),
        Some((types::NVFP4, vec![E, E, N_EXP]))
    );
    assert!(g_file.tensor("mtp.x.weight").is_none());

    let computed = |n: &str| match g_file.recipe(n) {
        Some(Recipe::Computed(f)) => f().unwrap(),
        other => panic!("`{n}`: {other:?}"),
    };
    let router = computed("blk.0.ffn_gate_inp.weight");
    assert_eq!(router.len() as u64, E * N_EXP * 4);
    assert_eq!(&router[..4], &1.0f32.to_le_bytes());
    let qkv = computed("blk.0.attn_qkv.weight");
    assert_eq!(
        qkv,
        q8_0_rows(&i8s[..3 * E as usize], &[0.25, 0.5, 1.0], E as usize)
    );
    let down = computed("output_hc_down.weight");
    assert_eq!(&down[..2], &[0x00, 0x3f], "1.0 x 0.5 as BF16");
    let scales: Vec<f32> = computed("blk.0.ffn_gate_exps.scale")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(scales, [1.5, 2.5]);
    let down_s = computed("blk.0.ffn_down_exps.scale");
    assert_eq!(&down_s[..4], &3.5f32.to_le_bytes());

    // The experts' rows: gathered in place, expert by expert.
    let sec = Pack::open(&p).unwrap().need("experts").unwrap().clone();
    match g_file.recipe("blk.0.ffn_up_exps.weight") {
        Some(Recipe::Gather(parts)) => {
            assert_eq!(parts.len(), N_EXP as usize);
            assert_eq!(parts[1].offset, sec.offset + blob + g);
            assert_eq!(parts[1].len, g);
        }
        other => panic!("{other:?}"),
    }
    // Pool tensors kept as stored are plain ranges of the file.
    let alpha = g_file.tensor("blk.0.ssm_alpha.weight").unwrap();
    assert!(g_file.recipe("blk.0.ssm_alpha.weight").is_none());
    let bytes = std::fs::read(&p).unwrap();
    assert_eq!(
        &bytes[alpha.offset as usize..alpha.offset as usize + 4],
        &[0x00, 0x40, 0x00, 0x40]
    );
}

/// Why a pack of an empty pool, `meta` merged into a `qwen4exp` meta (n_embd = ff = 64) and
/// `extra` sections fails to open.
fn open_error(meta: serde_json::Value, extra: Vec<(&str, Vec<u8>)>) -> String {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bad.basalt");
    let mut m = json!({
        "format": "basalt", "version": 2,
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.embedding_length": 64,
            "qwen4exp.expert_feed_forward_length": 64,
        },
    });
    for (k, v) in meta.as_object().unwrap() {
        m[k] = v.clone();
    }
    let mut sections = vec![
        ("meta", serde_json::to_vec(&m).unwrap()),
        ("dense", vec![0; 64]),
        ("dense.index", b"# dense index v3\n".to_vec()),
    ];
    sections.extend(extra);
    write_pack(&p, &sections);
    open(&p).err().expect("a malformed pack opens").to_string()
}

#[test]
fn malformed_gguf_tensors_are_errors() {
    let one = |d: serde_json::Value| {
        open_error(json!({"tensors": {"t": d}}), vec![("gguf", vec![0; 4096])])
    };
    let q8 = |shape: serde_json::Value, type_id: u64, offset: u64, bytes: u64| {
        one(json!({"type_id": type_id, "shape": shape, "offset": offset, "bytes": bytes}))
    };
    assert!(q8(json!([]), 8, 0, 34).contains("bad shape"));
    assert!(q8(json!([32, "x"]), 8, 0, 34).contains("bad shape"));
    assert!(q8(json!([32, -1]), 8, 0, 34).contains("bad shape"));
    assert!(q8(json!([32]), 9999, 0, 34).contains("not a ggml type"));
    assert!(
        q8(json!([32]), 4, 0, 34).contains("not a ggml type"),
        "removed Q4_2"
    );
    assert!(q8(json!([33]), 8, 0, 34).contains("whole blocks"));
    assert!(q8(json!([32, u64::MAX, 4]), 8, 0, 34).contains("overflows"));
    assert!(q8(json!([32]), 8, u64::MAX - 15, 272).contains("past the gguf section"));
    assert!(q8(json!([32]), 8, 4000, 200).contains("past the gguf section"));
}

#[test]
fn malformed_int8_and_fp8_rows_are_errors() {
    let i8s = |d: serde_json::Value| {
        open_error(
            json!({"dense_i8": {"tensors": {"w": d}}}),
            vec![("dense_i8", vec![0; 4096])],
        )
    };
    let e = i8s(json!({"in": 0, "out": 2, "offset": 0, "scales_offset": 0}));
    assert!(e.contains("int8 rows of 0 values"), "{e}");
    let e = i8s(json!({"in": 32, "out": 0, "offset": 0, "scales_offset": 0}));
    assert!(e.contains("0 int8 rows"), "{e}");
    let e = i8s(json!({"in": 32, "out": u64::MAX, "offset": 0, "scales_offset": 0}));
    assert!(e.contains("overflows"), "{e}");
    let e = i8s(json!({"in": 32, "out": 2, "offset": u64::MAX - 10, "scales_offset": 0}));
    assert!(e.contains("past the dense_i8 section"), "{e}");

    let head =
        |d: serde_json::Value| open_error(json!({"head_i8": d}), vec![("head_i8", vec![0; 4096])]);
    let e = head(json!({"in": 0, "out": 2, "scales_offset": 0}));
    assert!(e.contains("int8 rows of 0 values"), "{e}");
    let e = head(json!({"in": 32, "out": 2, "scales_offset": u64::MAX - 4}));
    assert!(e.contains("do not fit"), "{e}");

    let hc = |d: serde_json::Value| {
        open_error(
            json!({"hc_fp8": {"tensors": {"w": d}}}),
            vec![("hc_fp8", vec![0; 4096])],
        )
    };
    let e = hc(json!({"rows": 2, "cols": 0, "codes": 0, "scales": 0}));
    assert!(e.contains("is empty"), "{e}");
    let e = hc(json!({"rows": 0, "cols": 64, "codes": 0, "scales": 0}));
    assert!(e.contains("is empty"), "{e}");
    let e = hc(json!({"rows": 2, "cols": 64, "codes": u64::MAX - 8, "scales": 0}));
    assert!(e.contains("past the hc_fp8 section"), "{e}");
}

#[test]
fn malformed_expert_layouts_are_errors() {
    let layout = |n_expert: u64, line: &str| {
        open_error(
            json!({}),
            vec![
                ("experts", vec![0; 4096]),
                (
                    "experts.layout",
                    format!("# experts v5 (n_expert {n_expert})\n{line}\n").into_bytes(),
                ),
            ],
        )
    };
    let q8 = 3 * 64 * row_size(types::Q8_0, 64) as u64;
    let e = layout(2, "0 9999 8 0 1");
    assert!(e.contains("not a ggml type"), "{e}");
    let e = layout(2, "0 8 4 0 1");
    assert!(e.contains("not a ggml type"), "{e}");
    let e = layout(2, "0 4294967336 8 0 1");
    assert!(e.contains("experts.layout"), "{e}");
    // Q4_K blocks of 256 do not fit rows of 64.
    let e = layout(2, "0 12 12 0 1");
    assert!(e.contains("whole blocks"), "{e}");
    let e = layout(u64::MAX, &format!("0 8 8 0 {q8}"));
    assert!(
        e.contains("overflows") || e.contains("past the section"),
        "{e}"
    );
    let e = layout(2, &format!("0 8 8 {} {q8}", u64::MAX - q8));
    assert!(e.contains("past the section"), "{e}");
    let e = layout(0, &format!("0 8 8 0 {q8}"));
    assert!(e.contains("past the section"), "{e}");
}

#[test]
fn checked_ranges_and_sizes() {
    use super::qwen4::{ggml_type, rows_bytes, within};
    assert!(within(10, 4, 6));
    assert!(!within(10, 4, 7));
    assert!(!within(u64::MAX, u64::MAX - 15, 272));
    assert!(ggml_type(8, "t").is_ok());
    assert!(ggml_type(4, "t").is_err());
    assert!(ggml_type(u64::MAX, "t").is_err());
    assert_eq!(rows_bytes(types::Q8_0, 64, 3, "t"), Ok(3 * 68));
    assert!(rows_bytes(types::Q8_0, 33, 1, "t").is_err());
    assert!(rows_bytes(types::F32, 1 << 62, 8, "t").is_err());
}
