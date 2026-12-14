use super::*;

#[test]
fn takes_the_layer_projections_only() {
    for name in [
        "blk.0.attn_q.weight",
        "blk.3.attn_output.weight",
        "blk.12.attn_qkv.weight",
        "blk.12.attn_gate.weight",
        "blk.12.ssm_out.weight",
        "blk.47.ffn_down_shexp.weight",
    ] {
        assert!(takes(name), "{name}");
    }
    for name in [
        "blk.0.attn_q.scale",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
        "blk.0.hc_attn_down.weight",
        "blk.0.ple_key.weight",
        "blk.0.indexer.q_proj.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.x.attn_q.weight",
        "blk..attn_q.weight",
        "output.weight",
        "token_embd.weight",
    ] {
        assert!(!takes(name), "{name}");
    }
}

/// GLM-5.3-Flash's projections (#1382): the MLA query / latent projections and the dense FFN
/// get copies; its per-head `k_b` / `v_b`, indexer, KDA gates and router do not.
#[test]
fn takes_glm_projections() {
    for name in [
        "blk.3.attn_q_a.weight",
        "blk.3.attn_q_b.weight",
        "blk.3.attn_kv_a_mqa.weight",
        "blk.3.attn_output.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.7.ffn_up_shexp.weight",
    ] {
        assert!(takes(name), "{name}");
    }
    for name in [
        "blk.3.attn_k_b.weight",
        "blk.3.attn_v_b.weight",
        "blk.3.indexer.attn_q_b.weight",
        "blk.3.indexer.attn_k.weight",
        "blk.3.indexer_compressor_gate.weight",
        "blk.0.ssm_f_a.weight",
        "blk.0.ssm_g_b.weight",
        "blk.0.ssm_beta.weight",
        "blk.7.ffn_gate_inp.weight",
        "blk.7.ffn_gate_exps.weight",
        "blk.3.attn_q_a_norm.weight",
        "blk.45.nextn.eh_proj.weight",
    ] {
        assert!(!takes(name), "{name}");
    }
    assert!(takes_trunk("blk.44.attn_q_b.weight", 45));
    assert!(!takes_trunk("blk.45.attn_q_b.weight", 45));
}

/// Copies stop at the model's own layers: the MTP layer after them keeps BF16.
#[test]
fn the_mtp_layer_gets_no_copy() {
    assert_eq!(layer("blk.47.attn_q.weight"), Some(47));
    assert_eq!(layer("blk.x.attn_q.weight"), None);
    assert_eq!(layer("output.weight"), None);
    for name in [
        "blk.0.attn_q.weight",
        "blk.47.attn_v.weight",
        "blk.47.ffn_down_shexp.weight",
    ] {
        assert!(takes_trunk(name, 48), "{name}");
    }
    for name in [
        "blk.48.attn_q.weight",
        "blk.48.attn_gate.weight",
        "blk.48.attn_output.weight",
        "blk.48.ffn_gate_shexp.weight",
        "blk.48.ffn_up_shexp.weight",
        "blk.48.ffn_down_shexp.weight",
        "blk.48.nextn.eh_proj.weight",
        "blk.0.ssm_alpha.weight",
    ] {
        assert!(!takes_trunk(name, 48), "{name}");
    }
    assert!(
        takes("blk.48.attn_q.weight"),
        "a projection, of the MTP layer"
    );
}

/// The fast conversion has the reference's bits: every E4M3 value, every midpoint between
/// neighbours (ties to even) and its two F32 neighbours, and a sweep of F32 bit patterns.
#[test]
fn e4m3_matches_the_reference() {
    use crate::model::fp8::{e4m3_to_f32, f32_to_e4m3};
    let check = |x: f32| assert_eq!(e4m3(x), f32_to_e4m3(x), "{x:e} ({:#010x})", x.to_bits());
    let values: Vec<f32> = (0u8..0x7f).map(e4m3_to_f32).collect();
    for w in values.windows(2) {
        let mid = (w[0] + w[1]) / 2.0;
        for x in [
            w[0],
            mid,
            f32::from_bits(mid.to_bits() - 1),
            f32::from_bits(mid.to_bits() + 1),
        ] {
            check(x);
            check(-x);
        }
    }
    for x in [
        0.0,
        -0.0,
        448.0,
        449.0,
        463.9,
        464.0,
        1e9,
        f32::INFINITY,
        1e-30,
    ] {
        check(x);
        check(-x);
    }
    assert_eq!(e4m3(f32::NAN), 0x7f);
    let mut bits = 0u32;
    while bits < 0x7f80_0000 {
        let x = f32::from_bits(bits);
        check(x);
        check(-x);
        bits += 0x1357;
    }
}

#[test]
fn rows_scale_by_their_largest_magnitude() {
    let row = [0.5f32, -3.5, 1.0e-3, 0.0, 2.0, -7.0e-6, 3.25, -0.125];
    let s = row_scale(&row).unwrap();
    assert_eq!(s, 3.5 / 448.0);
    let mut codes = [0u8; 8];
    quantize_row(&row, s, &mut codes);
    // The largest magnitude is the largest code.
    assert_eq!(codes[1], 0x80 | 0x7e);
    for (&c, &v) in codes.iter().zip(&row) {
        assert_eq!(c, crate::model::fp8::f32_to_e4m3(v / s));
        // Dequantized within half a step of 3 mantissa bits (or of the subnormal step).
        let back = crate::model::fp8::e4m3_to_f32(c) * s;
        let tol = (v.abs() / 16.0).max(s * 2f32.powi(-10));
        assert!((back - v).abs() <= tol, "{v} -> {back}");
    }
    assert_eq!(row_scale(&[0.0; 4]).unwrap(), 1.0);
    assert!(row_scale(&[1.0, f32::NAN]).is_err());
    assert!(row_scale(&[f32::INFINITY]).is_err());
}

/// A run's copies are stored together in run order at its first member's place; the others
/// alone, in load order.
#[test]
fn copies_group_by_run() {
    let names = [
        "blk.0.attn_k.weight",
        "blk.0.attn_output.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.attn_v.weight",
        "blk.1.attn_qkv.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
    ];
    let input = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.to_string(), vec![64, i as u64 + 1]))
        .collect();
    let groups: Vec<Vec<String>> = store_groups(input)
        .into_iter()
        .map(|g| g.into_iter().map(|(n, _)| n).collect())
        .collect();
    let want: Vec<Vec<&str>> = vec![
        vec![
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
        ],
        vec!["blk.0.attn_output.weight"],
        vec!["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"],
        vec!["blk.1.attn_qkv.weight"],
        vec!["blk.1.ffn_up_shexp.weight"],
        vec!["blk.0.ffn_down_shexp.weight"],
    ];
    assert_eq!(groups, want);
    // Shapes travel with their names.
    let one = store_groups(vec![("blk.3.attn_v.weight".into(), vec![64, 7])]);
    assert_eq!(
        one,
        vec![vec![("blk.3.attn_v.weight".to_string(), vec![64, 7])]]
    );
}

#[test]
fn prompt_reads_leave_every_original_out() {
    let listed: Vec<String> = [
        "blk.0.attn_q.weight",
        "blk.0.ssm_out.weight",
        "blk.1.ffn_up_shexp.weight",
    ]
    .map(String::from)
    .to_vec();
    let size = |n: &str| match n {
        "blk.0.attn_q.weight" => Some(4096),
        "blk.0.ssm_out.weight" => Some(1024),
        // Left out already (another machine's layer) or not in the file.
        _ => None,
    };
    assert_eq!(
        left_out(&listed, false, size),
        (Vec::new(), 0),
        "decode-only copies"
    );
    let (names, bytes) = left_out(&listed, true, size);
    assert_eq!(names, &listed[..2]);
    assert_eq!(bytes, 5120);
    assert_eq!(left_out(&[], true, size), (Vec::new(), 0), "no copies");
}

/// `--head-fp8` (#1375): the head is not one of the projections (its copy is not listed under
/// [`KEY`], so `--dense-fp8-prompt` never leaves the BF16 head out), and its copy is named as a
/// projection's.
#[test]
fn the_head_copy_is_named_apart_from_the_projections() {
    assert!(!takes(HEAD));
    assert!(!takes_trunk(HEAD, 40));
    assert_eq!(
        copy_names(HEAD),
        (
            "output.fp8.weight".to_string(),
            "output.fp8.scale".to_string()
        )
    );
    let size = |_: &str| Some(1u64);
    let (names, _) = left_out(&["blk.0.attn_q.weight".to_string()], true, size);
    assert!(!names.iter().any(|n| n == HEAD));
}

/// `--hc-fp8` (#1375): the mixers' down and up matrices of the model's own layers and the final
/// mixer, not their norms or inject weights, the MTP layer's mixers or its head mixer; and none
/// of them is a projection (their copies are not listed under [`KEY`]).
#[test]
fn mixer_copies_are_the_trunk_mixers_down_and_up() {
    for name in [
        "blk.0.hc_attn_down.weight",
        "blk.0.hc_attn_up.weight",
        "blk.39.hc_ffn_down.weight",
        "blk.39.hc_ffn_up.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
    ] {
        assert!(takes_mixer(name, 40), "{name}");
        assert!(!takes(name), "{name}");
    }
    for name in [
        "blk.0.hc_attn_norm.weight",
        "blk.0.hc_attn_inject.weight",
        "blk.0.hc_ffn_down.scale",
        "blk.40.hc_attn_down.weight",
        "blk.40.nextn.hc_head_down.weight",
        "output_hc_norm.weight",
        "output.weight",
        "blk.0.attn_q.weight",
        "blk.x.hc_attn_down.weight",
    ] {
        assert!(!takes_mixer(name, 40), "{name}");
    }
    assert_eq!(
        copy_names("blk.3.hc_ffn_up.weight"),
        (
            "blk.3.hc_ffn_up.fp8.weight".to_string(),
            "blk.3.hc_ffn_up.fp8.scale".to_string()
        )
    );
}
