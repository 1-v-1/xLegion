//! The ops' launch rules against ggml-cuda's mmvq tables (mmvq.cu: calc_nwarps,
//! should_use_small_k, should_halve_iters).

use super::*;

#[test]
fn on_by_default() {
    assert!(on());
}

/// One column on a GB10: 8 warps where the wider CTA halves the K loop with at most an eighth of
/// it idle, else 4; elsewhere always 4.
#[test]
fn warps_follow_ggml_gb10_table() {
    // (blocks per row, GB10 warps): Qwen4-35B-A3B's mixer down rows (8192 values), 2560, 9216,
    // 10240 values.
    for (blocks, gb10) in [
        (256, 8),
        (80, 4),
        (96, 4),
        (288, 8),
        (320, 8),
        (32, 4),
        (64, 8),
    ] {
        assert_eq!(ggml_warps(blocks, true), gb10, "{blocks} blocks");
        assert_eq!(ggml_warps(blocks, false), 4, "{blocks} blocks");
    }
}

/// ggml's small-K variant: rows of fewer blocks than its 4 warps take in one K step (the up rows
/// of a rank of 256, 8 blocks), never the down rows.
#[test]
fn small_k_is_ggml_rule() {
    assert!(ggml_small_k(8));
    assert!(ggml_small_k(31));
    assert!(!ggml_small_k(32));
    assert!(!ggml_small_k(256));
}

/// The kernels' limits: a rank of up to [`UP_MAX_BLOCKS`] blocks is ggml's small-K width.
#[test]
fn up_width_is_small_k() {
    assert!(ggml_small_k(UP_MAX_BLOCKS));
    assert_eq!(HC, 4);
}

/// The reference SiLU is ggml's `silu(scale · x)`.
#[test]
fn lo_act_is_scaled_silu() {
    assert_eq!(lo_act(0.0, 0.25), 0.0);
    let v = lo_act(8.0, 0.25);
    assert!((v - 2.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
}

/// 2-8 columns: ggml's generic table (4 warps up to 4 columns, 2 above), whatever the GPU.
#[test]
fn warps_at_more_columns_follow_ggml_generic_table() {
    for gb10 in [true, false] {
        assert_eq!(ggml_warps_n(1, 256, gb10), ggml_warps(256, gb10));
        for n in 2..=4 {
            assert_eq!(ggml_warps_n(n, 256, gb10), 4, "{n} columns");
        }
        for n in 5..=MAX_TOKENS {
            assert_eq!(ggml_warps_n(n, 256, gb10), 2, "{n} columns");
        }
    }
}

/// The down shapes taken: Qwen4-35B-A3B's merged down + inject (8192 x 260) at 1-8 tokens, not 9;
/// odd row counts only at one column (ggml's two rows a CTA above).
#[test]
fn down_shapes() {
    let ctx = Context::new(16, 16);
    let merged = ctx.new_tensor(types::Q8_0, &[8192, 260]);
    let odd = ctx.new_tensor(types::Q8_0, &[8192, 259]);
    let f32w = ctx.new_tensor(types::F32, &[8192, 260]);
    for n in 1..=MAX_TOKENS {
        assert!(down_shape(merged, 256, 8192, n, true), "{n} tokens");
        assert_eq!(down_shape(odd, 256, 8192, n, true), n == 1, "{n} tokens");
    }
    assert!(!down_shape(merged, 256, 8192, 9, true));
    assert!(!down_shape(merged, 261, 8192, 1, true));
    assert!(!down_shape(f32w, 256, 8192, 1, true));
    // The up rows' width (8 blocks) is ggml's small-K variant: never a down shape.
    let up = ctx.new_tensor(types::Q8_0, &[256, 8192]);
    assert!(!down_shape(up, 0, 256, 1, true));
}

/// The GB10 rule goes by the weight's own device: on a mixed box only the GB10's weights take
/// the ops; a weight on no CUDA device, or on one that cannot be asked, keeps ggml's matvecs.
#[test]
fn gb10_is_the_weights_device() {
    let cc = |d| crate::hw::per_device::test_cc(d).map(|(major, minor)| 10 * major + minor);
    assert!(gb10_by(Some(0), cc));
    for dev in [Some(1), Some(2), Some(3), Some(4), Some(9), None] {
        assert!(!gb10_by(dev, cc), "{dev:?}");
    }
}

/// The ops run by default on a GB10, an RTX 40 and a V100 (ggml's GB10, generic and Turing mmvq
/// tables, where their bits were checked), nowhere else.
#[test]
fn devices_taken() {
    assert!(cc_takes(121));
    assert!(cc_takes(89));
    assert!(cc_takes(70));
    for cc in [75, 80, 86, 90, 100, 120] {
        assert!(!cc_takes(cc), "{cc}");
    }
}

/// Which weights take the ops goes by their own device too: on a mixed box the GB10's, the
/// RTX 40's and the V100's, not an A100's or another 12.x GPU's, nor a weight on no device.
#[test]
fn taking_gpu_is_the_weights_device() {
    let cc = |d| crate::hw::per_device::test_cc(d).map(|(major, minor)| 10 * major + minor);
    assert!(takes_by(Some(0), cc));
    assert!(takes_by(Some(1), cc));
    assert!(takes_by(Some(2), cc));
    for dev in [Some(3), Some(4), Some(9), None] {
        assert!(!takes_by(dev, cc), "{dev:?}");
    }
}

/// A V100 takes as many columns as ggml runs a Q8_0 matmul on mmvq there (3; MMQ above), the
/// others up to [`MAX_TOKENS`]; the bound goes by the weight's own device.
#[test]
fn columns_by_device() {
    assert_eq!(cc_max_tokens(70), VOLTA_MAX_TOKENS);
    assert_eq!(cc_max_tokens(89), MAX_TOKENS);
    assert_eq!(cc_max_tokens(121), MAX_TOKENS);
    let cc = |d| crate::hw::per_device::test_cc(d).map(|(major, minor)| 10 * major + minor);
    for n in 1..=MAX_TOKENS {
        assert!(cols_by(Some(0), cc, n), "{n}");
        assert!(cols_by(Some(1), cc, n), "{n}");
        assert_eq!(cols_by(Some(2), cc, n), n <= VOLTA_MAX_TOKENS, "{n}");
    }
    assert!(!cols_by(Some(0), cc, 0));
    assert!(!cols_by(Some(0), cc, MAX_TOKENS + 1));
    assert!(!cols_by(None, cc, 1));
}
