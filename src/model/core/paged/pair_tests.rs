//! The warp-pair kernel at 1, 2 and 4 tokens a CTA (#1161) against `paged_prefill_mma`, bit for
//! bit: the edge cases of [`super::d512_bench::edges`] (verify groups of 2 to 16 tokens at key
//! lengths around 64-key tiles and pages, several sequences, windows, prompt chunks) with each
//! tokens-a-CTA forced for every group, and with the default's pick.

use super::d512_bench::edges;
use crate::ggml::{Backend, DeviceKind, device_by_kind};

fn gpu() -> Backend {
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

fn same_bits(kernel: &str) {
    let mut backend = gpu();
    let sms = crate::hw::per_device::sm_count(0).max(0) as usize;
    let (cases, _, total, differ) = edges(&mut backend, kernel, sms);
    assert!(total > 0 && cases > 0);
    assert_eq!(differ, 0, "{kernel}: {differ} of {total} values differ");
}

#[test]
#[ignore = "needs a GPU"]
fn one_token_a_cta_keeps_the_bits() {
    same_bits("pair1");
}

#[test]
#[ignore = "needs a GPU"]
fn two_tokens_a_cta_keep_the_bits() {
    same_bits("pair2");
}

#[test]
#[ignore = "needs a GPU"]
fn four_tokens_a_cta_keep_the_bits() {
    same_bits("pair");
}

#[test]
#[ignore = "needs a GPU"]
fn the_default_pick_keeps_the_bits() {
    same_bits("auto");
}
