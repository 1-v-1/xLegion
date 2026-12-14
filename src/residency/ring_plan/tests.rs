use super::*;
use crate::ggml::types::{F16, Q8_0};

const M: usize = 1 << 20;

fn ring(bytes: usize, rings: usize) -> DeviceTensor {
    DeviceTensor {
        bytes,
        alloc: bytes,
        rings,
        hot: false,
    }
}

fn cache(ty: ffi::ggml_type, ne0: i64, rows: i64, heads: i64, rings: usize) -> PlanTensor {
    PlanTensor {
        ty,
        ne0,
        rows,
        heads,
        rings,
        hot: false,
    }
}

#[test]
fn ranges_go_ring_by_ring_after_the_hot_tensors() {
    // One GPU's share: tensor 0 is hot, 1 and 2 hold 4 rings each, 3 has no rings.
    let tensors = [
        DeviceTensor {
            hot: true,
            ..ring(8 * M, 4)
        },
        ring(8 * M, 4),
        ring(8 * M, 4),
        ring(M, 0),
    ];
    let r = ranges(&tensors, 256, 25 * M).unwrap();
    assert_eq!(
        r,
        vec![
            (0, 8 * M),
            (8 * M, 2 * M),
            (16 * M, 2 * M),
            (10 * M, 2 * M),
            (18 * M, 2 * M),
            (12 * M, 2 * M),
            (20 * M, 2 * M),
            (14 * M, 2 * M),
            (22 * M, 2 * M),
            (24 * M, M),
        ]
    );
}

#[test]
fn ranges_need_the_buffer_exactly() {
    let tensors = [ring(16 * M, 4), ring(16 * M, 4)];
    // Larger or smaller than the buffer: the plan describes some other layout.
    assert!(ranges(&tensors, 256, 16 * M).is_none());
    assert!(ranges(&tensors, 256, 33 * M).is_none());
    assert!(ranges(&tensors, 256, 32 * M).is_some());
    // A ring tensor that does not split evenly into its rings.
    assert!(ranges(&[ring(15, 4)], 1, 15).is_none());
}

#[test]
fn ranges_pack_tensors_at_the_alignment() {
    // The ring tensor starts at 256 (100 rounded up): its rings first, then the other.
    let r = ranges(&[ring(100, 0), ring(8 * 256, 2)], 256, 256 + 8 * 256).unwrap();
    assert_eq!(r, vec![(256, 1024), (1280, 1024), (0, 100)]);
    // Allocation padding moves the next tensor but is no ring's.
    let padded = DeviceTensor {
        alloc: 8 * 256 + 300,
        ..ring(8 * 256, 2)
    };
    let r = ranges(&[padded, ring(512, 1)], 256, 9 * 256 + 512 + 256).unwrap();
    assert_eq!(r, vec![(0, 1024), (2560, 512), (1024, 1024)]);
}

#[test]
fn on_device_splits_caches_by_heads_and_pads_quantized_rows() {
    let plan = RingPlan {
        tensors: vec![
            // 8 heads of 128: split over 2 GPUs, 512 values a row each.
            cache(F16, 1024, 64, 8, 4),
            // 1 head: whole on each GPU.
            cache(F16, 1024, 64, 1, 4),
            // q8_0, 256 values a row per GPU: ggml-cuda pads the tensor by 256 values' bytes.
            cache(Q8_0, 512, 64, 2, 0),
        ],
    };
    let d = on_device(&plan, 2).unwrap();
    assert_eq!((d[0].bytes, d[0].alloc), (512 * 2 * 64, 512 * 2 * 64));
    assert_eq!((d[1].bytes, d[1].alloc), (1024 * 2 * 64, 1024 * 2 * 64));
    assert_eq!(
        (d[2].bytes, d[2].alloc),
        (8 * 34 * 64, 8 * 34 * 64 + 8 * 34)
    );
    // One GPU: whole rows; q8_0 at 512 values needs no padding.
    let d = on_device(&plan, 1).unwrap();
    assert_eq!(d[0].bytes, 1024 * 2 * 64);
    assert_eq!(d[2].alloc, 16 * 34 * 64);
    // A split that leaves part of a quantization block: no plan.
    let odd = RingPlan {
        tensors: vec![cache(Q8_0, 64, 4, 4, 0)],
    };
    assert!(on_device(&odd, 4).is_none());
}

#[test]
fn granules_follow_the_ranges_while_the_budget_lasts() {
    let g = 2 * M;
    // Ring 0 of two tensors (3 MiB each, so ring 0 touches 2 granules each), a budget of 3.
    let r = vec![(0, 3 * M), (12 * M, 3 * M), (3 * M, 3 * M)];
    let v = granules(&r, 24 * M, g, 3 * g);
    assert_eq!(
        v,
        vec![
            true, true, false, false, false, false, true, false, false, false, false, false
        ]
    );
    // Shared granules count once: the third range's first granule is the first range's last.
    let v = granules(&r, 24 * M, g, 5 * g);
    assert_eq!(v.iter().filter(|&&x| x).count(), 5);
    assert!(v[0] && v[1] && v[2] && v[6] && v[7]);
    // No budget: all host; budget past the ranges: only the ranges.
    assert!(granules(&r, 24 * M, g, 0).iter().all(|&x| !x));
    assert_eq!(
        granules(&r, 24 * M, g, 100 * g)
            .iter()
            .filter(|&&x| x)
            .count(),
        5
    );
}

#[test]
fn runs_group_equal_granules() {
    assert_eq!(
        runs(&[true, true, false, true, false, false]),
        vec![(0, 2, true), (2, 1, false), (3, 1, true), (4, 2, false)]
    );
    assert!(runs(&[]).is_empty());
}

#[test]
fn the_plan_lives_with_its_scope_on_its_thread() {
    let plan = RingPlan {
        tensors: vec![cache(F16, 64, 2, 1, 2)],
    };
    let scope = set(plan.clone());
    assert_eq!(current(), Some(plan));
    // Another thread (another rank's pool) does not see it.
    assert_eq!(std::thread::spawn(current).join().unwrap(), None);
    drop(scope);
    assert_eq!(current(), None);
}
