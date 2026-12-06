use super::{
    KEEP_FREE, PROMPT_BUFFERS, fits, kept_as_reserved, prompt_buffers, shared, sharing, wanted,
};
use crate::ggml::DeviceKind;

#[test]
fn integrated_gpus_reserve_one_buffer_per_kept_graph() {
    for kept in 1..=3 {
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, false, false, kept, false),
            kept
        );
    }
}

#[test]
fn shared_buffers_reserve_one_per_kept_graph_up_to_two() {
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 3, true),
        2
    );
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 2, true),
        2
    );
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 1, true),
        1
    );
}

#[test]
fn only_one_stage_with_fresh_plans_shares() {
    assert!(sharing(true, true));
    assert!(!sharing(true, false));
    assert!(!sharing(false, true));
    assert!(!sharing(false, false));
}

#[test]
fn two_reserved_buffers_are_shared_where_sharing() {
    assert!(shared(true, PROMPT_BUFFERS));
    assert!(!shared(true, 1));
    assert!(!shared(true, 0));
    assert!(!shared(false, PROMPT_BUFFERS));
    assert!(!shared(false, 3));
}

#[test]
fn shared_buffers_charge_two_for_three_kept_graphs() {
    assert_eq!(prompt_buffers(3, true), 2);
    assert_eq!(prompt_buffers(2, true), 2);
    assert_eq!(prompt_buffers(1, true), 1);
    for kept in 1..=3 {
        assert_eq!(prompt_buffers(kept, false), kept);
    }
}

/// Where the fit charged two shared buffers and they did not form, the graphs keep no more
/// buffers of their own than it charged; anywhere else the fit's count stays.
#[test]
fn kept_graphs_match_the_buffers_the_fit_charged() {
    assert_eq!(kept_as_reserved(3, true, false), 2);
    assert_eq!(kept_as_reserved(2, true, false), 2);
    assert_eq!(kept_as_reserved(1, true, false), 1);
    for kept in 1..=3 {
        assert_eq!(kept_as_reserved(kept, true, true), kept);
        assert_eq!(kept_as_reserved(kept, false, false), kept);
        assert_eq!(kept_as_reserved(kept, false, true), kept);
        // Never more own buffers than the fit charged.
        let own = kept_as_reserved(kept, true, false);
        assert!(own <= prompt_buffers(kept, true));
    }
}

#[test]
fn off_meta_lent_and_other_devices_reserve_none() {
    for share in [false, true] {
        assert_eq!(
            wanted(false, DeviceKind::IntegratedGpu, false, false, 3, share),
            0
        );
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, true, false, 3, share),
            0
        );
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, false, true, 3, share),
            0
        );
        for kind in [
            DeviceKind::Gpu,
            DeviceKind::Cpu,
            DeviceKind::Accelerator,
            DeviceKind::Other,
        ] {
            assert_eq!(wanted(true, kind, false, false, 3, share), 0);
        }
    }
}

#[test]
fn a_buffer_must_leave_the_reserve_free() {
    let gib = 1usize << 30;
    assert!(fits(KEEP_FREE + 2 * gib, 2 * gib));
    assert!(!fits(KEEP_FREE + 2 * gib - 1, 2 * gib));
    assert!(!fits(KEEP_FREE, 1));
    assert!(!fits(0, gib));
}

#[test]
fn an_empty_measurement_reserves_nothing() {
    assert!(!fits(usize::MAX, 0));
}

#[test]
fn on_by_default() {
    assert!(super::enabled());
}

/// The charged cap (#836, after the lanes are left or a lend drops them) lowers the count kept
/// after a lend's restore, not the lend's own.
#[test]
fn charged_cap_spares_a_lent_count() {
    use super::super::kept_as_charged;
    // Not lent: both counts drop to the charged buffers.
    let (mut prompt, mut mixed) = (3, 3);
    kept_as_charged(&mut prompt, &mut mixed, false);
    assert_eq!((prompt, mixed), (PROMPT_BUFFERS, PROMPT_BUFFERS));
    // Lent: the lend's own count stays, the count after the restore drops.
    let (mut prompt, mut mixed) = (3, 1);
    kept_as_charged(&mut prompt, &mut mixed, true);
    assert_eq!((prompt, mixed), (PROMPT_BUFFERS, 1));
    // Already within the charge: unchanged.
    let (mut prompt, mut mixed) = (1, 1);
    kept_as_charged(&mut prompt, &mut mixed, false);
    assert_eq!((prompt, mixed), (1, 1));
}

/// On an executor (the tiny Gemma 4 on the CPU) whose prompt graphs share two lanes (#836):
/// once a stage leaves its lanes, as after one failed to grow, no kept graph holds either lane
/// (their memory is freed), the stage keeps as many prompt graphs as the KV fit charged shared
/// buffers for (two), each in a buffer of its own, never one beside a lane; the tokens are the
/// ones without lanes.
#[test]
fn leaving_the_lanes_keeps_no_more_buffers_than_charged() {
    use crate::ggml::{Backend, ComputeAllocator, SharedAllocator};
    use crate::model::core::{Attention, Executor, Group, Logits, Model, Placement, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::gemma4::tiny::write(&path, 3).unwrap();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let lens = [40, 25, 20, 15, 10];
    let run = |lanes: bool| -> (Vec<u32>, Vec<usize>) {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        let host = Backend::cpu().unwrap().buffer_type();
        let mut m = Model::load(&gguf, |info| match Model::placement(&info.name, false) {
            Placement::Host => host,
            Placement::Device => b.buffer_type(),
        })
        .unwrap();
        m.set_cell_gather(true);
        let mut exec = Executor::new(m, b, 8, 2, 0).unwrap();
        exec.set_attention(Attention::Gather);
        let held: Vec<SharedAllocator> = if lanes {
            let buft = exec.stages[0].backend.buffer_type();
            (0..PROMPT_BUFFERS)
                .map(|_| {
                    std::sync::Arc::new(std::sync::Mutex::new(
                        ComputeAllocator::new(buft).with_fresh_plans(true),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        exec.stages[0].lanes = held.clone();
        let blocks: Vec<u32> = (0..8).collect();
        let prompt: Vec<u32> = (0..120).map(|i| (i * 7 + 3) % 50).collect();
        let (mut out, mut kept) = (Vec::new(), Vec::new());
        let mut n_past = 0;
        for (i, len) in lens.into_iter().enumerate() {
            if lanes && i == 2 {
                // Both lanes hold a kept graph: leave them.
                let st = &exec.stages[0];
                assert!(
                    held.iter()
                        .all(|a| st.mixed.iter().any(|(_, g)| g.shares(a)))
                );
                // As `build_kept` leaves them: the cap comes with the leave, before the build
                // that left them could fail.
                let st = &mut exec.stages[0];
                super::super::leave_lanes(
                    &mut st.lanes,
                    &mut st.mixed,
                    &mut exec.prompt_kept,
                    &mut exec.mixed_kept,
                    exec.cache_lent,
                );
                assert_eq!(exec.mixed_kept, PROMPT_BUFFERS);
                assert!(exec.stages[0].lanes.is_empty());
                assert!(exec.stages[0].mixed.is_empty());
                assert!(held.iter().all(|a| std::sync::Arc::strong_count(a) == 1));
                assert_eq!(exec.prompt_graphs(), PROMPT_BUFFERS);
            }
            let toks = &prompt[n_past..n_past + len];
            let r = exec
                .step(&[Group {
                    slot: 0,
                    verify: false,
                    seqs: vec![SeqInput {
                        tokens: toks,
                        n_past,
                        blocks: &blocks,
                        ring: 0,
                        logits: Logits::Greedy,
                        media: None,
                    }],
                }])
                .unwrap();
            out.push(r.argmax[0]);
            let st = &exec.stages[0];
            if lanes && i >= 2 {
                assert!(
                    (st.mixed.iter()).all(|(_, g)| held.iter().all(|a| !g.shares(a))),
                    "a graph in a lane left"
                );
            }
            kept.push(st.mixed.len());
            n_past += len;
        }
        (out, kept)
    };
    let (plain, kept_plain) = run(false);
    let (left, kept_left) = run(true);
    assert_eq!(plain, left);
    assert_eq!(kept_plain, [1, 2, 3, 3, 3]);
    assert_eq!(kept_left, [1, 2, 1, 2, 2]);
}
