//! The decode and verify step buffers the expert cache leaves room for (#371): with paged
//! sparse attention a batch's buffers grow with the context its sequences read, so the engine
//! measures the corners of the pool (`fit::corners`): a full batch sharing it, and one sequence
//! alone at its end. The larger of the two bounds every batch within the pool, however the
//! context is split among its sequences. (One long sequence can need more than the full batch:
//! a GB10 measures 1,222,272 bytes against 945,024 for the one-token decode step.) Fails on a
//! GB10 for now: one sequence at half the pool beside 7 short ones needs 1,251,712 bytes, above
//! both corners (#1381).
//!
//! `cargo test --release --features cuda --test step_buffers_cuda -- --ignored --nocapture`

#![cfg(feature = "cuda")]

use legion::ggml::{DeviceKind, device_by_kind};
use legion::gguf::GgufFile;
use legion::model::core::{Executor, Model, StepPart};

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_batch_sharing_the_pool_bounds_every_split() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny-qwen4exp.gguf");
    legion::model::qwen4::tiny::write_cuda_indexer(&path, None, 3).unwrap();
    let dev = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU");
    let model = Model::load(&GgufFile::open(&path).unwrap(), |_| dev.buffer_type()).unwrap();
    let (seqs, pool_tokens) = (8usize, 8192usize);
    let mut e = Executor::new(model, dev.init().unwrap(), pool_tokens / 64, seqs, 0).unwrap();
    e.set_max_seq_tokens(pool_tokens);
    e.enable_spec(3).unwrap();
    assert!(
        e.steps_paged(),
        "the tiny qwen4exp should page its sparse attention on CUDA"
    );
    for (n_tok, verify) in [(1, false), (3, true)] {
        let part = |n_seqs, n_past| StepPart {
            n_seqs,
            n_tok,
            n_past,
            verify,
        };
        let shared = e
            .measure_groups(&[part(seqs, pool_tokens / seqs - n_tok)])
            .unwrap();
        let alone = e.measure_groups(&[part(1, pool_tokens - n_tok)]).unwrap();
        let bound: Vec<usize> = shared.iter().zip(&alone).map(|(a, b)| *a.max(b)).collect();
        for split in [
            vec![
                part(1, pool_tokens / 2),
                part(seqs - 1, pool_tokens / (2 * seqs)),
            ],
            vec![part(2, pool_tokens / 4), part(seqs - 2, 64)],
        ] {
            let got = e.measure_groups(&split).unwrap();
            for (s, (g, b)) in got.iter().zip(&bound).enumerate() {
                assert!(
                    g <= b,
                    "{n_tok} tokens, stage {s}: a split needs {g} bytes, the corners {b}"
                );
            }
        }
    }
}
