use std::collections::HashMap;

use super::*;
use crate::cpu::gpu_exact::{f16_to_f32, f32_to_f16};
use crate::ggml::Backend;
use tiny::Form;

const SEED: u64 = 11;

fn tiny_gguf(dir: &tempfile::TempDir, form: Form) -> GgufFile {
    let path = dir.path().join(format!("tiny-{form:?}.gguf"));
    tiny::write_gguf(&path, SEED, form).unwrap();
    GgufFile::open(&path).unwrap()
}

fn backend() -> Backend {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    b
}

fn prompt() -> Vec<u32> {
    (0..29).map(|i| (i * 37 + 11) % 250).collect()
}

/// The largest `|a - b|`; a NaN on either side is infinitely far.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            if x.is_nan() || y.is_nan() {
                f32::INFINITY
            } else if x == y {
                0.0
            } else {
                (x - y).abs()
            }
        })
        .fold(0.0, f32::max)
}

fn scale_of(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |a, x| a.max(x.abs()))
}

fn logits(g: &GgufFile, p: &[u32]) -> Vec<f32> {
    let mut b = backend();
    let m = Model::load(g, |_| b.buffer_type()).unwrap();
    m.prompt_logits_all(&mut b, p).unwrap()
}

// ---- hyperparameters and the loop ----

#[test]
fn glm54_slots_map_to_their_blocks() {
    // GLM-5.4 as published: 78 blocks, 27-54 twice.
    let p = GlmDsaParams {
        n_phys: 78,
        looped: Some(GlmLoop::parse_arg("27:54:2").unwrap()),
        n_dense: 3,
        q_lora: 2048,
        kv_lora: 512,
        k_nope: 192,
        k_rot: 64,
        v_head: 256,
        rope_base: 1e6,
        top_k: 2048,
        weights_norm: true,
        weights_scale: 2.5,
    };
    assert_eq!(p.n_slots(), 106);
    for (il, ip, pass) in [
        (0, 0, 0),
        (26, 26, 0),
        (27, 27, 0),
        (54, 54, 0),
        (55, 27, 1),
        (82, 54, 1),
        (83, 55, 0),
        (105, 77, 0),
    ] {
        assert_eq!((p.phys(il), p.pass_of(il)), (ip, pass), "slot {il}");
    }
    let plain = GlmDsaParams { looped: None, ..p };
    assert_eq!(plain.n_slots(), 78);
    assert!((0..78).all(|il| plain.phys(il) == il && plain.pass_of(il) == 0));
}

#[test]
fn loop_arguments_parse() {
    assert_eq!(
        GlmLoop::parse_arg("27:54:2").unwrap(),
        GlmLoop {
            start: 27,
            end: 55,
            count: 2
        }
    );
    assert_eq!(GlmLoop::parse_arg(" 3 : 3 : 1 ").unwrap().end, 4);
    for bad in ["27:54", "27:54:2:1", "54:27:2", "27:54:0", "a:54:2", ""] {
        assert!(GlmLoop::parse_arg(bad).is_err(), "{bad}");
    }
}

#[test]
fn glm54_names_are_recognized() {
    for n in [
        "GLM-5.4",
        "zai-org/GLM-5.4-FP8",
        "glm_5.4",
        "GLM5.4",
        "tiny-GLM-5.4",
    ] {
        assert!(named_glm54(n), "{n}");
    }
    for n in ["GLM-5", "GLM-5.1", "glm-4.5", "tiny-GLM-5"] {
        assert!(!named_glm54(n), "{n}");
    }
}

#[test]
fn tiny_forms_parse() {
    let dir = tempfile::tempdir().unwrap();
    let hp = |form| Hparams::from_gguf(&tiny_gguf(&dir, form)).unwrap();
    let plain = hp(Form::Plain);
    assert_eq!(plain.arch.name(), ARCH);
    assert_eq!(plain.n_layer, tiny::N_PHYS);
    assert_eq!(plain.head_dim, tiny::KV_LORA + tiny::K_ROT);
    assert_eq!(plain.n_head_kv, 1);
    assert_eq!(params(&plain).unwrap().looped, None);
    let looped = hp(Form::Looped);
    let p = params(&looped).unwrap();
    assert_eq!(p.looped, Some(tiny::LOOP));
    assert_eq!(looped.n_layer, 8);
    let phys: Vec<usize> = (0..looped.n_layer).map(|il| p.phys(il)).collect();
    assert_eq!(phys, tiny::block_layers(Form::Unrolled));
    // Every slot an attention layer with a cache of its own.
    assert!((0..looped.n_layer).all(|il| looped.is_attention(il)));
    let unrolled = hp(Form::Unrolled);
    assert_eq!(unrolled.n_layer, 8);
    assert_eq!(params(&unrolled).unwrap().looped, None);
}

#[test]
fn glm54_needs_its_loop() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir, Form::NamedNoLoop);
    let e = parse_with(&g, None).unwrap_err().to_string();
    assert!(e.contains("--glm-loop"), "{e}");
    // The override gives it; a count of 1 runs the plain stack.
    let hp = parse_with(&g, Some(tiny::LOOP)).unwrap();
    assert_eq!(hp.n_layer, 8);
    let one = GlmLoop {
        count: 1,
        ..tiny::LOOP
    };
    assert_eq!(parse_with(&g, Some(one)).unwrap().n_layer, tiny::N_PHYS);
    // An override past the blocks is refused.
    let past = GlmLoop {
        start: 4,
        end: 9,
        count: 2,
    };
    assert!(parse_with(&g, Some(past)).is_err());
    // The override also replaces a checkpoint's own loop.
    let looped = tiny_gguf(&dir, Form::Looped);
    let three = GlmLoop {
        count: 3,
        ..tiny::LOOP
    };
    assert_eq!(parse_with(&looped, Some(three)).unwrap().n_layer, 10);
}

#[test]
fn context_is_capped_at_the_indexer_budget() {
    let dir = tempfile::tempdir().unwrap();
    let hp = Hparams::from_gguf(&tiny_gguf(&dir, Form::Plain)).unwrap();
    assert_eq!(hp.n_ctx_train as u32, tiny::CTX.min(tiny::TOP_K));
}

// ---- a plain Rust forward pass (MLA without absorption) ----

type Act = Vec<Vec<f32>>;

struct Weights(HashMap<String, tiny::HfTensor>);

impl Weights {
    fn new(seed: u64) -> Self {
        Self(
            tiny::hf_tensors(seed)
                .into_iter()
                .map(|t| (t.name.clone(), t))
                .collect(),
        )
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.0[name].values
    }

    fn layer(&self, il: usize, name: &str) -> &[f32] {
        self.get(&format!("model.layers.{il}.{name}"))
    }
}

/// `w @ x` for `w` row-major `[out, in]`.
fn mv(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + tiny::RMS_EPS as f64).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, g)| (*v as f64 * s) as f32 * g)
        .collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn f16(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

/// Adjacent pairs `(2i, 2i + 1)` of `x` rotated by `pos / base^(2i / len)`.
fn rope(x: &mut [f32], pos: usize) {
    let d = x.len();
    for i in 0..d / 2 {
        let f = 1.0 / tiny::ROPE_BASE.powf((2 * i) as f32 / d as f32);
        let (s, c) = (pos as f32 * f).sin_cos();
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

fn swiglu(w: &Weights, il: usize, pre: &str, x: &[f32]) -> Vec<f32> {
    let g = mv(w.layer(il, &format!("{pre}gate_proj.weight")), x);
    let u = mv(w.layer(il, &format!("{pre}up_proj.weight")), x);
    let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
    mv(w.layer(il, &format!("{pre}down_proj.weight")), &a)
}

fn moe(w: &Weights, il: usize, x: &[f32]) -> Vec<f32> {
    let ne = tiny::N_EXPERT as usize;
    let s: Vec<f32> = mv(w.layer(il, "mlp.gate.weight"), x)
        .into_iter()
        .map(sigmoid)
        .collect();
    let bias = w.layer(il, "mlp.gate.e_score_correction_bias");
    let mut order: Vec<usize> = (0..ne).collect();
    // Highest biased score first, ties to the lower id.
    order.sort_by(|&a, &b| {
        (s[b] + bias[b])
            .total_cmp(&(s[a] + bias[a]))
            .then(a.cmp(&b))
    });
    let picked = &order[..tiny::N_USED as usize];
    let sum: f32 = picked.iter().map(|&e| s[e]).sum();
    let mut y = swiglu(w, il, "mlp.shared_experts.", x);
    let mut routed = vec![0f32; x.len()];
    for &e in picked {
        let wt = s[e] / sum.max(6.103_515_6e-5) * tiny::WEIGHTS_SCALE;
        let o = swiglu(w, il, &format!("mlp.experts.{e}."), x);
        for (r, v) in routed.iter_mut().zip(o) {
            *r += wt * v;
        }
    }
    for (a, r) in y.iter_mut().zip(routed) {
        *a += r;
    }
    y
}

/// Block `ip`'s MLA over the normed inputs `h` of the whole prompt, the latents and rotated
/// keys rounded to F16 as the cache keeps them.
fn attention(w: &Weights, ip: usize, h: &Act) -> Act {
    let (nh, kn, kr, kl, dv) = (
        tiny::N_HEAD as usize,
        tiny::K_NOPE as usize,
        tiny::K_ROT as usize,
        tiny::KV_LORA as usize,
        tiny::V_HEAD as usize,
    );
    let dq = kn + kr;
    let a = |s: &str| w.layer(ip, &format!("self_attn.{s}"));
    let kvb = a("kv_b_proj.weight");
    // Per position: queries [nh][dq], keys [nh][dq], values [nh][dv].
    let mut qs = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    for (t, x) in h.iter().enumerate() {
        let qa = rms(&mv(a("q_a_proj.weight"), x), a("q_a_layernorm.weight"));
        let mut q = mv(a("q_b_proj.weight"), &qa);
        for hd in 0..nh {
            rope(&mut q[hd * dq + kn..(hd + 1) * dq], t);
        }
        let kv = mv(a("kv_a_proj_with_mqa.weight"), x);
        let c: Vec<f32> = rms(&kv[..kl], a("kv_a_layernorm.weight"))
            .into_iter()
            .map(f16)
            .collect();
        let mut kpe = kv[kl..].to_vec();
        rope(&mut kpe, t);
        let kpe: Vec<f32> = kpe.into_iter().map(f16).collect();
        let full = mv(kvb, &c);
        let mut k = Vec::new();
        let mut v = Vec::new();
        for hd in 0..nh {
            let row = &full[hd * (kn + dv)..(hd + 1) * (kn + dv)];
            k.extend_from_slice(&row[..kn]);
            k.extend_from_slice(&kpe);
            v.extend_from_slice(&row[kn..]);
        }
        qs.push(q);
        ks.push(k);
        vs.push(v);
    }
    let scale = 1.0 / (dq as f32).sqrt();
    (0..h.len())
        .map(|t| {
            let mut o = vec![0f32; nh * dv];
            for hd in 0..nh {
                let q = &qs[t][hd * dq..(hd + 1) * dq];
                let sc: Vec<f32> = (0..=t)
                    .map(|s| {
                        let k = &ks[s][hd * dq..(hd + 1) * dq];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for (s, p) in e.iter().enumerate() {
                    for (j, ov) in o[hd * dv..(hd + 1) * dv].iter_mut().enumerate() {
                        *ov += p / z * vs[s][hd * dv + j];
                    }
                }
            }
            mv(a("o_proj.weight"), &o)
        })
        .collect()
}

/// Every position's logits of `tokens`, the slots running the blocks `blocks` in order.
fn reference(w: &Weights, blocks: &[usize], tokens: &[u32]) -> Vec<f32> {
    let e = tiny::E as usize;
    let embd = w.get("model.embed_tokens.weight");
    let mut x: Act = tokens
        .iter()
        .map(|&t| embd[t as usize * e..(t as usize + 1) * e].to_vec())
        .collect();
    for &ip in blocks {
        let h: Act = x
            .iter()
            .map(|v| rms(v, w.layer(ip, "input_layernorm.weight")))
            .collect();
        let a = attention(w, ip, &h);
        for (v, a) in x.iter_mut().zip(a) {
            v.iter_mut().zip(a).for_each(|(v, a)| *v += a);
        }
        for v in x.iter_mut() {
            let hn = rms(v, w.layer(ip, "post_attention_layernorm.weight"));
            let f = if ip < tiny::N_DENSE {
                swiglu(w, ip, "mlp.", &hn)
            } else {
                moe(w, ip, &hn)
            };
            v.iter_mut().zip(f).for_each(|(v, f)| *v += f);
        }
    }
    let norm = w.get("model.norm.weight");
    let head = w.get("lm_head.weight");
    x.iter().flat_map(|v| mv(head, &rms(v, norm))).collect()
}

#[test]
fn tiny_matches_the_reference() {
    let dir = tempfile::tempdir().unwrap();
    let p = prompt();
    let w = Weights::new(SEED);
    for form in [Form::Plain, Form::Looped] {
        let got = logits(&tiny_gguf(&dir, form), &p);
        let blocks = match form {
            Form::Looped => tiny::block_layers(Form::Unrolled),
            _ => tiny::block_layers(Form::Plain),
        };
        let want = reference(&w, &blocks, &p);
        let scale = scale_of(&want);
        assert!(scale > 0.1, "logits of a real computation ({scale})");
        let d = max_diff(&got, &want);
        assert!(
            d <= 2e-3 * scale,
            "{form:?}: the graph against the reference: {d} of {scale}"
        );
    }
}

/// GLM-5.4's looped blocks give exactly the logits of the same stack with the loop written
/// out as blocks of their own: each pass its own cache, the same weights.
#[test]
fn looped_equals_unrolled() {
    let dir = tempfile::tempdir().unwrap();
    let p = prompt();
    let looped = logits(&tiny_gguf(&dir, Form::Looped), &p);
    assert_eq!(looped, logits(&tiny_gguf(&dir, Form::Unrolled), &p));
    // And the loop matters.
    assert!(max_diff(&looped, &logits(&tiny_gguf(&dir, Form::Plain), &p)) > 1e-3);
}

/// One prompt, the same prompt in chunks and token by token: the same logits up to rounding,
/// with every slot's cache carried between steps.
#[test]
fn tiny_runs_the_same_in_any_chunking() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir, Form::Looped);
    let mut b = backend();
    let m = Model::load(&g, |_| b.buffer_type()).unwrap();
    let p = prompt();
    let once = m.prompt_logits_all(&mut b, &p).unwrap();
    assert!(once.iter().all(|v| v.is_finite()));
    let tol = 2e-4 * scale_of(&once);
    for chunks in [&[11usize, 7, 5][..], &[1][..]] {
        let mut st = m.new_state(b.buffer_type(), 256).unwrap();
        let mut alloc = None;
        let mut out = Vec::new();
        let mut at = 0;
        for &c in chunks {
            out.extend(
                m.forward(&mut b, &mut alloc, &mut st, &p[at..at + c], true)
                    .unwrap(),
            );
            at += c;
        }
        for &t in &p[at..] {
            out.extend(m.forward(&mut b, &mut alloc, &mut st, &[t], true).unwrap());
        }
        let d = max_diff(&once, &out);
        assert!(d <= tol, "chunks {chunks:?}: {d} > {tol}");
    }
}

/// The safetensors checkpoint (GLM-5.4's loop in its config) opens as the looped GGUF, bit for
/// bit in the logits.
#[test]
fn checkpoint_opens_as_the_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt = dir.path().join("tiny-GLM-5.4");
    std::fs::create_dir(&ckpt).unwrap();
    tiny::write_hf(&ckpt, SEED, true).unwrap();
    let g = GgufFile::open(&ckpt).unwrap();
    assert_eq!(g.architecture().as_deref(), Some(ARCH));
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!(params(&hp).unwrap().looped, Some(tiny::LOOP));
    let p = prompt();
    assert_eq!(logits(&g, &p), logits(&tiny_gguf(&dir, Form::Looped), &p));
    // Without the loop keys, the checkpoint (named GLM-5.4) is refused.
    let plain = dir.path().join("tiny-GLM-5.4-noloop");
    std::fs::create_dir(&plain).unwrap();
    tiny::write_hf(&plain, SEED, false).unwrap();
    let g = GgufFile::open(&plain).unwrap();
    assert!(parse_with(&g, None).is_err());
    assert_eq!(parse_with(&g, Some(tiny::LOOP)).unwrap().n_layer, 8);
}

/// `legion serve` input: the tiny GGUFs (GLM-5, GLM-5.4) and the GLM-5.4 checkpoint, written
/// to `glm-dsa-tiny` in the temporary directory. Not a check.
#[test]
#[ignore = "writes the tiny models for a serve run"]
fn write_tiny_files() {
    let dir = std::env::temp_dir().join("glm-dsa-tiny");
    std::fs::create_dir_all(&dir).unwrap();
    tiny::write_gguf(dir.join("tiny-glm5.gguf"), SEED, Form::Plain).unwrap();
    tiny::write_gguf(dir.join("tiny-glm54.gguf"), SEED, Form::Looped).unwrap();
    let ckpt = dir.join("tiny-GLM-5.4");
    std::fs::create_dir_all(&ckpt).unwrap();
    tiny::write_hf(&ckpt, SEED, true).unwrap();
    eprintln!("wrote {}", dir.display());
}

// ---- the GPU against the CPU ----

#[cfg(feature = "cuda")]
fn gpu_backend() -> Backend {
    use crate::ggml::{DeviceKind, device_by_kind};
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

/// The tiny models (plain and looped) on the GPU against the CPU: one prompt and token by
/// token. The ops' sums run in other orders on the GPU, and its prompt steps' matmuls take
/// F16 activations: logits to a tolerance (on a DGX Spark (GB10), one prompt is off by up to
/// 0.5% of the logit scale, token by token under 0.02%).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_tiny_matches_the_cpu() {
    let dir = tempfile::tempdir().unwrap();
    let p = prompt();
    for form in [Form::Plain, Form::Looped] {
        let g = tiny_gguf(&dir, form);
        let cpu = logits(&g, &p);
        let tol = 1e-2 * scale_of(&cpu);
        let mut gpu = gpu_backend();
        let m = Model::load(&g, |_| gpu.buffer_type()).unwrap();
        let once = m.prompt_logits_all(&mut gpu, &p).unwrap();
        let d = max_diff(&once, &cpu);
        eprintln!("{form:?}: one prompt on the GPU {d:.3e} (tolerance {tol:.3e})");
        assert!(d <= tol, "{form:?}: one prompt on the GPU: {d} > {tol}");
        let mut st = m.new_state(gpu.buffer_type(), 256).unwrap();
        let mut alloc = None;
        let mut steps = Vec::new();
        for &t in &p {
            steps.extend(
                m.forward(&mut gpu, &mut alloc, &mut st, &[t], true)
                    .unwrap(),
            );
        }
        let d = max_diff(&steps, &cpu);
        eprintln!("{form:?}: token by token on the GPU {d:.3e}");
        assert!(d <= tol, "{form:?}: token by token on the GPU: {d} > {tol}");
    }
}
