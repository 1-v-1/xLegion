//! `--dense-fp8`: FP8 E4M3 copies of a Qwen3.8-Flash-Next (`qwen4_exp`) checkpoint's BF16 dense
//! projections, made as they load, which decode-sized steps (decode and verify, up to 64
//! tokens) multiply instead of the BF16 weights: half the bytes for the steps that stream them.
//! Prompt steps keep the BF16 weights and every kernel, join and fusion they take today.
//! Opt-in: decode outputs move.
//!
//! Prompt steps too (`--dense-fp8-prompt`, #1183): a first try, the FP8 weights in the BF16
//! weights' place with W8A8 prompt steps quantizing from F32, measured 2-3% slower at 8K and
//! 32K on a DGX Spark (GB10). It lost the BF16 prompt paths: the weight runs read as one GEMM
//! (query + gate / key / value, `z` / alpha / beta, shared-expert gate / up: 38 of 134 stayed
//! joined), the hyper-connection mixers writing the BF16 copy their readers take instead of
//! the F32 stream (28 of 75 casts, none of 48 skipped F32 streams left), and it added one
//! quantization pass of the F32 stream per input. The flag keeps them: the copies of a run are
//! stored back to back ([`RUNS`]) and read as one GEMM, and the activations' FP8 codes come
//! from the BF16 rows the mixers and the DeltaNet output norm write (half the bytes of the F32
//! rows, which the mixers then need not write) or from the ops that make the attention output
//! and the shared expert's SwiGLU. Why 8-bit activations and not just 8-bit weights: on a GB10
//! a 16-bit-activation GEMM of 8-bit weights is no faster than BF16's (Infernix measured its
//! W8A16 GEMMs below its BF16 ones there), and FP16-accumulate MMA runs at the FP32-accumulate
//! rate (its roadmap: ~125 TFLOP/s both), so only the 8-bit MMA (~2x) speeds prompt steps.
//! With the flag no step reads the BF16 weights, so they stay out of the load ([`left_out`]):
//! the dense projections then take the copies' bytes only (~2.7 GiB) instead of the
//! originals' (~5.4 GiB) and the copies'.
//!
//! The scheme is llm-compressor's `FP8_DYNAMIC` weights (channel-wise): each output row `r`
//! gets the F32 scale `s_r = amax_r / 448` (`amax_r = max |w_rj|`; 1 for an all-zero row) and
//! the codes `e4m3(w_rj / s_r)`, IEEE division, rounded to nearest even and saturated at ±448
//! ([`e4m3`]). A copy is what a channel-wise FP8 checkpoint loads as (see [`super::nvfp4`]): an
//! `I8` tensor of the weight's shape and an F32 scale per row, named by [`copy_names`] and
//! stored after every other tensor (the weights keep their order, which the joined runs read);
//! the copies of a layer's [`RUNS`] run lie back to back, codes then scales ([`store_groups`]).
//! [`KEY`] lists the weights that have one; [`crate::model::core`] reads the copy in place of
//! the weight in decode-sized steps, through the FP8 matmul's W8A16 route.
//!
//! Which weights ([`takes`]): attention Q (with its gate), K, V and output, the DeltaNet `qkv`,
//! `z` and output projections, and the shared expert's gate, up and down. The rest has no copy:
//! the hyper-connection mixers and the n-gram projections (their own kernels), the DeltaNet
//! alpha / beta and the indexer (small), the router, the embeddings and the output head (but
//! see `--head-fp8`, [`HEAD`]), the routed experts (NVFP4) and the MTP layer. Nor does a weight
//! whose row length is not a multiple of 64.
//!
//! The MTP layer (`blk.<num_hidden_layers>`, the checkpoint's `mtp.*`) keeps its BF16 weights:
//! only the model's own layers get copies ([`takes_trunk`]), and the head, a model of its own
//! (`super::open_mtp`), is opened without `--dense-fp8`. The drafter's guesses are checked
//! against the model's tokens; a head that keeps the weights it was trained with does not add
//! its own 8-bit rounding to the target's.
//!
//! GLM-5.3-Flash (`glm5_next`, #1382) takes the same copies: its KDA layers' q / k / v and
//! output, its MLA layers' `q_a`, `q_b`, latent (`kv_a_mqa`) and output projections, the
//! shared experts and the first layers' dense FFN where it is BF16 (the NVFP4 release ships
//! that one in NVFP4, which keeps it). The per-head `k_b` / `v_b` matrices, the
//! indexer, the KDA gates, the routers and the hyper-connection mixers keep their weights, and
//! the MTP block keeps BF16 as Flash-Next's does. Its matmuls read an `I8` weight through the
//! same W8A16 route ([`crate::model::fp8::mul_mat`]).
//!
//! After Infernix's `qwen3_8_flash_next_nvfp4_dense8` recipe (Apache-2.0), which stores the same
//! classes of dense weights in 8 bits (int8 in groups of 32 there); no Infernix code is used.

use std::sync::{Arc, OnceLock};

use super::Builder;
use super::nvfp4::{Transform, gather, par_items};
use crate::gguf::{Compute, Recipe};
use crate::safetensors::{Checkpoint, Dtype, TensorInfo};

/// GGUF metadata: the names of the weights with an FP8 copy ([`copy_names`]).
pub const KEY: &str = "legion.dense_fp8";

/// The weights `g` lists as having an FP8 copy ([`KEY`]), in its order; none without copies.
pub fn listed(g: &crate::gguf::GgufFile) -> Vec<String> {
    let Some(v) = g.get(KEY) else {
        return Vec::new();
    };
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|n| n.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// `--dense-fp8-prompt` (#1183): the weights of `listed` ([`KEY`]) whose BF16 originals the
/// load leaves out, and their bytes (`size`: a tensor's bytes in the file, by name). All of
/// them where prompt steps read the copies (`prompt_reads`: the flag, on a GPU with E4M3
/// tensor cores), as decode and verify steps do already: then no step reads an original.
/// None otherwise. A name the file has no tensor for is not counted.
pub fn left_out(
    listed: &[String],
    prompt_reads: bool,
    size: impl Fn(&str) -> Option<u64>,
) -> (Vec<String>, u64) {
    if !prompt_reads {
        return (Vec::new(), 0);
    }
    let found: Vec<(String, u64)> = listed
        .iter()
        .filter_map(|n| Some((n.clone(), size(n.as_str())?)))
        .collect();
    let bytes = found.iter().map(|(_, b)| b).sum();
    (found.into_iter().map(|(n, _)| n).collect(), bytes)
}

/// The per-layer weights `--dense-fp8` copies (`blk.<il>.<name>.weight`).
pub const PROJECTIONS: &[&str] = &[
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_qkv",
    "attn_gate",
    "ssm_out",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    // GLM-5.3-Flash (`glm5_next`, #1382): the MLA layers' query and latent projections and the
    // first layers' dense FFN (its KDA layers' q / k / v / output and the shared experts are
    // named as above). Qwen3.8-Flash-Next has no weights of these names.
    "attn_q_a",
    "attn_q_b",
    "attn_kv_a_mqa",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// `--head-fp8` (#1375): the output head, copied as a projection is (one scale per vocabulary
/// row) on `qwen4_exp` checkpoints. Its copy is not listed under [`KEY`]: the BF16 head stays
/// loaded, and only the core's head reads the copy, in the graphs of the steps that read the
/// projections' copies ([`crate::model::core::Model::head_twin`]). On Qwen4-35B-A3B the head is
/// ~0.95 GiB of the ~4.8 GiB a decode step reads with the BF16 dense weights.
pub const HEAD: &str = "output.weight";

/// `--hc-fp8` (#1375): the hyper-connection mixers' low-rank down and up matrices on
/// `qwen4_exp` checkpoints, copied as a projection is (one scale per row): every layer's
/// attention and FFN mixer (the model's own layers, [`takes_trunk`]'s) and the final mixer
/// before the head. As the head's copy, theirs are not listed under [`KEY`]: the BF16 matrices
/// stay loaded for the prompt steps' kernels, and only the few-token mixer op reads the copies
/// ([`crate::model::qwen4::hc_fp8`]). On Qwen4-35B-A3B they are 81 x 8 MiB of BF16 (~0.64 GiB) a
/// decode step reads.
pub fn takes_mixer(name: &str, trunk: u64) -> bool {
    const MATS: [&str; 2] = ["down", "up"];
    if let Some(m) = name
        .strip_prefix("output_hc_")
        .and_then(|r| r.strip_suffix(".weight"))
    {
        return MATS.contains(&m);
    }
    let Some(il) = layer(name) else {
        return false;
    };
    il < trunk
        && name
            .strip_prefix(&format!("blk.{il}."))
            .and_then(|r| r.strip_suffix(".weight"))
            .and_then(|r| {
                r.strip_prefix("hc_attn_")
                    .or_else(|| r.strip_prefix("hc_ffn_"))
            })
            .is_some_and(|m| MATS.contains(&m))
}

/// Runs of [`PROJECTIONS`] that `--dense-fp8-prompt` steps read as one W8A8 GEMM (the BF16
/// weights' joined runs: a full-attention layer's query + gate, key and value, and a shared
/// expert's gate and up), in storage order. [`Builder::finish`] stores each layer's copies of a
/// run back to back, codes first and then scales, so that their codes form one `[k, sum(m)]`
/// matrix and their scales one vector of `sum(m)` rows ([`crate::model::core`]).
pub const RUNS: &[&[&str]] = &[
    &["attn_q", "attn_k", "attn_v"],
    &["ffn_gate_shexp", "ffn_up_shexp"],
];

/// The copies of `names` (weights and their ggml shapes, in load order) grouped as
/// [`Builder::finish`] stores them: each layer's members of a [`RUNS`] run together, in run
/// order, at the place of the run's first weight to load; every other copy alone, in load
/// order.
pub fn store_groups(names: Vec<(String, Vec<u64>)>) -> Vec<Vec<(String, Vec<u64>)>> {
    // (layer prefix, run) of a run member.
    let run_of = |name: &str| -> Option<(String, usize, usize)> {
        let base = name.strip_suffix(".weight")?;
        let (prefix, proj) = base.rsplit_once('.')?;
        RUNS.iter().enumerate().find_map(|(r, run)| {
            let i = run.iter().position(|p| *p == proj)?;
            Some((prefix.to_string(), r, i))
        })
    };
    let mut groups: Vec<Vec<(String, Vec<u64>)>> = Vec::new();
    let mut slot: std::collections::HashMap<(String, usize), usize> = Default::default();
    let mut order: Vec<Vec<usize>> = Vec::new();
    for (name, shape) in names {
        let Some((prefix, r, i)) = run_of(&name) else {
            groups.push(vec![(name, shape)]);
            order.push(vec![0]);
            continue;
        };
        let g = *slot.entry((prefix, r)).or_insert_with(|| {
            groups.push(Vec::new());
            order.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push((name, shape));
        order[g].push(i);
    }
    for (g, o) in groups.iter_mut().zip(order) {
        let mut keyed: Vec<_> = o.into_iter().zip(std::mem::take(g)).collect();
        keyed.sort_by_key(|(i, _)| *i);
        *g = keyed.into_iter().map(|(_, m)| m).collect();
    }
    groups
}

/// Whether the GGUF tensor `name` is one of a layer's [`PROJECTIONS`].
pub fn takes(name: &str) -> bool {
    name.strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .is_some_and(|(il, rest)| {
            layer_index(il).is_some()
                && rest
                    .strip_suffix(".weight")
                    .is_some_and(|p| PROJECTIONS.contains(&p))
        })
}

/// The layer of a `blk.<il>.` tensor `name`.
pub fn layer(name: &str) -> Option<u64> {
    let (il, _) = name.strip_prefix("blk.")?.split_once('.')?;
    layer_index(il)
}

/// Whether `name` is one of [`PROJECTIONS`] of the model's own `trunk` layers
/// (`blk.0` to `blk.<trunk - 1>`): what gets a copy. The MTP layer (`blk.<trunk>`) does not.
pub fn takes_trunk(name: &str, trunk: u64) -> bool {
    takes(name) && layer(name).is_some_and(|il| il < trunk)
}

fn layer_index(il: &str) -> Option<u64> {
    (!il.is_empty() && il.bytes().all(|c| c.is_ascii_digit()))
        .then(|| il.parse().ok())
        .flatten()
}

/// The names of the FP8 copy of the weight `name` (`<base>.weight`): its codes
/// `<base>.fp8.weight` and its row scales `<base>.fp8.scale`.
pub fn copy_names(name: &str) -> (String, String) {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    (format!("{base}.fp8.weight"), format!("{base}.fp8.scale"))
}

/// The nearest E4M3 (`fn`) code of `x`: round to nearest even, saturating at ±448, NaN to
/// `0x7f`. The bits of [`crate::model::fp8::f32_to_e4m3`] (CUDA's `__NV_SATFINITE`
/// conversion), from the F32 bits instead of logarithms: billions of weights go through it.
pub fn e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    let code = if a < 1.0 / 64.0 {
        // Subnormals (and zero): steps of 2^-9, exact in F32; a rounding up to 2^-6 gives code
        // 8, the smallest normal.
        (a * 512.0).round_ties_even() as u32
    } else {
        // Normals: exponent -6..=8, the 23-bit mantissa rounded to 3 bits. A carry out of the
        // mantissa moves into the exponent field; below 448 the result stays at most 0x7e.
        let bits = a.to_bits();
        let exp = (bits >> 23) as i32 - 127;
        let man = bits & 0x7f_ffff;
        let (mut q, rem) = (man >> 20, man & 0xf_ffff);
        if rem > 0x8_0000 || (rem == 0x8_0000 && q & 1 == 1) {
            q += 1;
        }
        (((exp + 7) as u32) << 3) + q
    };
    sign | code as u8
}

/// One output row's scale, `amax / 448` (1 for an all-zero row); an error for a row with a
/// value that is not finite.
pub fn row_scale(row: &[f32]) -> Result<f32, String> {
    let mut amax = 0f32;
    for &v in row {
        if !v.is_finite() {
            return Err(format!("a weight value is {v}"));
        }
        amax = amax.max(v.abs());
    }
    Ok(if amax > 0.0 { amax / 448.0 } else { 1.0 })
}

/// `row`'s codes with scale `s` ([`row_scale`]): `e4m3(w / s)` each, into `out`.
pub fn quantize_row(row: &[f32], s: f32, out: &mut [u8]) {
    for (o, &v) in out.iter_mut().zip(row) {
        *o = e4m3(v / s);
    }
}

/// The values of a weight's source rows as F32 (`rows` of `src` selected, then `bytes` applied:
/// the same row selection or column permutation the unquantized tensor would get), handed to
/// `f` as row-major bytes of the source dtype.
fn with_rows<R>(
    ckpt: &Checkpoint,
    src: &str,
    rows: Option<&[(u64, u64)]>,
    bytes: Option<&Transform>,
    row_bytes: usize,
    f: impl FnOnce(&[u8]) -> Result<R, String>,
) -> Result<R, String> {
    let data = ckpt.data(src).map_err(|e| e.to_string())?;
    match (rows, bytes) {
        (None, None) => f(data),
        (Some(r), None) => f(&gather(data, r, row_bytes)),
        (None, Some(t)) => f(&t(data)),
        (Some(r), Some(t)) => f(&t(&gather(data, r, row_bytes))),
    }
}

impl Builder {
    /// With `--dense-fp8`, the FP8 copy of `name` (from `src`, ggml `shape` or the source's,
    /// `rows` and `bytes` as the weight takes them) when [`takes`] picks it and its source is
    /// a 2-D float tensor with rows of a multiple of 64: its recipes, its tensors pushed by
    /// [`Self::finish`]. The weight itself loads as usual.
    pub(super) fn dense_fp8(
        &mut self,
        name: &str,
        src: &str,
        rows: Option<&[(u64, u64)]>,
        bytes: Option<Transform>,
        shape: Option<&[u64]>,
    ) -> Result<(), String> {
        // `--head-fp8`: the output head too ([`HEAD`]).
        let head = self.head_fp8 && name == HEAD;
        // `--hc-fp8`: the mixers' down and up matrices ([`takes_mixer`], the model's own
        // layers and the final mixer).
        let mixer = self.hc_fp8
            && self
                .dense_fp8_layers
                .is_some_and(|(trunk, _)| takes_mixer(name, trunk));
        if !self.dense_fp8_on || !(head || mixer || takes(name)) {
            return Ok(());
        }
        // The model's own layers only: an MTP layer keeps BF16 ([`takes_trunk`]).
        if !head
            && !mixer
            && !self
                .dense_fp8_layers
                .is_some_and(|(trunk, _)| takes_trunk(name, trunk))
        {
            self.dense_fp8_skipped += 1;
            return Ok(());
        }
        let Some((_, t)) = self.ckpt.locate(src) else {
            return Ok(());
        };
        let t: TensorInfo = t.clone();
        let float = matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32);
        if !float || t.shape.len() != 2 || t.shape[1] % 64 != 0 {
            return Ok(());
        }
        let k = t.shape[1];
        let shape = shape.map_or_else(|| super::ggml_shape(&t.shape), <[u64]>::to_vec);
        if shape.len() != 2 || shape[0] != k as u64 {
            return Ok(());
        }
        let m = shape[1] as usize;
        let selected: u64 = rows.map_or(t.shape[0] as u64, |r| r.iter().map(|p| p.1).sum());
        if selected != m as u64 {
            return Err(format!(
                "`{src}`: {selected} rows selected for a [{k}, {m}] tensor"
            ));
        }
        let elem = t.nbytes() / t.numel();
        let row_bytes = k * elem;
        let dtype = t.dtype.clone();
        let rows: Option<Arc<Vec<(u64, u64)>>> = rows.map(|r| Arc::new(r.to_vec()));
        let ckpt = self.ckpt.clone();
        let src = src.to_string();
        if self.dense_nvfp4 && !head && !mixer {
            if dtype != Dtype::BF16 {
                return Ok(());
            }
            self.nvfp4_copy(name, ckpt, src, rows, bytes, m, k, row_bytes);
            self.dense_fp8_names.push((name.to_string(), shape));
            return Ok(());
        }
        // The rows' scales, read once for both tensors.
        let memo: Arc<OnceLock<Result<Vec<f32>, String>>> = Arc::default();
        let scales = {
            let (ckpt, src, rows, bytes, dtype) = (
                ckpt.clone(),
                src.clone(),
                rows.clone(),
                bytes.clone(),
                dtype.clone(),
            );
            Arc::new(move || -> Result<Vec<f32>, String> {
                memo.get_or_init(|| {
                    with_rows(
                        &ckpt,
                        &src,
                        rows.as_deref().map(Vec::as_slice),
                        bytes.as_ref(),
                        row_bytes,
                        |data| {
                            let mut out = vec![0f32; m];
                            par_items(&mut out, 1, &|r, o| {
                                let x = row_values(&dtype, data, r, row_bytes)?;
                                o[0] =
                                    row_scale(&x).map_err(|e| format!("`{src}` row {r}: {e}"))?;
                                Ok(())
                            })?;
                            Ok(out)
                        },
                    )
                })
                .clone()
            })
        };
        let codes: Compute = {
            let scales = scales.clone();
            Arc::new(move || {
                let s = scales()?;
                with_rows(
                    &ckpt,
                    &src,
                    rows.as_deref().map(Vec::as_slice),
                    bytes.as_ref(),
                    row_bytes,
                    |data| {
                        let mut out = vec![0u8; m * k];
                        par_items(&mut out, k, &|r, o| {
                            quantize_row(&row_values(&dtype, data, r, row_bytes)?, s[r], o);
                            Ok(())
                        })?;
                        Ok(out)
                    },
                )
            })
        };
        let (codes_name, scale_name) = copy_names(name);
        self.recipes.insert(codes_name, Recipe::Computed(codes));
        self.recipes.insert(
            scale_name,
            Recipe::Computed(Arc::new(move || {
                Ok(scales()?.iter().flat_map(|v| v.to_le_bytes()).collect())
            })),
        );
        if head {
            self.head_fp8_shape = Some(shape);
        } else if mixer {
            self.hc_fp8_names.push((name.to_string(), shape));
        } else {
            self.dense_fp8_names.push((name.to_string(), shape));
        }
        Ok(())
    }
}

/// Rows a thread of [`Builder::nvfp4_copy`] quantizes at a time (at most).
const NVFP4_ROWS: usize = 256;

/// What [`Builder::nvfp4_copy`] makes of a source's selected rows (row-major BF16 bytes).
type FromRows<'a> = &'a dyn Fn(&[u8]) -> Result<Vec<u8>, String>;

impl Builder {
    /// `--dense-nvfp4` (#1382): the copy of `name` in NVFP4, from the BF16 source `src` (`rows`
    /// and `bytes` as the weight takes them, `m` rows of `k`): ModelOpt's quantization of a BF16
    /// weight ([`super::nvfp4::quantize_bf16_nvfp4`]), the per-tensor scale over the rows the
    /// copy holds ([`super::nvfp4::bf16_nvfp4_scale2`]) as its one-value `.fp8.scale`, which
    /// the NVFP4 matmul multiplies its output by. Its recipes only; [`Self::finish`] pushes the
    /// tensors.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_copy(
        &mut self,
        name: &str,
        ckpt: Arc<Checkpoint>,
        src: String,
        rows: Option<Arc<Vec<(u64, u64)>>>,
        bytes: Option<Transform>,
        m: usize,
        k: usize,
        row_bytes: usize,
    ) {
        use super::nvfp4::{bf16_nvfp4_scale2, quantize_bf16_nvfp4};
        let memo: Arc<OnceLock<Result<f32, String>>> = Arc::default();
        let read = Arc::new(move |f: FromRows<'_>| -> Result<Vec<u8>, String> {
            with_rows(
                &ckpt,
                &src,
                rows.as_deref().map(Vec::as_slice),
                bytes.as_ref(),
                row_bytes,
                f,
            )
        });
        let scale2 = {
            let read = read.clone();
            Arc::new(move || -> Result<f32, String> {
                memo.get_or_init(|| {
                    let b = read(&|data| {
                        Ok(bf16_nvfp4_scale2(&data[..m * row_bytes])
                            .to_le_bytes()
                            .to_vec())
                    })?;
                    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                })
                .clone()
            })
        };
        let per_row = k / 64 * 36;
        // Whole chunks of rows a thread: the largest divisor of `m` up to NVFP4_ROWS.
        let chunk = (1..=NVFP4_ROWS.min(m))
            .rev()
            .find(|d| m.is_multiple_of(*d))
            .unwrap_or(1);
        let codes: Compute = {
            let scale2 = scale2.clone();
            Arc::new(move || {
                let s2 = scale2()?;
                read(&|data| {
                    let mut out = vec![0u8; m * per_row];
                    par_items(&mut out, chunk * per_row, &|c, o| {
                        let r0 = c * chunk;
                        let w = &data[r0 * row_bytes..(r0 + chunk) * row_bytes];
                        o.copy_from_slice(&quantize_bf16_nvfp4(w, chunk, k, s2));
                        Ok(())
                    })?;
                    Ok(out)
                })
            })
        };
        let (codes_name, scale_name) = copy_names(name);
        self.recipes.insert(codes_name, Recipe::Computed(codes));
        self.recipes.insert(
            scale_name,
            Recipe::Computed(Arc::new(move || Ok(scale2()?.to_le_bytes().to_vec()))),
        );
    }
}

/// Row `r` (`row_bytes` bytes of `dtype`) of `data` as F32, exactly.
fn row_values(dtype: &Dtype, data: &[u8], r: usize, row_bytes: usize) -> Result<Vec<f32>, String> {
    let row = data
        .get(r * row_bytes..(r + 1) * row_bytes)
        .ok_or_else(|| format!("row {r} is past the source's end"))?;
    super::to_f32(dtype, row).ok_or_else(|| format!("dtype {} is not a float", dtype.name()))
}

#[cfg(test)]
mod tests;
