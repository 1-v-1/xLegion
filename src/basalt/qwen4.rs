//! A Qwen4-35B-A3B pack (`qwen4exp`) as the tensors Legion's GGUF and safetensors paths give the
//! same model (llama.cpp's names, which Basalt keeps). Each of the pack's forms, and how it is
//! read (Basalt's `docs/model-file/qwen4-35b-a3b.md` describes the sections):
//!
//! - `experts` + `experts.layout` (v6): 256 NVFP4 experts per layer, each a blob of its gate,
//!   up and down rows in ggml's `block_nvfp4` layout (4 UE4M3 scale bytes, then 32 code bytes per
//!   64 values), then an FP32 tail `{s_gate, s_up, s_down, 0}`. Read in place: each projection
//!   is a gather of its rows from the 256 blobs (`NVFP4`, `[k, rows, 256]`), its per-expert
//!   scales the `.scale` vector the safetensors path gives ModelOpt experts. Layout v5 (ggml
//!   block types without the tail) reads the same way.
//! - `dense_i8`: the dense projections (attention, DeltaNet, shared expert, indexer) as int8
//!   rows with one FP32 scale per row, their only copy. Read as `Q8_0` (ggml's int8 blocks of 32
//!   with an F16 scale): the codes as stored, each block's scale its row's scale rounded to F16
//!   (at most 2^-11 relative, 0.06% on the published pack's one subnormal row). Decode and
//!   prompt steps then run ggml-cuda's int8 kernels (MMVQ, and MMQ on the int8 tensor cores).
//! - `head_i8`: the output head, int8 rows with FP32 row scales, read as `Q8_0` the same way.
//! - `hc_fp8`: the hyper-connection mixers' down and up matrices as E4M3 rows with one BF16 scale
//!   per row, their only copy. Read as BF16 (the BF16 checkpoints' form, whose mixer kernels take
//!   it): code times scale is exact in F32 and is rounded once to BF16.
//! - `dense` + `dense.index`: the small tensors (norms, routers, convolutions, the DeltaNet decay
//!   and gates, the PLE projections), F32 / BF16 / F16 already in the converter's forms (`+ 1`
//!   norms, `-exp(A_log)`, the GGUF value-head order). Read in place, except where the
//!   safetensors path widens them to F32 (the routers, the shared-expert gate, the mixers'
//!   inject weights, the F16 PLE convolution): widened exactly.
//! - `gguf`: the token embedding (`Q8_0`) and the n-gram table (`IQ4_NL`), read in place; the
//!   n-gram reader reads the table's rows from the file (host memory, never VRAM).
//!
//! Not read yet: the MTP drafter (`mtp/*`: Q2_0 experts in Basalt's own plane layout), the DFlash
//! 2 drafter (`dflash2`; `--spec dflash --spec-draft` with RadixArk's checkpoint works beside
//! the pack) and the vision tower (`vision/mmproj`, a GGUF inside the pack).

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value as Json;

use super::{Pack, kv_value};
use crate::ggml::{block_size, ffi, types};
use crate::gguf::{Compute, FileRange, GgufWriter, Recipe, TensorInfo, Value};

/// The synthetic model's parts.
pub(super) struct Model {
    pub meta: GgufWriter,
    pub tensors: Vec<TensorInfo>,
    pub recipes: HashMap<String, Recipe>,
}

/// Bytes of an NVFP4 blob's FP32 tail (`{s_gate, s_up, s_down, 0}`, layout v6).
const NVFP4_TAIL: u64 = 16;

/// Whether `[off, off + len)` lies within `total` bytes (false when the end overflows).
pub(super) fn within(total: u64, off: u64, len: u64) -> bool {
    off.checked_add(len).is_some_and(|end| end <= total)
}

/// `a * b`, or an error naming `what` when it overflows.
fn mul(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what}: the size overflows"))
}

/// The ggml type `id` from the pack, if ggml has it (an id below the type count, a block size
/// above 0).
pub(super) fn ggml_type(id: u64, what: &str) -> Result<ffi::ggml_type, String> {
    let known = id < ffi::ggml_type_GGML_TYPE_COUNT as u64;
    if !known || block_size(id as ffi::ggml_type) == 0 {
        return Err(format!("{what}: {id} is not a ggml type"));
    }
    Ok(id as ffi::ggml_type)
}

/// Bytes of `rows` rows of `n` values of `ty`: `n` must be whole blocks, the size must fit u64.
pub(super) fn rows_bytes(ty: ffi::ggml_type, n: u64, rows: u64, what: &str) -> Result<u64, String> {
    let block = ggml_type(ty as u64, what).map(block_size)? as u64;
    if !n.is_multiple_of(block) {
        return Err(format!(
            "{what}: rows of {n} values are not whole blocks of {block}"
        ));
    }
    // SAFETY: `ty` is a ggml type (checked above).
    let block_bytes = unsafe { ffi::ggml_type_size(ty) } as u64;
    mul(mul(n / block, block_bytes, what)?, rows, what)
}

/// Collects tensors by name.
#[derive(Default)]
struct Tensors {
    list: Vec<(TensorInfo, Option<Recipe>)>,
    by_name: HashMap<String, usize>,
}

impl Tensors {
    fn has(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// `name` (ggml type `ty`, ggml `shape`) at `offset` in the pack, or made by `recipe`.
    fn push(
        &mut self,
        name: &str,
        ty: ffi::ggml_type,
        mut shape: Vec<u64>,
        offset: u64,
        recipe: Option<Recipe>,
    ) -> Result<u64, String> {
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
        if self.has(name) {
            return Err(format!("`{name}` twice"));
        }
        let what = format!("`{name}`");
        let Some((&n, outer)) = shape.split_first() else {
            return Err(format!("{what}: no shape"));
        };
        let rows = outer
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("{what}: the shape overflows"))?;
        let size = rows_bytes(ty, n, rows, &what)?;
        self.by_name.insert(name.to_string(), self.list.len());
        self.list.push((
            TensorInfo {
                name: name.to_string(),
                ggml_type: ty,
                shape,
                file_index: 0,
                offset,
                size,
            },
            recipe,
        ));
        Ok(size)
    }

    /// `name` as the plain range `[offset, offset + bytes)` of the pack.
    fn range(
        &mut self,
        name: &str,
        ty: ffi::ggml_type,
        shape: Vec<u64>,
        offset: u64,
        bytes: u64,
    ) -> Result<(), String> {
        let size = self.push(name, ty, shape, offset, None)?;
        if size != bytes {
            return Err(format!(
                "`{name}`: {bytes} bytes in the pack, the tensor has {size}"
            ));
        }
        Ok(())
    }

    /// `name` computed at load by `f`.
    fn computed(
        &mut self,
        name: &str,
        ty: ffi::ggml_type,
        shape: Vec<u64>,
        f: impl Fn() -> Result<Vec<u8>, String> + Send + Sync + 'static,
    ) -> Result<(), String> {
        let compute: Compute = Arc::new(f);
        self.push(name, ty, shape, 0, Some(Recipe::Computed(compute)))
            .map(|_| ())
    }

    /// `name` gathered from `parts` (back to back).
    fn gather(
        &mut self,
        name: &str,
        ty: ffi::ggml_type,
        shape: Vec<u64>,
        parts: Vec<FileRange>,
    ) -> Result<(), String> {
        let got: u64 = parts.iter().map(|p| p.len).sum();
        let size = self.push(name, ty, shape, 0, Some(Recipe::Gather(parts)))?;
        if got != size {
            return Err(format!(
                "`{name}`: gathered {got} bytes, the tensor has {size}"
            ));
        }
        Ok(())
    }
}

pub(super) fn build(pack: &Arc<Pack>, meta: &Json) -> Result<Model, String> {
    let mut w = GgufWriter::new();
    let kv = meta
        .get("gguf_kv")
        .and_then(Json::as_object)
        .ok_or("meta: no gguf_kv")?;
    for (k, v) in kv {
        let value = kv_value(v).ok_or_else(|| format!("meta.gguf_kv.{k}: unsupported value"))?;
        w.set(k, &value).map_err(|e| e.to_string())?;
    }
    if !kv.contains_key("general.name")
        && let Some(name) = meta.get("name").and_then(Json::as_str)
    {
        w.set("general.name", &Value::String(name.into()))
            .map_err(|e| e.to_string())?;
    }
    if pack.section("tokenizer/chat_template.jinja").is_some() {
        let t = pack.text("tokenizer/chat_template.jinja")?;
        w.set("tokenizer.chat_template", &Value::String(t))
            .map_err(|e| e.to_string())?;
    }
    let num = |k: &str| {
        kv.get(&format!("qwen4exp.{k}"))
            .and_then(Json::as_u64)
            .ok_or_else(|| format!("meta.gguf_kv: no qwen4exp.{k}"))
    };
    let n_embd = num("embedding_length")?;
    let ff = num("expert_feed_forward_length")?;

    let mut t = Tensors::default();
    dense_pool(pack, &mut t)?;
    gguf_tensors(pack, meta, &mut t)?;
    let i8_rows = dense_i8(pack, meta, &mut t)?;
    head_i8(pack, meta, &mut t)?;
    let mixers = hc_fp8(pack, meta, &mut t)?;
    let layers = experts(pack, &mut t, n_embd, ff)?;
    for need in [
        "token_embd.weight",
        "output.weight",
        "output_hc_down.weight",
    ] {
        if !t.has(need) {
            return Err(format!("the pack has no `{need}` Legion can read"));
        }
    }
    let skipped: Vec<&str> = pack
        .sections()
        .iter()
        .map(|s| s.name.as_str())
        .filter(|n| n.starts_with("mtp/") || *n == "dflash2" || n.starts_with("vision/"))
        .collect();
    tracing::info!(
        "Basalt pack: {} tensors; {i8_rows} int8-row projections and the head as Q8_0 (row \
         scales as F16), {mixers} FP8 mixer matrices as BF16, NVFP4 experts of {layers} layers \
         in place; not read: {}",
        t.list.len(),
        if skipped.is_empty() {
            "nothing".to_string()
        } else {
            skipped.join(", ")
        }
    );

    let mut list = t.list;
    list.sort_by_cached_key(|(i, _)| order_key(&i.name));
    let mut recipes = HashMap::new();
    let mut tensors = Vec::with_capacity(list.len());
    for (info, recipe) in list {
        if let Some(r) = recipe {
            recipes.insert(info.name.clone(), r);
        }
        tensors.push(info);
    }
    Ok(Model {
        meta: w,
        tensors,
        recipes,
    })
}

/// One row of `dense.index` (v3): the fields this reader uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseRow {
    pub name: String,
    /// 0: not in the pool (served from another section); 2: F32; 3: F32 the engine narrows to
    /// F16; 4: BF16; 5: F16.
    pub kind: u32,
    /// Offset in the `dense` section.
    pub src_off: u64,
    pub src_bytes: u64,
    pub ne0: u64,
    /// 0 for a vector.
    pub ne1: u64,
}

/// `dense.index` (v3: `name file kind src_off src_bytes dst_off dst_bytes ne0 ne1` and ten more
/// fields per row).
pub fn parse_dense_index(text: &str) -> Result<Vec<DenseRow>, String> {
    let mut lines = text.lines();
    if !lines
        .next()
        .is_some_and(|l| l.starts_with("# dense index v3"))
    {
        return Err("dense.index: not a v3 index".into());
    }
    let mut rows = Vec::new();
    for line in lines {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 19 {
            return Err(format!("dense.index: {} fields in `{line}`", f.len()));
        }
        let n = |i: usize| {
            f[i].parse::<u64>()
                .map_err(|_| format!("dense.index: field {i} of `{}`", f[0]))
        };
        rows.push(DenseRow {
            name: f[0].to_string(),
            kind: n(2)? as u32,
            src_off: n(3)?,
            src_bytes: n(4)?,
            ne0: n(7)?,
            ne1: n(8)?,
        });
    }
    Ok(rows)
}

/// Whether the safetensors path gives `name` as F32 (widened from BF16 there too).
fn widened(name: &str) -> bool {
    name.ends_with(".ffn_gate_inp.weight")
        || name.ends_with(".ffn_gate_inp_shexp.weight")
        || name.ends_with("_inject.weight")
}

/// The `dense` pool's tensors.
fn dense_pool(pack: &Arc<Pack>, t: &mut Tensors) -> Result<(), String> {
    let pool = pack.need("dense")?.clone();
    for r in parse_dense_index(&pack.text("dense.index")?)? {
        if r.kind == 0 {
            continue;
        }
        let shape = if r.ne1 == 0 {
            vec![r.ne0]
        } else {
            vec![r.ne0, r.ne1]
        };
        let numel = mul(r.ne0, r.ne1.max(1), &format!("dense.index: `{}`", r.name))?;
        let (ty, width) = match r.kind {
            2 | 3 => (types::F32, 4),
            4 => (types::BF16, 2),
            5 => (types::F16, 2),
            k => return Err(format!("dense.index: `{}` has kind {k}", r.name)),
        };
        if numel.checked_mul(width) != Some(r.src_bytes)
            || !within(pool.bytes, r.src_off, r.src_bytes)
        {
            return Err(format!(
                "dense.index: `{}`: {} bytes at {} for {numel} values",
                r.name, r.src_bytes, r.src_off
            ));
        }
        let offset = pool.offset + r.src_off;
        if ty != types::F32 && (widened(&r.name) || ty == types::F16) {
            let p = pack.clone();
            let bytes = r.src_bytes;
            t.computed(&r.name, types::F32, shape, move || {
                Ok(widen(&p.read_at(offset, bytes)?, ty == types::BF16))
            })?;
        } else {
            t.range(&r.name, ty, shape, offset, r.src_bytes)?;
        }
    }
    Ok(())
}

/// BF16 (`bf16`) or F16 bytes widened to F32 bytes, exactly.
pub fn widen(bytes: &[u8], bf16: bool) -> Vec<u8> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| {
            let h = u16::from_le_bytes(*c);
            let v = if bf16 {
                f32::from_bits((h as u32) << 16)
            } else {
                crate::cpu::gpu_exact::f16_to_f32(h)
            };
            v.to_le_bytes()
        })
        .collect()
}

/// The `gguf` section's tensors (`meta.tensors`: ggml type id, ggml shape, offset in the
/// section).
fn gguf_tensors(pack: &Arc<Pack>, meta: &Json, t: &mut Tensors) -> Result<(), String> {
    let Some(list) = meta.get("tensors").and_then(Json::as_object) else {
        return Ok(());
    };
    let sec = pack.need("gguf")?.clone();
    for (name, d) in list {
        let get = |k: &str| {
            d.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| format!("meta.tensors.{name}: no `{k}`"))
        };
        let shape: Vec<u64> = d
            .get("shape")
            .and_then(Json::as_array)
            .and_then(|a| a.iter().map(Json::as_u64).collect::<Option<Vec<_>>>())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("meta.tensors.{name}: bad shape"))?;
        let ty = ggml_type(get("type_id")?, &format!("meta.tensors.{name}"))?;
        let (off, bytes) = (get("offset")?, get("bytes")?);
        if !within(sec.bytes, off, bytes) {
            return Err(format!("meta.tensors.{name}: past the gguf section"));
        }
        // In the section, which the header keeps within the file: no overflow.
        t.range(name, ty, shape, sec.offset + off, bytes)?;
    }
    Ok(())
}

/// Int8 rows `codes` (`rows` x `k`) with one scale per row as ggml `Q8_0` blocks: the codes as
/// they are, every block's scale its row's rounded to F16 (nearest even).
pub fn q8_0_rows(codes: &[u8], scales: &[f32], k: usize) -> Vec<u8> {
    assert!(k.is_multiple_of(32), "Q8_0 rows hold whole 32-value blocks");
    assert_eq!(codes.len(), scales.len() * k);
    let mut out = Vec::with_capacity(codes.len() / 32 * 34);
    for (row, &s) in codes.chunks_exact(k).zip(scales) {
        let d = crate::cpu::gpu_exact::f32_to_f16(s).to_le_bytes();
        for block in row.chunks_exact(32) {
            out.extend_from_slice(&d);
            out.extend_from_slice(block);
        }
    }
    out
}

/// `rows` int8 rows of `k` values at `codes` (pack offset) with FP32 row scales at `scales`, as
/// the `Q8_0` tensor `name` (`[k, rows]`).
fn int8_rows(
    pack: &Arc<Pack>,
    t: &mut Tensors,
    name: &str,
    k: u64,
    rows: u64,
    codes: u64,
    scales: u64,
) -> Result<(), String> {
    if k == 0 || rows == 0 {
        return Err(format!("`{name}`: {rows} int8 rows of {k} values"));
    }
    if !k.is_multiple_of(32) {
        return Err(format!(
            "`{name}`: int8 rows of {k} values are not whole Q8_0 blocks"
        ));
    }
    let p = pack.clone();
    t.computed(name, types::Q8_0, vec![k, rows], move || {
        let c = p.read_at(codes, k * rows)?;
        let s: Vec<f32> = p
            .read_at(scales, 4 * rows)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(q8_0_rows(&c, &s, k as usize))
    })
}

/// The `dense_i8` projections not already read from the pool (the indexer's are in both); their
/// count.
fn dense_i8(pack: &Arc<Pack>, meta: &Json, t: &mut Tensors) -> Result<usize, String> {
    let Some(d) = meta.get("dense_i8") else {
        return Ok(0);
    };
    let sec = pack.need("dense_i8")?.clone();
    let list = d
        .get("tensors")
        .and_then(Json::as_object)
        .ok_or("meta.dense_i8: no tensors")?;
    let mut n = 0;
    for (name, e) in list {
        if name.starts_with("mtp.") || t.has(name) {
            continue;
        }
        let get = |k: &str| {
            e.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| format!("meta.dense_i8.{name}: no `{k}`"))
        };
        if get("scales_zero").unwrap_or(0) != 0 {
            return Err(format!("meta.dense_i8.{name}: scales_zero is not 0"));
        }
        let (k, rows) = (get("in")?, get("out")?);
        let (codes, scales) = (get("offset")?, get("scales_offset")?);
        let what = format!("meta.dense_i8.{name}");
        if !within(sec.bytes, codes, mul(k, rows, &what)?)
            || !within(sec.bytes, scales, mul(4, rows, &what)?)
        {
            return Err(format!("meta.dense_i8.{name}: past the dense_i8 section"));
        }
        int8_rows(
            pack,
            t,
            name,
            k,
            rows,
            sec.offset + codes,
            sec.offset + scales,
        )?;
        n += 1;
    }
    Ok(n)
}

/// The output head's int8 rows (`head_i8`) as `output.weight`.
fn head_i8(pack: &Arc<Pack>, meta: &Json, t: &mut Tensors) -> Result<(), String> {
    let Some(h) = meta.get("head_i8") else {
        return Ok(());
    };
    let sec = pack.need("head_i8")?.clone();
    let get = |k: &str| {
        h.get(k)
            .and_then(Json::as_u64)
            .ok_or_else(|| format!("meta.head_i8: no `{k}`"))
    };
    let (k, rows, scales) = (get("in")?, get("out")?, get("scales_offset")?);
    if mul(k, rows, "meta.head_i8")? > scales
        || !within(sec.bytes, scales, mul(4, rows, "meta.head_i8")?)
    {
        return Err("meta.head_i8: codes and scales do not fit the section".into());
    }
    int8_rows(
        pack,
        t,
        "output.weight",
        k,
        rows,
        sec.offset,
        sec.offset + scales,
    )
}

/// E4M3 rows `codes` (`rows` x `cols`) times their BF16 row scales (`scales`, little-endian)
/// as BF16 bytes: each product exact in F32, rounded once to BF16 (nearest even).
pub fn e4m3_rows_bf16(codes: &[u8], scales: &[u8], cols: usize) -> Vec<u8> {
    let s = scales.as_chunks::<2>().0;
    assert_eq!(codes.len(), s.len() * cols);
    codes
        .chunks_exact(cols)
        .zip(s)
        .flat_map(|(row, sb)| {
            let scale = f32::from_bits((u16::from_le_bytes(*sb) as u32) << 16);
            row.iter().flat_map(move |&c| {
                crate::hf::nvfp4::f32_to_bf16(crate::hf::nvfp4::e4m3_to_f32(c) * scale)
                    .to_le_bytes()
            })
        })
        .collect()
}

/// The mixers' FP8 matrices (`hc_fp8`, the model's own: the MTP layer's are skipped) as BF16;
/// their count.
fn hc_fp8(pack: &Arc<Pack>, meta: &Json, t: &mut Tensors) -> Result<usize, String> {
    let Some(h) = meta.get("hc_fp8") else {
        return Ok(0);
    };
    let sec = pack.need("hc_fp8")?.clone();
    let list = h
        .get("tensors")
        .and_then(Json::as_object)
        .ok_or("meta.hc_fp8: no tensors")?;
    let mut n = 0;
    for (name, e) in list {
        if name.starts_with("mtp.") || t.has(name) {
            continue;
        }
        let get = |k: &str| {
            e.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| format!("meta.hc_fp8.{name}: no `{k}`"))
        };
        let (rows, cols) = (get("rows")?, get("cols")?);
        if rows == 0 || cols == 0 {
            return Err(format!("meta.hc_fp8.{name}: {rows} x {cols} is empty"));
        }
        let what = format!("meta.hc_fp8.{name}");
        let (codes, scales) = (get("codes")?, get("scales")?);
        if !within(sec.bytes, codes, mul(rows, cols, &what)?)
            || !within(sec.bytes, scales, mul(2, rows, &what)?)
        {
            return Err(format!("meta.hc_fp8.{name}: past the hc_fp8 section"));
        }
        // In the section, which the header keeps within the file: no overflow.
        let (codes, scales) = (sec.offset + codes, sec.offset + scales);
        let p = pack.clone();
        t.computed(name, types::BF16, vec![cols, rows], move || {
            let c = p.read_at(codes, rows * cols)?;
            let s = p.read_at(scales, 2 * rows)?;
            Ok(e4m3_rows_bf16(&c, &s, cols as usize))
        })?;
        n += 1;
    }
    Ok(n)
}

/// One layer of `experts.layout`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertLayer {
    pub layer: u64,
    /// ggml types of the gate and up rows, and of the down rows.
    pub gu_type: u32,
    pub d_type: u32,
    /// Offset in the `experts` section.
    pub offset: u64,
    /// Bytes of one expert.
    pub blob: u64,
}

/// `experts.layout`: its version (5 or 6: 6 adds the NVFP4 FP32 tail), the expert count and
/// the layers.
pub fn parse_expert_layout(text: &str) -> Result<(u32, u64, Vec<ExpertLayer>), String> {
    let mut lines = text.lines();
    let head = lines.next().unwrap_or_default();
    let version: u32 = head
        .strip_prefix("# experts v")
        .and_then(|r| {
            r.split(|c: char| !c.is_ascii_digit())
                .next()
                .and_then(|v| v.parse().ok())
        })
        .ok_or("experts.layout: no `# experts v<N>` header")?;
    if !(5..=6).contains(&version) {
        return Err(format!(
            "experts.layout v{version}: Legion reads v5 and v6 (one type for gate and up, \
             whole experts)"
        ));
    }
    let n_expert: u64 = head
        .split("n_expert ")
        .nth(1)
        .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|v| v.parse().ok())
        .ok_or("experts.layout: no n_expert in the header")?;
    let mut layers = Vec::new();
    for line in lines {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<u64> = line
            .split_whitespace()
            .map(|x| x.parse().map_err(|_| format!("experts.layout: `{line}`")))
            .collect::<Result<_, _>>()?;
        let [layer, gu, d, offset, blob] = f[..] else {
            return Err(format!("experts.layout: `{line}` is not 5 fields"));
        };
        let ty = |v: u64| u32::try_from(v).map_err(|_| format!("experts.layout: `{line}`"));
        layers.push(ExpertLayer {
            layer,
            gu_type: ty(gu)?,
            d_type: ty(d)?,
            offset,
            blob,
        });
    }
    Ok((version, n_expert, layers))
}

/// The routed experts, read in place; the number of layers.
fn experts(pack: &Arc<Pack>, t: &mut Tensors, n_embd: u64, ff: u64) -> Result<usize, String> {
    let sec = pack.need("experts")?.clone();
    let (version, n_expert, layers) = parse_expert_layout(&pack.text("experts.layout")?)?;
    for l in &layers {
        let what = format!("experts.layout: layer {}", l.layer);
        let gu = ggml_type(l.gu_type.into(), &what)?;
        let d = ggml_type(l.d_type.into(), &what)?;
        let g_bytes = rows_bytes(gu, n_embd, ff, &what)?;
        let d_bytes = rows_bytes(d, ff, n_embd, &what)?;
        let tail = if version >= 6 { NVFP4_TAIL } else { 0 };
        if tail != 0 && (gu != types::NVFP4 || d != types::NVFP4) {
            return Err(format!("experts.layout v6: layer {} is not NVFP4", l.layer));
        }
        let want = mul(2, g_bytes, &what)?
            .checked_add(d_bytes)
            .and_then(|b| b.checked_add(tail))
            .ok_or_else(|| format!("{what}: the size overflows"))?;
        if want != l.blob || l.blob == 0 {
            return Err(format!(
                "{what}: blobs of {} bytes, the shapes give {want}",
                l.blob
            ));
        }
        // Every expert offset below is within the section (so the file): no overflow there.
        if n_expert == 0 || !within(sec.bytes, l.offset, mul(n_expert, l.blob, &what)?) {
            return Err(format!(
                "experts.layout: layer {} past the section",
                l.layer
            ));
        }
        let base = sec.offset + l.offset;
        let blk = format!("blk.{}.", l.layer);
        for (i, (role, ty, at, len, shape)) in [
            ("ffn_gate_exps", gu, 0, g_bytes, vec![n_embd, ff, n_expert]),
            (
                "ffn_up_exps",
                gu,
                g_bytes,
                g_bytes,
                vec![n_embd, ff, n_expert],
            ),
            (
                "ffn_down_exps",
                d,
                2 * g_bytes,
                d_bytes,
                vec![ff, n_embd, n_expert],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let parts = (0..n_expert)
                .map(|e| FileRange {
                    file: 0,
                    offset: base + e * l.blob + at,
                    len,
                })
                .collect();
            t.gather(&format!("{blk}{role}.weight"), ty, shape, parts)?;
            if tail != 0 {
                let p = pack.clone();
                let (blob, i) = (l.blob, i as u64);
                t.computed(
                    &format!("{blk}{role}.scale"),
                    types::F32,
                    vec![n_expert],
                    move || {
                        let mut out = Vec::with_capacity(4 * n_expert as usize);
                        for e in 0..n_expert {
                            out.extend(p.read_at(base + (e + 1) * blob - NVFP4_TAIL + 4 * i, 4)?);
                        }
                        Ok(out)
                    },
                )?;
            }
        }
    }
    Ok(layers.len())
}

/// Within a layer, tensors in the order the safetensors path stores them, so pairs and runs some
/// kernels read as one matrix stay together.
const LAYER_ORDER: &[&str] = &[
    "hc_attn_norm",
    "hc_attn_down",
    "hc_attn_up",
    "hc_attn_inject",
    "attn_qkv",
    "attn_gate",
    "ssm_alpha",
    "ssm_beta",
    "ssm_a",
    "ssm_dt",
    "ssm_conv1d",
    "ssm_norm",
    "ssm_out",
    "attn_q.",
    "attn_k.",
    "attn_v.",
    "attn_output",
    "attn_q_norm",
    "attn_k_norm",
    "indexer.",
    "ple_",
    "hc_ffn_norm",
    "hc_ffn_down",
    "hc_ffn_up",
    "hc_ffn_inject",
    "ffn_gate_inp.",
    "ffn_gate_inp_shexp",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
];

/// Where `name` goes: the token embedding, the layers in order, the output mixer and head, the
/// n-gram table last.
pub fn order_key(name: &str) -> (u64, usize, String) {
    if name == "token_embd.weight" {
        return (0, 0, String::new());
    }
    if let Some(rest) = name.strip_prefix("blk.")
        && let Some((il, suffix)) = rest.split_once('.')
        && let Ok(il) = il.parse::<u64>()
    {
        let rank = LAYER_ORDER
            .iter()
            .position(|p| suffix.starts_with(p))
            .unwrap_or(LAYER_ORDER.len());
        return (1 + il, rank, suffix.to_string());
    }
    if name.starts_with("per_layer_token_embd") {
        return (u64::MAX, 0, name.to_string());
    }
    (u64::MAX - 1, 0, name.to_string())
}
