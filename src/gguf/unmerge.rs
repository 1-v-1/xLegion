//! Merged projection weights, split back into the tensors they hold.
//!
//! Newer llama.cpp converters write some of a `qwen4exp` layer's projections that read the same
//! input as one weight (one matmul instead of two): `attn_qkv_gate` is `attn_qkv`'s rows then
//! `attn_gate`'s, `ssm_beta_alpha` is `ssm_beta`'s rows then `ssm_alpha`'s, and
//! `hc_{attn,ffn}_down_inject` is `hc_*_down`'s rows then `hc_*_inject`'s. A row of a ggml weight
//! is one contiguous run of bytes whatever its type, so each part is a plain byte range of the
//! file: the model opens with the separate tensors at the same bytes, nothing copied, and the
//! rest of the loader sees the layout older files have.

use std::collections::HashMap;

use super::synth::Synthetic;
use super::{GgufError, GgufFile, TensorInfo};
use crate::ggml;

/// One merged weight: its name suffix, its two parts' suffixes, and how to find the second
/// part's row count from the metadata and the merged row count.
struct Merged {
    merged: &'static str,
    first: &'static str,
    second: &'static str,
    second_rows: fn(&GgufFile, &str, u64) -> Option<u64>,
}

fn meta(g: &GgufFile, arch: &str, key: &str) -> Option<u64> {
    g.get_u64(&format!("{arch}.{key}"))
}

const MERGED: &[Merged] = &[
    Merged {
        merged: "attn_qkv_gate.weight",
        first: "attn_qkv.weight",
        second: "attn_gate.weight",
        // The gate is the value width (`ssm.inner_size`).
        second_rows: |g, arch, _| meta(g, arch, "ssm.inner_size"),
    },
    Merged {
        merged: "ssm_beta_alpha.weight",
        first: "ssm_beta.weight",
        second: "ssm_alpha.weight",
        // One beta and one alpha row per value head.
        second_rows: |_, _, rows| rows.is_multiple_of(2).then_some(rows / 2),
    },
    Merged {
        merged: "hc_attn_down_inject.weight",
        first: "hc_attn_down.weight",
        second: "hc_attn_inject.weight",
        // One inject row per stream.
        second_rows: |g, arch, _| meta(g, arch, "hyper_connection.count"),
    },
    Merged {
        merged: "hc_ffn_down_inject.weight",
        first: "hc_ffn_down.weight",
        second: "hc_ffn_inject.weight",
        second_rows: |g, arch, _| meta(g, arch, "hyper_connection.count"),
    },
];

/// Architectures whose files may hold [`MERGED`] weights.
const ARCHES: &[&str] = &["qwen4exp"];

/// `t` as its two parts if it is a merged weight `m` with `second` rows in its second part.
fn split(t: &TensorInfo, m: &Merged, second: u64) -> Result<[TensorInfo; 2], String> {
    let prefix = t
        .name
        .strip_suffix(m.merged)
        .ok_or_else(|| format!("`{}` is not a `{}`", t.name, m.merged))?;
    let [cols, rows] = t.shape[..] else {
        return Err(format!(
            "`{}`: shape {:?}, want 2 dimensions",
            t.name, t.shape
        ));
    };
    if second == 0 || second >= rows {
        return Err(format!(
            "`{}`: {second} rows of `{}` in a weight of {rows} rows",
            t.name, m.second
        ));
    }
    let row = ggml::row_size(t.ggml_type, cols as usize) as u64;
    if row * rows != t.size {
        return Err(format!(
            "`{}`: {rows} rows of {row} bytes, but {} bytes of data",
            t.name, t.size
        ));
    }
    let first = rows - second;
    let part = |name: &str, rows: u64, at: u64| TensorInfo {
        name: format!("{prefix}{name}"),
        shape: vec![cols, rows],
        offset: t.offset + at,
        size: rows * row,
        ..t.clone()
    };
    Ok([part(m.first, first, 0), part(m.second, second, first * row)])
}

/// `model` with its merged weights split into their parts (unchanged if it has none).
pub(super) fn apply(mut model: GgufFile) -> Result<GgufFile, GgufError> {
    let arch = model.architecture().unwrap_or_default();
    if !ARCHES.contains(&arch.as_str()) || model.is_synthetic() {
        return Ok(model);
    }
    let tensors = model.tensors();
    let merged = |t: &TensorInfo| MERGED.iter().find(|m| t.name.ends_with(m.merged));
    if !tensors.iter().any(|t| merged(t).is_some()) {
        return Ok(model);
    }
    let invalid = |reason: String| GgufError::Split {
        path: model.path().to_path_buf(),
        reason,
    };
    let mut out = Vec::with_capacity(tensors.len() + 4 * 64);
    for t in &tensors {
        let Some(m) = merged(t) else {
            out.push(t.clone());
            continue;
        };
        let rows = t.shape.get(1).copied().unwrap_or(0);
        let second = (m.second_rows)(&model, &arch, rows)
            .ok_or_else(|| invalid(format!("`{}`: no row count for `{}`", t.name, m.second)))?;
        out.extend(split(t, m, second).map_err(invalid)?);
    }
    let by_name: HashMap<String, usize> = out
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    if by_name.len() != out.len() {
        return Err(invalid(
            "a merged weight and one of its parts are both in the file".into(),
        ));
    }
    let files = model.shard_paths().map(|p| p.to_path_buf()).collect();
    model.synth = Some(Box::new(Synthetic {
        files,
        tensors: out,
        by_name,
        recipes: HashMap::new(),
        stacks: HashMap::new(),
        checkpoint: None,
    }));
    Ok(model)
}

#[cfg(test)]
mod tests;
