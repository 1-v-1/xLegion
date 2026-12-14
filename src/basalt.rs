//! Basalt `.basalt` packs (github.com/jesdga95/basalt, MIT, by jesdga95 and contributors),
//! opened as a synthetic GGUF ([`crate::gguf::GgufFile::synthetic`]), the way [`crate::hf`]
//! opens safetensors checkpoints; [`crate::model_file::detect`] sends a file here by its magic.
//!
//! The container (Basalt's `include/basalt/core/model_format.hpp`, version 2): a 64 KiB header,
//! `BASALTMF`, the `u32` version, the section count and the file's size, then one 128-byte
//! record per section (a NUL-padded name, offset, size, SHA-256); sections start on 2 MiB
//! boundaries. What each section holds is Basalt's (`docs/model-file/`); [`qwen4`] maps a
//! Qwen4-35B-A3B pack (`qwen4exp`) onto the tensors Legion's GGUF and safetensors paths give
//! the same model, read in place where Legion has kernels for the stored form.
//!
//! Every metadata key comes from the pack's `meta.gguf_kv` (the source GGUF's keys, the
//! tokenizer and the sampling defaults included). A pack carries no Jinja chat template when
//! Basalt renders the model's chat with its own encoder (Qwen4's): pass one with
//! `--chat-template-file`.

mod qwen4;

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value as Json;

use crate::gguf::{GgufError, GgufFile, Value};

/// The first 8 bytes of a pack.
pub const MAGIC: &[u8; 8] = b"BASALTMF";

/// The container version this reader takes.
pub const VERSION: u32 = 2;

/// Bytes of the header, section table included.
pub const HEADER_BYTES: usize = 64 << 10;

/// Bytes of one section record.
const SECTION_BYTES: usize = 128;

/// One section of a pack: where its bytes are in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
}

/// The section table of a pack header (`h`: the file's first [`HEADER_BYTES`] bytes, or at least
/// the records), checked against the file's size `file_len`.
pub fn parse_header(h: &[u8], file_len: u64) -> Result<Vec<Section>, String> {
    if h.len() < 64 || &h[..8] != MAGIC {
        return Err("not a Basalt pack (no BASALTMF magic)".into());
    }
    let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap());
    let version = u32_at(8);
    if version != VERSION {
        return Err(format!(
            "pack format version {version}; Legion reads version {VERSION} (Basalt's \
             tools/migrations convert version 1 files)"
        ));
    }
    let n = u32_at(12) as usize;
    let file_bytes = u64_at(16);
    if file_bytes != file_len {
        return Err(format!(
            "the header says {file_bytes} bytes, the file has {file_len} (truncated?)"
        ));
    }
    if 64 + n * SECTION_BYTES > h.len().min(HEADER_BYTES) {
        return Err(format!("{n} sections do not fit the header"));
    }
    (0..n)
        .map(|i| {
            let o = 64 + i * SECTION_BYTES;
            let raw = &h[o..o + 64];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&raw[..end])
                .map_err(|_| format!("section {i}: name is not UTF-8"))?
                .to_string();
            let s = Section {
                name,
                offset: u64_at(o + 64),
                bytes: u64_at(o + 72),
            };
            if s.offset.checked_add(s.bytes).is_none_or(|e| e > file_len) {
                return Err(format!("section `{}` ends past the file", s.name));
            }
            Ok(s)
        })
        .collect()
}

/// An open pack: its file and section table.
pub struct Pack {
    path: PathBuf,
    file: std::fs::File,
    sections: Vec<Section>,
}

impl Pack {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut h = vec![0u8; HEADER_BYTES.min(len as usize)];
        file.read_exact_at(&mut h, 0).map_err(|e| e.to_string())?;
        let sections = parse_header(&h, len)?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            sections,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// The section named `name`.
    pub fn section(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// The section named `name`, or an error naming it.
    pub fn need(&self, name: &str) -> Result<&Section, String> {
        self.section(name)
            .ok_or_else(|| format!("the pack has no `{name}` section"))
    }

    /// `len` bytes at `offset` (from the start of the file).
    pub fn read_at(&self, offset: u64, len: u64) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; len as usize];
        self.file
            .read_exact_at(&mut out, offset)
            .map_err(|e| format!("reading {len} bytes at {offset}: {e}"))?;
        Ok(out)
    }

    /// The whole section `name`.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let s = self.need(name)?;
        self.read_at(s.offset, s.bytes)
    }

    /// The section `name` as UTF-8 text.
    pub fn text(&self, name: &str) -> Result<String, String> {
        String::from_utf8(self.read(name)?).map_err(|_| format!("section `{name}` is not UTF-8"))
    }
}

/// Opens the pack at `path` as a synthetic GGUF model.
pub fn open(path: &Path) -> Result<GgufFile, GgufError> {
    let err = |reason: String| GgufError::Checkpoint {
        path: path.to_path_buf(),
        reason,
    };
    let pack = Arc::new(Pack::open(path).map_err(err)?);
    let meta: Json = serde_json::from_slice(&pack.read("meta").map_err(err)?)
        .map_err(|e| err(format!("meta: {e}")))?;
    let arch = meta
        .pointer("/gguf_kv/general.architecture")
        .and_then(Json::as_str)
        .unwrap_or_default();
    let model = match arch {
        "qwen4exp" => qwen4::build(&pack, &meta).map_err(err)?,
        other => {
            return Err(err(format!(
                "a `{other}` pack: Legion reads Basalt packs of qwen4exp (Qwen4-35B-A3B) so far"
            )));
        }
    };
    GgufFile::synthetic(
        model.meta,
        path.to_path_buf(),
        vec![path.to_path_buf()],
        model.tensors,
        model.recipes,
    )
}

/// A `meta.gguf_kv` value as GGUF metadata. JSON keeps no GGUF types, so they are picked as the
/// converters write them: integers `u32` (`u64` past it, `i32` / `i64` when negative), floats
/// `f32`; integer arrays `i32` while every element fits (token types, rope sections, compress
/// ratios), else `u64` (the n-gram hash constants) or `i64`; float arrays `f32`.
pub fn kv_value(v: &Json) -> Option<Value> {
    Some(match v {
        Json::Bool(b) => Value::Bool(*b),
        Json::String(s) => Value::String(s.clone()),
        Json::Number(n) => {
            if let Some(u) = n.as_u64() {
                u32::try_from(u).map_or(Value::U64(u), Value::U32)
            } else if let Some(i) = n.as_i64() {
                i32::try_from(i).map_or(Value::I64(i), Value::I32)
            } else {
                Value::F32(n.as_f64()? as f32)
            }
        }
        Json::Array(a) => {
            if a.iter().all(Json::is_string) {
                Value::Array(
                    a.iter()
                        .map(|x| Value::String(x.as_str().unwrap().into()))
                        .collect(),
                )
            } else if a.iter().all(Json::is_boolean) {
                Value::Array(
                    a.iter()
                        .map(|x| Value::Bool(x.as_bool().unwrap()))
                        .collect(),
                )
            } else if a.iter().all(|x| x.is_i64() || x.is_u64()) {
                if a.iter()
                    .all(|x| x.as_i64().is_some_and(|i| i32::try_from(i).is_ok()))
                {
                    Value::Array(
                        a.iter()
                            .map(|x| Value::I32(x.as_i64().unwrap() as i32))
                            .collect(),
                    )
                } else if a.iter().all(Json::is_u64) {
                    Value::Array(a.iter().map(|x| Value::U64(x.as_u64().unwrap())).collect())
                } else {
                    Value::Array(
                        a.iter()
                            .map(|x| x.as_i64().map(Value::I64))
                            .collect::<Option<Vec<_>>>()?,
                    )
                }
            } else if a.iter().all(Json::is_number) {
                Value::Array(
                    a.iter()
                        .map(|x| Value::F32(x.as_f64().unwrap() as f32))
                        .collect(),
                )
            } else {
                return None;
            }
        }
        Json::Null | Json::Object(_) => return None,
    })
}

#[cfg(test)]
mod tests;
