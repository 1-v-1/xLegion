//! Which reader opens a `--model` path: the one place that tells the checkpoint formats apart.
//!
//! Legion reads three formats, each into the same [`crate::gguf::GgufFile`]: GGUF files as they
//! are, and the others as a synthetic GGUF ([`crate::gguf::GgufFile::synthetic`]: metadata keys
//! plus tensor infos whose bytes are file ranges or [`crate::gguf::Recipe`]s), so everything
//! downstream (hyperparameters, tokenizer, the model graphs) reads one shape whatever the file:
//!
//! - [`Format::Gguf`]: a GGUF file (any shard of a split model);
//! - [`Format::Safetensors`]: a Hugging Face checkpoint directory ([`crate::hf`]);
//! - [`Format::Basalt`]: a Basalt `.basalt` pack ([`crate::basalt`]).
//!
//! A new format (NInfer's `.ninfer` is next) adds a variant here, told by its magic bytes, and a
//! reader beside [`crate::basalt`] that builds the same synthetic GGUF.

use std::io::Read;
use std::path::Path;

/// A model file's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Gguf,
    Safetensors,
    Basalt,
}

/// The format of `path`: a directory is a safetensors checkpoint; a file is told by its first
/// bytes (`BASALTMF` for a Basalt pack), else it is read as GGUF (whose reader names a file it
/// cannot read).
pub fn detect(path: &Path) -> Format {
    if path.is_dir() {
        return Format::Safetensors;
    }
    match magic(path) {
        Some(m) if &m == crate::basalt::MAGIC => Format::Basalt,
        _ => Format::Gguf,
    }
}

/// The first 8 bytes of the file at `path`, if it has that many.
fn magic(path: &Path) -> Option<[u8; 8]> {
    let mut m = [0u8; 8];
    std::fs::File::open(path).ok()?.read_exact(&mut m).ok()?;
    Some(m)
}
