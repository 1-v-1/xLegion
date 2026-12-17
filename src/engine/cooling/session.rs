//! The session file: a conversation's resumable state on disk.
//!
//! Ported in *pattern* from Strata's `engine/include/strata/core/conversation_file.hpp` (the byte
//! format is Legion's own — Strata's is bound to its `SessionConfig` field set and its five-part
//! K/V layout; what carries over is the discipline): a temporary file created exclusively with
//! mode 0600, written, flushed, renamed over the final name, then the directory flushed; a failure
//! before the rename leaves the old file untouched. Reads are **fail-closed**: every length in the
//! header is checked against the caller's limits before a single buffer is allocated, and the
//! identity (model fingerprint + configuration fingerprint) is verified before the payload is read
//! at all, so a file from another model or another KV geometry is refused rather than misread.
//!
//! An entry is one resumable position of one conversation: the token prefix it summarizes
//! (`prefix`), the opaque bytes that restore it (`blob` — the engine side packs the recurrent
//! state and the KV blocks it owns; this module never interprets them), and a tail marker for the
//! partly filled KV block a [`crate::engine::saved_states`] entry may hold.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

/// The file's magic and format version (little-endian throughout, Strata's convention).
const MAGIC: &[u8; 8] = b"LEGSESS1";
const VERSION: u32 = 1;

/// The header: magic, version, the two fingerprints, the entry count. 32 bytes.
const HEADER_LEN: usize = 8 + 4 + 8 + 8 + 4;

/// `tail_meta`'s "no partly filled block" value.
pub const TAIL_NONE: u32 = u32::MAX;

/// Which model, and which engine configuration, a session file was written for. A file whose
/// fingerprints differ from the running engine's is refused: its bytes mean something else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionIdentity {
    /// The model's fingerprint (Strata: a sampled hash over the model inputs' roles, sizes and
    /// edges). Legion fills it from the checkpoint/GGUF metadata at wiring time.
    pub model: u64,
    /// The configuration fingerprint: everything that changes what the blob's bytes mean —
    /// engine version, KV cache types, block size, context, recurrent-layer count.
    pub config: u64,
}

impl SessionIdentity {
    /// The file-name fragment: `<model hex>-<config hex>`.
    pub fn slug(&self) -> String {
        format!("{:016x}-{:016x}", self.model, self.config)
    }

    fn matches(&self, other: &SessionIdentity) -> bool {
        self.model == other.model && self.config == other.config
    }
}

/// A FNV-1a fingerprint over length-prefixed parts (std only; Strata's own fingerprint is a
/// sampled SHA of the model files — Legion's wiring supplies whatever it computes, this only
/// folds the parts it is given).
pub fn fingerprint(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        h ^= 0xff;
        h = h.wrapping_mul(0x1000_0000_01b3);
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
}

/// One resumable position of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionEntry {
    /// The token prefix the entry summarizes.
    pub prefix: Vec<u32>,
    /// The opaque restore bytes (recurrent state + owned KV blocks, packed engine-side).
    pub blob: Vec<u8>,
    /// The partly filled KV block marker, or [`TAIL_NONE`].
    pub tail_meta: u32,
}

/// What a read produced: the identity the file carried, checked against the caller's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    pub identity: SessionIdentity,
    pub entries: Vec<SessionEntry>,
}

/// What a read may allocate: every check below runs before the matching buffer exists, so a
/// malformed or hostile file costs at most one header read.
#[derive(Debug, Clone, Copy)]
pub struct SessionReadLimits {
    /// Entries in one file.
    pub max_entries: u32,
    /// Tokens in one entry's prefix.
    pub max_prefix_tokens: u32,
    /// Bytes in one entry's blob.
    pub max_entry_bytes: u64,
    /// Bytes over the whole file.
    pub max_total_bytes: u64,
}

impl Default for SessionReadLimits {
    fn default() -> Self {
        Self {
            max_entries: 64,
            max_prefix_tokens: 4_000_000,
            max_entry_bytes: 2 << 30,
            max_total_bytes: 16 << 30,
        }
    }
}

/// The session directory: `<root>/<slug>-<n>.sess`, plus a clean-up pass over stale temporary
/// files at [`SessionStore::open`].
#[derive(Debug)]
pub struct SessionStore {
    root: PathBuf,
    /// [`Self::set_phase_limit`]'s limit.
    phase_limit: Option<std::time::Duration>,
    /// The last write's duration when it passed [`Self::phase_limit`] (`Cell` because the
    /// write takes `&self`; the cooling tree is std-only, so the worker logs it).
    last_over: std::cell::Cell<Option<std::time::Duration>>,
}

impl SessionStore {
    /// Creates `root` (parents included) and removes leftover `.tmp-*` files of past runs: a
    /// crashed writer's temporary is garbage, a live writer's is not visible under that name yet.
    pub fn open(root: impl Into<PathBuf>) -> io::Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        if let Ok(entries) = fs::read_dir(&root) {
            for e in entries.flatten() {
                let name = e.file_name();
                if name.to_string_lossy().starts_with(".tmp-") {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        Ok(Self {
            root,
            phase_limit: None,
            last_over: std::cell::Cell::new(None),
        })
    }

    /// The last write's duration when it passed the phase limit, if any.
    pub fn last_over(&self) -> Option<std::time::Duration> {
        self.last_over.get()
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Writes `identity` + `entries` atomically: exclusive 0600 temporary, write, flush, rename,
    /// directory flush. A failure before the rename unlinks the temporary and leaves whatever the
    /// final name held untouched.
    /// B11's bounded limit, in milliseconds: a write over it is reported, not killed (the
    /// phases are synchronous std::fs calls; the report is the diagnostic). 0 = off.
    pub fn set_phase_limit(&mut self, ms: u64) {
        self.phase_limit = if ms > 0 {
            Some(std::time::Duration::from_millis(ms))
        } else {
            None
        };
    }

    pub fn write(
        &self,
        name: &str,
        identity: SessionIdentity,
        entries: &[SessionEntry],
    ) -> io::Result<()> {
        let started = std::time::Instant::now();
        let final_path = self.root.join(format!("{name}.sess"));
        let tmp_path = self
            .root
            .join(format!(".tmp-{}-{}.sess", name, std::process::id()));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut file = opts.open(&tmp_path)?;
        let result = self.write_all(&mut file, identity, entries);
        match result {
            Ok(()) => {
                file.flush()?;
                file.sync_all()?;
                drop(file);
                fs::rename(&tmp_path, &final_path)?;
                // The rename is durable only once the directory entry is flushed too.
                if let Ok(dir) = File::open(&self.root) {
                    let _ = dir.sync_all();
                }
                if let Some(l) = self.phase_limit {
                    let el = started.elapsed();
                    if el > l {
                        self.last_over.set(Some(el));
                    }
                }
                Ok(())
            }
            Err(e) => {
                drop(file);
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    fn write_all(
        &self,
        file: &mut File,
        identity: SessionIdentity,
        entries: &[SessionEntry],
    ) -> io::Result<()> {
        let count: u32 = entries
            .len()
            .try_into()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many entries"))?;
        file.write_all(MAGIC)?;
        file.write_all(&VERSION.to_le_bytes())?;
        file.write_all(&identity.model.to_le_bytes())?;
        file.write_all(&identity.config.to_le_bytes())?;
        file.write_all(&count.to_le_bytes())?;
        for e in entries {
            let plen: u32 = e
                .prefix
                .len()
                .try_into()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "prefix too long"))?;
            let blen: u64 = e
                .blob
                .len()
                .try_into()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "blob too long"))?;
            file.write_all(&plen.to_le_bytes())?;
            for &t in &e.prefix {
                file.write_all(&t.to_le_bytes())?;
            }
            file.write_all(&blen.to_le_bytes())?;
            file.write_all(&e.blob)?;
            file.write_all(&e.tail_meta.to_le_bytes())?;
        }
        Ok(())
    }

    /// Reads one file, fail-closed against `limits` and `identity`.
    pub fn read(
        &self,
        path: &Path,
        identity: SessionIdentity,
        limits: SessionReadLimits,
    ) -> io::Result<Session> {
        let mut file = File::open(path)?;
        let mut header = [0u8; HEADER_LEN];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a session file",
            ));
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("session version {version}, expected {VERSION}"),
            ));
        }
        let found = SessionIdentity {
            model: u64::from_le_bytes(header[12..20].try_into().unwrap()),
            config: u64::from_le_bytes(header[20..28].try_into().unwrap()),
        };
        if !found.matches(&identity) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "session of {:016x}-{:016x}, wanted {:016x}-{:016x}",
                    found.model, found.config, identity.model, identity.config
                ),
            ));
        }
        let count = u32::from_le_bytes(header[28..HEADER_LEN].try_into().unwrap());
        if count > limits.max_entries {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{count} entries, limit {}", limits.max_entries),
            ));
        }
        let mut entries = Vec::with_capacity(count as usize);
        let mut used: u64 = 0;
        for _ in 0..count {
            let plen = read_u32(&mut file)?;
            if plen > limits.max_prefix_tokens {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "prefix of {plen} tokens, limit {}",
                        limits.max_prefix_tokens
                    ),
                ));
            }
            let plen_bytes = u64::from(plen) * 4;
            if plen_bytes > limits.max_entry_bytes || used + plen_bytes > limits.max_total_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "prefix past the byte limits",
                ));
            }
            let mut prefix = vec![0u32; plen as usize];
            for t in &mut prefix {
                *t = read_u32(&mut file)?;
            }
            used += plen_bytes;
            let blen = read_u64(&mut file)?;
            if blen > limits.max_entry_bytes || used + blen > limits.max_total_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("blob of {blen} bytes past the limits"),
                ));
            }
            let mut blob = vec![0u8; blen as usize];
            file.read_exact(&mut blob)?;
            used += blen;
            let tail_meta = read_u32(&mut file)?;
            entries.push(SessionEntry {
                prefix,
                blob,
                tail_meta,
            });
        }
        Ok(Session { identity, entries })
    }

    /// The files of `identity`, by name: what an adoption pass at start offers to the scheduler.
    /// Only headers are read, so a large unrelated directory costs one 32-byte read per file.
    pub fn adopt(&self, identity: SessionIdentity) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for e in fs::read_dir(&self.root)? {
            let e = e?;
            let path = e.path();
            if path.extension().and_then(|s| s.to_str()) != Some("sess") {
                continue;
            }
            let mut file = File::open(&path)?;
            let mut header = [0u8; HEADER_LEN];
            if file.read_exact(&mut header).is_err() {
                // a file whose header never landed (a crash mid-write): not ours to adopt
                continue;
            }
            if &header[..8] != MAGIC || header[8..12] != VERSION.to_le_bytes() {
                continue;
            }
            let found = SessionIdentity {
                model: u64::from_le_bytes(header[12..20].try_into().unwrap()),
                config: u64::from_le_bytes(header[20..28].try_into().unwrap()),
            };
            if found.matches(&identity) {
                out.push(path);
            }
        }
        out.sort();
        Ok(out)
    }

    /// Drops one adopted file (and ignores a missing one).
    pub fn remove(&self, path: &Path) -> io::Result<()> {
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}

fn read_u32(file: &mut File) -> io::Result<u32> {
    let mut b = [0u8; 4];
    file.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(file: &mut File) -> io::Result<u64> {
    let mut b = [0u8; 8];
    file.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> SessionIdentity {
        SessionIdentity {
            model: 0x0123_4567_89ab_cdef,
            config: 0xfeed_face_dead_beef,
        }
    }

    fn entry(n: u32, bytes: u8) -> SessionEntry {
        SessionEntry {
            prefix: (0..n).map(|i| i + 7).collect(),
            blob: vec![bytes; 64],
            tail_meta: TAIL_NONE,
        }
    }

    fn temp_store(tag: &str) -> (SessionStore, PathBuf) {
        let root =
            std::env::temp_dir().join(format!("legion-session-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let store = SessionStore::open(&root).unwrap();
        (store, root)
    }

    #[test]
    fn round_trip_keeps_every_entry() {
        let (store, root) = temp_store("round");
        let entries = vec![entry(10, 1), entry(0, 2), entry(4096, 3)];
        store.write("chat-a", id(), &entries).unwrap();
        let got = store
            .read(
                &root.join("chat-a.sess"),
                id(),
                SessionReadLimits::default(),
            )
            .unwrap();
        assert_eq!(got.identity, id());
        assert_eq!(got.entries, entries);
        // 0600 and no leftover temporary
        let meta = fs::metadata(root.join("chat-a.sess")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }
        let _ = meta;
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_second_write_replaces_the_file() {
        let (store, root) = temp_store("replace");
        store.write("chat-a", id(), &[entry(1, 1)]).unwrap();
        store
            .write("chat-a", id(), &[entry(2, 2), entry(3, 3)])
            .unwrap();
        let got = store
            .read(
                &root.join("chat-a.sess"),
                id(),
                SessionReadLimits::default(),
            )
            .unwrap();
        assert_eq!(got.entries.len(), 2);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn another_model_or_geometry_is_refused() {
        let (store, root) = temp_store("identity");
        store.write("chat-a", id(), &[entry(1, 1)]).unwrap();
        let other = SessionIdentity {
            model: id().model,
            config: id().config ^ 1,
        };
        let err = store
            .read(
                &root.join("chat-a.sess"),
                other,
                SessionReadLimits::default(),
            )
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // and adoption offers nothing to the other identity
        assert!(store.adopt(other).unwrap().is_empty());
        assert_eq!(store.adopt(id()).unwrap().len(), 1);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn limits_refuse_before_allocating() {
        let (store, root) = temp_store("limits");
        store.write("chat-a", id(), &[entry(5000, 200)]).unwrap();
        let tight = SessionReadLimits {
            max_entries: 64,
            max_prefix_tokens: 100,
            max_entry_bytes: 2 << 30,
            max_total_bytes: 16 << 30,
        };
        assert!(
            store
                .read(&root.join("chat-a.sess"), id(), tight)
                .unwrap_err()
                .to_string()
                .contains("prefix of 5000")
        );
        let tight = SessionReadLimits {
            max_entries: 0, // one entry in the file: even a zero budget refuses it
            ..SessionReadLimits::default()
        };
        assert!(
            store
                .read(&root.join("chat-a.sess"), id(), tight)
                .unwrap_err()
                .to_string()
                .contains("entries")
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_truncated_file_is_refused_not_panicked() {
        let (store, root) = temp_store("truncated");
        store
            .write("chat-a", id(), &[entry(10, 1), entry(10, 2)])
            .unwrap();
        let path = root.join("chat-a.sess");
        let len = fs::metadata(&path).unwrap().len();
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 20)
            .unwrap();
        assert!(
            store
                .read(&path, id(), SessionReadLimits::default())
                .is_err()
        );
        // adoption is header-only and cheap: the truncated file is offered, and the read refuses it
        let found = store.adopt(id()).unwrap();
        assert_eq!(found.len(), 1);
        assert!(
            store
                .read(&found[0], id(), SessionReadLimits::default())
                .is_err()
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn adoption_lists_matching_files_sorted() {
        let (store, root) = temp_store("adopt");
        store.write("b", id(), &[entry(1, 1)]).unwrap();
        store.write("a", id(), &[entry(1, 1)]).unwrap();
        store
            .write("c", SessionIdentity { config: 7, ..id() }, &[entry(1, 1)])
            .unwrap();
        fs::write(root.join(".tmp-stale-x.sess"), b"garbage").unwrap();
        fs::write(root.join("notes.txt"), b"not a session").unwrap();
        let found = store.adopt(id()).unwrap();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(
            names[0].starts_with('a') && names[1].starts_with('b'),
            "{names:?}"
        );
        // open() cleans the stale temporaries
        drop(store);
        let reopened = SessionStore::open(&root).unwrap();
        let left: Vec<String> = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!left.iter().any(|n| n.starts_with(".tmp-")), "{left:?}");
        fs::remove_dir_all(&root).unwrap();
        let _ = reopened;
    }

    #[test]
    fn fingerprint_is_stable_and_part_sensitive() {
        assert_eq!(fingerprint(&[b"ab", b"cd"]), fingerprint(&[b"ab", b"cd"]));
        assert_ne!(fingerprint(&[b"ab", b"cd"]), fingerprint(&[b"a", b"bcd"]));
        assert_ne!(fingerprint(&[b"ab"]), fingerprint(&[b"ab", b""]));
    }
}
