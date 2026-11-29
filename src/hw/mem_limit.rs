//! The host memory this process may use when that is less than the machine's: a memory cgroup
//! limit (`memory.max` / `memory.high` of the process's cgroup or of any ancestor; cgroup v1's
//! `memory.limit_in_bytes`) or a cpuset that leaves out some of the memory nodes. Host RAM
//! admission ([`crate::residency::lookup_table::MemInfo::read`]) takes the smaller of this and
//! `/proc/meminfo`, so a service with `MemoryMax=` sizes its RAM tiers to that instead of the
//! whole machine. With no such limit (the usual case) nothing changes.

use std::fs;
use std::path::{Path, PathBuf};

use super::numa::{memory_bytes, parse_cpulist};

/// A bound on the host memory the process may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    /// Bytes the process may use at most (the tightest limit).
    pub limit: u64,
    /// Bytes of that still free: the least, over the limits, of the limit less what is in use,
    /// page cache and reclaimable slab counting as free (the kernel reclaims them first).
    pub headroom: u64,
    /// What sets it (for the log).
    pub source: Source,
}

/// What a [`Bound`] comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Cgroup,
    Cpuset,
}

impl Bound {
    /// The tighter of two bounds, each value on its own.
    fn and(self, o: Self) -> Self {
        Self {
            limit: self.limit.min(o.limit),
            headroom: self.headroom.min(o.headroom),
            source: if o.limit < self.limit {
                o.source
            } else {
                self.source
            },
        }
    }
}

/// The bound on this process's host memory, if any: [`cgroup`] and [`cpuset`], the tighter.
pub fn bound() -> Option<Bound> {
    let cg = cgroup();
    let cs = cpuset();
    match (cg, cs) {
        (Some(a), Some(b)) => Some(a.and(b)),
        (a, b) => a.or(b),
    }
}

/// The memory cgroup's bound on this process ([`cgroup_from`] on `/proc/self`).
pub fn cgroup() -> Option<Bound> {
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let mounts = fs::read_to_string("/proc/self/mountinfo").ok()?;
    cgroup_from(&groups, &mounts)
}

/// The tightest memory limit over the process's cgroup (`groups`: `/proc/self/cgroup`) and its
/// ancestors, up to the root of the hierarchy as mounted (`mounts`: `/proc/self/mountinfo`;
/// in a container, the container's own). cgroup v2 first: per level the smaller of
/// `memory.max` and `memory.high` ("max": none); else cgroup v1's `memory.limit_in_bytes`.
/// `None`: no level limits memory, or no hierarchy is mounted.
pub fn cgroup_from(groups: &str, mounts: &str) -> Option<Bound> {
    let v2 = groups
        .lines()
        .find_map(|l| l.strip_prefix("0::"))
        .and_then(|path| Some((mount_of(mounts, "cgroup2", None, path)?, path)))
        .and_then(|((root, at), path)| walk(&leaf(&root, &at, path), &at, V2));
    v2.or_else(|| {
        let path = groups.lines().find_map(|l| {
            let mut f = l.splitn(3, ':');
            let (_, ctrls, path) = (f.next()?, f.next()?, f.next()?);
            ctrls.split(',').any(|c| c == "memory").then_some(path)
        })?;
        let (root, at) = mount_of(mounts, "cgroup", Some("memory"), path)?;
        walk(&leaf(&root, &at, path), &at, V1)
    })
}

/// One hierarchy's file names.
struct Files {
    /// Limits (the smallest counts); "max" or a value past any machine's memory is none.
    limits: &'static [&'static str],
    current: &'static str,
    /// Keys of `memory.stat` that count as free (page cache, reclaimable slab).
    free: &'static [&'static str],
}

const V2: Files = Files {
    limits: &["memory.max", "memory.high"],
    current: "memory.current",
    free: &["active_file", "inactive_file", "slab_reclaimable"],
};

const V1: Files = Files {
    limits: &["memory.limit_in_bytes"],
    current: "memory.usage_in_bytes",
    free: &["total_active_file", "total_inactive_file"],
};

/// cgroup v1 writes "no limit" as the largest page-aligned `i64`; past this is none.
const NO_LIMIT: u64 = 1 << 62;

/// `(root, mount point)` of the mount of `fstype` (with super option `option`, if given) to
/// read cgroup `path` under: of the mounts whose root is `path` or one of its ancestors, the
/// one with the shortest root (it shows the most of `path`'s ancestors to [`walk`]; the first
/// such mount on a tie), so a bind mount of an unrelated subtree listed before the full
/// hierarchy does not hide `path`. With none, the first mount of `fstype`: a cgroup
/// namespace's mount root need not be a prefix of the path it shows.
fn mount_of(
    mounts: &str,
    fstype: &str,
    option: Option<&str>,
    path: &str,
) -> Option<(String, PathBuf)> {
    let all: Vec<(String, PathBuf)> = mounts
        .lines()
        .filter_map(|l| {
            // id parent major:minor root mount-point options [optional...] - fstype source super
            let (pre, post) = l.split_once(" - ")?;
            let mut post = post.split_whitespace();
            let (ty, _, sup) = (post.next()?, post.next()?, post.next().unwrap_or(""));
            if ty != fstype || option.is_some_and(|o| !sup.split(',').any(|s| s == o)) {
                return None;
            }
            let mut pre = pre.split_whitespace().skip(3);
            let (root, at) = (pre.next()?, pre.next()?);
            Some((unescape(root), PathBuf::from(unescape(at))))
        })
        .collect();
    all.iter()
        .filter(|(root, _)| Path::new(path).starts_with(root))
        .min_by_key(|(root, _)| Path::new(root).components().count())
        .or(all.first())
        .cloned()
}

/// mountinfo's octal escapes (`\040` a space).
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let oct = b
            .get(i + 1..i + 4)
            .filter(|d| b[i] == b'\\' && d.iter().all(|c| (b'0'..=b'7').contains(c)));
        match oct {
            Some(d) => {
                out.push(
                    d.iter()
                        .fold(0u8, |v, c| v.wrapping_mul(8).wrapping_add(c - b'0')),
                );
                i += 4;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The directory of cgroup `path` under the hierarchy mounted at `at` with root `root`; the
/// mount point itself when `path` is not under `root` (a cgroup namespace shows "/").
fn leaf(root: &str, at: &Path, path: &str) -> PathBuf {
    let rel = Path::new(path)
        .strip_prefix(root)
        .ok()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let rel = rel.strip_prefix("/").unwrap_or(&rel);
    let dir = at.join(rel);
    // A path with ".." (never from the kernel) stays at the mount point.
    if dir.starts_with(at)
        && !rel
            .components()
            .any(|c| c == std::path::Component::ParentDir)
    {
        dir
    } else {
        at.to_path_buf()
    }
}

/// The tightest limit from `dir` up to `top` (both included).
fn walk(dir: &Path, top: &Path, files: Files) -> Option<Bound> {
    let mut best: Option<Bound> = None;
    let mut dir = dir;
    loop {
        if let Some(b) = level(dir, &files) {
            best = Some(best.map_or(b, |a| a.and(b)));
        }
        if dir == top {
            break;
        }
        match dir.parent() {
            Some(p) if p.starts_with(top) => dir = p,
            _ => break,
        }
    }
    best
}

/// One cgroup's limit and headroom, if it limits memory.
fn level(dir: &Path, files: &Files) -> Option<Bound> {
    let read = |name: &str| fs::read_to_string(dir.join(name)).ok();
    let limit = files
        .limits
        .iter()
        .filter_map(|&f| read(f).and_then(|s| parse_limit(&s)))
        .min()?;
    let current = read(files.current)
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let free = read("memory.stat").map_or(0, |s| stat_sum(&s, files.free));
    Some(Bound {
        limit,
        headroom: headroom(limit, current, free),
        source: Source::Cgroup,
    })
}

/// A limit file's value: `None` for "max" (none), unreadable text or cgroup v1's none.
pub(crate) fn parse_limit(s: &str) -> Option<u64> {
    let s = s.trim();
    if s == "max" {
        return None;
    }
    s.parse::<u64>().ok().filter(|&v| v < NO_LIMIT)
}

/// The sum of `keys` in a `memory.stat` (`key value` lines).
pub(crate) fn stat_sum(stat: &str, keys: &[&str]) -> u64 {
    stat.lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(k, _)| keys.contains(k))
        .filter_map(|(_, v)| v.trim().parse::<u64>().ok())
        .fold(0u64, u64::saturating_add)
}

/// What is free under `limit` with `current` in use, `free` of which is reclaimable.
pub(crate) fn headroom(limit: u64, current: u64, free: u64) -> u64 {
    limit
        .saturating_sub(current.saturating_sub(free.min(current)))
        .min(limit)
}

/// The cpuset's bound on this process ([`cpuset_from`] on `/proc/self/status`).
pub fn cpuset() -> Option<Bound> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let nodes = Path::new("/sys/devices/system/node");
    let has = fs::read_to_string(nodes.join("has_memory")).ok()?;
    cpuset_from(&status, &has, nodes)
}

/// The memory of the nodes the process may allocate on (`status`: its `Mems_allowed_list`),
/// when that leaves out nodes with memory (`has_memory`); per node from `nodes/node<N>/meminfo`
/// (free: `MemFree` and the node's page cache and reclaimable slab). `None`: every node with
/// memory is allowed.
pub fn cpuset_from(status: &str, has_memory: &str, nodes: &Path) -> Option<Bound> {
    let allowed = parse_cpulist(
        status
            .lines()
            .find_map(|l| l.strip_prefix("Mems_allowed_list:"))?,
    );
    let has = parse_cpulist(has_memory);
    if allowed.is_empty() || has.iter().all(|n| allowed.contains(n)) {
        return None;
    }
    let (mut limit, mut free) = (0u64, 0u64);
    for n in has.iter().filter(|n| allowed.contains(n)) {
        let Ok(info) = fs::read_to_string(nodes.join(format!("node{n}/meminfo"))) else {
            continue;
        };
        let kb = |key: &str| memory_bytes(&info, key).unwrap_or(0);
        limit = limit.saturating_add(kb("MemTotal:"));
        let node_free = [
            "MemFree:",
            "Active(file):",
            "Inactive(file):",
            "SReclaimable:",
        ]
        .iter()
        .map(|&k| kb(k))
        .fold(0u64, u64::saturating_add);
        free = free.saturating_add(node_free);
    }
    (limit > 0).then_some(Bound {
        limit,
        headroom: free.min(limit),
        source: Source::Cpuset,
    })
}

#[cfg(test)]
mod tests;
