use std::fs;
use std::path::Path;

use super::*;

const GIB: u64 = 1 << 30;

/// A cgroup directory under `root` with these files.
fn group(root: &Path, path: &str, files: &[(&str, String)]) {
    let dir = root.join(path);
    fs::create_dir_all(&dir).unwrap();
    for (name, text) in files {
        fs::write(dir.join(name), text).unwrap();
    }
}

fn v2_mount(at: &Path) -> String {
    format!(
        "25 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw\n\
         36 27 0:31 / {} rw,nosuid,nodev,noexec,relatime shared:9 - cgroup2 cgroup2 rw,nsdelegate\n",
        at.display()
    )
}

fn stat(file: u64, slab: u64) -> String {
    format!(
        "anon 1234\nfile {file}\nactive_file {}\ninactive_file {}\nslab_reclaimable {slab}\n\
         slab_unreclaimable 99\n",
        file / 2,
        file - file / 2
    )
}

#[test]
fn limits_parse_max_and_cgroup_v1_none_as_no_limit() {
    assert_eq!(parse_limit("max\n"), None);
    assert_eq!(parse_limit("28991029248\n"), Some(27 * GIB));
    assert_eq!(parse_limit("9223372036854771712\n"), None);
    assert_eq!(parse_limit("garbage"), None);
    assert_eq!(stat_sum(&stat(10, 3), V2.free), 13);
    // Page cache counts as free; never more than the limit, never below zero.
    assert_eq!(headroom(27 * GIB, 20 * GIB, 8 * GIB), 15 * GIB);
    assert_eq!(headroom(27 * GIB, 30 * GIB, 0), 0);
    assert_eq!(headroom(27 * GIB, GIB, 4 * GIB), 27 * GIB);
}

#[test]
fn no_limit_at_any_level_is_no_bound() {
    let dir = tempfile::tempdir().unwrap();
    let cg = dir.path().join("cg");
    // The root has no memory.max; every level below says "max".
    group(&cg, "", &[("memory.stat", stat(GIB, 0))]);
    for p in [
        "user.slice",
        "user.slice/user-1000.slice",
        "user.slice/user-1000.slice/s.scope",
    ] {
        group(
            &cg,
            p,
            &[
                ("memory.max", "max\n".into()),
                ("memory.high", "max\n".into()),
                ("memory.current", format!("{}\n", 5 * GIB)),
                ("memory.stat", stat(GIB, 0)),
            ],
        );
    }
    let groups = "0::/user.slice/user-1000.slice/s.scope\n";
    assert_eq!(cgroup_from(groups, &v2_mount(&cg)), None);
    // No cgroup2 mount, or no v2 line: nothing to read.
    assert_eq!(
        cgroup_from(groups, "25 1 259:2 / / rw - ext4 /dev/x rw\n"),
        None
    );
    assert_eq!(cgroup_from("", &v2_mount(&cg)), None);
}

#[test]
fn the_tightest_of_nested_limits_bounds_the_process() {
    let dir = tempfile::tempdir().unwrap();
    let cg = dir.path().join("cg");
    group(&cg, "", &[("memory.stat", stat(0, 0))]);
    // A slice of 32 GiB (12 in use by others and this scope) over a scope of 27 GiB.
    group(
        &cg,
        "app.slice",
        &[
            ("memory.max", format!("{}\n", 32 * GIB)),
            ("memory.high", "max\n".into()),
            ("memory.current", format!("{}\n", 12 * GIB)),
            ("memory.stat", stat(2 * GIB, 0)),
        ],
    );
    group(
        &cg,
        "app.slice/run.scope",
        &[
            ("memory.max", format!("{}\n", 27 * GIB)),
            ("memory.high", "max\n".into()),
            ("memory.current", format!("{}\n", 3 * GIB)),
            ("memory.stat", stat(GIB, GIB)),
        ],
    );
    let groups = "0::/app.slice/run.scope\n";
    let b = cgroup_from(groups, &v2_mount(&cg)).unwrap();
    assert_eq!(b.limit, 27 * GIB);
    // The scope has 27 - (3 - 2) = 26 free; the slice 32 - (12 - 2) = 22: the slice's
    // others hold the rest.
    assert_eq!(b.headroom, 22 * GIB);
    assert_eq!(b.source, Source::Cgroup);
    // memory.high below memory.max is the limit (the kernel throttles and reclaims there).
    fs::write(
        cg.join("app.slice/run.scope/memory.high"),
        format!("{}\n", 20 * GIB),
    )
    .unwrap();
    let b = cgroup_from(groups, &v2_mount(&cg)).unwrap();
    assert_eq!((b.limit, b.headroom), (20 * GIB, 19 * GIB));
    // A level that cannot be read is skipped, not taken as no memory.
    fs::remove_dir_all(cg.join("app.slice/run.scope")).unwrap();
    let b = cgroup_from(groups, &v2_mount(&cg)).unwrap();
    assert_eq!((b.limit, b.headroom), (32 * GIB, 22 * GIB));
}

#[test]
fn a_container_reads_its_own_cgroup_at_the_mount_point() {
    let dir = tempfile::tempdir().unwrap();
    let cg = dir.path().join("sys fs");
    group(
        &cg,
        "",
        &[
            ("memory.max", format!("{}\n", 16 * GIB)),
            ("memory.current", format!("{}\n", 4 * GIB)),
            ("memory.stat", stat(0, 0)),
        ],
    );
    // mountinfo escapes the space in the mount point.
    let at = cg.display().to_string().replace(' ', "\\040");
    let ns = format!("36 27 0:31 / {at} rw - cgroup2 cgroup2 rw\n");
    let b = cgroup_from("0::/\n", &ns).unwrap();
    assert_eq!((b.limit, b.headroom), (16 * GIB, 12 * GIB));
    // Without a cgroup namespace the mount's root is the container's path.
    let bind = format!("36 27 0:31 /docker/abc {at} rw - cgroup2 cgroup2 rw\n");
    let b = cgroup_from("0::/docker/abc\n", &bind).unwrap();
    assert_eq!(b.limit, 16 * GIB);
    // A path outside the mount's root (or with "..") stays at the mount point.
    let b = cgroup_from("0::/elsewhere/../..\n", &bind).unwrap();
    assert_eq!(b.limit, 16 * GIB);
}

#[test]
fn the_cgroup2_mount_that_holds_the_process_is_read() {
    let dir = tempfile::tempdir().unwrap();
    // The full hierarchy: a slice of 24 GiB over the process's scope of 40 GiB.
    let full = dir.path().join("full");
    group(&full, "", &[("memory.stat", stat(0, 0))]);
    group(
        &full,
        "app.slice",
        &[
            ("memory.max", format!("{}\n", 24 * GIB)),
            ("memory.current", format!("{}\n", 4 * GIB)),
        ],
    );
    group(
        &full,
        "app.slice/run.scope",
        &[
            ("memory.max", format!("{}\n", 40 * GIB)),
            ("memory.current", format!("{}\n", 2 * GIB)),
        ],
    );
    // An unrelated subtree bind-mounted elsewhere, with a limit of its own.
    let other = dir.path().join("other");
    group(
        &other,
        "",
        &[
            ("memory.max", format!("{}\n", 2 * GIB)),
            ("memory.current", "0\n".into()),
        ],
    );
    // The process's own scope bind-mounted too: it shows the scope, not the slice above it.
    let scope = dir.path().join("scope");
    group(
        &scope,
        "",
        &[
            ("memory.max", format!("{}\n", 40 * GIB)),
            ("memory.current", format!("{}\n", 2 * GIB)),
        ],
    );
    let line = |id: u32, root: &str, at: &Path| {
        format!(
            "{id} 27 0:31 {root} {} rw - cgroup2 cgroup2 rw\n",
            at.display()
        )
    };
    let groups = "0::/app.slice/run.scope\n";
    // The unrelated bind mount first, the full hierarchy later: the full one, up to the slice.
    let mounts = line(40, "/other", &other) + &line(36, "/", &full);
    let b = cgroup_from(groups, &mounts).unwrap();
    assert_eq!((b.limit, b.headroom), (24 * GIB, 20 * GIB));
    // With the scope's own bind mount listed first too: the full hierarchy still (it shows
    // the slice's limit, the scope's mount does not).
    let mounts = line(40, "/other", &other)
        + &line(41, "/app.slice/run.scope", &scope)
        + &line(36, "/", &full);
    let b = cgroup_from(groups, &mounts).unwrap();
    assert_eq!(b.limit, 24 * GIB);
    // Only the scope's mount holds the process: the scope's limit.
    let mounts = line(40, "/other", &other) + &line(41, "/app.slice/run.scope", &scope);
    let b = cgroup_from(groups, &mounts).unwrap();
    assert_eq!((b.limit, b.headroom), (40 * GIB, 38 * GIB));
    // A root that only shares a prefix of the name is not an ancestor ("/app" of
    // "/app.slice").
    let mounts = line(40, "/app", &other) + &line(36, "/", &full);
    assert_eq!(cgroup_from(groups, &mounts).unwrap().limit, 24 * GIB);
    // No mount holds the path (a cgroup namespace): the first one's mount point, as before.
    let b = cgroup_from("0::/elsewhere\n", &line(40, "/other", &other)).unwrap();
    assert_eq!(b.limit, 2 * GIB);
}

#[test]
fn cgroup_v1_is_read_when_v2_has_no_memory_controller() {
    let dir = tempfile::tempdir().unwrap();
    let (unified, memory) = (dir.path().join("unified"), dir.path().join("memory"));
    group(&unified, "svc", &[("cgroup.procs", "1\n".into())]);
    group(
        &memory,
        "",
        &[
            ("memory.limit_in_bytes", "9223372036854771712\n".into()),
            ("memory.usage_in_bytes", format!("{}\n", 50 * GIB)),
        ],
    );
    group(
        &memory,
        "svc",
        &[
            ("memory.limit_in_bytes", format!("{}\n", 16 * GIB)),
            ("memory.usage_in_bytes", format!("{}\n", 6 * GIB)),
            (
                "memory.stat",
                format!("cache 1\ntotal_active_file {GIB}\ntotal_inactive_file {GIB}\n"),
            ),
        ],
    );
    let mounts = format!(
        "30 25 0:26 / {} rw - cgroup2 cgroup2 rw\n\
         31 25 0:27 / {} rw - cgroup cgroup rw,cpu,cpuacct\n\
         32 25 0:28 / {} rw - cgroup cgroup rw,memory\n",
        unified.display(),
        dir.path().join("cpu").display(),
        memory.display()
    );
    let groups = "5:cpu,cpuacct:/svc\n4:memory:/svc\n0::/svc\n";
    let b = cgroup_from(groups, &mounts).unwrap();
    assert_eq!((b.limit, b.headroom), (16 * GIB, 12 * GIB));
}

fn node(dir: &Path, id: u32, total_gib: u64, free_gib: u64) {
    let n = dir.join(format!("node{id}"));
    fs::create_dir_all(&n).unwrap();
    let kb = |g: u64| g * GIB / 1024;
    fs::write(
        n.join("meminfo"),
        format!(
            "Node {id} MemTotal:       {} kB\nNode {id} MemFree:        {} kB\n\
             Node {id} Active(file):   {} kB\nNode {id} Inactive(file): {} kB\n\
             Node {id} SReclaimable:   {} kB\n",
            kb(total_gib),
            kb(free_gib),
            kb(1),
            kb(1),
            kb(1)
        ),
    )
    .unwrap();
}

#[test]
fn a_cpuset_without_some_memory_nodes_bounds_to_its_own() {
    let dir = tempfile::tempdir().unwrap();
    node(dir.path(), 0, 256, 100);
    node(dir.path(), 8, 256, 200);
    for g in 252..256 {
        node(dir.path(), g, 16, 16);
    }
    let has = "0,8,252-255\n";
    let status =
        |mems: &str| format!("Name:\tlegion\nMems_allowed:\t...\nMems_allowed_list:\t{mems}\n");
    // Every node with memory allowed (an AC922's CPU and GPU nodes): no bound.
    assert_eq!(cpuset_from(&status("0,8,252-255"), has, dir.path()), None);
    assert_eq!(cpuset_from(&status("0-255"), has, dir.path()), None);
    // Node 8 only: its memory, MemFree plus page cache and reclaimable slab free.
    let b = cpuset_from(&status("8"), has, dir.path()).unwrap();
    assert_eq!(
        (b.limit, b.headroom, b.source),
        (256 * GIB, 203 * GIB, Source::Cpuset)
    );
    let b = cpuset_from(&status("0,8"), has, dir.path()).unwrap();
    assert_eq!((b.limit, b.headroom), (512 * GIB, 306 * GIB));
    // No Mems_allowed_list (not Linux as expected): no bound.
    assert_eq!(cpuset_from("Name:\tlegion\n", has, dir.path()), None);
}

#[test]
fn bounds_combine_value_by_value() {
    let a = Bound {
        limit: 27 * GIB,
        headroom: 20 * GIB,
        source: Source::Cgroup,
    };
    let b = Bound {
        limit: 64 * GIB,
        headroom: 10 * GIB,
        source: Source::Cpuset,
    };
    let c = a.and(b);
    assert_eq!(
        (c.limit, c.headroom, c.source),
        (27 * GIB, 10 * GIB, Source::Cgroup)
    );
    assert_eq!(b.and(a), c);
}
