use super::*;

/// The listed-pool tables as `QsaInputs::fill` built them before #1247.
fn old_fill(
    seqs: &[(Vec<u32>, usize)],
    kpool: usize,
    block: usize,
    n_pool: usize,
    sentinel: i32,
    pad: i32,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let cell = |blocks: &[u32], p: usize| (blocks[p / block] as usize * block + p % block) as i32;
    let mut pool_cells = Vec::new();
    let mut pool_bias: Vec<f32> = Vec::new();
    let mut pool_idxs = Vec::new();
    for (blocks, end) in seqs {
        for b in 0..end / kpool {
            let last = b * kpool + kpool - 1;
            pool_cells.push(cell(blocks, last));
            pool_bias.push(b as f32 * 1e-30);
            pool_idxs.extend((0..kpool).map(|k| (b * kpool + k) as i32));
        }
    }
    pool_idxs.resize(n_pool * kpool, sentinel);
    pool_cells.resize(n_pool, pad);
    pool_bias.resize(n_pool, 0.0);
    (pool_cells, pool_idxs, pool_bias)
}

/// Sequences of `ends` positions, each with a block table of shuffled cache blocks.
fn seqs(ends: &[usize], block: usize) -> Vec<(Vec<u32>, usize)> {
    let mut next = 7u32;
    ends.iter()
        .map(|&end| {
            let n = end.div_ceil(block) + 1;
            let t = (0..n)
                .map(|_| {
                    next = next.wrapping_mul(1_103_515_245).wrapping_add(12345) % 100_003;
                    next
                })
                .collect();
            (t, end)
        })
        .collect()
}

fn listing(s: &[(Vec<u32>, usize)], kpool: usize) -> Vec<PoolSeq<'_>> {
    s.iter()
        .map(|(t, end)| PoolSeq {
            blocks: t,
            n_pools: end / kpool,
        })
        .collect()
}

#[test]
fn host_tables_match_the_old_fill() {
    let (kpool, block) = (4, 64);
    for ends in [
        vec![1usize],
        vec![3, 4, 5],
        vec![8_002, 63, 64, 65, 131_073],
        vec![0, 4097, 2],
    ] {
        let s = seqs(&ends, block);
        let n: usize = ends.iter().map(|e| e / kpool).sum::<usize>() + 37;
        let want = old_fill(&s, kpool, block, n, i32::MAX, 9_999);
        let got = host(&listing(&s, kpool), kpool, block, n, i32::MAX, 9_999);
        assert_eq!(got.0, want.0);
        assert_eq!(got.1, want.1);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.2), bits(&want.2));
    }
}

#[test]
fn blocks_used_covers_the_last_pool() {
    let (kpool, block) = (4, 64);
    for end in [0usize, 3, 4, 63, 64, 65, 128, 1000] {
        let s = PoolSeq {
            blocks: &[],
            n_pools: end / kpool,
        };
        let n = blocks_used(&s, kpool, block);
        if s.n_pools > 0 {
            let last = s.n_pools * kpool - 1;
            assert_eq!(n, last / block + 1, "end {end}");
        } else {
            assert_eq!(n, 0);
        }
    }
}

#[test]
fn gen_reads_its_descriptors_and_block_tables() {
    let (kpool, block) = (4, 64);
    let s = seqs(&[300, 0, 4100], block);
    let list = listing(&s, kpool);
    // The pinned layout `PinnedIo::write_pools` writes: the descriptors, then each table.
    let mut pinned = vec![0u8; 256];
    let mut descs = Vec::new();
    let mut first = 0u32;
    for p in &list {
        let at = pinned.len();
        let n = blocks_used(p, kpool, block);
        pinned.extend(p.blocks[..n].iter().flat_map(|b| b.to_ne_bytes()));
        pinned.resize(at + (4 * n.max(1)).next_multiple_of(256), 0);
        descs.extend([first, p.n_pools as u32, at as u32, 0]);
        first += p.n_pools as u32;
    }
    let at_descs = 16;
    for (i, w) in descs.iter().enumerate() {
        pinned[at_descs + 4 * i..at_descs + 4 * i + 4].copy_from_slice(&w.to_ne_bytes());
    }
    let n_pool = first as usize + 5;
    let g = Gen {
        cells: 0,
        idxs: 0,
        bias: 0,
        seqs: at_descs as u32,
        n_seqs: list.len() as u32,
        n_pool: n_pool as u32,
        kpool: kpool as u32,
        block: block as u32,
        sentinel: 77,
        pad: -3,
        _pad: 0,
    };
    let got = g.host_tables(&pinned);
    let want = host(&list, kpool, block, n_pool, 77, -3);
    assert_eq!(got.0, want.0);
    assert_eq!(got.1, want.1);
    assert_eq!(got.2, want.2);
    let r = g.ranges();
    assert_eq!(r[1].1 - r[1].0, 4 * (n_pool * kpool) as u64);
}
