//! The router matmul's cells: whole grid cells from the step's first token, then the rest.

use super::*;

#[test]
fn no_grid_or_small_step_is_one_matmul() {
    assert_eq!(cuts(16384, 0), vec![(0, 16384)]);
    assert_eq!(cuts(4096, 4096), vec![(0, 4096)]);
    assert_eq!(cuts(61, 4096), vec![(0, 61)]);
}

#[test]
fn whole_cells_then_the_rest() {
    assert_eq!(
        cuts(16384, 4096),
        vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4096)]
    );
    // A folded last part (#1183's fold): its own matmul, as a step of only those tokens.
    assert_eq!(
        cuts(16346, 4096),
        vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4058)]
    );
    assert_eq!(cuts(8193, 4096), vec![(0, 4096), (4096, 4096), (8192, 1)]);
}

#[test]
fn cells_cover_the_step_once() {
    for n in [1usize, 17, 4095, 4097, 12_288, 16_383, 40_000] {
        for cell in [0usize, 1024, 4096] {
            let c = cuts(n, cell);
            assert_eq!(c[0].0, 0);
            assert!(c.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
            assert_eq!(c.iter().map(|p| p.1).sum::<usize>(), n);
        }
    }
}

#[test]
fn check_cell_takes_the_default_and_the_4k_grid() {
    assert!(check_cell(0, 1 << 20).is_ok());
    assert!(check_cell(4096, 16384).is_ok());
    assert!(check_cell(4096, 4096).is_ok());
    assert!(check_cell(MIN_CELL, MIN_CELL * MAX_CELLS).is_ok());
}

#[test]
fn check_cell_refuses_tiny_cells_and_too_many_per_step() {
    assert!(check_cell(1, 16384).is_err());
    assert!(check_cell(MIN_CELL - 1, 1024).is_err());
    // 16,384 tokens on a 256 grid: 64 cells.
    assert!(check_cell(256, 16384).is_err());
    assert!(check_cell(MIN_CELL, MIN_CELL * MAX_CELLS + 1).is_err());
}
