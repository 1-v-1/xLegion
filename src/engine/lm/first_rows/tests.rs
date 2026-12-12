use super::*;

#[test]
fn reads_ahead_the_first_chunk_only() {
    // A short prompt: all of it.
    assert_eq!(ahead_len(120, 2048, 4096), 120);
    // A long one: its first chunk.
    assert_eq!(ahead_len(8192, 2048, 4096), 2048);
    // The step's token budget caps the chunk.
    assert_eq!(ahead_len(8192, 2048, 1024), 1024);
    // Nothing to read for an empty prompt.
    assert_eq!(ahead_len(0, 2048, 4096), 0);
    // Zero settings are taken as one token per step.
    assert_eq!(ahead_len(10, 0, 0), 1);
}

#[test]
fn first_cell_cap_reads_ahead_one_cell() {
    // The big steps' default (#1375): an 8K prompt's first step takes one 4,096 cell, so only
    // those rows are read ahead (its fill waits for them).
    let chunk = crate::engine::lm::grid::first_take(16_384, 4_096, false);
    assert_eq!(ahead_len(8_253, chunk, 16_384), 4_096);
    // Without the cap: the whole step's chunk, as before.
    let chunk = crate::engine::lm::grid::first_take(16_384, 0, false);
    assert_eq!(ahead_len(8_253, chunk, 16_384), 8_253);
}
