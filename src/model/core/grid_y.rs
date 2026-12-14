//! CUDA takes at most [`MAX_GRID_Y`] blocks along a grid's y (and z) axis. A kernel with one y
//! row per token (or per token and sequence) launched for a bigger step fails with an invalid
//! configuration. Its launcher runs such a step as several launches instead, each over one
//! range of rows from [`chunks`], and tells the kernel its first row, which the kernel adds to
//! `blockIdx.y`. Each row is computed the same way whatever launch it lands in, so the split
//! changes no value, and a step of at most [`MAX_GRID_Y`] rows is the one launch it was before.

/// CUDA's limit on a grid's y and z dimensions.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const MAX_GRID_Y: i64 = 65_535;

/// The ranges `(first, count)` of the launches over `rows` grid rows: consecutive, in order,
/// covering every row once, each at most [`MAX_GRID_Y`] long. No ranges for `rows <= 0`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn chunks(rows: i64) -> impl Iterator<Item = (i64, i64)> {
    (0..rows.max(0))
        .step_by(MAX_GRID_Y as usize)
        .map(move |y0| (y0, (rows - y0).min(MAX_GRID_Y)))
}

#[cfg(test)]
mod tests;
