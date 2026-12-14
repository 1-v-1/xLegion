//! Grouped expert matmuls for the prompt steps ggml-cuda runs through its per-expert host loop
//! (#1369): `mul_mat_id` of Q4_K, Q5_K and Q6_K expert stacks on a V100 for steps of
//! [`MIN_TOKENS`] tokens or more, every output with the bits ggml's loop gives it.
//!
//! On a V100 ggml-cuda takes MMVQ for `mul_mat_id` steps of up to 8 tokens and MMQ below 64; a
//! bigger step (every prompt step of a 300-2K-token prompt) goes through
//! `ggml_cuda_mul_mat_id`'s fallback: the ids copied to the host (two stream syncs), then one
//! `ggml_cuda_mul_mat` per expert the step routes to. With ~300 experts touched per layer that is
//! thousands of small launches per layer, and the GPUs sit idle about half of a short prompt's
//! prefill (#1369's profile). Each expert's product there is ggml's dense matmul of its own `c`
//! pairs, so its bits depend on `c`:
//! - `c` up to ggml's MMVQ bound (5 for Q4_K, 6 for Q5_K, 7 for Q6_K): MMVQ's chain,
//! - `c` up to 63: MMQ's dp4a chain under its stream-k split (one expert's few tiles over all
//!   SMs, then the fixup),
//! - 64 and more: the weights dequantized to F16 and `cublasGemmEx`.
//!
//! The op (`src/cuda/mmid_group.cu`) reads the ids once (one sync), quantizes the activation rows
//! the two ways ggml does, runs every MMVQ expert in two launches and every MMQ expert in one,
//! each with that chain, and gives the experts of 64+ pairs ggml's own cuBLAS call (the same
//! dequantization, arguments, handle settings and workspace size), so each output has the bits
//! of ggml's loop.
//!
//! Opt-in (`legion serve --expert-grouped`, [`set_mmid_group`]) on compute capability 7.0 only:
//! the chains are those of ggml's V100 paths. The model takes it for the tiered experts' prompt
//! steps where the expert cache holds every expert (with host-resident experts VRAM is tight and
//! the op's scratch cost more than it saved). `legion mmid-group-bench` checks the bits against
//! ggml's `mul_mat_id` and times both. The CPU implementation is a plain F32 reference, for tests
//! of the wiring.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
#[cfg(test)]
mod tests;

static OP: ExternalOp = ExternalOp {
    name: "mmid_group",
    cpu: cpu_op,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_op),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest tokens of a step the op takes: smaller steps are ggml's MMVQ / MMQ with ids, which do
/// not sync.
pub const MIN_TOKENS: i64 = 64;

/// Most tokens of a step the op takes. A short prompt's steps are 512 tokens; the scratch (kept,
/// beside the expert cache) grows with the step, ~40 MiB a GPU at 512 tokens, so the bigger
/// steps of a long prompt's lend stay on ggml's loop.
pub const MAX_TOKENS: i64 = 1024;

/// The weight types the op takes, in the kernel table's order.
pub const TYPES: [ffi::ggml_type; 3] = [types::Q4_K, types::Q5_K, types::Q6_K];

/// The most pairs an expert has for ggml to run it on MMVQ on a V100
/// (`ggml_cuda_should_use_mmvq`, `cc == GGML_CUDA_CC_VOLTA`).
pub fn mmvq_max(ty: ffi::ggml_type) -> usize {
    crate::model::core::q_small_m::ggml_mmvq_max(ty) as usize
}

/// The most pairs an expert has for ggml to run it on MMQ (`MMQ_DP4A_MAX_BATCH_SIZE` - 1).
pub const MMQ_MAX: usize = 63;

static ON: AtomicBool = AtomicBool::new(false);
static ENGINE_V100: AtomicU8 = AtomicU8::new(0);

/// Whether graphs built from now on take the op where it fits (`legion serve --expert-grouped`).
pub fn set_mmid_group(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether [`set_mmid_group`] switched the op on.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The engine's GPU (`cc`: compute capability), for tensors that name no device.
pub fn set_gpu(cc: Option<(i32, i32)>) {
    ENGINE_V100.store(u8::from(cc == Some((7, 0))), Ordering::Relaxed);
}

/// Whether the op takes `mul_mat_id(w, x, ids)`: switched on, the experts on a V100 and
/// [`fits_shape`].
pub fn usable(w: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    ON.load(Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && fits_shape(w, x, ids)
        && crate::hw::per_device::pick(
            w.cuda_device(),
            ENGINE_V100.load(Ordering::Relaxed) != 0,
            |cc| cc == Some((7, 0)),
        )
}

/// Whether the op can compute `mul_mat_id(w, x, ids)`: a Q4_K, Q5_K or Q6_K expert stack in one
/// device's memory with contiguous rows of at most 4096 values, a multiple of 128 rows, F32
/// activations shared by the slots (`[k, 1, n]`) or one per slot (`[k, n_used, n]`) with 16-byte
/// aligned rows, I32 ids `[n_used, n]`, [`MIN_TOKENS`] <= n <= [`MAX_TOKENS`].
pub fn fits_shape(w: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    let [k, rows, n_expert, w3] = w.ne();
    let [xk, n_x, n, x3] = x.ne();
    let [n_used, n_ids, i2, i3] = ids.ne();
    let wnb = w.nb();
    let xnb = x.nb();
    TYPES.contains(&w.ty())
        && k > 0
        && k % 256 == 0
        && k <= 4096
        && xk == k
        && rows > 0
        && rows % 128 == 0
        && w3 == 1
        && x3 == 1
        && (n_x == 1 || n_x == n_used)
        && n_ids == n
        && i2 == 1
        && i3 == 1
        && (MIN_TOKENS..=MAX_TOKENS).contains(&n)
        && (1..=64).contains(&n_used)
        && (1..=4096).contains(&n_expert)
        && x.ty() == types::F32
        && ids.ty() == types::I32
        && ids.nb()[0] == 4
        && xnb[0] == 4
        && xnb[1].is_multiple_of(16)
        && xnb[2].is_multiple_of(16)
        && wnb[1] == crate::ggml::row_size(w.ty(), k as usize)
        && wnb[2].is_multiple_of(16)
        && !w.is_host()
        && !w.is_meta()
}

/// `mul_mat_id(w, x, ids)` (F32 `[rows, n_used, n]`) on the op; the caller checked [`usable`].
/// The node has `mul_mat_id`'s shape and sources and nothing else (a scratch tensor in the graph
/// moves its layout and with it ggml-cuda's fusions, #814).
pub fn mul_mat_id<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
) -> Tensor<'a> {
    let rows = w.ne()[1];
    let n = x.ne()[2];
    let n_used = ids.ne()[0];
    ctx.external(&OP, types::F32, [rows, n_used, n, 1], &[w, x, ids])
}

/// How ggml's loop runs an expert of `c` pairs of a `ty` stack on a V100.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// MMVQ with `c` columns: 4 warps a CTA for 2-4 columns, else 2.
    Mmvq { warps: u32 },
    /// MMQ (dp4a, stream-k).
    Mmq,
    /// F16 weights and cuBLAS.
    Cublas,
}

pub fn kind(ty: ffi::ggml_type, c: usize) -> Kind {
    if c <= mmvq_max(ty) {
        Kind::Mmvq {
            // mmvq.cu's TURING table (sm_70 too): K-quants take 2 warps for one column.
            warps: if (2..=4).contains(&c) { 4 } else { 2 },
        }
    } else if c <= MMQ_MAX {
        Kind::Mmq
    } else {
        Kind::Cublas
    }
}

/// The CTAs of ggml's stream-k MMQ launch for one expert of `rows` rows (one tile column):
/// every tile its own CTA where the tiles fill the SMs' waves to 90% (`launch_mul_mat_q`), else
/// one CTA per SM.
pub fn stream_k_grid(rows: usize, nsm: usize) -> usize {
    let tiles = rows.div_ceil(128);
    let waves = tiles.div_ceil(nsm);
    if 100 * tiles / (nsm * waves) >= 90 {
        tiles
    } else {
        nsm
    }
}

/// The plan of one op: the (token, slot) pairs grouped by expert, in id order and token order
/// within an expert (ggml's sort), and the experts by [`Kind`].
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Pair indices (`token * n_used + slot`), the MMVQ experts', the MMQ experts', then the
    /// cuBLAS experts'.
    pub pairs: Vec<i32>,
    /// `(expert, first pair, pairs)` per expert: MMVQ with 4 warps, with 2, MMQ, cuBLAS.
    pub mv4: Vec<[i32; 3]>,
    pub mv2: Vec<[i32; 3]>,
    pub mmq: Vec<[i32; 3]>,
    pub big: Vec<[i32; 3]>,
    /// The first pair of the cuBLAS experts.
    pub big0: usize,
}

/// The plan for `ids` (`n_tok` rows of `n_used`, `stride` ints apart) of a `ty` stack of
/// `n_expert` experts. `None` if an id is out of range (ggml asserts on it).
pub fn plan(
    ty: ffi::ggml_type,
    ids: &[i32],
    stride: usize,
    n_used: usize,
    n_tok: usize,
    n_expert: usize,
) -> Option<Plan> {
    let mut count = vec![0usize; n_expert];
    for t in 0..n_tok {
        for j in 0..n_used {
            let e = usize::try_from(ids[t * stride + j])
                .ok()
                .filter(|&e| e < n_expert)?;
            count[e] += 1;
        }
    }
    let mut p = Plan::default();
    let mut by_kind: [Vec<usize>; 4] = Default::default();
    for (e, &c) in count.iter().enumerate() {
        if c > 0 {
            let slot = match kind(ty, c) {
                Kind::Mmvq { warps: 4 } => 0,
                Kind::Mmvq { .. } => 1,
                Kind::Mmq => 2,
                Kind::Cublas => 3,
            };
            by_kind[slot].push(e);
        }
    }
    // Each expert's range of `pairs`, in the order above; then the pairs in token order.
    let mut cursor = vec![0usize; n_expert];
    let mut next = 0usize;
    for (slot, experts) in by_kind.iter().enumerate() {
        if slot == 3 {
            p.big0 = next;
        }
        for &e in experts {
            cursor[e] = next;
            let item = [e as i32, next as i32, count[e] as i32];
            [&mut p.mv4, &mut p.mv2, &mut p.mmq, &mut p.big][slot].push(item);
            next += count[e];
        }
    }
    if by_kind[3].is_empty() {
        p.big0 = next;
    }
    p.pairs = vec![0; next];
    for t in 0..n_tok {
        for j in 0..n_used {
            let e = ids[t * stride + j] as usize;
            p.pairs[cursor[e]] = (t * n_used + j) as i32;
            cursor[e] += 1;
        }
    }
    Some(p)
}

struct Operands {
    ty: ffi::ggml_type,
    w: *const u8,
    w_nb: [usize; 4],
    x: *const u8,
    x_nb: [usize; 4],
    n_x: usize,
    ids: *const u8,
    ids_nb1: usize,
    dst: *mut u8,
    dst_nb: [usize; 4],
    k: usize,
    rows: usize,
    n_used: usize,
    n_tok: usize,
    n_expert: usize,
}

impl Operands {
    /// # Safety
    /// `dst` is a node made by [`mul_mat_id`].
    unsafe fn of(dst: &ffi::ggml_tensor) -> Self {
        unsafe {
            let (w, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
            Self {
                ty: w.type_,
                w: w.data as *const u8,
                w_nb: w.nb,
                x: x.data as *const u8,
                x_nb: x.nb,
                n_x: x.ne[1] as usize,
                ids: ids.data as *const u8,
                ids_nb1: ids.nb[1],
                dst: dst.data as *mut u8,
                dst_nb: dst.nb,
                k: w.ne[0] as usize,
                rows: w.ne[1] as usize,
                n_used: ids.ne[0] as usize,
                n_tok: ids.ne[1] as usize,
                n_expert: w.ne[2] as usize,
            }
        }
    }
}

/// # Safety
/// `dst` is a node made by [`mul_mat_id`], all tensors in host memory.
unsafe fn cpu_op(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat_id`, all tensors in host memory.
    let o = unsafe { Operands::of(dst) };
    let row_bytes = crate::ggml::row_size(o.ty, o.k);
    for pair in (ith..o.n_used * o.n_tok).step_by(nth) {
        let (t, j) = (pair / o.n_used, pair % o.n_used);
        // SAFETY: in-bounds reads of ids, x and the expert's rows; writes to dst's row.
        unsafe {
            let e = *(o.ids.add(t * o.ids_nb1 + j * 4) as *const i32);
            let Some(e) = usize::try_from(e).ok().filter(|&e| e < o.n_expert) else {
                continue;
            };
            let out = o.dst.add(t * o.dst_nb[2] + j * o.dst_nb[1]) as *mut f32;
            let xj = if o.n_x == 1 { 0 } else { j };
            let x = std::slice::from_raw_parts(
                o.x.add(t * o.x_nb[2] + xj * o.x_nb[1]) as *const f32,
                o.k,
            );
            for r in 0..o.rows {
                let row =
                    std::slice::from_raw_parts(o.w.add(e * o.w_nb[2] + r * o.w_nb[1]), row_bytes);
                let w = crate::ggml::dequantize(o.ty, row, o.k);
                *out.add(r) = w.iter().zip(x).map(|(a, b)| a * b).sum();
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "cuda")]
unsafe fn cuda_op(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mul_mat_id`, device tensors of the stream's device.
    unsafe { cuda::run(&Operands::of(dst), stream) }
}
