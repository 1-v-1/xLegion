//! Post-allocation node fusion (#814; on by default, `legion serve --node-fuse-ggml` turns it
//! off): after a CUDA graph is allocated ([`crate::ggml::post_alloc`]), chains of ggml's small
//! nodes become one external op each, with ggml's arithmetic, so a step launches fewer kernels
//! and the text stays the default's bit for bit.
//!
//! The graph is allocated as built, so ggml-cuda's layout-dependent MoE weighted-sum fusion
//! (#410: one FMA per expert when the sum's output does not overlap its inputs in memory, the
//! `mul` and an add per expert otherwise) makes the same choice per layer as without the pass,
//! and the pass reads that choice off the tensors' addresses ([`ggml_fuses_sum`]):
//!
//! - A MoE layer's weighted expert sum that ggml-cuda runs unfused (the `mul` by the router
//!   weights and an add per expert: ten kernels for ten experts) runs as one op that rounds the
//!   same way ([`MOE_SUM_GATE`]), with the shared expert's gate (`sigmoid`, `mul`, `add`) added
//!   in the same kernel where the inputs' memory allows.
//! - A sum ggml-cuda fuses and its shared expert's gate: one op in the fused sum's rounding (the
//!   first product, then one FMA per expert) where the experts' rows are still there at the
//!   gate's add (#1371); otherwise the gate alone, one op instead of three kernels.
//! - Where qwen4exp's next hyper-connection norm (the rebuilt BF16-xn form of prompt steps on an
//!   sm_80+ GPU) is the only reader of a MoE tail's output (the weighted sum and the shared
//!   expert's gate), the norm makes those values itself from the tail's inputs, rounded as the
//!   tail's nodes round them in the graph as built, and the tail's nodes go ([`fold`], #836).
//!   That rewrite keeps the tail's inputs alive until the norm, so the graph is planned again
//!   after it (`crate::ggml::post_alloc::set_relayout`), before this pass runs.
//! - The routed expert ids through the layer's expert table (the expert cache's remap: a `cont`
//!   and a `get_rows` of I32 ids): one op ([`IDS_REMAP`]).
//! - qwen4exp's hyper-connection mix of BF16 `up` weights (prompt steps) writes the cast of its
//!   values to BF16 (ggml's `cpy`, which the BF16 projections read) itself, rounded as
//!   ggml-cuda's copy rounds them, into the cast's memory, and skips its F32 values where only
//!   the cast reads them (#1183): a copy kernel per mixer gone ([`Graph::mix_cast`]).
//! - qwen4exp's prompt attention on a compute capability 12.x GPU (the gated one of
//!   `--dense-fp8-prompt`, and the plain one without it) makes its query's head norm and RoPE
//!   itself from the projection's rows, as ggml-cuda's `rms_norm` and `rope_multi` kernels make
//!   them: two kernels per layer gone ([`Graph::q_norm_rope`], #1183).
//! - A gated DeltaNet's FP8 qkv GEMM of a prompt step runs the causal conv, SiLU and q / k head
//!   norm reading its output (`conv_silu`) in its epilogue, with the bits of the two kernels,
//!   on a compute capability 12.x GPU: the GEMM's F32 output is no longer written and read
//!   back, and a kernel per layer goes ([`Graph::conv_gemm`], #1183).
//! - qwen4exp's mixer down matmul of prompt steps with BF16 streams (`--hc-bf16`) writes the
//!   gate's scale and SiLU rounded to BF16 straight into the part of the `hc_up_lob` node the
//!   up-mix reads, with the bits of the two nodes it replaces (`--no-hc-down-lob` keeps them):
//!   the F32 `lo` is no longer written and read back twice ([`Graph::down_lob`], #1183).
//!
//! With `RUST_LOG=info,legion::model::core::node_fuse::audit=debug` the first graphs' up-mix
//! nodes are logged after the rewrite: what each reads and writes and who reads it ([`audit`]).
//!
//! An op runs at the position of the chain's last node, into that node's memory; the chain's
//! other nodes become `GGML_OP_NONE`. An op reading a tensor later than the chain did is only
//! made where no node in between writes or reads that tensor's memory (the allocator may give
//! a tensor's memory to another once its last reader ran), and its output shares no memory with
//! its inputs but element for element. Anything that does not fit stays as it was.

use std::collections::HashMap;
use std::os::raw::c_int;
#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::ggml::{ExternalOp, external_params, ffi, make_external};

mod audit;
pub(crate) mod fold;
#[cfg(test)]
mod tests;

type Node = *mut ffi::ggml_tensor;

/// A MoE layer's weighted expert sum with ggml's unfused rounding, and its shared expert gated
/// by the sigmoid added: `src[0]` the experts' outputs `[e, k, n]` (contiguous), then the
/// router weights `[1, k, n]` when `params[0]` (else `src[0]` is weighted already), then the
/// shared expert's output `[e, n]` (contiguous) and the gate logits `[1, n]` (any row stride)
/// when `params[1]`; `params[2]` is `k`. With `k` 1 and no weights, the gate alone.
/// `params[3]` set (weights and gate both there; made by [`fold`], #1176): the sum rounded as
/// ggml-cuda's fused kernel rounds it (the first product, then one FMA per expert). With
/// `params[3]` [`FMA_SKIP`] (only under `--tp-moe-ep`) a row whose router weight is zero is not
/// read, its term made from a zero: the same value where that row holds +0.0, as the rows of
/// the experts another rank holds there; otherwise every row is read, as ggml-cuda reads them.
/// In that form `src[0]` may be BF16 rows (`fold`'s `fuse_tail`, #1183): each value widened to
/// F32 as ggml's copy to F32 widens it (exactly), the same sum as of that copy. So may it in
/// the plain form with the weights and the gate (`fold`'s `plain_tail`, #1183).
/// `params[3]` of a [`MOE_SUM_GATE`] in its fused-sum form that skips the rows of zero router
/// weights (`1` reads them all).
pub(crate) const FMA_SKIP: i32 = 2;

/// The parameter of a [`MOE_SUM_GATE`] in its fused-sum form that the reduce-scatter reading
/// it sets ([`crate::tp_net::seq_par::take_tail`], #1176): the node launches nothing, and the
/// exchange runs the tail itself ([`launch_tail`]), its values rounded to BF16 straight into
/// the send buffer.
pub(crate) const P_BY_EXCHANGE: usize = 4;

pub(crate) static MOE_SUM_GATE: ExternalOp = ExternalOp {
    name: "moe_sum_gate",
    cpu: cpu_moe_sum_gate,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_moe_sum_gate),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// I32 ids (`src[1]`, `[a, b]`, any strides) through a table (`src[0]`, one I32 per row, any
/// row stride): `out[i] = table[ids[i]]`, `[1, a * b]`, as ggml's `get_rows(table, cont(ids))`.
pub(crate) static IDS_REMAP: ExternalOp = ExternalOp {
    name: "ids_remap",
    cpu: cpu_ids_remap,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_ids_remap),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether graphs allocated from now on are rewritten (on by default).
static ON: AtomicBool = AtomicBool::new(true);

/// Sets whether the CUDA graphs allocated from now on have their small-node chains fused (on
/// by default; `legion serve --node-fuse-ggml` turns it off, for comparisons).
pub fn set_node_fuse(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// What one rewrite did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Unfused weighted sums with their gate as one op (the `mul` too).
    pub sum_gate: usize,
    /// Unfused weighted sums of an already weighted tensor, with their gate.
    pub weighted_gate: usize,
    /// Unfused weighted sums alone.
    pub sum: usize,
    /// Gates alone (behind a sum ggml-cuda fuses, or one done alone).
    pub gate: usize,
    /// Sums ggml-cuda fuses with their gate as one op in the fused sum's rounding (#1371).
    pub fused_gate: usize,
    /// Expert id remaps.
    pub remap: usize,
    /// BF16 hyper-connection mixes writing their cast to BF16 themselves.
    pub mix_cast: usize,
    /// Of those, mixes whose F32 values nothing else reads, so not written.
    pub mix_f32_skipped: usize,
    /// BF16 hyper-connection mixes writing their cast to BF16 themselves, the cast planned as
    /// their source by the fold's relayout ([`fold`]'s early casts, `--dense-fp8-prompt`,
    /// #1183). Counted, not rewritten.
    pub early_cast: usize,
    /// BF16 hyper-connection mixes run by the all-gather reading them (#1176).
    pub gather_mix: usize,
    /// F32 copies of a BF16 all-gather's output written by the gather (#1176).
    pub gather_cast: usize,
    /// Producers writing an FP8 GEMM's activation codes themselves (`--dense-fp8-prompt`,
    /// #1183): the prompt attention ops that gate and quantize their output
    /// ([`crate::model::qwen4::qsa_attn::gated_codes`]). Counted, not rewritten.
    pub fp8_codes: usize,
    /// Prompt attention ops (of those, and the plain ones without `--dense-fp8-prompt`) that
    /// make their query's head norm and RoPE themselves, ggml's three nodes of them turned off
    /// ([`Graph::q_norm_rope`], #1183).
    pub q_norm_rope: usize,
    /// The same for the gated DeltaNet delta rule ops that norm their output and write the
    /// ssm_out projection's codes ([`crate::model::core::gdn_mma::codes_on`]). Counted, not
    /// rewritten.
    pub gdn_codes: usize,
    /// The same for the MoE layers' shared expert: its gate and up GEMM's codes of h with the
    /// gate logit, from one op ([`crate::model::fp8_act::plain_dot`]). Counted, not rewritten.
    pub shexp_codes: usize,
    /// Attention norm + RoPE ops ([`super::norm_rope::norm_rope`], `--norm-rope`). Counted, not
    /// rewritten.
    pub norm_rope: usize,
    /// qwen4exp's per-layer n-gram embedding as Legion's ops instead of ggml's chain of about
    /// thirty nodes (`--ple-ops`, or prompt steps under `--dense-fp8-prompt`, #1183): one per
    /// prompt group ([`crate::model::qwen4::is_ple_conv`]). Counted, not rewritten.
    pub ple_ops: usize,
    /// qwen4exp's MTP head input as one op instead of ggml's six nodes (prompt take-ins under
    /// `--dense-fp8-prompt`, #1183; [`crate::model::qwen4::mtp_in`]). Counted, not rewritten.
    pub mtp_in: usize,
    /// Of those, ops writing their output quantized for the `eh_proj` matmul's MMQ
    /// ([`crate::model::qwen4::mtp_in::input_q8`]). Counted, not rewritten.
    pub mtp_in_q8: usize,
    /// Gated DeltaNet convs run by their FP8 qkv GEMM, the GEMM's node turned off
    /// ([`Graph::conv_gemm`], #1183).
    pub conv_gemm: usize,
    /// qwen4exp mixers' down matmuls writing their up-mix's BF16 `lo` themselves, the gate's
    /// activation and BF16 rounding nodes turned off ([`Graph::down_lob`], #1183).
    pub down_lob: usize,
    /// Nodes turned into `GGML_OP_NONE`.
    pub none: usize,
}

/// Graphs whose rewrite was logged (the first few only).
static LOGGED: AtomicUsize = AtomicUsize::new(0);

/// Whether a graph with [`Counts::fp8_codes`], [`Counts::gdn_codes`] or [`Counts::shexp_codes`]
/// was logged (the first one is, after the first few graphs too: prompt steps may come later).
static CODES_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether a graph with [`Counts::ple_ops`] was logged (the first one is, whatever was logged
/// before it).
static PLE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether a graph with [`Counts::mtp_in`] was logged (the MTP head's take-ins are graphs of
/// their own, after the first prompt step's).
static MTP_IN_LOGGED: AtomicBool = AtomicBool::new(false);

/// The pass on CUDA graphs ([`crate::ggml::post_alloc::set_rewrite`]). Then the CPU share's
/// layers get their shared expert moved to run while the pool works
/// ([`crate::residency::cpu_share::shexp`]), with the pass's choices made.
///
/// # Safety
/// As [`crate::ggml::post_alloc::Rewrite`].
pub unsafe fn rewrite(graph: *mut ffi::ggml_cgraph) {
    // SAFETY: the caller's.
    unsafe {
        fuse(graph);
        #[cfg(feature = "cuda")]
        crate::residency::cpu_share::shexp::place_shexp(graph);
        // Last: the matmuls a TP all-reduce sends straight from (#1133), as the graph runs.
        #[cfg(feature = "cuda")]
        crate::tp_net::micro::send_gemm::take(graph);
    }
}

/// [`rewrite`]'s fusion pass.
///
/// # Safety
/// As [`rewrite`].
unsafe fn fuse(graph: *mut ffi::ggml_cgraph) {
    // With ggml-cuda's fusions off, every sum runs unfused; left alone rather than modelled.
    if !ON.load(Ordering::Relaxed) || std::env::var_os("GGML_CUDA_DISABLE_FUSION").is_some() {
        return;
    }
    // SAFETY: the caller's.
    let c = unsafe { rewrite_graph(graph, true) };
    if audit::enabled() {
        // SAFETY: the caller's: the rewritten graph's nodes are valid tensors.
        unsafe {
            let n = ffi::ggml_graph_n_nodes(graph) as usize;
            let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n).to_vec();
            audit::log(&Graph::new(graph, nodes));
        }
    }
    let first_codes = (c.fp8_codes + c.gdn_codes + c.shexp_codes > 0
        && !CODES_LOGGED.swap(true, Ordering::Relaxed))
        | (c.ple_ops > 0 && !PLE_LOGGED.swap(true, Ordering::Relaxed))
        | (c.mtp_in > 0 && !MTP_IN_LOGGED.swap(true, Ordering::Relaxed));
    if c != Counts::default() && (LOGGED.fetch_add(1, Ordering::Relaxed) < 4 || first_codes) {
        tracing::info!(
            sum_gate = c.sum_gate,
            weighted_gate = c.weighted_gate,
            sum = c.sum,
            gate = c.gate,
            fused_gate = c.fused_gate,
            remap = c.remap,
            mix_cast = c.mix_cast,
            mix_f32_skipped = c.mix_f32_skipped,
            early_cast = c.early_cast,
            gather_mix = c.gather_mix,
            gather_cast = c.gather_cast,
            fp8_codes = c.fp8_codes,
            q_norm_rope = c.q_norm_rope,
            gdn_codes = c.gdn_codes,
            shexp_codes = c.shexp_codes,
            norm_rope = c.norm_rope,
            ple_ops = c.ple_ops,
            mtp_in = c.mtp_in,
            mtp_in_q8 = c.mtp_in_q8,
            conv_gemm = c.conv_gemm,
            down_lob = c.down_lob,
            none = c.none,
            "node fuse: small ggml chains as Legion ops (the first graphs; --node-fuse-ggml off)"
        );
    }
}

/// Rewrites `graph` (see the module doc). `cuda`: ggml-cuda computes it, so the weighted sums
/// it fuses are left to it; on the CPU none is fused.
///
/// # Safety
/// As [`crate::ggml::post_alloc::Rewrite`].
pub(crate) unsafe fn rewrite_graph(graph: *mut ffi::ggml_cgraph, cuda: bool) -> Counts {
    // SAFETY: the caller's: a live graph whose node array holds `n` valid tensors.
    unsafe {
        let n = ffi::ggml_graph_n_nodes(graph) as usize;
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n).to_vec();
        let mut g = Graph::new(graph, nodes);
        let mut c = Counts::default();
        for i in 0..n {
            if g.none[i] {
                continue;
            }
            match (*g.nodes[i]).op {
                ffi::ggml_op_GGML_OP_MUL => g.moe(i, cuda, &mut c),
                ffi::ggml_op_GGML_OP_GET_ROWS => g.remap(i, &mut c),
                ffi::ggml_op_GGML_OP_CUSTOM => {
                    if crate::model::qwen4::qsa_attn::is_gated_codes(g.nodes[i]) {
                        c.fp8_codes += 1;
                        if cuda {
                            g.q_norm_rope(i, &mut c);
                        }
                    } else if cuda && crate::model::qwen4::qsa_attn::is_prompt_attn(g.nodes[i]) {
                        g.q_norm_rope(i, &mut c);
                    }
                    if super::gdn_mma::is_codes(g.nodes[i]) {
                        c.gdn_codes += 1;
                    }
                    if super::norm_rope::is_norm_rope(g.nodes[i]) {
                        c.norm_rope += 1;
                    }
                    if crate::model::fp8_act::is_plain_dot(g.nodes[i]) {
                        c.shexp_codes += 1;
                    }
                    if crate::model::qwen4::is_ple_conv(g.nodes[i]) {
                        c.ple_ops += 1;
                    }
                    if crate::model::qwen4::mtp_in::is_mtp_in(g.nodes[i]) {
                        c.mtp_in += 1;
                        c.mtp_in_q8 +=
                            usize::from(crate::model::qwen4::mtp_in::is_quantized(g.nodes[i]));
                    }
                    if crate::model::qwen4::mix_cast_set(g.nodes[i]).is_some() {
                        c.early_cast += 1;
                    }
                    g.mix_cast(i, &mut c);
                    if cuda {
                        g.gather(i, &mut c);
                    }
                    if cuda && super::fused::gemm_allowed(g.nodes[i]) {
                        g.conv_gemm(i, &mut c);
                    }
                    // Last: it may turn the node (an `hc_up_lob`) off.
                    if crate::model::qwen4::hc_down::down_lob() {
                        g.down_lob(i, &mut c);
                    }
                }
                _ => {}
            }
        }
        c.none = g.none.iter().filter(|&&x| x).count();
        c
    }
}

/// A hasher for tensor addresses: one multiply, the well-mixed high bits rotated down
/// (rustc-hash's FxHasher, MIT/Apache-2.0: its multiply-and-rotate finish). The default
/// SipHash cost most of the pass's ~0.7 ms on a step graph of ~4,700 nodes.
#[derive(Default)]
struct AddrHasher(u64);

impl std::hash::Hasher for AddrHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(ADDR_K);
        }
    }

    fn write_usize(&mut self, x: usize) {
        self.0 = (self.0 ^ x as u64).wrapping_mul(ADDR_K);
    }

    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

/// rustc-hash's multiplier.
const ADDR_K: u64 = 0xf135_7aea_2e62_a9c5;

/// Node indices by tensor address.
type AddrMap = HashMap<usize, usize, std::hash::BuildHasherDefault<AddrHasher>>;

/// A graph's nodes with who reads what.
struct Graph {
    raw: *mut ffi::ggml_cgraph,
    nodes: Vec<Node>,
    /// Node index by tensor.
    index: AddrMap,
    /// The nodes reading node `i` (by index, ascending; once per source slot) are
    /// `readers[starts[i]..starts[i + 1]]`. Only nodes' readers are asked for.
    starts: Vec<usize>,
    readers: Vec<usize>,
    /// Nodes this rewrite turned into `GGML_OP_NONE`.
    none: Vec<bool>,
    /// Writes this rewrite moved earlier, which a node's own output and sources do not show:
    /// (the node that now makes them, the tensor whose memory it writes). A cast's values
    /// written by its mix ([`Self::mix_cast`]) or gather ([`Self::gather`]).
    moved: Vec<(usize, Node)>,
}

/// Whether `op` only makes a view (ggml-cuda launches nothing for it).
fn is_view_op(op: ffi::ggml_op) -> bool {
    matches!(
        op,
        ffi::ggml_op_GGML_OP_VIEW
            | ffi::ggml_op_GGML_OP_RESHAPE
            | ffi::ggml_op_GGML_OP_PERMUTE
            | ffi::ggml_op_GGML_OP_TRANSPOSE
    )
}

/// The tensor whose memory `t` is (its view source's, all the way down).
///
/// # Safety
/// `t` is a valid tensor.
unsafe fn root(mut t: Node) -> Node {
    // SAFETY: the caller's; view sources are valid tensors.
    unsafe {
        while !(*t).view_src.is_null() {
            t = (*t).view_src;
        }
        t
    }
}

/// The bytes `t` spans (0 without memory).
///
/// # Safety
/// `t` is a valid tensor.
unsafe fn span(t: Node) -> (usize, usize) {
    // SAFETY: the caller's.
    unsafe {
        let p = (*t).data as usize;
        if p == 0 {
            return (0, 0);
        }
        (p, p + ffi::ggml_nbytes(t))
    }
}

/// Whether `a` and `b` share memory.
///
/// # Safety
/// Valid tensors.
unsafe fn overlap(a: Node, b: Node) -> bool {
    // SAFETY: the caller's.
    let ((a0, a1), (b0, b1)) = unsafe { (span(a), span(b)) };
    a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1
}

/// The bytes node `n` writes: its own ([`span`]) and, for a BF16 mix writing a cast of its
/// values (an early cast of [`fold`] or [`Graph::mix_cast`], #1183), the cast's, for a down
/// matmul writing its up-mix's BF16 `lo` ([`Graph::down_lob`]), that `lo` node's.
///
/// # Safety
/// A valid tensor.
unsafe fn writes(n: Node) -> [(usize, usize); 3] {
    // SAFETY: the caller's; a mix's cast and a down node's `lo` node are valid tensors.
    unsafe {
        let cast = crate::model::qwen4::mix_cast_set(n).map_or((0, 0), |(c, _)| span(c));
        let lob = crate::model::qwen4::hc_down::lob_of(n).map_or((0, 0), |l| span(l));
        [span(n), cast, lob]
    }
}

/// Whether node `n` writes memory of `x` ([`writes`]).
///
/// # Safety
/// Valid tensors.
unsafe fn writes_over(n: Node, x: Node) -> bool {
    // SAFETY: the caller's.
    let (w, (b0, b1)) = unsafe { (writes(n), span(x)) };
    w.iter()
        .any(|&(a0, a1)| a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1)
}

/// F32 and contiguous.
///
/// # Safety
/// A valid tensor.
unsafe fn f32_contiguous(t: Node) -> bool {
    // SAFETY: the caller's.
    unsafe {
        !t.is_null() && (*t).type_ == ffi::ggml_type_GGML_TYPE_F32 && ffi::ggml_is_contiguous(t)
    }
}

unsafe extern "C" {
    /// ggml-impl.h: whether nodes `node_idxs` of `cgraph` (of ops `ops`) may run as one fused
    /// kernel writing `outputs` (their other nodes read nowhere else, flagged as computed, not
    /// graph outputs).
    fn ggml_can_fuse_subgraph_ext(
        cgraph: *const ffi::ggml_cgraph,
        node_idxs: *const c_int,
        count: c_int,
        ops: *const ffi::ggml_op,
        outputs: *const c_int,
        num_outputs: c_int,
    ) -> bool;
}

/// A matched weighted sum: `mul` at `at`, its `k` views and adds after it, the last at
/// `at + 2k - 1`.
struct Sum {
    at: usize,
    k: usize,
    experts: Node,
    weights: Node,
    last: usize,
}

/// A matched gate: `add(moe, mul(sh, sigmoid(g)))`, the add at `add` reading `moe`.
struct Gate {
    add: usize,
    sh: Node,
    g: Node,
    /// The `mul`, the `sigmoid` and the `cont` of `g` (if any), by index.
    chain: Vec<usize>,
}

impl Graph {
    /// # Safety
    /// `nodes` are `raw`'s, valid tensors.
    unsafe fn new(raw: *mut ffi::ggml_cgraph, nodes: Vec<Node>) -> Self {
        let n = nodes.len();
        let mut index = AddrMap::with_capacity_and_hasher(n, Default::default());
        for (i, &t) in nodes.iter().enumerate() {
            index.insert(t as usize, i);
        }
        // Each (read node, reader) pair, readers ascending, then grouped by the read node.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(3 * n);
        let mut count = vec![0usize; n + 1];
        for (i, &t) in nodes.iter().enumerate() {
            // SAFETY: the caller's.
            for &s in unsafe { (*t).src.iter() } {
                if s.is_null() {
                    continue;
                }
                if let Some(&j) = index.get(&(s as usize)) {
                    pairs.push((j, i));
                    count[j + 1] += 1;
                }
            }
        }
        let mut sum = 0;
        for c in &mut count {
            sum += *c;
            *c = sum;
        }
        let starts = count.clone();
        let mut readers = vec![0usize; pairs.len()];
        for (j, i) in pairs {
            readers[count[j]] = i;
            count[j] += 1;
        }
        Self {
            raw,
            nodes,
            index,
            starts,
            readers,
            none: vec![false; n],
            moved: Vec::new(),
        }
    }

    /// The nodes reading `t`, a node of the graph (none for any other tensor).
    fn users(&self, t: Node) -> &[usize] {
        self.index
            .get(&(t as usize))
            .map_or(&[], |&i| &self.readers[self.starts[i]..self.starts[i + 1]])
    }

    /// Whether every read of `t` (directly or through views) is by a node in `allowed`, and `t`
    /// is no graph output.
    ///
    /// # Safety
    /// `t` is a valid tensor.
    unsafe fn only_read_by(&self, t: Node, allowed: &[usize]) -> bool {
        // SAFETY: the caller's; users are valid nodes.
        unsafe {
            if (*t).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32 != 0 {
                return false;
            }
            self.users(t).iter().all(|&u| {
                allowed.contains(&u)
                    || (is_view_op((*self.nodes[u]).op)
                        && self.only_read_by(self.nodes[u], allowed))
            })
        }
    }

    /// Whether an op at node `at` writing `out` may read `inputs` there: no node after an
    /// input is made and before `at` (but those in `skip`, about to read nothing) touches its
    /// memory, and `out` shares none with it, but for an input flagged element for element
    /// (read at the index it writes, in the same thread) that is exactly `out`'s memory.
    ///
    /// # Safety
    /// Valid tensors of the graph.
    unsafe fn may_read_at(
        &self,
        at: usize,
        out: Node,
        inputs: &[(Node, bool)],
        skip: &[usize],
    ) -> bool {
        // SAFETY: the caller's.
        unsafe {
            for &(x, same) in inputs {
                if overlap(out, x) && !(same && span(out) == span(x)) {
                    return false;
                }
                let r = root(x);
                let from = self.index.get(&(r as usize)).map_or(0, |&i| i + 1);
                for j in from..at {
                    if skip.contains(&j) || self.none[j] {
                        continue;
                    }
                    let n = self.nodes[j];
                    if is_view_op((*n).op) || (*n).op == ffi::ggml_op_GGML_OP_NONE {
                        continue;
                    }
                    if writes_over(n, x) {
                        return false;
                    }
                    for &s in (*n).src.iter() {
                        if !s.is_null() && root(s) != r && overlap(s, x) {
                            return false;
                        }
                    }
                }
            }
            true
        }
    }

    /// The weighted sum starting at the `mul` at `at`, matched as ggml-cuda's
    /// `ggml_cuda_match_moe_weighted_reduction` matches its short form (`experts * weights`,
    /// then per expert a view, and from the second on an add).
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn match_sum(&self, at: usize) -> Option<Sum> {
        // SAFETY: the caller's; sources are valid tensors.
        unsafe {
            let m = self.nodes[at];
            if !f32_contiguous(m) {
                return None;
            }
            let is_weights = |t: Node| {
                f32_contiguous(t)
                    && (*t).ne[0] == 1
                    && (*t).ne[1] == (*m).ne[1]
                    && (*t).ne[2] == (*m).ne[2]
                    && (*t).ne[3] == (*m).ne[3]
            };
            let is_experts = |t: Node| f32_contiguous(t) && ffi::ggml_are_same_shape(t, m);
            let (a, b) = ((*m).src[0], (*m).src[1]);
            let (experts, weights) = if is_experts(a) && is_weights(b) {
                (a, b)
            } else if is_experts(b) && is_weights(a) {
                (b, a)
            } else {
                return None;
            };
            // The scaled form (`mul(mul(experts, scale), weights)`) is left alone.
            if let Some(&next) = self.nodes.get(at + 1)
                && (*next).op == ffi::ggml_op_GGML_OP_MUL
                && ((*next).src[0] == m || (*next).src[1] == m)
            {
                return None;
            }
            let k = (*m).ne[1] as usize;
            let n_tok = (*m).ne[2] * (*m).ne[3];
            if !(2..=64).contains(&k) || at + 2 * k > self.nodes.len() {
                return None;
            }
            let mut views: Vec<Node> = Vec::with_capacity(k);
            let mut previous: Node = std::ptr::null_mut();
            let mut adds = 0;
            for off in 1..2 * k {
                let c = self.nodes[at + off];
                if self.none[at + off] {
                    return None;
                }
                if (*c).op == ffi::ggml_op_GGML_OP_VIEW {
                    let e = views.len();
                    if e >= k
                        || (*c).src[0] != m
                        || (*c).view_src != m
                        || (*c).type_ != ffi::ggml_type_GGML_TYPE_F32
                        || (*c).ne[0] != (*m).ne[0]
                        || (*c).ne[1] != n_tok
                        || (*c).ne[2] != 1
                        || (*c).ne[3] != 1
                        || (*c).nb[0] != (*m).nb[0]
                        || (*c).nb[1] != (*m).nb[2]
                        || (*c).view_offs != e * (*m).nb[1]
                    {
                        return None;
                    }
                    views.push(c);
                    continue;
                }
                if (*c).op != ffi::ggml_op_GGML_OP_ADD || views.len() < 2 || adds + 1 >= views.len()
                {
                    return None;
                }
                let lhs = if adds == 0 { views[0] } else { previous };
                if (*c).src[0] != lhs
                    || (*c).src[1] != views[adds + 1]
                    || (*c).type_ != ffi::ggml_type_GGML_TYPE_F32
                {
                    return None;
                }
                previous = c;
                adds += 1;
            }
            if views.len() != k || adds != k - 1 || previous.is_null() {
                return None;
            }
            if !ffi::ggml_is_contiguous(previous)
                || (*previous).ne[0] != (*m).ne[0]
                || (*previous).ne[1] != n_tok
                || (*previous).ne[2] != 1
                || (*previous).ne[3] != 1
            {
                return None;
            }
            Some(Sum {
                at,
                k,
                experts,
                weights,
                last: at + 2 * k - 1,
            })
        }
    }

    /// Whether ggml-cuda fuses `s` into its one kernel: its fusion check
    /// (`ggml_can_fuse_subgraph`), at most 15 experts, and its memory check
    /// (`ggml_cuda_check_fusion_memory_ranges`: the output shares no memory, by the buffer
    /// type's allocation size, with a source of the chain that is not one of the chain's nodes
    /// before it).
    ///
    /// # Safety
    /// `s` is a match of this graph.
    unsafe fn ggml_fuses_sum(&self, s: &Sum) -> bool {
        // SAFETY: the caller's; nodes and their sources are valid tensors.
        unsafe {
            let count = 2 * s.k;
            if s.k > 15 {
                return false;
            }
            let idxs: Vec<c_int> = (s.at..s.at + count).map(|i| i as c_int).collect();
            let ops: Vec<ffi::ggml_op> =
                (s.at..s.at + count).map(|i| (*self.nodes[i]).op).collect();
            let out = s.last as c_int;
            if !ggml_can_fuse_subgraph_ext(
                self.raw,
                idxs.as_ptr(),
                count as c_int,
                ops.as_ptr(),
                &out,
                1,
            ) {
                return false;
            }
            let alloc = |t: Node| -> Option<(i64, i64)> {
                if (*t).buffer.is_null() {
                    return None;
                }
                let buft = ffi::ggml_backend_buffer_get_type((*t).buffer);
                let start = (*t).data as i64;
                Some((
                    start,
                    start + ffi::ggml_backend_buft_get_alloc_size(buft, t) as i64,
                ))
            };
            let dst = self.nodes[s.last];
            let Some((a0, a1)) = alloc(dst) else {
                return false;
            };
            for j in s.at..s.at + count {
                for &src in (*self.nodes[j]).src.iter() {
                    if src.is_null() || (*src).op == ffi::ggml_op_GGML_OP_NONE {
                        continue;
                    }
                    let Some((b0, b1)) = alloc(src) else {
                        return false;
                    };
                    if ((b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1))
                        && !self.nodes[s.at..j].contains(&src)
                    {
                        return false;
                    }
                }
            }
            true
        }
    }

    /// The gate reading the sum's output `moe` (node `last`): its only reader an add of a `mul`
    /// of a contiguous shared expert's output `[e, n]` and a `sigmoid` of the gate logits
    /// `[1, n]` (or of their `cont`), each read only there.
    ///
    /// # Safety
    /// `last` is a node index.
    unsafe fn match_gate(&self, last: usize) -> Option<Gate> {
        // SAFETY: the caller's; nodes and sources are valid tensors.
        unsafe {
            let moe = self.nodes[last];
            let [e, n, _, _] = (*moe).ne;
            let &[add] = self.users(moe) else {
                return None;
            };
            let a = self.nodes[add];
            if self.none[add] || (*a).op != ffi::ggml_op_GGML_OP_ADD || !f32_contiguous(a) {
                return None;
            }
            let mul = if (*a).src[0] == moe {
                (*a).src[1]
            } else if (*a).src[1] == moe {
                (*a).src[0]
            } else {
                return None;
            };
            let &mi = self.index.get(&(mul as usize))?;
            if (*mul).op != ffi::ggml_op_GGML_OP_MUL || self.none[mi] {
                return None;
            }
            let is_sig = |t: Node| {
                (*t).op == ffi::ggml_op_GGML_OP_UNARY
                    && ffi::ggml_get_unary_op(t) == ffi::ggml_unary_op_GGML_UNARY_OP_SIGMOID
                    && (*t).type_ == ffi::ggml_type_GGML_TYPE_F32
                    && (*t).ne == [1, n, 1, 1]
            };
            let (sh, sig) = if is_sig((*mul).src[1]) {
                ((*mul).src[0], (*mul).src[1])
            } else if is_sig((*mul).src[0]) {
                ((*mul).src[1], (*mul).src[0])
            } else {
                return None;
            };
            let &si = self.index.get(&(sig as usize))?;
            if self.none[si] || !f32_contiguous(sh) || (*sh).ne != [e, n, 1, 1] {
                return None;
            }
            let mut chain = vec![mi, si];
            let mut g = (*sig).src[0];
            if (*g).op == ffi::ggml_op_GGML_OP_CONT
                && let Some(&ci) = self.index.get(&(g as usize))
                && !self.none[ci]
                && self.only_read_by(g, &[si])
                && !(*g).src[0].is_null()
                && (*(*g).src[0]).ne == [1, n, 1, 1]
            {
                chain.push(ci);
                g = (*g).src[0];
            }
            if (*g).type_ != ffi::ggml_type_GGML_TYPE_F32
                || (*g).ne != [1, n, 1, 1]
                || (*g).data.is_null()
                || n > i32::MAX as i64
            {
                return None;
            }
            if !self.only_read_by(moe, &[add])
                || !self.only_read_by(mul, &[add])
                || !self.only_read_by(sig, &[mi])
            {
                return None;
            }
            Some(Gate { add, sh, g, chain })
        }
    }

    /// Makes node `at` a [`MOE_SUM_GATE`] reading `x` (with `w`, the router weights, if any)
    /// summing `k` rows per token, plus `gate` (if any); `none` become `GGML_OP_NONE`.
    ///
    /// # Safety
    /// Valid tensors of the graph, checked to fit.
    unsafe fn make_sum_gate(
        &mut self,
        at: usize,
        x: Node,
        w: Option<Node>,
        k: usize,
        gate: Option<(Node, Node)>,
        none: &[usize],
    ) {
        let mut srcs = vec![x];
        srcs.extend(w);
        if let Some((sh, g)) = gate {
            srcs.extend([sh, g]);
        }
        let params = [i32::from(w.is_some()), i32::from(gate.is_some()), k as i32];
        // SAFETY: the caller's.
        unsafe { make_external(self.nodes[at], &MOE_SUM_GATE, &srcs, &params) };
        for &i in none {
            // SAFETY: as above.
            unsafe { (*self.nodes[i]).op = ffi::ggml_op_GGML_OP_NONE };
            self.none[i] = true;
        }
    }

    /// A MoE layer's tail from the `mul` at `at` (see the module doc).
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn moe(&mut self, at: usize, cuda: bool, c: &mut Counts) {
        // SAFETY: the caller's; matched nodes are valid tensors of the graph.
        unsafe {
            let Some(s) = self.match_sum(at) else {
                return;
            };
            let gate = self.match_gate(s.last);
            let m = self.nodes[s.at];
            let last = self.nodes[s.last];
            let adds: Vec<usize> = (s.at + 1..=s.last)
                .filter(|&i| (*self.nodes[i]).op == ffi::ggml_op_GGML_OP_ADD)
                .collect();
            let fused = cuda && self.ggml_fuses_sum(&s);
            // The sum's adds other than the last only read in the chain.
            let sum_internal = adds[..adds.len() - 1]
                .iter()
                .all(|&i| self.only_read_by(self.nodes[i], &adds));
            // A sum ggml-cuda fuses and its gate (#1371): one op at the gate's add in the fused
            // sum's rounding (the first product, then one FMA per expert, as ggml-cuda's
            // moe_weighted_reduction_f32), where the experts' rows are still there; the sum is
            // no longer written and read back, and a launch per layer goes.
            if fused
                && sum_internal
                && self.only_read_by(m, &adds)
                && let Some(gt) = &gate
                && self.only_read_by(last, &[gt.add])
            {
                let out = self.nodes[gt.add];
                let mut skip = adds.clone();
                skip.push(s.at);
                skip.extend(&gt.chain);
                let all = [
                    (s.experts, false),
                    (s.weights, false),
                    (gt.sh, true),
                    (gt.g, false),
                ];
                if self.may_read_at(gt.add, out, &all, &skip) {
                    let srcs = [s.experts, s.weights, gt.sh, gt.g];
                    make_external(out, &MOE_SUM_GATE, &srcs, &[1, 1, s.k as i32, 1]);
                    for &i in &skip {
                        (*self.nodes[i]).op = ffi::ggml_op_GGML_OP_NONE;
                        self.none[i] = true;
                    }
                    c.fused_gate += 1;
                    return;
                }
            }
            if !fused && sum_internal && self.only_read_by(m, &adds) {
                if let Some(gt) = &gate {
                    let out = self.nodes[gt.add];
                    let mut skip = adds.clone();
                    skip.push(s.at);
                    skip.extend(&gt.chain);
                    let gate_in = [(gt.sh, true), (gt.g, false)];
                    // The whole tail at the gate's add: the mul too, reading the experts' outputs.
                    let all: Vec<(Node, bool)> = [(s.experts, false), (s.weights, false)]
                        .into_iter()
                        .chain(gate_in)
                        .collect();
                    if self.only_read_by(last, &[gt.add])
                        && self.may_read_at(gt.add, out, &all, &skip)
                    {
                        let mut none = skip.clone();
                        none.sort_unstable();
                        let gate = Some((gt.sh, gt.g));
                        self.make_sum_gate(gt.add, s.experts, Some(s.weights), s.k, gate, &none);
                        c.sum_gate += 1;
                        return;
                    }
                    // ggml's mul kept, the adds and the gate reading its output.
                    skip.retain(|&i| i != s.at);
                    let weighted: Vec<(Node, bool)> =
                        [(m, false)].into_iter().chain(gate_in).collect();
                    if self.only_read_by(last, &[gt.add])
                        && self.may_read_at(gt.add, out, &weighted, &skip)
                    {
                        self.make_sum_gate(gt.add, m, None, s.k, Some((gt.sh, gt.g)), &skip);
                        c.weighted_gate += 1;
                        return;
                    }
                }
                // The adds alone, at the last (the mul's output is still allocated there).
                let none: Vec<usize> = adds[..adds.len() - 1].to_vec();
                if self.may_read_at(s.last, last, &[(m, false)], &none) {
                    self.make_sum_gate(s.last, m, None, s.k, None, &none);
                    c.sum += 1;
                }
            }
            // The gate alone, reading the sum (ggml's, or the op's just made).
            if let Some(gt) = gate
                && !self.none[gt.add]
            {
                let out = self.nodes[gt.add];
                let inputs = [(last, true), (gt.sh, true), (gt.g, false)];
                if self.may_read_at(gt.add, out, &inputs, &gt.chain) {
                    self.make_sum_gate(gt.add, last, None, 1, Some((gt.sh, gt.g)), &gt.chain);
                    c.gate += 1;
                }
            }
        }
    }

    /// The expert cache's id remap at the `get_rows` at `at`: `get_rows(table, ids')` with
    /// `ids'` a `cont` of I32 ids (or its reshape) read only there, and a table of one I32 per
    /// row.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn remap(&mut self, at: usize, c: &mut Counts) {
        // SAFETY: the caller's; nodes and sources are valid tensors.
        unsafe {
            let gr = self.nodes[at];
            let (table, idx) = ((*gr).src[0], (*gr).src[1]);
            if table.is_null() || idx.is_null() {
                return;
            }
            let i32_ty = ffi::ggml_type_GGML_TYPE_I32;
            let cont = if (*idx).op == ffi::ggml_op_GGML_OP_CONT {
                idx
            } else if (*idx).op == ffi::ggml_op_GGML_OP_RESHAPE
                && !(*idx).src[0].is_null()
                && (*(*idx).src[0]).op == ffi::ggml_op_GGML_OP_CONT
            {
                (*idx).src[0]
            } else {
                return;
            };
            let Some(&ci) = self.index.get(&(cont as usize)) else {
                return;
            };
            let ids = (*cont).src[0];
            if self.none[ci] || ids.is_null() || (*ids).data.is_null() {
                return;
            }
            let count = (*cont).ne.iter().product::<i64>();
            if (*table).type_ != i32_ty
                || (*table).ne[0] != 1
                || (*table).ne[2] != 1
                || (*table).ne[3] != 1
                || (*table).nb[0] != 4
                || (*gr).type_ != i32_ty
                || !ffi::ggml_is_contiguous(gr)
                || (*gr).ne != [1, count, 1, 1]
                || (*idx).ne != [count, 1, 1, 1]
                || (*cont).type_ != i32_ty
                || (*ids).type_ != i32_ty
                || (*ids).ne != (*cont).ne
                || (*ids).ne[2] != 1
                || (*ids).ne[3] != 1
                || (*ids).nb[0] % 4 != 0
                || (*ids).nb[1] % 4 != 0
                || !self.only_read_by(cont, &[at])
            {
                return;
            }
            // In place over the ids only when they are laid out as the output.
            let same = ffi::ggml_is_contiguous(ids);
            if !self.may_read_at(at, gr, &[(ids, same), (table, false)], &[ci]) {
                return;
            }
            make_external(gr, &IDS_REMAP, &[table, ids], &[]);
            (*cont).op = ffi::ggml_op_GGML_OP_NONE;
            self.none[ci] = true;
            c.remap += 1;
        }
    }

    /// The cast to BF16 (`ggml_cast`: a `cpy` into a new contiguous tensor) of all of `mix`'s
    /// values, read directly or through a reshape or view of all of them, by index.
    ///
    /// # Safety
    /// `mix` is a node of the graph.
    unsafe fn bf16_cast_of(&self, mix: Node) -> Option<usize> {
        // SAFETY: the caller's.
        unsafe { self.cast_of(mix, ffi::ggml_type_GGML_TYPE_BF16) }
    }

    /// [`Self::bf16_cast_of`] for a cast of all of `mix`'s values to `ty`.
    ///
    /// # Safety
    /// `mix` is a node of the graph.
    unsafe fn cast_of(&self, mix: Node, ty: ffi::ggml_type) -> Option<usize> {
        // SAFETY: the caller's; users are valid nodes.
        unsafe {
            let whole = |t: Node| {
                t == mix
                    || (is_view_op((*t).op)
                        && (*t).view_src == mix
                        && (*t).view_offs == 0
                        && ffi::ggml_is_contiguous(t)
                        && ffi::ggml_nelements(t) == ffi::ggml_nelements(mix))
            };
            let mut readers: Vec<usize> = self.users(mix).to_vec();
            for &u in self.users(mix) {
                if is_view_op((*self.nodes[u]).op) {
                    readers.extend(self.users(self.nodes[u]));
                }
            }
            readers.sort_unstable();
            readers.into_iter().find(|&j| {
                let t = self.nodes[j];
                !self.none[j]
                    && (*t).op == ffi::ggml_op_GGML_OP_CPY
                    && (*t).type_ == ty
                    && (*t).src[1] == t
                    && (*t).view_src.is_null()
                    && !(*t).data.is_null()
                    && ffi::ggml_is_contiguous(t)
                    && ffi::ggml_nelements(t) == ffi::ggml_nelements(mix)
                    && !(*t).src[0].is_null()
                    && whole((*t).src[0])
            })
        }
    }

    /// qwen4exp's BF16 hyper-connection mix at `at` ([`crate::model::qwen4::mix_cast_reads`])
    /// and the cast of its values to BF16: the mix writes the cast's values itself, rounded as
    /// ggml-cuda's copy rounds them (`__float2bfloat16`; the CPU's as ggml's CPU copy), into the
    /// cast's memory, and the cast becomes `GGML_OP_NONE`. Its memory is written earlier than
    /// the cast did, so only where none of it is what the mix reads or writes, and no node in
    /// between writes or reads it. Where the cast is the only reader of the F32 values (the
    /// attention's mix), the mix does not write them.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn mix_cast(&mut self, at: usize, c: &mut Counts) {
        // SAFETY: the caller's; nodes and sources are valid tensors.
        unsafe {
            let mix = self.nodes[at];
            let Some(reads) = crate::model::qwen4::mix_cast_reads(mix) else {
                return;
            };
            let Some(j) = self.bf16_cast_of(mix) else {
                return;
            };
            let cast = self.nodes[j];
            let (c0, c1) = span(cast);
            let hits = |(a, b): (usize, usize)| a < b && a < c1 && c0 < b;
            if c0 >= c1 || hits(span(mix)) || reads.iter().any(|&r| hits(r)) {
                return;
            }
            for k in at + 1..j {
                let n = self.nodes[k];
                if self.none[k] || is_view_op((*n).op) || (*n).op == ffi::ggml_op_GGML_OP_NONE {
                    continue;
                }
                if writes_over(n, cast)
                    || (*n).src.iter().any(|&s| !s.is_null() && overlap(s, cast))
                {
                    return;
                }
            }
            let skip_f32 = self.only_read_by(mix, &[j]);
            crate::model::qwen4::set_mix_cast(mix, cast, skip_f32);
            (*cast).op = ffi::ggml_op_GGML_OP_NONE;
            self.none[j] = true;
            self.moved.push((at, cast));
            c.mix_cast += 1;
            c.mix_f32_skipped += usize::from(skip_f32);
        }
    }

    /// qwen4exp's mixer tail in prompt steps with BF16 streams (`--hc-bf16`): the down matmul
    /// ([`crate::model::qwen4::hc_down::mul_mat`], F32 `lo`), the gate's scale and SiLU in
    /// place on it (`hc_lo_act`), then `lo` rounded to BF16 by the `hc_up_lob` node at `at`,
    /// which only the up-mix reads. Where `lo` and its activation have no other reader, the
    /// down matmul writes the activation rounded to BF16 straight into the part of that node
    /// the up-mix reads, with the two nodes' expressions (the same bits), and the two become
    /// `GGML_OP_NONE` (#1183): `lo` is no longer written as F32 and read back twice (5 KB a
    /// token a mixer at qwen4exp's rank of 320). That part is written earlier than the
    /// `hc_up_lob` node did, so only where it shares no memory with what the down matmul reads
    /// or writes, and no node in between writes or reads it.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn down_lob(&mut self, at: usize, c: &mut Counts) {
        use crate::model::qwen4::hc_down;
        // SAFETY: the caller's; nodes and sources are valid tensors.
        unsafe {
            let lob = self.nodes[at];
            let Some((act, (l0, l1))) = crate::model::qwen4::up_lob(lob) else {
                return;
            };
            let Some(ai) = self.index.get(&(act as usize)).copied() else {
                return;
            };
            if ai >= at || self.none[ai] {
                return;
            }
            let Some(scale) = crate::model::qwen4::lo_act_scale(act) else {
                return;
            };
            let down = (*act).src[0];
            let Some(di) = (!down.is_null())
                .then(|| self.index.get(&(down as usize)).copied())
                .flatten()
            else {
                return;
            };
            // The activation runs in place on all of the down matmul's F32 output.
            if di >= ai
                || self.none[di]
                || !hc_down::is_down(down)
                || span(act) != span(down)
                || (*act).ne != (*down).ne
                || !f32_contiguous(down)
                || !self.only_read_by(down, &[ai])
                || !self.only_read_by(act, &[at])
            {
                return;
            }
            let hits = |(a, b): (usize, usize)| a < b && a < l1 && l0 < b;
            if l0 >= l1
                || hits(span(down))
                || (*down).src.iter().any(|&s| !s.is_null() && hits(span(s)))
            {
                return;
            }
            for k in di + 1..at {
                let n = self.nodes[k];
                if k == ai
                    || self.none[k]
                    || is_view_op((*n).op)
                    || (*n).op == ffi::ggml_op_GGML_OP_NONE
                {
                    continue;
                }
                if writes(n).iter().any(|&w| hits(w))
                    || (*n).src.iter().any(|&s| !s.is_null() && hits(span(s)))
                {
                    return;
                }
            }
            if self
                .moved
                .iter()
                .any(|&(k, t)| k > di && k < at && hits(span(t)))
            {
                return;
            }
            hc_down::set_lob(down, lob, scale);
            for i in [ai, at] {
                (*self.nodes[i]).op = ffi::ggml_op_GGML_OP_NONE;
                self.none[i] = true;
            }
            self.moved.push((di, lob));
            c.down_lob += 1;
        }
    }

    /// Whether no node in `from..to` that runs (not a view, not turned off) has its output in
    /// `ranges` (`(start, end)` bytes).
    ///
    /// # Safety
    /// `from..to` are node indices.
    unsafe fn unwritten(&self, from: usize, to: usize, ranges: &[(usize, usize)]) -> bool {
        // SAFETY: the caller's; nodes are valid tensors.
        unsafe {
            (from..to).all(|k| {
                let n = self.nodes[k];
                if self.none[k] || is_view_op((*n).op) || (*n).op == ffi::ggml_op_GGML_OP_NONE {
                    return true;
                }
                writes(n)
                    .iter()
                    .all(|&(a, b)| a >= b || !ranges.iter().any(|&(x, y)| x < y && x < b && a < y))
            })
        }
    }

    /// The sequence-parallel all-gather at `at` on CUDA (#1176,
    /// [`crate::tp_net::seq_par::all_gather`]), a block input gathered from every rank's share.
    ///
    /// Where its source is qwen4exp's BF16 hyper-connection mix
    /// ([`crate::model::qwen4::mix_cast_reads`]) that nothing else reads, the gather runs the
    /// mix itself, its values rounded straight into the send buffer
    /// ([`crate::tp_net::seq_par::take_mix`]): the mix node launches nothing. The mix then runs
    /// at the gather's place in the graph, so only where no node in between writes what it
    /// reads.
    ///
    /// Where the BF16 gather's output is cast to F32 (for the block's F32 readers), the gather
    /// writes the cast's values too, this rank's share while the peers' travel
    /// ([`crate::tp_net::seq_par::take_cast`]), and the cast becomes `GGML_OP_NONE`. Its memory
    /// is written earlier than the cast did, so only where no node in between writes or reads
    /// it and it is not the gather's own.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn gather(&mut self, at: usize, c: &mut Counts) {
        use crate::tp_net::seq_par;
        // SAFETY: the caller's; nodes and sources are valid tensors.
        unsafe {
            let ag = self.nodes[at];
            if !seq_par::is_all_gather(ag) || (*ag).data.is_null() || (*ag).src[0].is_null() {
                return;
            }
            let src = (*ag).src[0];
            let mix = if (*src).view_src.is_null() {
                src
            } else {
                (*src).view_src
            };
            if seq_par::gather_mix()
                && let Some(&m) = self.index.get(&(mix as usize))
                && m < at
                && !self.none[m]
                && let Some(reads) = crate::model::qwen4::mix_cast_reads(mix)
                && self.only_read_by(mix, &[at])
                && self.unwritten(m + 1, at, &reads)
                && seq_par::take_mix(ag, mix)
            {
                crate::model::qwen4::set_mix_by_exchange(mix);
                c.gather_mix += 1;
            }
            if !seq_par::gather_widen() || (*ag).type_ != ffi::ggml_type_GGML_TYPE_BF16 {
                return;
            }
            let Some(j) = self.cast_of(ag, ffi::ggml_type_GGML_TYPE_F32) else {
                return;
            };
            let cast = self.nodes[j];
            if j <= at || overlap(ag, cast) {
                return;
            }
            for k in at + 1..j {
                let n = self.nodes[k];
                if self.none[k] || is_view_op((*n).op) || (*n).op == ffi::ggml_op_GGML_OP_NONE {
                    continue;
                }
                if writes_over(n, cast)
                    || (*n).src.iter().any(|&s| !s.is_null() && overlap(s, cast))
                {
                    return;
                }
            }
            if seq_par::take_cast(ag, cast) {
                (*cast).op = ffi::ggml_op_GGML_OP_NONE;
                self.none[j] = true;
                self.moved.push((at, cast));
                c.gather_cast += 1;
            }
        }
    }

    /// The query's head norm and RoPE of the prompt attention at `at` (qwen4exp's, gated under
    /// `--dense-fp8-prompt`, [`crate::model::qwen4::qsa_attn::gated_codes`], or plain,
    /// [`crate::model::qwen4::qsa_attn::is_prompt_attn`]) on CUDA: where its
    /// query is ggml's `rms_norm`, `mul` by the weight and `rope_multi` of the projection's
    /// rows, read by nothing else, the attention kernel makes those values itself from the
    /// rows, as ggml-cuda's kernels make them ([`crate::model::qwen4::qsa_attn::fold_q`]), and
    /// the three nodes become `GGML_OP_NONE` (#1183). Why it does not, logged once.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn q_norm_rope(&mut self, at: usize, c: &mut Counts) {
        use crate::model::qwen4::qsa_attn;
        // SAFETY: the caller's.
        unsafe {
            if qsa_attn::is_q_folded(self.nodes[at]) {
                return;
            }
            match self.match_q_norm_rope(at) {
                Ok((f, none)) => {
                    qsa_attn::fold_q(self.nodes[at], &f);
                    for i in none {
                        (*self.nodes[i]).op = ffi::ggml_op_GGML_OP_NONE;
                        self.none[i] = true;
                    }
                    c.q_norm_rope += 1;
                }
                Err(why) => {
                    if !Q_NORM_ROPE_LOGGED.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            "QSA attention: the query's norm and RoPE stay ggml's nodes (logged \
                             once): {why}"
                        );
                    }
                }
            }
        }
    }

    /// [`Self::q_norm_rope`]'s chain at `at`: the fold and the nodes it turns off, or why not.
    ///
    /// # Safety
    /// `at` is a node index of a gated or plain prompt attention.
    unsafe fn match_q_norm_rope(
        &self,
        at: usize,
    ) -> Result<(crate::model::qwen4::qsa_attn::QNormRope, [usize; 3]), &'static str> {
        use crate::model::qwen4::qsa_attn;
        // SAFETY: the caller's; nodes and sources are valid tensors of the graph.
        unsafe {
            let attn = self.nodes[at];
            if let Some(why) = qsa_attn::fold_q_off(attn) {
                return Err(why);
            }
            let q = (*attn).src[0];
            let mut rope = q;
            while is_view_op((*rope).op) && !(*rope).src[0].is_null() {
                rope = (*rope).src[0];
            }
            let idx = |t: Node| self.index.get(&(t as usize)).copied().filter(|&i| i < at);
            let is = |t: Node, op: ffi::ggml_op| !t.is_null() && (*t).op == op;
            if !is(rope, ffi::ggml_op_GGML_OP_ROPE) || root(q) != rope {
                return Err("the query is not a RoPE's output");
            }
            let mul = (*rope).src[0];
            let rms = if is(mul, ffi::ggml_op_GGML_OP_MUL) {
                (*mul).src[0]
            } else {
                std::ptr::null_mut()
            };
            if !is(rms, ffi::ggml_op_GGML_OP_RMS_NORM) {
                return Err("the RoPE's input is not an rms_norm times a weight");
            }
            let (Some(ri), Some(mi), Some(oi)) = (idx(rope), idx(mul), idx(rms)) else {
                return Err("the chain's nodes are not the graph's");
            };
            if self.none[ri] || self.none[mi] || self.none[oi] {
                return Err("the chain's nodes are rewritten already");
            }
            let (raw, w, pos) = ((*rms).src[0], (*mul).src[1], (*rope).src[1]);
            let f32 = ffi::ggml_type_GGML_TYPE_F32;
            let ne = (*rope).ne;
            let d = ne[0];
            // The RoPE: rope_multi forward, as qwen4exp builds it (no frequency factors, no
            // YaRN, no offset), into a tensor of its own.
            let p = &(*rope).op_params;
            let pf = |i: usize| f32::from_bits(p[i] as u32);
            let (n_dims, mode) = (p[1], p[2]);
            let sections = [p[11], p[12], p[13], p[14]];
            if (*rope).type_ != f32
                || !(*rope).view_src.is_null()
                || !ffi::ggml_is_contiguous(rope)
                || ne[3] != 1
                || !(*rope).src[2].is_null()
                || (mode != super::ROPE_IMROPE && mode != 8)
                || p[15] != 0
                || pf(7) != 0.0
                || n_dims <= 0
                || n_dims % 2 != 0
                || i64::from(n_dims) > d
                || !sections.iter().all(|s| (0..256).contains(s))
                || sections.iter().sum::<i32>() == 0
            {
                return Err("not rope_multi (IMROPE / MROPE, no frequency factors or YaRN)");
            }
            if pos.is_null()
                || (*pos).type_ != ffi::ggml_type_GGML_TYPE_I32
                || (*pos).data.is_null()
                || !ffi::ggml_is_contiguous(pos)
                || (*pos).ne != [4 * ne[2], 1, 1, 1]
            {
                return Err("the RoPE's positions are not 4 per token");
            }
            // The norm times the weight: of the query rows (columns contiguous), a weight of
            // a row's size.
            if (*mul).type_ != f32
                || !(*mul).view_src.is_null()
                || (*mul).ne != ne
                || (*rms).type_ != f32
                || !(*rms).view_src.is_null()
                || (*rms).ne != ne
                || raw.is_null()
                || (*raw).type_ != f32
                || (*raw).data.is_null()
                || (*raw).ne != ne
                || (*raw).nb[0] != 4
                || w.is_null()
                || (*w).type_ != f32
                || (*w).data.is_null()
                || (*w).ne != [d, 1, 1, 1]
                || (*w).nb[0] != 4
            {
                return Err("the norm is not of the query rows times a weight of a row");
            }
            // The attention's query: tokens `off..` of the RoPE's output, viewed as they lie.
            let (qt, rt) = (&*q, &*rope);
            let bytes = (qt.data as usize).wrapping_sub(rt.data as usize);
            let off = bytes / rt.nb[2];
            if qt.data.is_null()
                || (qt.data as usize) < (rt.data as usize)
                || bytes % rt.nb[2] != 0
                || qt.ne[0] != d
                || qt.ne[1] != ne[1]
                || qt.nb[..3] != rt.nb[..3]
                || (qt.ne[3] != 1 && qt.nb[3] != qt.nb[2] * qt.ne[2] as usize)
                || off as i64 + qt.ne[2] * qt.ne[3] > ne[2]
            {
                return Err("the query is not whole tokens of the RoPE's output");
            }
            if !self.only_read_by(rms, &[mi])
                || !self.only_read_by(mul, &[ri])
                || !self.only_read_by(rope, &[at])
            {
                return Err("the norm, the weight's product or the RoPE has other readers");
            }
            if !self.may_read_at(
                at,
                attn,
                &[(raw, false), (w, false), (pos, false)],
                &[oi, mi, ri],
            ) {
                return Err("the query rows' memory is reused before the attention");
            }
            // may_read_at sees each node's own output and sources; the writes mix_cast and
            // gather moved earlier (rewrites of nodes before `at`, so already made) are not
            // among them. None may touch what the attention now reads.
            for x in [raw, w, pos] {
                let from = self.index.get(&(root(x) as usize)).map_or(0, |&i| i + 1);
                if self
                    .moved
                    .iter()
                    .any(|&(k, t)| k >= from && k < at && overlap(t, x))
                {
                    return Err("a rewritten node writes what the attention would read");
                }
            }
            let f = qsa_attn::QNormRope {
                raw,
                w,
                pos,
                eps: f32::from_bits((*rms).op_params[0] as u32),
                n_dims,
                sections,
                imrope: mode == super::ROPE_IMROPE,
                freq_base: pf(5),
                freq_scale: pf(6),
                attn_factor: pf(8),
                off: off as i32,
            };
            Ok((f, [oi, mi, ri]))
        }
    }

    /// A gated DeltaNet's conv at `at` whose input's GEMM may run it
    /// ([`super::fused::gemm_allowed`]) on CUDA: where its input is all of the output of a
    /// dynamic FP8 GEMM ([`crate::model::fp8::conv_gemm`]) that only the conv reads, the GEMM's
    /// node launches nothing and the conv runs both, the conv in the GEMM's epilogue where its
    /// kernel takes the shape, else the two kernels ([`super::fused::P_GEMM`], #1183): the
    /// GEMM's output is no longer written and read back. The GEMM then runs at the conv's
    /// place, so only where no node in between writes or reads (as another tensor) what the
    /// GEMM reads.
    ///
    /// # Safety
    /// `at` is a node index.
    unsafe fn conv_gemm(&mut self, at: usize, c: &mut Counts) {
        // SAFETY: the caller's.
        unsafe {
            match self.match_conv_gemm(at) {
                Ok(mi) => {
                    crate::ggml::set_external_param(
                        self.nodes[at],
                        super::fused::P_GEMM,
                        super::fused::GEMM_FUSED,
                    );
                    (*self.nodes[mi]).op = ffi::ggml_op_GGML_OP_NONE;
                    self.none[mi] = true;
                    c.conv_gemm += 1;
                }
                Err(why) => {
                    if !CONV_GEMM_LOGGED.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            "gated DeltaNet: the conv stays a kernel of its own after the qkv \
                             GEMM (logged once): {why}"
                        );
                    }
                }
            }
        }
    }

    /// [`Self::conv_gemm`]'s GEMM node for the conv at `at`, or why not.
    ///
    /// # Safety
    /// `at` is the index of a conv node.
    unsafe fn match_conv_gemm(&self, at: usize) -> Result<usize, &'static str> {
        // SAFETY: the caller's; nodes and sources are valid tensors of the graph.
        unsafe {
            let conv = self.nodes[at];
            let (x, w) = ((*conv).src[0], (*conv).src[2]);
            if x.is_null() || w.is_null() || !(*conv).src[3].is_null() {
                return Err("the conv prefetches a weight");
            }
            let keep = external_params(&*conv)[0];
            if (*w).ne[0] != 4 || i64::from(keep) != (*w).ne[0] - 1 || (*x).ne[2] != 1 {
                return Err("not one sequence's conv of 4 taps keeping its state");
            }
            let mm8 = root(x);
            let Some(mi) = self.index.get(&(mm8 as usize)).copied().filter(|&i| i < at) else {
                return Err("the conv's input is no node before it");
            };
            if self.none[mi] || !crate::model::fp8::conv_gemm(mm8) {
                return Err("the conv's input is not a dynamic FP8 GEMM's output");
            }
            let (xt, mt) = (&*x, &*mm8);
            let tokens = mt.ne[1] * mt.ne[2] * mt.ne[3];
            if xt.data != mt.data
                || xt.ne[0] != mt.ne[0]
                || xt.ne[1] != tokens
                || xt.nb[0] != 4
                || xt.nb[1] != mt.nb[1]
            {
                return Err("the conv's input is not all of the GEMM's output");
            }
            if !self.only_read_by(mm8, &[at]) {
                return Err("the GEMM's output has other readers");
            }
            // What the GEMM reads: its weight, codes and weight scale (a model's weights are
            // neither the graph's nodes nor its inputs, so nothing in it writes them).
            let input = ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_INPUT as i32;
            let ins: Vec<Node> = [mt.src[0], mt.src[1], mt.src[2]]
                .into_iter()
                .filter(|&t| {
                    !t.is_null()
                        && (self.index.contains_key(&(root(t) as usize))
                            || (*root(t)).flags & input != 0)
                })
                .collect();
            let reads: Vec<(Node, bool)> = ins.iter().map(|&t| (t, false)).collect();
            if !self.may_read_at(at, conv, &reads, &[mi]) {
                return Err("the GEMM's codes' memory is reused before the conv");
            }
            for &x in &ins {
                let from = self.index.get(&(root(x) as usize)).map_or(0, |&i| i + 1);
                if self
                    .moved
                    .iter()
                    .any(|&(k, t)| k >= from && k < at && overlap(t, x))
                {
                    return Err("a rewritten node writes what the GEMM reads");
                }
            }
            Ok(mi)
        }
    }
}

/// Whether [`Graph::q_norm_rope`] said why it left a graph's chain.
static Q_NORM_ROPE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether [`Graph::conv_gemm`] said why it left a graph's conv.
static CONV_GEMM_LOGGED: AtomicBool = AtomicBool::new(false);

unsafe fn cpu_moe_sum_gate(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by the rewrite (see MOE_SUM_GATE), host tensors.
    unsafe {
        let [weights, gated, k, fma, ..] = external_params(dst);
        let x = &*dst.src[0];
        let w = (weights != 0).then(|| &*dst.src[1]);
        let at = 1 + usize::from(weights != 0);
        let gate = (gated != 0).then(|| (&*dst.src[at], &*dst.src[at + 1]));
        let (e, n, k) = (dst.ne[0] as usize, dst.ne[1] as usize, k as usize);
        let out = dst.data as *mut f32;
        // F32 rows, or BF16 rows widened exactly (`fold`'s `fuse_tail`, #1183), as ggml's copy
        // to F32 widens them.
        let x16 = x.type_ == ffi::ggml_type_GGML_TYPE_BF16;
        let xv = |i: usize| {
            if x16 {
                f32::from_bits(u32::from(*(x.data as *const u16).add(i)) << 16)
            } else {
                *(x.data as *const f32).add(i)
            }
        };
        for t in (ith..n).step_by(nth) {
            let s = gate.map(|(_, g)| {
                let gv = *((g.data as *const u8).add(t * g.nb[1]) as *const f32);
                1.0 / (1.0 + (-gv).exp())
            });
            for col in 0..e {
                let weight = |j: usize| w.map(|w| *(w.data as *const f32).add(t * k + j));
                let term = |j: usize| {
                    let v = xv((t * k + j) * e + col);
                    match weight(j) {
                        Some(wj) => v * wj,
                        None => v,
                    }
                };
                let mut sum = if fma != 0 {
                    // ggml-cuda's fused sum; with FMA_SKIP a zero weight's row not read (see
                    // MOE_SUM_GATE).
                    let wj = |j: usize| weight(j).unwrap_or(1.0);
                    let row = |j: usize| {
                        if fma == FMA_SKIP && wj(j) == 0.0 {
                            0.0
                        } else {
                            xv((t * k + j) * e + col)
                        }
                    };
                    (1..k).fold(row(0) * wj(0), |acc, j| row(j).mul_add(wj(j), acc))
                } else {
                    (1..k).fold(term(0), |acc, j| acc + term(j))
                };
                if let (Some((sh, _)), Some(s)) = (gate, s) {
                    sum += *(sh.data as *const f32).add(t * e + col) * s;
                }
                *out.add(t * e + col) = sum;
            }
        }
    }
}

unsafe fn cpu_ids_remap(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by the rewrite (see IDS_REMAP), host tensors.
    unsafe {
        let (table, ids) = (&*dst.src[0], &*dst.src[1]);
        let ne0 = ids.ne[0] as usize;
        let n = dst.ne[1] as usize;
        let out = dst.data as *mut i32;
        for i in (ith..n).step_by(nth) {
            let (i0, i1) = (i % ne0, i / ne0);
            let r = *((ids.data as *const u8).add(i0 * ids.nb[0] + i1 * ids.nb[1]) as *const i32);
            *out.add(i) = *((table.data as *const u8).add(r as usize * table.nb[1]) as *const i32);
        }
    }
}

/// `legion_moe_sum_gate` (src/cuda/node_fuse.cu).
#[cfg(feature = "cuda")]
#[repr(C)]
struct SumGate {
    x: *const f32,
    w: *const f32,
    sh: *const f32,
    g: *const f32,
    g_ld: i64,
    out: *mut f32,
    n_embd: i64,
    k: i32,
    n_tok: i32,
    skip_zero: i32,
    out16: *mut u16,
    x16: *const u16,
}

/// `legion_ids_remap` (src/cuda/node_fuse.cu).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Remap {
    ids: *const i32,
    s0: i64,
    s1: i64,
    ne0: i64,
    n: i64,
    table: *const u8,
    table_nb1: i64,
    out: *mut i32,
}

/// `dim3`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    /// The kernels as the CUDA runtime knows them (their host stubs' addresses), for
    /// `cudaLaunchKernel`.
    static legion_moe_sum_gate_kernel: *const c_void;
    static legion_moe_tail_fma_kernel: *const c_void;
    static legion_moe_tail_fma4_kernel: *const c_void;
    static legion_moe_tail_fma_x16_kernel: *const c_void;
    static legion_moe_tail_fma4_x16_kernel: *const c_void;
    static legion_moe_tail_plain_x16_kernel: *const c_void;
    static legion_moe_tail_plain4_x16_kernel: *const c_void;
    static legion_ids_remap_kernel: *const c_void;
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// Threads per CTA: one column (or id) each.
#[cfg(feature = "cuda")]
const THREADS: u32 = 256;

#[cfg(feature = "cuda")]
unsafe fn cuda_moe_sum_gate(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // The reduce-scatter reading it runs it (#1176).
    if external_params(dst)[P_BY_EXCHANGE] != 0 {
        return Ok(());
    }
    // SAFETY: the caller's.
    unsafe { launch_sum_gate(dst, None, None, stream) }
}

/// For the reduce-scatter that took over the [`MOE_SUM_GATE`] node `dst` (#1176, see
/// [`P_BY_EXCHANGE`]): runs it on `stream`, into its own output (`out16` `None`, an F32
/// exchange) or with its values rounded to BF16 at the device address `out16` instead,
/// `[n_embd, n_tok]` contiguous (the send buffer). `tokens`: only the node's tokens `(first,
/// count)`, at their places (the kernel works a token at a time, so the launches of a split
/// give every value the whole launch's bits): the exchange makes the peers' tokens first and
/// its own while they travel.
///
/// # Safety
/// `dst` is such a node of an allocated graph, its sources' memory still holding their values
/// (the exchange reads them too); `out16` device-writable for the node's values; `tokens`
/// within the node's.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn launch_tail(
    dst: &ffi::ggml_tensor,
    out16: Option<u64>,
    tokens: Option<(usize, usize)>,
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe { launch_sum_gate(dst, out16, tokens, stream) }
}

/// # Safety
/// `dst` is a [`MOE_SUM_GATE`] node of an allocated graph whose sources hold their values;
/// `out16` (fused-sum form only) and `tokens` as [`launch_tail`]'s.
#[cfg(feature = "cuda")]
unsafe fn launch_sum_gate(
    dst: &ffi::ggml_tensor,
    out16: Option<u64>,
    tokens: Option<(usize, usize)>,
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: a node made by the rewrite, device tensors of the stream's device; the kernel
    // reads `p` from the launch's copy of its argument.
    unsafe {
        let [weights, gated, k, fma, ..] = external_params(dst);
        if out16.is_some() && fma == 0 {
            return Err("moe_sum_gate: BF16 values from the fused sum only".into());
        }
        let x = &*dst.src[0];
        let w = (weights != 0).then(|| &*dst.src[1]);
        let at = 1 + usize::from(weights != 0);
        let gate = (gated != 0).then(|| (&*dst.src[at], &*dst.src[at + 1]));
        let e = dst.ne[0];
        let (t0, n) = match tokens {
            Some((a, c)) if (a + c) as i64 <= dst.ne[1] => (a, c as i64),
            Some(_) => return Err("moe_sum_gate: tokens past the node's".into()),
            None => (0, dst.ne[1]),
        };
        if n < 1 || e < 1 {
            return Ok(());
        }
        if fma != 0 && (w.is_none() || gate.is_none()) {
            return Err("moe_sum_gate: the fused sum needs the weights and the gate".into());
        }
        // BF16 experts' rows (`fold`'s `fuse_tail` and `plain_tail`, #1183): the tail kernels
        // only, which take the weights and the gate.
        let x16 = x.type_ == ffi::ggml_type_GGML_TYPE_BF16;
        if x16 && (w.is_none() || gate.is_none()) {
            return Err("moe_sum_gate: BF16 rows need the weights and the gate".into());
        }
        // Token `t0`'s place in each tensor (the kernels index them by token).
        let g_ld = gate.map_or(0, |(_, g)| g.nb[1] / 4);
        let (ke, e_us) = (k as usize * e as usize, e as usize);
        let out16 = out16.map(|a| a + (t0 * e_us * 2) as u64);
        let mut p = SumGate {
            x: if x16 {
                std::ptr::null()
            } else {
                (x.data as *const f32).add(t0 * ke)
            },
            w: w.map_or(std::ptr::null(), |w| {
                (w.data as *const f32).add(t0 * k as usize)
            }),
            sh: gate.map_or(std::ptr::null(), |(sh, _)| {
                (sh.data as *const f32).add(t0 * e_us)
            }),
            g: gate.map_or(std::ptr::null(), |(_, g)| {
                (g.data as *const f32).add(t0 * g_ld)
            }),
            g_ld: g_ld as i64,
            out: (dst.data as *mut f32).add(t0 * e_us),
            n_embd: e,
            k,
            n_tok: n as i32,
            skip_zero: i32::from(fma == FMA_SKIP),
            out16: out16.map_or(std::ptr::null_mut(), |a| a as *mut u16),
            x16: if x16 {
                (x.data as *const u16).add(t0 * ke)
            } else {
                std::ptr::null()
            },
        };
        // The fused sum's kernel: 4 columns a thread where every row is 16-byte aligned (the
        // BF16 values' rows 8-byte aligned).
        let aligned = |t: *const f32| (t as usize).is_multiple_of(16);
        let out_aligned = match out16 {
            Some(a) => a.is_multiple_of(8),
            None => aligned(p.out.cast_const()),
        };
        let x_aligned = if x16 {
            (p.x16 as usize).is_multiple_of(8)
        } else {
            aligned(p.x)
        };
        let v4 = (fma != 0 || x16) && e % 4 == 0 && x_aligned && aligned(p.sh) && out_aligned;
        let (kernel, cols) = match (fma != 0, v4, x16) {
            (false, _, false) => (legion_moe_sum_gate_kernel, 1),
            (false, false, true) => (legion_moe_tail_plain_x16_kernel, 1),
            (false, true, true) => (legion_moe_tail_plain4_x16_kernel, 4),
            (true, false, false) => (legion_moe_tail_fma_kernel, 1),
            (true, true, false) => (legion_moe_tail_fma4_kernel, 4),
            (true, false, true) => (legion_moe_tail_fma_x16_kernel, 1),
            (true, true, true) => (legion_moe_tail_fma4_x16_kernel, 4),
        };
        let grid = Dim3 {
            x: n as u32,
            y: (e as u64).div_ceil(u64::from(THREADS) * cols) as u32,
            z: 1,
        };
        let block = Dim3 {
            x: THREADS,
            y: 1,
            z: 1,
        };
        let mut args = [(&raw mut p).cast::<c_void>()];
        match cudaLaunchKernel(kernel, grid, block, args.as_mut_ptr(), 0, stream) {
            0 => Ok(()),
            e => Err(format!("moe_sum_gate: CUDA error {e}")),
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_ids_remap(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by the rewrite, device tensors of the stream's device.
    unsafe {
        let (table, ids) = (&*dst.src[0], &*dst.src[1]);
        let n = dst.ne[1];
        if n < 1 {
            return Ok(());
        }
        let mut p = Remap {
            ids: ids.data as *const i32,
            s0: (ids.nb[0] / 4) as i64,
            s1: (ids.nb[1] / 4) as i64,
            ne0: ids.ne[0],
            n,
            table: table.data as *const u8,
            table_nb1: table.nb[1] as i64,
            out: dst.data as *mut i32,
        };
        let grid = Dim3 {
            x: (n as u64).div_ceil(u64::from(THREADS)) as u32,
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: THREADS,
            y: 1,
            z: 1,
        };
        let mut args = [(&raw mut p).cast::<c_void>()];
        match cudaLaunchKernel(
            legion_ids_remap_kernel,
            grid,
            block,
            args.as_mut_ptr(),
            0,
            stream,
        ) {
            0 => Ok(()),
            e => Err(format!("ids_remap: CUDA error {e}")),
        }
    }
}
