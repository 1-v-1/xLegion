//! The model-neutral core every architecture runs on: [`Model`] (weights and the graph builder),
//! the [`Executor`] and its pools (paged KV, recurrent states), paged and gather attention, the
//! speculative verify and MTP machinery, [`Linear`] and the expert matvec. The architectures'
//! own parts live in their modules under [`crate::model`], behind the hooks of [`Arch`]: layer
//! kinds, extra inputs, the residual scheme, attention variants, the MTP head. This module
//! builds the shared blocks: gated DeltaNet, gated attention with multi-section RoPE, the MoE
//! layer with a gated shared expert, the dense SwiGLU FFN, and the batch step around the
//! architecture's layer stack.
//!
//! [`Model::forward`] runs a batch of tokens against a [`SeqState`] (F16 KV cache for the attention
//! layers, conv + delta-rule state for the DeltaNet layers): the whole prompt for prefill, then
//! one token per decode step. Graph structure follows llama.cpp's `src/models/qwen35moe.cpp`,
//! `qwen35.cpp` and `delta-net-base.cpp` (MIT), op for op. On the CPU backend the logits are bit-identical to
//! llama.cpp run with flash attention and weight repacking off (see `tests/qwen35.rs`); with
//! llama.cpp's defaults they differ by rounding only, which Q8_0 activation quantization in the
//! quantized matmuls amplifies layer by layer (a 1-ulp input change can flip a rounding).

pub(crate) mod arch;
pub mod capture;
pub(crate) mod decode_fuse;
pub(crate) mod dense_twins;
pub use decode_fuse::set_decode_fuse;
pub(crate) mod node_fuse;
pub use node_fuse::set_node_fuse;
mod draft_head;
mod exec;
pub mod expert_mv;
pub(crate) mod f16_weight;
pub(crate) mod fused;
pub(crate) mod gate_q8;
pub use gate_q8::{set_gate_norm, set_gate_q8};
pub(crate) mod gdn;
pub use fused::{set_delta_prep, set_gated_norm, set_moe_combine, set_router_join, set_shexp_gate};
pub(crate) mod gdn_mma;
pub(crate) mod gdn_scan;
pub(crate) mod graph_size;
pub(crate) mod grid_y;
#[cfg(feature = "cuda")]
pub use gdn::bench as gdn_bench;
pub use gdn::set_gdn;
pub use gdn::set_gdn_decode;
pub use gdn::set_gdn_pad_skip;
pub use gdn::set_gdn_replay_few;
pub use gdn::set_gdn_replay_staged;
pub use gdn_mma::{set_gdn_ahead, set_gdn_mma, set_gdn_staged};
pub use gdn_scan::set_gdn_scan;
pub(crate) use graph_size::graph_size;
pub use norm_rope::{set_kv_append, set_norm_rope};
pub use paged::cold_bench as paged_cold_bench;
pub use paged::d512_bench as paged_d512_bench;
pub use paged::grid_bench as paged_grid_bench;
pub use paged::qm_bench as paged_qm_bench;
pub use paged::wmma_bench as paged_split_bench;
pub(crate) mod shape_diff;
pub(crate) mod shared_q8;
pub use shared_q8::set_shared_q8;
pub use shared_q8::small::set_shared_q8_small;
mod joined;
pub use joined::{
    joined_matmuls_built, set_joined_matmuls,
    set_prompt_min_tokens as set_joined_prompt_min_tokens, set_prompt_qkv as set_joined_prompt_qkv,
    set_prompt_z as set_joined_prompt_z,
};
pub mod kv_type;
pub mod l2_prefetch;
mod linear;
pub mod media;
pub mod mma_peak;
pub mod mmid_group;
pub use mmid_group::set_mmid_group;
pub mod mmq_ids;
pub use mmq_ids::set_mmq_ids;
pub(crate) mod mmq_preq;
pub use mmq_preq::set_mmq_preq;
pub(crate) mod norm_rope;
pub mod nvfp4_once;
pub use nvfp4_once::{set_nvfp4_mv1, set_nvfp4_once};
pub mod head_mm;
pub use head_mm::set_head_mm;
pub(crate) mod head_split;
pub mod nvfp4_mvq;
pub use nvfp4_mvq::set_nvfp4_mvq;
pub mod q4k_head;
pub use q4k_head::set_q4k_head;
pub mod q4k_mv;
pub mod q8_group;
pub mod q8_head;
pub mod q8_mv;
pub(crate) use linear::{bf16_cast_joined, bf16_join_fits, f16_joined, has_precision_hint};
pub use q8_group::set_q8_group;
pub use q8_head::set_q8_head;
pub use q8_mv::set_q8_mv;
pub mod q_small_m;
pub use q_small_m::set_q_small_m;
pub(crate) mod mtp;
pub mod mtp_moe;
pub mod mvf_bf16;
pub use mvf_bf16::set_mvf_ab;
pub mod pad_rows;
pub(crate) mod paged;
pub mod pair;
pub(crate) mod picks;
mod spec;
pub(crate) mod stable_fusions;
pub mod stage_ops;
pub use stable_fusions::set_stable_fusions;
pub(crate) mod legion_router;
pub mod route_rec;
pub use legion_router::{on as legion_router_on, set_legion_router};
pub(crate) mod router_bf16;
pub use router_bf16::set_router_bf16;
pub mod router_cells;
pub(crate) mod router_mv;
pub use router_cells::set_router_cell;
pub use router_mv::set_router_mv;
pub(crate) mod mmvq_glu;
pub use mmvq_glu::set_mmvq_glu;
pub(crate) mod state;
#[cfg(test)]
mod step_ops;
pub mod tp;
pub(crate) mod tp_ep;
pub mod traffic;
pub mod turboquant;
mod window_attn;

pub use arch::{Arch, ArchRef, Recurrent, TokenConv};
pub use exec::{
    ChainOutput, Executor, LENT_SCRATCH, MediaTable, PROMPT_GRAPHS, PassRow, Pool, PromptNext,
    Remote, StateCapture, StepPart, TpLead, default_verify_budget, from_wire, from_wire_with,
    prompt_buffer_reserve, prompt_buffers, prompt_buffers_sharing, prompt_graphs_as_reserved,
    set_mtp_kept_graphs, set_prompt_buffer_reserve, set_prompt_build_ahead, set_prompt_step_stats,
    set_verify_kept_graphs, verify_kept_graphs,
};
pub use kv_type::{KvType, KvTypes};
pub use linear::{FfnFusion, Fp8Act, Linear, Nvfp4A4, Nvfp4Act, Nvfp4Mm};
pub use media::{ImageLayout, ImageSpan, Media};
pub use mtp::{DraftHeadType, MtpGraph, MtpOutput};
pub use spec::{
    Replay, SpecPool, set_commit_in_verify, set_commit_slots, set_state_defer,
    set_state_defer_min_seqs, set_state_defer_rows, set_tp_commit_in_verify_min_seqs,
    tp_commit_in_verify_min_seqs,
};
pub use state::{KV_BLOCK, KvPool, KvRing, KvTier, SeqState, SplitTier, StatePool, fnv1a};
pub mod slot_cache;
pub use slot_cache::{KV_SLOT_CACHE_MIN_TOKENS, MapLayout, SlotCachePlan};

use crate::ggml::{
    Backend, BufferType, ComputeAllocator, Context, GgmlError, Graph, Tensor, types,
};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::dense_mv;
use crate::model::fp8_act;
use crate::model::moe_ffn;
use crate::residency::cpu_share;
use crate::weights::{LoadError, Weights};
use picks::{Need, Picks, took};

/// `GGML_ROPE_TYPE_IMROPE`: interleaved multi-section RoPE.
pub(crate) const ROPE_IMROPE: i32 = 40;

/// Attention runs over a key span padded to a multiple of this (masked, zero K/V), as llama.cpp's
/// KV cache view is (`n_kv` is padded to 256). The padding changes nothing mathematically, but
/// the soft_max and V·softmax reductions then run over the same length as llama.cpp's, and the
/// SIMD summation order (hence the last bit) depends on that length. One flipped bit there can
/// flip an F16 rounding of a softmax weight and, through Q8_0 activation quantization, grow
/// into ~1 logit of drift over 40 layers.
const ATTN_KV_PAD: i64 = 256;

/// Most bytes of logits rows [`Inputs::out_pin_bytes`] sizes the pinned output buffer for, so
/// that [`Inputs::output_with`] reads runs of rows in one DMA ([`picks::spans`]; a 16-user verify
/// step's 48 rows of a 248K vocabulary are ~48 MB); rows further apart come back in more reads.
const OUT_SPAN_BYTES: usize = 64 << 20;

/// Tensors and nodes a step's graph of up to [`graph_size::GRAPH_SIZE_GROUPS`] groups may hold
/// ([`graph_size()`] sizes bigger steps' graphs).
pub(crate) const GRAPH_SIZE: usize = 16384;

/// Smallest step [`Model::share_bf16`] shares a BF16 cast in: prompt chunks only, so decode and
/// verify graphs (up to 16 sequences of 1 + 3 drafted tokens) stay as they were.
const SHARE_BF16_MIN_N: i64 = 128;

#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    /// Decoder layers run in the main pass (the GGUF's `block_count` minus MTP layers).
    pub n_layer: usize,
    pub n_embd: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim: i64,
    pub n_rot: i32,
    pub rope_sections: [i32; 4],
    pub rope_freq_base: f32,
    pub n_ctx_train: i32,
    pub rms_eps: f32,
    /// `qwen35moe` (routed experts + shared expert) rather than dense `qwen35`.
    pub moe: bool,
    /// 0 for the dense model.
    pub n_expert: i64,
    /// 0 for the dense model.
    pub n_expert_used: i64,
    pub full_attention_interval: usize,
    pub ssm_d_conv: i64,
    /// Head size of the DeltaNet keys (= queries).
    pub ssm_d_state: i64,
    /// Number of key heads.
    pub ssm_n_group: i64,
    /// Number of value heads.
    pub ssm_dt_rank: i64,
    pub ssm_d_inner: i64,
    pub n_vocab: i64,
    /// The architecture: its own hyperparameters and graph hooks. For Mamba-2 recurrent
    /// layers the `ssm_*` fields describe the mixer: `ssm_d_state` its state size,
    /// `ssm_n_group` its B/C groups, `ssm_dt_rank` its heads. With per-layer head sizes
    /// `head_dim` and `n_rot` are the global layers'; [`Self::kv_dims`] gives every layer's.
    pub arch: ArchRef,
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("architecture `{0}` is not {list}", list = crate::model::ARCHITECTURES)]
    Architecture(String),
    #[error("{0} is not supported")]
    Unsupported(String),
    #[error("missing or invalid metadata `{0}`")]
    Metadata(String),
    #[error("missing tensor `{0}`")]
    Tensor(String),
    #[error("FP8 expert weight `{0}` is not supported yet; pass --hf-fp8 bf16")]
    Fp8Unsupported(String),
    #[error("{0}")]
    Layout(String),
    #[error("{needed} tokens do not fit the {max_ctx}-token context")]
    ContextFull { needed: usize, max_ctx: usize },
    #[error(
        "out of GPU memory on {device}: a {tokens}-token step needs a {need_mib} MiB compute \
         buffer and {free_mib} MiB are free with the other step graphs dropped; lower \
         --max-batch-tokens, or leave more memory free with a smaller --expert-cache-gib"
    )]
    StepOutOfMemory {
        device: String,
        tokens: usize,
        need_mib: usize,
        free_mib: usize,
    },
    /// The link between the nodes of a model split over machines ([`crate::node`]).
    #[error("{0}")]
    Node(String),
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error(transparent)]
    Ggml(#[from] GgmlError),
}

impl Hparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g.architecture().unwrap_or_default();
        crate::model::parse_hparams(g, &arch)
    }

    /// Whether layer `il` is a recurrent layer (gated DeltaNet, or Mamba-2).
    pub fn is_recurrent(&self, il: usize) -> bool {
        self.arch.is_recurrent(self, il)
    }

    /// Whether layer `il` is an attention layer (has a KV cache).
    pub fn is_attention(&self, il: usize) -> bool {
        self.arch.is_attention(self, il)
    }

    /// Whether any layer has a recurrent state (without, a sequence is its KV cache).
    pub fn has_recurrent(&self) -> bool {
        (0..self.n_layer).any(|il| self.is_recurrent(il))
    }

    /// Whether a sequence has state in its slot beyond its KV cache: recurrent layers or a
    /// per-token conv ([`Arch::token_conv`]).
    pub fn has_slot_state(&self) -> bool {
        self.has_recurrent() || self.arch.token_conv(self).is_some()
    }

    /// `(head size, kv heads)` of attention layer `il`'s KV cache: the model's own, unless the
    /// architecture's layers differ (sliding-window and global layers).
    pub fn kv_dims(&self, il: usize) -> (i64, i64) {
        self.arch.kv_dims(self, il)
    }

    /// The layer whose KV cache attention layer `il` reads: itself, but for shared-KV layers.
    pub fn kv_source(&self, il: usize) -> usize {
        self.arch.kv_source(self, il)
    }

    /// Rotated key dimensions per head of attention layer `il`'s compact cache, 0 for a plain
    /// one ([`Arch::compact_kv`]).
    pub fn compact_kv(&self, il: usize) -> i64 {
        self.arch.compact_kv(self, il)
    }

    /// Whether attention layer `il`'s cache has a V of its own ([`Arch::kv_has_v`]).
    pub fn kv_has_v(&self, il: usize) -> bool {
        self.arch.kv_has_v(self, il)
    }

    /// Bytes per cell of attention layer `il`'s own cache, K and V in `types`: a compact
    /// cache's granules ([`Arch::compact_kv`]) in the V type, K only without a V
    /// ([`Arch::kv_has_v`]).
    pub fn kv_cell_bytes(&self, il: usize, types: KvTypes) -> usize {
        let (d, n_kv) = self.kv_dims(il);
        match self.compact_kv(il) {
            0 if !self.kv_has_v(il) => types.k.bytes(d as usize, (d * n_kv) as usize),
            0 => types.row_bytes(d as usize, (d * n_kv) as usize),
            // Never a TurboQuant type: granules are not power-of-two heads.
            r => types.v.bytes((d + r) as usize, ((d + r) * n_kv) as usize),
        }
    }

    /// Whether attention layer `il` is a sliding-window layer ([`Arch::sliding_layer`]).
    pub fn sliding_layer(&self, il: usize) -> bool {
        self.arch.sliding_layer(self, il)
    }

    /// Whether layer `il` writes a KV cache of its own.
    pub fn owns_kv(&self, il: usize) -> bool {
        self.is_attention(il) && self.kv_source(il) == il
    }

    /// The recurrent state of one layer and slot: `[head_v, head_v, n_v]` for gated DeltaNet,
    /// `[d_state, head_dim, n_head]` for Mamba-2. Either way `ssm_d_inner` times some rows.
    pub fn ssm_state_ne(&self) -> [i64; 3] {
        match self.arch.recurrent() {
            Recurrent::Mamba2 => {
                let n_head = self.ssm_dt_rank;
                [self.ssm_d_state, self.ssm_d_inner / n_head, n_head]
            }
            Recurrent::DeltaNet | Recurrent::Kda => {
                let head_v = self.ssm_d_inner / self.ssm_dt_rank;
                [head_v, head_v, self.ssm_dt_rank]
            }
        }
    }
}

/// Last-token logits plus named intermediates (see [`Model::prompt_trace`]).
pub type Trace = (Vec<f32>, Vec<TracedTensor>);

/// One intermediate tensor captured by [`Model::prompt_trace`], named as llama.cpp's eval
/// callback names it (`Qcur-3`, `ffn_moe_topk-3`, `l_out-39`, ...).
#[derive(Debug, Clone)]
pub struct TracedTensor {
    pub name: String,
    /// ggml order, all four dims.
    pub ne: [i64; 4],
    /// Row-major in ggml order (dim 0 fastest). I32 tensors (expert ids) are converted exactly.
    pub data: Vec<f32>,
}

/// Collects named intermediates while a graph is built; does nothing unless enabled.
pub(crate) struct Tap<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) on: bool,
    pub(crate) taps: std::cell::RefCell<Vec<(String, Tensor<'a>)>>,
}

impl<'a> Tap<'a> {
    pub(crate) fn tap(&self, name: &str, il: usize, t: Tensor<'a>) {
        if self.on {
            let t = if t.is_contiguous() {
                t
            } else {
                self.ctx.cont(t)
            };
            self.taps
                .borrow_mut()
                .push((format!("{name}-{il}"), t.as_output()));
        }
    }
}

pub struct Model {
    /// Tiered routed experts (VRAM cache over host memory), when set up. First, so it is
    /// dropped before the weights its ranges map.
    experts: Option<crate::residency::experts::ExpertResidency>,
    /// Routed experts read from the checkpoint as steps route to them, when set up
    /// ([`crate::residency::ssd_experts`]; GLM-5.3-Flash NVFP4).
    ssd: Option<crate::residency::ssd_experts::SsdExperts>,
    /// The bounded host expert tier, when set up ([`crate::residency::host_tier`]: a discrete
    /// GPU on a machine with less RAM than the experts take). After `experts`, whose ranges map
    /// its memory.
    host_tier: Option<std::sync::Arc<crate::residency::host_tier::HostTier>>,
    /// Weight pairs read as one matrix by small steps ([`joined`]), made by the first graph
    /// that asks. Before the weights, whose memory they share.
    joined: std::cell::OnceCell<Option<joined::Joined>>,
    /// `--dense-fp8`: whether the graph being built reads the dense projections' FP8 copies
    /// ([`dense_twins`]).
    dense_twins: dense_twins::DenseTwins,
    /// `--dense-fp8-prompt`: the copies' runs read as one matrix by prompt steps
    /// ([`dense_twins::Runs`]), made by the first graph that asks. Before the weights, whose
    /// memory they share.
    dense_runs: std::cell::OnceCell<Option<dense_twins::Runs>>,
    /// BF16 copies of the MoE routers whose values are exact in BF16 ([`router_bf16`]), read by
    /// small steps' router ops; made at load ([`Self::prepare_router_bf16`]) or by the first
    /// graph that asks. Each copy is checked against the router it was made from on use.
    router_bf16: std::cell::OnceCell<Option<router_bf16::RouterBf16>>,
    /// Host memory of the weights pinned for GPUs that cannot read pageable memory
    /// ([`Self::keep_host_pins`]). Before the weights, so it is released while they are mapped.
    host_pins: Option<Box<dyn std::any::Any + Send + Sync>>,
    pub hp: Hparams,
    pub(crate) weights: Weights,
    /// An MTP head loaded from a GGUF of its own ([`Self::load_mtp`]).
    mtp: Option<Weights>,
    attention: Attention,
    /// Decode steps page over a quantized cache ([`Self::set_quant_decode`]).
    quant_decode: bool,
    /// How routed experts run over a batch.
    moe_kernel: MoeKernel,
    /// How the fused expert op keeps per-pair outputs (see [`moe_ffn::PairOut`]).
    moe_pair_out: moe_ffn::PairOut,
    /// MTP drafts over the first this many tokens of the vocabulary only (0: all).
    draft_vocab: usize,
    /// The MTP head attends to the last this many positions only (0: all).
    mtp_window: usize,
    /// Per-tensor scales and precision hints of the weight matmuls (NVFP4 checkpoints).
    pub(crate) linear: Linear,
    /// BF16 copies of NVFP4 weights ([`Self::widen_nvfp4`]), read instead of them.
    widened: Option<Context>,
    /// Requantized copies of the MTP head's matrices ([`Self::requant_mtp`]), read instead of
    /// them.
    requant: Option<Context>,
    /// The 4-bit copy of the output head the MTP head drafts with
    /// ([`Self::quantize_draft_head`]).
    draft_head: Option<Context>,
    /// The token ids the MTP head drafts over when they are not the vocabulary's first
    /// [`Self::draft_vocab`] ([`Self::set_draft_ids`]): ascending.
    draft_ids: Option<Vec<u32>>,
    /// Where the per-layer n-gram table's rows come from when it is read through a store
    /// ([`crate::residency::lookup_table`]: RAM, page cache or direct SSD reads); `None`: from
    /// the weights' own host memory.
    /// Shared with the rows connection that reads them for other ranks (`tp_net::rows`).
    pub(crate) ngram: Option<std::sync::Arc<crate::residency::lookup_table::LookupTable>>,
    /// Whether a step's fill leaves the n-gram rows it reads through `ngram` to its compute,
    /// and the rows the last one left, their reads issued (qwen4exp's `set_ple_late`).
    pub(crate) ple_late: std::sync::Mutex<(bool, Option<crate::model::qwen4::LateRows>)>,
    /// The n-gram rows of a pipelined prompt's next micro-chunk, gathered while the stages
    /// compute (qwen4exp's `gather_ple_ahead`).
    pub(crate) ple_ahead: std::sync::Mutex<crate::model::qwen4::PleAhead>,
    /// Gather attention reads the cache cell by cell instead of block by block (see
    /// [`Self::set_cell_gather`]).
    cell_gather: bool,
    /// The KV pools' host-tier staging slots in blocks (0: none), which sizes prefill groups'
    /// paged-attention scratch (see [`Self::set_kv_stage_blocks`]).
    kv_stage_blocks: usize,
    /// Sequence-slot attention's staging (#1153, see [`Self::set_slot_stage`]):
    /// `(rows, from, upto)`, rows 0 for off.
    slot_stage: (usize, usize, usize),
    /// The communicator of tensor parallelism over machines ([`crate::tp_net`]): this rank's
    /// layers hold its share of the heads and FFN rows, and their partial outputs are summed
    /// over the ranks (see [`Self::set_tp_comm`]).
    tp_comm: Option<i32>,
    /// Tensor parallelism over the two GPUs of an NVLink pair in one process (`--tp-per-gpu`):
    /// the pair's all-reduce and this model's rank in it (see [`Self::set_tp_pair`]).
    tp_pair: Option<(std::sync::Arc<pair::sum::PairSum>, usize)>,
    /// Expert parallelism of the routed experts under tensor parallelism (`--tp-moe-ep`,
    /// [`tp_ep`]): this rank's experts and their lookup tables.
    tp_ep: Option<tp_ep::TpEp>,
    /// GLM's parallel decode (`--glm-parallel-decode`): who does what and the GPUs' exchange.
    pub(crate) glm_par: Option<crate::model::glm5next::par::GlmPar>,
    /// Pair parallelism of the routed experts (`--pair-tp`, [`pair`]).
    pair: Option<pair::PairTp>,
}

/// How the routed experts of a batch run (`--moe-kernel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum MoeKernel {
    /// The fused op on CUDA for batches of at least [`MOE_FFN_MIN_TOKENS`] tokens, where it
    /// supports the expert weights and they are in VRAM (staged, for the expert cache's
    /// uncached ones); ggml's `mul_mat_id` path elsewhere.
    #[default]
    Auto,
    /// Always ggml's `mul_mat_id` path (on the CPU bit-identical to llama.cpp).
    Graph,
    /// The fused op wherever it supports the weights, read in place if not staged; on the CPU
    /// a slow reference, for tests.
    Fused,
}

/// Smallest batch the fused expert op takes in [`MoeKernel::Auto`]: below it, ggml's
/// `mul_mat_id` (its MMQ / MMVQ kernels for small batches) is as fast.
pub const MOE_FFN_MIN_TOKENS: i64 = 64;

/// With the bounded host expert tier ([`crate::residency::host_tier`]), steps of at least
/// this many tokens run the fused op in place (no staged copies there): the prompt chunks
/// that staging takes elsewhere. Smaller steps keep the graph they have without the tier.
pub const HOST_TIER_FUSED_TOKENS: i64 = 256;

/// Where a weight lives when the model runs on a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// The backend's own memory.
    Device,
    /// Host memory, mapped from the file. The per-layer embedding table always: only the host
    /// reads it (a few hundred random rows per step), and mapped it costs page cache rather than
    /// 27 GiB that could not be reclaimed. DeepSeek-V4.1-Flash's Engram tables (hashed rows the
    /// host gathers). Routed experts when asked to, for GPUs that read host
    /// memory in place (unified memory: GB10, GH200), so the file's pages are the only copy.
    Host,
}

impl Model {
    /// Placement of tensor `name` on a GPU; `host_experts` keeps the routed experts mapped.
    pub fn placement(name: &str, host_experts: bool) -> Placement {
        // DeepSeek-V4.1-Flash's Engram tables and hash parameters too: the host hashes and
        // gathers their rows.
        let engram = name.starts_with("engram_")
            || name.ends_with(".engram_embd.weight")
            || name.ends_with(".engram_embd.scale");
        if name == "per_layer_token_embd.weight"
            || engram
            || (host_experts && name.contains("_exps."))
        {
            Placement::Host
        } else {
            Placement::Device
        }
    }
}

/// How attention reads the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Attention {
    /// Paged on CUDA when the kernels support the model's head shape, gather elsewhere.
    #[default]
    Auto,
    /// Gather each sequence's blocks into a contiguous span, then mul_mat / soft_max /
    /// mul_mat. On the CPU this is bit-identical to llama.cpp without flash attention.
    Gather,
    /// Read the blocks in place ([`paged`]). On the CPU a slow reference, for tests.
    Paged,
}

/// Which logits a sequence of a batch step returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Logits {
    /// None (a prefill chunk that does not end the prompt).
    None,
    /// The last token's.
    Last,
    /// Only the argmax of the last token's (greedy sampling), computed on the device: no
    /// vocabulary-sized row to copy back and scan.
    Greedy,
    /// Every token's.
    All,
    /// The first `n` tokens' (a speculative verify step: the real tokens before the padding).
    First(usize),
    /// Only the argmaxes of the first `n` tokens' (a greedy verify step).
    FirstGreedy(usize),
    /// Only the greedy pick of the last token's with the stop tokens masked (a greedy sequence
    /// below `min_tokens`, [`picks`]): the argmax, or the host's pick where it may differ.
    Pick,
    /// Only the greedy picks of the first `n` tokens' (a greedy verify step below `min_tokens`,
    /// [`picks`]), the first `m` with the stop tokens masked.
    FirstPick(usize, usize),
    /// The last `n` tokens' (prompt log probabilities: the chunk's rows of the scored tail).
    Tail(usize),
}

impl Logits {
    fn rows(self, n_tok: usize) -> usize {
        match self {
            Logits::None => 0,
            Logits::Last | Logits::Greedy | Logits::Pick => 1,
            Logits::All => n_tok,
            Logits::First(n)
            | Logits::FirstGreedy(n)
            | Logits::FirstPick(n, _)
            | Logits::Tail(n) => n.min(n_tok),
        }
    }

    /// Whether the rows come back whole (for the engine to sample from), not as argmaxes or
    /// picks.
    fn sampled(self) -> bool {
        matches!(
            self,
            Logits::Last | Logits::All | Logits::First(_) | Logits::Tail(_)
        )
    }

    /// Whether the rows are the first tokens' rather than the last ones'.
    fn leading(self) -> bool {
        matches!(
            self,
            Logits::First(_) | Logits::FirstGreedy(_) | Logits::FirstPick(..)
        )
    }

    /// Whether only the last token's row is asked for (or none).
    fn last_only(self) -> bool {
        matches!(
            self,
            Logits::None | Logits::Last | Logits::Greedy | Logits::Pick
        )
    }
}

/// One sequence's part of a batch step.
#[derive(Debug, Clone)]
pub struct SeqInput<'b> {
    pub tokens: &'b [u32],
    /// Position of `tokens[0]` (tokens already in the cache).
    pub n_past: usize,
    /// The sequence's KV blocks in order; they must cover positions `0..n_past + tokens.len()`.
    pub blocks: &'b [u32],
    /// The sequence's ring of the sliding-window layers' caches ([`KvRing`]), when the pool
    /// has rings; ignored otherwise.
    pub ring: usize,
    pub logits: Logits,
    /// The sequence's images ([`Media`]): their tokens' input rows and the positions of every
    /// token. `None`: text only, positions `[p, p, p, 0]`.
    pub media: Option<&'b Media>,
}

/// Sequences of a batch step that run their DeltaNet layers together: the same number of
/// tokens each (as ggml's `ssm_conv` / `gated_delta_net` need), recurrent states in consecutive
/// slots `slot..slot + seqs.len()`. A decode step is one group of one-token sequences; a prefill
/// chunk is a group of one sequence.
#[derive(Debug, Clone)]
pub struct Group<'b> {
    pub slot: usize,
    pub seqs: Vec<SeqInput<'b>>,
    /// A speculative verify step: the recurrent states in the group's slots stay as they are
    /// and the step's replay inputs are stored instead, for [`Executor::commit`] to advance
    /// each state by the tokens it keeps (see `spec.rs`). Needs [`Executor::enable_spec`].
    pub verify: bool,
}

/// What a batch step's graph depends on besides input data: equal shapes, same graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GroupShape {
    pub(crate) slot: usize,
    pub(crate) n_seqs: usize,
    pub(crate) n_tok: usize,
    /// Gather attention: the span (keys per sequence), padded to ATTN_KV_PAD. 0 for paged
    /// attention, whose graph does not depend on it.
    pub(crate) n_kv: usize,
    /// Paged attention: block-table entries per sequence. 0 for gather attention.
    pub(crate) table: usize,
    /// Paged attention over a pool with rings: blocks per ring ([`KvRing`]), 0 without.
    pub(crate) ring: usize,
    /// Logits rows per sequence.
    logits: Vec<usize>,
    /// No sequence reads an output row other than its last token's (logits none, the last
    /// token's or its argmax): what [`paged::attention_last`] computes is enough.
    pub(crate) last_only: bool,
    pub(crate) verify: bool,
    /// Sparse attention: key pools listed (padded), pools to (re)compute this step (padded);
    /// 0 without (see [`Arch::group_pools`]).
    pub(crate) n_pool: usize,
    pub(crate) n_new: usize,
    /// Sparse attention: every token sees at most the indexer's budget of pools, so it attends
    /// to all of them and the step needs no scores (see [`Arch::group_picks_all`]).
    pub(crate) pick_all: bool,
    /// Sparse attention: the architecture's depth class of the group ([`Arch::group_depth`]),
    /// coarse so that a long prompt's chunks keep sharing graphs; 0 without.
    pub(crate) depth: usize,
    /// Gather attention over a pool of sequence slots ([`KvPool::slot_span`]): each
    /// sequence's slot, whose span attention reads in place. Empty otherwise.
    pub(crate) kv_slots: Vec<u32>,
    /// A step of GLM's parallel decode ([`crate::model::glm5next::par`]): every stage's graph
    /// runs every layer, its own share of the work. Kept apart from the pipeline's graphs.
    pub(crate) par: bool,
    /// A decode or verify step under pair parallelism (`--pair-tp`, [`pair`]): the stage's
    /// paired MoE layers share their experts with the other GPU of its NVLink pair. Kept apart
    /// from the other steps' graphs.
    pub(crate) pair: bool,
    /// A greedy step whose head is split over the two ranks of tensor parallelism
    /// ([`head_split`]): the share of the vocabulary this graph's head covers (1: rank 0's, 2:
    /// rank 1's), its argmax output the share's candidates. 0: the whole head.
    pub(crate) head_half: u8,
    /// Image tokens of the group's sequences ([`Media`]), whose input rows replace their token
    /// embeddings.
    pub(crate) img: usize,
    /// Image tokens see their whole image on the sliding-window layers
    /// ([`Arch::image_tokens_bidirectional`], [`Media::span_end`]): the paged attention's
    /// per-sequence `n_past` input also holds each token's last key there (see
    /// [`AttnInputs::Paged`]).
    pub(crate) spans: bool,
    /// A prompt group's recurrent states saved inside the step ([`capture`]), ascending.
    pub(crate) captures: Vec<capture::Capture>,
}

impl GroupShape {
    /// `table`: the block-table width for paged attention, `None` for gather attention.
    /// `arch`: the architecture whose sparse-attention pools the group needs, if any.
    fn of(g: &Group<'_>, table: Option<usize>, arch: Option<&dyn Arch>) -> Self {
        let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
        assert!(n_tok > 0, "empty group");
        assert!(
            g.seqs.iter().all(|s| s.tokens.len() == n_tok),
            "sequences of a group need the same number of tokens"
        );
        let end = g.seqs.iter().map(|s| s.n_past + n_tok).max().unwrap_or(0);
        if let Some(width) = table {
            assert!(
                end.div_ceil(KV_BLOCK) <= width,
                "{end} positions do not fit a {width}-block table"
            );
        }
        let (n_pool, n_new) = arch.map_or((0, 0), |a| a.group_pools(g));
        let img = (g.seqs.iter())
            .map(|s| {
                s.media
                    .map_or(0, |m| m.image_tokens(s.n_past..s.n_past + n_tok))
            })
            .sum();
        Self {
            slot: g.slot,
            n_seqs: g.seqs.len(),
            n_tok,
            n_kv: match table {
                Some(_) => 0,
                None => end.div_ceil(ATTN_KV_PAD as usize) * ATTN_KV_PAD as usize,
            },
            table: table.unwrap_or(0),
            ring: 0,
            logits: g.seqs.iter().map(|s| s.logits.rows(n_tok)).collect(),
            last_only: g.seqs.iter().all(|s| s.logits.last_only()),
            verify: g.verify,
            n_pool,
            n_new,
            pick_all: arch.is_some_and(|a| a.group_picks_all(g)),
            depth: arch.map_or(0, |a| a.group_depth(g)),
            kv_slots: Vec::new(),
            par: false,
            pair: false,
            head_half: 0,
            img,
            spans: img > 0 && n_tok > 1 && arch.is_some_and(|a| a.image_tokens_bidirectional()),
            captures: Vec::new(),
        }
    }

    pub(crate) fn tokens(&self) -> usize {
        self.n_seqs * self.n_tok
    }

    /// A short description of a step's shape for `--stage-graph-stats`' build log: per group
    /// its first slot, sequences x tokens, KV span or table, listed and new pools, logits rows
    /// and flags.
    pub(crate) fn brief(shape: &[GroupShape]) -> String {
        shape
            .iter()
            .map(|g| {
                format!(
                    "s{}:{}x{} kv{} tb{} p{}/{} l{}{}{}{}{}",
                    g.slot,
                    g.n_seqs,
                    g.n_tok,
                    g.n_kv,
                    g.table,
                    g.n_pool,
                    g.n_new,
                    g.out_rows(),
                    if g.verify { " v" } else { "" },
                    if g.pick_all { " all" } else { "" },
                    if g.depth > 0 {
                        format!(" d{}", g.depth)
                    } else {
                        String::new()
                    },
                    if g.kv_slots.is_empty() {
                        String::new()
                    } else {
                        format!(" ks{:?}", g.kv_slots)
                    },
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    pub(crate) fn out_rows(&self) -> usize {
        self.logits.iter().sum()
    }
}

/// The shape of a whole batch step (its groups'), for graph reuse. `table`: the block-table
/// width for paged attention, `None` for gather attention; `arch`: the architecture whose
/// sparse-attention pools the step needs, `None` for none (an MTP pass).
pub fn batch_shape(
    groups: &[Group<'_>],
    table: Option<usize>,
    arch: Option<&dyn Arch>,
) -> Vec<GroupShape> {
    groups
        .iter()
        .map(|g| GroupShape::of(g, table, arch))
        .collect()
}

/// `shape`, of `groups`, reading `kv`: its groups take ring tables (paged) or ring block lists
/// (gather) too when `kv` has rings, and their sequences' slots when `kv` is in slots (the
/// slot of a sequence's first block).
pub(crate) fn with_kv(
    mut shape: Vec<GroupShape>,
    groups: &[Group<'_>],
    kv: &KvPool,
) -> Vec<GroupShape> {
    if let Some(r) = kv.ring() {
        for g in shape.iter_mut() {
            g.ring = r.blocks;
        }
    }
    let per = kv.slot_blocks() as u32;
    if per > 0 && shape.iter().all(|g| g.table == 0) {
        for (sh, g) in shape.iter_mut().zip(groups) {
            sh.kv_slots = g.seqs.iter().map(|s| s.blocks[0] / per).collect();
        }
    }
    shape
}

/// A group's attention inputs.
#[derive(Clone, Copy)]
pub(crate) enum AttnInputs<'a> {
    /// Mask `[n_kv, n_tok, 1, n_seqs]` and the blocks to gather, `[n_kv / KV_BLOCK × n_seqs]`.
    /// With sliding-window layers (Gemma 4) the mask is `[n_kv, n_tok, 1, 2 × n_seqs]`: the
    /// causal masks, then the sliding-window ones (see [`gather_mask`]).
    ///
    /// With rings ([`KvRing`]), `ring` lists, for the sliding-window layers, the ring entries
    /// that hold the positions they read, and `swa` is their mask `[n_swa, n_tok, 1, n_seqs]`
    /// (`mask` then has the causal half only). With `blocks` per block, the same positions as
    /// `blocks` (one entry per block, `n_swa` = `n_kv`): a position in the window is there,
    /// any other one is masked by the window. With `blocks` per cell, only the last `n_swa`
    /// positions of each sequence's span ([`swa_span`]: the window before its tokens), one
    /// entry per cell: a sliding layer gathers its window, not the whole context.
    Gather {
        mask: Tensor<'a>,
        blocks: Tensor<'a>,
        ring: Option<Tensor<'a>>,
        swa: Option<Tensor<'a>>,
    },
    /// Block tables `[table, n_seqs]`, each sequence's first position `[n_seqs]`, the decode
    /// kernel's scratch (never filled), and with rings the ring tables `[ring, n_seqs]` of the
    /// sliding-window layers ([`KvRing`]). With [`GroupShape::spans`], `n_past` is
    /// `[n_seqs + n_tok × n_seqs]`: after the first positions, each token's last key on the
    /// sliding-window layers ([`paged::attention_spans`]; the kernels read the first part only).
    Paged {
        table: Tensor<'a>,
        n_past: Tensor<'a>,
        scratch: Tensor<'a>,
        ring: Option<Tensor<'a>>,
    },
}

impl<'a> AttnInputs<'a> {
    pub(crate) fn list(self) -> Vec<Tensor<'a>> {
        match self {
            AttnInputs::Gather {
                mask,
                blocks,
                ring,
                swa,
            } => [mask, blocks].into_iter().chain(ring).chain(swa).collect(),
            AttnInputs::Paged {
                table,
                n_past,
                scratch,
                ring,
            } => [table, n_past, scratch].into_iter().chain(ring).collect(),
        }
    }
}

/// A batch step's input tensors, filled after allocation and before compute.
pub struct Inputs<'a> {
    pub(crate) tokens: Tensor<'a>,
    pub(crate) pos: Tensor<'a>,
    /// KV cell of every token (I32 `[n]`).
    pub(crate) cells: Tensor<'a>,
    /// Rows to compute logits for, when not all (I32).
    pub(crate) out_rows: Option<Tensor<'a>>,
    /// With rings: every token's cell in its sequence's ring (I32 `[n]`, [`KvRing::cell`]).
    pub(crate) ring_cells: Option<Tensor<'a>>,
    /// Per group.
    pub(crate) attn: Vec<AttnInputs<'a>>,
    pub(crate) logits: Option<Tensor<'a>>,
    /// Argmax of every logits row (I32).
    pub(crate) argmax: Option<Tensor<'a>>,
    /// Outputs of the captured layers ([`Executor::capture_hidden`]), `[n_embd, n]` each.
    pub(crate) hidden: Vec<Tensor<'a>>,
    /// Every token's per-layer embedding rows, gathered on the host (F32 `[width, n]`, see
    /// [`Arch::token_rows`]).
    pub(crate) ple: Option<Tensor<'a>>,
    /// Per group, the architecture's inputs ([`Arch::group_inputs`]); empty without.
    pub(crate) group: Vec<Vec<Tensor<'a>>>,
    /// `0, 1, ..` (I32, as many as the largest group's sequences), the slot ids of the
    /// selective scan (each group reads its slots through a view of them; [`Arch::slot_ids`]).
    pub(crate) seq_ids: Option<Tensor<'a>>,
    /// A pipeline stage after the first: the residual stream coming in, F32 `[width, n]`
    /// (`n_embd`, times the hyper-connection streams).
    res_in: Option<Tensor<'a>>,
    /// A stage before the last: the residual stream going out, `[width, n]`.
    res_out: Option<Tensor<'a>>,
    /// The first stage of a step with image tokens ([`GroupShape::img`]): their input rows
    /// (F32 `[n_embd, n_img]`) and the step rows they replace (I32 `[n_img]`); an MTP head's
    /// pass takes them in place of its token embeddings too.
    pub(crate) img: Option<(Tensor<'a>, Tensor<'a>)>,
    /// The sliding window of the gather masks' second half, 0 for none (see [`AttnInputs`]).
    swa: usize,
    /// The gather masks hide each query's own position too: it sees the keys before it only
    /// (an MTP head that reads the target's cache, where that position is not written yet;
    /// see [`Arch::mtp_sees_own_position`]).
    pub(crate) exclusive: bool,
}

/// What a graph of a pipeline stage holds besides the always-present inputs, for
/// [`Inputs::from_list`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InputParts {
    /// Slot ids of the selective scan.
    pub seq_ids: bool,
    pub n_hidden: usize,
    pub ple: bool,
    /// Inputs per group.
    pub group: usize,
    /// The stage computes logits (the last stage).
    pub head: bool,
    pub res_in: bool,
    pub res_out: bool,
    /// The sliding window, 0 for none.
    pub swa: usize,
}

/// What a batch step returns, per logits row (in the order of groups, sequences, tokens).
#[derive(Debug, Clone, Default)]
pub struct StepOutput {
    /// Argmax of every row.
    pub argmax: Vec<u32>,
    /// The full row (`n_vocab` floats), or empty for [`Logits::Greedy`] rows.
    pub rows: Vec<Vec<f32>>,
    /// Per captured layer ([`Executor::capture_hidden`]): its output for every token of the
    /// step, `[tokens][n_embd]` in the order of groups, sequences, tokens.
    pub hidden: Vec<Vec<f32>>,
    /// The same rows left on the device instead ([`Executor::set_hidden_on_device`], #1181):
    /// per captured layer, its `[n_embd, tokens]` output in the step graph's buffer, valid
    /// until the executor runs anything again. `hidden` then holds empty vectors. Empty when
    /// the rows were read back.
    pub hidden_dev: Vec<crate::ggml::RowsAt>,
}

impl StepOutput {
    /// Rows concatenated (`[rows][n_vocab]`), for the single-sequence API.
    fn flat(self) -> Vec<f32> {
        self.rows.concat()
    }
}

impl<'a> Inputs<'a> {
    /// All tensors, in a fixed order (see [`Self::from_list`]).
    fn list(&self) -> Vec<Tensor<'a>> {
        let mut v = vec![self.tokens, self.pos, self.cells];
        v.extend(self.out_rows);
        v.extend(self.ring_cells);
        v.extend(self.attn.iter().flat_map(|a| a.list()));
        v.extend(self.logits);
        v.extend(self.argmax);
        v.extend(&self.hidden);
        v.extend(self.ple);
        for g in &self.group {
            v.extend(g);
        }
        v.extend(self.seq_ids);
        v.extend(self.res_in);
        v.extend(self.res_out);
        if let Some((rows, idx)) = self.img {
            v.extend([rows, idx]);
        }
        v
    }

    /// Every input to fill, so a graph keeps them all (and the allocator gives them memory)
    /// even where a stage does not read some.
    pub(crate) fn expand_into(&self, graph: &mut Graph<'a>) {
        for t in self.to_fill() {
            graph.expand(t);
        }
    }

    /// [`Self::expand_into`] for a graph that may read none of some inputs (an MTP take-in
    /// piece's): those are kept as a dependency node's sources ([`Graph::expand_unread`]), so
    /// the allocator sees them grow (#527).
    pub(crate) fn expand_unread_into(&self, graph: &mut Graph<'a>) {
        graph.expand_unread(&self.to_fill());
    }

    fn to_fill(&self) -> Vec<Tensor<'a>> {
        let mut all = vec![self.tokens, self.pos, self.cells];
        all.extend(self.out_rows);
        all.extend(self.ring_cells);
        all.extend(self.attn.iter().flat_map(|a| a.list()));
        all.extend(self.ple);
        for g in &self.group {
            all.extend(g);
        }
        all.extend(self.seq_ids);
        all.extend(self.res_in);
        if let Some((rows, idx)) = self.img {
            all.extend([rows, idx]);
        }
        all
    }

    /// The inputs of a graph built for `shape` (`n_hidden` captured layers; `ple`: the model
    /// has per-layer embedding rows; `group`: inputs per group; `seq_ids`: Mamba-2 slot ids;
    /// `swa`: the sliding window), from [`Self::list`]'s order.
    #[allow(clippy::too_many_arguments)]
    fn from_list(
        shape: &[GroupShape],
        n_hidden: usize,
        ple: bool,
        group: usize,
        seq_ids: bool,
        swa: usize,
        t: impl Fn(usize) -> Tensor<'a>,
    ) -> Self {
        let parts = InputParts {
            n_hidden,
            ple,
            group,
            seq_ids,
            head: true,
            res_in: false,
            res_out: false,
            swa,
        };
        Self::from_parts(shape, parts, t)
    }

    /// [`Self::from_list`] for a graph of any stage.
    fn from_parts(
        shape: &[GroupShape],
        parts: InputParts,
        t: impl Fn(usize) -> Tensor<'a>,
    ) -> Self {
        // A parallel step's graph on every GPU runs all the layers (`Model::glm_par_stage`):
        // no residual in or out; the last stage's has the head and the captured head input.
        let mut parts = parts;
        if shape.first().is_some_and(|g| g.par) {
            parts.res_in = false;
            parts.res_out = false;
            if !parts.head {
                parts.n_hidden = 0;
            }
        }
        let InputParts {
            n_hidden,
            ple,
            group,
            seq_ids,
            head,
            ..
        } = parts;
        let n: usize = shape.iter().map(GroupShape::tokens).sum();
        let n_out: usize = shape.iter().map(GroupShape::out_rows).sum();
        let mut i = 3;
        let mut next = || {
            i += 1;
            t(i - 1)
        };
        let out_rows = (n_out > 0 && n_out < n).then(&mut next);
        let ring_cells = shape.iter().any(|g| g.ring > 0).then(&mut next);
        let attn = shape
            .iter()
            .map(|g| {
                if g.table > 0 {
                    AttnInputs::Paged {
                        table: next(),
                        n_past: next(),
                        scratch: next(),
                        ring: (g.ring > 0).then(&mut next),
                    }
                } else {
                    AttnInputs::Gather {
                        mask: next(),
                        blocks: next(),
                        ring: (g.ring > 0).then(&mut next),
                        swa: (g.ring > 0).then(&mut next),
                    }
                }
            })
            .collect();
        let logits = (head && n_out > 0).then(&mut next);
        let argmax = (head && n_out > 0).then(&mut next);
        let hidden = (0..n_hidden).map(|_| next()).collect();
        let ple = ple.then(&mut next);
        let group = if group > 0 {
            shape
                .iter()
                .map(|_| (0..group).map(|_| next()).collect())
                .collect()
        } else {
            Vec::new()
        };
        let seq_ids = seq_ids.then(&mut next);
        let res_in = parts.res_in.then(&mut next);
        let res_out = parts.res_out.then(&mut next);
        // As [`Model::stage_inputs`] makes them: the first stage's, when images are in the step.
        let img = (!parts.res_in && shape.iter().any(|g| g.img > 0)).then(|| (next(), next()));
        Self {
            res_in,
            res_out,
            img,
            swa: parts.swa,
            exclusive: false,
            tokens: t(0),
            pos: t(1),
            cells: t(2),
            out_rows,
            ring_cells,
            attn,
            logits,
            argmax,
            hidden,
            ple,
            group,
            seq_ids,
        }
    }

    /// Reads the step's results back: every row's argmax, and the rows that want logits.
    fn output(&self, groups: &[Group<'_>], n_vocab: usize) -> StepOutput {
        self.output_with(groups, n_vocab, None, Picks::default(), |t| t.to_f32())
    }

    /// The bytes of the step's argmaxes (0 without them): what [`Self::output_with`] reads
    /// them through needs this much room.
    fn argmax_bytes(&self) -> usize {
        self.argmax.map_or(0, |t| t.nbytes())
    }

    /// The bytes [`Self::output_with`] reads the argmaxes and then the logits rows of `groups`
    /// through: the biggest of [`Self::argmax_bytes`], one row of `n_vocab` F32s and the span
    /// from the first to the last row that comes back whole ([`Logits::sampled`]), when that is
    /// at most [`OUT_SPAN_BYTES`] (0 without logits).
    fn out_pin_bytes(&self, groups: &[Group<'_>], n_vocab: usize) -> usize {
        let Some(_) = self.logits else {
            return self.argmax_bytes();
        };
        let row = n_vocab * 4;
        let (mut first, mut end, mut i) = (None, 0, 0);
        for s in groups.iter().flat_map(|g| &g.seqs) {
            let n = s.logits.rows(s.tokens.len());
            if n > 0 && s.logits.sampled() {
                first.get_or_insert(i);
                end = i + n;
            }
            i += n;
        }
        let span = first.map_or(0, |f| (end - f) * row);
        let span = if span <= OUT_SPAN_BYTES { span } else { 0 };
        self.argmax_bytes().max(row).max(span)
    }

    /// [`Self::output`], reading the captured rows with `read`, and the argmaxes and logits rows
    /// through host tensor `ids` (pinned memory, [`Tensor::to_i32_via`],
    /// [`Tensor::with_f32_range_via`]) when it has room for them ([`Self::out_pin_bytes`]).
    /// Of a greedy pick row ([`Logits::Pick`], [`Logits::FirstPick`]) only what `picks` needs comes
    /// back ([`picks::Need`]): the pick then stands in its argmax's place and its row stays empty.
    /// Rows next to each other come back in one read when they fit ([`picks::spans`]: one DMA,
    /// not one per row).
    fn output_with(
        &self,
        groups: &[Group<'_>],
        n_vocab: usize,
        ids: Option<Tensor<'_>>,
        picks: Picks<'_>,
        mut read: impl FnMut(Tensor<'a>) -> Vec<f32>,
    ) -> StepOutput {
        let hidden = self.hidden.iter().map(|&t| read(t)).collect();
        let (Some(logits), Some(argmax)) = (self.logits, self.argmax) else {
            return StepOutput {
                hidden,
                ..Default::default()
            };
        };
        let argmax = match ids.filter(|v| v.nbytes() >= argmax.nbytes()) {
            Some(via) => argmax.to_i32_via(via),
            None => argmax.to_i32(),
        };
        let mut argmax: Vec<u32> = argmax.into_iter().map(|t| t as u32).collect();
        let mut needs = Vec::with_capacity(argmax.len());
        for s in groups.iter().flat_map(|g| &g.seqs) {
            for i in 0..s.logits.rows(s.tokens.len()) {
                let t = argmax.get(needs.len()).copied().unwrap_or(u32::MAX);
                needs.push(Need::of(s.logits, i, t, n_vocab, picks));
            }
        }
        let mut rows = vec![Vec::new(); needs.len()];
        let wanted: Vec<usize> = (0..needs.len())
            .filter(|&r| needs[r].len(n_vocab) > 0)
            .collect();
        // Each read brings back a run of rows' parts (one DMA through `ids`, [`picks::spans`]).
        let parts: Vec<(usize, usize)> = (wanted.iter())
            .map(|&r| (r * n_vocab, needs[r].len(n_vocab)))
            .collect();
        let cap = ids.map_or(0, |v| v.nbytes() / 4);
        // Picks that need their whole row after all.
        let mut whole = Vec::new();
        for span in picks::spans(&parts, picks::SPAN_GAP, cap) {
            let rs = &wanted[span.clone()];
            let start = parts[span.start].0;
            let (last, len) = parts[span.end - 1];
            let n = last + len - start;
            let mut take = |r: usize, values: &[f32]| {
                if !took(
                    needs[r],
                    values,
                    &mut argmax[r],
                    &mut rows[r],
                    n_vocab,
                    picks,
                ) {
                    whole.push(r);
                }
            };
            match ids.filter(|v| v.nbytes() >= n * 4) {
                // SAFETY: the closure only reads the slice; nothing writes `via` meanwhile.
                Some(via) => unsafe {
                    logits.with_f32_range_via(via, start, n, |v| {
                        for &r in rs {
                            let at = r * n_vocab - start;
                            take(r, &v[at..at + needs[r].len(n_vocab)]);
                        }
                    })
                },
                None => {
                    for &r in rs {
                        take(r, &logits.f32_range(r * n_vocab, needs[r].len(n_vocab)));
                    }
                }
            }
        }
        for r in whole {
            let Need::Pick { masked, .. } = needs[r] else {
                continue;
            };
            let need = Need::Pick {
                len: n_vocab,
                masked,
            };
            let v = match ids.filter(|v| v.nbytes() >= n_vocab * 4) {
                Some(via) => logits.f32_range_via(via, r * n_vocab, n_vocab),
                None => logits.f32_range(r * n_vocab, n_vocab),
            };
            took(need, &v, &mut argmax[r], &mut rows[r], n_vocab, picks);
        }
        StepOutput {
            argmax,
            rows,
            hidden,
            hidden_dev: Vec::new(),
        }
    }

    /// Writes the step's data into the (allocated) inputs.
    fn fill(&self, groups: &[Group<'_>], shape: &[GroupShape]) {
        self.fill_into(groups, shape, &mut SetNow);
    }

    /// [`Self::fill`] through `sink`: the same values, written as `sink` writes them.
    fn fill_into(&self, groups: &[Group<'_>], shape: &[GroupShape], sink: &mut impl InputSink) {
        let n: usize = shape.iter().map(GroupShape::tokens).sum();
        let mut ids = Vec::with_capacity(n);
        let mut positions: Vec<[i32; 4]> = Vec::with_capacity(n);
        let mut img_rows = Vec::new();
        let mut img_idx = Vec::new();
        let mut cells = Vec::with_capacity(n);
        let mut ring_cells = Vec::new();
        let mut out = Vec::new();
        for (g, sh) in groups.iter().zip(shape) {
            let ring = KvRing {
                blocks: sh.ring,
                sets: 1,
            };
            for s in &g.seqs {
                for (i, &t) in s.tokens.iter().enumerate() {
                    let p = s.n_past + i;
                    if let Some(row) = s.media.and_then(|m| m.row(p)) {
                        img_idx.push(ids.len() as i32);
                        img_rows.extend_from_slice(row);
                    }
                    ids.push(t as i32);
                    positions.push(match s.media {
                        Some(m) => m.rope(p),
                        None => [p as i32, p as i32, p as i32, 0],
                    });
                    let b = s.blocks[p / KV_BLOCK] as usize;
                    cells.push((b * KV_BLOCK + p % KV_BLOCK) as i32);
                    if sh.ring > 0 {
                        ring_cells.push(ring.cell(s.ring, p) as i32);
                    }
                }
                let k = s.logits.rows(sh.n_tok);
                let first = if s.logits.leading() {
                    ids.len() - sh.n_tok
                } else {
                    ids.len() - k
                };
                out.extend((first..first + k).map(|r| r as i32));
            }
        }
        sink.i32(self.tokens, &ids);
        // The four RoPE sections one after another: [p, p, p, 0] for text tokens, an image's
        // rows and columns for its tokens ([`Media::rope`]).
        let mut p = Vec::with_capacity(4 * n);
        for s in 0..4 {
            p.extend(positions.iter().map(|x| x[s]));
        }
        sink.i32(self.pos, &p);
        if let Some((rows, idx)) = self.img {
            sink.f32(rows, &img_rows);
            sink.i32(idx, &img_idx);
        }
        sink.i32(self.cells, &cells);
        if let Some(t) = self.ring_cells {
            sink.i32(t, &ring_cells);
        }
        if let Some(t) = self.seq_ids {
            let ids: Vec<i32> = (0..t.ne()[0] as i32).collect();
            sink.i32(t, &ids);
        }
        if let Some(t) = self.out_rows {
            sink.i32(t, &out);
        }
        for ((g, sh), attn) in groups.iter().zip(shape).zip(&self.attn) {
            let (mask, gather, ring, swa_mask) = match *attn {
                AttnInputs::Gather {
                    mask,
                    blocks,
                    ring,
                    swa,
                } => (mask, blocks, ring, swa),
                AttnInputs::Paged {
                    table,
                    n_past,
                    ring,
                    ..
                } => {
                    if let Some(rt) = ring {
                        let r = KvRing {
                            blocks: sh.ring,
                            sets: 1,
                        };
                        let t: Vec<i32> = (g.seqs.iter())
                            .flat_map(|s| (0..sh.ring).map(move |i| r.block(s.ring, i) as i32))
                            .collect();
                        sink.i32(rt, &t);
                    }
                    let mut t = Vec::with_capacity(sh.table * sh.n_seqs);
                    for s in &g.seqs {
                        let used = (s.n_past + sh.n_tok).div_ceil(KV_BLOCK);
                        t.extend(s.blocks[..used].iter().map(|&b| b as i32));
                        // Entries past the span are never read.
                        t.resize(t.len() + sh.table - used, 0);
                    }
                    sink.i32(table, &t);
                    // Exclusive: the kernels' causal limit one position earlier (a query at 0
                    // keeps key 0, as the masks below).
                    let ex = usize::from(self.exclusive);
                    let mut p: Vec<i32> = (g.seqs.iter())
                        .map(|s| s.n_past.saturating_sub(ex) as i32)
                        .collect();
                    // Each token's last key on the sliding-window layers: its image's last
                    // token (within the step: the prompt's chunks do not cut an image, see
                    // `Media::uncut`), a text token's own position.
                    if sh.spans {
                        for s in &g.seqs {
                            let last = s.n_past + sh.n_tok - 1;
                            p.extend((s.n_past..=last).map(|q| {
                                let end = s.media.and_then(|m| m.span_end(q)).unwrap_or(q);
                                end.min(last) as i32
                            }));
                        }
                    }
                    sink.i32(n_past, &p);
                    continue;
                }
            };
            let n_kv = sh.n_kv;
            let n_blk = n_kv / KV_BLOCK;
            // The last key a sliding-window layer's query at `p` sees past the causal limit:
            // its image's last token with `GroupShape::spans` (not exclusive), else `p`.
            let swa_limit = |s: &SeqInput<'_>, p: usize| match s.media {
                Some(m) if sh.spans && !self.exclusive => (m.span_end(p).unwrap_or(p))
                    .min(s.n_past + sh.n_tok - 1)
                    .max(p),
                _ => p,
            };
            // The sliding-window masks in their own tensor (rings), else a second half.
            let halves = if self.swa > 0 && swa_mask.is_none() {
                2
            } else {
                1
            };
            // Read in place from the sequences' slots: no blocks to list (a placeholder).
            let slots = !sh.kv_slots.is_empty();
            let mut m = vec![0f32; n_kv * sh.n_tok * sh.n_seqs * halves];
            // One entry per block, or per cell when the gather reads cells (see
            // `Model::set_cell_gather`).
            let per_cell = gather.ne()[0] as usize == n_kv * sh.n_seqs;
            let mut blk = Vec::with_capacity(n_kv * sh.n_seqs);
            for (si, s) in g.seqs.iter().enumerate() {
                // Causal: token i (at n_past + i) sees keys 0..=n_past + i (0..n_past + i when
                // exclusive, keeping key 0 for a query at 0); padding never.
                let end = |p: usize| if self.exclusive { p.max(1) } else { p + 1 };
                for q in 0..sh.n_tok {
                    let row = &mut m[(si * sh.n_tok + q) * n_kv..][..n_kv];
                    row[end(s.n_past + q)..].fill(f32::NEG_INFINITY);
                }
                // Sliding window: also keys `window` or more positions back (llama.cpp's
                // `is_masked_swa`, standard type); an image token sees its whole image
                // (`GroupShape::spans`).
                if self.swa > 0 && swa_mask.is_none() {
                    let half = n_kv * sh.n_tok * sh.n_seqs;
                    for q in 0..sh.n_tok {
                        let p = s.n_past + q;
                        let row = &mut m[half + (si * sh.n_tok + q) * n_kv..][..n_kv];
                        row[end(swa_limit(s, p))..].fill(f32::NEG_INFINITY);
                        row[..(p + 1).saturating_sub(self.swa)].fill(f32::NEG_INFINITY);
                    }
                }
                let used = (s.n_past + sh.n_tok).div_ceil(KV_BLOCK);
                // Padding blocks are masked; any block with finite contents will do.
                let block = |b: usize| s.blocks[b.min(used - 1)] as i32;
                if per_cell {
                    let kb = KV_BLOCK as i32;
                    blk.extend((0..n_blk).flat_map(|b| (0..kb).map(move |c| block(b) * kb + c)));
                } else if !slots {
                    blk.extend((0..n_blk).map(block));
                }
            }
            sink.f32(mask, &m);
            // With slots no op reads the placeholder: it has no memory.
            if !slots {
                sink.i32(gather, &blk);
            }
            if let (Some(rt), Some(sm)) = (ring, swa_mask) {
                // The sliding layers' keys through each sequence's ring: the same blocks as the
                // gather (one entry per block), or per cell the last `n_swa` positions of the
                // sequence's span (`swa_span`).
                let r = KvRing {
                    blocks: sh.ring,
                    sets: 1,
                };
                let n_swa = sm.ne()[0] as usize;
                let per_seq = rt.ne()[0] as usize / sh.n_seqs;
                let per_cell = per_seq == n_swa;
                let mut list = Vec::with_capacity(per_seq * sh.n_seqs);
                let mut sm_rows = vec![f32::NEG_INFINITY; n_swa * sh.n_tok * sh.n_seqs];
                let end = |p: usize| if self.exclusive { p.max(1) } else { p + 1 };
                for (si, s) in g.seqs.iter().enumerate() {
                    // Key j of this sequence is at position `first + j`.
                    let first = if per_cell {
                        (s.n_past + sh.n_tok).saturating_sub(n_swa)
                    } else {
                        0
                    };
                    for j in 0..per_seq {
                        list.push(if per_cell {
                            r.cell(s.ring, first + j) as i32
                        } else {
                            r.block(s.ring, j) as i32
                        });
                    }
                    for q in 0..sh.n_tok {
                        let p = s.n_past + q;
                        let row = &mut sm_rows[(si * sh.n_tok + q) * n_swa..][..n_swa];
                        // Positions in (p - window, p] (or before p, exclusive) are seen, and
                        // an image token's whole image.
                        let lo = (p + 1).saturating_sub(self.swa).max(first);
                        let hi = end(swa_limit(s, p)).min(first + n_swa);
                        if lo < hi {
                            row[lo - first..hi - first].fill(0.0);
                        }
                    }
                }
                sink.i32(rt, &list);
                sink.f32(sm, &sm_rows);
            }
        }
    }
}

/// Where [`Inputs::fill_into`] writes the inputs' values.
pub trait InputSink {
    fn i32(&mut self, t: Tensor<'_>, values: &[i32]);
    fn f32(&mut self, t: Tensor<'_>, values: &[f32]);
    /// All of `t`, any type.
    fn bytes(&mut self, t: Tensor<'_>, bytes: &[u8]);
    /// A sparse-attention group's listed-pool tables, built on the device from the sequences'
    /// block tables ([`crate::ggml::pinned_io::pools`]) if this sink can; false: nothing
    /// written, the caller writes them.
    fn pools(&mut self, _p: &crate::ggml::pinned_io::pools::PoolTables<'_, '_>) -> bool {
        false
    }
}

/// Sets every input right away ([`Tensor::set_i32`], [`Tensor::set_f32`]).
pub(crate) struct SetNow;

impl InputSink for SetNow {
    fn i32(&mut self, t: Tensor<'_>, values: &[i32]) {
        t.set_i32(values);
    }

    fn f32(&mut self, t: Tensor<'_>, values: &[f32]) {
        t.set_f32(values);
    }

    fn bytes(&mut self, t: Tensor<'_>, bytes: &[u8]) {
        t.set_bytes(bytes);
    }
}

/// Graph-building context for one forward pass.
pub struct Pass<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) graph: std::cell::RefCell<Graph<'a>>,
    pub(crate) tap: Tap<'a>,
    pub(crate) kv: &'a KvPool,
    pub(crate) rec: &'a StatePool,
    /// The saved states, which [`GroupShape::captures`] write.
    pub(crate) saved: Option<&'a StatePool>,
    /// Replay buffers for verify groups.
    pub(crate) spec: Option<&'a SpecPool>,
    pub(crate) shape: &'a [GroupShape],
    pub(crate) pos: Tensor<'a>,
    pub(crate) cells: Tensor<'a>,
    /// With rings: the tokens' ring cells ([`Inputs`]).
    pub(crate) ring_cells: Option<Tensor<'a>>,
    pub(crate) attn: Vec<AttnInputs<'a>>,
    /// Rows to compute logits for, when not all.
    pub(crate) out_rows: Option<Tensor<'a>>,
    /// The per-layer embedding rows (see [`Inputs`]).
    pub(crate) ple: Option<Tensor<'a>>,
    /// The architecture's inputs, per group (see [`Inputs`]).
    pub(crate) group: Vec<Vec<Tensor<'a>>>,
    /// The step's write-through node (docs §10 item 5): its output, unread, orders every
    /// resolve after the step's mirror.
    pub(crate) kv_mirror: std::cell::RefCell<Option<Tensor<'a>>>,
    /// The selective scan's slot ids (see [`Inputs`]).
    pub(crate) seq_ids: Option<Tensor<'a>>,
    /// Tokens in this pass.
    pub(crate) n: i64,
    /// Queries see the keys before their own position only (an MTP head reading the target's
    /// cache, see [`Inputs::exclusive`]).
    pub(crate) exclusive: bool,
    /// Scratch for the MTP head's attention of groups whose last rows alone are read
    /// ([`GroupShape::last_only`], [`paged::attention_last`]); shared by the groups, which run
    /// one after another. `None`: every row computed.
    pub(crate) split: Option<Tensor<'a>>,
    /// An MTP head drafts from this step's captured rows ([`StepOpts::mtp`]): a capture of
    /// the last layer is what that head reads, not a draft model's tap (qwen4exp's
    /// hyper-connection streams against a block input).
    pub(crate) mtp: bool,
}

impl<'a> Pass<'a> {
    /// Whether every group of this pass is a prompt step: more than one token per sequence and
    /// no speculative verify ([`GroupShape::verify`]). Decode and verify groups, also in a
    /// mixed pass, make it false.
    pub(crate) fn prompt_only(&self) -> bool {
        self.shape.iter().all(|g| !g.verify && g.n_tok > 1)
    }

    /// The cells this step's tokens take in layer `il`'s cache: their ring cells if it is a
    /// ring ([`KvRing`]).
    pub(crate) fn write_cells(&self, il: usize) -> Tensor<'a> {
        if self.kv.is_ring(il) {
            self.ring_cells
                .expect("a step over a pool with rings has ring cells")
        } else {
            self.cells
        }
    }

    /// The slot ids `0..n` of a group of `n` sequences (I32 `[n]`).
    pub(crate) fn seq_ids(&self, ctx: &'a Context, n: usize) -> Tensor<'a> {
        let t = self.seq_ids.expect("a Mamba-2 model's pass has slot ids");
        ctx.view_2d(t, [n as i64, 1], t.nb()[1], 0)
    }

    /// (first token, group shape) of every group.
    pub(crate) fn groups(&self) -> impl Iterator<Item = (i64, &GroupShape)> {
        self.shape.iter().scan(0i64, |off, g| {
            let o = *off;
            *off += g.tokens() as i64;
            Some((o, g))
        })
    }
}

/// What a batch step's graph needs besides the pools every step uses.
#[derive(Clone, Copy, Default)]
pub(crate) struct StepOpts<'a> {
    /// Replay buffers, for verify groups.
    pub(crate) spec: Option<&'a SpecPool>,
    /// The saved states, for groups with captures ([`GroupShape::captures`]).
    pub(crate) saved: Option<&'a StatePool>,
    /// Layers whose outputs come back ([`StepOutput::hidden`]).
    hidden: &'a [usize],
    /// An MTP head drafts from the captured rows ([`Arch::mtp_capture_normed`]).
    mtp: bool,
    /// GLM's parallel steps ([`GroupShape::par`]): the GPU (stage) the graph is for.
    pub(crate) par_rank: usize,
}

/// Whether a tensor-parallel sum's finish may compute the next norm ([`Model::norm_fold`]):
/// on, the same bits; `LEGION_DEBUG_TP_SUM_NORM=0` keeps the separate ops. Read once.
fn sum_norm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sum_norm_on_of(std::env::var("LEGION_DEBUG_TP_SUM_NORM").ok().as_deref()))
}

/// [`sum_norm_on`] for the variable's value `v`.
pub(crate) fn sum_norm_on_of(v: Option<&str>) -> bool {
    v.is_none_or(|s| s.trim() != "0")
}

/// Columns `off..off + n` of the 2-D contiguous `t` (one column per token).
pub(crate) fn cols<'a>(ctx: &'a Context, t: Tensor<'a>, off: i64, n: i64) -> Tensor<'a> {
    let nb1 = t.nb()[1];
    ctx.view_2d(t, [t.ne()[0], n], nb1, off as usize * nb1)
}

/// Keys a sliding-window layer gathers per sequence when it reads cells through its ring:
/// the window before a group's `n_tok` tokens and the tokens, padded as spans are, at most the
/// group's span `n_kv` (see [`AttnInputs::Gather`]).
pub(crate) fn swa_span(n_kv: usize, n_tok: usize, window: usize) -> usize {
    if window == 0 {
        return n_kv;
    }
    let pad = ATTN_KV_PAD as usize;
    ((window + n_tok).div_ceil(pad) * pad).min(n_kv)
}

/// The causal (`swa` false) or sliding-window half of a gather mask built with both (see
/// [`AttnInputs::Gather`]), `[n_kv, n_tok, 1, n_seqs]`; a mask without halves as it is.
pub(crate) fn gather_mask<'a>(
    ctx: &'a Context,
    mask: Tensor<'a>,
    n_seqs: i64,
    swa: bool,
) -> Tensor<'a> {
    let ne = mask.ne();
    if ne[3] == n_seqs {
        assert!(!swa, "a sliding-window layer without its mask");
        return mask;
    }
    let nb = mask.nb();
    let off = if swa { n_seqs as usize * nb[3] } else { 0 };
    ctx.view_4d(
        mask,
        [ne[0], ne[1], ne[2], n_seqs],
        [nb[1], nb[2], nb[3]],
        off,
    )
}

/// Concatenates per-group outputs `[x, n_g]` along the token dim.
pub(crate) fn concat_cols<'a>(ctx: &'a Context, parts: Vec<Tensor<'a>>) -> Tensor<'a> {
    let mut it = parts.into_iter();
    let first = it.next().expect("no groups");
    it.fold(first, |acc, t| ctx.concat(acc, t, 1))
}

/// [`concat_cols`] as a balanced tree: each column is copied about log2(parts) times instead of
/// up to `parts - 1` times.
pub(crate) fn concat_tree<'a>(ctx: &'a Context, mut parts: Vec<Tensor<'a>>) -> Tensor<'a> {
    while parts.len() > 1 {
        parts = parts
            .chunks(2)
            .map(|p| match *p {
                [a, b] => ctx.concat(a, b, 1),
                [a] => a,
                _ => unreachable!("chunks of two"),
            })
            .collect();
    }
    parts.pop().expect("no parts")
}

/// Logs, the first time each reason shows up, that [`Model::attention_halves`] ran a layer
/// whole and why ([`Model::attention_halves_unfit`]).
fn log_attention_whole(why: &'static str) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&why) {
        seen.push(why);
        tracing::info!(
            "attention parts (#1133): a TP prompt step's attention layer ran whole ({why})"
        );
    }
}

/// A mixer's output projection (a rank's partial under tensor parallelism): one `[n_embd, n]`
/// tensor, or per half of the step's tokens ([`Model::delta_net_halves`], #1133).
#[derive(Clone, Copy)]
pub(crate) enum Mixed<'a> {
    Whole(Tensor<'a>),
    /// Tokens `0..n0` and `n0..n`. `after`: the copies of the final recurrent states (and,
    /// where the conv ran per half too, of the conv history) into the pool, for the caller to
    /// add to the graph after half 0's projection (added earlier, they would pull half 1's
    /// delta rule or conv ahead of it).
    Halves {
        out: [Tensor<'a>; 2],
        after: [Option<Tensor<'a>>; 2],
    },
}

impl<'a> Mixed<'a> {
    /// The whole output; panics on halves (only [`Model::delta_net_halves`]'s caller asks
    /// for them).
    pub(crate) fn whole(self) -> Tensor<'a> {
        match self {
            Mixed::Whole(t) => t,
            Mixed::Halves { .. } => panic!("a mixer's halves where its whole output is read"),
        }
    }
}

impl Model {
    pub fn load(
        gguf: &GgufFile,
        place: impl Fn(&TensorInfo) -> BufferType,
    ) -> Result<Self, ModelError> {
        let hp = Hparams::from_gguf(gguf)?;
        let weights = Weights::load(gguf, place)?;
        Ok(Self {
            experts: None,
            ssd: None,
            host_tier: None,
            joined: Default::default(),
            dense_twins: dense_twins::DenseTwins::from_gguf(gguf, |n| weights.get(n).is_some()),
            dense_runs: Default::default(),
            router_bf16: Default::default(),
            host_pins: None,
            hp,
            weights,
            mtp: None,
            attention: Attention::Auto,
            quant_decode: false,
            moe_kernel: MoeKernel::Auto,
            moe_pair_out: moe_ffn::PairOut::configured(),
            draft_vocab: 0,
            mtp_window: 0,
            linear: Linear::from_gguf(gguf)?,
            widened: None,
            requant: None,
            draft_head: None,
            draft_ids: None,
            ngram: None,
            ple_late: Default::default(),
            ple_ahead: Default::default(),
            cell_gather: false,
            kv_stage_blocks: 0,
            slot_stage: (0, 0, 0),
            tp_comm: None,
            tp_pair: None,
            tp_ep: None,
            glm_par: None,
            pair: None,
        })
    }

    /// Like [`Self::load`], with explicit reader options (threads, mmap).
    pub fn load_with(
        gguf: &GgufFile,
        place: impl Fn(&TensorInfo) -> BufferType,
        opts: &crate::load_io::Options<'_>,
    ) -> Result<Self, ModelError> {
        Self::load_converted(gguf, place, opts, Default::default())
    }

    /// Like [`Self::load_with`], with weights converted to F16 as `fp16` asks.
    pub fn load_converted(
        gguf: &GgufFile,
        place: impl Fn(&TensorInfo) -> BufferType,
        opts: &crate::load_io::Options<'_>,
        fp16: crate::weights::Fp16Load,
    ) -> Result<Self, ModelError> {
        let hp = Hparams::from_gguf(gguf)?;
        let weights = Weights::load_converted(gguf, place, opts, fp16)?;
        Ok(Self {
            experts: None,
            ssd: None,
            host_tier: None,
            joined: Default::default(),
            dense_twins: dense_twins::DenseTwins::from_gguf(gguf, |n| weights.get(n).is_some()),
            dense_runs: Default::default(),
            router_bf16: Default::default(),
            host_pins: None,
            hp,
            weights,
            mtp: None,
            attention: Attention::Auto,
            quant_decode: false,
            moe_kernel: MoeKernel::Auto,
            moe_pair_out: moe_ffn::PairOut::configured(),
            draft_vocab: 0,
            mtp_window: 0,
            linear: Linear::from_gguf(gguf)?,
            widened: None,
            requant: None,
            draft_head: None,
            draft_ids: None,
            ngram: None,
            ple_late: Default::default(),
            ple_ahead: Default::default(),
            cell_gather: false,
            kv_stage_blocks: 0,
            slot_stage: (0, 0, 0),
            tp_comm: None,
            tp_pair: None,
            tp_ep: None,
            glm_par: None,
            pair: None,
        })
    }

    /// How attention reads the KV cache from now on (default [`Attention::Auto`]).
    /// Makes gather attention read the KV cache by cells (`kv_blocks` inputs then hold one
    /// cell index per key) rather than whole blocks. A block gather reads a block's cells of
    /// every head as one row, which a cache split by heads over a meta device (tensor
    /// parallelism, [`crate::ggml::meta`]) cannot express; a cell is one row of every head.
    pub fn set_cell_gather(&mut self, on: bool) {
        self.cell_gather = on;
    }

    /// Reads the routed experts of the tier's layers through `ssd` from now on (their tensors
    /// must have been left out of the load).
    pub fn set_ssd_experts(&mut self, ssd: crate::residency::ssd_experts::SsdExperts) {
        self.ssd = Some(ssd);
    }

    /// The routed experts' host memory is `tier`'s RAM slots from now on (their tensors must
    /// have been left out of the load); the expert cache built next reads through it.
    pub fn set_host_tier(&mut self, tier: std::sync::Arc<crate::residency::host_tier::HostTier>) {
        self.host_tier = Some(tier);
    }

    /// The bounded host expert tier, when set up.
    pub fn host_tier(&self) -> Option<&std::sync::Arc<crate::residency::host_tier::HostTier>> {
        self.host_tier.as_ref()
    }

    /// The SSD expert tier, when set up.
    pub fn ssd_experts(&self) -> Option<&crate::residency::ssd_experts::SsdExperts> {
        self.ssd.as_ref()
    }

    /// Sizes prefill groups' paged-attention scratch for KV pools with `n` host-tier staging
    /// slots (#352, [`paged::Tier`]); 0 for none.
    pub fn set_kv_stage_blocks(&mut self, n: usize) {
        self.kv_stage_blocks = n;
    }

    /// Sequence-slot attention (#1153): a step with at least `rows` query rows per sequence
    /// copies each sequence's keys and values into its compute buffers before flash attention
    /// when its span reaches past the slot's first `from` tokens (the ones in VRAM) and is at
    /// most `upto` tokens long (the copies fit in the compute buffers' room), so the host
    /// tier's part crosses the link once per layer instead of once per query tile. The copy
    /// holds the same values in the same layout, so the outputs are the same bits. `rows` 0
    /// turns it off.
    pub fn set_slot_stage(&mut self, rows: usize, from: usize, upto: usize) {
        self.slot_stage = (rows, from, upto);
    }

    /// [`Self::set_slot_stage`]'s `(rows, from, upto)`.
    pub fn slot_stage(&self) -> (usize, usize, usize) {
        self.slot_stage
    }

    /// Sums the attention's and FFN's partial outputs over the ranks of communicator `comm`
    /// ([`crate::tp_net::register`]) from now on: the model was loaded from this rank's share
    /// ([`crate::tp_net::shard::view`]). `None` (the default): no sums.
    pub fn set_tp_comm(&mut self, comm: Option<i32>) {
        self.tp_comm = comm;
    }

    /// Sums the attention's and FFN's partial outputs with the other GPU of a pair through
    /// `sum`, as rank `rank` (0 or 1), from now on: the model was loaded from this rank's share
    /// ([`crate::tp_net::shard::view`]). `None` (the default): no sums.
    pub fn set_tp_pair(&mut self, pair: Option<(std::sync::Arc<pair::sum::PairSum>, usize)>) {
        self.tp_pair = pair;
    }

    /// Runs the routed experts as rank `rank` of `ranks` holding whole experts, its share of
    /// the expert ids (`--tp-moe-ep`, [`tp_ep`]): the model was loaded from such a share
    /// ([`crate::tp_net::shard::qwen4::Experts::Whole`]). Graphs built from now on run only
    /// this rank's (token, expert) pairs. Not with an expert cache. With `place`
    /// (`--tp-moe-ep-place`, #803), the layers it names hold the experts it gives this rank
    /// (the model was loaded from [`crate::tp_net::shard::qwen4::Experts::Placed`]).
    pub fn set_tp_moe_ep(
        &mut self,
        rank: usize,
        ranks: usize,
        place: Option<std::sync::Arc<crate::tp_net::ep_place::Placement>>,
    ) -> Result<(), ModelError> {
        if self.experts.is_some() {
            return Err(ModelError::Unsupported(
                "--tp-moe-ep with an expert cache".into(),
            ));
        }
        let first = (0..self.hp.n_layer)
            .find_map(|il| self.lw(il, "ffn_up_exps.weight").ok())
            .ok_or_else(|| ModelError::Layout("--tp-moe-ep: no routed experts".into()))?;
        let n_expert = self.hp.n_expert as usize;
        self.tp_ep = Some(tp_ep::TpEp::new(
            first,
            n_expert,
            rank,
            ranks,
            place.as_deref(),
        )?);
        tp_ep::ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The communicator, this rank and the rank count when a step of `n` tokens runs its
    /// per-token work on a share of the tokens per rank (`--tp-seq-par`,
    /// [`crate::tp_net::seq_par`]); `None` without (and on a GPU pair).
    pub(crate) fn tp_seq_par(&self, n: i64) -> Option<(i32, usize, usize)> {
        if self.tp_pair.is_some() {
            return None;
        }
        let c = self.tp_comm?;
        crate::tp_net::seq_par::active(c, n).map(|(rank, ranks)| (c, rank, ranks))
    }

    /// [`Self::tp_sum`], or with `sp` ([`Self::tp_seq_par`]) the sum of this rank's share of
    /// `x`'s columns only.
    pub(crate) fn tp_sum_split<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        sp: Option<(i32, usize, usize)>,
    ) -> Tensor<'a> {
        match sp {
            Some((c, ..)) => crate::tp_net::seq_par::reduce_scatter(ctx, c, x),
            None => self.tp_sum(ctx, x),
        }
    }

    /// Whether this model is one rank's share and sums its partial outputs
    /// ([`Self::set_tp_comm`], [`Self::set_tp_pair`]).
    pub(crate) fn tp_active(&self) -> bool {
        self.tp_pair.is_some() || self.tp_comm.is_some()
    }

    /// `x` summed over the tensor-parallel ranks ([`Self::set_tp_comm`],
    /// [`Self::set_tp_pair`]); `x` itself without.
    pub(crate) fn tp_sum<'a>(&self, ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
        if let Some((sum, rank)) = &self.tp_pair {
            return pair::sum::all_reduce(ctx, sum, *rank, x);
        }
        match self.tp_comm {
            Some(c) => crate::tp_net::all_reduce(ctx, c, x),
            None => x,
        }
    }

    /// `add(tp_sum(x), res)`: over machines the residual is added in the sum's kernel
    /// ([`crate::tp_net::all_reduce_add`], the same bits, #1133 r2).
    pub(crate) fn tp_sum_add<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        res: Tensor<'a>,
    ) -> Tensor<'a> {
        match self.tp_net_comm() {
            Some(c) if res.ne() == x.ne() => crate::tp_net::all_reduce_add(ctx, c, x, res),
            _ => ctx.add(self.tp_sum(ctx, x), res),
        }
    }

    /// The communicator [`Self::tp_sum`] sums over with tensor parallelism over machines
    /// ([`Self::set_tp_comm`]), not over a GPU pair.
    pub(crate) fn tp_net_comm(&self) -> Option<i32> {
        self.tp_comm.filter(|_| self.tp_pair.is_none())
    }

    /// Whether [`Self::tp_sum`] sums over tensor-parallel ranks (else it is `x` itself).
    pub(crate) fn tp_on(&self) -> bool {
        self.tp_pair.is_some() || self.tp_comm.is_some()
    }

    /// [`Self::tp_sum`] of `x` (a step of `n` tokens) with the first bytes of `ws` (the weights
    /// the GPU reads next, in its order; `together`: one kernel reads them all at once) read
    /// into L2 on the side stream while this rank waits for the others' partials
    /// ([`l2_prefetch::tp`], #1181), forked between its send and its wait. Over machines
    /// (`--tp-rank`, not a GPU pair) where [`l2_prefetch::tp::plan`] takes it, else the plain
    /// sum; the same bits either way.
    pub(crate) fn tp_sum_ahead<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        n: i64,
        ws: &[Tensor<'a>],
        together: bool,
    ) -> Tensor<'a> {
        let Some(c) = self.tp_net_comm() else {
            return self.tp_sum(ctx, x);
        };
        let plan = l2_prefetch::tp::plan(ws, n, together);
        if plan.is_empty() {
            return self.tp_sum(ctx, x);
        }
        crate::tp_net::all_reduce_ahead(ctx, c, x, None, &plan)
    }

    pub fn set_attention(&mut self, a: Attention) {
        self.attention = a;
    }

    /// `--paged-quant-decode` for this model (#1214, off by default): decode steps over a q8_0
    /// / q4_0 cache the device's prefill kernels do not read page ([`Self::paged_decode`]).
    pub fn set_quant_decode(&mut self, on: bool) {
        self.quant_decode = on;
    }

    /// MTP drafts from now on over the first `n` tokens of the vocabulary only (0: all; see
    /// `--spec-draft-vocab`).
    pub fn set_draft_vocab(&mut self, n: usize) {
        self.draft_vocab = n;
    }

    /// Keeps `pins` (host memory of the weights registered for the GPUs to read) for as long as
    /// the model: it is released before the weights' memory.
    pub fn keep_host_pins(&mut self, pins: Box<dyn std::any::Any + Send + Sync>) {
        self.host_pins = Some(pins);
    }

    /// The MTP head's attention from now on: over the last `n` positions only (0: all; see
    /// `--mtp-window`). Paged attention (CUDA) only.
    pub fn set_mtp_window(&mut self, n: usize) {
        self.mtp_window = n;
    }

    /// The draft vocabulary set by [`Self::set_draft_vocab`].
    pub(crate) fn draft_vocab(&self) -> usize {
        self.draft_vocab
    }

    /// MTP drafts from now on over the tokens `ids` (ascending, each below the vocabulary's
    /// size) instead of the vocabulary's first [`Self::draft_vocab`]: the executor copies those
    /// rows of the output head when it enables the head ([`Self::copy_draft_head`], or
    /// [`Self::quantize_draft_head`] with `--spec-draft-lm-head q4`). glm5-next (#1172).
    pub fn set_draft_ids(&mut self, ids: Vec<u32>) {
        debug_assert!(
            ids.windows(2).all(|p| p[0] < p[1]),
            "draft ids not ascending"
        );
        self.draft_ids = Some(ids);
    }

    /// The token ids set by [`Self::set_draft_ids`], if any.
    pub(crate) fn draft_ids(&self) -> Option<&[u32]> {
        self.draft_ids.as_deref()
    }

    /// How the fused expert op keeps per-pair outputs from now on (default:
    /// [`moe_ffn::PairOut::configured`]). Graphs built before keep theirs: an executor forgets them (see
    /// `Executor::set_moe_pair_out`).
    pub fn set_moe_pair_out(&mut self, p: moe_ffn::PairOut) {
        self.moe_pair_out = p;
    }

    /// How the MoE op keeps per-pair outputs (see [`Self::set_moe_pair_out`]).
    pub(crate) fn moe_pair(&self) -> moe_ffn::PairOut {
        self.moe_pair_out
    }

    /// Layer `il`'s tiered expert tensors, when the routed experts run through the expert tier.
    pub(crate) fn expert_tier(
        &self,
        il: usize,
    ) -> Option<crate::residency::experts::TieredLayer<'_>> {
        self.experts.as_ref().and_then(|r| r.layer(il))
    }

    /// How routed experts run from now on (default [`MoeKernel::Auto`]).
    pub fn set_moe_kernel(&mut self, k: MoeKernel) {
        self.moe_kernel = k;
    }

    /// Whether a batch of `n` tokens takes the fused expert op ([`moe_ffn`]) where it supports
    /// the weights: `Some(Fused)` when forced, `Some(Auto)` for big batches on CUDA, `None`
    /// for ggml's `mul_mat_id` path. In auto mode experts in host memory take it only when
    /// they are staged into VRAM first.
    fn fused_moe(&self, n: i64) -> Option<MoeKernel> {
        match self.moe_kernel {
            MoeKernel::Graph => None,
            MoeKernel::Fused => Some(MoeKernel::Fused),
            MoeKernel::Auto => {
                (cfg!(feature = "cuda") && n >= MOE_FFN_MIN_TOKENS).then_some(MoeKernel::Auto)
            }
        }
    }

    /// Whether steps over `kv` use paged attention, whatever their size (the architecture
    /// decides, see [`Arch::paged`]).
    pub fn paged(&self, kv: &KvPool) -> bool {
        self.hp.arch.paged(self, kv)
    }

    /// Whether steps over `kv` use paged attention for an architecture without its own rule:
    /// as [`Self::set_attention`] says, and in [`Attention::Auto`] on CUDA where the kernels
    /// support every attention layer's head shape ([`Hparams::kv_dims`]).
    /// Whether the CUDA paged kernels take every attention layer's head shape.
    pub fn paged_kernels_fit(&self) -> bool {
        let hp = &self.hp;
        (0..hp.n_layer).filter(|&il| hp.is_attention(il)).all(|il| {
            let (d, n_kv) = hp.kv_dims(il);
            paged::supported(d, hp.n_head, n_kv)
        })
    }

    pub(crate) fn paged_default(&self, kv: &KvPool) -> bool {
        let hp = &self.hp;
        match self.attention {
            Attention::Gather => false,
            Attention::Paged => true,
            // The paged kernels read F16, and q8_0 / q4_0 on sm_80+.
            Attention::Auto => {
                cfg!(feature = "cuda")
                    && !kv.is_host()
                    && paged::reads_types(kv.types())
                    && (0..hp.n_layer).filter(|&il| hp.is_attention(il)).all(|il| {
                        let (d, n_kv) = hp.kv_dims(il);
                        paged::supported(d, hp.n_head, n_kv)
                    })
            }
        }
    }

    /// Whether the step of `groups` over `kv` is a decode step (one token per sequence, not a
    /// verify step) that pages although [`Self::paged_default`] gathers: a q8_0 / q4_0 cache the
    /// device's prefill kernels do not read, with this model's `--paged-quant-decode`
    /// ([`Self::set_quant_decode`]). [`Attention::Auto`] only, on a device pool, where the
    /// kernels take every attention layer's head shape.
    pub(crate) fn paged_decode(&self, kv: &KvPool, groups: &[Group<'_>]) -> bool {
        let decode = !groups.is_empty()
            && groups
                .iter()
                .all(|g| !g.verify && g.seqs.iter().all(|s| s.tokens.len() == 1));
        decode
            && self.attention == Attention::Auto
            && !kv.is_host()
            && paged::decode_reads_types(kv.types(), self.quant_decode)
            && self.paged_kernels_fit()
    }

    /// How attention reads the KV cache ([`Self::set_attention`]).
    pub(crate) fn attention_mode(&self) -> Attention {
        self.attention
    }

    /// Whether the step of `groups` over `kv` uses paged attention (an architecture with
    /// sparse attention decides per step, see [`Arch::paged_for`]).
    pub fn paged_for(&self, kv: &KvPool, groups: &[Group<'_>]) -> bool {
        self.hp.arch.paged_for(self, kv, groups)
    }

    /// The loaded weights (for load statistics).
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The MTP head's weights, if loaded from a GGUF of their own.
    pub fn mtp_weights(&self) -> Option<&Weights> {
        self.mtp.as_ref()
    }

    /// The weight tensor `name`, if the model has it.
    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        self.w(name).ok()
    }

    /// Keeps the activations of every NVFP4 matmul at 8 bits or wider (CUDA otherwise quantizes
    /// those of weights not listed in `prec_a4` to 4 bits on Blackwell). Graphs built after this
    /// call use it.
    pub fn keep_a8(&mut self, on: bool) {
        self.linear.set_all_a8(on);
    }

    /// How FP8 matmuls treat their activations ([`Fp8Act`]); graphs built after this call use it.
    pub fn set_fp8_act(&mut self, a: Fp8Act) {
        self.linear.set_fp8_act(a);
    }

    /// `--dense-fp8-prompt`: graphs built from now on read the dense projections' FP8 copies
    /// ([`dense_twins`]) in prompt steps too, as W8A8 GEMMs, on GPUs with E4M3 tensor cores.
    /// Whether they do: the file has copies and the GPU those tensor cores.
    pub fn set_dense_fp8_prompt(&mut self, on: bool) -> bool {
        self.dense_twins
            .set_prompt(on && crate::model::fp8::fp8_mma())
    }

    /// Which steps read the dense projections' FP8 copies (`--dense-fp8`, [`dense_twins`]): 0
    /// none, 1 decode and verify steps, 3 prompt steps too. The ranks of tensor parallelism
    /// over machines check that they agree (#1183).
    pub fn dense_fp8_mode(&self) -> u32 {
        self.dense_twins.mode()
    }

    /// `--head-fp8` (#1375): the output head's FP8 copy (I8 codes `[k, n_vocab]`, F32 row
    /// scales `[n_vocab]`, [`crate::hf::dense_fp8::HEAD`]) while the graph being built reads
    /// the dense projections' copies ([`dense_twins::DenseTwins::reads_copies`]) and the file
    /// has one; `None` otherwise: the BF16 head.
    pub(crate) fn head_twin(&self) -> Option<(Tensor<'_>, Tensor<'_>)> {
        if !self.dense_twins.reads_copies() {
            return None;
        }
        let (codes, scale) = crate::hf::dense_fp8::copy_names(crate::hf::dense_fp8::HEAD);
        let (codes, scale) = (self.weights.get(&codes)?, self.weights.get(&scale)?);
        (codes.ty() == types::I8
            && scale.ty() == types::F32
            && scale.elements() as i64 == codes.ne()[1])
            .then_some((codes, scale))
    }

    /// `--hc-fp8` (#1375): the FP8 copy of the hyper-connection mixer matrix `name` (I8 codes
    /// `[k, m]`, F32 row scales `[m]`, [`crate::hf::dense_fp8::takes_mixer`]) while the graph
    /// being built reads the dense projections' copies, as [`Self::head_twin`]; `None` otherwise
    /// or where the file has none: the BF16 matrix.
    pub(crate) fn mixer_twin(&self, name: &str) -> Option<(Tensor<'_>, Tensor<'_>)> {
        if !self.dense_twins.reads_copies() {
            return None;
        }
        let (codes, scale) = crate::hf::dense_fp8::copy_names(name);
        let (codes, scale) = (self.weights.get(&codes)?, self.weights.get(&scale)?);
        (codes.ty() == types::I8
            && scale.ty() == types::F32
            && scale.elements() as i64 == codes.ne()[1])
            .then_some((codes, scale))
    }

    /// Which kernels run NVFP4 matmuls on CUDA ([`Nvfp4Mm`]); graphs built after this call use
    /// it.
    pub fn set_nvfp4_mm(&mut self, m: Nvfp4Mm) {
        self.linear.set_nvfp4_mm(m);
    }

    /// Which NVFP4 matmuls take 4-bit activations ([`Nvfp4A4`]); graphs built after this call
    /// use it.
    pub fn set_nvfp4_a4(&mut self, a: Nvfp4A4) {
        self.linear.set_nvfp4_a4(a);
        self.probe_nvfp4_a4();
    }

    /// With W4A4 on, runs the FP4 probe (a kernel and a copy on the default stream) now, at
    /// load, on every GPU holding a weight the W4A4 ops could take (as `linear` asks, per
    /// device), rather than at the first W4A4 graph's build, which may come between stage-graph
    /// captures (#1202). Called again by [`Self::load_mtp`] for a head loaded afterwards.
    pub(super) fn probe_nvfp4_a4(&self) {
        if self.linear.nvfp4_a4() == Nvfp4A4::Off {
            return;
        }
        // Each NVFP4 weight's own GPU is probed (cached per device), whatever GPU is current,
        // without changing which kernels any weight routes to.
        let mtp = self.mtp.iter().flat_map(|w| w.tensors());
        for w in self.weights.tensors().chain(mtp) {
            if w.ty() == crate::ggml::types::NVFP4 && !w.is_host() {
                use crate::model::nvfp4_a4::{device_supported, supported_on};
                w.cuda_device().map_or_else(device_supported, supported_on);
            }
        }
    }

    /// Replaces every NVFP4 weight with an exact BF16 copy in buffers of `buft` (each E2M1 code
    /// times its E4M3 block scale fits BF16's mantissa; the per-tensor `.scale` stays separate).
    /// On the CPU the matmuls then round only the activations to BF16: the W4A16 semantics of a
    /// W4A16 checkpoint, as a precision reference. Returns the number of tensors widened.
    pub fn widen_nvfp4(
        &mut self,
        buft: crate::ggml::BufferType,
        infos: &[TensorInfo],
    ) -> Result<usize, ModelError> {
        let picked: Vec<&TensorInfo> = infos
            .iter()
            .filter(|i| i.ggml_type == types::NVFP4 && self.weights.get(&i.name).is_some())
            .collect();
        let ctx = Context::new(picked.len().max(1), 0);
        for info in &picked {
            let shape: Vec<i64> = info.shape.iter().map(|&d| d as i64).collect();
            ctx.new_tensor(types::BF16, &shape).named(&info.name);
        }
        ctx.alloc_tensors(buft)?;
        for info in &picked {
            let src = self.weights.get(&info.name).expect("filtered above");
            let n = src.elements();
            let f = crate::ggml::dequantize(types::NVFP4, &src.bytes(), n);
            let bf16: Vec<u8> = f
                .iter()
                .flat_map(|v| {
                    debug_assert_eq!(v.to_bits() & 0xffff, 0, "not exact in BF16");
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            ctx.tensor(&info.name)
                .expect("created above")
                .set_bytes(&bf16);
        }
        ctx.index_names();
        self.widened = Some(ctx);
        self.joined = Default::default();
        self.dense_runs = Default::default();
        Ok(picked.len())
    }

    /// Copies the MTP head's 16- and 32-bit matrices (block `n_layer`, rows of whole blocks)
    /// as `ty` next to them (same buffer types), read instead of them from now on: the head runs
    /// once per draft, so its bytes are a draft pass's cost (Qwen3.8-27B: 0.85 GB of BF16 a
    /// pass). The head only proposes drafts, so verification keeps the output exact; only
    /// acceptance can change. Returns (matrices, MiB before, MiB after).
    ///
    /// As F16 (`--spec-draft-head-type f16`): the BF16 and F32 matrices only, so GPUs without
    /// BF16 tensor cores (V100) multiply them with FP16 cuBLAS instead of F32 GEMMs (BF16 is
    /// exact in F16; F32 rounds). The hyper-connection inject weights stay as they are (the
    /// fused mixer norm reads F32 ones), and so does a matrix with a value out of F16's range.
    /// Adapted from Strata-AC922's `STRATA_FP16_MTP=1` (`src/core/mtp.cpp`, MIT,
    /// github.com/eelgaev/Strata-AC922).
    pub fn requant_mtp(
        &mut self,
        ty: crate::ggml::ffi::ggml_type,
    ) -> Result<(usize, f64, f64), ModelError> {
        let prefix = format!("blk.{}.", self.hp.n_layer);
        let f16 = ty == types::F16;
        let wide: &[crate::ggml::ffi::ggml_type] = if f16 {
            &[types::BF16, types::F32]
        } else {
            &[types::BF16, types::F16, types::F32]
        };
        let picked: Vec<Tensor<'_>> = self
            .weights
            .tensors()
            .chain(self.mtp.iter().flat_map(|m| m.tensors()))
            .filter(|t| {
                // Whole blocks per row: 32 weights for Q8_0, 256 for the k-quants, 1 for F16.
                let block = match ty {
                    types::Q8_0 => 32,
                    types::F16 => 1,
                    _ => 256,
                };
                t.name().starts_with(&prefix)
                    && wide.contains(&t.ty())
                    && t.ne()[1] > 1
                    && t.ne()[2] == 1
                    && t.ne()[0] % block == 0
                    && !t.is_meta()
                    && !(f16 && crate::weights::fp16::is_hc_inject(&t.name()))
            })
            .filter(|t| {
                !f16 || {
                    let fits = crate::weights::fp16::fits_f16(&mtp_values(*t));
                    if !fits {
                        tracing::warn!(tensor = %t.name(), "MTP head: a value is out of F16's range; kept as stored");
                    }
                    fits
                }
            })
            .collect();
        if picked.is_empty() {
            return Ok((0, 0.0, 0.0));
        }
        // Weights replaced under any graph kept so far: compared in full on their next run.
        crate::ggml::stage_graph::kept_words::words_may_change();
        let ctx = Context::new(picked.len(), 0);
        let mut bufts: Vec<(String, crate::ggml::BufferType)> = Vec::new();
        for t in &picked {
            ctx.new_tensor(ty, &[t.ne()[0], t.ne()[1]]).named(&t.name());
            // SAFETY: an allocated weight's buffer; reads its type.
            let buft = unsafe {
                crate::ggml::BufferType(
                    std::ptr::NonNull::new(crate::ggml::ffi::ggml_backend_buffer_get_type(
                        (*t.raw()).buffer,
                    ))
                    .ok_or_else(|| ModelError::Tensor(format!("{}: no buffer", t.name())))?,
                )
            };
            bufts.push((t.name(), buft));
        }
        // One buffer type for the copies: the head's (all of one stage).
        let buft = bufts[0].1;
        ctx.alloc_tensors(buft)?;
        let (mut before, mut after) = (0usize, 0usize);
        for t in &picked {
            let k = t.ne()[0] as usize;
            let f = mtp_values(*t);
            let threads = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .min(16);
            let rows_per = (f.len() / k).div_ceil(threads).max(1);
            let parts: Vec<Vec<u8>> = std::thread::scope(|scope| {
                let hs: Vec<_> = f
                    .chunks(rows_per * k)
                    .map(|c| scope.spawn(move || crate::ggml::quantize(ty, c, k)))
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().expect("quantize thread"))
                    .collect()
            });
            let q = parts.concat();
            before += t.nbytes();
            after += q.len();
            ctx.tensor(&t.name()).expect("created above").set_bytes(&q);
        }
        let n = picked.len();
        // Every weight lookup of a graph build asks it first ([`Self::w`]).
        ctx.index_names();
        self.requant = Some(ctx);
        self.joined = Default::default();
        self.dense_runs = Default::default();
        let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
        Ok((n, mib(before), mib(after)))
    }

    /// Routes the MoE layers through tiered expert tensors (see [`crate::residency`]). Graphs
    /// built before keep the plain tensors: build new ones.
    pub fn set_experts(&mut self, r: Option<crate::residency::experts::ExpertResidency>) {
        self.experts = r;
    }

    /// Sets GLM's parallel decode up (graphs built from now on with [`GroupShape::par`] steps).
    pub fn set_glm_par(&mut self, par: Option<crate::model::glm5next::par::GlmPar>) {
        self.glm_par = par;
    }

    /// Layer `il`'s tiered expert tensors as CUDA device `cuda` serves them (its entry of an
    /// expert-parallel cache, [`crate::residency::experts::ExpertResidency::entry_on`]).
    pub(crate) fn expert_tier_on(
        &self,
        il: usize,
        cuda: usize,
    ) -> Option<crate::residency::experts::TieredLayer<'_>> {
        let r = self.experts.as_ref()?;
        r.layer(r.entry_on(il, cuda)?)
    }

    pub fn experts(&self) -> Option<&crate::residency::experts::ExpertResidency> {
        self.experts.as_ref()
    }

    pub fn experts_mut(&mut self) -> Option<&mut crate::residency::experts::ExpertResidency> {
        self.experts.as_mut()
    }

    pub(crate) fn w(&self, name: &str) -> Result<Tensor<'_>, ModelError> {
        // `--dense-fp8`: a decode or verify step's graph reads the FP8 copy ([`dense_twins`]).
        if let Some(copy) = self.dense_twins.copy_of(name)
            && let Some(t) = self.weights.get(&copy)
        {
            return Ok(t);
        }
        self.requant
            .as_ref()
            .and_then(|c| c.tensor(name))
            .or_else(|| self.widened.as_ref().and_then(|c| c.tensor(name)))
            .or_else(|| self.weights.get(name))
            .or_else(|| self.mtp.as_ref().and_then(|m| m.get(name)))
            // The bounded host tier: a layer's routed experts are its RAM slot tensors.
            .or_else(|| self.host_tier.as_ref().and_then(|h| h.tensor(name)))
            .ok_or_else(|| ModelError::Tensor(name.into()))
    }

    /// The addresses of every weight tensor (the model's and its MTP head's), for counting
    /// what graphs read of them ([`crate::ggml::model_bytes`]). Tiered experts' cache and host
    /// tensors and NVFP4's widened copies are not among them.
    pub(crate) fn weight_addrs(&self) -> std::collections::HashSet<usize> {
        self.weights
            .tensors()
            .chain(self.mtp.iter().flat_map(|m| m.tensors()))
            .chain(self.joined().into_iter().flat_map(|j| j.tensors()))
            .chain(
                self.router_bf16
                    .get()
                    .and_then(Option::as_ref)
                    .into_iter()
                    .flat_map(|r| r.tensors()),
            )
            .map(|t| t.raw() as usize)
            .collect()
    }

    /// The BF16 copy of layer `il`'s router `w` ([`router_bf16`]) for small steps' router ops,
    /// the copies made on first use; `None` where they are off, cannot pay (no op on this
    /// device takes them) or `w` has none.
    fn router_bf16<'s>(&'s self, il: usize, w: Tensor<'_>) -> Option<Tensor<'s>> {
        self.router_copies()?
            .get(&format!("blk.{il}{}", router_bf16::ROUTER), w)
    }

    /// Makes the MoE routers' BF16 copies ([`router_bf16`]) now, where small steps' router ops
    /// would read them, rather than in the first graph that asks: the loader calls it before
    /// the caches are sized to the memory left.
    pub fn prepare_router_bf16(&self) {
        self.router_copies();
    }

    /// Whether every MoE router of the main pass ([`Hparams::n_layer`]) gets its logits in steps
    /// of [`legion_router::MIN_TOKENS`] or more tokens from Legion's kernel (`--legion-router`,
    /// #1183), as the MoE graph builder picks it: a fused router, a plain router weight with a
    /// BF16 copy, and that copy taken by the kernel ([`legion_router::takes_weight`]). False
    /// for a model without MoE routers. Their logits are then the same bits in a step of any
    /// size, which lets `--prompt-step-grid` fold a prompt's long last part into the step
    /// before it. An MTP head's router is left out: its logits only make the drafts, and the
    /// verify step checks every draft against the main pass.
    pub fn routers_on_legion_kernel(&self) -> bool {
        self.legion_router_miss().is_none()
    }

    /// Why [`Self::routers_on_legion_kernel`] is false (the first router that misses the
    /// kernel and why); `None` where it is true.
    pub fn legion_router_miss(&self) -> Option<String> {
        if !legion_router::on() {
            return Some("--legion-router is off".into());
        }
        if self.hp.n_expert > fused::ROUTER_MAX_EXPERTS {
            return Some(format!(
                "{} experts, the fused router takes up to {}",
                self.hp.n_expert,
                fused::ROUTER_MAX_EXPERTS
            ));
        }
        let layers: Vec<usize> = self
            .weights
            .tensors()
            .filter_map(|t| {
                let name = t.name();
                let il = name
                    .strip_prefix("blk.")?
                    .strip_suffix(router_bf16::ROUTER)?;
                il.parse().ok()
            })
            .filter(|&il| il < self.hp.n_layer)
            .collect();
        if layers.is_empty() {
            return Some("no MoE routers".into());
        }
        layers.into_iter().find_map(|il| {
            let Some(w) = self.plain_weight(il, "ffn_gate_inp.weight") else {
                return Some(format!("layer {il}: the router is not a plain weight"));
            };
            let Some(b) = self.router_bf16(il, w) else {
                return Some(format!("layer {il}: the router has no BF16 copy"));
            };
            legion_router::weight_miss(b).map(|why| format!("layer {il}: {why}"))
        })
    }

    /// Why a main-pass MoE router's prompt-step logits can depend on the step's size, which
    /// keeps `--prompt-step-grid`'s fold off; `None` where none can: every router takes
    /// Legion's kernel ([`Self::legion_router_miss`]), or a grid is set
    /// ([`router_cells::set_router_cell`]) and every router is a plain F32 or BF16 weight,
    /// whose cuBLAS matmuls then run per grid cell (#1375; a last part past the cells as a
    /// step of its own tokens would).
    pub fn grid_router_miss(&self) -> Option<String> {
        let why = self.legion_router_miss()?;
        if router_cells::cell() == 0 {
            return Some(why);
        }
        let layers: Vec<usize> = self
            .weights
            .tensors()
            .filter_map(|t| {
                let name = t.name();
                let il = name
                    .strip_prefix("blk.")?
                    .strip_suffix(router_bf16::ROUTER)?;
                il.parse().ok()
            })
            .filter(|&il| il < self.hp.n_layer)
            .collect();
        if layers.is_empty() {
            return Some(why);
        }
        let cells_miss =
            layers
                .into_iter()
                .find_map(|il| match self.plain_weight(il, "ffn_gate_inp.weight") {
                    Some(w) if w.ty() == types::F32 || w.ty() == types::BF16 => None,
                    _ => Some(format!(
                        "layer {il}: the router is not a plain F32 or BF16 weight"
                    )),
                });
        cells_miss.map(|c| format!("{why}; {c}"))
    }

    /// The routers' BF16 copies ([`Self::router_bf16`]), made on first use.
    fn router_copies(&self) -> Option<&router_bf16::RouterBf16> {
        if !router_bf16::on() || !router_mv::device_supported() {
            return None;
        }
        self.router_bf16
            .get_or_init(|| {
                let names: Vec<String> = self
                    .weights
                    .tensors()
                    .chain(self.mtp.iter().flat_map(|m| m.tensors()))
                    .map(|t| t.name())
                    .filter(|n| n.starts_with("blk.") && n.ends_with(router_bf16::ROUTER))
                    .collect();
                let routers = names
                    .into_iter()
                    .filter_map(|n| self.w(&n).ok().map(|t| (n, t)));
                router_bf16::RouterBf16::build(routers)
            })
            .as_ref()
    }

    /// The weight pairs read as one matrix ([`joined`]), joined on first use.
    fn joined(&self) -> Option<&joined::Joined> {
        self.joined
            .get_or_init(|| {
                let get = |n: &str| {
                    self.weights
                        .get(n)
                        .or_else(|| self.mtp.as_ref().and_then(|m| m.get(n)))
                };
                let all = self
                    .weights
                    .tensors()
                    .chain(self.mtp.iter().flat_map(|m| m.tensors()));
                let j = joined::Joined::build(all, get, false);
                let count = |ty| {
                    let of = |j: &joined::Joined| j.tensors().filter(|t| t.ty() == ty).count();
                    j.as_ref().map_or(0, of)
                };
                let (small, prompt) = (count(types::F32), count(types::BF16));
                let merged = j.as_ref().map_or(0, |j| {
                    j.tensors().filter(|t| joined::quant_type(t.ty())).count()
                });
                tracing::info!(
                    "weight pairs read as one matrix: {small} by small steps, {prompt} by \
                     prompt steps, {merged} merged GGUF weights by decode steps"
                );
                j
            })
            .as_ref()
    }

    /// How many weight pairs small steps read as one matrix ([`joined`]; for tests).
    pub fn joined_pairs(&self) -> usize {
        self.joined().map_or(0, |j| j.tensors().count())
    }

    /// `--dense-fp8-prompt`'s joined runs of FP8 copies ([`dense_twins::Runs`]), joined on
    /// first use.
    fn dense_runs(&self) -> Option<&dense_twins::Runs> {
        self.dense_runs
            .get_or_init(|| {
                let r = dense_twins::Runs::build(self.hp.n_layer, |n| self.weights.get(n), false);
                tracing::info!(
                    "dense FP8 runs read as one matrix by prompt steps: {}",
                    r.as_ref().map_or(0, dense_twins::Runs::len)
                );
                r
            })
            .as_ref()
    }

    /// [`Self::lmm_joined_run`] for `--dense-fp8-prompt` (#1183): where the run's weights
    /// `names` are read as their FP8 copies `ws` in this step, one W8A8 GEMM of their joined
    /// copies (stored back to back, [`crate::hf::dense_fp8::RUNS`]) in prompt steps that join
    /// the BF16 run; `None` otherwise, and for runs with a member that has no copy (a DeltaNet
    /// layer's z: its copy then runs alone, alpha and beta as their BF16 pair).
    fn lmm_twin_run<'a>(
        &'a self,
        ctx: &'a Context,
        names: &[String],
        ws: &[Tensor<'a>],
        x: Tensor<'a>,
        n: i64,
    ) -> Option<Vec<Tensor<'a>>> {
        if !joined::takes_prompt(n)
            || !names
                .iter()
                .zip(ws)
                .all(|(m, &w)| self.linear.is_dense_twin(m, w))
        {
            return None;
        }
        let scales = names
            .iter()
            .map(|m| self.w(&linear::scale_name(m)?).ok())
            .collect::<Option<Vec<_>>>()?;
        let (codes, scale) = self.dense_runs()?.get(ws, &scales)?;
        let r = self
            .linear
            .mul_mat(ctx, &names[0], codes, Some(scale), None, x)
            .ok()?;
        let rows: Vec<i64> = ws.iter().map(|w| w.ne()[1]).collect();
        Some(joined::split_run(ctx, r, &rows))
    }

    /// Layer `il`'s `first @ x` and `second @ x` (a pair of [`joined::PAIRS`]) as one matmul,
    /// where the step is small enough and the two are joined ([`joined`]); `None` otherwise
    /// (then run [`Self::lmm`] for each). Plain matmuls only (no scale), with the members'
    /// precision hint (the joined pair's when both have the same).
    pub(crate) fn lmm_joined<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        first: &str,
        second: &str,
        x: Tensor<'a>,
    ) -> Option<(Tensor<'a>, Tensor<'a>)> {
        match self.lmm_joined_run(ctx, il, &[first, second], x)?[..] {
            [a, b] => Some((a, b)),
            _ => None,
        }
    }

    /// [`Self::lmm_joined`] for a pair or a longer run of [`joined::RUNS`] (`names` in storage
    /// order): each member's `w @ x` from one matmul, as row views of its result (rows of the
    /// joined height apart).
    pub(crate) fn lmm_joined_run<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        names: &[&str],
        x: Tensor<'a>,
    ) -> Option<Vec<Tensor<'a>>> {
        let n: i64 = x.ne()[1..].iter().product();
        let takes = joined::takes(n) || joined::takes_prompt(n) || joined::takes_quant(n);
        if !takes || x.ne()[1] != n || names.len() < 2 {
            return None;
        }
        let names: Vec<String> = names.iter().map(|m| format!("blk.{il}.{m}")).collect();
        // `--dense-fp8-prompt`: a run of FP8 copies.
        if x.ne()[1] > dense_twins::STEP_MAX_TOKENS {
            let ws = names
                .iter()
                .map(|m| self.w(m).ok())
                .collect::<Option<Vec<_>>>()?;
            if ws
                .iter()
                .zip(&names)
                .any(|(&w, m)| self.linear.is_dense_twin(m, w))
            {
                return self.lmm_twin_run(ctx, &names, &ws, x, n);
            }
        }
        let plain = |name: &String| {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            linear::scale_name(name).is_none_or(|s| self.w(&s).is_err())
                && self.w(&format!("{base}.input_scale")).is_err()
        };
        let a8 = |name: &String| self.linear.keeps_a8(name);
        if !names.iter().all(plain) || names.iter().any(|m| a8(m) != a8(&names[0])) {
            return None;
        }
        let ws = names
            .iter()
            .map(|m| self.w(m).ok())
            .collect::<Option<Vec<_>>>()?;
        if joined::quant_type(ws[0].ty()) {
            return self.mm_merged(ctx, &ws, x, Some(&names[0]));
        }
        let j = self.joined()?.get_run(&ws)?;
        if !joined::serves(j.ty(), n) {
            return None;
        }
        let r = if j.ty() == types::BF16 {
            // Prompt steps (#836): ggml's cuBLAS GEMM as each member's, on the step's shared
            // BF16 cast of `x` where one was made. GPUs with BF16 tensor cores only.
            if !crate::model::fp8::bf16_mma() {
                return None;
            }
            self.linear.mul_mat(ctx, &names[0], j, None, None, x).ok()?
        } else {
            let r = ctx.mul_mat(j, x);
            // As `Linear::mul_mat` marks each member's matmul (ggml-cuda reads the mark in its
            // quantized kernels only: F32 rows come out the same either way).
            self.linear.hint(ctx, &names[0], j, r);
            r
        };
        let rows: Vec<i64> = ws.iter().map(|w| w.ne()[1]).collect();
        Some(joined::split_run(ctx, r, &rows))
    }

    /// The weight a GGUF stored as one, which the loader opened as the parts `ws` (in order,
    /// views of its bytes), if it is one (#1228).
    pub(crate) fn merged_weight<'a>(&'a self, ws: &[Tensor<'a>]) -> Option<Tensor<'a>> {
        self.joined()?.get_run(ws)
    }

    /// `w @ x` for the parts `ws` of a merged GGUF weight ([`joined::MERGED`], quantized, in
    /// storage order) as one ggml matmul of the weight they were split from (#1228), as row views
    /// of its result: where the step is a decode step ([`joined::takes_quant`]) and each part's
    /// own matmul would run on ggml-cuda's vector kernel too (no Legion kernel takes it), which
    /// sums every row on its own: each view has the bits of that part's matmul. `hint`: the
    /// weight whose precision mark [`linear::Linear::mul_mat`] puts on the parts' matmuls
    /// (`None`: a plain `ctx.mul_mat`, as the hyper-connection mixers run). `None`: run each.
    pub(crate) fn mm_merged<'a>(
        &'a self,
        ctx: &'a Context,
        ws: &[Tensor<'a>],
        x: Tensor<'a>,
        hint: Option<&str>,
    ) -> Option<Vec<Tensor<'a>>> {
        let n = x.ne()[1];
        let ggml_route = |w: Tensor<'_>| {
            !(dense_mv::takes(w, x)
                || dense_mv::takes_small(&[w], x)
                || dense_mv::takes_wide_chain(w, x)
                || q8_head::takes_out(w, x)
                || crate::model::q8_mmq::takes(w, x)
                || q_small_m::takes(w, x)
                || crate::model::tu_mmq::takes(w, x)
                || crate::model::q40_mm::takes(w, x))
        };
        let fits = joined::takes_quant(n)
            && x.ty() == types::F32
            && x.ne()[2..] == [1, 1]
            && ws.len() >= 2
            && ws
                .iter()
                .all(|&w| joined::quant_type(w.ty()) && ggml_route(w));
        if !fits {
            return None;
        }
        let j = self.joined()?.get_run(ws)?;
        let r = ctx.mul_mat(j, x);
        if let Some(name) = hint {
            self.linear.hint(ctx, name, j, r);
        }
        let rows: Vec<i64> = ws.iter().map(|w| w.ne()[1]).collect();
        Some(joined::split_run(ctx, r, &rows))
    }

    /// Layer `il`'s BF16 projections `names` of `x` (2 to [`mvf_bf16::MAX_WEIGHTS`] plain
    /// weights: a DeltaNet layer's alpha and beta) in one [`mvf_bf16`] launch where the op
    /// takes them (#689): steps of 1-8 tokens, where [`Self::lmm`] runs each on ggml's
    /// `mul_mat_vec_f`, whose bits each result has. `None`: run [`Self::lmm`] for each.
    pub(crate) fn lmm_mvf<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        names: &[&str],
        x: Tensor<'a>,
    ) -> Option<Vec<Tensor<'a>>> {
        let ws = self.dense_weights(il, names)?;
        mvf_bf16::takes(&ws, x).then(|| mvf_bf16::mul_mat(ctx, &ws, x))
    }

    /// Layer `il`'s projections `names` of `x` (2 to [`dense_mv::MAX_WEIGHTS`] BF16 weights
    /// without scales) in one [`dense_mv`] launch, where the op takes them together
    /// ([`dense_mv::takes_all`]): decode steps of an NVFP4 checkpoint's DeltaNet `qkv` and `z`,
    /// or attention Q, K and V (#836). Q8_0 weights of 1-8 tokens on a V100 take one
    /// [`q8_group`] op instead (where [`q8_group::part`] runs): the input quantized once for all of them, ggml's mmvq bits
    /// (#819); a DeltaNet layer's qkv and z one [`q8_group::mul_mat_each`] node each. Each result has the bits [`Self::lmm`] gives it. `None`: run [`Self::lmm`] (or
    /// [`Self::lmm_q`]) for each.
    pub(crate) fn lmm_dense<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        names: &[&str],
        x: Tensor<'a>,
    ) -> Option<Vec<Tensor<'a>>> {
        let ws = self.dense_weights(il, names)?;
        if dense_mv::takes_all(&ws, x) {
            return Some(dense_mv::mul_mat(ctx, &ws, x));
        }
        // 17-48 tokens (verify steps of 2-5 sequences): wide chains of the same order, e.g. a
        // DeltaNet layer's qkv and z, in one launch (#836); the same bits as one launch each.
        if dense_mv::takes_wide_chains(&ws, x) {
            return Some(dense_mv::mul_mat_wide_chains(ctx, &ws, x));
        }
        let part = match (names[0], ws.len()) {
            ("attn_qkv.weight", 2) => q8_group::PART_DELTA,
            ("attn_qkv.weight", _) => q8_group::PART_DELTA_AB,
            _ => q8_group::PART_ATTN,
        };
        let arch = self.hp.arch.name();
        if !q8_group::part(arch, part) {
            return None;
        }
        // A DeltaNet layer's qkv and z: one node each where the input's Q8_1 blocks are a node
        // already, laid out as ggml's two matmuls (z is read late, by the gated norm); the
        // grouped node only under `--q8-group` (it moves ggml-cuda's layout-dependent fusions).
        if part == q8_group::PART_DELTA {
            if q8_group::takes_each(ctx, &ws, x) {
                return Some(q8_group::mul_mat_each(ctx, &ws, x));
            }
            if q8_group::mode() != q8_group::Mode::All {
                return None;
            }
        }
        q8_group::takes(&ws, x).then(|| q8_group::mul_mat(ctx, &ws, x))
    }

    /// Layer `il`'s weights `names` (2 or more), if every one is a plain weight (no scales) that
    /// [`Self::lmm`] would run as is: [`Self::lmm_dense`]'s candidates.
    fn dense_weights(&self, il: usize, names: &[&str]) -> Option<Vec<Tensor<'_>>> {
        if names.len() < 2 {
            return None;
        }
        let mut ws = Vec::with_capacity(names.len());
        for name in names {
            let name = format!("blk.{il}.{name}");
            let base = name.strip_suffix(".weight").unwrap_or(&name);
            let plain = linear::scale_name(&name).is_none_or(|s| self.w(&s).is_err())
                && self.w(&format!("{base}.input_scale")).is_err();
            if !plain {
                return None;
            }
            ws.push(self.w(&name).ok()?);
        }
        Some(ws)
    }

    /// `mul(rms_norm(x, eps), w)`. In prompt steps of dense models on a GPU with BF16 tensor
    /// cores, the matmuls that read it as BF16 get it from one op with the same bits
    /// ([`fused::rms_norm_bf16`]); the F32 rows are computed only if anything else reads them.
    /// MoE models keep ggml's ops (their graph layout decides ggml-cuda's MoE fusions, #410).
    pub(crate) fn norm_mul<'a>(
        &'a self,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        w: Tensor<'a>,
    ) -> Tensor<'a> {
        self.norm_mul_with(pass, x, w, false)
    }

    /// [`Self::norm_mul`] for a norm that both BF16 and FP8 matmuls read (`both`, e.g. a gated
    /// DeltaNet layer's input: its beta / alpha projections in BF16, the rest in FP8): with
    /// `--fp8-act a8-dynamic`, the BF16 rows and the FP8 codes come from one op
    /// ([`fp8_act::rms_norm_bf16`]), with the same bits as the two ops.
    pub(crate) fn norm_mul_with<'a>(
        &'a self,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        w: Tensor<'a>,
        both: bool,
    ) -> Tensor<'a> {
        let (ctx, eps) = (pass.ctx, self.hp.rms_eps);
        let h = ctx.mul(ctx.rms_norm(x, eps), w);
        let plain = !pass.tap.on && !self.hp.moe;
        let bf16 = plain && fused::rms_norm_bf16_fits(x, w);
        // `--fp8-act a8-dynamic` prefill: the FP8 matmuls' per-token codes from one op too.
        let fp8 = plain && self.linear.dynamic_batch(x.ne()[1]) && fp8_act::rms_norm_fits(x, w);
        if both && bf16 && fp8 && fp8_act::rms_norm_bf16_fits(x, w) {
            let (q, b) = fp8_act::rms_norm_bf16(ctx, x, w, eps);
            ctx.set_shared_cast(h, types::BF16, b);
            fp8_act::share(ctx, h, q);
            return h;
        }
        if bf16 {
            ctx.set_shared_cast(h, types::BF16, fused::rms_norm_bf16(ctx, x, w, eps));
        }
        if fp8 {
            fp8_act::share(ctx, h, fp8_act::rms_norm(ctx, x, w, eps));
        }
        h
    }

    /// Whether the norm [`Self::norm_mul_with`] would build for `x` (`[k, n]`, or a tensor of
    /// its shape and type) and `w` can be computed instead by the finish of the tensor-parallel
    /// sum that makes `x` ([`crate::tp_net::Norm`], #1133): over machines, with the norm's FP8
    /// codes from one op (`--fp8-act a8-dynamic` prefill) and `reader` (layer `il`'s weight that
    /// reads the norm) reading them. `Some(bf16)`: the finish computes the codes, and with
    /// `bf16` the BF16 rows too (what `norm_mul_with` computes in one op with them); then
    /// [`Self::norm_mul_folded`] builds the norm on the finish's outputs, with the same bits.
    /// `LEGION_DEBUG_TP_SUM_NORM=0` keeps the separate ops.
    pub(crate) fn norm_fold(
        &self,
        pass: &Pass<'_>,
        x: Tensor<'_>,
        w: Tensor<'_>,
        both: bool,
        (il, reader): (usize, &str),
    ) -> Option<bool> {
        let n = x.ne()[1];
        let plain = !pass.tap.on && !self.hp.moe;
        if !sum_norm_on() || self.tp_net_comm().is_none() || !plain {
            return None;
        }
        if !self.linear.dynamic_batch(n) || !fp8_act::rms_norm_fits(x, w) {
            return None;
        }
        let name = format!("blk.{il}.{reader}");
        let base = name.strip_suffix(".weight").unwrap_or(&name);
        let has_input_scale = self.w(&format!("{base}.input_scale")).is_ok();
        let rw = self.w(&name).ok()?;
        if !self.linear.reads_dynamic(&name, rw, has_input_scale, n) {
            return None;
        }
        let bf16 = fused::rms_norm_bf16_fits(x, w);
        Some(both && bf16 && fp8_act::rms_norm_bf16_fits(x, w))
    }

    /// [`Self::norm_mul_with`] of `y` (the sums of a finish that computed the norm,
    /// [`Self::norm_fold`]): `mul(rms_norm(y, eps), w)` with the finish's packed FP8 codes `q`
    /// and BF16 rows `b` shared as `norm_mul_with` shares its ops' (without `b`, the BF16 rows
    /// as there: their own op, run if a BF16 matmul reads them).
    pub(crate) fn norm_mul_folded<'a>(
        &'a self,
        pass: &Pass<'a>,
        y: Tensor<'a>,
        w: Tensor<'a>,
        q: Tensor<'a>,
        b: Option<Tensor<'a>>,
    ) -> Tensor<'a> {
        let (ctx, eps) = (pass.ctx, self.hp.rms_eps);
        let h = ctx.mul(ctx.rms_norm(y, eps), w);
        match b {
            Some(b) => ctx.set_shared_cast(h, types::BF16, b),
            None if fused::rms_norm_bf16_fits(y, w) => {
                ctx.set_shared_cast(h, types::BF16, fused::rms_norm_bf16(ctx, y, w, eps));
            }
            None => {}
        }
        fp8_act::share(ctx, h, q);
        h
    }

    pub(crate) fn lw(&self, il: usize, name: &str) -> Result<Tensor<'_>, ModelError> {
        self.w(&format!("blk.{il}.{name}"))
    }

    /// Whether layer `il`'s projection `name` of `x` is a `--dense-fp8-prompt` GEMM in this
    /// step ([`linear::Linear::twin_prompt_reads`]): its input's per-token FP8 codes may come
    /// from the op that makes it.
    fn twin_prompt_reads(&self, il: usize, name: &str, x: Tensor<'_>) -> bool {
        let name = format!("blk.{il}.{name}");
        self.w(&name)
            .is_ok_and(|w| self.linear.twin_prompt_reads(&name, w, x))
    }

    /// `name @ x` as llama.cpp's `build_lora_mm` runs it: with the weight's `.scale` and NVFP4
    /// precision hints (see [`linear`]).
    pub(crate) fn mm<'a>(
        &'a self,
        ctx: &'a Context,
        name: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let w = self.w(name)?;
        let scale = linear::scale_name(name).and_then(|s| self.w(&s).ok());
        let input_scale = name
            .strip_suffix(".weight")
            .and_then(|b| self.w(&format!("{b}.input_scale")).ok());
        self.linear.mul_mat(ctx, name, w, scale, input_scale, x)
    }

    /// Whether a greedy step's head may run as two shares of the vocabulary on the two ranks
    /// of tensor parallelism ([`head_split`], `--tp-head-split`): an architecture whose split
    /// head was shown to keep the text ([`Arch::head_splits`]), with the core's head as a
    /// plain matmul of `output.weight` (or of `token_embd.weight` for a head tied to the
    /// embeddings, as the head is built) (no scale, no FP8 activation scale) in one GPU's
    /// memory, and a vocabulary that splits ([`head_split::vocab_fits`]).
    pub(crate) fn head_splits(&self) -> bool {
        let (name, input_scale) = match self.w("output.weight") {
            Ok(_) => ("output.weight", "output.input_scale"),
            Err(_) => ("token_embd.weight", "token_embd.input_scale"),
        };
        let Ok(w) = self.w(name) else {
            return false;
        };
        self.hp.arch.head_splits()
            && self.hp.arch.head_splits_type(w.ty())
            && crate::model::cluster_select::on_cuda()
            && !w.is_meta()
            && !w.is_host()
            && w.ne()[2] == 1
            && w.ne()[1] == self.hp.n_vocab
            && head_split::vocab_fits(w.ne()[1] as usize)
            && linear::scale_name(name).is_none_or(|s| self.w(&s).is_err())
            && self.w(input_scale).is_err()
    }

    /// Whether the LM head `name` (`w`) for `x` runs on [`head_mm`]: [`head_mm::takes`], and
    /// [`Self::mm`] would be a plain matmul of it (no scale, no FP8 activation scale).
    fn head_mm_takes(&self, name: &str, w: Tensor<'_>, x: Tensor<'_>) -> bool {
        head_mm::takes(w, x)
            && linear::scale_name(name).is_none_or(|s| self.w(&s).is_err())
            && name
                .strip_suffix(".weight")
                .is_none_or(|b| self.w(&format!("{b}.input_scale")).is_err())
    }

    /// [`Self::mm`] over the first `rows` rows of `name` only (an MTP head drafting over part
    /// of the vocabulary), or `None` where that cannot be: a scale that is neither per tensor
    /// nor per row ([`linear::first_rows_scale`]).
    pub(crate) fn mm_rows<'a>(
        &'a self,
        ctx: &'a Context,
        name: &str,
        rows: i64,
        x: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let w = self.w(name)?;
        if rows >= w.ne()[1] {
            return Ok(None);
        }
        let scale = match linear::scale_name(name).and_then(|s| self.w(&s).ok()) {
            Some(s) => match linear::first_rows_scale(ctx, s, w.ne()[1], rows) {
                Some(s) => Some(s),
                None => return Ok(None),
            },
            None => None,
        };
        let input_scale = name
            .strip_suffix(".weight")
            .and_then(|b| self.w(&format!("{b}.input_scale")).ok());
        let part = ctx.view_2d(w, [w.ne()[0], rows], w.nb()[1], 0);
        Ok(Some(self.linear.mul_mat(
            ctx,
            name,
            part,
            scale,
            input_scale,
            x,
        )?))
    }

    /// [`Self::mm`] for the weight `name` of layer `il`.
    pub(crate) fn lmm<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.mm(ctx, &format!("blk.{il}.{name}"), x)
    }

    /// [`Self::lmm`] of the attention output `o` (F32 `[d × n_head, n]`): where the weight runs
    /// the Q4_0 prompt op ([`crate::model::q40_mm`]) and `o` is one paged attention node's
    /// output ([`paged::attention_quant`]), the matmul over the quantization the attention
    /// writes, the same output without the F32 tensor and the matmul's quantization pass over it
    /// (#1161). With `quant` false (something else reads `o`), and elsewhere: [`Self::lmm`].
    pub(crate) fn lmm_attn_out<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        o: Tensor<'a>,
        quant: bool,
    ) -> Result<Tensor<'a>, ModelError> {
        let full = format!("blk.{il}.{name}");
        let w = self.w(&full)?;
        let scale = linear::scale_name(&full).and_then(|s| self.w(&s).ok());
        if quant
            && self
                .linear
                .q40_takes(&full, w, scale, (o.ty(), o.ne(), o.nb()))
            && let Some(xq) = paged::attention_quant(ctx, o)
        {
            return Ok(crate::model::q40_mm::mul_mat_q(ctx, w, xq, o.ne()[1]));
        }
        self.lmm(ctx, il, name, o)
    }

    /// [`Self::lmm`] plus `res` (ggml's `add(.., res)`), the add in the matmul's epilogue where
    /// [`linear::Linear::mul_mat_add`] fuses it; just [`Self::lmm`] without `res`.
    pub(crate) fn lmm_add<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
        res: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        let Some(res) = res else {
            return self.lmm(ctx, il, name, x);
        };
        let name = format!("blk.{il}.{name}");
        let w = self.w(&name)?;
        let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
        let input_scale = name
            .strip_suffix(".weight")
            .and_then(|b| self.w(&format!("{b}.input_scale")).ok());
        self.linear
            .mul_mat_add(ctx, &name, w, scale, input_scale, x, res)
    }

    /// [`Self::lmm`] of `x · sigmoid(g)` (`k` values for each of `n` tokens) with the gate and
    /// the matmul's quantization as one op ([`gate_q8`], ggml's bytes) where it fits: a Q8_0
    /// weight without a scale on a GB10 prompt step. With `norm`, `x` is normed first
    /// (`mul(rms_norm(x), w)`) in the same op, and it must fit too. `None`: build ggml's ops.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lmm_gated<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
        g: Tensor<'a>,
        norm: Option<gate_q8::Norm<'a>>,
        n: i64,
    ) -> Option<Tensor<'a>> {
        let name = format!("blk.{il}.{name}");
        let w = self.w(&name).ok()?;
        let plain = linear::scale_name(&name).is_none_or(|s| self.w(&s).is_err());
        let norm_ok = norm.is_none_or(|m| gate_q8::norm_fits(x, m.w));
        (plain && norm_ok && gate_q8::fits(w, x, g, n))
            .then(|| gate_q8::mul_mat(ctx, w, x, g, norm, n))
    }

    /// Layer `il`'s Q8_0 weight `name` if [`shared_q8::Shared::mul_mat`] takes it for `n`
    /// tokens: no separate scale, and a weight and step [`mmq_preq::fits`].
    fn shared_weight(&self, il: usize, name: &str, n: i64) -> Option<Tensor<'_>> {
        self.plain_weight(il, name)
            .filter(|&w| mmq_preq::fits(w, n))
    }

    /// Layer `il`'s weight `name` if it has no separate scale ([`Self::lmm`] runs it as is).
    fn plain_weight(&self, il: usize, name: &str) -> Option<Tensor<'_>> {
        let name = format!("blk.{il}.{name}");
        let w = self.w(&name).ok()?;
        let plain = linear::scale_name(&name).is_none_or(|s| self.w(&s).is_err());
        plain.then_some(w)
    }

    /// `x` quantized once for those of layer `il`'s projections `names` that read it on MMQ
    /// ([`shared_q8`]), where at least [`shared_q8::MIN_USERS`] of them do and nothing taps the
    /// step; `None`: each matmul quantizes on its own (ggml's path).
    pub(crate) fn share_q8<'a>(
        &'a self,
        ctx: &'a Context,
        tap: bool,
        il: usize,
        names: &[&str],
        x: Tensor<'a>,
    ) -> Option<shared_q8::Shared<'a>> {
        self.share_bf16(ctx, tap, il, names, x);
        if tap {
            return None;
        }
        // Steps of 9-255 tokens on a GB10: one quantization in a scratch buffer (#836).
        if shared_q8::small::takes_input(x) {
            let users = names
                .iter()
                .filter_map(|name| self.plain_weight(il, name))
                .filter(|&w| shared_q8::small::takes_weight(w, x))
                .count();
            return (users >= shared_q8::MIN_USERS).then(|| shared_q8::small(x));
        }
        if !shared_q8::input_fits(x) {
            return None;
        }
        let (k, n) = (x.ne()[0], x.ne()[1]);
        let users = names
            .iter()
            .filter_map(|name| self.shared_weight(il, name, n))
            .filter(|w| w.ne()[0] == k)
            .count();
        (users >= shared_q8::MIN_USERS).then(|| shared_q8::quantize(ctx, x))
    }

    /// One BF16 cast of `x` for those of layer `il`'s projections `names` that are BF16 weights
    /// read on cuBLAS (the NVFP4 checkpoints' DeltaNet, attention and shared-expert projections,
    /// #469), where at least two of them read it in a prompt chunk of [`SHARE_BF16_MIN_N`]+
    /// tokens and nothing taps the step: [`Context::cast_shared`], which their
    /// [`linear::Linear::mul_mat`] then takes instead of ggml-cuda converting `x` once per matmul.
    /// ggml-cuda rounds `x` with the cast's `__float2bfloat16` and runs the same GEMM on it, so
    /// the results have the same bits. Other matmuls of `x` (a reshape of it too, the NVFP4
    /// experts' input) share the cast.
    fn share_bf16<'a>(
        &'a self,
        ctx: &'a Context,
        tap: bool,
        il: usize,
        names: &[&str],
        x: Tensor<'a>,
    ) {
        if tap || x.ne()[1] < SHARE_BF16_MIN_N {
            return;
        }
        let users = names
            .iter()
            .filter_map(|name| self.w(&format!("blk.{il}.{name}")).ok())
            .filter(|&w| linear::bf16_join_fits(w, x))
            .count();
        if users >= 2 {
            let _ = ctx.cast_shared(x, types::BF16);
        }
    }

    /// [`Self::lmm`] of `x`, from its shared quantization `q` ([`Self::share_q8`]) where it
    /// takes the weight.
    pub(crate) fn lmm_q<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
        q: Option<shared_q8::Shared<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        if let Some(q) = q
            && let Some(w) = self.plain_weight(il, name)
            && q.takes(w)
        {
            return Ok(q.mul_mat(ctx, w));
        }
        self.lmm(ctx, il, name, x)
    }

    /// The expert matmul of layer `il`'s `name`, with per-expert scales (`build_lora_mm_id`).
    pub(crate) fn lmm_id<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
        ids: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let name = format!("blk.{il}.{name}");
        let w = self.w(&name)?;
        let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
        self.linear.mul_mat_id(ctx, &name, w, scale, x, ids)
    }

    /// Layer `il`'s routed gate and up matmuls of `x` and their SwiGLU on
    /// [`nvfp4_once::swiglu_id`] (`--nvfp4-once`, #836; one-token steps #1241), when it takes
    /// them.
    fn once_glu<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        x: Tensor<'a>,
        ids: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let weight = |name: &str| -> Result<_, ModelError> {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            Ok((self.w(&name)?, scale))
        };
        let (gate, up) = (
            weight("ffn_gate_exps.weight")?,
            weight("ffn_up_exps.weight")?,
        );
        Ok(nvfp4_once::glu_usable(gate, up, x, ids)
            .then(|| nvfp4_once::swiglu_id(ctx, gate, up, x, ids)))
    }

    /// An empty decode state for up to `max_ctx` tokens, in buffers of `buft` (use the
    /// buffer type of the backend that will run [`Self::forward`]).
    pub fn new_state(&self, buft: BufferType, max_ctx: usize) -> Result<SeqState, ModelError> {
        Ok(SeqState::new(&self.hp, buft, max_ctx)?)
    }

    /// Runs `tokens` at positions `state.n_past()..`: appends their K/V to the cache, advances
    /// the recurrent state and returns logits, for the last token or (`all_logits`) for every
    /// one (`[n_tokens][n_vocab]`). Use it for prefill (the whole prompt) and decode (one token).
    ///
    /// `alloc` holds the compute allocator between calls so its buffer is reused; pass the
    /// same one every step (`None` the first time).
    pub fn forward(
        &self,
        backend: &mut Backend,
        alloc: &mut Option<ComputeAllocator>,
        state: &mut SeqState,
        tokens: &[u32],
        all_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        Ok(self
            .run(backend, alloc, state, tokens, false, all_logits)?
            .0)
    }

    /// Runs `tokens` as one prompt from an empty state and returns the last token's logits.
    pub fn prompt_logits(
        &self,
        backend: &mut Backend,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        Ok(self.run_prompt(backend, tokens, false, false)?.0)
    }

    /// Like [`Self::prompt_logits`], but the logits of every position, `[n_tokens][n_vocab]`.
    pub fn prompt_logits_all(
        &self,
        backend: &mut Backend,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        Ok(self.run_prompt(backend, tokens, false, true)?.0)
    }

    /// Like [`Self::prompt_logits`], plus the main per-layer intermediates in full, named as in
    /// llama.cpp's eval callback, for comparing against it element by element.
    /// Logits are for every position, as in [`Self::prompt_logits_all`].
    pub fn prompt_trace(&self, backend: &mut Backend, tokens: &[u32]) -> Result<Trace, ModelError> {
        self.run_prompt(backend, tokens, true, true)
    }

    fn run_prompt(
        &self,
        backend: &mut Backend,
        tokens: &[u32],
        trace: bool,
        all_logits: bool,
    ) -> Result<Trace, ModelError> {
        let mut state = self.new_state(backend.buffer_type(), tokens.len())?;
        self.run(backend, &mut None, &mut state, tokens, trace, all_logits)
    }

    fn run(
        &self,
        backend: &mut Backend,
        alloc: &mut Option<ComputeAllocator>,
        state: &mut SeqState,
        tokens: &[u32],
        trace: bool,
        all_logits: bool,
    ) -> Result<Trace, ModelError> {
        assert!(!tokens.is_empty(), "empty batch");
        let n_past = state.n_past();
        if n_past + tokens.len() > state.max_ctx() {
            return Err(ModelError::ContextFull {
                needed: n_past + tokens.len(),
                max_ctx: state.max_ctx(),
            });
        }
        let groups = [Group {
            slot: 0,
            seqs: vec![SeqInput {
                tokens,
                n_past,
                blocks: &state.blocks,
                ring: 0,
                logits: if all_logits {
                    Logits::All
                } else {
                    Logits::Last
                },
                media: None,
            }],
            verify: false,
        }];
        let table = self
            .paged_for(&state.kv, &groups)
            .then_some(state.blocks.len());
        let shape = batch_shape(&groups, table, Some(&*self.hp.arch));
        let ctx = Context::new(GRAPH_SIZE, GRAPH_SIZE);
        let opts = StepOpts::default();
        let (graph, inputs, taps) = self.build(&ctx, &state.kv, &state.rec, opts, &shape, trace)?;
        let allocator = alloc
            .take()
            .unwrap_or_else(|| ComputeAllocator::new(backend.buffer_type()));
        ctx.alloc_graph(&graph, allocator)?;
        inputs.fill(&groups, &shape);
        self.fill_extra(
            &inputs,
            &groups,
            &shape,
            &state.rec,
            &state.kv,
            None,
            &mut SetNow,
        );
        backend.compute(&graph)?;
        let traced = taps
            .into_iter()
            .map(|(name, t)| TracedTensor {
                name,
                ne: t.ne(),
                data: if t.ty() == types::I32 {
                    t.to_i32().into_iter().map(|v| v as f32).collect()
                } else {
                    t.to_f32()
                },
            })
            .collect();
        let logits = inputs.output(&groups, self.hp.n_vocab as usize).flat();
        *alloc = ctx.into_allocator();
        state.advance(tokens.len());
        Ok((logits, traced))
    }

    /// A step's input tensors for `shape` in `ctx` (allocated with the graph, filled after
    /// it). `extras`: the architecture's per-layer-embedding rows, per-group inputs and slot
    /// ids (an MTP pass has none).
    pub(crate) fn new_inputs<'a>(
        &self,
        ctx: &'a Context,
        shape: &[GroupShape],
        extras: bool,
    ) -> Inputs<'a> {
        self.stage_inputs(ctx, shape, extras, 0..self.hp.n_layer)
    }

    /// [`Self::new_inputs`] for a pipeline stage running `layers`: the per-layer-embedding
    /// rows only if it has that layer, and the incoming residual unless it is the first.
    pub(crate) fn stage_inputs<'a>(
        &self,
        ctx: &'a Context,
        shape: &[GroupShape],
        extras: bool,
        layers: std::ops::Range<usize>,
    ) -> Inputs<'a> {
        let hp = &self.hp;
        let n: i64 = shape.iter().map(|g| g.tokens() as i64).sum();
        let n_out: i64 = shape.iter().map(|g| g.out_rows() as i64).sum();
        // The compute allocator gives inputs memory of their own; filled after it ran.
        let input = |ty, ne: &[i64], name: &str| ctx.new_tensor(ty, ne).named(name).as_input();
        Inputs {
            tokens: input(types::I32, &[n], "tokens"),
            pos: input(types::I32, &[4 * n], "pos"),
            cells: input(types::I32, &[n], "kv_cells"),
            out_rows: (n_out > 0 && n_out < n).then(|| input(types::I32, &[n_out], "out_rows")),
            ring_cells: shape
                .iter()
                .any(|g| g.ring > 0)
                .then(|| input(types::I32, &[n], "kv_ring_cells")),
            attn: shape
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let ns = g.n_seqs as i64;
                    if g.table > 0 {
                        // Sized for the widest heads and the most decode splits (the fewest
                        // kv heads) of any layer; every layer's launch fits in it.
                        let dims: Vec<(i64, i64)> = (0..hp.n_layer)
                            .filter(|&il| hp.is_attention(il))
                            .map(|il| hp.kv_dims(il))
                            .collect();
                        let d = dims.iter().map(|x| x.0).max().unwrap_or(hp.head_dim);
                        let min_kv = dims.iter().map(|x| x.1).min().unwrap_or(hp.n_head_kv);
                        // A verify step's rows split over the key blocks (sm_70 / sm_75).
                        let wmma =
                            paged::wmma_split_len(&dims, hp.n_head, g.n_tok, g.n_seqs, g.table);
                        let scratch = if self.kv_stage_blocks > 0 && g.n_tok > 1 {
                            let n = paged::tier_scratch_len(
                                hp.n_head as usize,
                                g.n_tok,
                                g.n_seqs,
                                g.table,
                                self.kv_stage_blocks,
                            );
                            [n.max(wmma) as i64, 1, 1, 1]
                        } else if wmma > 0 {
                            [wmma as i64, 1, 1, 1]
                        } else if let Some(ne) =
                            paged::fixed_split_shape(d, hp.n_head, g.n_tok, g.n_seqs, g.table)
                        {
                            // A verify step split over the keys at fixed places (sm_80+).
                            ne
                        } else {
                            paged::scratch_shape(d, hp.n_head, min_kv, g.n_tok, g.n_seqs)
                        };
                        AttnInputs::Paged {
                            table: input(
                                types::I32,
                                &[g.table as i64, ns],
                                &format!("kv_table-{i}"),
                            ),
                            n_past: input(
                                types::I32,
                                &[ns + if g.spans { g.n_tok as i64 * ns } else { 0 }],
                                &format!("kv_n_past-{i}"),
                            ),
                            scratch: input(types::F32, &scratch, &format!("attn_scratch-{i}")),
                            ring: (g.ring > 0).then(|| {
                                input(types::I32, &[g.ring as i64, ns], &format!("kv_ring-{i}"))
                            }),
                        }
                    } else {
                        let window = self.swa_window();
                        // With rings the sliding layers' mask is its own tensor.
                        let halves = if window > 0 && g.ring == 0 { 2 } else { 1 };
                        // One entry per block, or per cell (`Self::set_cell_gather`); none
                        // read in place from slots (a placeholder).
                        let blocks = if !g.kv_slots.is_empty() {
                            1
                        } else if self.cell_gather {
                            (g.n_kv * g.n_seqs) as i64
                        } else {
                            (g.n_kv / KV_BLOCK * g.n_seqs) as i64
                        };
                        // The sliding layers read their window only when they gather cells.
                        let n_swa = if self.cell_gather {
                            swa_span(g.n_kv, g.n_tok, window)
                        } else {
                            g.n_kv
                        };
                        let ring_entries = if self.cell_gather {
                            (n_swa * g.n_seqs) as i64
                        } else {
                            blocks
                        };
                        AttnInputs::Gather {
                            mask: input(
                                types::F32,
                                &[g.n_kv as i64, g.n_tok as i64, 1, ns * halves],
                                &format!("kq_mask-{i}"),
                            ),
                            blocks: input(types::I32, &[blocks], &format!("kv_blocks-{i}")),
                            ring: (g.ring > 0).then(|| {
                                input(types::I32, &[ring_entries], &format!("kv_ring_blocks-{i}"))
                            }),
                            swa: (g.ring > 0).then(|| {
                                input(
                                    types::F32,
                                    &[n_swa as i64, g.n_tok as i64, 1, ns],
                                    &format!("kq_mask_swa-{i}"),
                                )
                            }),
                        }
                    }
                })
                .collect(),
            logits: None,
            argmax: None,
            hidden: Vec::new(),
            res_in: (layers.start > 0).then(|| {
                let width = hp.n_embd * hp.arch.residual_streams();
                input(types::F32, &[width, n], "res_in")
            }),
            res_out: None,
            img: {
                let n_img: i64 = shape.iter().map(|g| g.img as i64).sum();
                (layers.start == 0 && n_img > 0).then(|| {
                    (
                        input(types::F32, &[hp.n_embd, n_img], "img_rows"),
                        input(types::I32, &[n_img], "img_idx"),
                    )
                })
            },
            ple: {
                let w = hp.arch.token_rows(hp, &layers);
                (extras && w > 0).then(|| input(types::F32, &[w, n], "ple_rows"))
            },
            group: if extras && hp.arch.group_inputs_len() > 0 {
                shape
                    .iter()
                    .enumerate()
                    .map(|(i, g)| hp.arch.group_inputs(ctx, g, i))
                    .collect()
            } else {
                Vec::new()
            },
            seq_ids: (extras && hp.arch.slot_ids()).then(|| {
                let most = shape.iter().map(|g| g.n_seqs).max().unwrap_or(1);
                input(types::I32, &[most as i64], "seq_ids")
            }),
            swa: self.swa_window(),
            exclusive: false,
        }
    }

    /// The sliding window of the model's sliding-window layers, 0 for none.
    pub fn swa_window(&self) -> usize {
        self.hp.arch.swa_window()
    }

    /// Fills the architecture's inputs of a step (after [`Inputs::fill`]; see
    /// [`Arch::fill_inputs`]) through `sink`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_extra(
        &self,
        inputs: &Inputs<'_>,
        groups: &[Group<'_>],
        shape: &[GroupShape],
        rec: &StatePool,
        kv: &KvPool,
        spec: Option<&SpecPool>,
        sink: &mut dyn InputSink,
    ) {
        self.hp
            .arch
            .fill_inputs(self, inputs, groups, shape, rec, kv, spec, sink);
    }

    /// Builds the graph of one batch step of `shape` in `ctx` (not yet allocated). Also returns
    /// the traced intermediates when `trace` is set.
    #[allow(clippy::type_complexity)]
    fn build<'a>(
        &'a self,
        ctx: &'a Context,
        kv: &'a KvPool,
        rec: &'a StatePool,
        opts: StepOpts<'a>,
        shape: &'a [GroupShape],
        trace: bool,
    ) -> Result<(Graph<'a>, Inputs<'a>, Vec<(String, Tensor<'a>)>), ModelError> {
        self.build_stage(ctx, kv, rec, opts, shape, trace, 0..self.hp.n_layer)
    }

    /// [`Self::build`] for one pipeline stage: the layers `layers` only, from the token
    /// embeddings (the first stage) or the incoming residual ([`Inputs::res_in`]), to the
    /// logits (the last stage) or the outgoing residual ([`Inputs::res_out`]). The pools
    /// hold the stage's layers.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn build_stage<'a>(
        &'a self,
        ctx: &'a Context,
        kv: &'a KvPool,
        rec: &'a StatePool,
        opts: StepOpts<'a>,
        shape: &'a [GroupShape],
        trace: bool,
        layers: std::ops::Range<usize>,
    ) -> Result<(Graph<'a>, Inputs<'a>, Vec<(String, Tensor<'a>)>), ModelError> {
        if shape.first().is_some_and(|g| g.par) {
            return self.glm_par_stage(ctx, kv, rec, opts.spec, opts.hidden, shape, opts.par_rank);
        }
        let hp = &self.hp;
        let n: i64 = shape.iter().map(|g| g.tokens() as i64).sum();
        // `--dense-fp8`: decode and verify steps read the FP8 copies, until the graph is built
        // (prompt rows keep BF16 without `--dense-fp8-prompt`).
        let prompt_rows = dense_twins::prompt_rows(shape.iter().map(|g| (g.n_tok, g.verify)));
        let _twins = self.dense_twins.step(n, prompt_rows);
        let last = layers.end == hp.n_layer;
        let n_out: i64 = if last {
            shape.iter().map(|g| g.out_rows() as i64).sum()
        } else {
            0
        };
        assert!(n > 0, "empty batch");
        assert!(layers.start < layers.end && layers.end <= hp.n_layer);

        let mut inputs = self.stage_inputs(ctx, shape, true, layers.clone());
        assert!(
            opts.spec.is_some() || shape.iter().all(|g| !g.verify),
            "a verify group needs the replay pool (Executor::enable_spec)"
        );

        let pass = Pass {
            ctx,
            graph: std::cell::RefCell::new(ctx.new_graph(graph_size(shape.len()))),
            tap: Tap {
                ctx,
                on: trace,
                taps: Default::default(),
            },
            kv,
            rec,
            saved: opts.saved,
            spec: opts.spec,
            shape,
            pos: inputs.pos,
            cells: inputs.cells,
            ring_cells: inputs.ring_cells,
            attn: inputs.attn.clone(),
            out_rows: inputs.out_rows,
            ple: inputs.ple,
            group: inputs.group.clone(),
            seq_ids: inputs.seq_ids,
            n,
            exclusive: false,
            split: None,
            mtp: opts.mtp,
            kv_mirror: std::cell::RefCell::new(None),
        };
        let arch = &hp.arch;
        let x = match inputs.res_in {
            Some(r) => r,
            None => {
                let x = match arch.embed_tokens(self, ctx, inputs.tokens)? {
                    Some(x) => x,
                    None => arch.embed(
                        self,
                        ctx,
                        ctx.get_rows(self.w("token_embd.weight")?, inputs.tokens),
                    ),
                };
                // Image tokens take their vision rows instead ([`Media`]); an embedding that
                // is already a token's residual streams (`[e, hc, n]`, GLM-5.3-Flash) takes
                // them in every stream, as its tokens' rows are.
                match inputs.img {
                    Some((rows, idx)) if x.ne()[1] * x.ne()[2] != n => {
                        let [e, hc, nt, _] = x.ne();
                        let k = rows.ne()[1];
                        let r = ctx.repeat_4d(ctx.reshape_3d(rows, e, 1, k), [e, hc, k, 1]);
                        let x = ctx.set_rows(
                            ctx.reshape_2d(x, e * hc, nt),
                            ctx.reshape_2d(r, e * hc, k),
                            idx,
                        );
                        ctx.reshape_3d(x, e, hc, nt)
                    }
                    Some((rows, idx)) => ctx.set_rows(x, rows, idx),
                    None => x,
                }
            }
        };
        let (x, mut hidden) = arch.layers(self, &pass, x, opts.hidden, layers.clone())?;
        // Some architectures' MTP heads read the last layer's output after the final norm
        // (llama.cpp's `h_nextn`), so that is what a capture of the last layer returns; logits
        // reuse it.
        let mut final_norm = None;
        let normed = arch.capture_normed() || (opts.mtp && arch.mtp_capture_normed());
        if normed && last && opts.hidden.contains(&(hp.n_layer - 1)) {
            let normed = ctx.mul(ctx.rms_norm(x, hp.rms_eps), self.w("output_norm.weight")?);
            for (il, t) in hidden.iter_mut() {
                if *il + 1 == hp.n_layer {
                    *t = normed;
                }
            }
            final_norm = Some(normed);
        }
        let taps = pass.tap.taps.into_inner();
        let mut graph = pass.graph.into_inner();
        inputs.expand_into(&mut graph);
        for (_, t) in &taps {
            graph.expand(*t);
        }
        if !last {
            // This stage's captured layers (a DFlash drafter's target layers spread over the
            // stages; `Executor::captured`), then the residual (all rows) for the next stage.
            for &il in opts.hidden {
                let (_, t) = hidden
                    .iter()
                    .find(|(l, _)| *l == il)
                    .unwrap_or_else(|| panic!("no layer {il} to capture"));
                let t = t.as_output();
                graph.expand(t);
                inputs.hidden.push(t);
            }
            let out = ctx.cont(x).as_output();
            graph.expand(out);
            inputs.res_out = Some(out);
            return Ok((graph, inputs, taps));
        }
        for &il in opts.hidden {
            let (_, t) = hidden
                .iter()
                .find(|(l, _)| *l == il)
                .unwrap_or_else(|| panic!("no layer {il} to capture"));
            let t = t.as_output();
            graph.expand(t);
            inputs.hidden.push(t);
        }
        if n_out > 0 {
            let x = if arch.output_ready() {
                x
            } else {
                let x = match final_norm {
                    Some(normed) => normed,
                    None => ctx.mul(ctx.rms_norm(x, hp.rms_eps), self.w("output_norm.weight")?),
                };
                match inputs.out_rows {
                    Some(rows) => ctx.get_rows(x, rows),
                    None => x,
                }
            };
            let own = match shape.first().map_or(0, |g| g.head_half) {
                0 => arch.head(self, ctx, x)?,
                // This rank's share of a split head ([`head_split`]) on an architecture with
                // a head of its own (GLM-5.3-Flash, #1382).
                half => match self.w("output.weight") {
                    Ok(w) => {
                        let (off, rows) = head_split::range(w.ne()[1] as usize, half);
                        let nb1 = w.nb()[1];
                        let part = ctx.view_2d(w, [w.ne()[0], rows as i64], nb1, off * nb1);
                        arch.head_share(self, ctx, part, x)?
                    }
                    Err(_) => None,
                },
            };
            let (logits, argmax) = match own {
                Some(h) => h,
                None => {
                    // Small models tie the LM head to the embeddings.
                    let head = match self.w("output.weight") {
                        Ok(_) => "output.weight",
                        Err(_) => "token_embd.weight",
                    };
                    let w = self.w(head)?;
                    let half = shape.first().map_or(0, |g| g.head_half);
                    // `--head-fp8` (#1375): the head's FP8 copy in the steps that read the
                    // dense projections' copies.
                    let twin = if half == 0 && head == crate::hf::dense_fp8::HEAD {
                        self.head_twin()
                    } else {
                        None
                    };
                    match (arch.logit_softcap(), twin) {
                        // This rank's share of a split head ([`head_split`], #1176): the
                        // logits of its vocabulary rows and each output row's candidates
                        // among them.
                        _ if half != 0 => {
                            let (off, rows) = head_split::range(w.ne()[1] as usize, half);
                            let nb1 = w.nb()[1];
                            let part = ctx.view_2d(w, [w.ne()[0], rows as i64], nb1, off * nb1);
                            let logits = self.linear.mul_mat(ctx, head, part, None, None, x)?;
                            let logits = arch.logits(ctx, logits);
                            let best = crate::model::cluster_select::argmax_best(ctx, logits);
                            (logits, best)
                        }
                        // The W8A16 matmul of the copy, its row scales in the epilogue.
                        (_, Some((codes, scale))) => {
                            let logits = crate::model::fp8::mul_mat(ctx, codes, x, Some(scale));
                            let logits = arch.logits(ctx, logits);
                            let argmax =
                                crate::model::cluster_select::argmax_of(ctx, logits, codes);
                            (logits, argmax)
                        }
                        // A BF16 head of verify steps of many sequences, matmul, soft-cap and
                        // argmax in one pass with ggml's bits (#1181).
                        (Some(cap), None) if self.head_mm_takes(head, w, x) => {
                            head_mm::head(ctx, w, x, cap)
                        }
                        _ => {
                            let logits = self.mm(ctx, head, x)?;
                            let logits = arch.logits(ctx, logits);
                            let argmax = crate::model::cluster_select::argmax_of(ctx, logits, w);
                            (logits, argmax)
                        }
                    }
                }
            };
            let (logits, argmax) = (logits.as_output(), argmax.as_output());
            graph.expand(logits);
            graph.expand(argmax);
            inputs.logits = Some(logits);
            inputs.argmax = Some(argmax);
        } else {
            // Nothing to read back: the step only fills the caches.
            graph.expand(x);
        }
        Ok((graph, inputs, taps))
    }

    pub(crate) fn delta_net<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.delta_net_res(pass, il, h, None)
    }

    /// [`Self::delta_net`] plus the residual `res` (`add(out, res)`), added in the output
    /// projection's epilogue where it can be ([`Self::lmm_add`]). Only for untapped passes (the
    /// tap of the projection's output would see the sum).
    pub(crate) fn delta_net_res<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        res: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.delta_net_split(pass, il, h, res, None)
            .map(Mixed::whole)
    }

    /// [`Self::delta_net`] of a prompt step under tensor parallelism over machines with its
    /// delta rule, gated norm and output projection per half of the tokens (`0..n0`, `n0..n`;
    /// #1133), so that half 0's sum can travel while half 1's mixer runs: the delta rule in two
    /// launches of [`gdn_scan`], half 1's from the states half 0 ends with (F32, the values the
    /// one launch keeps in its registers there). Every token the same bits as the whole layer's:
    /// that kernel runs each token's step from the state and the token's inputs alone, and the
    /// norm and the FP8 W8A8 projection with per-token scales are per token at either batch
    /// ([`Model::fp8_dense`]). The projections in, the conv and the gates stay whole (but see
    /// `inputs`). Where the step does not take that kernel and that projection at the whole
    /// step and both halves (or something else shares the layer: a prefetch, a side stream),
    /// the whole layer ([`Mixed::Whole`]).
    ///
    /// `inputs`: the input projections and the conv per half too where they can
    /// ([`Self::delta_net_in_halves`]), so half 0's delta rule and sum do not wait for half 1's
    /// inputs.
    pub(crate) fn delta_net_halves<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        n0: i64,
        inputs: bool,
    ) -> Result<Mixed<'a>, ModelError> {
        if inputs && let Some(m) = self.delta_net_in_halves(pass, il, h, n0)? {
            return Ok(m);
        }
        self.delta_net_split(pass, il, h, None, Some(n0))
    }

    /// [`Self::delta_net_halves`] from the input projections on (#1133): qkv and z per half
    /// of the step's tokens from h's one set of FP8 codes ([`Self::lmm_cols`]), half 0's conv
    /// from the pool's history and half 1's from the history half 0's ends with (its last
    /// d_conv - 1 inputs, the same layout), the gates per half, then the delta rule, norm and
    /// output projection per half as [`Self::delta_net_halves`] runs them. alpha and beta stay
    /// whole (small GEMMs), as [`Self::delta_net_layer`] makes them.
    ///
    /// Every token the same bits as the whole layer's: the FP8 W8A8 GEMM with per-token scales
    /// gives each token's column from its own codes and scale in one k order at every batch of
    /// more than 64 tokens ([`Model::fp8_dense`]); the conv's output for a token is its silu dot
    /// over its own window of inputs (and the norm of its own heads), which half 1's history
    /// gives it unchanged; the gates are per token. `None` where the step does not take all
    /// of it at the whole step and both halves (one prompt group of one sequence, no tap, a
    /// dense model, `delta_prep`'s and the fused conv's paths, qkv, z and the output projection
    /// on that GEMM, no joined or twin in-projections, [`gdn_scan`] at every size): checked
    /// before anything is built.
    fn delta_net_in_halves<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        n0: i64,
    ) -> Result<Option<Mixed<'a>>, ModelError> {
        let (ctx, n) = (pass.ctx, pass.n);
        let hp = &self.hp;
        let head_k = hp.ssm_d_state;
        let n_k = hp.ssm_n_group;
        let n_v = hp.ssm_dt_rank;
        let head_v = hp.ssm_d_inner / n_v;
        let qkv_dim = head_k * n_k * 2 + head_v * n_v;
        let heads = (head_k, n_k, head_v, n_v);
        let n1 = n - n0;
        let sizes = [n, n0, n1];
        let mut groups = pass.groups();
        let (Some((0, sh)), None) = (groups.next(), groups.next()) else {
            return Ok(None);
        };
        let users = [
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_beta.weight",
            "ssm_alpha.weight",
        ];
        let (dt_bias, ssm_a) = (self.lw(il, "ssm_dt.bias")?, self.lw(il, "ssm_a")?);
        let ssm_state = pass.rec.ssm_slots(ctx, il, sh.slot, sh.n_seqs);
        let fp8 = |name: &str| {
            sizes.iter().all(|&c| self.fp8_dense(il, name, c))
                && !self.twin_prompt_reads(il, name, h)
        };
        let twin = |name: &&str| {
            let name = format!("blk.{il}.{name}");
            self.w(&name)
                .is_ok_and(|w| self.linear.is_dense_twin(&name, w))
        };
        // qkv and z on the per-token FP8 GEMM, so no dense, grouped or joined launch takes them
        // (those read plain weights only) and no joined run of z, alpha and beta (plain
        // weights, or twins) does.
        let fits = !pass.tap.on
            && !hp.moe
            && n0 > 0
            && n1 > 0
            && sh.n_seqs == 1
            && sh.n_tok as i64 == n
            && !sh.verify
            && sh.captures.is_empty()
            && h.ne()[1..] == [n, 1, 1]
            && h.ty() == types::F32
            && fused::delta_prep_fits(heads, dt_bias, ssm_a, n)
            && sizes
                .iter()
                .all(|&c| fused::conv_norm_fits(heads, c, false))
            && fp8(users[0])
            && fp8(users[1])
            && self.dense_weights(il, &users[..2]).is_none()
            && !users[1..].iter().any(twin)
            && sizes
                .iter()
                .all(|&c| gdn_scan::fits_heads([head_k, n_k], [head_v, n_v], ssm_state, c, true))
            && sizes
                .iter()
                .all(|&c| self.fp8_dense(il, "ssm_out.weight", c));
        if !fits {
            return Ok(None);
        }
        // As the whole layer makes them: h's shared quantization for the projections that take
        // it, and alpha and beta from it.
        let hq = self.share_q8(ctx, false, il, &users, h);
        let takes = |name: &str| {
            hq.is_some_and(|q| self.plain_weight(il, name).is_some_and(|w| q.takes(w)))
        };
        if takes(users[0]) || takes(users[1]) {
            return Ok(None);
        }
        let (alpha_raw, beta_raw) = self.delta_ab(ctx, il, h, true, hq)?;
        let conv_state = pass.rec.conv_slots(ctx, il, sh.slot, sh.n_seqs);
        let conv_w = self.lw(il, "ssm_conv1d.weight")?;
        let prep_eps = hp.rms_eps / head_k as f32;
        // Half `at..at + len`'s delta rule inputs from its conv over `state` (the pool's
        // history, or the one half 0's conv ends with), and that conv's history.
        let inputs = |at: i64, len: i64, state: Tensor<'a>| {
            let qkv = self.lmm_cols(ctx, il, users[0], h, (at, len))?;
            let qkv = ctx.reshape_3d(qkv, qkv_dim, len, 1);
            let (conv, history) = fused::conv_silu_norm(ctx, qkv, state, conv_w, heads, prep_eps);
            let es = conv.element_size();
            let row = qkv_dim as usize * es;
            let nb = [head_k as usize * es, row, row * len as usize];
            let q = ctx.view_4d(conv, [head_k, n_k, len, 1], nb, 0);
            let k = ctx.view_4d(
                conv,
                [head_k, n_k, len, 1],
                nb,
                (head_k * n_k) as usize * es,
            );
            let v = ctx.view_4d(
                conv,
                [head_v, n_v, len, 1],
                [head_v as usize * es, row, row * len as usize],
                (2 * head_k * n_k) as usize * es,
            );
            let [g, beta] = fused::delta_gates(
                ctx,
                conv,
                cols(ctx, alpha_raw, at, len),
                cols(ctx, beta_raw, at, len),
                dt_bias,
                ssm_a,
                heads,
                prep_eps,
            );
            Ok::<_, ModelError>(([q, k, v, g, beta], history))
        };
        // The final states after `len` tokens of the delta rule's output `out`.
        let state_of = |out: Tensor<'a>, len: i64| {
            let es = out.element_size();
            ctx.view_4d(
                out,
                ssm_state.ne(),
                [
                    head_v as usize * es,
                    (head_v * head_v) as usize * es,
                    (head_v * head_v * n_v) as usize * es,
                ],
                (head_v * n_v * len) as usize * es,
            )
        };
        let rows =
            |out: Tensor<'a>, len: i64| ctx.view_2d(out, [head_v * n_v, len], out.nb()[1], 0);
        let ([q, k, v, g, beta], history0) = inputs(0, n0, conv_state)?;
        let a = gdn_scan::gdn_scan(ctx, q, k, v, g, beta, ssm_state);
        let z0 = self.lmm_cols(ctx, il, users[1], h, (0, n0))?;
        let out0 = self.delta_net_out(pass, il, rows(a, n0), z0, None, None, None)?;
        let ([q, k, v, g, beta], history1) = inputs(n0, n1, history0)?;
        let b = gdn_scan::gdn_scan(ctx, q, k, v, g, beta, state_of(a, n0));
        let z1 = self.lmm_cols(ctx, il, users[1], h, (n0, n1))?;
        let out1 = self.delta_net_out(pass, il, rows(b, n1), z1, None, None, None)?;
        // Both into the pool once half 1 read them: the conv's history after the step, and
        // the delta rule's final states.
        let after = [
            Some(ctx.cpy(history1, conv_state)),
            Some(ctx.cpy(state_of(b, n1), ssm_state)),
        ];
        Ok(Some(Mixed::Halves {
            out: [out0, out1],
            after,
        }))
    }

    /// [`Self::delta_net_res`], or with `split` [`Self::delta_net_halves`].
    fn delta_net_split<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        res: Option<Tensor<'a>>,
        split: Option<i64>,
    ) -> Result<Mixed<'a>, ModelError> {
        let pf_join = std::cell::Cell::new(None);
        let out = self.delta_net_layer(pass, il, h, res, &pf_join, split)?;
        // The side stream's z prefetch ([`l2_prefetch`]) joins the compute stream
        // behind the output projection (z never waits for it), in the layer's capture.
        // (Halves only without one.)
        if let (Some(pf), Mixed::Whole(out)) = (pf_join.get(), out) {
            let j = l2_prefetch::join(pass.ctx, pf, out);
            pass.graph.borrow_mut().expand(j);
        }
        Ok(out)
    }

    /// [`Self::delta_net_split`]'s layer; a side-stream prefetch node it made goes to
    /// `pf_join`.
    fn delta_net_layer<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        res: Option<Tensor<'a>>,
        pf_join: &std::cell::Cell<Option<Tensor<'a>>>,
        split: Option<i64>,
    ) -> Result<Mixed<'a>, ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        debug_assert!(
            res.is_none() || !tap.on,
            "a fused residual in a tapped pass"
        );
        let hp = &self.hp;
        let head_k = hp.ssm_d_state;
        let n_k = hp.ssm_n_group;
        let n_v = hp.ssm_dt_rank;
        let head_v = hp.ssm_d_inner / n_v;
        let qkv_dim = head_k * n_k * 2 + head_v * n_v;

        // One quantization of h for its MMQ projections on a GB10 (#526).
        let users = [
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_beta.weight",
            "ssm_alpha.weight",
        ];
        let hq = self.share_q8(ctx, tap.on, il, &users, h);
        let (dt_bias, ssm_a) = (self.lw(il, "ssm_dt.bias")?, self.lw(il, "ssm_a")?);
        // On a GPU, one op for the l2 norms, g, beta and a verify step's replay stores
        // (`--delta-prep-ggml`: ggml's chain, as on the CPU).
        let heads = (head_k, n_k, head_v, n_v);
        let prep = !tap.on && fused::delta_prep_fits(heads, dt_bias, ssm_a, n);
        // BF16 decode steps: both projections in one launch (#836), at 9-16 tokens with beta and
        // alpha in it too where ggml would run them on cuBLAS (`dense_mv::fits_chain`). Prompt
        // steps: z, alpha and beta stored back to back as one GEMM (#836, `joined::RUNS`),
        // whose strided rows the gated norm and the op read in place.
        let mut ab = None;
        let zab = (prep && joined::prompt_z() && h.ne()[1] > joined::MAX_TOKENS)
            .then(|| self.lmm_joined_run(ctx, il, joined::RUNS[joined::RUN_Z], h))
            .flatten();
        let (qkv, z) = match (
            self.lmm_dense(ctx, il, &users, h).as_deref(),
            zab.as_deref(),
        ) {
            (Some(&[qkv, z, beta, alpha]), _) => {
                ab = Some((alpha, beta));
                (qkv, z)
            }
            (_, Some(&[z, alpha, beta])) => {
                ab = Some((alpha, beta));
                (self.lmm_q(ctx, il, "attn_qkv.weight", h, hq)?, z)
            }
            _ => match self.lmm_dense(ctx, il, &users[..2], h).as_deref() {
                Some(&[qkv, z]) => (qkv, z),
                // A GGUF's merged `attn_qkv_gate` (#1228): one-token steps only, where qkv's
                // row view is contiguous (the conv's reshape needs it).
                _ => match (h.ne()[1] == 1)
                    .then(|| self.lmm_joined(ctx, il, users[0], users[1], h))
                    .flatten()
                {
                    Some(qz) => qz,
                    None => (
                        self.lmm_q(ctx, il, "attn_qkv.weight", h, hq)?,
                        self.lmm_q(ctx, il, "attn_gate.weight", h, hq)?,
                    ),
                },
            },
        };
        // Dense models' steps of a few users on a GB10 (#689 round 13): z's FP8 GEMM on the side
        // stream right after qkv, beside the small kernels up to the gated norm, which waits for
        // it ([`l2_prefetch::side_join`], keeping the GEMM's input allocated until then); the
        // stage graph runs the small kernels' blocks first (`stage_graph::prio`). Same kernels,
        // same inputs, so no output changes. `LEGION_DEBUG_GDN_Z_SIDE=0` turns it off.
        let mut z_join = None;
        if l2_prefetch::z_side()
            && !tap.on
            && !hp.moe
            && let Some(zm) = crate::model::fp8::mm_node(ctx, z)
            && let Ok(wz) = self.lw(il, "attn_gate.weight")
            && l2_prefetch::takes(wz, n)
        {
            // SAFETY: an FP8 matmul node of this context; P_SIDE is one of its parameters.
            unsafe { crate::ggml::set_external_param(zm.raw(), crate::model::fp8::P_SIDE, 1) };
            // qkv first: z forks once it is done, not beside it (both stream weights).
            pass.graph.borrow_mut().expand(qkv);
            pass.graph.borrow_mut().expand(zm);
            // SAFETY: a matmul node: src[1] its activations.
            let x = ctx.wrap(unsafe { (*zm.raw()).src[1] });
            z_join = Some([zm, x]);
        }
        // Dense models' steps of a few users on a GB10 (#689): z's first rows read into L2 on a
        // side stream while the small kernels between the two projections run
        // ([`l2_prefetch`]). Expanded here, so the node forks right after qkv; nothing reads
        // it, so no output changes. Not with z itself on the side stream (it starts after qkv).
        let pf = if z_join.is_some() {
            0
        } else {
            l2_prefetch::gdn_z_bytes()
        };
        // `LEGION_DEBUG_GDN_PF_CONV=1`: (weight, first chunk, chunks) for a verify step's conv.
        let mut conv_pf = None;
        if pf > 0
            && !tap.on
            && !hp.moe
            && let Ok(wz) = self.lw(il, "attn_gate.weight")
            && l2_prefetch::reads(z, wz)
            && l2_prefetch::takes(wz, n)
        {
            // `LEGION_DEBUG_GDN_PF_FAR=1`: as many of the LM head's bytes, a layer's own span.
            let head = self
                .w("output.weight")
                .ok()
                .filter(|&w| l2_prefetch::far() && l2_prefetch::takes(w, n));
            let (w, off) = match head {
                Some(w) => (w, il * pf % w.nbytes().saturating_sub(pf).max(1)),
                None => (wz, 0),
            };
            if l2_prefetch::in_conv() {
                // The first verify group's conv takes it (none in other steps: a probe).
                let (first, chunks) = l2_prefetch::span(off, pf, w.nbytes());
                conv_pf = Some((w, first, chunks));
            } else {
                let side = l2_prefetch::forked();
                let node = l2_prefetch::ahead(ctx, w, off, pf, qkv, side);
                pass.graph.borrow_mut().expand(node);
                if side {
                    // Joined after the output projection ([`Self::delta_net_res`]).
                    pf_join.set(Some(node));
                }
            }
        }
        let (alpha_raw, beta_raw) = match ab {
            Some(ab) => ab,
            None => self.delta_ab(ctx, il, h, prep, hq)?,
        };
        let chain = (!prep).then(|| {
            let beta = ctx.sigmoid(beta_raw);
            let alpha = ctx.softplus(ctx.add(alpha_raw, dt_bias));
            (ctx.mul(alpha, ssm_a), beta)
        });

        // #1176 round 44 (`LEGION_DEBUG_GDN_GATED_NORM=0` = off): a MoE model's prompt step of one
        // group can run the gated output norm in the delta rule's kernel
        // ([`gdn_mma::gdn_mma_gn`]); its BF16 rows go to the output projection below in place
        // of `fused::gated_norm_bf16`'s, the same values.
        let gn_w = (gdn_mma::gn_on() && !tap.on && z_join.is_none() && hp.moe)
            .then(|| self.lw(il, "ssm_norm.weight").ok())
            .flatten();
        let mut gn_node = None;
        let mut outs = Vec::new();
        for (off, sh) in pass.groups() {
            let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
            let ng = nt * ns;
            let qkv = ctx.reshape_3d(cols(ctx, qkv, off, ng), qkv_dim, nt, ns);

            // Causal depthwise conv over [history | this chunk], per sequence; the last
            // d_conv - 1 inputs are the next step's history.
            let conv_state = pass.rec.conv_slots(ctx, il, sh.slot, sh.n_seqs);
            let conv_w = self.lw(il, "ssm_conv1d.weight")?;
            // Fused: reads the chunk's rows in place instead of a transposed copy. Every group
            // takes the same op, so a verify row equals the decode step it stands for bit for
            // bit (ggml's silu and the fused op round differently, and ggml's own result
            // differs between optimized and debug builds). A verify group keeps its states
            // (the commit advances them; see spec.rs) and stores the concatenated input for
            // the replay; any other group's history goes to its state now.
            // Prompt groups: the conv normalizes its q and k heads too (`delta_prep`'s bits), so
            // they are read and written once less; the op then computes g and beta only.
            let prep_eps = hp.rms_eps / head_k as f32;
            let conv_norm =
                chain.is_none() && nt > 1 && fused::conv_norm_fits(heads, ng, sh.verify);
            let (conv, history) = if sh.verify {
                // The whole window [history | chunk] for the replay, from the same op.
                let keep = conv_w.ne()[0] - 1 + nt;
                match conv_pf.take() {
                    Some(p) => fused::conv_silu_window_pf(ctx, qkv, conv_state, conv_w, keep, p),
                    None => fused::conv_silu_window(ctx, qkv, conv_state, conv_w, keep),
                }
            } else if conv_norm {
                fused::conv_silu_norm(ctx, qkv, conv_state, conv_w, heads, prep_eps)
            } else {
                fused::conv_silu(ctx, qkv, conv_state, conv_w)
            };
            // Prompt groups outside tensor parallelism: the FP8 qkv GEMM may run the conv in its
            // epilogue (#1183, `node_fuse`), the same bits.
            if !sh.verify && !self.tp_on() && fused::gemm_fits(ng) {
                fused::allow_gemm(conv);
            }
            let conv_in = if sh.verify {
                Some(history)
            } else {
                pass.graph.borrow_mut().expand(ctx.cpy(history, conv_state));
                None
            };
            tap.tap("conv_output_silu", il, conv);
            let es = conv.element_size();
            let row = qkv_dim as usize * es;
            let nb = [head_k as usize * es, row, row * nt as usize];
            let q = ctx.view_4d(conv, [head_k, n_k, nt, ns], nb, 0);
            let k = ctx.view_4d(
                conv,
                [head_k, n_k, nt, ns],
                nb,
                (head_k * n_k) as usize * es,
            );
            let v = ctx.view_4d(
                conv,
                [head_v, n_v, nt, ns],
                [head_v as usize * es, row, row * nt as usize],
                (2 * head_k * n_k) as usize * es,
            );
            let (q, k, g, beta, stored) = match chain {
                None if conv_norm => {
                    // q and k: the views of the normalized conv output.
                    let [g, beta] = fused::delta_gates(
                        ctx,
                        conv,
                        cols(ctx, alpha_raw, off, ng),
                        cols(ctx, beta_raw, off, ng),
                        dt_bias,
                        ssm_a,
                        heads,
                        prep_eps,
                    );
                    (q, k, g, beta, false)
                }
                None => {
                    // A pool that defers its commits stores the inputs in the delta rule
                    // (`gdn::rows_replay`), after it reads the last step's kept ones there; a
                    // packed one that does not (no GPU counts) by copies (`store`). A pool with
                    // both stores (#1176) defers its wide steps only (`SpecPool::replays`).
                    let views = sh.verify.then(|| pass.spec.expect("checked in build"));
                    let views = views
                        .filter(|spec| !spec.packed() && !spec.replays(sh.n_seqs))
                        .map(|spec| spec.token_views(ctx, il, sh.slot, nt, ns));
                    let store = views.map(|[q, k, v_pool, g, beta]| {
                        // v is a view of the conv output: a copy.
                        pass.graph.borrow_mut().expand(ctx.cpy(v, v_pool));
                        [q, k, g, beta]
                    });
                    let [q, k, g, beta] = fused::delta_prep(
                        ctx,
                        conv,
                        cols(ctx, alpha_raw, off, ng),
                        cols(ctx, beta_raw, off, ng),
                        dt_bias,
                        ssm_a,
                        heads,
                        prep_eps,
                        store,
                    );
                    (q, k, g, beta, store.is_some())
                }
                Some((g, beta)) => {
                    let beta = ctx.reshape_4d(cols(ctx, beta, off, ng), [1, n_v, nt, ns]);
                    let g = ctx.reshape_4d(cols(ctx, g, off, ng), [1, n_v, nt, ns]);
                    let q = l2_norm(ctx, q, hp.rms_eps);
                    let k = l2_norm(ctx, k, hp.rms_eps);
                    (q, k, g, beta, false)
                }
            };
            tap.tap("gate", il, g);
            tap.tap("beta_sigmoid", il, beta);
            tap.tap("q_conv_predelta", il, q);
            tap.tap("k_conv_predelta", il, k);

            let ssm_state = pass.rec.ssm_slots(ctx, il, sh.slot, sh.n_seqs);
            if sh.verify {
                // A verify step reads the rows only: its states advance in the commit.
                let spec = pass.spec.expect("checked in build");
                let replay = spec.replay_views(ctx, il, sh.slot, sh.n_seqs);
                let replays = replay.is_some();
                let rows = if let Some((keep, replay, arrive)) = replay {
                    // The last commit deferred into this step (#836 part 14): a pool that
                    // defers has no other way to run it. The op then stores this step's inputs
                    // there for the next one (part 39).
                    assert!(
                        gdn::replay_fits(q, k, v, g, beta, ssm_state, keep, replay, arrive),
                        "a verify step that cannot replay its deferred commits"
                    );
                    // Its padding rows are skipped where the step has a row map (#836).
                    let pad = gdn::pad_skip()
                        .then(|| hp.arch.verify_row_map(pass))
                        .flatten()
                        .filter(|&m| gdn::pad_fits(m, v));
                    gdn::rows_replay(ctx, q, k, v, g, beta, ssm_state, keep, replay, arrive, pad)
                } else if gdn::fits(q, k, v, g, beta, ssm_state) {
                    gdn::rows(ctx, q, k, v, g, beta, ssm_state)
                } else {
                    let out = ctx.gated_delta_net(q, k, v, g, beta, ssm_state, 1);
                    ctx.view_2d(out, [head_v * n_v, ng], out.nb()[1], 0)
                };
                let conv_in = conv_in.expect("a verify group's conv input");
                let mut graph = pass.graph.borrow_mut();
                if stored || replays {
                    // The op wrote q, k, g and beta already, and v is copied; or the delta rule
                    // stored them over the packed rows (`rows_replay`).
                    spec.store_window(ctx, &mut graph, il, sh.slot, conv_in);
                } else {
                    spec.store(ctx, &mut graph, il, sh.slot, conv_in, [q, k, v, g, beta]);
                }
                outs.push(rows);
                continue;
            }
            // Output rows: the tokens' [head_v * n_v], then the final states.
            let delta_rule = |[q, k, v, g, beta]: [Tensor<'a>; 5], state: Tensor<'a>, nt: i64| {
                if gdn_scan::fits(q, v, g, state, nt, true) {
                    gdn_scan::gdn_scan(ctx, q, k, v, g, beta, state)
                } else if gdn_mma::fits(q, k, v, g, beta, state) {
                    // `--gdn-mma` (#781): ggml-cuda's chunked kernel for head counts it keeps
                    // on its per-token one (a tensor parallel rank's share).
                    gdn_mma::gdn_mma(ctx, q, k, v, g, beta, state)
                } else if gdn::decode_fits(q, k, v, g, beta, state) {
                    // One token per sequence (#836): ggml's output and bits, the states moved
                    // in 16-byte vectors.
                    gdn::decode(ctx, q, k, v, g, beta, state)
                } else {
                    ctx.gated_delta_net(q, k, v, g, beta, state, 1)
                }
            };
            let state_of = |out: Tensor<'a>, ng: i64| {
                let es = out.element_size();
                ctx.view_4d(
                    out,
                    ssm_state.ne(),
                    [
                        head_v as usize * es,
                        (head_v * head_v) as usize * es,
                        (head_v * head_v * n_v) as usize * es,
                    ],
                    (head_v * n_v * ng) as usize * es,
                )
            };
            if !sh.captures.is_empty() {
                debug_assert_eq!(ns, 1, "captures in a group of one sequence");
                // States saved inside the step ([`capture`]): the conv histories from the
                // inputs, the delta rule in pieces split where the states are saved.
                let saved = pass
                    .saved
                    .expect("a step with captures has the saved states");
                let d_conv = conv_w.ne()[0];
                let mut state = ssm_state;
                let mut rows = Vec::new();
                for c in &sh.captures {
                    let to = saved.conv_slots(ctx, il, c.saved, 1);
                    capture::history(ctx, &pass.graph, qkv, c.at, d_conv - 1, to);
                }
                for (start, len) in capture::pieces(&sh.captures, nt) {
                    let part = [q, k, v, g, beta].map(|t| capture::tokens(ctx, t, start, len));
                    let out = delta_rule(part, state, len);
                    state = state_of(out, len);
                    rows.push(ctx.view_2d(out, [head_v * n_v, len], out.nb()[1], 0));
                    for c in sh.captures.iter().filter(|c| c.at == start + len) {
                        let to = saved.ssm_slots(ctx, il, c.saved, 1);
                        pass.graph.borrow_mut().expand(ctx.cpy(state, to));
                    }
                }
                pass.graph.borrow_mut().expand(ctx.cpy(state, ssm_state));
                outs.push(concat_tree(ctx, rows));
                continue;
            }
            let parts = [q, k, v, g, beta];
            // [`Self::delta_net_halves`]: the step's one group, whose whole delta rule and
            // output projection, and each half's, take `gdn_scan` and the FP8 W8A8 GEMM.
            let halves = split.filter(|&n0| {
                let n1 = nt - n0;
                let sizes = [nt, n0, n1];
                !tap.on
                    && res.is_none()
                    && outs.is_empty()
                    && ns == 1
                    && nt == n
                    && n0 > 0
                    && n1 > 0
                    && gn_w.is_none()
                    && z_join.is_none()
                    && pf_join.get().is_none()
                    && sizes
                        .iter()
                        .all(|&c| gdn_scan::fits(q, v, g, ssm_state, c, true))
                    && sizes
                        .iter()
                        .all(|&c| self.fp8_dense(il, "ssm_out.weight", c))
            });
            if let Some(n0) = halves {
                let n1 = nt - n0;
                // Half 1 from half 0's final states (F32, contiguous: the layout the op reads
                // its first states in), as [`capture`]'s pieces run it.
                let scan = |at: i64, len: i64, state: Tensor<'a>| {
                    let [q, k, v, g, beta] = parts.map(|t| capture::tokens(ctx, t, at, len));
                    gdn_scan::gdn_scan(ctx, q, k, v, g, beta, state)
                };
                let a = scan(0, n0, ssm_state);
                let b = scan(n0, n1, state_of(a, n0));
                let rows = |out: Tensor<'a>, len: i64| {
                    ctx.view_2d(out, [head_v * n_v, len], out.nb()[1], 0)
                };
                let after = [Some(ctx.cpy(state_of(b, n1), ssm_state)), None];
                let (z0, z1) = (cols(ctx, z, 0, n0), cols(ctx, z, n0, n1));
                let out = [
                    self.delta_net_out(pass, il, rows(a, n0), z0, None, None, None)?,
                    self.delta_net_out(pass, il, rows(b, n1), z1, None, None, None)?,
                ];
                return Ok(Mixed::Halves { out, after });
            }
            let out = match gn_w {
                Some(w)
                    if nt == n
                        && !gdn_scan::fits(q, v, g, ssm_state, nt, true)
                        && gdn_mma::gn_fits(parts, ssm_state, z, w) =>
                {
                    let silu = !hp.arch.sigmoid_gate();
                    let (out, ob) =
                        gdn_mma::gdn_mma_gn(ctx, parts, ssm_state, z, w, hp.rms_eps, silu);
                    gn_node = Some((out, ob));
                    out
                }
                _ => delta_rule(parts, ssm_state, nt),
            };
            let final_state = state_of(out, ng);
            // A decode step's states are updated in place; others are copied back.
            let in_place =
                sh.slot == 0 && sh.n_tok == 1 && pass.rec.decode_output(il, out, ng as usize);
            if !in_place {
                pass.graph
                    .borrow_mut()
                    .expand(ctx.cpy(final_state, ssm_state));
            }
            outs.push(ctx.view_2d(out, [head_v * n_v, ng], out.nb()[1], 0));
        }
        let o = concat_cols(ctx, outs);
        self.delta_net_out(pass, il, o, z, res, gn_node, z_join)
            .map(Mixed::Whole)
    }

    /// A gated DeltaNet layer's alpha and beta projections of `h` (`[n_v, n]` each, raw) where
    /// no joined GEMM of the layer's in-projections made them: `prep`, the layer's
    /// [`fused::delta_prep_fits`]; `hq`, its [`Self::share_q8`].
    fn delta_ab<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
        prep: bool,
        hq: Option<shared_q8::Shared<'a>>,
    ) -> Result<(Tensor<'a>, Tensor<'a>), ModelError> {
        // Small steps: alpha and beta from one matmul (#256), whose strided rows the op reads;
        // BF16 ones of 1-8 tokens from one `mul_mat_vec_f` twin launch (#689).
        let ab_names = ["ssm_alpha.weight", "ssm_beta.weight"];
        let ab = prep
            .then(|| self.lmm_joined(ctx, il, ab_names[0], ab_names[1], h))
            .flatten()
            // A GGUF's merged `ssm_beta_alpha` (beta first, #1228).
            .or_else(|| {
                let (beta, alpha) = prep
                    .then(|| self.lmm_joined(ctx, il, ab_names[1], ab_names[0], h))
                    .flatten()?;
                Some((alpha, beta))
            })
            .or_else(|| {
                match prep
                    .then(|| self.lmm_mvf(ctx, il, &ab_names, h))
                    .flatten()?[..]
                {
                    [alpha, beta] => Some((alpha, beta)),
                    _ => None,
                }
            });
        Ok(match ab {
            Some(ab) => ab,
            None => {
                let beta = self.lmm_q(ctx, il, "ssm_beta.weight", h, hq)?;
                (self.lmm_q(ctx, il, "ssm_alpha.weight", h, hq)?, beta)
            }
        })
    }

    /// [`Self::lmm`] of tokens `cols` (`(first, count)`) of `x` only, for layer `il`'s FP8
    /// weight `name` where [`Self::fp8_dense`] takes it at `x`'s tokens and at `count`: column
    /// `j` has the bits of the whole matmul's column `first + j`
    /// ([`crate::model::fp8::mul_mat_dynamic_cols`], from `x`'s one set of FP8 codes).
    fn lmm_cols<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        name: &str,
        x: Tensor<'a>,
        cols: (i64, i64),
    ) -> Result<Tensor<'a>, ModelError> {
        let name = format!("blk.{il}.{name}");
        let w = self.w(&name)?;
        let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
        Ok(crate::model::fp8::mul_mat_dynamic_cols(
            ctx, w, x, scale, cols,
        ))
    }

    /// [`Self::delta_net_layer`]'s rest from the delta rule's rows `o` (F32 `[head_v * n_v,
    /// nt]`: the step's tokens, or a half's, [`Self::delta_net_halves`]) and those tokens'
    /// gate rows `z`: the gated norm and the output projection (plus `res`). `gn_node`: the
    /// delta rule's node that wrote the norm's BF16 rows too; `z_join`: z's side-stream GEMM,
    /// joined behind `o`.
    #[allow(clippy::too_many_arguments)]
    fn delta_net_out<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        o: Tensor<'a>,
        z: Tensor<'a>,
        res: Option<Tensor<'a>>,
        gn_node: Option<(Tensor<'a>, Tensor<'a>)>,
        z_join: Option<[Tensor<'a>; 2]>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let n = o.ne()[1];
        let hp = &self.hp;
        let n_v = hp.ssm_dt_rank;
        let head_v = hp.ssm_d_inner / n_v;
        let plus_res = |out: Tensor<'a>| match res {
            Some(r) => ctx.add(out, r),
            None => out,
        };
        let o = ctx.reshape_4d(o, [head_v, n_v, n, 1]);
        tap.tap("attn_output", il, o);
        if let Some(keep) = z_join {
            let j = l2_prefetch::side_join(ctx, o, &keep);
            pass.graph.borrow_mut().expand(j);
        }
        tap.tap("z", il, z);
        // Gated RMS norm: norm(o) * silu(z), or sigmoid(z) (see [`Arch::sigmoid_gate`]); on a
        // GPU one op (`--gated-norm`).
        let norm_w = self.lw(il, "ssm_norm.weight")?;
        let o2 = ctx.reshape_2d(o, head_v * n_v, n);
        // `--fp8-act a8-dynamic` prefill: the projection's per-token FP8 codes from one op
        // ([`fp8_act::gated_norm`], the norm's bits), for either output below.
        let fp8_codes = |o: Tensor<'a>| {
            if !tap.on
                && !hp.moe
                && self.linear.dynamic_batch(n)
                && fp8_act::gated_norm_fits(o2, norm_w, z, head_v)
            {
                let silu = !hp.arch.sigmoid_gate();
                let q = fp8_act::gated_norm(ctx, o2, norm_w, z, head_v, hp.rms_eps, silu);
                fp8_act::share(ctx, o, q);
            }
        };
        // `--decode-fuse` (#773): the same op in qwen4exp's decode-sized steps.
        let df = decode_fuse::takes(hp, n) && fused::gated_norm_shapes(o2, norm_w, z, head_v);
        if !tap.on && (df || fused::gated_norm_fits(o2, norm_w, z, head_v)) {
            let silu = !hp.arch.sigmoid_gate();
            let o = fused::gated_norm(ctx, o2, norm_w, z, head_v, hp.rms_eps, silu);
            fp8_codes(o);
            return self.lmm_add(ctx, il, "ssm_out.weight", o, res);
        }
        let z_rows = z;
        let z = if z.is_contiguous() {
            ctx.reshape_4d(z, [head_v, n_v, n, 1])
        } else {
            // Rows of a joined GEMM's result (prompt steps, `joined::RUNS`): the same values in
            // place, read strided.
            let (es, ld) = (z.element_size(), z.nb()[1]);
            ctx.view_4d(
                z,
                [head_v, n_v, n, 1],
                [head_v as usize * es, ld, ld * n as usize],
                0,
            )
        };
        // The norm, the sigmoid gate and the projection's quantization as one op where it fits;
        // else the gate and the quantization (#526).
        let norm = gate_q8::Norm {
            w: norm_w,
            eps: hp.rms_eps,
        };
        if !tap.on
            && hp.arch.sigmoid_gate()
            && let Some(out) = self.lmm_gated(ctx, il, "ssm_out.weight", o, z, Some(norm), n)
        {
            return Ok(plus_res(out));
        }
        let normed = ctx.mul(ctx.rms_norm(o, hp.rms_eps), norm_w);
        if !tap.on
            && hp.arch.sigmoid_gate()
            && let Some(out) = self.lmm_gated(ctx, il, "ssm_out.weight", normed, z, None, n)
        {
            return Ok(plus_res(out));
        }
        let z = if hp.arch.sigmoid_gate() {
            ctx.sigmoid(z)
        } else {
            ctx.silu(z)
        };
        let o = ctx.mul(normed, z);
        let o = ctx.reshape_2d(o, head_v * n_v, n);
        tap.tap("final_output", il, o);
        // Prompt steps of dense models: a projection that reads the output as BF16 gets it from
        // one op with ggml's chain's bits (`o` itself is computed only if anything reads it in
        // F32). MoE models keep the chain, whose graph layout decides ggml-cuda's MoE fusions
        // (#410), except in prompt chunks with a BF16 projection (the NVFP4 checkpoints, #469).
        // `--dense-fp8-prompt` (#1183): the projection's FP8 codes from those BF16 rows.
        let bf16_out = || {
            n >= SHARE_BF16_MIN_N
                && (self
                    .lw(il, "ssm_out.weight")
                    .is_ok_and(|w| linear::bf16_join_fits(w, o))
                    || self.twin_prompt_reads(il, "ssm_out.weight", o))
        };
        if !tap.on
            && (!hp.moe || bf16_out())
            && fused::gated_norm_bf16_fits(o2, norm_w, z_rows, head_v, n)
        {
            let silu = !hp.arch.sigmoid_gate();
            let ob = match gn_node {
                // `--dense-fp8-prompt` (#1183): the delta rule's node writes the projection's
                // FP8 codes of those rows instead (the same codes; no BF16 rows for anything
                // else to read). MoE models only: a dense one's codes come from `fp8_codes`.
                Some((node, ob))
                    if hp.moe
                        && fp8_act::plain_bf16_fits(ob)
                        && self.twin_prompt_reads(il, "ssm_out.weight", o) =>
                {
                    fp8_act::share(ctx, o, gdn_mma::codes_on(ctx, node));
                    None
                }
                // The delta rule's node writes them (o's own values are then not computed).
                Some((node, ob)) => {
                    gdn_mma::norm_on(node);
                    Some(ob)
                }
                None => Some(fused::gated_norm_bf16(
                    ctx, o2, norm_w, z_rows, head_v, hp.rms_eps, silu,
                )),
            };
            if let Some(ob) = ob {
                ctx.set_shared_cast(o, types::BF16, ob);
            }
        }
        fp8_codes(o);
        let out = self.lmm_add(ctx, il, "ssm_out.weight", o, res)?;
        tap.tap("linear_attn_out", il, out);
        Ok(out)
    }

    pub(crate) fn attention<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.attention_res(pass, il, h, None)
    }

    /// [`Self::attention`] plus the residual `res`, as [`Self::delta_net_res`].
    pub(crate) fn attention_res<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        res: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        debug_assert!(
            res.is_none() || !pass.tap.on,
            "a fused residual in a tapped pass"
        );
        let (q, gate) = self.attention_in(pass, il, h)?;
        // Sparse attention: the indexer query of every token, and this step's raw indexer keys
        // cached.
        let iq = self.hp.arch.index_query(self, pass, il, h)?;
        let o = self.attend(pass, il, q, iq)?;
        pass.tap.tap("attn_pregate", il, o);
        self.attention_out(pass, il, o, gate, pass.n, res)
    }

    /// [`Self::attention`] per half of a prompt step's tokens (`0..n0`, `n0..n`) under tensor
    /// parallelism over machines (#1133): the attention in two launches
    /// ([`paged::attention_parts`]), then per half the gate and the output projection, so half
    /// 0's sum travels while half 1's attention and projection run. Q, K and V and the cache
    /// writes stay whole.
    ///
    /// Every token the same bits as the whole layer's: each attention row is the one launch's
    /// (the same kernel and CTAs, [`paged::attention_parts`]), the gate is per token, and the
    /// output projection is the FP8 W8A8 GEMM with per-token scales at the whole step and both
    /// halves ([`Model::fp8_dense`]), its codes made the same way at each. Where the step does
    /// not take all of it (one prompt group of one sequence over a paged pool without a host
    /// tier or TurboQuant, no tap, a dense model with dense attention, that GEMM at every size):
    /// the whole layer ([`Mixed::Whole`]), checked before anything is built.
    pub(crate) fn attention_halves<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        n0: i64,
    ) -> Result<Mixed<'a>, ModelError> {
        if let Some(why) = self.attention_halves_unfit(pass, il, n0) {
            log_attention_whole(why);
            return Ok(Mixed::Whole(self.attention(pass, il, h)?));
        }
        let (ctx, n) = (pass.ctx, pass.n);
        let hp = &self.hp;
        let d = hp.head_dim;
        let n1 = n - n0;
        let (q, gate) = self.attention_in(pass, il, h)?;
        // As the whole layer, which a sparse-attention layer stays (Qwen3.5+ has none).
        let iq = hp.arch.index_query(self, pass, il, h)?;
        let AttnInputs::Paged {
            table,
            n_past,
            scratch,
            ..
        } = pass.attn[0]
        else {
            unreachable!("attention_halves_fit: a paged group")
        };
        if iq.is_some() {
            let o = self.attend(pass, il, q, iq)?;
            return Ok(Mixed::Whole(
                self.attention_out(pass, il, o, gate, n, None)?,
            ));
        }
        // The group's queries as [`Self::attend`] views them.
        let qnb = q.nb();
        let q = ctx.view_3d(q, [d, hp.n_head, n], [qnb[1], qnb[2]], 0);
        let q = ctx.reshape_4d(q, [d, hp.n_head, n, 1]);
        let (k, v) = pass.kv.pools(il);
        let scale = 1.0 / (d as f32).sqrt();
        let parts = paged::attention_parts(ctx, q, k, v, table, n_past, scratch, scale, n0);
        let rows = |t: Tensor<'a>| ctx.reshape_2d(t, d * hp.n_head, n);
        let gnb = gate.nb();
        let gate_of = |at: i64, len: i64| {
            ctx.view_3d(
                gate,
                [d, hp.n_head, len],
                [gnb[1], gnb[2]],
                at as usize * gnb[2],
            )
        };
        let o0 = cols(ctx, rows(parts[0]), 0, n0);
        let out0 = self.attention_out(pass, il, o0, gate_of(0, n0), n0, None)?;
        let o1 = cols(ctx, rows(parts[1]), n0, n1);
        let out1 = self.attention_out(pass, il, o1, gate_of(n0, n1), n1, None)?;
        Ok(Mixed::Halves {
            out: [out0, out1],
            after: [None, None],
        })
    }

    /// Why [`Self::attention_halves`] does not take layer `il` of this step with the cut `n0`
    /// (`None`: it does). Not [`GroupShape::last_only`]: below the MTP head a layer's attention
    /// computes every row either way (only the MTP head's take-in rows skip theirs).
    fn attention_halves_unfit(&self, pass: &Pass<'_>, il: usize, n0: i64) -> Option<&'static str> {
        let hp = &self.hp;
        let n = pass.n;
        let sizes = [n, n0, n - n0];
        let mut groups = pass.groups();
        let (Some((0, sh)), None) = (groups.next(), groups.next()) else {
            return Some("more than one prompt group");
        };
        let name = "attn_output.weight";
        let w = self.w(&format!("blk.{il}.{name}")).ok();
        // Not a `--dense-fp8` copy (its prompt GEMM takes codes from elsewhere), not Q8_0 (the
        // gate's quantization op, `lmm_gated`).
        let plain_fp8 = w.is_some_and(|w| {
            w.ty() != types::Q8_0 && !self.linear.is_dense_twin(&format!("blk.{il}.{name}"), w)
        });
        let dynamic = sizes.map(|c| self.linear.dynamic_batch(c));
        let checks = [
            (!pass.tap.on, "taps"),
            (!hp.moe, "a MoE model"),
            (n0 > 0 && n0 < n && n <= i32::MAX as i64, "the cut"),
            (il != hp.n_layer, "the MTP head"),
            (
                sh.n_seqs == 1 && sh.n_tok as i64 == n,
                "more than one sequence",
            ),
            (sh.ring == 0, "a ring cache"),
            (!sh.verify, "a verify step"),
            (
                matches!(pass.attn.first(), Some(AttnInputs::Paged { .. })),
                "not a paged cache",
            ),
            (pass.kv.paged_tier(il).is_none(), "a host KV tier"),
            (pass.kv.tq(il).is_none(), "a TurboQuant cache"),
            (plain_fp8, "the output projection's weight"),
            (
                sizes.iter().all(|&c| self.fp8_dense(il, name, c))
                    && dynamic.iter().all(|&b| b == dynamic[0]),
                "the output projection's GEMM at the halves",
            ),
        ];
        checks.iter().find(|c| !c.0).map(|c| c.1)
    }

    /// [`Self::attention_res`] up to the attention: the query (normed and rotated) and the
    /// output gate, `[head_dim, n_head, n]` each (views of the Q projection's rows), with this
    /// step's K and V rows written to the cache.
    fn attention_in<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<(Tensor<'a>, Tensor<'a>), ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        let hp = &self.hp;
        let d = hp.head_dim;
        // attn_q produces query and output gate interleaved per head: [q_h | gate_h] × n_head.
        // One quantization of h for its MMQ projections on a GB10 (#526).
        let users = ["attn_q.weight", "attn_k.weight", "attn_v.weight"];
        let hq = self.share_q8(ctx, tap.on, il, &users, h);
        // BF16 decode steps: Q, K and V in one launch (#836).
        let joint = self.lmm_dense(ctx, il, &users, h);
        // Prompt steps: Q + gate, K and V stored back to back as one GEMM (#836,
        // `joined::RUNS`), whose rows (the joined height apart) are read strided in place.
        let joint = joint.or_else(|| {
            (!tap.on && joined::prompt_qkv() && h.ne()[1] > joined::MAX_TOKENS)
                .then(|| self.lmm_joined_run(ctx, il, joined::RUNS[joined::RUN_QKV], h))
                .flatten()
        });
        let (qg, kv) = match joint.as_deref() {
            Some(&[qg, k, v]) => (qg, Some((k, v))),
            _ => (self.lmm_q(ctx, il, "attn_q.weight", h, hq)?, None),
        };
        let es = qg.element_size();
        // A token's row: `2 d n_head` values, or the joined height.
        let nb = [(2 * d) as usize * es, qg.nb()[1]];
        let q = ctx.view_3d(qg, [d, hp.n_head, n], nb, 0);
        let gate = ctx.view_3d(qg, [d, hp.n_head, n], nb, d as usize * es);

        let q = self.norm_rope(ctx, q, self.lw(il, "attn_q_norm.weight")?, pass.pos);
        tap.tap("Qcur", il, q);

        // K and V go through the F16 cache (llama.cpp's default cache type too); this step's
        // rows are written first (the graph runs nodes in order), then attention reads them.
        // Gather path: each sequence's span is gathered back and attention is the plain
        // mul_mat / soft_max path, which matches llama.cpp with flash attention off bit for
        // bit. llama.cpp's CPU flash attention (its default) rounds Q to F16 and accumulates
        // V·softmax in F16, which moves the attention output by ~3e-4 relative; that is a
        // llama.cpp kernel choice, not something to copy. Paged path (CUDA): the kernels read
        // the blocks in place and accumulate in F32 (see `paged`).
        if let Some((k, v)) = self.append_kv(pass, il, h, hq, kv)? {
            tap.tap("Kcur", il, k);
            tap.tap("Vcur", il, v);
        }
        Ok((q, gate))
    }

    /// [`Self::attention_res`] from the attention output `o` (`[head_dim × n_head, n]`, rows
    /// contiguous) of `n` tokens on: the output gate `gate` (`[head_dim, n_head, n]`), the
    /// output projection and the residual `res`.
    fn attention_out<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        o: Tensor<'a>,
        gate: Tensor<'a>,
        n: i64,
        res: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let hp = &self.hp;
        let d = hp.head_dim;
        // The gate and the projection's quantization as one op where it fits, reading the
        // gate in place (#526).
        if !tap.on
            && let Some(out) = self.lmm_gated(ctx, il, "attn_output.weight", o, gate, None, n)
        {
            return Ok(match res {
                Some(r) => ctx.add(out, r),
                None => out,
            });
        }
        let gate_view = gate;
        let gate = ctx.cont_2d(gate, d * hp.n_head, n);
        let o_pre = o;
        let o = ctx.mul(o, ctx.sigmoid(gate));
        tap.tap("attn_gated", il, o);
        // The projection's BF16 input in one kernel, reading the gate in place (sm_80+ prompt
        // chunks of dense models, and of MoE models with a BF16 projection, #469; ggml's bits).
        let bf16_out = || {
            n >= SHARE_BF16_MIN_N
                && self
                    .lw(il, "attn_output.weight")
                    .is_ok_and(|w| linear::bf16_join_fits(w, o))
        };
        if !tap.on && (!hp.moe || bf16_out()) && fused::gate_bf16_fits(gate_view, o_pre) {
            let ob = fused::gate_bf16(ctx, gate_view, o_pre, false);
            ctx.set_shared_cast(o, types::BF16, ob);
        }
        // `--fp8-act a8-dynamic` prefill: its per-token FP8 codes from one op too; with
        // `--dense-fp8-prompt` (#1183), MoE models' too, and there from the sparse attention
        // op itself where `o` is its output (the same codes, the output not written).
        if !tap.on && fp8_act::gate_fits(gate_view, o_pre) {
            let twin = self.twin_prompt_reads(il, "attn_output.weight", o);
            if (!hp.moe && self.linear.dynamic_batch(n)) || twin {
                let q = twin
                    .then(|| crate::model::qwen4::qsa_attn::gated_codes(ctx, o_pre, gate_view))
                    .flatten()
                    .unwrap_or_else(|| fp8_act::gate(ctx, gate_view, o_pre, false));
                fp8_act::share(ctx, o, q);
            }
        }
        let out = self.lmm_add(ctx, il, "attn_output.weight", o, res)?;
        tap.tap("attn_output", il, out);
        Ok(out)
    }

    /// Writes the step's K and V rows of layer `il` (from its attention input `h`, K normed
    /// and rotated, `[head_dim, n_head_kv, n]` each) to the cache. In one launch where the
    /// caches take it and nothing taps the rows ([`norm_rope::kv_append`], ggml's bits): then
    /// `None`, else the rows. `hq`: `h` quantized for its projections ([`Self::share_q8`]);
    /// `kv`: the K and V projections when the caller has them already ([`Self::lmm_dense`]).
    fn append_kv<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        hq: Option<shared_q8::Shared<'a>>,
        kv: Option<(Tensor<'a>, Tensor<'a>)>,
    ) -> Result<Option<(Tensor<'a>, Tensor<'a>)>, ModelError> {
        let (ctx, n) = (pass.ctx, pass.n);
        let hp = &self.hp;
        let d = hp.head_dim;
        let (k, v) = match kv {
            Some(kv) => kv,
            None => (
                self.lmm_q(ctx, il, "attn_k.weight", h, hq)?,
                self.lmm_q(ctx, il, "attn_v.weight", h, hq)?,
            ),
        };
        // Rows of a joined GEMM's result (prompt steps, `joined::RUNS`) are viewed in place,
        // the joined height apart.
        let heads = |x: Tensor<'a>| {
            if x.is_contiguous() {
                ctx.reshape_3d(x, d, hp.n_head_kv, n)
            } else {
                let es = x.element_size();
                ctx.view_3d(x, [d, hp.n_head_kv, n], [d as usize * es, x.nb()[1]], 0)
            }
        };
        let (k, v) = (heads(k), heads(v));
        let w = self.lw(il, "attn_k_norm.weight")?;
        let (pos, cells) = (pass.pos, pass.cells);
        let rope = self.rope_params();
        if let Some((kc, vc)) = pass.kv.direct_caches(il).filter(|&(kc, vc)| {
            !pass.tap.on && norm_rope::kv_append_fits(k, w, pos, v, kc, vc, cells, &rope)
        }) {
            let eps = hp.rms_eps;
            let node = norm_rope::kv_append(ctx, k, w, pos, v, kc, vc, cells, eps, &rope);
            pass.graph.borrow_mut().expand(node);
            return Ok(None);
        }
        // The cache writes and ggml's norm chain read contiguous rows.
        let cont = |x: Tensor<'a>| if x.is_contiguous() { x } else { ctx.cont(x) };
        let k = if norm_rope::norm_rope_fits(k, w, pos, &rope) {
            k
        } else {
            cont(k)
        };
        let v = cont(v);
        let k = self.norm_rope(ctx, k, w, pos);
        // The slot cache's write-through (docs/kv-slot-cache.md §4.4): the same rows land again
        // in the resident blocks' slots, right beside the pool's write — a no-op without
        // `--kv-slot-cache`. The fused `kv_append` path above needs no hook: a slot region
        // implies a host tier, and `direct_caches` is `None` with one.
        // The fused write-through (docs §10 item 5): with a slot region, one launch
        // writes the pool and the resident slots; without one (or under the bypass) the
        // pool's own write stands.
        let fused = if !pass.kv.slot_bypass() {
            crate::model::qwen4::qsa_slot::append(
                ctx,
                &mut pass.graph.borrow_mut(),
                pass.kv,
                il,
                k,
                v,
                cells,
                pass.kv.cache_row(il),
            )
        } else {
            None
        };
        match fused {
            Some(node) => *pass.kv_mirror.borrow_mut() = Some(node),
            None => pass
                .kv
                .write(ctx, &mut pass.graph.borrow_mut(), il, k, v, cells),
        }
        Ok(Some((k, v)))
    }

    /// The attention layers' RoPE of `mul(rms_norm(x), w)` (`x` `[d, heads, n]`, rows
    /// contiguous), at positions `pos`: one launch ([`norm_rope::norm_rope`]) where it fits,
    /// else ggml's chain; the same bits either way.
    pub(crate) fn norm_rope<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        w: Tensor<'a>,
        pos: Tensor<'a>,
    ) -> Tensor<'a> {
        let rope = self.rope_params();
        if norm_rope::norm_rope_fits(x, w, pos, &rope) {
            return norm_rope::norm_rope(ctx, x, w, pos, self.hp.rms_eps, &rope);
        }
        self.rope(ctx, ctx.mul(ctx.rms_norm(x, self.hp.rms_eps), w), pos)
    }

    /// [`Self::rope`]'s parameters, for the fused kernels.
    pub(crate) fn rope_params(&self) -> norm_rope::Rope {
        let hp = &self.hp;
        norm_rope::Rope {
            n_dims: hp.n_rot,
            sections: hp.rope_sections,
            mode: ROPE_IMROPE,
            freq_base: hp.rope_freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
        }
    }

    /// Multi-section RoPE of `t` (`[head_dim, heads, n]`) at positions `pos`, as the attention
    /// layers apply it.
    pub(crate) fn rope<'a>(&self, ctx: &'a Context, t: Tensor<'a>, pos: Tensor<'a>) -> Tensor<'a> {
        let hp = &self.hp;
        ctx.rope_multi(
            t,
            pos,
            hp.n_rot,
            hp.rope_sections,
            ROPE_IMROPE,
            hp.n_ctx_train,
            hp.rope_freq_base,
            1.0,
            0.0,
            1.0,
            32.0,
            1.0,
        )
    }

    /// Writes the step's K/V rows of layer `il` (from its attention input `h`) to the cache,
    /// and nothing else: [`Self::attention`] for steps whose rows need no output.
    pub(crate) fn write_kv<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<(), ModelError> {
        let users = ["attn_k.weight", "attn_v.weight"];
        let hq = self.share_q8(pass.ctx, pass.tap.on, il, &users, h);
        self.append_kv(pass, il, h, hq, None)?;
        Ok(())
    }

    /// Attention of every group's queries `q` (`[head_dim, n_head, n]`) over its sequences'
    /// cached K/V of layer `il` (this step's rows already written), causal; `[head_dim ×
    /// n_head, n]`. `iq`: the indexer queries of a sparse-attention layer
    /// ([`Arch::index_query`]).
    pub(crate) fn attend<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        q: Tensor<'a>,
        iq: Option<Tensor<'a>>,
    ) -> Result<Tensor<'a>, ModelError> {
        let ctx = pass.ctx;
        let hp = &self.hp;
        let d = hp.head_dim;
        let mut outs = Vec::new();
        for (gi, (off, sh)) in pass.groups().enumerate() {
            let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
            let qnb = q.nb();
            let q = ctx.view_3d(
                q,
                [d, hp.n_head, nt * ns],
                [qnb[1], qnb[2]],
                off as usize * qnb[2],
            );
            let q = ctx.reshape_4d(q, [d, hp.n_head, nt, ns]);
            let (mask, blocks) = match pass.attn[gi] {
                AttnInputs::Gather { mask, blocks, .. } => (mask, blocks),
                AttnInputs::Paged {
                    table,
                    n_past,
                    scratch,
                    ..
                } => {
                    let (k, v) = pass.kv.pools(il);
                    let tier = pass.kv.paged_tier(il);
                    // TurboQuant caches (#552): their own op (the MTP head's take-in rows all
                    // computed; sparse layers do not read them, which startup checks).
                    if let Some(tq) = pass.kv.tq(il).filter(|_| iq.is_none()) {
                        let window = if il == hp.n_layer { self.mtp_window } else { 0 };
                        let o = paged::tq::attention(
                            ctx,
                            q,
                            k,
                            v,
                            table,
                            n_past,
                            tq,
                            1.0 / (d as f32).sqrt(),
                            window,
                            0,
                        );
                        outs.push(ctx.reshape_2d(o, d * hp.n_head, nt * ns));
                        continue;
                    }
                    let o = match iq {
                        Some(iq) => {
                            hp.arch
                                .sparse_paged(self, pass, il, gi, iq, [q, k, v], table)?
                        }
                        None => match pass
                            .split
                            .filter(|_| il == hp.n_layer && sh.n_tok > 1 && sh.last_only)
                        {
                            // The MTP head's take-in rows only write their K/V: the last
                            // rows' attention alone.
                            Some(split) => paged::attention_last(
                                ctx,
                                q,
                                k,
                                v,
                                table,
                                n_past,
                                scratch,
                                1.0 / (d as f32).sqrt(),
                                self.mtp_window,
                                tier,
                                split,
                            ),
                            // The MTP head (layer n_layer) with a window: the last positions
                            // only.
                            None => paged::attention_tiered(
                                ctx,
                                q,
                                k,
                                v,
                                table,
                                n_past,
                                scratch,
                                1.0 / (d as f32).sqrt(),
                                if il == hp.n_layer { self.mtp_window } else { 0 },
                                0,
                                tier,
                            ),
                        },
                    };
                    outs.push(ctx.reshape_2d(o, d * hp.n_head, nt * ns));
                    continue;
                }
            };
            let (k, vt) = pass.kv.read(ctx, il, blocks, sh.n_kv as i64, ns);
            // [d, tokens, heads, seqs]; GQA via mul_mat broadcasting over dim 2.
            let q = ctx.permute(q, [0, 2, 1, 3]);
            let k = ctx.permute(k, [0, 2, 1, 3]);
            let kq = ctx.mul_mat(k, q);
            let mask = match iq {
                Some(iq) => hp.arch.sparse_mask(self, pass, il, gi, iq, mask)?,
                None => mask,
            };
            let kq = ctx.soft_max_ext(kq, mask, 1.0 / (d as f32).sqrt(), 0.0);
            let kqv = ctx.mul_mat(vt, kq); // [d, tokens, n_head, seqs]
            outs.push(ctx.cont_2d(ctx.permute(kqv, [0, 2, 1, 3]), d * hp.n_head, nt * ns));
        }
        Ok(concat_cols(ctx, outs))
    }

    /// Dense SwiGLU FFN.
    pub(crate) fn ffn<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        self.ffn_fused(ctx, il, h, linear::FfnFusion::default())
    }

    /// [`Self::ffn`] with `fusion`'s residual added to its output (in the down projection's
    /// epilogue where [`linear::Linear::mul_mat_add`] fuses it) and its norm in the W4A4
    /// SwiGLU's quantization ([`linear::Linear::swiglu_ffn_fused`]); `h` is that norm's output.
    pub(crate) fn ffn_fused<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
        fusion: linear::FfnFusion<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let weight = |name: &str| -> Result<_, ModelError> {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            Ok((self.w(&name)?, scale, name))
        };
        let (wg, sg, gn) = weight("ffn_gate.weight")?;
        let (wu, su, un) = weight("ffn_up.weight")?;
        let (wd, sd, dn) = weight("ffn_down.weight")?;
        if let Some(out) = self.linear.swiglu_ffn_fused(
            ctx,
            (&gn, wg, sg),
            (&un, wu, su),
            (&dn, wd, sd),
            h,
            fusion,
        ) {
            return Ok(out);
        }
        // gate, up, then one SwiGLU (llama.cpp's build_ffn): ggml-cuda fuses the three into
        // one matvec kernel in decode steps.
        let gate = self.lmm(ctx, il, "ffn_gate.weight", h)?;
        let up = self.lmm(ctx, il, "ffn_up.weight", h)?;
        // Verify steps of 5-8 tokens on a GB10: the SwiGLU in the NVFP4 down matvec's
        // quantization (#689).
        if let Some(out) = self
            .linear
            .swiglu_down_mvq(ctx, &dn, wd, sd, gate, up, fusion.res)
        {
            return Ok(out);
        }
        let act = ctx.swiglu_split(gate, up);
        // The down projection's BF16 input in one kernel (sm_80+ prompt chunks of dense
        // models; ggml's bits).
        if !self.hp.moe && fused::gate_bf16_fits(gate, up) {
            ctx.set_shared_cast(act, types::BF16, fused::gate_bf16(ctx, gate, up, true));
        }
        // `--fp8-act a8-dynamic` prefill: its per-token FP8 codes from one op too.
        if !self.hp.moe && self.linear.dynamic_batch(gate.ne()[1]) && fp8_act::gate_fits(gate, up) {
            fp8_act::share(ctx, act, fp8_act::gate(ctx, gate, up, true));
        }
        self.lmm_add(ctx, il, "ffn_down.weight", act, fusion.res)
    }

    /// Whether [`Self::ffn_fused`] of layer `il` over `n` tokens normed from `h` by `nw`
    /// ([`linear::FfnFusion::norm`]) runs the W4A4 SwiGLU with the norm in its quantization
    /// ([`linear::Linear::a4_swiglu_norm`]), so that a finish can quantize the rows for it
    /// ([`linear::FfnFusion::quant`], #1133).
    pub(crate) fn a4_swiglu_norm(&self, il: usize, n: i64, h: Tensor<'_>, nw: Tensor<'_>) -> bool {
        let weight = |name: &str| {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            self.w(&name).ok().map(|w| (w, scale, name))
        };
        let (Some((wg, sg, gn)), Some((wu, su, un)), Some((wd, sd, dn))) = (
            weight("ffn_gate.weight"),
            weight("ffn_up.weight"),
            weight("ffn_down.weight"),
        ) else {
            return false;
        };
        self.linear
            .a4_swiglu_norm((&gn, wg, sg), (&un, wu, su), (&dn, wd, sd), n, (h, nw))
    }

    /// Layer `il`'s GeGLU FFN (`ffn_gate`, `ffn_up`, `ffn_down`) over `h` as
    /// [`linear::Linear::geglu_ffn_fused`] runs it, or `None` where it does not (the caller
    /// builds the unfused chain).
    pub(crate) fn geglu_ffn_fused<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
        norm: Option<(Tensor<'a>, Tensor<'a>, f32)>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let weight = |name: &str| -> Result<_, ModelError> {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            Ok((self.w(&name)?, scale, name))
        };
        let (wg, sg, gn) = weight("ffn_gate.weight")?;
        let (wu, su, un) = weight("ffn_up.weight")?;
        let (wd, sd, dn) = weight("ffn_down.weight")?;
        Ok(self
            .linear
            .geglu_ffn_fused(ctx, (&gn, wg, sg), (&un, wu, su), (&dn, wd, sd), h, norm))
    }

    /// Layer `il`'s weights `names` over one input `h`, as
    /// [`linear::Linear::mul_mat_multi`] runs them (one W4A4 op; `norm` as there), or `None`
    /// where it does not (the caller runs [`Self::lmm`] for each).
    pub(crate) fn lmm_multi<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        names: &[&str],
        h: Tensor<'a>,
        norm: Option<(Tensor<'a>, Tensor<'a>, f32)>,
    ) -> Result<Option<Vec<Tensor<'a>>>, ModelError> {
        let mut ws = Vec::new();
        for name in names {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            ws.push((self.w(&name)?, scale, name));
        }
        let refs: Vec<_> = ws.iter().map(|(w, s, n)| (n.as_str(), *w, *s)).collect();
        Ok(self.linear.mul_mat_multi(ctx, &refs, h, norm))
    }

    /// [`Self::lmm_multi`] of a part of a step, normed in its quantization
    /// ([`linear::Linear::mul_mat_multi_part`]): `norm`'s residual holds the step's columns
    /// from `col0` of `n`; `into`: the node of another part. The node, or `None` where it does
    /// not run so.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lmm_multi_part<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        names: &[&str],
        norm: (Tensor<'a>, Tensor<'a>, f32),
        n: i64,
        col0: i64,
        into: Option<Tensor<'a>>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let mut ws = Vec::new();
        for name in names {
            let name = format!("blk.{il}.{name}");
            let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
            ws.push((self.w(&name)?, scale, name));
        }
        let refs: Vec<_> = ws.iter().map(|(w, s, n)| (n.as_str(), *w, *s)).collect();
        let x = norm.0;
        Ok(self
            .linear
            .mul_mat_multi_part(ctx, &refs, x, norm, n, col0, into))
    }

    /// The weights `names` of layer `il` for which [`Self::lmm_multi_part`] makes its node
    /// ([`crate::model::nvfp4_a4::multi_part_outputs`] reads the outputs).
    pub(crate) fn lmm_multi_weights<'a>(
        &'a self,
        il: usize,
        names: &[&str],
    ) -> Result<Vec<(Tensor<'a>, Option<Tensor<'a>>)>, ModelError> {
        names
            .iter()
            .map(|name| {
                let name = format!("blk.{il}.{name}");
                let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
                Ok((self.w(&name)?, scale))
            })
            .collect()
    }

    /// Whether layer `il`'s weight `name` runs on Legion's W4A4 dense kernels at a batch of `n`
    /// tokens ([`linear::Linear::a4_dense`]: every token the same bits at every such batch).
    pub(crate) fn a4_dense(&self, il: usize, name: &str, n: i64) -> bool {
        let name = format!("blk.{il}.{name}");
        let Ok(w) = self.w(&name) else {
            return false;
        };
        let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
        self.linear.a4_dense(&name, w, scale, n)
    }

    /// Whether layer `il`'s weight `name` runs [`Self::mm`] on a batch of `n` tokens as the FP8
    /// W8A8 GEMM with per-token activation scales ([`linear::Linear::fp8_dense`]: every token
    /// the same bits at every such batch).
    pub(crate) fn fp8_dense(&self, il: usize, name: &str, n: i64) -> bool {
        let name = format!("blk.{il}.{name}");
        let Ok(w) = self.w(&name) else {
            return false;
        };
        let base = name.strip_suffix(".weight").unwrap_or(&name);
        let has_input_scale = self.w(&format!("{base}.input_scale")).is_ok();
        self.linear.fp8_dense(&name, w, has_input_scale, n)
    }

    pub(crate) fn moe<'a>(
        &'a self,
        ctx: &'a Context,
        tap: &Tap<'a>,
        graph: &std::cell::RefCell<Graph<'a>>,
        il: usize,
        h: Tensor<'a>,
        n: i64,
        prompt: bool,
    ) -> Result<Tensor<'a>, ModelError> {
        self.moe_rows(ctx, tap, graph, il, h, n, None, prompt)
    }

    /// [`Self::moe`] with a verify step's row map (I32 `[n]`, [`pad_rows::map`]): Legion's
    /// NVFP4 expert kernels route each row's expert work as the row it names (padding rows as
    /// their sequences' first rows), the same bits for every row that names itself; so does
    /// Legion's expert matvec over an expert cache with `--moe-pad-remap-tiered` (opt-in, not
    /// byte-identical end to end). With `--moe-pad-skip-tiered` (opt-in) that matvec skips the
    /// padding rows' pairs of experts no real row chose instead (`pad_rows::skip_tiered`).
    /// `prompt` ([`Pass::prompt_only`]): every group of the pass is a prompt step, the only
    /// passes `--nvfp4-expert-rows-bf16` gives BF16 expert rows (decode and verify rows stay
    /// F32, #1183).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_rows<'a>(
        &'a self,
        ctx: &'a Context,
        tap: &Tap<'a>,
        graph: &std::cell::RefCell<Graph<'a>>,
        il: usize,
        h: Tensor<'a>,
        n: i64,
        rows: Option<Tensor<'a>>,
        prompt: bool,
    ) -> Result<Tensor<'a>, ModelError> {
        let hp = &self.hp;
        let used = hp.n_expert_used;
        let router = !tap.on && hp.n_expert <= fused::ROUTER_MAX_EXPERTS;
        let gate_w = self.lw(il, "ffn_gate_inp_shexp.weight")?;
        let gate_op = !tap.on && fused::shexp_gate_on(gate_w);
        // `--tp-moe-ep` (#798): this rank holds a share of the layer's experts.
        let ep = self.tp_ep.as_ref().filter(|ep| {
            self.lw(il, "ffn_up_exps.weight")
                .is_ok_and(|up| ep.cuts(up))
        });
        if ep.is_some() && self.experts.is_some() {
            return Err(ModelError::Unsupported(
                "--tp-moe-ep with an expert cache".into(),
            ));
        }
        // `--decode-fuse` (#773): the joined router and gate matmul and the layer's tail as one
        // op (`decode_fuse::moe_tail`), or else `shexp_gate`. Not with a share of the experts:
        // the tail op weighs every routed expert.
        let df = ep.is_none()
            && router
            && decode_fuse::takes(hp, n)
            && !gate_w.is_host()
            && !gate_w.is_meta();
        // One quantization of h for its MMQ projections on a GB10 (#526).
        let users = [
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_gate_inp_shexp.weight",
        ];
        let hq = self.share_q8(ctx, tap.on, il, &users, h);
        // The selection where `router_mv` made it with the logits.
        let mut routed = None;
        // Small steps: the router's and the shared expert's gate logits from one matmul (#256),
        // where the fused router and gate ops read their strided rows.
        let (logits, gate_logit) = match (router && (gate_op || df))
            .then(|| {
                let pair = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight");
                self.lmm_joined(ctx, il, pair.0, pair.1, h)
            })
            .flatten()
        {
            Some((l, g)) => (l, Some(g)),
            // Steps of 1-3 tokens: the router's matmul and selection as one op (#836).
            // Both read the router's BF16 copy where it has one ([`router_bf16`]): the same bits.
            None => match self
                .plain_weight(il, "ffn_gate_inp.weight")
                .filter(|&w| router && router_mv::takes(w, h, used, il))
            {
                Some(rw) => {
                    let rw = self
                        .router_bf16(il, rw)
                        .filter(|&b| router_mv::fits(b, h, used))
                        .unwrap_or(rw);
                    let (l, ids, w) = router_mv::router_mv(ctx, rw, h, used, il);
                    routed = Some((ids, w));
                    (l, None)
                }
                // Steps of 4-16 tokens: ggml's F32 matmul as `dense_mv` computes it (#836).
                None => match self
                    .plain_weight(il, "ffn_gate_inp.weight")
                    .filter(|_| router)
                    .and_then(|w| self.router_bf16(il, w))
                    .filter(|&b| dense_mv::takes_wide(b, h))
                {
                    Some(b) => (dense_mv::mul_mat_wide(ctx, b, h), None),
                    // Steps of 17+ tokens, which ggml-cuda runs on cuBLAS: Legion's kernel
                    // with `--legion-router` (#1183, opt-in: other bits).
                    None => match self
                        .plain_weight(il, "ffn_gate_inp.weight")
                        .filter(|_| router)
                        .and_then(|w| self.router_bf16(il, w))
                        .filter(|&b| legion_router::takes(b, h))
                    {
                        Some(b) => (legion_router::mul_mat(ctx, b, h), None),
                        // On a `--prompt-step-grid`, once per grid cell (#1375): a cell's
                        // logits then have a grid-sized step's bits.
                        None => {
                            let name = "ffn_gate_inp.weight";
                            let q8 = hq.is_some_and(|q| {
                                self.plain_weight(il, name).is_some_and(|w| q.takes(w))
                            });
                            if q8 {
                                (self.lmm_q(ctx, il, name, h, hq)?, None)
                            } else {
                                let l =
                                    router_cells::mul_mat(ctx, h, |x| self.lmm(ctx, il, name, x))?;
                                (l, None)
                            }
                        }
                    },
                },
            },
        };
        tap.tap("ffn_moe_logits", il, logits);
        // On CUDA `router_mv`'s weights node launches the one kernel that writes the logits,
        // the ids and the weights; its logits and ids nodes launch nothing.
        let by_router_mv = routed.is_some();
        let (selected, w) = if !router {
            // ggml's chain, whose steps the taps name
            let probs = ctx.soft_max(logits);
            let selected = ctx.argsort_top_k(probs, used as i32);
            tap.tap("ffn_moe_probs", il, probs);
            tap.tap("ffn_moe_topk", il, selected);
            let w = ctx.get_rows(ctx.reshape_3d(probs, 1, hp.n_expert, n), selected);
            let w = ctx.reshape_2d(w, used, n);
            (
                selected,
                ctx.div(w, ctx.clamp(ctx.sum_rows(w), 6.103_515_6e-5, f32::INFINITY)),
            )
        } else if let Some(r) = routed {
            r
        } else {
            // With `--nvfp4-once` the top-k kernel also writes the routing plan of the NVFP4
            // expert ops (#836), which then launch without building one.
            let plan =
                ep.is_none() && self.experts.is_none() && nvfp4_once::plan_fits(gate_w, used, n);
            // Joined top-k and weights (#814): the weights go into the graph below, before
            // the experts pull the ids in (not with `--decode-fuse`, which adds the ids).
            fused::router_planned(ctx, logits, used, plan, !df)
        };
        tap.tap("ffn_moe_weights_norm", il, w);
        let w2 = w;
        let mut w = ctx.reshape_3d(w, 1, used, n);
        // Into the graph now, before the experts pull the ids in. On ggml's chain this keeps
        // llama.cpp's order (softmax, reshape, argsort, view, get_rows, then the norm), which
        // ggml-cuda runs as one fused top-k MoE kernel instead of nine (with
        // `--stable-fusions`, whatever the layout).
        if router {
            // With `--decode-fuse` the tail op finds the weights itself, but `router_mv`'s
            // weights node goes in all the same: without it nothing wrote the logits and ids
            // the experts and the tail read (#1243: an MMU fault on compute capability 9.0+,
            // where steps of 1-3 tokens take `router_mv`).
            graph
                .borrow_mut()
                .expand(if df && !by_router_mv { selected } else { w });
        } else {
            stable_fusions::pin_router(graph, logits, w);
        }
        // `--moe-route-record` (#803): the router's choices, copied out for `legion ep-place`.
        if route_rec::on() {
            let rec = route_rec::record(ctx, il, hp.n_expert as usize, selected);
            graph.borrow_mut().expand(rec);
        }

        let x = ctx.reshape_3d(h, hp.n_embd, 1, n);
        // h's Q8_1 blocks, where the hyper-connection mixer wrote them (#819): the routed
        // experts' SwiGLU op reads them instead of quantizing h again.
        let h_q8_1 = (q8_group::part(hp.arch.name(), q8_group::PART_EXPERTS)
            && q8_group::has_quantized(ctx, h))
        .then(|| q8_group::quantized(ctx, h));
        let fused = self.fused_moe(n);
        // `--mtp-moe-fused-rows` (#858): an MTP head's passes from that many rows on.
        let fused = if mtp_moe::is_head(il, hp.n_layer) {
            let floor = mtp_moe::rows();
            mtp_moe::choose(self.moe_kernel, fused, n, floor, cfg!(feature = "cuda"))
        } else {
            fused
        };
        // The fused op's result is weighted and summed already; the graph path's is per expert.
        let mut summed = None;
        // The shared expert's output and gate logits if built before the experts, and whether
        // the fused op added them.
        let mut shexp_built = None;
        let mut shexp_summed = false;
        // `--hc-fuse` (#774; qwen4exp on a V100, or on sm_80+, #826): the gated
        // shared expert added in the fused op's sum (ggml's sigmoid, mul and add bits, #526),
        // so the op's result is the layer's whole output, which the next hyper-connection norm
        // then makes from the op's pairs.
        // Steps the fused op takes only: smaller (decode) steps keep main's graph.
        let hc_fuse = fused.is_some()
            && !tap.on
            && !gate_op
            && !df
            && crate::model::qwen4::hc_fuse()
            && crate::model::qwen4::params(hp).is_some();
        // `--router-side` (#1371; the default on an RTX 40): the router's kernel on a side
        // stream while the shared expert, which reads only h too, goes into the graph here,
        // before the routed experts, on the compute stream; a join before the routed experts
        // brings the side stream back (it keeps the router's nodes and input allocated until
        // then). The same kernels, so the same bits.
        if let Some((ids, wts)) = routed
            && router_mv::side()
            && fused.is_none()
            && !df
            && ep.is_none()
            && gate_logit.is_none()
            && shexp_built.is_none()
        {
            let (sh, g) = self.shexp(ctx, il, h, hq, None)?;
            router_mv::set_side(wts);
            // Expanded, the join pulls in sh's chain and then g's, the order `shexp` made them.
            let join = l2_prefetch::side_join(ctx, sh, &[g, logits, ids, wts, h]);
            graph.borrow_mut().expand(join);
            shexp_built = Some((sh, g));
        }
        let experts = if let Some(t) = self.experts.as_ref().and_then(|r| r.layer(il)) {
            // Tiered: cached experts from VRAM slots, the others from host memory in place.
            // With `--moe-pad-remap-tiered`, a verify step whose experts all run on Legion's
            // expert matvec looks up its padding rows as their sequences' first rows
            // (`pad_rows`; not byte-identical end to end, see there).
            // With `--moe-pad-skip-tiered` (opt-in) such a step hands the matvec its row map
            // instead (`skip`), which skips the padding rows' pairs of experts no real row chose
            // and computes the others as without it (see `pad_rows`).
            let mv_rows = rows.filter(|r| {
                r.ne()[0] == selected.ne()[1]
                    && fused.is_none()
                    && !t.scaled()
                    && !t.gathers(n)
                    && !t.stages(n)
                    && t.cpu_share(n).is_none()
                    && expert_mv::glu_down_fits(t.weight(1), t.weight(0), t.weight(2), x, selected)
            });
            let pad = mv_rows.filter(|_| pad_rows::tiered());
            let skip =
                mv_rows.filter(|&r| pad_rows::skip_tiered() && expert_mv::pad_fits(r, selected));
            let ids = t.remap_rows(ctx, graph, selected, n, pad);
            let refs = |w: [Tensor<'a>; 3]| moe_ffn::ExpertRefs {
                up: w[0],
                gate: w[1],
                down: w[2],
                table: None,
            };
            let ok =
                |w: [Tensor<'a>; 3]| fused.is_some() && !t.scaled() && moe_ffn::supported(&refs(w));
            let tiered = [t.weight(0), t.weight(1), t.weight(2)];
            // A big step reads uncached experts from staged VRAM copies.
            if ok(tiered) {
                let shexp = if hc_fuse {
                    let (sh, g) = self.shexp(ctx, il, h, hq, gate_logit)?;
                    shexp_built = Some((sh, g));
                    Some(moe_ffn::Shexp { sh, g }).filter(|s| moe_ffn::shexp_fits(s, hp.n_embd, n))
                } else {
                    None
                };
                // The bounded host tier has no staged copies: its prompt chunks run the fused
                // op in place, over the RAM slots and the staging buffer.
                let in_place = t.bounded() && n >= HOST_TIER_FUSED_TOKENS;
                // A short prompt's lend (#37) stages with an unlent step's ops: the fused op
                // only where an unlent step runs it in place, else the products below.
                let staged_fused = !t.short_lend() || fused == Some(MoeKernel::Fused) || in_place;
                // With split waits, the op itself waits for each piece of the layer's copy.
                if staged_fused {
                    summed = t.staged_split(ctx, graph, h, n, |x, ws, stage| {
                        let (pair, stage) = (self.moe_pair_out, Some(stage));
                        moe_ffn::moe_ffn_staged_shexp(ctx, x, ids, w2, refs(ws), pair, stage, shexp)
                    });
                }
                if summed.is_none() && staged_fused {
                    // A short step copies only the experts it routes to (`route_gate`).
                    summed = t.staged_routed(ctx, graph, h, Some(selected), n, |x, ws| {
                        let pair = self.moe_pair_out;
                        moe_ffn::moe_ffn_shexp(ctx, x, ids, w2, refs(ws), pair, shexp)
                    });
                }
                if summed.is_none() && (fused == Some(MoeKernel::Fused) || in_place) {
                    // Forced: in place (on a GPU, host experts over the link).
                    summed = Some(moe_ffn::moe_ffn_shexp(
                        ctx,
                        h,
                        ids,
                        w2,
                        refs(tiered),
                        self.moe_pair_out,
                        shexp,
                    ));
                }
                shexp_summed = summed.is_some() && shexp.is_some();
            }
            if summed.is_some() {
                None
            } else {
                let staged = if t.scaled() {
                    // NVFP4 with a scale pool (`--nvfp4-stage`): its staged copies keep
                    // the tiered tensor's id space, so the pool reads with the same ids as the
                    // weights and each product is exactly the in-place one below, from VRAM.
                    t.staged_routed(ctx, graph, x, Some(selected), n, |x, ws| {
                        let mm = |k: usize, w: Tensor<'a>, x: Tensor<'a>| {
                            self.linear
                                .mul_mat_id(
                                    ctx,
                                    &format!(
                                        "blk.{il}.{}.weight",
                                        crate::residency::experts::KINDS[k]
                                    ),
                                    w,
                                    t.scale(k),
                                    x,
                                    ids,
                                )
                                .expect("tiered NVFP4 staged experts")
                        };
                        let up = mm(0, ws[0], x);
                        let gate = mm(1, ws[1], x);
                        mm(2, ws[2], ctx.mul(ctx.silu(gate), up))
                    })
                } else if t.short_lend() {
                    // A short prompt's lend: the products `mm` below takes for steps past the
                    // small steps' kernels (`residency::experts::short_stage_min`), over the
                    // staged copies (indexed like the tiered tensors).
                    t.staged_routed(ctx, graph, x, Some(selected), n, |x, ws| {
                        let mm = |w: Tensor<'a>, x: Tensor<'a>| {
                            if mmq_ids::usable(w, x, ids) {
                                mmq_ids::mul_mat_id(ctx, w, x, ids)
                            } else {
                                ctx.mul_mat_id(w, x, ids)
                            }
                        };
                        let up = mm(ws[0], x);
                        let gate = mm(ws[1], x);
                        mm(ws[2], ctx.mul(ctx.silu(gate), up))
                    })
                } else {
                    t.staged_experts(ctx, graph, x, ids, selected, n)
                };
                match staged {
                    Some(out) => Some(out),
                    None => {
                        // Small steps: Legion's expert matvec reads the misses at the link rate.
                        let mm = |k: usize, x: Tensor<'a>| {
                            let w = t.weight(k);
                            if let Some(s) = t.scale(k) {
                                // NVFP4 with a scale pool: the plain path's op, hint and
                                // scale tail, the pool read with the remapped ids.
                                return self
                                    .linear
                                    .mul_mat_id(
                                        ctx,
                                        &format!(
                                            "blk.{il}.{}.weight",
                                            crate::residency::experts::KINDS[k]
                                        ),
                                        w,
                                        Some(s),
                                        x,
                                        ids,
                                    )
                                    .expect("tiered NVFP4 experts");
                            }
                            if !t.gathers(n) && expert_mv::fits(w, x, ids) {
                                expert_mv::mul_mat_id_tiered(ctx, w, x, ids, t.n_slots())
                            } else if !t.gathers(n) && mmq_ids::usable(w, x, ids) {
                                // `--expert-mmq` (#814): ggml's MMQ bits, reading each
                                // expert's rows once for only its own tokens.
                                mmq_ids::mul_mat_id(ctx, w, x, ids)
                            } else if !t.gathers(n)
                                && t.n_slots() >= t.n_expert()
                                && t.home()
                                && mmid_group::usable(w, x, ids)
                            {
                                // `--expert-grouped` (#1369): prompt steps' experts in a few
                                // launches with the bits of ggml's per-expert loop. Only where
                                // every expert has a cache slot: with host-resident experts
                                // the VRAM is tight and its scratch slowed prompts down. And
                                // only while the table reads them all from those slots: after
                                // a long prompt's lend, until the refill is taken in, every
                                // lent expert is read from host memory, where the op was
                                // slower than ggml's loop (+0.2 s on a short prompt).
                                mmid_group::mul_mat_id(ctx, w, x, ids)
                            } else {
                                t.mul_mat_id(ctx, k, x, ids)
                            }
                        };
                        let (w_up, w_gate) = (t.weight(0), t.weight(1));
                        // The missed experts on a side stream beside the cached ones (#253).
                        let w = [w_gate, w_up, t.weight(2)];
                        // The host computes a share of the missed experts (#268, opt-in).
                        // Laid out as the plain path below (the same pre-quantized gate and
                        // up, no memory of its own), so ggml's fusions see the same graph.
                        let shared = t.cpu_share(n).and_then(|share| {
                            let xq =
                                h_q8_1.filter(|&q| expert_mv::glu_preq_fits(w_gate, x, ids, q));
                            let layer = cpu_share::ops::ShareLayer {
                                n_slots: t.n_slots(),
                                n_expert: t.share_experts(),
                                layer: il,
                                threshold: share,
                            };
                            cpu_share::ops::glu_down(ctx, w, (x, ids, xq), t.share_ids()?, layer)
                        });
                        let split = shared.or_else(|| {
                            (!t.gathers(n) && !t.scaled())
                                .then(|| {
                                    expert_mv::overlap::glu_down_tiered(ctx, w, x, ids, t.n_slots())
                                })
                                .flatten()
                        });
                        split.or_else(|| {
                            let act = if !t.gathers(n) && expert_mv::glu_fits(w_gate, w_up, x, ids)
                            {
                                let preq =
                                    h_q8_1.filter(|&q| expert_mv::glu_preq_fits(w_gate, x, ids, q));
                                match preq {
                                    Some(q) => expert_mv::glu_tiered_preq_pad(
                                        ctx,
                                        w_gate,
                                        w_up,
                                        x,
                                        ids,
                                        t.n_slots(),
                                        q,
                                        skip,
                                    ),
                                    None => expert_mv::glu_tiered_pad(
                                        ctx,
                                        w_gate,
                                        w_up,
                                        x,
                                        ids,
                                        t.n_slots(),
                                        skip,
                                    ),
                                }
                            } else {
                                let up = mm(0, x);
                                let gate = mm(1, x);
                                ctx.mul(ctx.silu(gate), up)
                            };
                            let down = t.weight(2);
                            match skip {
                                Some(_) if !t.gathers(n) && expert_mv::fits(down, act, ids) => {
                                    Some(expert_mv::mul_mat_id_tiered_pad(
                                        ctx,
                                        down,
                                        act,
                                        ids,
                                        t.n_slots(),
                                        skip,
                                    ))
                                }
                                _ => Some(mm(2, act)),
                            }
                        })
                    }
                }
            }
        } else {
            let refs = moe_ffn::ExpertRefs {
                up: self.lw(il, "ffn_up_exps.weight")?,
                gate: self.lw(il, "ffn_gate_exps.weight")?,
                down: self.lw(il, "ffn_down_exps.weight")?,
                // With a share of the experts, the others' pairs are skipped.
                table: ep.map(|ep| ep.table(il)),
            };
            // Per-expert scales (NVFP4 checkpoints) stay on the mul_mat_id path, and so do
            // experts read in place from host memory unless forced.
            let scaled = ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"]
                .iter()
                .any(|k| self.w(&format!("blk.{il}.{k}.scale")).is_ok());
            let place_ok = fused == Some(MoeKernel::Fused) || !refs.up.is_host();
            // With a share of the experts on CUDA, decode and verify steps take Legion's expert
            // matvec over the share (the router's ids as they are: the others' pairs skipped,
            // their rows 0), where the row split takes ggml's mmvq; the fused op is slower for
            // 1-3 tokens (#798). A forced fused op (`--moe-kernel fused`) keeps every step.
            let ep_mv = ep.filter(|_| {
                fused.is_none()
                    && !scaled
                    && expert_mv::share_fits(refs.gate, refs.up, refs.down, x, selected)
            });
            // Bigger steps take the fused op: it skips the others' pairs, and ggml-cuda's
            // mul_mat_id cannot take the remapped ids below (its grouping counts an expert once
            // per token).
            let ep_fused = ep.is_some() && ep_mv.is_none() && cfg!(feature = "cuda");
            let fuses = ep_mv.is_none()
                && (fused.is_some() || ep_fused)
                && !scaled
                && place_ok
                && moe_ffn::supported(&refs);
            // Per-expert scales (an NVFP4 checkpoint's experts, #1150) keep the remap below,
            // where every expert matmul of the step takes each (token, slot) pair on its own.
            let ep_pairs = ep_fused
                && scaled
                && ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"]
                    .iter()
                    .all(|k| {
                        let name = format!("blk.{il}.{k}.weight");
                        let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
                        self.w(&name)
                            .is_ok_and(|w| self.linear.mmid_per_pair(&name, w, scale, n))
                    });
            if ep_fused && !fuses && !ep_pairs {
                return Err(ModelError::Unsupported(format!(
                    "--tp-moe-ep: layer {il}'s experts on the fused expert op"
                )));
            }
            // The weight, scale and name of layer `il`'s expert stack `name`.
            let weight = |name: &str| -> Result<_, ModelError> {
                let name = format!("blk.{il}.{name}");
                let scale = linear::scale_name(&name).and_then(|s| self.w(&s).ok());
                Ok((self.w(&name)?, scale, name))
            };
            // Those pairs on Legion's grouped NVFP4 kernels (#1176): the others' ids -1, which
            // the kernels skip (their rows 0), instead of computing them on the rank's first
            // expert. The same bits for the rank's own pairs, and the others' add nothing
            // either way (`--no-tp-moe-ep-skip`: the remap below).
            let ep_skip = ep_pairs && tp_ep::skip() && {
                let (wg, sg, gn) = weight("ffn_gate_exps.weight")?;
                let (wu, su, un) = weight("ffn_up_exps.weight")?;
                let (wd, sd, dn) = weight("ffn_down_exps.weight")?;
                self.linear
                    .takes_skips((&gn, wg, sg), (&un, wu, su), (&dn, wd, sd), n)
            };
            // The paths below compute every routed pair: with a share of the experts (on the
            // CPU), the others' ids point into the share and their weights are zero.
            let selected = match ep {
                Some(ep) if ep_skip => {
                    let (ids, masked) = ep.remap_skips(ctx, il, selected, w2, n);
                    w = ctx.reshape_3d(masked, 1, used, n);
                    ids
                }
                Some(ep) if !fuses && ep_mv.is_none() => {
                    let (ids, masked) = ep.remap(ctx, il, selected, w2, n);
                    w = ctx.reshape_3d(masked, 1, used, n);
                    ids
                }
                _ => selected,
            };
            if let Some(ep) = ep_mv {
                let share = ep.share(il);
                let act = expert_mv::glu_share(ctx, refs.gate, refs.up, x, selected, share);
                Some(expert_mv::mul_mat_id_share(
                    ctx, refs.down, act, selected, share,
                ))
            } else if fuses {
                // On a GB10, the gated shared expert added in the op's sum (#526); with
                // `--hc-fuse` too (above).
                let shexp = if hc_fuse || (!tap.on && !gate_op && moe_ffn::shexp_sum()) {
                    let (sh, g) = self.shexp(ctx, il, h, hq, gate_logit)?;
                    shexp_built = Some((sh, g));
                    Some(moe_ffn::Shexp { sh, g }).filter(|s| moe_ffn::shexp_fits(s, hp.n_embd, n))
                } else {
                    None
                };
                shexp_summed = shexp.is_some();
                summed = Some(moe_ffn::moe_ffn_shexp(
                    ctx,
                    h,
                    selected,
                    w2,
                    refs,
                    self.moe_pair_out,
                    shexp,
                ));
                None
            } else if !scaled
                && !refs.up.is_host()
                && expert_mv::on_device()
                && n >= 2
                && expert_mv::glu_fits(refs.gate, refs.up, x, selected)
            {
                // Verify steps, experts in GPU memory: gate and up in Legion's SwiGLU expert
                // matvec (opt-in, #309), ggml's bits per op (generated text can still differ:
                // layout-dependent ggml-cuda fusions, #472); down stays on ggml.
                let act = expert_mv::glu_tiered(ctx, refs.gate, refs.up, x, selected, 0);
                Some(self.lmm_id(ctx, il, "ffn_down_exps.weight", act, selected)?)
            } else if let Some(out) = {
                // Legion's NVFP4 kernels: gate, up and the SwiGLU as one grouped op (the GEMM at
                // prefill, #483; the grouped SwiGLU mv at decode, its plan shared with the down
                // mv, #836), the same bits as the three ops below. With `ep_skip`, the ids'
                // -1 pairs skipped (`takes_skips` held above, so this path is taken).
                let (wg, sg, gn) = weight("ffn_gate_exps.weight")?;
                let (wu, su, un) = weight("ffn_up_exps.weight")?;
                let (wd, sd, dn) = weight("ffn_down_exps.weight")?;
                let (g, u, d) = ((&*gn, wg, sg), (&*un, wu, su), (&*dn, wd, sd));
                let rows = rows.filter(|r| r.ne()[0] == selected.ne()[1]);
                if ep_skip {
                    let l = &self.linear;
                    l.swiglu_ffn_id_skips(ctx, g, u, d, x, selected, rows)
                } else {
                    let bf16 = prompt && crate::model::nvfp4_mm::expert_rows_bf16(n);
                    self.linear
                        .swiglu_ffn_id(ctx, g, u, d, x, selected, rows, bf16)
                }
            } {
                Some(out)
            } else if let Some(act) = self.once_glu(ctx, il, x, selected)? {
                // Verify steps on a GB10 with `--nvfp4-once`, and decode steps there (#1241, rows
                // that fill its warps unless `--nvfp4-mv1` / `--no-nvfp4-mv1`): gate, up, their
                // scales and the SwiGLU in one op reading each routed expert once, the bits of
                // the ops below.
                Some(self.lmm_id(ctx, il, "ffn_down_exps.weight", act, selected)?)
            } else if mmvq_glu::takes(refs.gate, refs.up, n) {
                // Decode and verify steps on ggml's NVFP4 MMVQ: gate, up and the SwiGLU in the
                // order ggml-cuda fuses into one launch, the bits of the ops below (opt-in, #836).
                let gate = self.lmm_id(ctx, il, "ffn_gate_exps.weight", x, selected)?;
                let up = self.lmm_id(ctx, il, "ffn_up_exps.weight", x, selected)?;
                let act = ctx.swiglu_split(gate, up);
                Some(self.lmm_id(ctx, il, "ffn_down_exps.weight", act, selected)?)
            } else {
                let up = self.lmm_id(ctx, il, "ffn_up_exps.weight", x, selected)?;
                let gate = self.lmm_id(ctx, il, "ffn_gate_exps.weight", x, selected)?;
                let act = ctx.mul(ctx.silu(gate), up);
                Some(self.lmm_id(ctx, il, "ffn_down_exps.weight", act, selected)?)
            }
        };
        if df
            && summed.is_none()
            && let Some(experts) = experts
        {
            let (sh, g) = match shexp_built.take() {
                Some(s) => s,
                None => self.shexp(ctx, il, h, hq, gate_logit)?,
            };
            if decode_fuse::moe_tail_fits(experts, logits, selected, sh, g) {
                return Ok(decode_fuse::moe_tail(ctx, experts, logits, selected, sh, g));
            }
            shexp_built = Some((sh, g));
        }
        let out = match (summed, experts) {
            (Some(out), _) => out,
            // One rounding, whatever the layout (`--moe-combine`, #410).
            (None, Some(experts)) if fused::moe_combine_fits(experts, w) => {
                fused::moe_combine(ctx, experts, w)
            }
            (None, Some(experts)) => {
                let weighted = ctx.mul(experts, w); // [n_embd, used, n]
                let nb = weighted.nb();
                let mut out = ctx.view_2d(weighted, [hp.n_embd, n], nb[2], 0);
                for e in 1..used as usize {
                    out = ctx.add(out, ctx.view_2d(weighted, [hp.n_embd, n], nb[2], e * nb[1]));
                }
                // ggml-cuda's one-rounding fusion in every layer (`--stable-fusions`, #472).
                stable_fusions::pin_weighted_sum(graph, weighted, out);
                out
            }
            (None, None) => unreachable!("one of the paths ran"),
        };
        tap.tap("ffn_moe_out", il, out);
        if shexp_summed {
            return Ok(out);
        }

        let (sh, g) = match shexp_built {
            Some(s) => s,
            None => self.shexp(ctx, il, h, hq, gate_logit)?,
        };
        // With `--shexp-gate`, on a GPU, the sigmoid, the scaling and the sum in one op
        // (otherwise ggml's chain, as on the CPU).
        if (gate_op && fused::shexp_gate_fits(out, sh, g, gate_w))
            || (df && fused::shexp_gate_shapes(out, sh, g))
        {
            return Ok(fused::shexp_gate(ctx, out, sh, g));
        }
        // ggml's unary ops read contiguous rows: a joined matmul's are strided.
        let g = if g.is_contiguous() { g } else { ctx.cont(g) };
        let sh = ctx.mul(sh, ctx.sigmoid(g));
        tap.tap("ffn_shexp_gated", il, sh);
        Ok(ctx.add(out, sh))
    }

    /// Layer `il`'s shared expert of `h` (`hq`: `h` quantized for its projections) and its gate
    /// logits (`gate_logit`, if the router's matmul has them already): `(sh, g)`.
    fn shexp<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
        hq: Option<shared_q8::Shared<'a>>,
        gate_logit: Option<Tensor<'a>>,
    ) -> Result<(Tensor<'a>, Tensor<'a>), ModelError> {
        // As in `ffn`: one SwiGLU node, which ggml-cuda fuses with the two matvecs. Steps of
        // 2-16 tokens on a GB10 read BF16 gate and up in one dense matvec: ggml's bits (#860).
        let names = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"];
        // `--dense-fp8-prompt` (#1183): the gate and up GEMM's FP8 codes of h and the gate logit
        // from one op reading h once.
        let gate_logit = match gate_logit {
            None if h.ne()[1] > joined::MAX_TOKENS => self.shexp_codes_gate(ctx, il, h, hq),
            g => g,
        };
        // Q8_0 gate and up of 2-8 tokens on a V100 ([`q8_group::part`]): matvecs and SwiGLU in one launch
        // from h quantized once, ggml's bits (#819). One token stays on ggml, which fuses them
        // the same way, unless h's Q8_1 blocks are there already (the hyper-connection mixer's).
        let sh = match self.dense_weights(il, &names) {
            Some(ws) if dense_mv::takes_small(&ws, h) => {
                let r = dense_mv::mul_mat(ctx, &ws, h);
                ctx.swiglu_split(r[0], r[1])
            }
            Some(ws)
                if q8_group::part(self.hp.arch.name(), q8_group::PART_SHEXP)
                    && (h.ne()[1] > 1 || q8_group::has_quantized(ctx, h))
                    && q8_group::takes_swiglu(ws[0], ws[1], h) =>
            {
                // The down projection reading the SwiGLU's Q8_1 blocks (round 6).
                let down = self
                    .dense_weights(il, &[names[0], names[1], "ffn_down_shexp.weight"])
                    .map(|d| d[2])
                    .filter(|&d| {
                        q8_group::part(self.hp.arch.name(), q8_group::PART_SHEXP_DOWN)
                            && q8_group::takes_swiglu_down(ws[0], ws[1], d, h)
                    });
                if let Some(down) = down {
                    let sh = q8_group::swiglu_down(ctx, ws[0], ws[1], down, h, il);
                    let g = match gate_logit {
                        Some(g) => g,
                        None => self.lmm_q(ctx, il, "ffn_gate_inp_shexp.weight", h, hq)?,
                    };
                    return Ok((sh, g));
                }
                q8_group::swiglu(ctx, ws[0], ws[1], h)
            }
            // Prompt steps: BF16 gate and up stored back to back as one GEMM (#836, `joined`;
            // small steps keep ggml's fused matvecs and SwiGLU).
            _ => match (h.ne()[1] > joined::MAX_TOKENS)
                .then(|| self.lmm_joined(ctx, il, names[0], names[1], h))
                .flatten()
            {
                Some((gate, up)) => {
                    // `--dense-fp8-prompt` (#1183): the W8A8 GEMM's F32 gate and up rows go
                    // out 16 bytes a thread through shared memory (the same bits; plain stores,
                    // as the SwiGLU's codes read them next). A BF16 GEMM is not marked.
                    crate::model::fp8::mark_wide_store(gate);
                    let sh = ctx.swiglu_split(gate, up);
                    // `--dense-fp8-prompt` (#1183): the down projection's per-token FP8 codes
                    // from one op reading gate and up in place (the SwiGLU then not computed).
                    if self.twin_prompt_reads(il, "ffn_down_shexp.weight", sh)
                        && fp8_act::gate_fits(gate, up)
                    {
                        fp8_act::share(ctx, sh, fp8_act::gate(ctx, gate, up, true));
                    }
                    sh
                }
                None => ctx.swiglu_split(
                    self.lmm_q(ctx, il, names[0], h, hq)?,
                    self.lmm_q(ctx, il, names[1], h, hq)?,
                ),
            },
        };
        let sh = self.lmm(ctx, il, "ffn_down_shexp.weight", sh)?;
        let g = match gate_logit {
            Some(g) => g,
            None => self.lmm_q(ctx, il, "ffn_gate_inp_shexp.weight", h, hq)?,
        };
        Ok((sh, g))
    }

    /// For [`Self::shexp`] of a prompt step (#1183): where its gate and up are a
    /// `--dense-fp8-prompt` GEMM whose codes come from h's BF16 cast (`twin_codes`: h a BF16
    /// mix), the codes and the gate logit `ffn_gate_inp_shexp · h` from one op reading h
    /// once ([`fp8_act::plain_dot`]: the codes of the cast, the logit ggml-cuda's
    /// `mul_mat_vec_f` bits), the codes shared with the GEMM. `Some(logit)` then. Says once
    /// why not where the GEMM takes the codes but the op does not fit.
    fn shexp_codes_gate<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        h: Tensor<'a>,
        hq: Option<shared_q8::Shared<'a>>,
    ) -> Option<Tensor<'a>> {
        let names = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"];
        if !names.iter().all(|nm| self.twin_prompt_reads(il, nm, h))
            || ctx.has_shared_node(h, crate::model::fp8::DYNAMIC_KEY)
        {
            return None;
        }
        let w = self.lw(il, "ffn_gate_inp_shexp.weight").ok()?;
        // The logit `lmm_q` would make on ggml's `mul_mat` (F32 `w`: `mul_mat_vec_f`).
        let ggml_logit = self.plain_weight(il, "ffn_gate_inp_shexp.weight").is_some()
            && hq.is_none_or(|q| !q.takes(w))
            && !crate::model::dense_mv::takes(w, h)
            && !crate::model::dense_mv::takes_wide_chain(w, h);
        // `twin_codes` quantizes h's BF16 cast: with none shared yet, or a plain copy of h
        // shared (the routed experts' BF16 rows), its values are h's rounded as the op rounds
        // them.
        let plain_cast = ctx.shared_cast(h, types::BF16).is_none_or(|c| {
            // SAFETY: live tensors of the graph being built.
            unsafe {
                let c = &*c.raw();
                c.op == crate::ggml::ffi::ggml_op_GGML_OP_CPY && std::ptr::eq(c.src[0], h.raw())
            }
        });
        let why = if !crate::model::qwen4::is_bf16_mix(h) || !plain_cast {
            // E.g. steps whose hyper-connection mixers keep F32 (no `--hc-bf16` mix at this
            // token count): `twin_codes` quantizes h's F32 values, not their BF16 rounding.
            "h is not a BF16 hyper-connection mix in this step (its codes come from its F32 \
             values); other steps may still take it"
        } else if !ggml_logit || !fp8_act::plain_dot_fits(h, w) {
            "h or the gate weight in a shape the op does not take (F32 [k, 1] in GPU memory, k a \
             multiple of 4 with ggml's 256-thread mul_mat_vec_f block, contiguous rows)"
        } else {
            let (q, g) = fp8_act::plain_dot(ctx, h, w);
            fp8_act::share(ctx, h, q);
            return Some(g);
        };
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "MoE prompt layers: shared expert codes + gate logit as one op off: {why}"
            );
        }
        None
    }
}

/// A 16- or 32-bit weight's values as F32 ([`Model::requant_mtp`]).
fn mtp_values(t: Tensor<'_>) -> Vec<f32> {
    if t.ty() == types::F32 {
        t.to_f32()
    } else {
        crate::ggml::dequantize(t.ty(), &t.bytes(), t.elements())
    }
}

/// L2 normalization along dim 0, written the way llama.cpp's `build_gdn_l2_norm` does.
fn l2_norm<'a>(ctx: &'a Context, x: Tensor<'a>, eps: f32) -> Tensor<'a> {
    let d = x.ne()[0] as f32;
    ctx.scale(ctx.rms_norm(x, eps / d), 1.0 / d.sqrt())
}
