//! Tensor parallelism over machines (#619, [`crate::tp_net`]): what it cannot do yet, the
//! connections made before the model loads, this rank's share of the model, and the ranks
//! above 0, which run rank 0's steps instead of serving HTTP.
//!
//! The same ranks run tensor parallelism over the two GPUs of a pair in one process
//! (`--tp-per-gpu`, [`super::tp_pair`]): rank 1 loads on a thread of its own, both ranks reach
//! each other over in-process channels, and their graphs sum over NVLink.

use std::sync::Arc;
use std::time::Duration;

use super::tp_pair::End;
use super::{LmConfig, LoadError};
use crate::ggml::BufferType;
use crate::gguf::GgufFile;
use crate::model::core::pair::sum::PairSum;
use crate::model::core::{Executor, MediaTable, Model, Pool, TpLead, from_wire_with};
use crate::node::{Link, Reply, Request, RowsPart};
use crate::tp_net::{self, CommHandle, ControlListener, StepLaps, StepProfile, TpNetConfig};

#[cfg(test)]
mod tests;

/// How long a rank waits for the others to start (and load).
const WAIT: Duration = Duration::from_secs(600);

/// How long rank 0 waits for a loaded rank to answer its rows connection.
const ROWS_WAIT: Duration = Duration::from_secs(30);

/// Whether a rank above 0 asks rank 0 for the lookup-table rows its cache misses
/// ([`tp_net::rows`]); `LEGION_DEBUG_TP_ROWS=0` makes it read them itself (for A/B runs only).
fn rows_from_rank0() -> bool {
    std::env::var_os("LEGION_DEBUG_TP_ROWS").is_none_or(|v| v != "0")
}

/// Rank 0: the rows connection to every other rank, answered from `exec`'s lookup table on
/// threads of their own (nothing without a table read through a store). A rank it cannot
/// reach reads its table itself.
fn serve_rows(exec: &Executor, cfg: &TpNetConfig) {
    let Some(table) = exec.model().ngram_table_shared() else {
        return;
    };
    for to in 1..cfg.n_ranks() {
        let t = table.clone();
        let read: tp_net::rows::ReadRows =
            Arc::new(move |rows: &[u32], urgent: bool| t.read_for_peer(rows, urgent));
        let served = tp_net::dial_rows(cfg, to, ROWS_WAIT)
            .and_then(|s| tp_net::rows::serve(s, read, cfg.profile > 0));
        if let Err(e) = served {
            tracing::warn!(
                rank = to,
                error = %e,
                "tensor parallel: no rows connection; that rank reads the lookup table itself"
            );
        }
    }
}

/// A rank above 0: takes rank 0's further connections on a thread of its own, as they come.
/// The rows connection (rank 0 dials it once this rank answers the control connection): from
/// then on this rank asks rank 0 for the lookup-table rows its cache misses, instead of reading
/// them from its own copy of the file: on two DGX Sparks that copy is the first's disk over
/// NFS, ~6 times slower to read (#1176). Hardware connections, while a dashboard watches rank
/// 0 (#1222): each on a thread of its own, which samples this rank's first `gpus` GPUs and
/// sends their readings to rank 0 until it hangs up ([`tp_net::hw`]).
fn take_side(exec: &Executor, mut control: ControlListener, rank: usize, gpus: usize) {
    let mut table = exec.model().ngram_table_shared();
    let taken = std::thread::Builder::new()
        .name("tp-side-accept".into())
        .spawn(move || {
            loop {
                let (side, s) = match control.accept_side() {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::warn!(error = %e, "tensor parallel: no more connections from rank 0");
                        return;
                    }
                };
                match side {
                    tp_net::Side::Rows => {
                        if let Some(table) = table.take().filter(|_| rows_from_rank0()) {
                            take_rows(&table, s);
                        }
                    }
                    tp_net::Side::Hw => {
                        let sent = std::thread::Builder::new()
                            .name("tp-hw".into())
                            .spawn(move || {
                                if let Err(e) = tp_net::hw::serve(s, rank, gpus) {
                                    tracing::info!(error = %e, "dashboard: hardware readings to rank 0 ended");
                                }
                            });
                        if let Err(e) = sent {
                            tracing::warn!(error = %e, "dashboard: no hardware readings thread");
                        }
                    }
                }
            }
        });
    if let Err(e) = taken {
        tracing::warn!(error = %e, "tensor parallel: no thread for rank 0's connections");
    }
}

/// Rank 0's rows connection `s` taken: this rank's `table` asks rank 0 for the rows it misses.
fn take_rows(table: &Arc<crate::residency::lookup_table::LookupTable>, s: std::net::TcpStream) {
    match tp_net::rows::Client::start(s) {
        Ok(c) => {
            let on = table.set_peer(c);
            tracing::info!(
                on,
                "tensor parallel: lookup-table rows this rank misses come from rank 0"
            );
        }
        Err(e) => tracing::warn!(error = %e, "tensor parallel: the rows connection failed"),
    }
}

/// A rank's connections, made before the model loads.
pub(super) struct Start {
    rank: usize,
    via: Via,
}

/// How the ranks reach each other.
enum Via {
    /// Over machines.
    Net {
        cfg: TpNetConfig,
        /// The communicator the model's all-reduces use.
        comm: CommHandle,
        /// Ranks above 0: where rank 0's control connection arrives.
        control: Option<ControlListener>,
    },
    /// The two GPUs of a pair in this process.
    Pair { sum: Arc<PairSum>, end: End },
}

/// What a following rank's steps sum through (its failure and `--tp-profile`).
enum Sums<'a> {
    Net(&'a CommHandle),
    Pair(&'a PairSum),
}

impl Sums<'_> {
    fn error(&self) -> Option<String> {
        match self {
            Self::Net(c) => c.comm().error(),
            Self::Pair(s) => s.error(),
        }
    }

    fn mark_step(&self, profile: &StepProfile) {
        if let Self::Net(c) = self
            && profile.enabled()
        {
            c.comm().mark_step();
        }
    }

    fn record(&self, profile: &mut StepProfile, took: Duration, laps: Option<StepLaps>) {
        if let Self::Net(c) = self {
            profile.record(c.comm(), took, Duration::ZERO, laps);
        }
    }
}

impl Start {
    /// This rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Makes `model` sum its layers' partial outputs over the ranks.
    pub fn set_sums(&self, model: &mut Model) {
        match &self.via {
            Via::Net { comm, .. } => model.set_tp_comm(Some(comm.id())),
            Via::Pair { sum, .. } => model.set_tp_pair(Some((sum.clone(), self.rank))),
        }
    }
}

fn device(e: impl std::fmt::Display) -> LoadError {
    LoadError::Device(format!("tensor parallelism over machines: {e}"))
}

/// The ranks of `cfg`'s tensor parallelism and this one's (`None`: none).
fn ranks(cfg: &LmConfig) -> Option<(usize, usize)> {
    match (&cfg.tp_net, &cfg.tp_pair) {
        (Some(t), _) => Some((t.n_ranks(), t.rank)),
        (None, Some(p)) => Some((2, p.rank)),
        (None, None) => None,
    }
}

/// What tensor parallelism over machines (and `--tp-per-gpu`) cannot do (yet): checked before
/// anything loads.
pub(super) fn check_config(cfg: &LmConfig) -> Result<(), LoadError> {
    let what = match (&cfg.tp_net, &cfg.tp_pair) {
        (Some(t), _) => {
            t.check().map_err(device)?;
            format!("--tp-rank {}", t.rank)
        }
        (None, Some(_)) => "--tp-per-gpu".to_string(),
        (None, None) => return Ok(()),
    };
    let no =
        |n: &str| -> Result<(), LoadError> { Err(device(format!("{what}: not with {n} (yet)"))) };
    if cfg.tp > 1 {
        return no("--tp (one GPU per rank)");
    }
    if cfg.node.is_some() {
        return no("--node-rank");
    }
    if cfg.tp_pair.is_some() {
        // Rank 1 is a thread here: nothing drafts on rank 0 alone.
        if cfg.spec.enabled() && !super::drafts_with_mtp_head(&cfg.spec) {
            return no("speculative decoding other than --spec mtp");
        }
    } else if cfg.spec.enabled() && !super::drafts_with_mtp_head(&cfg.spec) && !drafts_on_rank0(cfg)
    {
        // The MTP head is split like the target (`tp_net::shard::assistant_view`); DFlash and
        // DSpark run on rank 0 alone ([`rank0_drafting`]); other drafters are not wired to the
        // other ranks.
        return no("speculative decoding other than --spec mtp|dflash|dspark");
    }
    if cfg.tp_net.as_ref().is_some_and(|t| t.draft_split)
        && !(cfg.spec.kind == crate::spec::SpecKind::Dflash && drafts_on_rank0(cfg))
    {
        return Err(device("--tp-draft-split needs --spec dflash"));
    }
    if cfg.kv_host_tokens.is_some_and(|n| n > 0) {
        return no("--kv-host-tokens");
    }
    if cfg.pipeline_groups > 1 {
        return no("--pipeline-groups");
    }
    if cfg.gemma4_compact_global_kv {
        return no("--gemma4-compact-global-kv");
    }
    if moe_ep(cfg).is_some() && cfg.residency.mode == crate::residency::ExpertMode::Cache {
        // The cache's slots and remapped ids index the whole stack of experts.
        return no("--tp-moe-ep and --experts cache");
    }
    if let Some(t) = &cfg.tp_net
        && t.transport == tp_net::Transport::Rdma
        && cfg.device == super::DeviceChoice::Cpu
    {
        return no("--tp-transport rdma on the CPU (RDMA carries a GPU's sums)");
    }
    Ok(())
}

/// This rank's share of `gguf` and its connections to the other ranks (`None`: no tensor
/// parallelism over machines, `gguf` itself).
pub(super) fn start(
    cfg: &LmConfig,
    gguf: GgufFile,
) -> Result<(GgufFile, Option<Start>), LoadError> {
    if let Some(p) = &cfg.tp_pair {
        let share = tp_net::shard::view(&gguf, p.rank, 2).map_err(device)?;
        let end = p
            .take_end()
            .ok_or_else(|| device("--tp-per-gpu: this rank's link was taken already"))?;
        tracing::info!(
            rank = p.rank,
            cuda = p.cuda,
            "--tp-per-gpu: loading this GPU's share"
        );
        let via = Via::Pair {
            sum: p.sum.clone(),
            end,
        };
        return Ok((share, Some(Start { rank: p.rank, via })));
    }
    let Some(t) = &cfg.tp_net else {
        return Ok((gguf, None));
    };
    let n = t.n_ranks();
    let share = if t.moe_ep {
        if gguf.architecture().as_deref() != Some("qwen4exp") {
            return Err(device("--tp-moe-ep: Qwen3.8-Flash-Next (qwen4exp) only"));
        }
        tp_net::shard::qwen4::view_with(&gguf, t.rank, n, experts(cfg))
    } else {
        tp_net::shard::view(&gguf, t.rank, n)
    }
    .map_err(device)?;
    tracing::info!(
        rank = t.rank,
        ranks = n,
        "tensor parallelism over machines: connecting to the other ranks"
    );
    let mut mesh = tp_net::connect(t, WAIT).map_err(device)?;
    // RDMA carries the CUDA path's pinned buffers only.
    let transport = match cfg.device {
        super::DeviceChoice::Cpu => tp_net::Transport::Tcp,
        super::DeviceChoice::Cuda => t.transport,
    };
    let data = std::mem::take(&mut mesh.data);
    let comm =
        tp_net::Comm::with_rails(t.rank, data, t.timeout, transport, t.rails).map_err(device)?;
    comm.set_collectives(t.wire, t.seq_par);
    comm.set_overlap(t.overlap);
    // Rank 0's draft model taps its steps (every rank's with `--tp-draft-split`): the same
    // answer on every rank, so `--tp-overlap` splits steps alike on all of them (#1373).
    comm.set_draft_taps(drafts_on_rank0(cfg));
    tracing::info!(
        rank = t.rank,
        ranks = n,
        transports = %comm.transports(),
        "tensor parallelism over machines: connected; loading this rank's share"
    );
    Ok((
        share,
        Some(Start {
            rank: t.rank,
            via: Via::Net {
                cfg: t.clone(),
                comm: tp_net::register(comm),
                control: mesh.control,
            },
        }),
    ))
}

/// The MTP assistant `gguf` to load: this rank's share of it under tensor parallelism over
/// machines (its queries over this rank's share of the cache of `hp`, the target's share),
/// else `gguf` itself.
pub(super) fn mtp_share(
    cfg: &LmConfig,
    gguf: GgufFile,
    hp: &crate::model::core::Hparams,
) -> Result<GgufFile, LoadError> {
    let Some((n, rank)) = ranks(cfg) else {
        return Ok(gguf);
    };
    if gguf.architecture().as_deref() == Some("qwen4exp") {
        // qwen4exp's head is one more block of the target's shape: cut as the target's are.
        return tp_net::shard::qwen4::view_with(&gguf, rank, n, experts(cfg))
            .map_err(|e| device(format!("--spec-draft: {e}")));
    }
    if gguf.architecture().as_deref() == Some("qwen35") {
        // So is a dense qwen35's (#1163); its file has no shapes of its own, the target's.
        return tp_net::shard::qwen35::head_view(&gguf, hp, rank, n)
            .map_err(|e| device(format!("--spec-draft: {e}")));
    }
    if gguf.architecture().as_deref() == Some("glm5-next") {
        // GLM's MTP block is one more DSA layer of the target's: cut as the target's are.
        return tp_net::shard::glm5::view(&gguf, rank, n)
            .map_err(|e| device(format!("--spec-draft: {e}")));
    }
    if hp.n_layer < 2 {
        return Err(device(
            "an MTP assistant for a model of fewer than two layers",
        ));
    }
    // All ranks' kv heads: this rank's share times the ranks.
    let full = |il: usize| {
        let (d, kv) = hp.kv_dims(il);
        (d as u64, kv as u64 * n as u64)
    };
    tp_net::shard::assistant_view(&gguf, full(hp.n_layer - 2), full(hp.n_layer - 1), rank, n)
        .map_err(|e| device(format!("--spec-draft: {e}")))
}

/// How `cfg`'s ranks share the routed experts out (`--tp-moe-ep`, #798).
fn experts(cfg: &LmConfig) -> tp_net::shard::qwen4::Experts {
    match &cfg.tp_net {
        Some(t) if t.moe_ep => match &t.moe_ep_place {
            Some(p) => tp_net::shard::qwen4::Experts::Placed(p.clone()),
            None => tp_net::shard::qwen4::Experts::Whole,
        },
        _ => tp_net::shard::qwen4::Experts::Rows,
    }
}

/// The routed experts this rank holds under `--tp-moe-ep` (#798): `(rank, ranks, placement)`,
/// the model's expert ids shared out evenly in rank order, or per layer as the placement
/// (`--tp-moe-ep-place`, #803) says; `None` without.
pub(super) fn moe_ep(
    cfg: &LmConfig,
) -> Option<(
    usize,
    usize,
    Option<std::sync::Arc<tp_net::ep_place::Placement>>,
)> {
    cfg.tp_net
        .as_ref()
        .filter(|t| t.moe_ep)
        .map(|t| (t.rank, t.n_ranks(), t.moe_ep_place.clone()))
}

/// Whether `cfg` drafts with a model drafter that runs on rank 0 alone (`--spec dflash|dspark`).
/// It reads the target's hidden states, which every rank has whole after the all-reduces: rank
/// 0 drafts with them and sends the drafts in its verify steps, ordinary steps of k + 1 rows
/// per sequence. `--tp-draft-split` splits the drafter's FFN too ([`draft_share`]): every
/// rank then runs each draft round, which rank 0 sends ([`Request::TpDraft`]).
fn drafts_on_rank0(cfg: &LmConfig) -> bool {
    use crate::spec::SpecKind;
    matches!(cfg.spec.kind, SpecKind::Dflash | SpecKind::Dspark)
        && cfg.spec.model_drafter.is_none()
        && cfg.spec.token_drafter.is_none()
}

/// A rank above 0's drafting when rank 0 alone drafts ([`drafts_on_rank0`]): the drafter's
/// whole block read from its config (rank 0 sizes its verify rows by it), its weights left
/// unread. `None`: this rank makes its drafter as usual (with `--tp-draft-split`, its share
/// of it, [`draft_share`]).
pub(super) fn rank0_drafting(cfg: &LmConfig) -> Result<Option<super::spec::Drafting>, LoadError> {
    match &cfg.tp_net {
        Some(t) if t.rank > 0 && !t.draft_split && drafts_on_rank0(cfg) => {}
        _ => return Ok(None),
    }
    let block = match cfg.spec.kind {
        // DSpark drafts no whole block (its confidence head may cut it).
        crate::spec::SpecKind::Dspark => None,
        _ => {
            let path = cfg.spec.draft.as_deref().ok_or_else(|| {
                device("--spec dflash needs --spec-draft <drafter checkpoint> on every rank")
            })?;
            crate::spec::dflash::block_drafts_of(path)
                .map_err(|e| device(format!("--spec-draft: {e}")))?
        }
    };
    Ok(Some(super::spec::Drafting::Rank0(block)))
}

/// This rank's share of the DFlash drafter's FFN under `--tp-draft-split` (#619): every rank
/// loads one and runs rank 0's draft rounds ([`Request::TpDraft`]), the pass's FFN sums
/// through the model's communicator. `None`: without it (or with `--tp-per-gpu`).
pub(super) fn draft_share(
    cfg: &LmConfig,
    start: Option<&Start>,
) -> Option<crate::spec::dflash::TpShare> {
    let t = cfg.tp_net.as_ref().filter(|t| t.draft_split)?;
    match &start?.via {
        Via::Net { comm, .. } => Some(crate::spec::dflash::TpShare {
            comm: comm.id(),
            rank: t.rank,
            n_ranks: t.n_ranks(),
        }),
        Via::Pair { .. } => None,
    }
}

/// What every rank's executor must be (checked after the load).
pub(super) fn check_exec(exec: &Executor, host_tier: bool) -> Result<(), LoadError> {
    if exec.n_stages() != 1 {
        return Err(device(format!(
            "{} stages on this rank: one GPU per rank",
            exec.n_stages()
        )));
    }
    if host_tier {
        return Err(device("a KV host tier: not supported"));
    }
    Ok(())
}

/// Rank 0: connects to the other ranks once they have loaded and makes `exec` lead them.
/// Returns the KV blocks every rank keeps (the fewest of any) and the pinned exchange buffers
/// made at load ([`tp_net::presize_buffers`]), and each other rank's router miss as its hello
/// said ([`Reply::Hello`], by rank; #1183).
pub(super) fn lead(
    exec: &mut Executor,
    start: Start,
    n_blocks: usize,
) -> Result<RankHellos, LoadError> {
    let n_layer = exec.model().hp.n_layer;
    // Every rank's rings must hold rank 0's whole-image steps (#1217).
    let image_step = exec.image_step();
    // Every rank's steps must read the `--dense-fp8` copies as rank 0's do (#1183).
    let dense = exec.model().dense_fp8_mode();
    let mut blocks = n_blocks;
    let mut misses = Vec::new();
    let mut hello = |r: Result<Reply, String>, to: usize, blocks: &mut usize| match r {
        Ok(Reply::Hello {
            n_blocks,
            router_miss,
            router_cell,
        }) => {
            super::grid::same_router_cell(
                to,
                router_cell,
                crate::model::core::router_cells::cell(),
            )
            .map_err(device)?;
            *blocks = (*blocks).min(n_blocks as usize);
            misses.push((to, router_miss));
            Ok(())
        }
        Ok(r) => Err(device(format!("rank {to} answered hello with {r:?}"))),
        Err(e) => Err(device(format!("rank {to}: {e}"))),
    };
    let mut presized = None;
    let n = match start.via {
        Via::Net { cfg, comm, .. } => {
            let n = cfg.n_ranks();
            let mut links = Vec::with_capacity(n - 1);
            for to in 1..n {
                let s = tp_net::dial_control(&cfg, to, WAIT)
                    .map_err(|e| device(format!("rank {to}: {e}")))?;
                let mut link = Link::over(s).map_err(|e| device(format!("rank {to}: {e}")))?;
                link.send(crate::node::tp_hello(
                    n, to, n_layer, n_blocks, image_step, dense,
                ))
                .map_err(|e| device(format!("rank {to}: {e}")))?;
                links.push(link);
            }
            // Every rank makes its pinned exchange buffers on the hello, together (#1133).
            let made = presize(comm.comm());
            for (link, to) in links.iter_mut().zip(1..) {
                hello(link.wait(), to, &mut blocks)?;
            }
            presized = made.map_err(device)?;
            serve_rows(exec, &cfg);
            let mut lead = TpLead::new(links, comm, cfg.profile);
            lead.set_mtp_chains(cfg.mtp_chain);
            lead.set_mtp_local_rows(cfg.mtp_local_rows);
            lead.set_draft_split(cfg.draft_split);
            exec.set_tp_lead(lead);
            if cfg.head_split {
                let on = n == 2 && exec.set_tp_head_split(true);
                tracing::info!(
                    on,
                    "tensor parallelism over machines: --tp-head-split (greedy steps' output \
                     head, half the vocabulary on each rank)"
                );
            }
            n
        }
        Via::Pair { sum, end } => {
            let End::Lead(mut link, rank1) = end else {
                return Err(device("--tp-per-gpu: rank 0 has no link"));
            };
            // Rank 1 answers once it has loaded (its load error is logged on its thread).
            hello(
                link.call(crate::node::tp_hello(
                    2, 1, n_layer, n_blocks, image_step, dense,
                )),
                1,
                &mut blocks,
            )?;
            exec.set_tp_lead(TpLead::pair(link, sum, rank1));
            2
        }
    };
    if blocks < n_blocks {
        // Every rank to the fewest blocks (rank 0's resize goes to the others first).
        exec.resize_kv(blocks).map_err(|e| {
            device(format!(
                "cannot resize the KV pool to the ranks' {blocks}: {e}"
            ))
        })?;
    }
    tracing::info!(
        ranks = n,
        kv_cache_tokens = blocks * crate::model::core::KV_BLOCK,
        "tensor parallelism over machines: rank 0 leads"
    );
    Ok((blocks, presized, misses))
}

/// What [`lead`] returns: the KV blocks every rank keeps, the pinned exchange buffers and the
/// other ranks' router misses (by rank).
pub(super) type RankHellos = (
    usize,
    Option<tp_net::Presized>,
    Vec<(usize, Option<String>)>,
);

/// This rank's part of [`tp_net::presize_buffers`] (#1133), logged.
fn presize(comm: &tp_net::Comm) -> Result<Option<tp_net::Presized>, String> {
    let made = tp_net::presize_buffers(comm).map_err(|e| format!("pinned TP buffers: {e}"))?;
    if let Some(p) = made {
        tracing::info!(
            rank = comm.rank(),
            mib = p.bytes >> 20,
            buffer_mib = p.cap >> 20,
            sets = p.sets,
            seconds = format!("{:.2}", p.seconds),
            "tensor parallelism over machines: pinned exchange buffers made for the largest step"
        );
    }
    Ok(made)
}

/// A rank above 0: answers rank 0's requests with `exec` until rank 0 disconnects (the
/// connections are made once: the rank then stops). `ring_bufts`: where its rings are saved.
/// `drafter`: its share of the DFlash drafter under `--tp-draft-split`. `gpus`: its GPUs, the
/// ones a dashboard watching rank 0 shows.
pub(super) fn follow(
    mut exec: Executor,
    start: Start,
    n_blocks: usize,
    ring_bufts: Vec<BufferType>,
    mut drafter: Option<Box<dyn crate::spec::ModelDrafter>>,
    gpus: usize,
) -> LoadError {
    let rank = start.rank;
    tracing::info!(
        rank,
        kv_cache_tokens = n_blocks * crate::model::core::KV_BLOCK,
        "tensor parallelism: loaded, waiting for rank 0"
    );
    let mut blocks = n_blocks;
    let (cfg, comm, control) = match start.via {
        Via::Net { cfg, comm, control } => (cfg, comm, control),
        Via::Pair { sum, end } => {
            let End::Serve(serve) = end else {
                return device("--tp-per-gpu: rank 1 has no link");
            };
            let mine = (2, rank, exec.model().hp.n_layer);
            let mut profile = StepProfile::new(0);
            let mut rows = Default::default();
            let mut media = MediaTable::default();
            serve.serve(&mut |req| {
                let state = (
                    &mut blocks,
                    &mut profile,
                    &mut rows,
                    &mut media,
                    &mut drafter,
                );
                handle(&mut exec, req, mine, state, &ring_bufts, &Sums::Pair(&sum))
                    .unwrap_or_else(Reply::Error)
            });
            return device(format!("--tp-per-gpu: rank {rank}: rank 0 stopped"));
        }
    };
    let Some(mut control) = control else {
        return device("rank 0 has no control connection to take");
    };
    let mine = (cfg.n_ranks(), rank, exec.model().hp.n_layer);
    let stream = match control.accept() {
        Ok(s) => s,
        Err(e) => return device(format!("rank {rank}: waiting for rank 0: {e}")),
    };
    take_side(&exec, control, rank, gpus);
    let mut profile = StepProfile::new(cfg.profile);
    let mut rows = Default::default();
    let mut media = MediaTable::default();
    let r = crate::node::serve_one(stream, &mut |req| {
        let state = (
            &mut blocks,
            &mut profile,
            &mut rows,
            &mut media,
            &mut drafter,
        );
        handle(&mut exec, req, mine, state, &ring_bufts, &Sums::Net(&comm))
            .unwrap_or_else(Reply::Error)
    });
    device(format!(
        "rank {rank}: rank 0 disconnected ({})",
        match r {
            Ok(()) => "its connection ended".to_string(),
            Err(e) => e.to_string(),
        }
    ))
}

/// What a rank above 0 keeps between requests: its KV blocks, its `--tp-profile`, the rows
/// its last steps captured ([`FollowRows`]), the images rank 0 sent (#1195), and its share of
/// the DFlash drafter (`--tp-draft-split`).
type FollowState<'s> = (
    &'s mut usize,
    &'s mut StepProfile,
    &'s mut FollowRows,
    &'s mut MediaTable,
    &'s mut Option<Box<dyn crate::spec::ModelDrafter>>,
);

/// The rows a rank above 0's last steps captured, which [`Request::TpMtpRows`] reads.
#[derive(Default)]
struct FollowRows {
    /// On the host ([`crate::model::core::StepOutput::hidden`]), the last step's first.
    host: [Vec<Vec<f32>>; 2],
    /// The last step's left on the device ([`crate::model::core::StepOutput::hidden_dev`],
    /// [`RowsPart::Device`]): valid until the next step.
    dev: Vec<crate::ggml::RowsAt>,
    /// The last step's first row read back to `host[0]` (`TpStep`'s `rows_from`, #1133): the
    /// rows before it hold anything.
    from: usize,
    /// A draft round read rows the last step did not read back (warned once).
    warned: bool,
    /// DFlash prompt chunks' take-in-only rounds left for the next round that runs at once,
    /// with their steps' rows, oldest first (`--tp-draft-split`, [`super::draft_defer`]).
    held: Vec<HeldRound>,
}

/// A draft round left for later on this rank's share of the drafter, with its step's rows.
type HeldRound = (Vec<crate::node::WireDraft>, Vec<Vec<f32>>);

/// `seq` is gone: its requests leave the held rounds, and rounds left with none go.
fn release_held(held: &mut Vec<HeldRound>, seq: u64) {
    held.retain_mut(|(reqs, _)| {
        reqs.retain(|r| r.seq != seq);
        !reqs.is_empty()
    });
}

impl FollowRows {
    /// A step starts: the rows no request names any more, which its copies go into
    /// ([`Executor::recycle_rows`]). Rank 0's MTP passes name at most the last two steps' rows,
    /// so the step before the last's go; with `last_only` (a draft round reads only the last
    /// step's, `--tp-draft-split`) the last step's go too, as rank 0 hands its own back after
    /// its round (#1133). The last step's rows on the device are this step's buffers again.
    fn start_step(&mut self, last_only: bool) -> Vec<Vec<f32>> {
        self.dev.clear();
        if last_only {
            let mut gone = std::mem::take(&mut self.host[0]);
            gone.append(&mut self.host[1]);
            return gone;
        }
        self.host.swap(0, 1);
        std::mem::take(&mut self.host[0])
    }
}

/// A rank above 0 with its share of the DFlash drafter (`--tp-draft-split`) hands a step's
/// captured rows back when the next step starts, as rank 0 hands its own back after the draft
/// round ([`FollowRows::start_step`], #1133). It kept the last two steps' rows, as for MTP
/// passes, so a long prompt's last chunks (the ones its drafter takes in) copied theirs into
/// new vectors more often than rank 0's did: their pages faulted in, and vectors beyond the
/// spare ones kept were unmapped again. `LEGION_DEBUG_TP_DRAFT_RECYCLE=0` on that rank keeps
/// the last two again (for A/B runs only).
fn draft_recycle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_DRAFT_RECYCLE").is_none_or(|v| v != "0"))
}

/// [`Request::TpMtpRows`]' parts split into the ones [`rows_of`] reads and a last
/// [`RowsPart::Device`] part's `(start, rows)`, if any.
fn split_device(parts: &[RowsPart]) -> Result<(&[RowsPart], Option<(usize, usize)>), String> {
    match parts.split_last() {
        Some((&RowsPart::Device { start, rows }, before)) => {
            let n = |v: u64| usize::try_from(v).map_err(|_| "MTP rows: a device range too big");
            Ok((before, Some((n(start)?, n(rows)?))))
        }
        _ => Ok((parts, None)),
    }
}

/// An MTP pass's residual rows from `parts` (see [`RowsPart`]): the sent ones from `h` in
/// order, the others from `steps`, the captured layers of this rank's last steps (the last
/// first). A range outside them, `h` not used up, or (debug builds) rows whose bits differ
/// from rank 0's fail.
fn rows_of<'a>(
    parts: &[RowsPart],
    h: &'a [f32],
    steps: &'a [Vec<Vec<f32>>],
) -> Result<Vec<&'a [f32]>, String> {
    let mut at = 0usize;
    let out = parts
        .iter()
        .map(|p| match *p {
            RowsPart::Sent { len } => {
                let s = (at.checked_add(len as usize))
                    .and_then(|end| h.get(at..end))
                    .ok_or("MTP rows: more sent than the request holds")?;
                at += s.len();
                Ok(s)
            }
            RowsPart::Step {
                back,
                layer,
                start,
                len,
                check,
            } => {
                let rows = steps.get(back as usize).map_or(&[][..], |r| &r[..]);
                let s = rows
                    .get(layer as usize)
                    .and_then(|r| {
                        r.get(start as usize..(start as usize).checked_add(len as usize)?)
                    })
                    .ok_or_else(|| {
                        format!(
                            "MTP rows: floats {start}+{len} of captured layer {layer} are not \
                             in this rank's step {back} back ({} layers)",
                            rows.len()
                        )
                    })?;
                if check != 0 && crate::node::rows_check(s) != check {
                    return Err(format!(
                        "MTP rows: floats {start}+{len} of captured layer {layer} of step \
                         {back} back differ from rank 0's"
                    ));
                }
                Ok(s)
            }
            RowsPart::Device { .. } => {
                Err("MTP rows: device rows only as a take-in's last part".to_string())
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    if at != h.len() {
        return Err(format!("MTP rows: {} sent floats, {at} used", h.len()));
    }
    Ok(out)
}

/// Groups borrowing `wire`, a sequence's images those of `media` its id names (rank 0 sent
/// them before the request, #1195).
fn groups_of<'a>(
    wire: &'a [crate::node::WireGroup],
    media: &'a MediaTable,
) -> Result<Vec<crate::model::core::Group<'a>>, String> {
    from_wire_with(wire, |id| media.get(id))
}

const NO_DRAFT_SPLIT: &str = "a draft round of --tp-draft-split: pass it on every rank";

/// Rank 0's draft round `reqs` (`--tp-draft-split`) on this rank's share of the drafter: the
/// same passes with the same rows (`step`, the last step's captured layers, `w` floats a row;
/// or `dev`, the same layers left on the device, when the step left them there), their drafts
/// dropped (rank 0 picks). The drafter reads a sequence's length and last token only: the
/// tokens before it are zeros here.
fn run_draft(
    d: &mut dyn crate::spec::ModelDrafter,
    reqs: &[crate::node::WireDraft],
    step: &[Vec<f32>],
    dev: &[crate::ggml::RowsAt],
    w: usize,
) -> Result<(), String> {
    let tokens: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| {
            let mut t = vec![0; r.base as usize];
            t.extend_from_slice(&r.tokens);
            t
        })
        .collect();
    let mut outs: Vec<crate::spec::Draft> = reqs.iter().map(|_| Default::default()).collect();
    let mut batch = Vec::with_capacity(reqs.len());
    for ((r, tokens), out) in reqs.iter().zip(&tokens).zip(&mut outs) {
        let (off, ran) = (r.off as usize, r.ran as usize);
        // Rows past the last step's: none, which the drafter's round refuses after it has run
        // its sums (rank 0's round waits for them), not before. On the device: none here.
        let hidden = if dev.is_empty() {
            step.iter()
                .map(|h| h.get(off * w..(off + ran) * w).unwrap_or_default())
                .collect()
        } else {
            Vec::new()
        };
        batch.push(crate::spec::DraftRequest {
            seq: r.seq,
            tokens,
            start: r.start as usize,
            ran,
            hidden,
            max: r.max as usize,
            out,
        });
    }
    if dev.is_empty() {
        return d.step(&mut batch);
    }
    // A decode or verify step's rows where the step graph wrote them (#1133): each request's
    // from its first row among the step's, as rank 0's drafter takes in its own.
    let first: Vec<usize> = reqs.iter().map(|r| r.off as usize).collect();
    let rows = crate::spec::DeviceHidden {
        layers: dev,
        first: &first,
    };
    d.step_device(&mut batch, &rows)
}

/// The first request of draft round `reqs` that takes in rows its step did not read back here
/// (the step's rows before `from`, `TpStep`'s `rows_from`, #1133): `read_from` gives the first
/// of a request's rows this rank's drafter reads ([`crate::spec::ModelDrafter::rows_read_from`]
/// of the request's tokens). `None` when the drafters of every rank keep the same ring (rank 0
/// named the first row its own drafter reads).
fn first_unread(
    reqs: &[crate::node::WireDraft],
    from: usize,
    read_from: impl Fn(&crate::node::WireDraft) -> usize,
) -> Option<u64> {
    if from == 0 {
        return None;
    }
    reqs.iter()
        .find(|r| r.ran > 0 && (r.off as usize).saturating_add(read_from(r)) < from)
        .map(|r| r.seq)
}

fn handle(
    exec: &mut Executor,
    req: Request,
    mine: (usize, usize, usize),
    (blocks, profile, rows, media, drafter): FollowState<'_>,
    ring_bufts: &[BufferType],
    comm: &Sums<'_>,
) -> Result<Reply, String> {
    Ok(match req {
        Request::TpHello {
            version,
            n_ranks,
            rank,
            n_layer,
            n_blocks,
            image_step,
            dense,
        } => {
            // With rank 0 and the other ranks, before anything else (#1133): rank 0 sent every
            // rank its hello first.
            if let Sums::Net(c) = comm {
                presize(c.comm())?;
            }
            crate::node::check_tp_hello((version, n_ranks, rank, n_layer), mine)?;
            crate::node::check_tp_dense(dense, exec.model().dense_fp8_mode())?;
            let window = exec.model().hp.arch.swa_window();
            crate::node::check_tp_image_step(exec.kv_ring(), window, image_step as usize)?;
            exec.set_image_step(image_step as usize);
            let n = (*blocks).min(n_blocks as usize);
            if n < *blocks {
                exec.resize_kv(n).map_err(|e| e.to_string())?;
                *blocks = n;
            }
            tracing::info!(
                kv_cache_tokens = n * crate::model::core::KV_BLOCK,
                "tensor parallelism over machines: rank 0 says hello"
            );
            // Rank 0 folds a prompt's last part into the grid's step only where every rank's
            // routers take Legion's kernel (#1183).
            Reply::Hello {
                n_blocks: n as u32,
                router_miss: exec.model().grid_router_miss(),
                router_cell: crate::model::core::router_cells::cell() as u32,
            }
        }
        Request::TpStep {
            groups,
            micro,
            taper,
            gather_budget,
            head,
            rows_dev,
            rows_from,
            draft_dev,
        } => {
            exec.set_pipeline_micro(micro as usize);
            exec.set_micro_taper(taper as usize);
            exec.set_gather_budget(gather_budget as usize);
            let mut groups = groups_of(&groups, media)?;
            // A greedy step's head split with rank 0 (`--tp-head-split`): this rank's share
            // of the vocabulary, its candidates the answer.
            let split = head != 0;
            if split && !(head == 2 && exec.head_splits()) {
                return Err(format!("no share {head} of this model's output head"));
            }
            exec.set_head_half(if split { 2 } else { 0 });
            // Rank 0 samples, this rank only keeps the captured rows: no output head here when
            // the layers run on all rows anyway (#1176).
            if !split && exec.captures_hidden() {
                for s in groups.iter_mut().flat_map(|g| &mut g.seqs) {
                    s.logits = crate::model::core::Logits::None;
                }
            }
            let t0 = std::time::Instant::now();
            comm.mark_step(profile);
            // The rows no request names any more: this step copies into them.
            exec.recycle_rows(rows.start_step(drafter.is_some() && draft_recycle()));
            // Rank 0's take-in copies its pieces' rows on the device: so do this rank's, where
            // the step can leave them there (else they are all read back, as before).
            if let Some(from) = rows_dev.checked_sub(1) {
                exec.set_hidden_on_device(exec.mtp_rows_device());
                exec.set_hidden_on_device_from(from as usize);
            } else if draft_dev && let Some(d) = drafter.as_ref() {
                // A decode or verify step's rows for this rank's share of the drafter: on the
                // device where it reads them there, as rank 0 leaves its own (#1133).
                exec.set_hidden_on_device(d.reads_device_rows());
            }
            // A DFlash prompt step: the rows from rank 0's first one read back on, the ones
            // this rank's share of the drafter takes in (#1133); a 16K step of a 32K prompt
            // read 1.7 GB back here (five captured layers), its last 4,096 rows or none now.
            let rows_from = rows_from as usize;
            exec.set_hidden_from(rows_from);
            rows.from = rows_from;
            let out = exec.step(&groups).map_err(|e| e.to_string())?;
            rows.host[0] = out.hidden;
            rows.dev = out.hidden_dev;
            comm.record(profile, t0.elapsed(), exec.take_step_laps());
            if let Some(e) = comm.error() {
                return Err(e);
            }
            if split {
                Reply::Step {
                    argmax: out.argmax,
                    rows: vec![exec.take_head_vals()],
                    ms: t0.elapsed().as_secs_f32() * 1e3,
                }
            } else {
                Reply::Done
            }
        }
        Request::TpMtp {
            groups,
            gather_budget,
            h,
        } => {
            exec.set_gather_budget(gather_budget as usize);
            let groups = groups_of(&groups, media)?;
            let t0 = std::time::Instant::now();
            comm.mark_step(profile);
            exec.mtp_step(&groups, &h).map_err(|e| e.to_string())?;
            comm.record(profile, t0.elapsed(), None);
            if let Some(e) = comm.error() {
                return Err(e);
            }
            Reply::Done
        }
        Request::TpMtpRows {
            groups,
            gather_budget,
            parts,
            h,
        } => {
            // A prompt chunk's take-in reads this rank's copy of the step's rows (#780), its
            // pieces' rows on the device where the step left them there (#1176).
            exec.set_gather_budget(gather_budget as usize);
            let groups = groups_of(&groups, media)?;
            let (parts, dev) = split_device(&parts)?;
            let parts = rows_of(parts, &h, &rows.host[..])?;
            let t0 = std::time::Instant::now();
            comm.mark_step(profile);
            match (dev, rows.dev.first()) {
                (None, _) => exec.mtp_step_parts(&groups, &parts),
                (Some((start, n)), Some(on))
                    if on.width == exec.mtp_width()
                        && start.checked_add(n).is_some_and(|end| end <= on.rows) =>
                {
                    exec.mtp_step_rows(&groups, &parts.concat(), on.slice(start, n))
                }
                (Some((start, n)), _) => {
                    // The step read them back after all: the same rows from the host.
                    let w = exec.mtp_width();
                    let host = (rows.host[0].first())
                        .and_then(|l| l.get(start * w..(start + n) * w))
                        .ok_or_else(|| {
                            format!("MTP rows: rows {start}+{n} are not in this rank's last step")
                        })?;
                    let mut all = parts;
                    all.push(host);
                    exec.mtp_step_parts(&groups, &all)
                }
            }
            .map_err(|e| e.to_string())?;
            comm.record(profile, t0.elapsed(), None);
            if let Some(e) = comm.error() {
                return Err(e);
            }
            Reply::Done
        }
        Request::TpMtpChain {
            groups,
            gather_budget,
            parts,
            h,
            caps,
            p_min,
            tails,
            pad_to,
        } => {
            // Rank 0's whole draft round: the same passes from the same picks (#771), reading
            // this rank's copy of the step's rows where rank 0 names them (#780).
            exec.set_gather_budget(gather_budget as usize);
            let groups = groups_of(&groups, media)?;
            let parts = rows_of(&parts, &h, &rows.host[..])?;
            let t0 = std::time::Instant::now();
            comm.mark_step(profile);
            // The n-gram rows the verify step after the round reads, started as rank 0 starts
            // its own (#1176): the bonus tokens' now, each pass's drafts (and the padding of
            // the rows done) once drafted, one batch each.
            super::spec::prefetch_bonus(exec, &tails);
            let first: Vec<usize> = (0..caps.len()).collect();
            let pad_to = pad_to as usize;
            exec.mtp_chain(
                &groups,
                &parts,
                &caps,
                &first,
                f32::from_bits(p_min),
                &[],
                0,
                |exec, seen| {
                    let fed = |k: usize| tails.get(k).map_or(&[][..], Vec::as_slice);
                    super::spec::prefetch_pass(exec, fed, seen, pad_to);
                },
            )
            .map_err(|e| e.to_string())?;
            comm.record(profile, t0.elapsed(), None);
            if let Some(e) = comm.error() {
                return Err(e);
            }
            Reply::Done
        }
        Request::TpCommit { commits } => {
            let commits: Vec<_> = commits
                .into_iter()
                .map(|(slot, keep)| (slot as usize, keep as usize))
                .collect();
            exec.commit(&commits).map_err(|e| e.to_string())?;
            Reply::Done
        }
        Request::TpPrefetch { before, tokens } => {
            // A prompt's next chunk's table rows, read ahead as rank 0 reads its own (#1176):
            // that chunk's step finds them read instead of waiting for the SSD.
            exec.model().prefetch_ngram_next(&before, &tokens);
            exec.model().prefetch_engram(&before, &tokens);
            Reply::Done
        }
        Request::TpMedia {
            id,
            n_embd,
            spans,
            rows,
        } => {
            // A sequence's images, which rank 0 encoded, for the steps that name them (#1195).
            if n_embd as usize != exec.hp().n_embd as usize {
                return Err(format!(
                    "images of rows {n_embd} wide for a model {} wide",
                    exec.hp().n_embd
                ));
            }
            let layout = exec.model().hp.arch.image_layout();
            media.add(id, n_embd, &spans, &rows, layout)?;
            Reply::Done
        }
        Request::TpMediaDrop { ids } => {
            media.forget(&ids);
            Reply::Done
        }
        Request::SaveRing {
            ring,
            slot,
            n,
            restore,
        } => {
            exec.save_ring(ring as usize, slot as usize, n as usize, restore);
            Reply::Done
        }
        Request::EnableRingSaves { slots } => {
            let bytes = exec
                .enable_ring_saves(ring_bufts, slots as usize)
                .map_err(|e| e.to_string())?;
            tracing::info!(
                gib = bytes as f64 / (1u64 << 30) as f64,
                "tensor parallelism over machines: rings saved for prefix caching"
            );
            Reply::Done
        }
        Request::Resize { n_blocks } => {
            exec.resize_kv(n_blocks as usize)
                .map_err(|e| e.to_string())?;
            *blocks = n_blocks as usize;
            Reply::Done
        }
        Request::ClearSlot { slot } => {
            exec.clear_slot(slot as usize);
            Reply::Done
        }
        Request::CopyStates { copies } => {
            let pool = |p: u8| if p == 1 { Pool::Saved } else { Pool::Seq };
            let copies: Vec<_> = copies
                .into_iter()
                .map(|(a, i, b, j)| (pool(a), i as usize, pool(b), j as usize))
                .collect();
            exec.copy_states(&copies).map_err(|e| e.to_string())?;
            Reply::Done
        }
        Request::TpDraft { reqs } => {
            let d = drafter.as_mut().ok_or(NO_DRAFT_SPLIT)?;
            let w = exec.model().hp.n_embd as usize;
            // Rank 0 named the first row its drafter reads; this rank's reads the same ones
            // unless its ring differs (another --ctx-size or drafter window here). Its drafts
            // then differ (rank 0 still verifies them): said once, the round runs anyway, so
            // that its sums line up with rank 0's.
            if !rows.warned
                && let Some(seq) = first_unread(&reqs, rows.from, |r| {
                    let n = r.base as usize + r.tokens.len();
                    d.rows_read_from(n, r.start as usize, r.ran as usize)
                })
            {
                rows.warned = true;
                tracing::warn!(
                    seq,
                    from = rows.from,
                    "--tp-draft-split: this rank's drafter takes in rows rank 0's does not \
                     (another --ctx-size or drafter window on this rank?): its drafts may differ"
                );
            }
            // A round of prompt chunks' take-ins only waits for the next round, which runs it
            // first, as rank 0's does (#1133): the last chunk's step no longer waits for it
            // here. Every rank decides by itself; such a round has no sums.
            let wait = rows.held.len() < super::draft_defer::MAX_ROUNDS
                && super::draft_defer::defers(
                    super::draft_defer::on(),
                    !rows.dev.is_empty(),
                    reqs.iter().map(|r| r.max as usize),
                    reqs.iter().map(|r| {
                        let n = r.base as usize + r.tokens.len();
                        let ran = r.ran as usize;
                        (d.rows_read_from(n, r.start as usize, ran), ran)
                    }),
                );
            if wait {
                let step = std::mem::take(&mut rows.host[0]);
                rows.held.push((reqs, step));
                return Ok(Reply::Done);
            }
            // The held ones first, in their order; one that fails still lets this round run,
            // whose sums rank 0 waits for.
            let mut left = Ok(());
            for (held, step) in std::mem::take(&mut rows.held) {
                left = left.and(run_draft(d.as_mut(), &held, &step, &[], w));
                exec.recycle_rows(step);
            }
            let ran = run_draft(d.as_mut(), &reqs, &rows.host[0], &rows.dev, w);
            left?;
            ran?;
            Reply::Done
        }
        Request::TpDraftRelease { seq } => {
            drafter.as_mut().ok_or(NO_DRAFT_SPLIT)?.release(seq);
            release_held(&mut rows.held, seq);
            Reply::Done
        }
        Request::Hello { .. }
        | Request::Step { .. }
        | Request::Draft { .. }
        | Request::DraftRelease { .. } => {
            return Err(
                "a request of a model split by layers (--node-rank): this rank runs \
                        tensor parallelism over machines (--tp-rank)"
                    .into(),
            );
        }
    })
}
