//! Draft depth for MTP heads (#280) and block drafters (DFlash 2, #521) from measured step
//! costs.
//!
//! A step that drafts `k` tokens per sequence verifies `1 + k` rows per sequence and runs the
//! draft head up to `k` times (a head with its own cache also takes in the positions just
//! verified, so it runs once at `k = 0` too). Each sequence `i` would gain `G_i(k)` tokens
//! (estimated from its own steps, [`crate::spec::adaptive::AdaptiveState::gain`]); the depth for
//! the next step maximizes the batch's expected tokens per millisecond,
//!
//! `sum_i G_i(k) / (V(b (1 + k)) + D(b) k)`,
//!
//! where `V(r)` is the measured time of a target step of `r` rows and `D(b)` that of one draft
//! pass over `b` sequences. Both are measured on the fly (exponential averages), so the depth
//! follows the model and the device: a dense target whose verify step costs the same for 1 or
//! 7 rows drafts deep, a MoE whose verify step grows with every row (more experts) drafts
//! shallow, and a jump in `V` (another matmul kernel past some row count) stops the depth below
//! it. A block drafter ([`DepthModel::block`]) drafts any depth in one pass: its term is `D(b)`.
//!
//! Rows never measured are interpolated between measured neighbours, or held at the nearest
//! measured value (optimistic above the largest: the policy goes there and measures it). Every
//! [`PROBE_EVERY`]th choice tries a depth next to the best one, so neighbours get measured and
//! drifting costs (a growing context) are followed. A new choice must beat the current one by
//! [`HYSTERESIS`] (a block drafter's climb by [`BLOCK_CLIMB`]), so noise does not flip depths (and the verify graph's shape) every step, and
//! the depth climbs one step per choice (it drops at once): a brief run of accepted drafts does
//! not buy a deep, expensive step.
//!
//! A shape's first step includes building its graph (on a GB10, 62-78 ms against 46-70 ms
//! steady, #1366). The first depth and each depth the policy climbs to are chosen once more
//! when their shape has been timed only once, before the policy moves on, so the climb
//! compares steady steps: otherwise its build timings stick to the shallow shapes, and the
//! depth it climbed to, the only one timed again, looks cheapest. Probes are not repeated.
//!
//! A block drafter's shapes are priced from steady steps only (a step after one of the same
//! shape): a step right after a shape change re-plans its graph and takes longer (+0.7 ms at
//! 8 rows, about +4 ms at 4-5 rows on a GB10, #1385), and priced at those, a depth the policy
//! only probes looked dearer than it runs. That extra time is kept per shape and charged once
//! per depth change (spread over [`PROBE_EVERY`] steps), and a probe runs two steps, so the
//! probed shape gets a steady timing too. A MTP head keeps pricing every step, except on a meta
//! backend with `--meta-co-init`, where its switch steps cost far more than its steady ones
//! ([`DepthModel::steady_prices`], #1361).
//!
//! Step and pass costs grow with the context (attention reads every cached key): they are
//! kept per context bucket ([`DepthModel::set_context`]: under 4K positions, then doubling),
//! so a long prompt's steps do not make every depth look dear to the short chats after it
//! (and a depth not visited since would stay dear until probed).
//!
//! Within the chosen cap, the head keeps drafting while its probability for the draft pays for
//! the pass ([`DepthModel::confidence_floor`]): `--spec-p-min` becomes a ceiling. A dense
//! target's tokens are expensive next to a pass, so its drafts go on at low confidence.
//!
//! A draft the head stops short of leaves a padding row in the verify step (its shape is the
//! chosen depth's), and padding repeats the sequence's last token, so on a MoE it reads few
//! experts the real rows did not. A drafted row costs more than a padding row: at each shape,
//! the step time is fitted against the rows that carry drafts ([`DepthModel::record_fill`]), and
//! the slope is charged to every further draft next to the pass (`--spec-row-cost`, #836).
//! The same fit prices each depth's shape at the drafts the head is expected to make under
//! that cap ([`DepthModel::verify_ms`]), so a deep shape the head mostly pads is compared at
//! what its padded steps cost, and the gain it is compared with counts only the drafts the
//! head makes and the verifier accepts ([`crate::spec::adaptive::AdaptiveState::rate_at`]).
//!
//! With `--spec-pad-longest` and one sequence there is no padding row to fit against: a verify
//! step runs as many rows as the draft, so each further draft adds a whole row to the step.
//! There a draft is charged what a row adds to the step on average up to the chosen depth, from
//! the step times by rows ([`DepthModel::pad_longest`]), and a depth that drafts at all is the
//! cap: a draft not made costs no row, so the floor decides how deep each step goes. (A batch
//! pads every sequence to its longest draft: it keeps the policy above.) On a MoE whose rows each
//! read their own experts (an RTX 4090 with Qwen4-35B-A3B: 6.3 ms for one row, +1.2-1.5 ms per
//! row), drafting on at low confidence cost more than it gained (#1371).

use crate::spec::SeqId;
use crate::spec::adaptive::MAX_GAIN_DEPTH;
use std::time::Instant;

/// Relative weight of a new sample in the step and pass averages.
const EWMA: f64 = 0.2;
/// Every this many choices, a neighbouring depth instead of the best one.
pub const PROBE_EVERY: usize = 16;
/// Factor by which a depth's predicted throughput must beat the current depth's to replace it.
pub const HYSTERESIS: f64 = 1.02;
/// [`HYSTERESIS`] for a block drafter's climb: its switch cost is charged on its own
/// ([`DepthModel::switch_ms`]), and a climb that does not hold drops back at once. On a GB10
/// with Qwen4-35B-A3B NVFP4 and DFlash 2, depth 7 beat depth 6 by 2-3% on a list chat, about
/// [`HYSTERESIS`] itself, so the policy stayed at 6 on half the servers (#1385).
const BLOCK_CLIMB: f64 = 1.01;
/// Depth before anything is measured.
const FIRST_DEPTH: usize = 2;
/// A MTP head's first depth for a batch of several sequences it has not chosen for yet
/// ([`DepthModel::choose`]).
const BATCH_FIRST_DEPTH: usize = 1;
/// Most a sample counts above the mean (see [`Mean::add`]).
const SPIKE: f64 = 1.25;
/// Lowest head confidence [`DepthModel::confidence_floor`] lets a draft through at.
pub const MIN_CONFIDENCE: f32 = 0.05;
/// Head confidence buckets of [`Calibration`].
const BUCKETS: usize = 10;
/// Per draft judged, the weight a confidence bucket keeps of what it knew before.
const CALIBRATION_DECAY: f32 = 0.995;

/// How often the head's drafts are accepted, by its confidence for them (buckets of 0.1),
/// counting only drafts whose predecessors were accepted. Starts calibrated (acceptance = the
/// bucket's middle, worth [`PRIOR_DRAFTS`] drafts): buckets below the floor are never tried, so a
/// head found less reliable than it claims raises the floor for good, while one more reliable
/// than its prior only lowers it as far as the floor has been.
#[derive(Debug, Clone)]
struct Calibration {
    accepted: [f32; BUCKETS],
    judged: [f32; BUCKETS],
}

/// Weight of [`Calibration`]'s prior, in drafts per bucket.
const PRIOR_DRAFTS: f32 = 4.0;

impl Default for Calibration {
    fn default() -> Self {
        Self {
            accepted: std::array::from_fn(|b| PRIOR_DRAFTS * (b as f32 + 0.5) / BUCKETS as f32),
            judged: [PRIOR_DRAFTS; BUCKETS],
        }
    }
}

impl Calibration {
    fn bucket(confidence: f32) -> usize {
        ((confidence.clamp(0.0, 1.0) * BUCKETS as f32) as usize).min(BUCKETS - 1)
    }

    fn record(&mut self, confidence: f32, accepted: bool) {
        let b = Self::bucket(confidence);
        self.accepted[b] = CALIBRATION_DECAY * self.accepted[b] + f32::from(u8::from(accepted));
        self.judged[b] = CALIBRATION_DECAY * self.judged[b] + 1.0;
    }

    /// The lowest confidence from which every bucket's acceptance is at least `p`.
    fn floor(&self, p: f32) -> f32 {
        let mut b = BUCKETS;
        while b > 0 && self.accepted[b - 1] >= p * self.judged[b - 1] {
            b -= 1;
        }
        b as f32 / BUCKETS as f32
    }
}

/// Per step that reached a draft position, the weight [`DraftLength`] keeps of what it knew.
const LENGTH_DECAY: f32 = 0.95;
/// Weight of [`DraftLength`]'s prior (every draft made), in steps that reached the position.
const LENGTH_PRIOR: f32 = 2.0;

/// How far the head drafts within a cap, whatever the verifier then accepts: per draft
/// position `j` (index `j - 1`), the steps whose head made draft `j - 1` under a cap of at least
/// `j`, and those where it made draft `j` too (its confidence floor did not stop it), decayed
/// per such step. Starts at every draft made.
#[derive(Debug, Clone)]
struct DraftLength {
    made: [f32; MAX_GAIN_DEPTH],
    reached: [f32; MAX_GAIN_DEPTH],
    prior: [f32; MAX_GAIN_DEPTH],
}

impl Default for DraftLength {
    fn default() -> Self {
        Self {
            made: [0.0; MAX_GAIN_DEPTH],
            reached: [0.0; MAX_GAIN_DEPTH],
            prior: [LENGTH_PRIOR; MAX_GAIN_DEPTH],
        }
    }
}

impl DraftLength {
    fn record(&mut self, cap: usize, drafted: usize) {
        for j in 0..(drafted + 1).min(cap).min(MAX_GAIN_DEPTH) {
            self.made[j] = LENGTH_DECAY * self.made[j] + f32::from(u8::from(j < drafted));
            self.reached[j] = LENGTH_DECAY * self.reached[j] + 1.0;
            self.prior[j] *= LENGTH_DECAY;
        }
    }

    /// Expected drafts a sequence carries into a verify step under a cap of `k`.
    fn expected(&self, k: usize) -> f64 {
        let (mut sum, mut p) = (0.0, 1.0);
        for j in 0..k.min(MAX_GAIN_DEPTH) {
            let w = self.prior[j];
            p *= ((self.made[j] + w) / (self.reached[j] + w)) as f64;
            sum += p;
        }
        sum
    }
}

/// Per chain judged under a cap of at least `j`, the weight [`FullChains`] keeps of what it knew.
const FULL_DECAY: f32 = 0.95;
/// Chains (decayed) judged under a cap of at least the current depth before a MTP head's depth
/// may climb past it ([`DepthModel::climb_pays`]).
const CLIMB_MIN_CHAINS: f32 = 4.0;
/// What a sequence drafting alone keeps of the chains of the sequence that drafted alone
/// before it ([`DepthModel::one_sequence`]).
const NEW_SEQUENCE_KEEP: f32 = 0.25;
/// Weight of a new chain in one sequence's averages per cap ([`SoloCap`]): about its last 8.
const SOLO_EWMA: f32 = 0.125;
/// Chains (decayed) one sequence ran under a cap before their measured price may take its depth
/// below that cap ([`DepthModel::held`]).
const HOLD_MIN_CHAINS: f32 = 8.0;
/// Chains (decayed) one sequence ran under its current cap before a climb from it is priced
/// from them ([`DepthModel::climb_pays`]); fewer: no climb yet.
const SOLO_MIN_CHAINS: f32 = 4.0;
/// Choices a batch of several sequences runs at a depth before it probes the depth above, while
/// its chains under a cap that allows the further draft are not measured yet
/// ([`DepthModel::choose`]).
const EARLY_PROBE: usize = 4;

/// How often the head's chain was accepted through draft `j` (index `j`, 1 up), over the chains
/// judged under a cap of at least `j`: the share of steps that a cap of `j` would have filled,
/// and so the most a cap of `j + 1` could add per sequence. Measured only, no prior.
#[derive(Debug, Clone, Default)]
struct FullChains {
    hits: [f32; MAX_GAIN_DEPTH + 1],
    tries: [f32; MAX_GAIN_DEPTH + 1],
    /// Of the chains in `tries[j]`, those accepted through draft `j - 1` (the ones draft `j`
    /// was judged in).
    reach: [f32; MAX_GAIN_DEPTH + 1],
    /// Whether any chain was judged.
    any: bool,
}

impl FullChains {
    fn record(&mut self, cap: usize, accepted: usize) {
        self.any |= cap > 0;
        for j in 1..=cap.min(MAX_GAIN_DEPTH) {
            self.hits[j] = FULL_DECAY * self.hits[j] + f32::from(u8::from(accepted >= j));
            self.reach[j] = FULL_DECAY * self.reach[j] + f32::from(u8::from(accepted + 1 >= j));
            self.tries[j] = FULL_DECAY * self.tries[j] + 1.0;
        }
    }

    /// Keeps `keep` of every count: older chains weigh less than the ones that come next.
    fn scale(&mut self, keep: f32) {
        for counts in [&mut self.hits, &mut self.reach, &mut self.tries] {
            for c in counts.iter_mut() {
                *c *= keep;
            }
        }
    }

    /// The share of chains accepted through draft `j`, once [`CLIMB_MIN_CHAINS`] were judged.
    fn share(&self, j: usize) -> Option<f32> {
        let j = j.min(MAX_GAIN_DEPTH);
        (self.tries[j] >= CLIMB_MIN_CHAINS).then(|| self.hits[j] / self.tries[j])
    }

    /// How often draft `j` was accepted where every draft before it was, once
    /// [`CLIMB_MIN_CHAINS`] chains were judged under a cap of at least `j` (1 where none of
    /// them reached it).
    fn next_rate(&self, j: usize) -> Option<f32> {
        let j = j.min(MAX_GAIN_DEPTH);
        (self.tries[j] >= CLIMB_MIN_CHAINS).then(|| {
            if self.reach[j] > 0.0 {
                self.hits[j] / self.reach[j]
            } else {
                1.0
            }
        })
    }
}

/// One sequence's chains judged under one cap `k`: their count (decayed as [`FullChains`]), and
/// over about the last 8 ([`SOLO_EWMA`]) the tokens a step gained, what it would have gained
/// under a cap of `k - 1` (the same chains cut a draft shorter), and the share accepted
/// through all `k` drafts.
#[derive(Debug, Clone, Copy, Default)]
struct SoloCap {
    n: f32,
    tokens: f32,
    less: f32,
    full: f32,
}

impl SoloCap {
    fn record(&mut self, cap: usize, accepted: usize) {
        self.n = FULL_DECAY * self.n + 1.0;
        let w = (1.0 / self.n).max(SOLO_EWMA);
        let gained = (1 + accepted) as f32;
        let less = (1 + accepted.min(cap - 1)) as f32;
        self.tokens += w * (gained - self.tokens);
        self.less += w * (less - self.less);
        self.full += w * (f32::from(u8::from(accepted >= cap)) - self.full);
    }
}

/// The costs measured in one context bucket.
#[derive(Debug, Clone, Default)]
struct Costs {
    step: Vec<Mean>,
    /// Block drafters ([`DepthModel::block`]): by verify shape, the steps that ran the shape of
    /// the step before (a shape's price, [`DepthModel::shape_ms`]).
    steady: Vec<Mean>,
    /// Block drafters: by verify shape, what its first step after another shape took more than
    /// its steady price ([`DepthModel::switch_ms`]).
    switch: Vec<Mean>,
    pass: Vec<Mean>,
    /// By verify shape (rows), step time over the rows that carry drafts.
    fill: Vec<Fill>,
}

/// Per sample, the weight a [`Fill`] keeps of what it knew before (about 50 steps).
const FILL_DECAY: f64 = 0.98;
/// Samples (decayed) a [`Fill`] needs before its slope counts.
const FILL_MIN: f64 = 8.0;
/// Least variance of the drafted rows a [`Fill`]'s slope needs (rows squared): steps that all
/// drafted the same tell nothing about a row.
const FILL_MIN_VAR: f64 = 0.1;

/// Least squares of a verify shape's step time `y` over its drafted rows `x`, with older steps
/// decayed by [`FILL_DECAY`]: the slope is what a drafted row costs more than a padding row.
#[derive(Debug, Clone, Copy, Default)]
struct Fill {
    w: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
    /// The drafted rows behind the shape's step average ([`Mean`]), weighted as that average
    /// weighs its steps: the point of the fit the step average stands at.
    base: Option<f64>,
}

impl Fill {
    fn add(&mut self, x: f64, y: f64) {
        self.w = FILL_DECAY * self.w + 1.0;
        self.x = FILL_DECAY * self.x + x;
        self.y = FILL_DECAY * self.y + y;
        self.xx = FILL_DECAY * self.xx + x * x;
        self.xy = FILL_DECAY * self.xy + x * y;
    }

    /// Milliseconds per drafted row (at least 0), once enough steps with different numbers of
    /// drafts are in.
    fn slope(&self) -> Option<f64> {
        if self.w < FILL_MIN {
            return None;
        }
        let (mx, my) = (self.x / self.w, self.y / self.w);
        let var = self.xx / self.w - mx * mx;
        if var < FILL_MIN_VAR {
            return None;
        }
        Some(((self.xy / self.w - mx * my) / var).max(0.0))
    }

    /// The slope ([`Self::slope`]) and the drafted rows the step average stands at
    /// ([`Self::base`]).
    fn fit(&self) -> Option<(f64, f64)> {
        Some((self.slope()?, self.base?))
    }
}

/// Context buckets: spans under 4096 positions, then 4K-8K, 8K-16K, and so on.
pub fn context_bucket(span: usize) -> usize {
    if span < 4096 {
        0
    } else {
        (span / 2048).ilog2() as usize
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Mean {
    ms: f64,
    n: u32,
}

impl Mean {
    /// A new shape's first step includes building its graph, and a shape the executor no longer
    /// keeps is rebuilt: the second sample replaces a higher first one, and later samples count
    /// at most [`SPIKE`] times the mean.
    fn add(&mut self, ms: f64) {
        self.ms = match self.n {
            0 => ms,
            1 => self.ms.min(ms),
            _ => self.ms + EWMA * (ms.min(SPIKE * self.ms) - self.ms),
        };
        self.n = self.n.saturating_add(1);
    }

    /// A plain exponential average (no first-step or spike rule).
    fn follow(&mut self, x: f64) {
        self.ms = if self.n == 0 {
            x
        } else {
            self.ms + EWMA * (x - self.ms)
        };
        self.n = self.n.saturating_add(1);
    }
}

/// Measured costs and the current depth of one engine.
#[derive(Debug)]
pub struct DepthModel {
    /// Whether the head runs a pass at depth 0 too (a head with its own cache takes in the
    /// verified positions every step; one reading the target's cache does not).
    take_in: bool,
    /// Whether one pass drafts any depth (a block drafter, [`Self::block`]).
    block: bool,
    /// Whether shapes are priced from their steady steps, with what a switch step takes more
    /// charged once per depth change ([`Self::record_step`]): a block drafter, and a MTP head
    /// whose switch steps cost far more than its steady ones ([`Self::steady_prices`]).
    steady: bool,
    /// Per context bucket ([`context_bucket`]): target step time by rows (sequences x tokens
    /// per sequence), and draft pass time by sequences in the pass.
    buckets: Vec<Costs>,
    /// The bucket of the steps being measured and chosen for ([`Self::set_context`]).
    active: usize,
    /// The last depth chosen by throughput (not a probe).
    current: Option<usize>,
    /// A MTP head's last depth chosen by throughput per batch size (index: sequences), which
    /// [`Self::choose`] starts from when the batch changes size.
    by_batch: Vec<Option<usize>>,
    /// The first depth or the depth just climbed to, and the verify shape (rows) it was chosen
    /// for: if that shape's only timing is the step just taken (which built its graph), it is
    /// chosen once more. For a block drafter, also a probe (the third field: always once more),
    /// and "timed" means a steady step ([`Self::record_step`]).
    retime: Option<(usize, usize, bool)>,
    /// The rows of the last step given to [`Self::record_step`], and whether that step ran
    /// another shape than the step before it (a switch).
    last_rows: Option<usize>,
    switched: bool,
    choices: usize,
    calibration: Calibration,
    /// [`Calibration`] of the head's first drafts alone ([`Self::first_floor`]).
    first: Calibration,
    /// Verify steps run only as many rows as their longest draft (`--spec-pad-longest`): a
    /// further draft is priced as a whole row of the step ([`Self::pad_longest`]).
    pad_longest: bool,
    length: DraftLength,
    /// The head's chains accepted through each draft ([`Self::climb_pays`]): in steps of one
    /// sequence, and in steps of several.
    full: FullChains,
    full_batch: FullChains,
    /// The chains of the sequence drafting alone by the cap they ran under (index: cap), which
    /// price its depth ([`Self::climb_pays`], [`Self::held`]).
    solo: [SoloCap; MAX_GAIN_DEPTH + 1],
    /// The chains the sequence drafting alone judged itself under a cap of at least `j` (index
    /// `j`, not decayed): the rate of a further draft ([`FullChains::next_rate`]) prices its
    /// climbs once [`SOLO_MIN_CHAINS`] are in.
    own: [f32; MAX_GAIN_DEPTH + 1],
    /// Of the chains in `own[j]`, those accepted through draft `j` and those accepted through
    /// draft `j - 1` (not decayed): the sequence's own rate of a further draft
    /// ([`Self::own_rate`]).
    own_hits: [f32; MAX_GAIN_DEPTH + 1],
    own_reach: [f32; MAX_GAIN_DEPTH + 1],
    /// The sequences of the last [`Self::choose`]: the batch the drafts recorded next were
    /// made for.
    batch: usize,
    /// The sequence that last drafted alone ([`Self::one_sequence`]): `full` holds its chains.
    single: Option<SeqId>,
    /// Choices since a batch of several sequences last changed size or depth or probed up
    /// ([`Self::choose`]).
    since_up: usize,
    /// A MTP head's last choice for one sequence (its depth), whose cycle the next
    /// [`Self::record_cycle`] times, and the rows of the target step since then.
    cycle_of: Option<usize>,
    stepped: Option<usize>,
    /// The depth of the last choice for one sequence drafting alone.
    solo_last: Option<usize>,
    /// Whether the step before the last [`Self::record_cycle`] was a decode or verify step
    /// alone ([`Self::record_step`]): a cycle is armed only after one, so it does not start
    /// with a prompt chunk's work (its take-in runs after the choice).
    pure: bool,
    /// When [`Self::tick`] last ran.
    ticked: Option<Instant>,
    /// What one sequence's whole cycle, from one choice to the next, took more than its
    /// modelled step cost ([`Self::record_cycle`]).
    host: Mean,
}

impl DepthModel {
    pub fn new(take_in: bool) -> Self {
        Self {
            take_in,
            block: false,
            steady: false,
            buckets: vec![Costs::default()],
            active: 0,
            current: None,
            by_batch: Vec::new(),
            retime: None,
            last_rows: None,
            switched: false,
            choices: 0,
            calibration: Calibration::default(),
            first: Calibration::default(),
            length: DraftLength::default(),
            pad_longest: false,
            full: FullChains::default(),
            full_batch: FullChains::default(),
            solo: [SoloCap::default(); MAX_GAIN_DEPTH + 1],
            own: [0.0; MAX_GAIN_DEPTH + 1],
            batch: 0,
            single: None,
            since_up: 0,
            own_hits: [0.0; MAX_GAIN_DEPTH + 1],
            own_reach: [0.0; MAX_GAIN_DEPTH + 1],
            cycle_of: None,
            stepped: None,
            solo_last: None,
            pure: false,
            host: Mean::default(),
            ticked: None,
        }
    }

    /// The next [`Self::choose`] is for sequence `id` drafting alone. A sequence other than the
    /// last one alone weighs the chains before it at [`NEW_SEQUENCE_KEEP`] (one sequence's depth
    /// is priced from its own chains, [`Self::climb_pays`] and [`Self::held`]): a reply that
    /// copies its prompt accepts most second drafts, a chat about one in four (#1371), so its
    /// own chains soon outweigh the last reply's. They are not dropped: started from nothing,
    /// each request ran some 5 steps at its first depth before it could climb, and as many at
    /// each depth it climbed to (a GB10 with Qwen4-35B-A3B NVFP4, where deep steps pay: chats
    /// 2% behind main).
    pub fn one_sequence(&mut self, id: SeqId) {
        if self.single != Some(id) {
            self.single = Some(id);
            self.full.scale(NEW_SEQUENCE_KEEP);
            for s in &mut self.solo {
                s.n *= NEW_SEQUENCE_KEEP;
            }
            self.own = [0.0; MAX_GAIN_DEPTH + 1];
            self.own_hits = [0.0; MAX_GAIN_DEPTH + 1];
            self.own_reach = [0.0; MAX_GAIN_DEPTH + 1];
        }
    }

    /// For verify steps that pad only to their longest draft (`--spec-pad-longest`): with one
    /// sequence, each further draft costs what a row adds to the step, averaged over the rows
    /// up to the chosen depth ([`Self::confidence_floor`]), instead of the drafted-row slope of
    /// one shape, which such steps never measure (every step of a shape drafted alike), and a
    /// depth that drafts at all is the cap ([`Self::choose`]).
    pub fn pad_longest(mut self, on: bool) -> Self {
        self.pad_longest = on;
        self
    }

    /// For a MTP head on a meta backend with `--meta-co-init` (#1361): price its shapes from
    /// their steady steps as a block drafter's ([`Self::record_step`]), its switch cost charged
    /// once per depth change and its probes run two steps. There a step that runs another shape
    /// than the step before initializes the step's graphs again (all of them, together), and on
    /// two V100s with Gemma 4 31B a 4-row verify step right after 3-row ones took 25-60 ms
    /// against 21.8 ms for the 3-row ones in a run. Priced at those, depth 3 (whose shape only
    /// its probes ran) looked 37-39 ms dear and the policy stayed at depth 2: 2.41 tokens a
    /// step against 2.79 without the flag on the same prompts.
    pub fn steady_prices(mut self, on: bool) -> Self {
        self.steady |= on;
        self
    }

    /// What one more row of `b` sequences' verify step costs on average up to depth `k`:
    /// `(V(b (1 + k)) - V(b)) / (b k)`, at least 0; `None` until both are known.
    pub fn added_row_ms(&self, b: usize, k: usize) -> Option<f64> {
        if k == 0 {
            return None;
        }
        let full = self.step_ms(b * (1 + k))?;
        let base = self.step_ms(b)?;
        Some(((full - base) / (b * k) as f64).max(0.0))
    }

    /// For a drafter that drafts a whole block in one pass whatever the depth and takes in
    /// every step's positions (DFlash 2, [`crate::spec::ModelDrafter::block_drafts`]): one pass
    /// at every depth, 0 included, so only the verify step's rows price the depth.
    pub fn block() -> Self {
        Self {
            block: true,
            steady: true,
            ..Self::new(true)
        }
    }

    /// [`Self::block`] for a drafter that holds its take-ins back while nothing is drafted
    /// ([`crate::spec::ModelDrafter::holds_take_ins`], #1373): depth 0 runs no pass, every
    /// other depth one.
    pub fn block_holding() -> Self {
        Self {
            block: true,
            steady: true,
            ..Self::new(false)
        }
    }

    /// Under a cap of `cap` (0: not the head's drafts), the drafter made `drafted` drafts, with
    /// these probabilities when it reports them, and the first `accepted` were accepted: every
    /// draft up to the first rejected one is judged, and the drafts made tell how far the
    /// drafter goes within a cap ([`Self::verify_ms`] prices a shape at the drafts it carries).
    pub fn record_drafts(
        &mut self,
        cap: usize,
        drafted: usize,
        confidence: &[f32],
        accepted: usize,
    ) {
        self.length.record(cap, drafted);
        let full = if self.batch > 1 {
            &mut self.full_batch
        } else {
            &mut self.full
        };
        full.record(cap, accepted.min(drafted));
        if self.batch <= 1 && (1..=MAX_GAIN_DEPTH).contains(&cap) {
            self.solo[cap].record(cap, accepted.min(drafted));
            let accepted = accepted.min(drafted);
            for j in 1..=cap {
                self.own[j] += 1.0;
                self.own_hits[j] += f32::from(u8::from(accepted >= j));
                self.own_reach[j] += f32::from(u8::from(accepted + 1 >= j));
            }
        }
        for (i, &c) in confidence.iter().enumerate().take(accepted + 1) {
            self.calibration.record(c, i < accepted);
        }
        if let Some(&c) = confidence.first() {
            self.first.record(c, accepted > 0);
        }
    }

    /// The steps measured and chosen for from now on read a context of `span` positions (the
    /// batch's longest): their costs go to, and come from, its bucket ([`context_bucket`]).
    pub fn set_context(&mut self, span: usize) {
        self.active = context_bucket(span);
        if self.buckets.len() <= self.active {
            self.buckets.resize(self.active + 1, Costs::default());
        }
    }

    /// A target step of `rows` rows (decode or verify, no prompt chunk) took `ms`.
    ///
    /// For a block drafter ([`Self::block`]), a step that runs another shape than the step
    /// before (a switch: a probe, a climb, a drop) re-plans or reloads its graph: on a GB10 with
    /// Qwen4-35B-A3B NVFP4 and DFlash 2, an 8-row step right after a 7-row one took 39-40 ms
    /// against 36.6-37.2 ms in a run of them, and a 4- or 5-row one about 4 ms more (#1385).
    /// Priced at its switch steps, a depth the policy only probes looks dearer than it runs, and
    /// the policy stuck a depth below where the chain held. So a shape is priced from its
    /// steady steps (those after a step of the same shape), and what its switch steps take more
    /// is kept apart ([`Self::switch_ms`]) and charged once per depth change ([`Self::choose`]).
    /// A MTP head ([`Self::new`]) prices every step as before (#1366: its 8-user policy relies
    /// on probes staying dear), unless [`Self::steady_prices`] asks for the block drafter's.
    pub fn record_step(&mut self, rows: usize, ms: f64) {
        if rows == 0 || !ms.is_finite() {
            return;
        }
        self.stepped = Some(rows);
        self.switched = self.last_rows != Some(rows);
        self.last_rows = Some(rows);
        let costs = &mut self.buckets[self.active];
        if costs.step.len() <= rows {
            costs.step.resize(rows + 1, Mean::default());
        }
        costs.step[rows].add(ms);
        if !self.steady {
            return;
        }
        if costs.steady.len() <= rows {
            costs.steady.resize(rows + 1, Mean::default());
            costs.switch.resize(rows + 1, Mean::default());
        }
        let steady = costs.steady[rows];
        if !self.switched {
            costs.steady[rows].add(ms);
        } else if steady.n > 0 {
            costs.switch[rows].follow((ms - steady.ms).min((SPIKE - 1.0) * steady.ms));
        }
    }

    /// The price of a step of `rows` rows in `c` (measured there, not interpolated): for a
    /// block drafter its steady steps' average once it has one ([`Self::record_step`]), else
    /// (and for a MTP head) every step's.
    fn shape_ms(&self, c: &Costs, rows: usize) -> Option<f64> {
        let steady = c.steady.get(rows).filter(|m| self.steady && m.n > 0);
        steady
            .or_else(|| c.step.get(rows).filter(|m| m.n > 0))
            .map(|m| m.ms)
    }

    /// Block drafters: what the first step of `rows` rows after another shape takes more than
    /// its steady price, in the active bucket (or the nearest one that has it; interpolated
    /// between measured shapes, held outside them), at least 0; 0 until measured.
    pub fn switch_ms(&self, rows: usize) -> f64 {
        let m = self.nearest(|c| predict_by(c.switch.len(), |i| measured(&c.switch, i), rows));
        m.unwrap_or(0.0).max(0.0)
    }

    /// The step average a verify shape's fill ([`Fill::base`]) follows: a block drafter's
    /// steady average ([`Self::shape_ms`]), whose switch steps stay out of the fill; every
    /// step's for a MTP head.
    fn fill_mean(&self, rows: usize) -> Option<Mean> {
        let costs = &self.buckets[self.active];
        if self.steady {
            if self.switched {
                return None;
            }
            costs.steady.get(rows).copied().filter(|m| m.n > 0)
        } else {
            costs.step.get(rows).copied().filter(|m| m.n > 0)
        }
    }

    /// The verify step of `rows` rows just given to [`Self::record_step`] carried `drafted`
    /// drafts (the other rows past each sequence's first padded its shape). Steps the step
    /// average does not trust (a shape's first two, which may build its graph, and spikes past
    /// [`SPIKE`] times its mean) are left out of the fit. The drafts behind the step average
    /// ([`Fill::base`]) follow every step as [`Mean::add`] weighs it.
    pub fn record_fill(&mut self, rows: usize, drafted: usize, ms: f64) {
        let Some(mean) = self.follow_base(rows, drafted, ms) else {
            return;
        };
        if mean.n > 2 && ms <= SPIKE * mean.ms {
            self.buckets[self.active].fill[rows].add(drafted as f64, ms);
        }
    }

    /// The decode step (no drafts) of `rows` rows just given to [`Self::record_step`]: it
    /// moved the step average a verify shape of as many rows shares, so the drafts behind that
    /// average ([`Fill::base`]) follow it at 0. It stays out of the fit: its rows are every
    /// sequence's first, not a verify step's padding.
    pub fn record_decode_fill(&mut self, rows: usize, ms: f64) {
        self.follow_base(rows, 0, ms);
    }

    /// Moves the drafts behind the step average of `rows` rows ([`Fill::base`]) as
    /// [`Mean::add`] just weighed a step of `ms` that carried `drafted` drafts; the shape's
    /// step average, `None` if it has none.
    fn follow_base(&mut self, rows: usize, drafted: usize, ms: f64) -> Option<Mean> {
        if !ms.is_finite() {
            return None;
        }
        let mean = self.fill_mean(rows)?;
        let costs = &mut self.buckets[self.active];
        if costs.fill.len() <= rows {
            costs.fill.resize(rows + 1, Fill::default());
        }
        let fill = &mut costs.fill[rows];
        let x = drafted as f64;
        fill.base = Some(match (mean.n, fill.base) {
            (1, _) | (_, None) => x,
            // The second step replaced the first one's time only if it was not higher.
            (2, Some(_)) if ms <= mean.ms => x,
            (2, Some(base)) => base,
            (_, Some(base)) => base + EWMA * (x - base),
        });
        Some(mean)
    }

    /// What a drafted row costs more than a padding row in a verify step of `rows` rows, in
    /// the active bucket (or the nearest one that has it): `None` until measured.
    pub fn row_ms(&self, rows: usize) -> Option<f64> {
        self.nearest(|c| c.fill.get(rows).and_then(Fill::slope))
    }

    /// `passes` draft passes over (at most) `seqs` sequences took `ms` in all.
    pub fn record_passes(&mut self, seqs: usize, passes: usize, ms: f64) {
        if seqs == 0 || passes == 0 || !ms.is_finite() {
            return;
        }
        let pass = &mut self.buckets[self.active].pass;
        if pass.len() <= seqs {
            pass.resize(seqs + 1, Mean::default());
        }
        pass[seqs].add(ms / passes as f64);
    }

    /// Predicted time of a target step of `rows` rows, in the active bucket (or, before it has
    /// any, the nearest one that has). A block drafter's shapes are priced from their steady
    /// steps ([`Self::record_step`]).
    pub fn step_ms(&self, rows: usize) -> Option<f64> {
        self.nearest(|c| self.price(c, rows))
    }

    /// [`Self::shape_ms`] at `rows`, else interpolated or held as [`predict`] does.
    fn price(&self, c: &Costs, rows: usize) -> Option<f64> {
        predict_by(c.step.len(), |i| self.shape_ms(c, i), rows)
    }

    /// Predicted time of the verify step of `b` sequences at depth `k`: the step time of its
    /// shape, moved along the shape's fill fit ([`Self::record_fill`]) from the drafts its
    /// steps carried to the drafts the head is expected to make under a cap of `k`. A depth
    /// whose drafts the head cuts short is priced with the padding it leaves, not with the
    /// fill its shape had when it was last chosen (#1366: a deep shape timed while padded
    /// looked cheap next to what the gain estimate expected it to carry). The step time and
    /// its fit come from the same context bucket: a bucket without a fit keeps its step time.
    pub fn verify_ms(&self, b: usize, k: usize) -> Option<f64> {
        let rows = b * (1 + k);
        let (step, fit) =
            self.nearest(|c| Some((self.price(c, rows)?, c.fill.get(rows).and_then(Fill::fit))))?;
        Some(match fit {
            Some((slope, base)) if k > 0 => {
                (step + slope * (b as f64 * self.length.expected(k) - base)).max(0.5 * step)
            }
            _ => step,
        })
    }

    /// Predicted time of one draft pass over `seqs` sequences (as [`Self::step_ms`]).
    pub fn pass_ms(&self, seqs: usize) -> Option<f64> {
        self.nearest(|c| predict(&c.pass, seqs))
    }

    /// `f` of the active bucket, else of the nearest bucket where it has a value (the shorter
    /// one first).
    fn nearest<T>(&self, f: impl Fn(&Costs) -> Option<T>) -> Option<T> {
        let a = self.active;
        (0..self.buckets.len()).find_map(|d| {
            let below = a
                .checked_sub(d)
                .and_then(|b| self.buckets.get(b))
                .and_then(&f);
            below.or_else(|| self.buckets.get(a + d).and_then(&f))
        })
    }

    /// Predicted tokens per millisecond for depth `k`, where `gains[i][k]` is what sequence `i`
    /// of the batch is expected to gain from a step with up to `k` drafts.
    pub fn throughput(&self, gains: &[Vec<f32>], k: usize) -> Option<f64> {
        let tokens: f64 = gains.iter().map(|g| g[k] as f64).sum();
        Some(tokens / self.step_cost(gains.len(), k)?)
    }

    /// Predicted time of a step of `b` sequences at depth `k`: its verify step and its draft
    /// passes.
    fn step_cost(&self, b: usize, k: usize) -> Option<f64> {
        let step = self.verify_ms(b, k)?;
        // Before the first draft pass, a tenth of the step (the heads are a layer or a few).
        let pass = self.pass_ms(b).unwrap_or(step / 10.0);
        let passes = match (self.block, self.take_in) {
            (true, true) => 1,
            (true, false) => usize::from(k > 0),
            (false, true) => k.max(1),
            (false, false) => k,
        };
        Some(step + pass * passes as f64)
    }

    /// The head confidence below which a further draft does not pay at depth `k`: a draft
    /// within the cap costs one more pass (shared by the batch) and what its verify row costs
    /// more than padding ([`Self::row_ms`], 0 until measured), and is worth a token's time if
    /// accepted, so drafting on pays where drafts are accepted more often than that cost over
    /// time per token (acceptance by confidence: [`Self::record_drafts`]). At most `ceiling`
    /// (`--spec-p-min`), at least [`MIN_CONFIDENCE`].
    pub fn confidence_floor(&self, gains: &[Vec<f32>], k: usize, ceiling: f32) -> f32 {
        self.floor_by(&self.calibration, gains, k, ceiling)
    }

    /// [`Self::confidence_floor`] for the head's first draft, from how its first drafts alone
    /// were accepted by confidence: a further draft at a given confidence is accepted less often
    /// than a first one, and calibrated on all of them, the floor declined first drafts a
    /// depth-1 cap (whose drafts are all first ones) made (on a GB10 with Qwen4-35B-A3B, 13% of
    /// one user's steps decoded without a draft against 8% at `--spec-k 1`, #1371).
    pub fn first_floor(&self, gains: &[Vec<f32>], k: usize, ceiling: f32) -> f32 {
        self.floor_by(&self.first, gains, k, ceiling)
    }

    fn floor_by(
        &self,
        calibration: &Calibration,
        gains: &[Vec<f32>],
        k: usize,
        ceiling: f32,
    ) -> f32 {
        let b = gains.len().max(1);
        let floor = match (self.pass_ms(b), self.throughput(gains, k)) {
            // Per sequence: its share of the pass, and its own row, in the batch's time.
            (Some(pass), Some(tokens_per_ms)) => {
                let row = if self.pad_longest && b == 1 {
                    self.added_row_ms(b, k)
                } else {
                    self.row_ms(b * (1 + k))
                }
                .unwrap_or(0.0);
                calibration.floor((pass * tokens_per_ms / b as f64 + row * tokens_per_ms) as f32)
            }
            _ => ceiling,
        };
        floor.clamp(MIN_CONFIDENCE.min(ceiling), ceiling)
    }

    /// The depth for the next step, at most `k_max`, of the batch whose sequences gain
    /// `gains[i][k]` tokens from a step of `k` drafts (`k` in `0..=k_max`).
    ///
    /// With [`Self::pad_longest`] and one sequence, `k_max` wherever drafting pays at all: a
    /// draft the head stops short of costs no row, so the depth is only a cap and the
    /// confidence floor prices each further draft as the row it adds. (Choosing between depths
    /// by the rows' step times misreads them there: a deep shape the drafts rarely reach is
    /// timed on its rebuilds and looks dear, so the depth sank to 1 and stayed.)
    ///
    /// A MTP head keeps its depth per batch size: a batch of a size it has not chosen for
    /// starts at [`FIRST_DEPTH`] for one sequence, [`BATCH_FIRST_DEPTH`] for more. A depth
    /// carried over from another batch size held where the new sequences' gain priors (which
    /// fade over some 30 steps) kept it: on a GB10 with Qwen4-35B-A3B, 4 users that joined
    /// after one user's long chain ran 30 steps of 3- and 4-row shapes at 57-64 ms where
    /// 2-row steps took 46 ms (#1371).
    pub fn choose(&mut self, gains: &[Vec<f32>], k_max: usize) -> usize {
        let k = self.choose_depth(gains, k_max);
        let k = if self.pad_longest && gains.len() == 1 && k > 0 {
            k_max
        } else {
            k
        };
        // Timed only where the step before ran the same depth: a switch step re-plans its graph
        // (far more under `--meta-co-init`), and a depth timed only on its probes looked dear.
        let solo = !self.block && gains.len() == 1;
        let same = solo && self.pure && self.solo_last == Some(k);
        self.cycle_of = same.then_some(k);
        self.solo_last = solo.then_some(k);
        k
    }

    /// The time since the last call, [`Self::record_cycle`]: called once per step, before the
    /// depth for the next one is chosen.
    pub fn tick(&mut self, now: Instant) {
        if let Some(t) = self.ticked.replace(now) {
            self.record_cycle(now.duration_since(t).as_secs_f64() * 1e3);
        } else {
            self.cycle_of = None;
            self.stepped = None;
            self.pure = false;
        }
    }

    /// `ms` passed since the last [`Self::choose`] (which arms a cycle only after a step without
    /// a prompt chunk, [`Self::pure`]): for one sequence drafting alone under a MTP
    /// head, the whole cycle of the depth chosen there (its draft passes, the verify step, and
    /// the host work around them), if a verify step of that depth's shape alone ran in between
    /// ([`Self::record_step`]; a step with a prompt chunk is not timed) and ran the shape of the
    /// step before it (a switch re-plans the graph: with `--spec-pad-longest` a cap repeated
    /// over a 2-row and then a 4-row step is not one). What it took more than
    /// the modelled cost of that depth ([`Self::step_cost`]; at least 0, at most that cost) is
    /// averaged as the host's share of a step ([`Self::solo_cost`]).
    pub fn record_cycle(&mut self, ms: f64) {
        let stepped = self.stepped.take();
        self.pure = stepped.is_some();
        let Some(k) = self.cycle_of.take() else {
            return;
        };
        if stepped != Some(1 + k) || self.switched || !ms.is_finite() {
            return;
        }
        if let Some(model) = self.step_cost(1, k) {
            self.host.follow((ms - model).clamp(0.0, model));
        }
    }

    /// What one sequence's step at depth `k` costs: its modelled cost ([`Self::step_cost`])
    /// and, for a MTP head, the host's share of a step measured on its whole cycles
    /// ([`Self::record_cycle`]). The model leaves that share out, and it is about the same at
    /// every depth, so the model prices a shallow step too cheap next to a deep one: on an
    /// AC922 with 2 GPUs and Qwen4-35B-A3B Q4_K_M, one user's random-prompt steps were modelled
    /// at 18.9 ms (depth 2) against 16.0 (depth 1), a 1.18 ratio, and ran 19.4 against 16.9
    /// (1.15), where depth 2 gained 1.19 times the tokens of depth 1 on the same chains; priced
    /// on the model, the depth sank to 1 on half the steps (main: a fifth), 3.6% slower (#1371).
    fn solo_cost(&self, k: usize) -> Option<f64> {
        let host = if self.block || self.host.n == 0 {
            0.0
        } else {
            self.host.ms
        };
        Some(self.step_cost(1, k)? + host)
    }

    /// [`Self::solo_cost`] of depths `deep` and `less`.
    fn solo_costs(&self, deep: usize, less: usize) -> Option<(f64, f64)> {
        Some((self.solo_cost(deep)?, self.solo_cost(less)?))
    }

    /// How often draft `j` of the sequence drafting alone was accepted where every draft
    /// before it was, over all its chains under a cap of at least `j` (1 where none reached it).
    fn own_rate(&self, j: usize) -> f32 {
        let j = j.min(MAX_GAIN_DEPTH);
        if self.own_reach[j] > 0.0 {
            self.own_hits[j] / self.own_reach[j]
        } else {
            1.0
        }
    }

    fn choose_depth(&mut self, gains: &[Vec<f32>], k_max: usize) -> usize {
        if gains.is_empty() || k_max == 0 {
            return 0;
        }
        let b = gains.len();
        if self.batch != b {
            self.since_up = 0;
        }
        self.batch = b;
        // The last depth's shape timed once (its graph build): once more, then compare.
        if let Some((k, rows, always)) = self.retime.take()
            && k <= k_max
            && rows == b * (1 + k)
            && (always || self.untimed(rows))
        {
            return k;
        }
        let known = if self.block {
            self.current
        } else {
            self.by_batch.get(b).copied().flatten()
        };
        let Some(cur) = known.map(|c| c.min(k_max)) else {
            // Nothing measured yet: a moderate depth, measured from the next step on. A MTP
            // head starts a batch of several sequences shallower (see [`Self::choose`]).
            let first = if self.block || b == 1 {
                FIRST_DEPTH
            } else {
                BATCH_FIRST_DEPTH
            };
            let k = first.min(k_max);
            self.set_current(b, k);
            self.retime = Some((k, b * (1 + k), false));
            return k;
        };
        // A block drafter pays a shape's switch cost once per depth change: spread over the
        // steps until the next probe, it is charged to every depth but the current one.
        // One sequence under a MTP head: each depth also pays the host's share of a step
        // ([`Self::solo_cost`]).
        let score = |k: usize| {
            let tokens: f64 = gains.iter().map(|g| g[k] as f64).sum();
            let cost = if b == 1 {
                self.solo_cost(k)
            } else {
                self.step_cost(b, k)
            };
            let charge = if !self.steady || k == cur {
                0.0
            } else {
                self.switch_ms(b * (1 + k)) / PROBE_EVERY as f64
            };
            cost.map_or(0.0, |ms| tokens / (ms + charge))
        };
        let top = (0..=k_max)
            .max_by(|&x, &y| score(x).total_cmp(&score(y)))
            .unwrap_or(cur);
        // Down at once, up one step at a time: a short run of accepted drafts lifts the
        // acceptance estimate for a step or two, and a deep step it does not hold up costs.
        let margin = if self.block && top > cur {
            BLOCK_CLIMB
        } else {
            HYSTERESIS
        };
        let best = if score(top) <= score(cur) * margin {
            cur
        } else if top > cur {
            if self.climb_pays(gains, cur, false) {
                cur + 1
            } else {
                cur
            }
        } else {
            top
        };
        if best > cur {
            self.remeasure(b, best);
        }
        let best = self.held(gains, best);
        self.set_current(b, best);
        self.choices += 1;
        let k = if best == cur && self.early_probe(gains, best, k_max) {
            best + 1
        } else if self.choices.is_multiple_of(PROBE_EVERY) {
            // A neighbour, alternating up and down, so both sides stay measured. A MTP head
            // skips a probe up that could not pay even if every chain were accepted
            // ([`Self::climb_pays`]): on a GB10 with Qwen4-35B-A3B, 4 sequences' 3- and 4-row
            // steps took ~10 ms more right after another shape (#1371). One sequence does not
            // skip it where the shape above is priced on fewer than two of its own timings
            // ([`Self::settled`]): priced at its first steps it could never pay, so it was
            // never probed again (Gemma 4 31B under `--meta-co-init` on an AC922 with 2 GPUs:
            // one user stayed at depth 2, its 4-row shape priced at 51.6 ms where it runs 23.7
            // against 21.8 at 3 rows, #1371).
            let up = (self.choices / PROBE_EVERY) % 2 == 1;
            match (up, best) {
                (true, d)
                    if d < k_max
                        && (b > 1 || self.settled(2 + d))
                        && !self.climb_pays(gains, d, true) =>
                {
                    d
                }
                (true, d) if d < k_max => d + 1,
                (_, d) if d > 0 => d - 1,
                (_, d) => d + 1,
            }
        } else {
            best
        };
        if k > best {
            self.remeasure(b, k);
        }
        // Only a climb's new depth and a batch's probe up: a MTP head's probe down, and one
        // sequence's probe up, keep their single step (a neighbour priced at its build stays
        // dear until the next probe of it; at 8 users re-timed probes once led the policy into
        // deeper steps that did not pay, before a batch climbed only on measured chains). A
        // batch's probe up of a shape not timed yet runs two steps ([`Self::early_probe`]). A
        // block drafter prices a shape from its steady steps only, so its probe runs two steps:
        // the first measures the switch, the second the shape.
        if best > cur && k == best {
            self.retime = Some((k, b * (1 + k), false));
        } else if self.steady && k != best {
            self.retime = Some((k, b * (1 + k), true));
        } else if b > 1 && k > best {
            self.retime = Some((k, b * (1 + k), false));
        }
        self.since_up = if best != cur || k > best {
            0
        } else {
            self.since_up + 1
        };
        k
    }

    /// Whether a MTP head's batch of several sequences at depth `best` probes `best + 1` now,
    /// out of the [`PROBE_EVERY`] turn: after [`EARLY_PROBE`] choices at its size and depth,
    /// while its chains under a cap of `best + 1` are not measured, if a climb could pay with
    /// every chain accepted ([`Self::climb_pays`]). A batch climbs only on that measure, and
    /// its probes up came every `2 PROBE_EVERY` choices with `b` chains each, so a batch needed
    /// two of them, ~64 steps, per depth: on a GB10 with Qwen4-35B-A3B NVFP4, 4 users ran their
    /// ~130 steps at 4 x 2 rows (43.9 ms) where main climbed to 4 x 4 and 4 x 5 (49.2 / 54.3 ms),
    /// 4.6% behind (#1371). Such a probe of a shape not timed yet runs two steps (its first
    /// builds the graph, and priced at it the shape kept every later probe out), so it measures
    /// `2 b` chains at once.
    fn early_probe(&self, gains: &[Vec<f32>], best: usize, k_max: usize) -> bool {
        let b = gains.len();
        !self.block
            && b > 1
            && best < k_max
            && self.since_up + 1 >= EARLY_PROBE
            && self.full_batch.share(best + 1).is_none()
            && self.climb_pays(gains, best, true)
    }

    /// Whether a MTP head's depth may climb from `cur` to `cur + 1`: only on measured
    /// acceptance. A further draft gains a token only where the chain was accepted through all
    /// `cur` drafts ([`FullChains`]), so at best the batch gains that share of a token per
    /// sequence; the climb must pay at that best case. The gain estimates start from a prior
    /// that fades over some 30 steps, so without this a server's first chat climbed to depth 3
    /// while its head mostly drafted one or two (4-row steps padded, +7 ms each on a GB10 with
    /// Qwen4-35B-A3B, #1371). Block drafters, a climb from depth 0, and a model that has judged
    /// no chain yet climb as before.
    ///
    /// With several sequences, a climb (not a `probe`) is priced at what the further draft was
    /// measured to add once chains ran under a cap that allowed it: the share accepted through
    /// draft `cur + 1`. Each new sequence's gain estimate takes an unseen position at the rate
    /// of the one before, so 16 users that had drafted one each climbed to two and stayed ~70
    /// steps at 111 ms (16 x 3 rows) where 16 x 2 took 89 ms for nearly as many tokens (GB10,
    /// Qwen4-35B-A3B, #1371). A probe keeps the best case, so that share is measured again,
    /// and until it is, a batch does not climb. A batch's chains are kept apart from one
    /// sequence's ([`Self::record_drafts`]): 4 users after one user's copy-heavy reply climbed
    /// on its chains to 4 x 4 rows (80 ms against 46 at 4 x 2) before their own came in.
    ///
    /// One sequence's climb is priced from the tokens its own last chains under the current cap
    /// gained a step ([`SoloCap`]), against the measured step costs of both depths: the further
    /// draft adds the share of those chains accepted through every draft, times how often a
    /// draft past such a chain was accepted ([`FullChains::next_rate`]; 1, the best case, for a
    /// `probe` and until the sequence judged [`SOLO_MIN_CHAINS`] chains of its own under a cap
    /// that allowed the draft, which a climb then measures: a recall reply after chats priced
    /// on the chats' rate stayed at depth 1 on a GB10 with Q5_K_M, #1371). Fewer than
    /// [`SOLO_MIN_CHAINS`] chains under the current cap: no climb yet. [`Self::held`] takes
    /// the depth back down where the deeper cap's own chains do not pay.
    fn climb_pays(&self, gains: &[Vec<f32>], cur: usize, probe: bool) -> bool {
        if self.block || cur == 0 || !(self.full.any || self.full_batch.any) {
            return true;
        }
        let b = gains.len();
        if b == 1 {
            return self.solo_climb_pays(cur, probe);
        }
        let full = &self.full_batch;
        let Some(share) = full.share(cur) else {
            return false;
        };
        let next = match (probe, full.share(cur + 1)) {
            (true, _) => share,
            (false, Some(next)) => next,
            (false, None) => return false,
        };
        match self.further_draft(gains, cur, next) {
            Some((deeper, at_cur)) => deeper > at_cur * HYSTERESIS,
            None => true,
        }
    }

    /// Tokens per millisecond at depth `cur + 1` if the further draft gains `share` of a token
    /// per sequence (at most what the gain estimates say), and at depth `cur`.
    fn further_draft(&self, gains: &[Vec<f32>], cur: usize, share: f32) -> Option<(f64, f64)> {
        let b = gains.len();
        let now: f64 = gains.iter().map(|g| g[cur] as f64).sum();
        let deeper: f64 = gains.iter().map(|g| g[cur + 1] as f64).sum();
        let tokens = (now + b as f64 * share as f64).min(deeper);
        Some((
            tokens / self.step_cost(b, cur + 1)?,
            self.throughput(gains, cur)?,
        ))
    }

    /// [`Self::climb_pays`] for one sequence at depth `cur`.
    fn solo_climb_pays(&self, cur: usize, probe: bool) -> bool {
        let s = self.solo[cur.min(MAX_GAIN_DEPTH)];
        if s.n < SOLO_MIN_CHAINS {
            return false;
        }
        let own = self.own[(cur + 1).min(MAX_GAIN_DEPTH)] >= SOLO_MIN_CHAINS;
        // The recent rate, or the sequence's own over all its chains where that is higher: the
        // depth drops ([`Self::held`]) where the last chains did poorly, which the recent rate
        // then keeps at the drop. On an AC922 with 2 GPUs and Qwen4-35B-A3B, one user's
        // random-prompt reply priced its climb back at that rate and stayed at depth 1 (#1371).
        let next = match (probe, own) {
            (false, true) => {
                let recent = self.full.next_rate(cur + 1).unwrap_or(1.0);
                recent.max(self.own_rate(cur + 1))
            }
            _ => 1.0,
        };
        match self.solo_costs(cur + 1, cur) {
            Some((deep, at)) => {
                f64::from(s.tokens + s.full * next) / deep > f64::from(s.tokens) / at * HYSTERESIS
            }
            _ => true,
        }
    }

    /// A MTP head's depth `k` for one sequence, taken down while the sequence's own last chains
    /// under the cap ([`SoloCap`], at least [`HOLD_MIN_CHAINS`]) gained fewer tokens per
    /// millisecond, at the measured cost of their step, than they would have one draft shorter
    /// at the cost of the step below (both their whole cycles once timed, [`Self::solo_costs`]).
    /// On a GB10 with Qwen4-35B-A3B Q5_K_M, one user's chats
    /// drafted a second draft in ~19% of the steps: 1 x 3 rows took 31.6 ms a step (drafts
    /// included) against 25.5 at 1 x 2 for 2.04 tokens against 1.78, as only 27% of the chains
    /// were accepted through the second draft (the gain estimates price an unreached position at
    /// the rate of the one before, 78%), so the chats ran 1.7-2.7% behind `--spec-k 1`. With
    /// NVFP4 a 1 x 4 step costs only ~9% more than 1 x 3, and a code reply's stretches whose
    /// chains fill depth 2 pay for a third draft: priced on a long average of its chains, the
    /// reply stayed at depth 2 and ran 2% behind main, whose gain estimates follow such
    /// stretches (#1371). The last ~8 chains follow them too, and a reply that copies its
    /// prompt keeps its depth.
    fn held(&self, gains: &[Vec<f32>], mut k: usize) -> usize {
        if self.block || gains.len() != 1 {
            return k;
        }
        while k >= 2 {
            let s = self.solo[k.min(MAX_GAIN_DEPTH)];
            if s.n < HOLD_MIN_CHAINS {
                break;
            }
            match self.solo_costs(k, k - 1) {
                Some((deep, less)) if f64::from(s.tokens) / deep <= f64::from(s.less) / less => {
                    k -= 1
                }
                _ => break,
            }
        }
        k
    }

    /// One sequence's climb or probe up to depth `k`: the chains under caps `k` and deeper ran
    /// before it, in other stretches of the reply, and the depth is priced on its new ones, so
    /// their count is cut to half of [`HOLD_MIN_CHAINS`] ([`Self::held`] waits for the rest).
    fn remeasure(&mut self, b: usize, k: usize) {
        if self.block || b != 1 {
            return;
        }
        for s in self.solo.iter_mut().skip(k) {
            s.n = s.n.min(HOLD_MIN_CHAINS / 2.0);
        }
    }

    /// `k` is the depth chosen by throughput, for a batch of `b` sequences.
    fn set_current(&mut self, b: usize, k: usize) {
        self.current = Some(k);
        if !self.block {
            if self.by_batch.len() <= b {
                self.by_batch.resize(b + 1, None);
            }
            self.by_batch[b] = Some(k);
        }
    }

    /// Whether a step of `rows` rows is priced on at least two of its own timings in the active
    /// bucket (steady ones where shapes are priced from those, [`Self::shape_ms`]): the
    /// second replaces a higher first one ([`Mean::add`]).
    fn settled(&self, rows: usize) -> bool {
        let costs = &self.buckets[self.active];
        let m = if self.steady {
            &costs.steady
        } else {
            &costs.step
        };
        m.get(rows).is_some_and(|m| m.n >= 2)
    }

    /// Whether a step of `rows` rows still needs a timing in the active bucket: a MTP head's
    /// shape timed exactly once (its graph build), a block drafter's shape without a steady
    /// step ([`Self::record_step`]).
    fn untimed(&self, rows: usize) -> bool {
        let costs = &self.buckets[self.active];
        if self.steady {
            costs.steady.get(rows).is_none_or(|m| m.n == 0)
        } else {
            costs.step.get(rows).is_some_and(|m| m.n == 1)
        }
    }
}

/// The average at `x`, or else interpolated between measured neighbours, or else the nearest
/// measured value.
fn predict(m: &[Mean], x: usize) -> Option<f64> {
    predict_by(m.len(), |i| measured(m, i), x)
}

/// `m[i]`'s average if it has samples.
fn measured(m: &[Mean], i: usize) -> Option<f64> {
    m.get(i).filter(|v| v.n > 0).map(|v| v.ms)
}

/// [`predict`] over the values `at(i)` of `i` in `0..len` (`None`: not measured).
fn predict_by(len: usize, at: impl Fn(usize) -> Option<f64>, x: usize) -> Option<f64> {
    if x < len
        && let Some(v) = at(x)
    {
        return Some(v);
    }
    let below = (0..x.min(len)).rev().find_map(|i| Some((i, at(i)?)));
    let above = (x + 1..len).find_map(|i| Some((i, at(i)?)));
    match (below, above) {
        (Some((i, a)), Some((j, b))) => Some(a + (b - a) * (x - i) as f64 / (j - i) as f64),
        (Some((_, a)), None) => Some(a),
        (None, Some((_, b))) => Some(b),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests;
