//! CLI settings for DFlash and DSpark draft selection.

#[derive(clap::Args)]
pub(super) struct DraftSettings {
    /// DFlash/DSpark draft temperature, at least 0 (0: greedy point-mass drafts).
    /// Must be 0 with --deterministic: stochastic draft randomness is shared across requests.
    #[arg(
        long,
        env = "LEGION_SPEC_DRAFT_TEMPERATURE",
        default_value_t = 0.0,
        value_parser = temperature
    )]
    pub spec_draft_temperature: f32,
    /// DSpark confidence threshold in [0, 1]; stop before a draft below it (unset: no cut).
    #[arg(
        long,
        env = "LEGION_SPEC_DRAFT_MIN_CONFIDENCE",
        value_parser = confidence
    )]
    pub spec_min_confidence: Option<f32>,
    /// DFlash/DSpark: positions of context a sequence keeps for drafting, a ring of the newest
    /// (default 4096). Replaces LEGION_SPEC_DRAFT_WINDOW.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub spec_draft_window: Option<u32>,
    /// DFlash/DSpark: the weights the drafter drafts with. `model` (default): as stored.
    /// `q8_0`: Q8_0 copies of a Hugging Face checkpoint's 16- and 32-bit matrices, made at load
    /// (z-lab's Qwen3.8-27B-DFlash2: 3.3 -> 1.75 GB a draft pass reads). `q4`: 4-bit copies of
    /// the same matrices (Q4_K; Q4_0 for rows not a multiple of 256 wide). Drafts only: every
    /// token is verified by the target. Greedy output is unchanged only if target logits and
    /// token selection at every committed position stay identical; acceptance can change
    /// target step shapes and their numerics. Exact stochastic acceptance preserves the target
    /// distribution, not the plain decoder's seeded sample path.
    /// A GGUF drafter is read as stored. An FP8 Hugging Face drafter's block-scaled matrices
    /// are read as Q8_0 with every value.
    #[arg(long, value_enum, default_value_t = legion::spec::DraftWeights::Model)]
    pub spec_draft_weights: legion::spec::DraftWeights,
    /// The output head rows drafts are scored with: by a DFlash drafter that borrows the
    /// target's head (`--spec dflash`), or by the MTP head of qwen4exp, qwen35 and glm5-next
    /// (`--spec mtp`). `model`: as stored (all of them, or the first --spec-draft-vocab; on
    /// glm5-next also the number tokens past them).
    /// `q4`: a 4-bit copy of those rows made at load (Q4_K, the head's scales folded in), which
    /// a draft pass reads instead (Qwen3.8-27B's FP8 head, 131,072 rows: 671 -> 377 MB;
    /// GLM-5.3-Flash Maya-S's Q6_K head at --spec-draft-vocab 65536: 212 -> 145 MiB, ~0.7 ms
    /// less a step on a GB10 but lower acceptance on some chats).
    /// `auto` (default): `q4` for the qwen4exp MTP head on an integrated GPU (GB10) when the
    /// target's head is 16- or 32-bit (Qwen3.8-Flash-Next-NVFP4's BF16 head), and for a DFlash
    /// drafter of a qwen4exp target borrowing such a head on one integrated GPU (Qwen4-35B-A3B
    /// NVFP4 with its DFlash 2 drafter on a GB10: chats +6-13%), else `model` (other targets'
    /// DFlash drafters: `q4` only when given). Drafts only: every token is verified by the
    /// target. Unchanged greedy output requires identical target logits and token selection at every committed position;
    /// changed acceptance can change target step shapes. Exact stochastic acceptance preserves
    /// the target distribution, not the plain decoder's seeded sample path. Ignored for a
    /// DFlash drafter with its own head.
    #[arg(long, value_enum, default_value_t = legion::spec::DraftLmHead::Auto)]
    pub spec_draft_lm_head: legion::spec::DraftLmHead,
    /// DFlash 2 (opt-in): the draft pass over several sequences attends all of them in one
    /// flash attention per drafter layer, their caches slots of one pool (a slot for each of
    /// --max-seqs, made when the first sequence drafts), instead of one small attention per
    /// sequence and layer. Drafts only: every token is verified by the target, but the drafts'
    /// numerics differ slightly, so with 2 or more sequences drafting at once acceptance (and
    /// under --deterministic the text) can move. One sequence drafts as without it.
    #[arg(long)]
    pub spec_draft_batched_attn: bool,
    /// DFlash and DFlash 2: a round in which nothing is drafted (many users, or
    /// `--spec-max-batch`) holds the decoding sequences' rows on the host, and the next round
    /// that drafts (or the 64th held row) takes them in first, in one graph: an idle drafter
    /// costs nothing per step (Qwen4-35B-A3B NVFP4 with its DFlash 2 drafter on a GB10, gated
    /// at 8+ users: 16 users 242 -> 262 tok/s). `off`: every step's rows go in at once. Default:
    /// `on` for a qwen4exp target and for a Muse Glimmer target without --spec-fixed or
    /// --deterministic (its DFlash drafter took each user's rows in alone, every step), `off`
    /// for others. The same positions reach the drafter
    /// either way; only rounding of its cache can differ, so drafts (never the verified tokens'
    /// rule) and with them acceptance and greedy text may move.
    #[arg(long, value_name = "on|off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_draft_hold_take_ins: Option<bool>,
    /// DFlash (not DFlash 2, which always does), greedy drafts: the users drafting in a round
    /// (two or more) share one take-in graph and one draft pass per block length, so the
    /// drafter's layers and the output head it borrows are read once a round instead of once
    /// per user (Muse Glimmer 30B on a GB10, whose head has 202K rows: 6 users 65 -> 70-73
    /// tok/s, 4 users 57-58 -> 59-61). `off`: each user's take-in and pass alone.
    /// Default: `on` for a Muse Glimmer target without --spec-fixed or --deterministic, `off`
    /// for others. Drafts only: the batched matmuls round differently, so acceptance and
    /// greedy text can move.
    #[arg(long, value_name = "on|off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_draft_one_pass: Option<bool>,
    /// A block drafter (DFlash 2) without --spec-fixed: a new sequence starts its depth
    /// estimates from the drafter's recent chains over all sequences, instead of the fixed prior
    /// (0.7 acceptance per position, which had 16 new users of Qwen4-35B-A3B draft 7 deep for
    /// their first ~30 steps where recent sequences settled at 4). Default: `on` for a qwen4exp
    /// target, `off` for others. Changes the depths drafted, so greedy text can move.
    #[arg(long, value_name = "on|off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_draft_shared_prior: Option<bool>,
}

fn temperature(value: &str) -> Result<f32, String> {
    let value = value.parse::<f32>().map_err(|e| e.to_string())?;
    if value >= 0.0 {
        Ok(value)
    } else {
        Err("draft temperature must be at least 0".into())
    }
}

fn confidence(value: &str) -> Result<f32, String> {
    let value = value.parse::<f32>().map_err(|e| e.to_string())?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("minimum confidence must be in [0, 1]".into())
    }
}

#[cfg(test)]
mod tests;
