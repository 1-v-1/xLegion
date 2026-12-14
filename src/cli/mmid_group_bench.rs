//! `legion mmid-group-bench`: the grouped prompt-step expert op (#1369) against ggml's
//! `mul_mat_id` on one GPU (a development tool, so a build tree's release binary can check and
//! time it on the box it runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::core::mmid_group::bench::{self, Config};

#[derive(Args)]
pub struct MmidGroupBenchArgs {
    /// Tokens per step, comma separated (64-4096).
    #[arg(long, value_delimiter = ',', default_values_t = [64, 128, 300, 512])]
    tokens: Vec<usize>,
    /// Timed rounds (the best counts).
    #[arg(long, default_value_t = 3)]
    rounds: usize,
}

pub fn run(args: MmidGroupBenchArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let cfg = Config {
        toks: args.tokens,
        rounds: args.rounds,
        ..Config::default()
    };
    let rows = bench::run(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
    println!(
        "{:<13} {:>6} {:>9} {:>9} {:>8} {:>14} {:>16} {:>16}",
        "case", "tokens", "ggml µs", "op µs", "op/ggml", "experts mv/mq/bl", "differ", "by kind"
    );
    let mut differ = 0;
    for r in &rows {
        println!(
            "{:<13} {:>6} {:>9.1} {:>9.1} {:>8.3} {:>16} {:>16} {:>16}",
            r.case,
            r.n_tok,
            r.secs[0] * 1e6,
            r.secs[1] * 1e6,
            r.secs[1] / r.secs[0],
            format!("{}/{}/{}", r.kinds[0], r.kinds[1], r.kinds[2]),
            format!("{}/{}", r.differ, r.values),
            format!(
                "{}/{}/{}",
                r.differ_kind[0], r.differ_kind[1], r.differ_kind[2]
            ),
        );
        differ += r.differ;
    }
    if differ > 0 {
        anyhow::bail!("{differ} values differ from ggml's bits");
    }
    Ok(())
}
