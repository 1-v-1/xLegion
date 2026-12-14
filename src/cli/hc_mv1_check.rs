//! `legion hc-mv1-check`: the one-token-to-8-token Q8_0 hyper-connection mixer ops' bits against
//! ggml's chain on one GPU (#1371; a development tool, so a build tree's release binary can check
//! the box it runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::qwen4::hc_mv1::check;

#[derive(Args)]
pub struct HcMv1CheckArgs {
    /// Values per stream (n_embd; Qwen4-35B-A3B: 2048).
    #[arg(long, default_value_t = 2048)]
    e: usize,
    /// The mixer's low rank.
    #[arg(long, default_value_t = 256)]
    rank: usize,
    /// Merged inject rows after the down rows.
    #[arg(long, default_value_t = 4)]
    inject: usize,
    /// Columns per step, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 3, 4, 5, 8])]
    cols: Vec<usize>,
}

pub fn run(args: HcMv1CheckArgs) -> anyhow::Result<()> {
    // ggml's own CUDA graphs off before CUDA starts, as `legion serve` sets them.
    if std::env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_none() {
        // SAFETY: before CUDA starts; nothing else reads the environment.
        unsafe { std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1") };
    }
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    legion::ggml::stage_graph::set_enabled(true);
    println!(
        "{:>5} {:>14} {:>14} {:>14} {:>14} {:>10}",
        "cols", "lo diff/out", "inject", "mixed", "q8_1 bytes", "max diff"
    );
    let mut bad = 0;
    for c in check::check(&mut gpu, args.e, args.rank, args.inject, &args.cols)
        .map_err(anyhow::Error::msg)?
    {
        let f = |(o, d): (usize, usize)| format!("{d}/{o}");
        println!(
            "{:>5} {:>14} {:>14} {:>14} {:>14} {:>10.3e}",
            c.cols,
            f(c.lo),
            f(c.inject),
            f(c.mixed),
            f(c.blocks),
            c.max_diff
        );
        bad += c.lo.1 + c.inject.1 + c.mixed.1 + c.blocks.1;
    }
    anyhow::ensure!(bad == 0, "{bad} outputs differ from ggml's");
    println!("all bits equal to ggml's");
    Ok(())
}
