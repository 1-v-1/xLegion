//! `LEGION_DEBUG_VRAM_TRACE=1` (debug, #1194): free VRAM per GPU around every engine step,
//! from `cudaMemGetInfo` (not a sampler that misses short peaks). Every second with steps it
//! logs, per GPU, the least and most free VRAM seen right before and right after the steps,
//! and once on the first step after an idle second what the GPUs had free while idle.

use std::time::{Duration, Instant};

/// How often the window's figures are logged.
const EVERY: Duration = Duration::from_secs(1);

/// The tracker; `None` unless the variable is set.
pub(super) struct VramTrace {
    gpus: Vec<usize>,
    /// Per GPU: least and most free VRAM in the window (bytes).
    low: Vec<usize>,
    high: Vec<usize>,
    steps: usize,
    since: Instant,
    last_step: Instant,
}

impl VramTrace {
    pub(super) fn from_env(n_gpus: usize) -> Option<Self> {
        let on = std::env::var("LEGION_DEBUG_VRAM_TRACE").is_ok_and(|v| !v.is_empty() && v != "0");
        (on && n_gpus > 0).then(|| Self {
            gpus: (0..n_gpus).collect(),
            low: vec![usize::MAX; n_gpus],
            high: vec![0; n_gpus],
            steps: 0,
            since: Instant::now(),
            last_step: Instant::now(),
        })
    }

    fn free(&self) -> Vec<usize> {
        #[cfg(feature = "cuda")]
        return self
            .gpus
            .iter()
            .map(|&g| crate::residency::cuda::raw_free(g).unwrap_or(0))
            .collect();
        #[cfg(not(feature = "cuda"))]
        vec![0; self.gpus.len()]
    }

    fn note(&mut self, free: &[usize]) {
        for (i, &f) in free.iter().enumerate() {
            self.low[i] = self.low[i].min(f);
            self.high[i] = self.high[i].max(f);
        }
    }

    /// Right before a step.
    pub(super) fn before(&mut self) {
        let free = self.free();
        if self.last_step.elapsed() >= EVERY {
            tracing::info!(
                idle_ms = self.last_step.elapsed().as_millis() as u64,
                free_mib = ?free.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                "vram trace: free VRAM after an idle gap"
            );
        }
        self.note(&free);
    }

    /// Right after a step, with what was running.
    pub(super) fn after(&mut self, decoding: usize, prefilling: usize) {
        let free = self.free();
        self.note(&free);
        self.steps += 1;
        self.last_step = Instant::now();
        if self.since.elapsed() >= EVERY {
            tracing::info!(
                steps = self.steps,
                decoding,
                prefilling,
                min_free_mib = ?self.low.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                max_free_mib = ?self.high.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                "vram trace: free VRAM around the window's steps"
            );
            self.low.fill(usize::MAX);
            self.high.fill(0);
            self.steps = 0;
            self.since = Instant::now();
        }
    }
}
