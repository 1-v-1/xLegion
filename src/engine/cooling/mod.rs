//! The KV cooling policy: the pure decision functions of the cooling path, ported from Strata's
//! header-only policy code (see `docs/kv-cooling-refactor.md`, phases P0 and the code touchpoints
//! in `docs/strata-context-cache-porting.md` §4).
//!
//! Every function here is pure and deterministic — no I/O, no clocks, no allocator state — so the
//! scheduler can call them from anywhere and the unit tests can walk the scenarios by hand. The
//! wiring that turns a decision into a move (which window, which quiesce point) lives in the
//! caller; Strata's equivalents are `generate.cpp`'s serve loop and `conversation_cache.cpp`.
//!
//! Ports, with the Strata source each came from:
//!
//! - [`grid`] — `engine/include/strata/core/prompt_checkpoint_grid.hpp` (the #6052 fix included);
//! - [`victims`] — `engine/include/strata/program/conv_cache.hpp`;
//! - [`boundary`] — `engine/include/strata/program/message_boundary.hpp`;
//! - [`spill`] — `engine/include/strata/core/conversation_spill.hpp` (`spill_default_budget`,
//!   `SpillBudget`, `SpillCost`; the folder/lock namespace is P1/P2 wiring, not policy);
//! - [`ram_gate`] — `engine/include/strata/core/conversation_memory.hpp` (`auto_conversation_cache_mib`,
//!   `conversation_memory_admit`, `evict_for_ram`).
//!
//! One deliberate deviation from Strata: [`victims::rewind_keep`] compares tokens at full width.
//! Strata casts the prompt to `int32_t` before comparing (`conv_cache.hpp`'s `rewind_keep`);
//! Legion's token ids are `u32` and stay under 2^31, so the truncation would be a no-op — the
//! direct comparison is the same rule without the cast.

pub mod boundary;
pub mod grid;
pub mod ram_gate;
pub mod spill;
pub mod victims;

pub use boundary::message_checkpoint_boundary;
pub use grid::next_periodic_checkpoint;
pub use ram_gate::{
    EvictForRam, auto_conversation_cache_mib, conversation_memory_admit, evict_for_ram,
};
pub use spill::{SpillBudget, SpillCost, spill_default_budget};
pub use victims::{
    RESTORE_FIRST_USE_MIB, eviction_victim, restore_fits, rewind_keep, spread_victim,
};
