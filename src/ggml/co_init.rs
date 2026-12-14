//! `legion serve --meta-co-init` (#1361): kept graphs on a meta backend (tensor parallelism)
//! re-initialized only when their per-device tensors are really gone, and then together with
//! the graphs the backend ran last.
//!
//! A meta buffer files the per-device tensors that graphs make in it (intermediates, inputs,
//! views of its static tensors) in one of two containers. Initializing a tensor files it in
//! the current one; a compute that rebuilds its per-device subgraphs clears the other one, and
//! the next initialization after such a rebuild switches to that cleared container, which makes
//! every tensor filed before it unreachable. So a graph's tensors in a buffer last until some
//! graph is initialized there after a rebuild, not until another graph merely runs over it.
//!
//! By default [`super::Backend::ready_kept`] re-initializes a kept graph whenever another kept
//! graph ran over one of its buffers. With MTP the verify step and the head's passes share the
//! cache pool (the head reads the target's cache) and the weights, so each step's verify graph
//! and the head's graphs are initialized again every step, one after another: each of those
//! initializations lands after a rebuild and drops the others' tensors (Gemma 4 31B on two
//! V100s: ~2 ms of host time a step with both GPUs idle).
//!
//! Here [`State`] follows the containers exactly (an id per buffer's current container, and
//! whether a rebuild ran since its last initialization), so a graph whose tensors are still
//! filed is run as it is. When one is not, it is initialized again (in the buffers that switched)
//! together with those of the backend's last [`RECENT`] kept graphs still alive (through the
//! [`Registration`] each kept graph holds) that ran since the last such initialization or
//! lately ([`ACTIVE`]): all in the same container, so the step's graphs then alternate with no
//! initialization at all until a new graph is built or a plain graph runs. One sequence's verify
//! graphs (one per draft depth) are pinned ([`State::pin`]) and go along even when they have
//! not run lately, so a change of draft depth at one user runs the next verify graph as it is
//! filed (only the meta backend's rebuild of its subgraphs) instead of initializing every
//! graph of the step again (25-60 ms for a step of ~22 ms, Gemma 4 31B on two V100s).
//!
//! A prompt step's graph ([`State::solo`]) is never initialized together with the others, nor
//! they with it: it is initialized alone, launched, and the step's graphs that its
//! initialization dropped are initialized again while it computes ([`co_init_behind`]), so the
//! first verify step finds them filed. That host work (~20K per-device tensors, 40-50 ms for
//! Gemma 4 31B on two V100s) used to run with both GPUs idle, before the prompt step or the
//! first verify step of every request.
//!
//! Only the host's bookkeeping changes: the same graphs run with the same tensors and memory,
//! so outputs are the same. Off by default.

use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{GgmlError, KeptGraph, ffi};

#[cfg(test)]
mod tests;

static ON: AtomicBool = AtomicBool::new(false);

/// Turns `--meta-co-init` on or off for the kept graphs made from now on.
pub fn set_meta_co_init(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether `--meta-co-init` is on.
pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The most kept graphs (besides the one made ready) initialized together: the decode and
/// verify graphs and the MTP head's kept shapes of a few sequences drafting together (15
/// take-in shapes at 4 sequences, #858), with some room.
pub(crate) const RECENT: usize = 32;

/// Kept graph computes back that count as active for [`co_init`] even before the last one: a
/// few decode steps (verify, take-in, draft passes).
const ACTIVE: u64 = 16;

/// What re-initializing a kept graph takes, without the graph itself.
struct Entry {
    graph: NonNull<ffi::ggml_cgraph>,
    tensors: Vec<NonNull<ffi::ggml_tensor>>,
    resident: Vec<usize>,
}

// SAFETY: raw handles of a kept graph, used only under `REG`'s lock while the graph lives (its
// `Registration` removes the entry before the graph is freed).
unsafe impl Send for Entry {}

/// The live kept graphs, by serial (only while `--meta-co-init` is on).
static REG: Mutex<Option<HashMap<u64, Entry>>> = Mutex::new(None);

fn reg() -> std::sync::MutexGuard<'static, Option<HashMap<u64, Entry>>> {
    REG.lock().unwrap_or_else(|e| e.into_inner())
}

/// A kept graph's entry in the registry while it lives. Declared first in [`KeptGraph`], so it
/// is dropped before the graph's context.
#[derive(Default)]
pub(crate) struct Registration(Option<u64>);

impl Registration {
    /// Registers the kept graph `serial` (its graph, kept tensors and resident buffers) if
    /// `--meta-co-init` is on.
    pub(crate) fn new(
        serial: u64,
        graph: NonNull<ffi::ggml_cgraph>,
        tensors: &[NonNull<ffi::ggml_tensor>],
        resident: &[usize],
    ) -> Self {
        if !on() {
            return Self(None);
        }
        let entry = Entry {
            graph,
            tensors: tensors.to_vec(),
            resident: resident.to_vec(),
        };
        reg().get_or_insert_with(HashMap::new).insert(serial, entry);
        Self(Some(serial))
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        if let Some(serial) = self.0
            && let Some(m) = reg().as_mut()
        {
            m.remove(&serial);
        }
    }
}

/// A meta buffer as [`State`] follows it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Buf {
    /// Its current container (an id, not ggml's index).
    container: u64,
    /// A rebuild ran over it since its last initialization: the next one switches container.
    switch: bool,
}

/// The containers of a meta backend's buffers and where its kept graphs' tensors are filed.
#[derive(Default)]
pub(crate) struct State {
    bufs: HashMap<usize, Buf>,
    /// Per kept graph: the container each of its resident buffers had at its initialization.
    recs: HashMap<u64, Vec<(usize, u64)>>,
    /// The kept graphs computed last (serials, distinct, newest last).
    recent: VecDeque<u64>,
    /// Kept graph computes so far, and per graph the count at its last compute.
    computes: u64,
    last: HashMap<u64, u64>,
    /// [`Self::computes`] at the last [`co_init`]: only graphs computed since then are
    /// initialized together at the next one (a prompt's chunks do not drag the decode graphs
    /// along, nor a decode step the prompt graphs).
    co_at: u64,
    /// The kept graphs initialized here before.
    known: std::collections::HashSet<u64>,
    /// One sequence's verify graphs ([`super::Backend::pin_kept`]): initialized together with
    /// the step's graphs whenever one of them is, so a change of draft depth finds the next
    /// verify shape still filed instead of initializing every graph of the step again.
    pinned: std::collections::HashSet<u64>,
    /// Prompt steps' graphs ([`Self::solo`]): initialized alone, never as companions.
    solo: std::collections::HashSet<u64>,
    /// A solo graph initialized alone whose companions wait for its launch
    /// ([`co_init_behind`]).
    behind: Option<u64>,
    next: u64,
}

impl State {
    /// Whether kept graph `serial`'s tensors are all still filed where it initialized them.
    pub(crate) fn valid(&self, serial: u64) -> bool {
        self.recs.get(&serial).is_some_and(|rec| {
            rec.iter()
                .all(|&(b, c)| self.bufs.get(&b).is_some_and(|m| m.container == c))
        })
    }

    /// Kept graph `serial` was initialized again in `buffers`, whole (every resident buffer the
    /// first time).
    pub(crate) fn init(&mut self, serial: u64, buffers: &[usize]) {
        let next = &mut self.next;
        let rec = self.recs.entry(serial).or_default();
        for &b in buffers {
            let m = self.bufs.entry(b).or_insert_with(|| {
                *next += 1;
                Buf {
                    container: *next,
                    switch: false,
                }
            });
            if m.switch {
                *next += 1;
                m.container = *next;
                m.switch = false;
            }
            match rec.iter_mut().find(|(rb, _)| *rb == b) {
                Some(e) => e.1 = m.container,
                None => rec.push((b, m.container)),
            }
        }
    }

    /// Of kept graph `serial`'s `resident` buffers, those whose tensors of it are gone (all of
    /// them if it was never initialized here).
    pub(crate) fn stale(&self, serial: u64, resident: &[usize]) -> Vec<usize> {
        let Some(rec) = self.recs.get(&serial) else {
            return resident.to_vec();
        };
        let kept = |b: usize| {
            rec.iter()
                .any(|&(rb, c)| rb == b && self.bufs.get(&b).is_some_and(|m| m.container == c))
        };
        resident.iter().copied().filter(|&b| !kept(b)).collect()
    }

    /// A compute ran: kept graph `(serial, used buffers)`, which rebuilds over its buffers, or
    /// a plain graph (`None`), whose own initializations and buffers are not known: then every
    /// kept graph counts as dropped.
    pub(crate) fn computed(&mut self, kept: Option<(u64, &[usize])>) {
        match kept {
            Some((serial, used)) => {
                for &b in used {
                    self.bufs
                        .entry(b)
                        .or_insert(Buf {
                            container: 0,
                            switch: true,
                        })
                        .switch = true;
                }
                self.computes += 1;
                self.last.insert(serial, self.computes);
                if self.recent.back() != Some(&serial) {
                    self.recent.retain(|&s| s != serial);
                    self.recent.push_back(serial);
                    while self.recent.len() > RECENT {
                        self.recent.pop_front();
                    }
                }
            }
            None => {
                self.recs.clear();
                for m in self.bufs.values_mut() {
                    m.switch = true;
                }
            }
        }
    }

    /// Forgets kept graph `serial` (dropped).
    fn forget(&mut self, serial: u64) {
        self.recs.remove(&serial);
        self.last.remove(&serial);
        self.known.remove(&serial);
        self.pinned.remove(&serial);
        self.solo.remove(&serial);
        if self.behind == Some(serial) {
            self.behind = None;
        }
        self.recent.retain(|&s| s != serial);
    }

    /// Kept graph `serial` is a prompt step's: initialized alone, its companions behind its
    /// launch ([`co_init_behind`]), and never initialized as a companion itself.
    pub(crate) fn solo(&mut self, serial: u64) {
        self.solo.insert(serial);
    }

    /// The solo graph whose companions wait for its launch, if `serial` is it.
    pub(crate) fn behind(&self, serial: u64) -> bool {
        self.behind == Some(serial)
    }

    /// Kept graph `serial` is one of the verify shapes of one sequence: the next draft depth's.
    pub(crate) fn pin(&mut self, serial: u64) {
        self.pinned.insert(serial);
    }

    /// The kept graphs [`co_init`] initializes with `serial` (not valid any more): the recent
    /// ones active since compute `since`, and while a pinned graph is among them (or is
    /// `serial`), every pinned one, active or not, oldest first.
    fn companions(&self, serial: u64, since: u64) -> Vec<u64> {
        let pinned = |s: &u64| self.pinned.contains(s);
        let family =
            pinned(&serial) || (self.recent.iter()).any(|s| pinned(s) && self.active(*s, since));
        let mut out: Vec<u64> = (self.recent.iter())
            .filter(|&&s| self.active(s, since) || (family && pinned(&s)))
            .copied()
            .collect();
        if family {
            let mut rest: Vec<u64> = (self.pinned.iter())
                .filter(|s| !self.recent.contains(s))
                .copied()
                .collect();
            rest.sort_unstable();
            out.extend(rest);
        }
        out.retain(|&s| s != serial && !self.solo.contains(&s) && !self.valid(s));
        out
    }

    /// Whether kept graph `serial` is initialized with the next one made ready: computed since
    /// compute `since` (the last [`co_init`]) or within the last [`ACTIVE`] computes.
    fn active(&self, serial: u64, since: u64) -> bool {
        self.last
            .get(&serial)
            .is_some_and(|&at| at > since || at + ACTIVE > self.computes)
    }
}

/// Initializes `kept` again where its tensors are gone ([`State::stale`], and where its nodes
/// read those), and with it every active recent kept graph of the backend ([`State::active`])
/// whose tensors that dropped, each with a new graph id (the meta backend rebuilds its
/// subgraphs). Returns how many tensors were initialized.
///
/// # Safety
/// `kept` and the backend's other kept graphs are not running (the backend is idle: `&mut`).
pub(crate) unsafe fn co_init(state: &mut State, kept: &KeptGraph) -> Result<usize, GgmlError> {
    let stale = state.stale(kept.serial(), kept.resident_buffers());
    let (mut n, redone) = kept.reinit_where_buffers(|b| stale.contains(&b))?;
    // SAFETY: a live kept graph, not running (the caller's).
    unsafe { super::graph_uid::set_uid(kept.graph().raw(), super::graph_uid::next_uid()) };
    let known = !state.known.insert(kept.serial());
    state.init(kept.serial(), &redone);
    // A prompt step's graph: the others once it is launched.
    if state.solo.contains(&kept.serial()) {
        state.behind = Some(kept.serial());
        return Ok(n);
    }
    state.behind = None;
    // A graph built just now (a prompt's chunks, new shapes), or graphs dropped again soon after
    // the last co-initialization: no steady alternation to keep, so only this one is
    // initialized, as by default (the others' per-device tensors would move again, and
    // ggml-cuda capture their CUDA graphs anew).
    if !known || state.computes < state.co_at + ACTIVE {
        return Ok(n);
    }
    let companions = state.companions(kept.serial(), state.co_at);
    state.co_at = state.computes;
    // SAFETY: the caller's.
    n += unsafe { init_all(state, companions)? };
    Ok(n)
}

/// After the launch of solo graph `kept` ([`State::solo`], initialized alone by [`co_init`]):
/// initializes again the graphs [`co_init`] would have initialized with it, in the containers
/// its compute's rebuild left current, while it computes; then `kept` itself in those same
/// containers (no rebuild in between, so nothing switches), since the host reads its outputs
/// through its per-device tensors once it is done. Returns how many tensors it initialized.
///
/// # Safety
/// No kept graph of the backend runs but `kept`, launched already: its per-device tensors in
/// the old containers stay as they are until the next rebuild (the running work keeps them),
/// and the new ones are views of the same memory.
pub(crate) unsafe fn co_init_behind(
    state: &mut State,
    kept: &KeptGraph,
) -> Result<usize, GgmlError> {
    let serial = kept.serial();
    if state.behind != Some(serial) {
        return Ok(0);
    }
    state.behind = None;
    let companions = state.companions(serial, state.co_at);
    state.co_at = state.computes;
    // SAFETY: the caller's.
    let mut n = unsafe { init_all(state, companions)? };
    let stale = state.stale(serial, kept.resident_buffers());
    if !stale.is_empty() {
        let (m, redone) = kept.reinit_where_buffers(|b| stale.contains(&b))?;
        n += m;
        // SAFETY: a live kept graph; its launch is done with its handle (the caller's).
        unsafe { super::graph_uid::set_uid(kept.graph().raw(), super::graph_uid::next_uid()) };
        state.init(serial, &redone);
    }
    Ok(n)
}

/// Initializes again, in order, the registered kept graphs `serials` that are not valid.
///
/// # Safety
/// None of them runs.
unsafe fn init_all(state: &mut State, serials: Vec<u64>) -> Result<usize, GgmlError> {
    let mut n = 0;
    let guard = reg();
    for serial in serials {
        if state.valid(serial) {
            continue;
        }
        let Some(e) = guard.as_ref().and_then(|m| m.get(&serial)) else {
            state.forget(serial);
            continue;
        };
        let stale = state.stale(serial, &e.resident);
        // SAFETY: a registered kept graph is alive (its registration is dropped first) and,
        // computed on this idle backend, not running.
        let (m, redone) = unsafe {
            KeptGraph::reinit_raw(e.graph, &e.tensors, &e.resident, |b| stale.contains(&b))?
        };
        n += m;
        // SAFETY: as above.
        unsafe { super::graph_uid::set_uid(e.graph.as_ptr(), super::graph_uid::next_uid()) };
        state.init(serial, &redone);
    }
    Ok(n)
}
