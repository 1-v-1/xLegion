# NVFP4 expert residency: the scale-pool design (AC922 secondary development)

Status: implemented on `coldtier` (commit `2130b13`, `LEGION_NVFP4_CACHE=1`); the gates
(§5) run on the AC922 dev lane. Owner thread: the AC922 Strata↔Legion pack line
(runbook §372). Target: let an NVFP4 checkpoint's experts enter the VRAM expert cache,
bitwise, so the NVFP4 pack decodes at (close to) the UD pack's rate.

Note on switch names: the record below was measured while the switches were environment
variables. They are `legion serve` flags now: `LEGION_NVFP4_CACHE=1` is `--nvfp4-cache`,
`LEGION_NVFP4_STAGE=1` is `--nvfp4-stage`, `LEGION_LEND_AUDIT=1|2` is `--lend-audit 1|2`
(`LEGION_NVFP4_FUSED` belongs to the fused-GEMM line, not to this change).

Implementation notes (what the code survey added to the design):

* The tiered branch of the MoE builder (`src/model/core.rs`) builds its products without
  ever consulting `.scale` — today's rejection is what keeps that true. So the pool rides
  through `TieredLayer::scale(k)` and the scaled products call
  `Linear::mul_mat_id` (the plain path's function): its dispatch on sm_70 lands on
  `ctx.mul_mat_id` + the Q8/BF16 hint + the exact `reshape/repeat/get_rows/mul` tail,
  with the POOL as the scale tensor and the remapped ids. No kernel, no ggml change.
* Subpaths that compute without consulting a scale gate out for scaled layers: the fused
  `moe_ffn` op (`supported_as`' type list already excludes NVFP4; the guard says it out
  loud), `expert_mv`/pad/skip rows (their `fits_as` is a Q4_K-family type list too), the
  host's `cpu_share`, and the overlap `glu_down_tiered` split.
* Staging is off for a scaled cache (`ExpertResidency::scaled` gates `stages_entry`):
  prompt steps read the tiered tensors in place (cached slots from VRAM, the rest over
  the link), which is the PP-can-yield trade. The staged closures' bare `mul_mat_id`
  never runs, so no staged-id scale view is needed (phase 2 may revisit).
* A layer whose pool cannot exist (bounded host tier, `Fetch::Copy`, CPU placement, a
  missing/non-F32 scale) is dropped from the cache entirely at `new()`, with one warn
  line: its reads stay exactly today's. No partially-scaled layer can exist.
* The pool is `[n_slots + n_expert]` F32 per kind, in a small device context per layer;
  the tail rows are the checkpoint's values (static), the slot rows are rewritten from
  the table inside `upload_tables` — the same call that makes a slot nameable, so ids
  and scalars always move together.

## 1. The block

`src/engine/lm.rs:3592-3597`: `ExpertResidency`'s `find()` returns `None` for any expert
stack that has a `.scale` companion tensor ("Per-expert scales would need remapping
too"). Consequence on the converted NVFP4 pack: the boot self-report is
`expert cache layers=0 slots=0 gib=0.0` - every expert is read from the host every
window, and decode loses the whole cache line that carries the UD pack (short-window
tg 20.3 vs UD ~31.2 on the same lane, runbook §372).

The concern is real. The cache works by remapping the router's ids into a pool of
`n_slots + n_expert` rows (slots first, the host-mapped experts after;
`src/residency/experts.rs:5-15`, `Layer::table`). Weight rows follow the remap because
the pool tensor IS the staged layout. But a per-expert scale is indexed by the *same*
ids: `w4a16(name, w, scale, n)` (`src/model/core/linear.rs:371`, reached through
`mmid_per_pair`, `:1038-1052`) reads `scale[ids]`. With ids remapped to slot numbers,
`scale[slot]` is the wrong expert's scalar. Hence the blanket rejection.

## 2. Why the fix is small

Three facts collapse the problem:

1. **The scale is one fp32 per expert.** In this pack `.scale` is `F32[512]`
   (`blk.N.ffn_{gate,up,down}_exps.scale`, gate and up sharing the `s_gu` value, down
   `s_d`, the `experts.bin` blob's f32x4 tail - see `tools/strata_pack_to_legion.py`'s
   docstring). 2 KiB per kind per layer, not a per-block array.
2. **The scale tensor resolves through the same name chain as weights.** `Model::w`
   (`src/model/core.rs:2320-2336`) tries `requant -> widened -> weights ->
   host_tier`; adding a scale-pool answer for `*.scale` names routes every existing
   call site (`linear::scale_name` users in `core.rs`) to the pool with **no model
   code changes**.
3. **The fold-at-conversion alternative is dead.** Folding the scalar into the E4M3
   block scales would need it to be a power of two to stay bit-exact; a probe over
   8,192 scale values found `pow2 = 0` (sample ~6e-5 to 1e-4, gptq magnitudes). So the
   engine-side pool is the only quality-neutral route.

## 3. Design: a per-layer, per-kind scale pool

Mirror of the weight pool, one tiny tensor per `(layer, kind)`:

```
scale_pool[k] : F32[n_slots + n_expert]   (CUDA buffer, ~ (64+512)*4B per kind)
  rows [0, n_slots)           written alongside each expert's bytes at
                              staging and at every swap-in: pool[k] = tail[e]
  rows [n_slots, +n_expert)   static copy of the checkpoint's .scale rows
```

Touch points:

* `src/residency/experts.rs`
  - allocate + initialize the pools in `Layer`'s construction (tail from the model's
    `.scale`, one D2D copy at load);
  - the staged byte copies (`stage_copies` / `packed_copies`, `:451+`, and the prefill
    staging buffers) get a parallel list of 4-byte destinations: fold the scalar into
    the existing per-swap job (a `cudaMemcpyAsync` on the same stream, or one 64-wide
    gather kernel per swap batch - the count is `n_slots`, so either is free);
  - expose `Layer::scale_tensor(k)` beside `Layer::tensor(k)` (`:429-432`).
* `src/engine/lm.rs`
  - register the pools in `w()`'s chain for the `blk.*.ffn_*_exps.scale` names (the
    same hook site that hands out the weight pool);
  - delete the `.scale` rejection in `find()` (`:3592-3597`); keep rejecting other
    companions (`.input_scale` etc.) and non-nvfp4 surprises;
  - the guard that must hold: the pool is registered only for layers whose stacks
    entered the cache. A rejected or `stage_below(n_layer)` layer (MTP head) keeps the
    raw tensor, whose ids are never remapped there.
* kernels: **no changes**. NVFP4 rows stay on the same dp4a/LUT
  (`vec_dot_nvfp4_q8_1`) and mmq paths, reading `scale[ids]` - now correct by
  construction because rows are slot-aligned.

Bitwise argument: the staged bytes equal the host bytes (the converter moves whole
rows, nothing requantizes), the pool's tail rows equal the original tensor, and the
kernel does the same loads and the same fp32 epilogue multiply with the same value.
Output must be bit-identical to the host-read path; the acceptance gate is exactly
that (§372's det suite plus a slot-vs-host diff: run one window with the pool forced
empty and one with the target expert staged, hashes equal).

Budget: ~288 KiB VRAM total (3 kinds x 48 layers x ~576 rows x 4B) - nothing. Host
footprint unchanged. No new pinned memory (the tail copy lands in the device pool).

## 4. Boundaries to respect

* **Slot cuts**: when the KV pools' mapped tail takes slots (`experts.rs:2762`,
  `--kv-vmm-keep`), the weight pool and the scale pool must shrink in lockstep - keep
  `n_slots` a single source, which the design already does by deriving rows from it.
* **Dual-lane memory policy (runbook §372 incidents)**: the NVFP4 dev lane hung the
  box twice while a production lane coexisted. Residency does not change the host
  footprint; until the cause is nailed, NVFP4 windows stay single-lane (production
  stopped) or after the fix ships, re-evaluate - the fix's whole point is that decode
  stops streaming 73 GiB of expert bytes from the host.
* **123K+0-cache deep prefills**: forbidden pre-fix; post-fix they exercise the
  prefill staging path (the `stage_copies` hook), not just swaps - keep the conservative
  65K arm first.
* **Profile**: the NVFP4 boots reported `profile=None`. The static expert prior is
  quantization-agnostic (keyed by layer/expert ids), so point the lane at the learned
  profile or regenerate it; without it the hit-rate measurement under-reads.
* **`--tp-moe-ep` / fused paths**: `ep_mv`/`fuses` require `!scaled` already
  (`core.rs:5021-5036`), the `ep_pairs` remap path is out of scope for 2-GPU geometry.
  Do not widen that surface in this change.

## 5. Plan and gates

1. Implementation (est. 300-400 lines with tests): pools + registration + rejection
   lift + swap hook; a unit test asserting pool rows equal `table`-indexed `.scale`
   values after simulated swaps.
2. Single-lane 2-GPU window: bitwise A/B (pool vs host-read) + det/acc/IMG gates +
   `nvtg` short1/short2/deep65 arms against the §372 NVFP4 numbers.
3. If tg lands in the UD band (~28-31): 4-GPU production candidate through the usual
   paired protocol; update runbook §373 and the front-page perf table.
4. Only after that, re-price the 123K/262K arms and the aggregation picture.

## 6. Rejected alternatives (record)

* Converter-side scalar fold into E4M3 block scales: kills bit-exactness (pow2=0).
* Kernel-side dual ids (slot ids for weights, raw ids for scales): touches every NVFP4
  mmid kernel and the grouped W4A4 path; larger diff, same outcome.
* Leaving scales on host-mapped memory indexed by slot: numerically wrong, the bug
  the rejection exists to prevent.
* Folding the scalar at load into the E4M3 block scale bytes of the staged VRAM copy:
  exact only for pow2 scalars; also makes the staged bytes differ from the arena's,
  breaking the "staged == host bytes" invariant the swap validator leans on.

## Validation record (AC922, 2026-11-26)

Two GPUs, `LEGION_NVFP4_CACHE=1` vs `0` on one binary, boots apart: the six
det hashes are identical (`e523274d…5309bdcf…`), equal to the pre-patch
NVFP4 baseline — the pool is bit-exact by construction and in measurement.

## Phase 2: prefill staging over a scaled cache (AC922, 2026-12-04)

Section 3's conservative boundary ("the prefill staging path stays off for a
scaled cache") is now crossed, behind `LEGION_NVFP4_STAGE=1` (default off).
`Layer::pack` sizes a scaled layer's staging as its tiered id space (`nvfp4_stage`
in `experts.rs`): every expert lands at row `n_slots + e` of the staged buffers,
so `remap`'s ids read weights and scale-pool rows together and no second pool
view is needed. `stage_copies`'s direct branch does the byte copies unchanged.

Measured on the production 4-card shape (A1: `--long-pipeline-micro 1024
--prefill-slots 2`, cards 0,1,3,4), one binary (`bin-nvstage`, `1b3fed7`):

| arm | config | 32K tok | 65K tok | 131K tok | deep digest |
| --- | --- | --- | --- | --- | --- |
| T0 | `STAGE=0` | 152.4 s / 213 tok/s | 308.1 / 212 | — | `001ff4d2…` |
| T3 | `STAGE=1 --prefill-keep-cache 0 --prefill-staging-reuse false`, ≥45 s between prompts | 49.6 / 656 | 100.1 / 651 | 200.0 / 655 (S1b3) | `8b75b0bb…` |

T3 stages 3.1x of T0's prefill at every depth from 32K to 131K, linear
(1.516 ms/tok, no deep-window cliff), zero allocation errors. The six short det
hashes equal the Nov 26 anchor in every arm (short steps never lend).

**Staged is deterministic but not bit-identical to streamed.** The `nvdet2`
cold hashes repeat across boots and across reuse settings (`8b75b0bb…` in both
S1b and T3) yet differ from streamed (`001ff4d2…`) from the second deep prompt
on. Cause: `mul_mat_id` over the staged buffer is a different-shaped batch than
over the tiered tensor, and the dp4a kernel's per-row tiling changes the fp32
accumulation order — the same class as QPN2's K-split (weights identical, sums
reordered). Adoption therefore runs the full quality chain (quant_quality +
divprobe + NIAH + acc drift), not the bitwise gate; the 512-token det suite
passes because its windows never stage.

**A second lend while the refill is in flight races** (both observed live,
same binary): with `--prefill-staging-reuse` at its default `true`, the lend
~3 s after a restore's refill took stale slot mappings and the copies failed
`cudaMemcpy: invalid argument` (606 MiB staging allocation, 80 MiB source);
with reuse `false`, the same race made `cuMemCreate(staging)` report out of
memory (the refill had re-mapped the slots the fresh buffers needed), and the
arm degraded to unstaged streaming with a WARN. Requests spaced past the
refill (~9 s per boot measured) hit neither. Fixing the race — serializing a
lend against an in-flight refill, or gating the next admit until the settle —
is the remaining prerequisite before `LEGION_NVFP4_STAGE=1` can face production
traffic; tonight's config verdict is reuse `false` (fails soft) over reuse
`true` (crashes) if the race is hit before the code fix lands.

Scale with the honest ceiling: 656 tok/s is still ~4.4x under the unpacked-UD
reference (2874 tok/s on the same shape) — staging moves the expert bytes into
VRAM but keeps paying sm70's NVFP4 dequantization tax, which no residency work
removes. For multi-agent cold storms at 4x full window UD remains the lane;
`STAGE=1` closes NVFP4's prefill from "unusable" (13.8x) to "3-4x", pending the
race fix and the quality chain.
Throughput with the pool: 2K single 32.1 tok/s (20.3 without), 2K×2 mean
27.1 (14.6), 65K 25.6 with pp 203 (14.3/145).

Four GPUs at production shape (cache 6.5 GiB/card, KV_VRAM 274432,
max-batch 4096): 262144-token windows, four concurrent, eight streams —
wall 62.7 s, aggregate 16.3 rows/s, per-row decode median 11.5, zero
errors. The default shape (cache fill, batch 8192, KV 262144) collapses
at C4 deep: cudaMalloc failures until the cache is capped, then a
revive storm until the KV pool clears 4×262144 with slack. Per-row decode
falls at three rows (24 → 20.6 → 11.6 → 11.5 for C1..C4): the Volta
multi-row QSA cost, unchanged by the pool. Vision gate and the 6/6
accuracy battery pass on the same boot.

## Phase 3: the matmul itself - why staging stops at 3.1x, and the gate that hid it

The 2-card dual arm (same fixture, `eval/prefillsteps.py 32768 65536`, cards 2,5,
2026-12-04, one machine, production quiet):

| arm | boot | 32K | 65K |
| --- | --- | --- | --- |
| R1 | NVFP4, `bin-nvstage`, `CACHE=1 STAGE=1` | 72.98 s / 446 tok/s | 148.23 s / 440 |
| U2 | UD Q4_K_XL, `bin-hgate`, same shape | 35.53 s / 916 tok/s | 71.60 s / 910 |

The packs carry the same bytes per weight (ggml NVFP4 is 36 B per 64 elements =
4.5 bpw = Q4_K's number), and U2's steps run at `prefill_link_gb_s` 70 with the
roofline row at 8.3 % while R1 sits at 30 and 3.6 % - the NVFP4 lane is not link
or VRAM bound, its matmul chain is simply ~2x slower per byte than the Q4_K one.
Where the rate goes, read out of the pinned ggml (submodule at `a05c992`):

* Legion's own tensor-core family (`src/cuda/nvfp4_mm`) needs BF16 mma: `supports()`
  is false below sm_80 (`device_supported()` = the `bf16_mma()` probe), so V100
  never enters it - the sm90 branches inside (`cp.async.bulk.prefetch`) are
  decoration; the gate is one line up.
* The fallback is ggml's `mul_mat_id`, and `ggml_cuda_should_use_mmq` (mmq.cu,
  the NVIDIA branch) keeps MMQ only while `ne11 < MMQ_DP4A_MAX_BATCH_SIZE` (64).
  Above 64 tokens it defers to cuBLAS - which has no kernel for a packed FP4
  src0, so the graph dequantizes every routed expert to f16/f32 per call. That
  dequant is the 3.1x ceiling: the bytes stream through the SMs twice before a
  single product lands, and Volta pays it at 2,048-token steps all prefill long.
* ggml already ships the other route: `mmq-load-tiles.cuh` builds NVFP4 tiles
  for pre-Turing (`mmq_get_dp4a_tile_x_sizes`, E2M1 x UE4M3 into exact int8
  containers per sub-block scale) and `mmq-vec-dot.cuh`'s
  `..._q8_0_16_q8_1_dp4a` consumes them - the same dp4a chain that carries the
  UD lane's Q4_K at 916 tok/s. Only the batch-size rule keeps Volta off it.

Phase-3 step 1 is therefore a gate, not a kernel: ggml commit `5667a7f` on the
submodule's `ac922-nvfp4-mmq-volta` branch (in `/data/work/legion-src-tier`)
returns `true` for `GGML_TYPE_NVFP4`/`GGML_TYPE_MXFP4` in that NVIDIA branch -
reachable only below Turing, exact containers, no precision given up. Built as
`bin-nvr2`; the R2 arm (R1's config, this binary, same fixture) prices it: the
anchor is U2's 916 (equal bytes, equal machine). A pass means R2 lands within
~15 % of it at both depths with a stable cold digest of its own; the quality
chain runs as for T3 either way (a different tile chain reorders sums - the
staged gate's hashes will move once and must then repeat).

If the dp4a gate does not close the gap, the remaining forms are the sm90
family's Volta variant (fp16 `mma.sync m16n8k8`, the `mmf.cu` tiles as the
Volta template - `cp.async`/`ldmatrix`/`m16n8k16` all compile out below 800, so
it is a new kernel family, not a flag) and, for the last few percent, the
fragment-order pack reorder the QPN2 record already priced.

### R2 result: the gate fired on a mismatched config table (v1), fixed in v2

`bin-nvr2` (ggml `5667a7f`) did not boot to a measurement: the very first
1,024-token warm-up step died with `hc_combine error 700` (illegal memory
access). The cause is not the dp4a chain itself - it is that ggml picks its
tile geometry from a per-architecture config table, and the FP4 kernel body
on Volta was handed the wrong table:

* `mmq.cuh` host dispatch: `highest_compiled_arch >= VOLTA` returns the
  **ampere** table; the ampere NVFP4 entry is `CASE(256, 1, 128, ...)` - an
  mma-layout tile (ldmatrix row structure, smem sizing for sm80).
* device dispatch: `#elif __CUDA_ARCH__ >= VOLTA` returns the same ampere
  table at compile time for the sm_70 image.
* the kernel body, though: below `BLACKWELL_MMA_AVAILABLE` the FP4 types
  always instantiate the dp4a trio (`load_tiles_nvfp4` +
  `vec_dot_q8_0_16_q8_1_dp4a` + `write_back_dp4a`), which writes rows at the
  `MMQ_DP4A_TXS_Q8_0_16` pitch derived from `config.I` - ampere says 128,
  the body lays out smem for pascal's 64-int tile. The loader overruns the
  allocation, and the fault surfaces at the next graph node.

Upstream ships the matching table: `mmq-config-pascal-dp4a.cuh` carries full
`CASE(GGML_TYPE_NVFP4, 256, 2, 64, ...)` and `MXFP4` rows - the same geometry
that has run the UD lane's dp4a chain on this machine for months. So v2 is a
routing patch, not a kernel:

* host: FP4 types with `highest_compiled_arch >= DP4A && !turing_mma_available`
  return `get_config_pascal_dp4a` before the Volta->ampere line;
* device: inside the `__CUDA_ARCH__ >= VOLTA` branch, `#if !defined(TURING_MMA_AVAILABLE)`
  routes FP4 to the pascal-dp4a table (Turing+ keeps ampere, untouched).

ggml commit `d4dec6c` (branch `ac922-nvfp4-mmq-volta`), parent-tree commit
`104f169`, built as `bin-nvr3` (CUDA_ARCHITECTURES=70 only, so
`TURING_MMA_AVAILABLE` is never defined in the image - the device guard is
the compile-time path, belt and braces). The R2-vs-R1 anchor (916/910 UD,
446/440 R1) and the quality-chain rules are unchanged; the cold digest will
move again versus `8b75b0bb...` because the dp4a chain sums in a different
order than cuBLAS-after-dequant - it must then repeat across boots.

R3 (the v2 arm) also carries `feb6d2d` (the lend-during-refill deferral), so
its boot is a two-change boot: the prefill table is priced first (R3 vs R1),
and the race fix is then exercised with the RC1 replay on the same binary.

### Phase-3 verdict: the blanket Volta MMQ gate is dead; the lane itself needs a reset

Arms run on the v2 tree (ggml `d4dec6c` routing kept):

| arm | binary / mode | 32K / 65K prefill | outcome |
| --- | --- | --- | --- |
| R1  | bin-nvstage (`66c6295`), STAGE=1 | 446 / 440 | pass (09:18 boot) |
| R2  | bin-nvr2 = gate v1, STAGE=1 | - | died in boot warm-up, error 700 (ampere tiles vs dp4a body) |
| R3  | bin-nvr3 = v1+v2 routing, STAGE=1 | warm-up pass | died at the first post-lend step; `mul_mat_q<40,64>` reads unmapped VA |
| R3b | bin-nvr3, `CUDA_LAUNCH_BLOCKING=1` | - | fault pinned to the MUL_MAT_ID node, post-lend |
| R3c | bin-nvr3 under compute-sanitizer | - | three reports, same PC, 36 B (one NVFP4 block) strides below the staging range - VMM ranges are invisible to memcheck, so the reports bound the read, not the blame |
| R3d | bin-nvr3, STAGE=0 | 248 / 246 | full fixture pass, but **-44 %** vs R1: forced device-MMQ on streamed tiers loses to the dequant chain |
| R4  | bin-nvr4 = gate reverted, STAGE=1 | crash | first post-lend step, same site as R3 |
| R1b | bin-nvstage again, STAGE=1 | crash | **identical binary and flags that passed at 09:18** |
| R1c | bin-nvstage + pre-war profile `ab.bin`, STAGE=1 | crash | same |

The R1b/R1c pair is the finding: the crash is not a code regression from any of
the three commits (`5667a7f`, `d4dec6c`, `feb6d2d`). The same binary passes at
09:18 and dies at 11:20 on identical inputs (same pack mtimes/sha, same
`dev2.sh` since 09:17:46, same memory plan `expert_cache_mib=4511`). What
changed in between is the lane itself: R2's rogue ampere-geometry kernel did
real OOB writes on GPU2, and the kernel log shows the first of eight
`Xid 31 (MMU Fault)` entries on `0004:06:00` (GPU2) at 10:05:43 - exactly R2's
death. From that storm on, every STAGE=1 boot (any binary) faults at the first
step that reads the staged VMM range; STAGE=0 boots (which never map it) still
run. ECC/retired-pages are clean: the suspicion is driver-side VA/ATS state,
the same class this box needed `--gpu-reset` for during the 5-card leak.

Consequences, in order:

1. The `should_use_mmq` blanket is reverted (`670576c`): streamed loses 44 %
   with it and staged never survives to measure. Any future FP4-MMQ-for-big-
   batches ticket must first solve the post-lend staged view, not the table.
2. `d4dec6c` stays: it is a pure correctness fix - on pre-Turing NVIDIA any
   FP4 MMQ the standard rules do select (9-63-token steps) was handed the
   ampere tiles against a dp4a body. Dormant today, wrong-proof tomorrow.
3. The lane needs a group reset (GPU2 with 0+1, GPU5 with 3+4 - i.e. a
   production pause; or a reboot). After that: replay R1b (expect the 446/440
   back), then R4 (expect parity plus the race fix), only then resume any
   matmul-chain experiment.
4. The 916 gap is now owned by one mechanism: the fused expert op
   (`moe_ffn::supported_as` type list excludes NVFP4; the tiered builder gates
   it out for scaled stacks with `!t.scaled()`). UD's big-step chain runs
   there; NVFP4's can't. Phase-4 = a `T_NVFP4` piece in `moe_gemm.cu` plus
   scale-pool plumbing in the op's args - the real second-development ticket,
   with the op's own quality caveat (F16 vs Q8_1 activations) to pass.

## Phase 2 replay on the current tree (AC922, 2026-12-05): the lane is healthy, and staging is a delivery fix

Phase 3 ended with the lane suspected poisoned: R1 gave 446/440 tok/s at 09:18 and the same binary
was dead at 11:20, after R2's rogue ampere-geometry kernel wrote out of bounds on GPU2 (eight
`Xid 31` on `0004:06:00`). The box has not rebooted since (`uptime -s` 2026-11-27 18:06), so
replaying `STAGE=1` doubles as the test of that suspicion.

Arms on the dev lane (cards 2,5, cross-node, `bin-shapestat` = `7b663f7b`, which contains the
`feb6d2d1` refill deferral), one fixture (`eval/prefillsteps.py 32768`, one rep, passes 45 s
apart), production left up on 0,1,3,4 so all four arms carry the same interference. Harness
`r5j.sh`, per-arm logs `r5j/`. `prompt_tokens` was 32471-32512 in every arm.

| arm | config | 32K cold prefill | tok/s | MB/tok | expert bytes from host |
| --- | --- | --- | --- | --- | --- |
| nvf_c0 | no pool | 119.8 / 122.4 s | 268 | 146.7 | (no cache line: `layers=1`) |
| nvf_s0 | `CACHE=1` | 110.9 / 110.6 s | 293 | 143.4 | 116.8 (82.0 %) |
| nvf_s1 | `CACHE=1 STAGE=1 --prefill-keep-cache 0 --prefill-staging-reuse false` | 85.2 / 83.9 s | 384 | 80.8 | 12.1 (15.2 %) |
| ud | UD Q4_K_XL, same shape | 45.8 / 45.8 s | 710 | 90.5 | 13.9 (15.6 %) |

The three NVFP4 arms all logged `expert cache layers=49`; the no-pool arm logged `layers=1`, which
is how rev1 of the harness was caught measuring the uncached path while believed to be running the
pool (the NVFP4 levers are environment, not argv - `experts.rs:66`).

**1. The lane is healthy.** `STAGE=1` booted and completed both passes, the engine answered
`/health` after every pass, and the `Xid` count never moved from 13. No group reset is needed to
run staging; the residual of the 12-04 storm does not reproduce on this shape.

**2. Staging is a delivery fix and it delivers.** On the staged arm the prompt steps report
`pre_exp_host_gb=0`, and the byte account goes from 116.8 MB/token pulled over C2C to 12.1 - the
number UD pays is 13.9. At 32K that is +31 % over the pooled streamed arm and +43 % over no pool.
The 3.1x of the Phase-2 table does not reproduce on two cards: the streamed baseline moved under
later work (152 s then, 110.9 s now) far more than the staged floor (49.6 s then, 84.5 s now).
Card count is the confound, and the 4-card paired A/B remains the number adoption needs.

**3. What is left is the matmul, not the bytes.** *(superseded by R5n below: the 1.85x this
bullet reasoned from was the unfused NVFP4 arm measured against a UD line that already runs the
fused expert op - a wiring gap, not Volta missing tensor cores)* Staged, NVFP4 moves *fewer* bytes per prompt
token than UD (80.8 vs 90.5) and still takes 1.85x the wall time. That is Phase 3's "~2x slower
per byte" surviving the removal of the delivery problem, and it re-prices the queue honestly:

- The reverted Volta FP4-MMQ gate (`670576c`) was priced on the streamed tiers, where it cost
  -44 %, and its own recorded blocker was "solve the post-lend staged view, not the table".
  `STAGE=1` is that post-lend staged view, so the gate should be replayed there before the ticket
  is called dead; `d4dec6c` (pascal-dp4a config routing) is still in the tree for exactly this.
- The fragment-order repack (`docs/ac922-nvfp4-fragment-order.md`) is demoted from main knife to
  residual: it fixes the addressing pattern of the streamed read, and staging removes that read.
  It stays worth having for the remaining 12 MB/token, for decode misses, and as the layout a
  phase-4 kernel would choose - `tools/nvfp4_layout_probe.rs` proves both repacks bit-exact
  (plane 1.78x, fragment 3.56x sectors per warp step, density unchanged at 0.5625 B/value).
- Decode is untested by these arms; `r5k.sh` runs the `tgbase.py` ladder on `CACHE=1` and on the
  staged arm, and fires the refill race (three concurrent cold 32K streams plus a revive of each
  own prefix, 2 s apart) against reuse `false` and the default `true`.

## R5k: decode and the refill race on the staged arm (AC922, 2026-12-05)

The Phase-2 record left exactly one named prerequisite in front of production traffic: a second
lend while a restore's refill is in flight raced - hard with `--prefill-staging-reuse` at its
default `true` (`cudaMemcpy: invalid argument` on stale slot mappings), soft with `false`
(`cuMemCreate` out of memory, the arm degrading to streamed reads). `r5k2.sh` fires that shape
against the current tree: three concurrent cold 32K streams, then a follow-up on each stream's own
prefix, 2 s apart, on cards 2 and 5, `bin-shapestat` (= `7b663f7b`, which carries the `feb6d2d1`
refill deferral), production left up on 0,1,3,4. `r5race.py`'s tuple is
`(status, wall s, prompt_tokens, prompt tok/s)`.

| arm | config | cold race wall | cold tok/s (3 streams) | revive walls | err lines / Xid |
| --- | --- | --- | --- | --- | --- |
| nvf_s0 | `CACHE=1` | 321.9 s | 183.8 / 123.7 / 123.4 | 1.3 / 23.1 / 25.8 | 2 / 13 → 13 |
| nvf_s1f | `+ STAGE=1`, reuse `false` | 169.0 s | 373.4 / 199.2 / 231.8 | 49.5 / 2.3 / 1.6 | 0 / 13 → 13 |
| nvf_s1t | `+ STAGE=1`, reuse `true` (default) | 168.3 s | 232.4 / 199.9 / 375.7 | 1.7 / 2.3 / 49.0 | 0 / 13 → 13 |

**1. The race prerequisite is closed, on the default.** Six requests per arm, three arms, no
`invalid argument`, no `cuMemCreate` failure, no `panicked` line, `/health` 200 after every race,
and the `Xid` count never moved from the 13 left by the 12-04 storm. The recorded preference for
reuse `false` ("fails soft where `true` crashes") is retired: what closed it is the refill
deferral, which is already merged, and both reuse settings now behave the same. What stands between
`STAGE=1` and production is the quality chain, not a crash.

**2. Staging halves a cold deep storm.** Three cold 32K streams arriving 2 s apart: race wall
321.9 s → 168.3 s, best stream 183.8 → 375 tok/s. Revives split the same way in every arm - two or
three land warm (1.3-2.3 s, 24-28 K tok/s, the prefix intact) and the one that arrives last behind
the storm pays a slow pass (25.8 s unstaged, 49 s staged). That ordering artifact is worth its own
measurement; it is not a race symptom, since no error line accompanies it.

**3. Staging is not a decode fix, and the rider split survives it.** The `tgbase.py` ladder on the
same arms, 4 x 11.5K concurrent, per-stream decode tok/s:

| arm | per-stream tg (4 rows) | rows/s |
| --- | --- | --- |
| nvf_s0 | 1.7 / 1.7 / 17.1 / 17.4 | 3.48 |
| nvf_s1f | 1.6 / 2.4 / 4.4 / 14.1 | 4.71 |
| nvf_s1t | 1.6 / 2.4 / 4.1 / 14.5 | 4.68 |

No arm ever decodes four rows at one rate: unstaged, two rows run at the fast floor and two starve;
staged, the spread flattens and the aggregate column rises by a third, but two rows stay near 1.6.
That is the `lend` → `can` shape named in the Phase-3 record, and staging neither causes nor cures
it - it lends slots by design. Read the split, not the levels: production traffic was up on the
other four cards throughout, so the absolute seconds carry whatever the shared host was doing
(the no-staging arm alone hit three `ggml_gallocr` 434 MiB reserve fallbacks on device 1, the
staged arms none, which is itself a plan difference). A clean-box paired run is what the ladder
needs before any of its levels are quoted; the race verdicts above are the parts of r5k2 that
stand on their own.

## R5n: the fused arm is the missing 2x - NVFP4's gap was a wiring gap, not sm_70 (AC922, 2026-12-05)

Three arms, one machine state, dev lane (cards 2,5), production left up so all three carry the same
interference (3 and 4 production requests in the 5 min before the two fused arms, 11 before the
control): the same staged shape (`CACHE=1 STAGE=1 --prefill-keep-cache 0 --prefill-staging-reuse
true`), differing only in who computes the expert products.

| arm | binary | expert products | 32K cold prefill tok/s (3 passes) | 4x11.5K prefill tok/s | 4x11.5K agg tok/s | per-stream tg |
| --- | --- | --- | --- | --- | --- | --- |
| f_off | `bin-shapestat` | `mul_mat_id` (what a scaled stack gets today) | 390 / 388 / **386** | 183 / 199 / 219 / 339 | 4.78 | 1.7 / 2.4 / 4.5 / 15.4 |
| f_old | `bin-shapestat` | fused, per-code E2M1 bit assembly | 768 / 770 / **808** | 415 / 439 / 552 / 807 | 9.20 | 3.0 / 4.2 / 6.5 / 14.7 |
| f_new | `bin-fold` | fused, the QPN2 fold | 782 / 810 / **784** | 399 / 418 / 431 / 764 | 9.06 | 3.0 / 4.1 / 6.5 / 14.4 |

`agg` is the fixture's generated tokens over its wall (`r5ktg.py`), `pp` the engine's own
`prompt_per_second`; `tgbase.py`'s column of the same name is seconds, which is why two harnesses
appear to disagree about what `pp` means.

**1. The gap was the arm, not the silicon.** `MoeKernel::Auto` gives UD the fused expert op on every
CUDA step at or over `MOE_FUSED_MIN_TOKENS` (`src/model/core.rs:2065`), while a scaled (NVFP4) stack
was turned away by `moe_ffn::supported` until the fused scale pool existed - so every NVFP4 number
in this file up to now compared *unbatched* NVFP4 against *batched* UD. With `LEGION_NVFP4_FUSED=1`
the same staged boot nearly doubles: 32K cold prefill 386 to 770 tok/s (+98 %), four concurrent 11.5K
rows 4.78 to 9.20 aggregate tok/s (+90 %). At 32K that is **above** the UD reference of 710 tok/s
(r5j, same lane, same fixture), so the Phase-2-replay conclusion - "staged NVFP4 moves fewer bytes
than UD and still takes 1.85x, therefore per-byte SM work" - is withdrawn: it measured a path that
was never wired up. NVFP4's AC922 deficit is gone at prefill; what is left of the format decision
is capacity (RAM -11 %, resident slots +13 %) and the quality chain.

**2. Riders get less starved; the window still does not rotate.** tg goes 1.7 / 2.4 / 4.5 to
3.0 / 4.2 / 6.5 while the fast lane holds at 14.4-14.7. Sum of per-stream tg 24.0 to 28.4. That is
what batching the expert products buys a concurrent decode step - more work per step for every row -
and it is not the rotating window: the 5x spread between the fastest and slowest row survives, so
`lend` and `micro_for` remain the decode ticket.

**3. The fold is worth +1.8 %, which is nothing next to the arm.** f_new vs f_old is the folded
E2M1 expansion against the per-code assembly, inside the same op and with bitwise-identical numbers
(`tools/nvfp4_e2m1_fold_exact.rs`): 784 vs 770 tok/s at 32K, 9.06 vs 9.20 aggregate - inside boot
drift, direction slightly positive. The dequant ALU was therefore not the binding constraint, which
also re-ranks the queue: the fragment-order repack loses its remaining rationale for prefill (its
job was the read and the address math of bytes the fused arm now reads once per window), and the
Volta FP4-MMQ gate drops behind the scheduler work. Keep the fold - it is free and bit-neutral -
but spend the next effort on the window, not on the bytes.

**4. Not yet adopted.** FUSED=1 changes the arithmetic path (same bytes and products, accumulation
shaped by the op rather than by `mul_mat_id`), so it is a non-bitwise change and owes the chain: det
x2 with the sha compared across arms, the accuracy battery, the 123K needle, and the accuracy-drift
sentinel. And this is a two-card paired result: adoption wants the 4-card production shape measured
with the same A/B, which needs a production window.

## R5o: the quality chain for the fused arm - nothing a caller can see changes (AC922, 2026-12-05)

`eval/r5o.sh`: the same staged shape twice, `eval/qualLegion.py` det (6 fixed prompts x 2, with the
sha compared **across arms** - within a boot determinism is trivial and proves nothing about a flag),
the accuracy battery, and the deep-window needle (`units 5001`, about 100K tokens).

| arm | config | det | accuracy | needle | needle span | shas |
| --- | --- | --- | --- | --- | --- | --- |
| q_off | staged, `mul_mat_id` | true | 6/6 | ok | 276.2 s | baseline `e523274d… 5309bdcf…` |
| q_new | staged, fused + fold | true | 6/6 | ok | 118.7 s | **all six identical** |

**1. Equal where the chain looks.** The fused line printed once on q_new (`layer=0`) and not at all on
q_off, so the two arms really were different paths, and the six prompts answered with the same
hashes. E2M1xUE4M3 is exact in F16 (the comment at `moe_gemm.cu:412` says why) and the fold is proven
separately bit-neutral, so this is the op's accumulation reproducing `mul_mat_id`'s at these shapes.
The honest scope: same numbers everywhere the gate measures, which is the standard this repo adopts
on - not a proof for shapes it does not probe.

**2. The user-visible deep round trip more than halves**: one ~100K-token needle question,
276.2 s to 118.7 s. That is r5n's prefill doubling seen from the caller's side, on a request that is
almost all prefill.

**3. No new hazards**: zero error lines, `/health` 200, `Xid` 13 to 13, in both arms.

**Adoption state.** `LEGION_NVFP4_CACHE=1 LEGION_NVFP4_STAGE=1 LEGION_NVFP4_FUSED=1` with
`--prefill-keep-cache 0 --prefill-staging-reuse true`, on the NVFP4 checkpoint, is a candidate for a
4-card paired A/B at the production shape - which needs a production window - and the checkpoint
change UD -> NVFP4 still owes its own full chain run on the boot that would serve traffic. Two watch
items to carry into that run: the ordering artifact from r5k2 (the revive that arrives last behind a
cold storm paid ~49 s staged against 25.8 s unstaged), and the revive/refill path under staging's
lends, which r5k proved safe for three concurrent streams but which production traffic will hit in
different orders.

## R5p: UD's decode ladder on the same lane - the gap is at short rows, not deep ones (AC922, 2026-12-05)

`eval/r5p.sh`: cards 2,5, `bin-shapestat`, the UD checkpoint, no `LEGION_NVFP4_*` in the process
environ (checked through `/proc/<pid>/environ`), the same expert-profile copy the r5n arms used, two
lean ladder passes in one boot. This exists because r5n priced NVFP4's decode columns against each
other and against nothing: a format switch that wins prefill has to lose nothing else.

| fixture (lean ladder, 150 generated tokens) | UD pass 2 | `f_off` NVFP4 staged | `f_new` NVFP4 fused+fold |
| --- | --- | --- | --- |
| `s2k_x1` pp tok/s (2.9K prompt, one row) | **513.2** (pass 1: 581.5) | 315.5 | 318.0 |
| `s2k_x1` tg tok/s | **28.7** (pass 1: 27.7) | 22.8 | 22.6 |
| `s8k_x4` pp tok/s (11.5K prompt, four rows) | 304.9 / 341.3 / 403.0 / 565.7 | 183.1 / 198.7 / 218.6 / 338.6 | 398.8 / 417.6 / 431.0 / 763.6 |
| `s8k_x4` tg tok/s | 2.4 / 3.5 / 6.1 / **15.0** | 1.7 / 2.4 / 4.5 / 15.4 | 3.0 / 4.1 / 6.5 / 14.4 |
| `s8k_x4` aggregate rows/s | 7.17 (pass 1: 8.68) | 4.78 | **9.06** |

**1. The concurrent short-window point is at least parity.** 9.06 against UD's 7.17 reads as better,
but UD's own two passes in one boot differ by 21 % (8.68 then 7.17), which is larger than the gap
between the formats. Read it as parity-or-slightly-better and stop there: the claim that survives is
"the fused arm does not lose the C4 point", not "+26 %".

**2. Where UD is clearly ahead is the isolated short row.** tg 27.7 and 28.7 in two UD passes against
22.8, 22.8, 22.6 in the three NVFP4 arms - 21 % - and prefill 513-581 against 315-318 - 38 %. Both
NVFP4 arms agree with each other to 0.2 tg, and the fold moves nothing there (22.8 unfused vs 22.6
fused+fold), so this is neither the fused op nor the E2M1 expansion ALU. It is the format.

**3. A shape model that fits every number so far.** NVFP4 trades SM work for bytes: fewer bytes per
weight, one more plane per tile to carry the scales, and a dequant that the fold made cheap but never
free. A deep window is bound by host-to-device delivery, so the byte side pays (32K cold prefill
770-784 against UD 710; the ~100K needle round trip 276.2 s to 118.7 s). A short isolated row is not
bandwidth-bound, so only the tax shows. The consequence for the decision, not just the docs: NVFP4 is
a deep-window format on this box, and the production load is deep (the current boot served 55/55
requests above 60K tokens at decode median 34.0 tok/s).

**4. What is still owed before a switch.** (a) the crossover point itself - r5q runs the full ladder,
which adds `m33k_x2`, twice per arm in two boots each, so the 21 % short-row tax can be placed on a
token axis instead of asserted at 2.9K; (b) the 4-card production-shape A/B, which is the shape that
gets adopted and needs a production window; (c) the UD -> NVFP4 checkpoint change still owes its own
full chain on the boot that would serve traffic.

## R5q: the crossover, on a token axis - prefill everywhere, decode only at short rows (AC922, 2026-12-05)

`eval/r5q.sh`: cards 2,5, one binary (`bin-fold`, sha `91ea856e…`) for all three arms, `cross` ladder
(five single-row bands: 2.9K / 11.5K / 28K / 46K / 90K prompts), two boots per arm, two passes per
boot, the protocol's drop-boot1-pass1 then median of the remaining three. Three arms because r5p
priced the formats against each other with different argv and that confound had to be paid off:

- `ud` - UD checkpoint **with** the staged argv (`--prefill-keep-cache 0 --prefill-staging-reuse true`
  `--prefill-chunk 4096`), so it is the matched control for
- `nvf` - NVFP4 with `LEGION_NVFP4_CACHE/STAGE/FUSED=1` and the same staged argv, and
- `udn` - UD with the plain production argv, which prices the staging argv itself.

Medians of three (`pp` prefill tok/s, `tg` decode tok/s, `agg` whole-request rows/s - one row, so it
is 1/wall and mixes both columns):

| band | `ud` | `udn` | `nvf` | nvf vs matched ud |
| --- | --- | --- | --- | --- |
| `s2k_x1` 2.9K | pp 621 tg 32.4 | pp 535 tg 27.5 | pp 656 tg 27.6 | pp **+5.8 %** tg -14.8 % |
| `c8k` 11.5K | pp 824 tg 27.2 | pp 812 tg 26.5 | pp 845 tg 24.3 | pp **+2.6 %** tg -10.7 % |
| `c20k` 28K | pp 874 tg 24.4 | pp 870 tg 24.2 | pp 986 tg 22.3 | pp **+12.8 %** tg -8.6 % |
| `c33k` 46K | pp 888 tg 24.3 | pp 863 tg 24.2 | pp 985 tg 22.0 | pp **+10.9 %** tg -9.5 % |
| `c64k` 90K | pp 698 tg 20.5 | pp 674 tg 20.1 | pp 745 tg 19.9 | pp **+6.7 %** tg -2.9 % |

**1. Pre-registered shape, and it holds: prefill is never worse.** nvf beat ud on pp in **20 of 20
paired passes**, from +2.3 % (11.5K) to +13.8 % (28K/46K). That is the number to trust - a single
sign across every pass of every boot is not something 5-10 % boot drift produces by accident.

**2. Decode is worse, and the tax is a function of row depth, not of the format's op.** nvf lost tg in
**19 of 20** paired passes (the exception, +0.8 %, sits at 11.5K where the band's own spread is 17 %).
The loss shrinks as the row deepens: -10 to -15 % at 2.9K, -9 to -12 % through 28-46K, and at 90K it
is -3.2 / -3.9 / -3.6 / -2.9 % - four paired passes agreeing on 3.5 %. r5p's -21 % at 2.9K was a
cross-boot comparison (different binary, `ud` unstaged); paired here the same band costs -10 to -15 %,
which is still the worst point on the curve, not the whole story. The tax is nearly gone where
production lives.

**3. The staging argv is free on UD, so `ud` really was the matched control.** `udn` against `ud` on
pp: -1.4, -0.4, -1.1 % at 11.5K and +1.5, -0.2, +1.7 % at 28K (one -25 % outlier at 46K pass 2, the
pass that degraded in every arm). Nothing in the ±2 % band moves a format decision.

**4. What the noise actually looks like here, since the doc keeps quoting 5-10 %.** Within a boot,
pass 2 differs from pass 1 by up to 30 % - at 90K pp every arm fell from ~920-1050 to ~680-745 on pass
2 of both boots, common-mode, so paired ratios survive it while single-arm numbers do not. Short bands
carry the largest spread (24 % at `s2k_x1` on `udn`). Two consequences for future arms on this box:
never read an unpaired short-row tg number, and expect the 90K pass-2 collapse to be there.

**5. Background traffic, recorded rather than hidden.** Production ran on cards 0,1,3,4 throughout;
requests seen in the 5 min before each boot were 13, 14, 10, 14, 4, 8. The arms are interleaved across
boots and the paired signs are this consistent, so it does not explain the effect, but the deep-band
medians are taken from a busy box.

**Decision consequence.** NVFP4 fused is a **deep-window format on this box**: strictly better prefill
at every band measured, ~3.5 % decode cost at 90K, 10-15 % at chat-length rows. Production's 55/55
requests above 60K tokens sits on the side where the format pays. What this does *not* settle is the
4-card shape - 2 cards is where the delivery-bound argument is weakest (fewer stages, less host
traffic per card) - and the checkpoint change still owes its own full quality chain on the boot that
would carry traffic. Both are the W2 window.
