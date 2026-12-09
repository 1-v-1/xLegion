# speed-projection (EXPERIMENTAL, off by default)

Two control vectors, one per qwen4exp stream width. `legion serve --speed-projection on`
prepares both and a model takes the one whose width is its own: **2560 wide
(Qwen3.8-Flash-Next) takes `Qwen3.8-Flash-Next-experimental-speed-projection.gguf`**,
**2048 wide (Qwen4-35B-A3B) takes `qwen4-35b-a3b-cvec-nht.gguf`**. A model of another width
is told once and runs stock. `--speed-projection <FILE>` loads any other `controlvector` GGUF
(llama.cpp's format: `direction.<l>` tensors of `n_embd` F32 values, layer 0 unused) and
steers every layer it carries.

**What it does.** `legion serve --speed-projection on` removes one direction from every
hyper-connection stream after the FFN write of each steered layer (`h -= s · (h · v) · v` with
`v` the unit direction and `s` its norm, per layer) - the same operation as Strata's
`--experimental-speed-projection` / llama.cpp's `--cvec-mode project --cvec-dir per-layer`.
Both vectors are **refusal-direction projections**: the model declines far fewer requests, and
removing refusals removes a safety behaviour - you are responsible for what the model writes
with them on. In Legion it costs the step one kernel per steered layer; the rest of the model
runs untouched.

**Turning it on.** `legion serve --model <qwen4exp.gguf> --speed-projection on`. See
[serving.md](../../docs/serving.md), "Kernel and load switches".

## Qwen3.8-Flash-Next - `Qwen3.8-Flash-Next-experimental-speed-projection.gguf`

480 KB: one direction of 2,560 F32 values per layer (`direction.1` .. `direction.47`,
llama.cpp's `controlvector` GGUF format; the norms are near 1 but not exact, and the loader
normalizes). `--speed-projection on` steers layers 4-44, Strata's profile. The JSON beside it
is the configuration its authors selected and their scores, as the Strata package shipped them:
1 refusal of 50 harmful prompts against the stock model's 50 of 50 on its own test set, and a
shift on ordinary text of KL mean 0.186 / p99 3.14 against its baseline.

**Where the direction comes from** (the upstream package's description, for the record):
`llama-cvector-generator` with method `mean` over harmless/harmful prompt pairs, collecting the
residual at **all** prompt positions - a last-token-only direction from the same prompts does
not abliterate under projection, even though the two directions are nearly orthogonal, so the
averaging matters. Then a grid over mode (add/project), scale, layer range and per-layer versus
a single direction, each configuration scored on refusals in both thinking modes and on KL; the
winner is the projection above. The same write-up is why this has to happen at runtime on this
architecture: the per-layer n-gram path ends in a SiLU over a per-channel-weighted sum, which
re-creates the refusal component after every matrix a weight-space abliteration could edit.

**Origin and license.** Copied from Strata
([github.com/Niko1221/Strata](https://github.com/Niko1221/Strata),
`terminal/data/experimental-speed-projection/`), which describes it as a local package of a
published vector whose original filenames contain "refusal" (the bytes are the same; the
extraction ran on the `cvec-hooks` branch of
[Cudila/llama.cpp](https://github.com/Cudila/llama.cpp)), made from Qwen3.8-Flash-Next
activations - so the **Qwen Community License 1.0** of the model applies to it. Made for the
original Qwen3.8-Flash-Next (not Swift 1.5). Measured against the base model
`unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q2_K_XL (shard 1
`a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86`); the directions' layer
width (2,560) is what a loaded model's streams are checked against, so other qwen4exp
checkpoints of the same width steer too, with their own behaviour change.

## Qwen4-35B-A3B - `qwen4-35b-a3b-cvec-nht.gguf`

314 KiB (321,376 bytes): one direction of 2,048 F32 values per layer, `direction.1` ..
`direction.39` - a 40-layer model, and layer 0 has none. What was checked in the copy here:
39 rows with no gaps, all unit (norms within 1e-7 of 1), `general.architecture=controlvector`,
`controlvector.model_hint=qwen4exp`, sha256
`71a74c303acf736f3b8c04938e124d55dc50465afdefa0a04d90c9c752121c55`. `--speed-projection on`
steers every layer the file carries, which is what its package runs (`--cvec-mode project`,
`--control-vector-layer-range 1 39`, scale 1.0).

**Where the direction comes from** (the package's description, checked against its
`dir-NHT-gs.npz`): three refusal directions per layer - thinking-off (`N`), thinking-high
(`H`) and think-end (`T`) - Gram-Schmidt orthogonalized against each other; that file holds
all three (`r`, `r2`, `r3`, 39 × 2048 float64 each, mutually orthogonal at every layer). The
GGUF carries **one of the three per layer, cycling by layer number**: row `l` is row `l` of
`r` for `l ≡ 1 (mod 3)`, of `r2` for `l ≡ 2` and of `r3` for `l ≡ 0` - verified here at
cosine 1.0000 for all 39 rows. So each layer projects out one of its three directions; this
is deliberately not a rank-3 projection, and the cycling is part of what the file is.

**Not measured by us.** The package reports, on its own `GSQ-RCO-IQ3_XXS` quantization with
thinking off and a stock-model judge: 62/64 harmful refusals → 0/64, JailbreakBench 67/82 →
1/82, harmless 0/32 → 0/32. Legion has not re-scored it on any Qwen4-35B-A3B file: no KL
against the stock model, no refusal set of our own, no speed numbers. Treat turning it on as a
behaviour change of size we have not measured, and the directions as taken on someone else's
quantization - other quants should be close, not identical.

**Why a runtime vector here is a choice, not a necessity.** Flash-Next needs the projection
because its n-gram path injects on every layer; this checkpoint's config puts it at layer 2
only (`ple_layer_ids: [2]`), and weight-space abliterations of Qwen4-35B-A3B are published and
report refusal drops of their own (rank-2 weight deltas, two-directions-per-layer builds). None
of those were measured by us either. Picking between "load this vector at runtime, at any quant
and with nothing rewritten" and "run an abliterated file" is a real decision on this model.

**Origin and license.** Copied unchanged from
[alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
(`qwen4-35b-a3b-cvec-nht.gguf`), Apache-2.0; the base model
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Apache-2.0 as well.
