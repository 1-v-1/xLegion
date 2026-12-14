# Qwen4-35B-A3B NVFP4 (RadixArk): 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

`--model` is the downloaded snapshot of `RadixArk/Qwen4-35B-A3B-NVFP4` (routed experts NVFP4, the per-layer n-gram
table FP8, the rest BF16, an MTP head with BF16 experts), read as shipped. The n-gram table is read from the file, not
copied to the GPU.

## Legion, no drafting

```sh
legion serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

### Images

The checkpoint ships its vision tower (`model.visual.*`, BF16), and the command above loads it: requests may carry
images, and `/v1/models` lists `vision`. `--no-mmproj` leaves it out. The tower runs on the GPU (2026-12-09): a
1024 × 768 image (768 image tokens, an 816-token request) encodes in 0.36 s and its first token comes 0.64 s after
the request; sent again, its rows come from a cache (TTFT 0.26 s). Smaller images encode in 0.05-0.16 s (TTFT
0.18-0.35 s). With thinking on, the reasoning and the answer come back split. Text-only requests give the same
output as with `--no-mmproj` (the same 8K-prompt reply).

## Legion, MTP

The same command plus the checkpoint's own MTP head:

```sh
  --spec mtp
```

The draft depth follows the measured step times (up to 8 drafts on a GB10). Adding `--deterministic --spec-k 3`
fixes it at 3, so the text repeats run to run; it is slower at 1 and 4 users (see below).

Opt-in: `--spec-draft-vocab-list builtin` makes the head draft over a list of 24,000 tokens (Basalt's Qwen4 MTP
draft vocabulary) instead of all 248,320, from a 4-bit copy of those rows: a draft pass takes 0.8 ms instead of 2.0 ms.
One Spark, 2026-12-14, the client of the measurements below, main vs the flag (medians of 3-6 servers): 3 chats
(mean) 67.1 -> 71.1 tok/s, structured / code / prose prompts 85.2 / 75.0 / 55.9 -> 92.2 / 80.2 / 60.0 (+6-8%);
4 users 146.0 -> 148.3, 16 users 316.4 -> 314.4 (2 servers each), prefill unchanged. A token outside the list is never drafted (acceptance drops a little on
names), and the drafts' probabilities are over the list's tokens, so the drafted text differs from main's even with
`--deterministic`; with a fixed width (`--spec-fixed --spec-k 8 --spec-p-min 0`) the text matched main's in every
reply checked. Adding `--spec-draft-vocab 32768` or `65536` (the list plus the vocabulary's first tokens) measured
the same.

## Legion, DFlash 2

The first command plus RadixArk's DFlash 2 drafter, `RadixArk/Qwen4-35B-A3B-Dflash2` (the downloaded snapshot, BF16
safetensors as shipped):

```sh
  --spec dflash \
  --spec-draft RadixArk/Qwen4-35B-A3B-Dflash2
```

## Legion, fast (opt-in, output-moving)

Any of the commands above plus 8-bit copies of the BF16 weights and the 4-bit prompt-step paths:

```sh
  --dense-fp8 --dense-fp8-prompt --head-fp8 --hc-fp8 \
  --hc-bf16 --nvfp4-a4 experts --nvfp4-expert-rows-bf16 \
  --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary
```

Not in the README rows (those keep the commands as shipped). One Spark, 2026-12-12, one server per row, the client
of the measurements below (without `--ngram-ram all`; the as-shipped rows from that client the day before are 38.5 /
38.7 / 38.3, 113.2, 273.5, 4,465 / 4,593 / 4,279 without drafting):

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K |
|--|--|--:|--:|--:|--:|--:|
| fast, no drafting | 62.9 / 62.1 / 62.1 | 147.8 | 290.4 | 6,500 | 6,633 | 5,781 |
| fast, `--spec mtp` | 79.0 / 96.0 / 85.9 | 154.6 | 336.9 | 6,417 | 6,577 | 5,713 |
| fast, `--spec dflash` | 79.6 / 104.3 / 83.7 | 151.1 | 305.6 | 6,417 | 6,651 | 5,789 |

Against the same commands as shipped: 1 user +62% without drafting, prefill +44-47% at 8K and 32K and +35-36% at
123K on all three.
`--qsa-scores-mma` on top: 6,549 / 6,710 / 5,927 (+1% / +1% / +2.5%).

Quality against the checkpoint as shipped (`bench/client.py quality`: 40 prompts of 0.3-8K tokens, 64 greedy tokens
each with the top 20 log-probabilities, KL in nats over those; 100 exact-answer tasks, 87% as shipped):

| | first token: top-1 / mean KL | decode positions: top-1 / mean KL | tasks |
|--|--|--|--:|
| `--dense-fp8 --dense-fp8-prompt --head-fp8 --hc-fp8` (#390's run) | 92.5% / 0.051 | 100% / 0.018 | 91% |
| + `--hc-bf16 --nvfp4-expert-rows-bf16` | 92.5% / 0.057 | 100% / 0.020 | 89% |
| the fast command (+ the W4A4 experts) | 90.0% / 0.094 | 100% / 0.030 | 88% |
| the fast command + `--qsa-scores-mma` | 92.5% / 0.094 | 100% / 0.030 | 88% |

The first token comes from a prompt step, the decode positions from decode steps over the prompt step's cache. The
W4A4 prompt experts (`--nvfp4-a4 experts`, the two `-stationary` flags need it) are most of the prefill gain and most
of the first token's KL: without them (the second row) prefill is 6,043 / 6,175 / 5,402.

## Legion, Basalt's pack

`--model` can also be Basalt's single-file pack of this model, `Qwen4-35B-A3B-NVFP4.basalt` from
`jesdga/Qwen4-35B-A3B-Basalt` (Basalt, github.com/jesdga95/basalt, MIT), read as stored. It is Basalt's own
quantization of Qwen's BF16 checkpoint, not RadixArk's: calibrated NVFP4 experts, the dense projections and head as
int8 rows, the hyper-connection mixers as FP8 rows, the n-gram table IQ4_NL. The pack ships no Jinja chat template
(Basalt renders Qwen4 chats with its own encoder), so pass the RadixArk checkpoint's compatibility template, the one
the safetensors command reads:

```sh
legion serve \
  --model Qwen4-35B-A3B-NVFP4.basalt \
  --chat-template-file RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

How each part is read: the NVFP4 experts in place (with their per-expert scales); the int8 dense projections and
head as `Q8_0` (the codes as stored, each row's FP32 scale rounded to F16, at most 0.06% on this pack), which decode
reads at half the bytes of the BF16 checkpoint; the FP8 mixer matrices as BF16; the rest in place. The load takes
18 s and 20.1 GiB (the safetensors checkpoint: 18 s, 22.2 GiB). The pack's MTP layer, DFlash 2 drafter and vision
tower are not read yet; `--spec dflash --spec-draft RadixArk/Qwen4-35B-A3B-Dflash2` drafts beside it.

One Spark, 2026-12-14, one server each, the same binary and client as the measurements below:

| `--model` | 3 chats | 4 users | 8K | 32K |
|--|--|--:|--:|--:|
| RadixArk safetensors | 37.8 / 38.3 / 38.6 | 113.1 | 4,413 | 4,642 |
| Basalt pack | 56.2 / 56.1 / 56.2 | 140.5 | 4,209 | 4,019 |
| Basalt pack, `--spec dflash` | 70.1 / 120.5 / 77.3 | 148.4 | 4,190 | 4,054 |

1 user is 47% faster and 4 users 24% (decode reads the 8-bit dense weights and head instead of BF16); prefill is 5%
slower at 8K and 13% at 32K (the `Q8_0` prompt-step matmuls; not profiled yet).

Against the safetensors checkpoint (23 prompts, the first token's top 20 log-probabilities, then 64 greedy tokens):
first-token top-1 agreement 83% (mean KL 0.17 nats), decode positions 96.6% (mean KL 0.03); both tokenizers give the
same prompt token counts. The two are different quantizations of the same model, so the text differs (both answer
cleanly); a chat with thinking on returns the reasoning and the answer split.

## Long context

The first command with `--ctx-size 1048576` (the model's native context). One 1M context and the 16 sequences share
the KV pool (25 GiB at 1,048,576 tokens); the load takes 17-20 s.

## vLLM

vLLM 0.34.0 does not have this checkpoint's architecture, so the vLLM rows use a nightly,
0.35.0rc1.dev329+gca91696c6 (torch 2.14.0, flashinfer-python 0.7.6.post1), with CUDA 13.0:

```sh
CUTE_DSL_ARCH=sm_121a FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 --port 8090 --trust-remote-code \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.7 --no-enable-prefix-caching \
  --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0 --skip-mm-profiling \
  --reasoning-parser qwen4
```

MTP: add `--speculative-config.method mtp --speculative-config.num_speculative_tokens 2`. Long context:
`--max-model-len 1048576`. `--gpu-memory-utilization 0.85` left only 15 GiB of the GB10's memory to the host, so the
runs use 0.7. vLLM rejects a Jinja `--chat-template` for this model (every request answered 400), so none is given.

## The measurements

The client is smaller than the deterministic client of the other models' rows, and both engines got the same
requests: temperature 0, thinking off (`chat_template_kwargs {"enable_thinking": false}`), OpenAI streaming chat API.

- **1 user:** three greedy chats, 384 tokens each, decode tok/s per chat (the tokens after the first over the time
  after the first).
- **4 and 16 users:** C essays of 256 tokens at once, two rounds with different topics; the total is the mean of the
  two rounds' tokens over wall time.
- **Prefill:** one request each of 8,253, 32,730 and 122,217 tokens, 1 token out, prompt tokens over the time to the
  first token, after a 2K warm-up request.
- **Long context:** text from four public-domain novels with a passphrase inserted at 40-60% depth and a question
  about it at the end, 256 tokens out; prefill as above, decode the 255 tokens after the first.

Rerun 2026-12-11 (the README rows): three servers of each Legion command, the median per cell, each with
`--ngram-ram all` because the test box reads the model over NFS (with the n-gram table read from the file there, 1 user
is 7% slower). Text without drafting is the same as on 2026-12-09.

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| no drafting | 38.2 / 38.5 / 38.2 | 112.6 | 266.8 | 4,525 | 4,603 | 4,264 | |
| `--spec mtp` | 57.1 / 70.0 / 65.9 | 144.6 | 299.4 | 4,397 | 4,504 | 4,181 | 2.3 / 1.9-2.0 / 1.8-2.0 |
| `--spec dflash` | 61.8 / 105.6 / 80.1 | 139.6 | 298.1 | 4,437 | 4,549 | 4,229 | 3.2-3.3 / 2.0-2.1 / 2.0-2.1 |

The older runs below are kept for the settings the rerun did not cover.

No drafting: Legion (2026-12-09) 37.2 / 37.5 / 37.1 tok/s on the three chats, 113.3 total at 4 users, 264.0 at 16;
prefill 4,272 / 4,455 / 4,067. vLLM (2026-12-06) 39.5 / 40.8 / 40.8, 120.3, 283.1; prefill 4,606 / 4,859 / 5,324. Both
answer the chats cleanly; the texts differ after 26-221 characters (the NVFP4 kernels round differently).

MTP: Legion 2026-12-09, two servers of each command, decode and prefill from the same run; the vLLM row is from
2026-12-06 (above):

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| `--spec mtp` | 56.6-56.7 / 67.4-68.6 / 63.3-63.4 | 131.3 / 133.6 | 261.2 / 263.6 | 4,068 / 4,086 | 4,370 / 4,374 | 3,982 / 3,998 | 2.3 / 2.0 / no drafts |
| `--spec mtp --deterministic --spec-k 3` | 54.9 / 62.7-62.9 / 60.8-61.3 | 130.7 / 130.8 | 269.4 / 269.6 | 3,751 / 3,753 | 4,274 / 4,275 | 3,969 / 3,973 | 2.3 / 2.0 / 2.0 |
| vLLM, 2 draft tokens | 54.3 / 65.8 / 60.4 | 132.1 | 310.7 | 4,771 | 4,161 | 4,685 | about 2.0 |

- On 2026-12-09, with 8 or more sequences decoding, the adaptive depth stopped drafting, so 16 users ran at the speed
  without it. On one GB10 it now keeps drafting there (#1374): 299.4 in the rerun above.
- The head's prompt take-in costs 1-4% of prefill. `--deterministic` adds its ~200 ms admission hold to every first
  token, which is most of its lower 8K number.
- Greedy text with drafting differs from the text without it. With the adaptive depth it also differs from run to
  run; with `--deterministic` it repeats. A chat with thinking on and a tool splits the reasoning and returns the
  tool call.

DFlash 2 (2026-12-09, the adaptive depth, #1373; one session, ABBA, the mean of two servers per build): 60.6 / 112.6 /
84.9 tok/s on the same chats, 139.2 total at 4 users, 198.6 at 8, 287.6 at 16; prefill 4,231 / 4,424 / 4,042 (the
drafter takes in the prompt as it runs). The same session before #1373 (#323's build): 58.0 / 102.6 / 75.1, 129.8 at
4 users, 167.1 at 8, 242.8 at 16; prefill 4,222 / 4,420 / 4,035. For a qwen4exp target on one GB10 the drafter scores
with a 4-bit copy of the BF16 output head, keeps drafting past 8 users where the depth policy finds it pays, holds its
take-ins back while nothing is drafted and starts new users from the drafter's recent depths. Mean accepted length 3.3
on the chats (up to 7 drafts a step), 2.0-2.1 at 4 to 16 users. The chats' text is the same before and after #1373
with the adaptive depth, and differs from the text without drafting after 200-250 characters. Before #1373 (#323's
build, an earlier session), `--deterministic` (k 7) gave 58.6 / 104.8 / 76.5, 108.9 at 4 users, 273.1 at 16, and
`--deterministic --spec-k 3` 59.7 / 83.2 / 71.5, 132.2, 286.1, both with the same text as the adaptive depth. The drafter
reads the next layer's block input after layers 19, 23, 27, 31 and 35 (vLLM's `block_input` tap); vLLM itself refuses
DFlash for this architecture so far.

Long context (2026-12-07, one request each, prefill / decode tok/s):

| Prompt tokens | Legion | vLLM |
|--:|--:|--:|
| ~8K | 4,080 / 36.5 | 4,925 / 40.1 |
| ~128K | 3,997 / 34.5 | 5,527 / 39.3 |
| ~262K | 3,653 / 33.2 | 5,178 / 38.5 |
| ~524K | 2,913 / 31.1 | 4,435 / 37.4 |
| ~1M | 2,123 / 28.0 | 3,020 / 35.4 |

Both found the passphrase at every length. A 1M prompt takes Legion about 490 s to the first token, vLLM 344 s.

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`131072`, `1048576` for long context): Maximum tokens per sequence (prompt plus output). The KV cache is shared, so short requests do not reserve it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`mtp`): Speculative decoding with the checkpoint's own multi-token-prediction head. The head's experts are BF16 in the file and are requantized to Q8_0 at load (54 MiB); drafts use a 4-bit copy of the output head. Every draft is verified by the full model.
- `--spec` (`dflash`, DFlash 2 command): Speculative decoding with a block-diffusion drafter: one pass of a small model that reads the target's hidden states drafts up to 7 tokens, and one verify step checks them. Output-moving: the verify steps round differently from plain decode.
- `--spec-draft` (`RadixArk/Qwen4-35B-A3B-Dflash2`): The drafter, RadixArk's DFlash 2 checkpoint for this model (5 layers, blocks of 8, Apache-2.0).

## Optional

- `--deterministic`: Fixes the speculative depth at `--spec-k` (instead of following measured step times) and admits requests in waves, so the same requests give the same text every run; it also turns prefix caching off. Set `--spec-k` with it: without it the depth is fixed at 8 on a GB10, which is much slower.
- `--spec-k` (`3` in the table above): Maximum draft tokens per sequence and step; with `--deterministic`, the fixed depth.
- `--dense-fp8` (fast command): FP8 copies (one scale per row, made at load) of the BF16 dense projections (attention, DeltaNet, shared expert), read by decode and verify steps. Output-moving.
- `--dense-fp8-prompt` (fast command, with `--dense-fp8`): prompt steps read the copies too, as W8A8 GEMMs on the FP8 tensor cores; the BF16 originals are not loaded.
- `--head-fp8` (fast command, with `--dense-fp8`): an FP8 copy of the BF16 output head for the steps that read the dense copies; the BF16 head stays for the drafters.
- `--hc-fp8` (fast command, with `--dense-fp8`): FP8 copies of the hyper-connection mixers' down and up matrices for steps of 1-8 tokens.
- `--hc-bf16` (fast command): prompt steps keep the hyper-connection streams in BF16 between the mixers (half the stream bytes).
- `--nvfp4-a4 experts` (fast command): prompt steps run the routed experts W4A4 on the block-scaled FP4 tensor cores (activations quantized to NVFP4).
- `--nvfp4-expert-rows-bf16` (fast command): prompt steps store the experts' down-projection rows as BF16 instead of F32.
- `--nvfp4-a4-expert-stationary`, `--nvfp4-a4-gateup-stationary` (fast command, with `--nvfp4-a4 experts`): the W4A4 down and gate/up GEMMs keep each token tile in shared memory and walk the expert's row tiles over it. Same output as without them.
- `--qsa-scores-mma`: the sparse-attention indexer's prompt-step scores on the tensor cores (F16 high and low parts). Output-moving (FP32-level).
