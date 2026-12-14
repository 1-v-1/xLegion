# Qwen3.8-Flash-Next NVFP4: 2x DGX Spark (tensor parallel)

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

`--model` is the downloaded snapshot of `nvidia/Qwen3.8-Flash-Next-NVFP4` on each Spark. One process per Spark.
Rank 0 serves HTTP; `--tp-peers` lists the two ranks' addresses on the QSFP link (rank 0 first) and is the same on
both. MTP uses the checkpoint's own head, so there is no `--spec-draft` file. Decode (46-61 tok/s at 1 user, median
53.5; 125.4 at 4, 265.3 at 16; deterministic client) and prefill (3,611 / 3,689 / 3,590 tok/s at 8K / 32K / 123K),
2026-12-11, medians over three sessions (2026-11-20: 46-60, 53.4 / 125.3 / 262.3 decode, 3,515 / 3,551 / 3,381
prefill; the gain since is in prefill):

```sh
# rank 0
legion serve \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 262144 \
  --kv-cache-tokens 262144 \
  --prefix-cache-states 0 \
  --max-batch-tokens 4608 \
  --prefill-even \
  --warmup-prompt 13824 \
  --tp-wire bf16 \
  --tp-seq-par 1024 \
  --tp-profile 1 \
  --gdn-mma \
  --spec mtp \
  --spec-draft-vocab 65536 \
  --spec-k 2 \
  --tp-mtp-chain \
  --tp-mtp-local-rows \
  --spec-fixed \
  --tp-moe-ep \
  --prefill-slots 16 \
  --tp-rails 2 \
  --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 \
  --tp-peers <rank0-ip>:7619,<rank1-ip>:7619
# rank 1: the same without --port, with --tp-rank 1
```

With `--tp-commit-in-verify-min-seqs 8` (2026-11-21, 2x ABBA vs the command without it): 16 users 260.6 -> 268.2 tok/s (+2.9%), 4 users / 1 user / prefill tie, same --deterministic output.

Measured against vLLM 0.33.0 with tensor parallel 2, MTP and CUDA graphs on the same two Sparks (2026-11-04:
43-58 (median 48.2) / 116.8 / 248.5 tok/s decode, 3,174 / 3,257 / 3,135 tok/s prefill); its command is in
[other engines](../other-engines.md).

`--tp-commit-in-verify-min-seqs 8` (in the command since 2026-11-21, on both ranks). After a verify step of 8 or more
sequences, each rank advances its gated DeltaNet states inside the next verify step instead of in a commit of its
own, so the states go through memory once less per round. 16 users: 248.2 -> 256.3 tok/s (median of 6 rounds
each from one binary, three sessions in alternating order; every round is above the round without the flag at the
same place of its session, +3.7% on average, while the rounds' ranges, 243-255 and 252-265, still overlap), same
output. Steps of fewer sequences run as without the flag (1 and 4 users: 49.2 -> 49.9 and 120.7 -> 122.6, inside
what the rounds spread), so the numbers above are without it. `--gdn-state-defer --gdn-state-defer-min-seqs 8` on
top (such steps also leave the states unwritten while the stored tokens have room) reads 257.0 at 16 users (rounds
256-268, 1 and 4 users 49.4 and 120.7), same output: about 1 ms less per verify step, which these rounds cannot
tell from the flag alone. On 2026-11-20's main the flag alone is a tie at 16 users. In two sessions in alternating
order it measured 263.1 / 264.7 tok/s against 263.0 / 256.8 without it. The 16-user cycle shrinks only about 1%,
because the commit moves into the verify step instead of going away. 1 and 4 users and prefill were unchanged.

### FP8 dense projections

`--dense-fp8` and `--dense-fp8-prompt` (opt-ins, output-moving, described on the
[one-Spark page](qwen38-flash-next-nvfp4-1x.md)) work here too; give both ranks the same flags (a rank that
differs from rank 0 refuses its hello). Each rank makes the FP8 copies of its own share of the BF16 dense
projections at load. A weight cut by output rows (query + gate, key, value, the DeltaNet `qkv` and `z`, the
shared expert's gate and up) keeps its rows' scales. A weight cut by input columns (the attention and DeltaNet
outputs, the shared expert's down) keeps the whole row's scale on both ranks, so each rank's codes are exactly
the one-Spark copy's codes for its columns; only the order of the sums differs, as it does for the BF16
weights. Each rank holds its share of the copies, and with both flags the BF16 originals of its share are not
loaded.

With the command above (2026-11-24, one session per pair of arms, deterministic client, 1 user x2, 4 and 16 users
x1, prefill two requests after the 8K warm-up): without the flags 1 user median 53.2-53.9, 4 users 124.4-124.8,
16 users 245.1-250.0, prefill 8K 3,514-3,526 and 32K 3,526-3,549 tok/s. `--dense-fp8`: 1 user 59.5-60.4
(+12%), 4 users 127.3, 16 users 263.5, prefill 8K 3,525 and 32K 3,517. `--dense-fp8 --dense-fp8-prompt`: 1 user
61.5-62.3 (+16%), 4 users 127.0, 16 users 245.4, prefill 8K 3,548 and 32K 3,558. Prefill moves less than on one
Spark: a prompt step here waits on its sums over the link, which the FP8 GEMMs do not shorten. Rank 0's free
memory at load: 75.2 GiB without the flags, 73.1 with `--dense-fp8`, 76.4 with both.

### Images

The checkpoint's vision tower (`model.visual.*`) loads on rank 0 only, and rank 0 encodes on its GPU; rank 1
gets each image's rows from rank 0 over the control connection, once per request. 2026-11-19, the command
above with `--deterministic`: a 1024 × 768 image (768 image tokens) encodes in 0.35 s and its first token comes
1.0 s after the request (0.65 s when the same image is sent again, its rows from the cache); 800 × 600 encodes
in 0.15 s (TTFT 0.69 s). Greedy answers to the five test images equal one Spark's. Text-only requests give the
same output as with `--no-mmproj`, at the same speed (with the CPU tower on rank 0: 8K prefill 3,515-3,546
tok/s against 3,528-3,530, 32K 3,526-3,552 against 3,532-3,545, 1 user 52.1-52.4 tok/s against 51.7-52.1; with
the GPU tower, `--deterministic` 16 / 4 / 1 users 266.4 / 123.2 / 49.7 tok/s against 267.0 / 122.3 / 49.9 with
the CPU tower).

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`262144`): Maximum tokens per sequence (prompt plus output). The model's full native context (also the default when the flag is left out). The KV cache is shared, so short requests do not reserve it.
- `--kv-cache-tokens` (`262144`): Size of the shared KV cache in tokens (all sequences plus the prefix cache). At least `--ctx-size`, so one request can use the full context; shorter requests share it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--max-batch-tokens` (`4608`): Tokens per forward pass (decoding sequences plus prompt chunks). A bigger step amortizes each MoE step's expert reads over more prompt tokens.
- `--prefill-even`: Splits a long prompt into equal steps instead of full steps plus a short last one, because a short MoE step still reads every routed expert.
- `--warmup-prompt` (`13824`): Runs one prompt of about this many tokens before taking requests, so compute buffers (and, with `--tp-rank`, the network exchange buffers) are allocated at full size up front instead of during the first real prompt.
- `--tp-wire` (`bf16`): `bf16` sends large prompt-step sums at half the bytes over the single QSFP link; decode steps stay F32. Prompt output drifts slightly from F32 (all ranks still agree).
- `--tp-seq-par` (`1024`): Prompt steps of at least this many tokens also split the per-token work by tokens (sequence parallelism), so each Spark runs the hyper-connection mixers on only its share of the tokens.
- `--tp-profile` (`1`): Logs where step time goes (compute, waiting for the other rank, sends) every N steps. Measurement only, not needed for normal use.
- `--gdn-mma`: Gated DeltaNet layers of long prompts run on Legion's chunked tensor-core kernel even for head counts where ggml uses its per-token kernel. Same bits, faster prefill.
- `--spec` (`mtp`): Speculative decoding drafter. `mtp` uses the model's own multi-token-prediction head to draft tokens that one verify step then checks, which raises decode speed without changing greedy output. The NVFP4 checkpoint ships its head, so no `--spec-draft` file is needed.
- `--spec-draft-vocab` (`65536`): The MTP head scores only the first N vocabulary entries while drafting, reading N rows of the output head instead of all of them. Drafting gets cheaper; the verify step still checks against the full vocabulary, so output does not change.
- `--spec-k` (`2`): Maximum draft tokens per sequence and step.
- `--tp-mtp-chain`: Rank 0 sends a whole draft round as one request and every rank runs the round's further MTP passes on its own, instead of one network round trip per pass.
- `--tp-mtp-local-rows`: The other ranks read the MTP head's input rows from their own copy of the step output instead of receiving them from rank 0 (for prompt chunks and, with `--tp-mtp-chain`, for decode draft rounds too). Draft rounds also let the other
  ranks start their n-gram reads early, and the other ranks skip the output head (rank 0 samples): 16 users
  231.7 -> 240.5 tok/s, 4 users 111.7 -> 113.7, same output.
- `--spec-fixed`: Always drafts `--spec-k` tokens: turns off the depth policy's acceptance adaptation and its batch gate.
- `--tp-moe-ep`: Expert parallelism inside tensor parallelism: each expert lives on one rank, so its fixed cost is paid once instead of on both Sparks. Each rank reads and repacks only its own NVFP4 experts at load. The checkpoint's per-expert scales keep its experts
  on Legion's grouped NVFP4 kernels, which skip the other rank's (token, expert) pairs, so each rank computes only
  its own experts' pairs (steps of up to 8 tokens, such as 1-user decode, still compute them on the rank's first
  expert with a zero router weight, so they add nothing). In prompt steps the weighted expert sum and the shared
  expert's gate then run as one kernel that skips the other rank's zero-weight rows (prefill +4-5%, same bits).
  Since nothing then reads the other rank's rows, the grouped kernels no longer write zeros into them (prefill
  another +4-5%, same bits).
- `--prefill-slots` (`16`): How many prompts are read in one step (default 4). At 16, sixteen requests arriving
  together start decoding in the same step instead of four per step (16 users: 234.9 instead of about 223 tok/s in
  the same session without it; 1 and 4 users and prefill are unchanged). Batches change, so with several users
  greedy text can differ from the default's (as it already does between runs).
- `--tp-rails` (`2`): Each Spark's QSFP port is two RDMA devices, one per PCIe link of about 108 Gb/s. With
  `2`, prompt-step sums of at least 1 MiB go in 1 MiB pieces over both devices instead of only the one on the
  `--tp-peers` address (the second needs no IP address). Prefill +2% (2,523 / 2,609 / 2,506 tok/s before);
  decode steps stay on the first device, and the same bytes arrive, so output does not change.
- `--tp-head-split`: The output head reads its whole weight every step (1.27 GB here) and only rank 0 ran it. With
  this, a greedy decode or verify step computes it as two halves of the vocabulary, one on each Spark, and rank 0
  keeps the better of the two candidates per row. Same output (the pick and its tie order are the whole head's).
  Decode 41-53 / 116.4 / 242.8 -> 44-58 / 121.8 / 248.6 tok/s at 1 / 4 / 16 users in the same sessions; prefill
  unchanged. Requests with sampling, log probabilities or `min_tokens` keep the whole head on rank 0.
- `--tp-commit-in-verify-min-seqs` (`8`): After a verify step of 8 or more sequences, each rank advances its gated DeltaNet states inside the next verify step instead of in a separate commit pass. Same output; steps of fewer sequences run as without it.
- `--tp-rank` (`0`): This process's rank in tensor parallelism across machines (one process per DGX Spark). Rank 0 serves HTTP.
- `--tp-peers`: Every rank's `ip:port` on the QSFP link, in rank order, identical on all ranks.
