# Gemma 4 31B QAT UD-Q4_K_XL: 2x DGX Spark (tensor parallel)

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

```sh
# rank 0
legion serve \
  --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 262144 \
  --prefix-cache-states 0 \
  --spec mtp \
  --spec-draft mtp-gemma-4-31B-it-Q8_0.gguf \
  --spec-gate-cost-model off \
  --tp-profile 50 \
  --tp-head-split \
  --tp-rails 2 \
  --mmproj mmproj-F16.gguf \
  --tp-rank 0 \
  --tp-peers <rank0-ip>:7619,<rank1-ip>:7619
# rank 1: the same without --port and --mmproj, with --tp-rank 1
```

Deterministic client at C=1/4/16, 2 rounds (2026-12-11): 1 user 41-73 tok/s by prompt (median 55.8, mean
accepted length 3.56), 4 users 132.5, 16 users 337.1. Prefill 8,201 / 32,705 / 122,601 tokens, one request each
after an 8K warm-up: 1,608 / 1,479 / 1,081 tok/s. `--tp-profile 50` only logs step times. Two Sparks now beat one
(16 users 250.4, prefill 8K 1,333 on the 1x command the same day).

The same day, without `--tp-head-split --tp-rails 2` (only `--spec-gate-cost-model off` added): 1 user median
52.4, 4 users 127.9, 16 users 322.7. The command before (without all three flags): 1 user 53.4 (one round),
4 users 125.9, 16 users 208.3, prefill 8K 1,462 and 32K 1,354. Most of the 16-user gain is
`--spec-gate-cost-model off` (MTP keeps drafting at 8 or more users, as on one Spark); `--tp-head-split` and
`--tp-rails 2` add 4-5% to decode and 9-10% to prefill without changing output.

The command before, 2026-11-04: 1 user 37-66 (median 49.4), 4 users 119.9, 16 users 202.6, prefill 975 / 925 / 744.

### Images

With `--mmproj` on rank 0 requests may carry images: rank 0 encodes on its GPU and rank 1 gets each image's
rows from rank 0, once per request. 2026-11-19: a 1024 × 768 image (336 image tokens) encodes in 0.39 s and its
first token comes 0.75-0.96 s after the request (0.35-0.54 s when the same image is sent again); smaller images
(102-221 tokens) encode in 65-192 ms, TTFT 0.25-0.67 s. Greedy answers to the six test images equal one Spark's.
Text-only requests give the same output as without `--mmproj`, at the same speed (`--deterministic` 4 users
109.4 tok/s against 111.7, 1 user 45.8 against 45.8).

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`262144`): Maximum tokens per sequence (prompt plus output). The model's full native context (also the default when the flag is left out). The KV cache is shared, so short requests do not reserve it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`mtp`): Speculative decoding drafter. `mtp` uses the model's own multi-token-prediction head to draft tokens that one verify step then checks, which raises decode speed without changing greedy output.
- `--spec-draft` (`mtp-gemma-4-31B-it-Q8_0.gguf`): The MTP head's weights, for models whose main GGUF does not include it (the `mtp-*.gguf` file in the same Hugging Face repo).
- `--spec-gate-cost-model` (`off`): lets MTP keep drafting at `--spec-max-batch` (8) or more decoding sequences, at the depth its step-cost model picks. Output-moving at 8 or more users.
- `--tp-profile` (`50`): Logs where step time goes (compute, waiting for the other rank, sends) every N steps. Measurement only, not needed for normal use.
- `--tp-head-split`: Gemma's output head is tied to the embeddings (262,144 rows, soft-capped) and both Sparks ran all of it every step. With this, a greedy decode or verify step computes it as two halves of the vocabulary, one on each Spark, each half soft-capped before its candidates, and rank 0 keeps the better of the two per row. Same output (the pick and its tie order are the whole head's). Requests with sampling, log probabilities or `min_tokens` keep the whole head.
- `--tp-rails` (`2`): Each Spark's QSFP port is two RDMA devices, one per PCIe link of about 108 Gb/s. With `2`, sums of at least 1 MiB go in 1 MiB pieces over both devices instead of only the one on the `--tp-peers` address (the second needs no IP address), and sums of 128 KiB up to 1 MiB in two halves, one per device. The same bytes arrive, so output does not change.
- `--mmproj` (`mmproj-F16.gguf`): The vision tower (the `mmproj-F16.gguf` file in the same Hugging Face repo), so requests may carry images. Rank 0 loads it and encodes on its GPU; rank 1 gets each image's rows from rank 0. Leave it out for text only.
- `--tp-rank` (`0`): This process's rank in tensor parallelism across machines (one process per DGX Spark). Rank 0 serves HTTP.
- `--tp-peers`: Every rank's `ip:port` on the QSFP link, in rank order, identical on all ranks.
