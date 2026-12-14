# Qwen4-35B-A3B Q5_K_M: 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

The file is `Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf` from
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (43.6 GB,
one file, the MTP layer included).

## Legion, MTP

```sh
legion serve \
  --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --spec mtp
```

Without drafting: the same without `--spec mtp`.

### Images

Add the vision projector from the same Hugging Face repo:

```sh
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf
```

Requests may then carry images, and `/v1/models` lists `vision`. The tower (27 blocks, 1152 wide, BF16 in the file)
runs on the GPU (2026-12-09): a 1024 × 768 image (768 image tokens, an 816-token request) encodes in 0.36 s and its
first token comes 0.71 s after the request; sent again, its rows come from a cache (TTFT 0.34 s). Smaller images
encode in 0.04-0.16 s (TTFT 0.23-0.42 s). With thinking on, the reasoning and the answer come back split. The
tested 8K-prompt reply was the same with and without `--mmproj`.

## llama.cpp

b12062 (upstream `29c720e`), a stock CUDA build for `sm_121a`. That build does not know this GGUF's pre-tokenizer
name (`qwen4`), so it is overridden with Qwen3.5's, which tokenizes every prompt here to the same count as Legion:

```sh
llama-server -m Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf --port 8090 --jinja \
  -ngl 99 -fa on -np 16 -kvu --no-cache-prompt -c 131072 \
  --override-kv tokenizer.ggml.pre=str:qwen35
```

MTP, with the file's own MTP layer (no `-md`): add `--spec-type draft-mtp --spec-draft-n-max 3`.

## The measurements

Both engines got the same requests: temperature 0, thinking off, OpenAI chat API.

- **1 user:** three greedy chats (a short story, a Python function, a list), 512 tokens at most; decode is the
  server's own `predicted_per_second`, which both engines report.
- **4 and 16 users:** C chats at once, 256 tokens each with `ignore_eos`; total tok/s.
- **Prefill:** a 2K warm-up, then one request each of 8,037, 32,001 and 119,729 tokens; prompt tokens over the time
  to the first token.

Legion (2026-12-09; two servers with MTP, one without):

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| no drafting | 55.2 / 53.8 / 54.2 | 116.8 | 224.2 | 3,146 | 3,154 | 2,963 | |
| `--spec mtp` | 58.3-59.8 / 74.6-74.7 / 62.3-62.6 | 129.7 / 131.8 | 217.2 / 231.7 | 3,097 / 3,100 | 3,100 / 3,121 | 2,918 / 2,930 | 1.7-2.3 / 2.1 / no drafts |
| `--spec mtp --deterministic --spec-k 3` | 51.7-51.8 / 65.1-65.2 / 54.7 | 110.0 / 111.3 | 240.1 / 241.9 | 2,895 / 2,905 | 3,052 / 3,073 | 2,901 / 2,915 | 2.2 / 2.2 / 2.3 |

Legion (2026-12-12, after the Q8_0 mixer change; 7 servers with `--spec mtp`, 6 with `--spec mtp --spec-k 1`,
interleaved, the same chats, 4 and 16 users, and one 8K prompt, no warm-up; means, ranges in the chats):

| | 3 chats | 4 users | 16 users | 8K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--|
| `--spec mtp` | 59.4-60.8 / 72.6-77.8 / 62.9-66.4 | 134.8 | 278.7 | 3,032 | 1.9-2.0 / 1.8-2.1 / 1.9-2.1 |
| `--spec mtp --spec-k 1` | 63.6-65.1 / 74.2-76.9 / 65.1-67.7 | 142.3 | 287.2 | 3,027 | 1.8 / 1.8 / 1.8 |

Legion (2026-12-12, the depth policy of #1371; 4 servers each, interleaved, means; recall: a 705-token prompt whose
reply quotes it):

| | 3 chats | 4 users | 16 users | recall |
|--|--|--:|--:|--:|
| `--spec mtp` | 63.1 / 76.0 / 65.5 | 142.6 | 282.3 | 88.4 |
| `--spec mtp --spec-k 1` | 64.4 / 75.3 / 66.2 | 142.1 | 284.7 | 75.6 |

llama.cpp (2026-12-07, two servers each, the median): without drafting 52.2 (50.8-53.4) on the chats, 105.2 at 4 users,
177.6 at 16, prefill 2,119 / 2,051 / 1,853; with MTP 49.6 (45.8-62.7), 109.6, 189.5, prefill 1,892 / 1,855 / 1,678, with
29-53% of the drafts accepted.

- The adaptive depth now prices one user's deeper drafts from that user's own accepted chains and holds a batch at the
  depth its chains pay for: on the chats and at 4 and 16 users it runs within 1% of `--spec-k 1` (which caps the depth
  at one draft), and on a reply that quotes its prompt it climbs deeper (+17%). Before that policy, `--spec-k 1` was
  2.6% faster on the chats and 3-6% at 4 and 16 users (the 2026-12-12 table above).
- Since 2026-12-12 the MTP head keeps drafting with 16 users on the GB10 (279-287 against 224 without drafting); the
  2026-12-09 rows above stopped drafting at 8 or more sequences.
- With MTP, greedy text differs from the text without it; with the adaptive depth it also differs from run to run,
  with `--deterministic` it repeats.

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`131072`): Maximum tokens per sequence (prompt plus output). The KV cache is shared, so short requests do not reserve it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`mtp`): Speculative decoding with the model's own multi-token-prediction layer, read from the same file. The draft depth follows the measured step times. Every draft is verified by the full model.
- `--mmproj` (`mmproj-Qwen4-35B-A3B-BF16.gguf`, opt-in above): The vision projector (`qwen3vl_merger`), so requests may carry images. Loading it does not change text-only requests.

## Optional

- `--deterministic` with `--spec-k 3`: Fixes the draft depth at 3 and admits requests in waves, so the same requests give the same text every run (the row above). Without `--spec-k` the fixed depth is 8 on a GB10, which is much slower.
