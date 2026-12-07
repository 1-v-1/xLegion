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

## Legion, MTP

The same command plus the checkpoint's own MTP head:

```sh
  --deterministic \
  --spec-k 3 \
  --spec mtp
```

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

No drafting (2026-12-06): Legion 37.2 / 37.5 / 37.1 tok/s on the three chats, 112.5 total at 4 users, 263.8 at 16;
prefill 4,288 / 4,422 / 3,994. vLLM 39.5 / 40.8 / 40.8, 120.3, 283.1; prefill 4,606 / 4,859 / 5,324. Both answer the
chats cleanly; the texts differ after 26-221 characters (the NVFP4 kernels round differently).

MTP (2026-12-06): Legion 54.7 / 62.6 / 61.3 tok/s on the same chats, the same text and draft counters in two runs;
drafts accepted 76-81% (mean accepted length 2.2-2.5 at `--spec-k 3`), also on 1.5K-32K-token prompts, where prefill
was 2,362 (1,403 tokens) to 3,758 tok/s (32,027 tokens) with the head loaded. A chat with thinking on and a tool
splits the reasoning and returns the tool call. 4 and 16 users with drafting were not measured. vLLM with 2 draft
tokens: 54.3 / 65.8 / 60.4 on the chats, 132.1 total at 4 users, 310.7 at 16; prefill 4,771 / 4,161 / 4,685 (mean
accepted length about 2.0).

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
- `--spec-k` (`3`): Maximum draft tokens per sequence and step.
- `--deterministic`: Fixes the speculative depth (instead of following measured step times) and admits requests in waves, so the same requests give the same text every run; it also turns prefix caching off. Used for the MTP measurement so its text and acceptance repeat run to run.
