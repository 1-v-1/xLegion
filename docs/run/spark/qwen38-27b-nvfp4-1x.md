# Qwen3.8-27B NVFP4: 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

`--model` is the downloaded snapshot of `unsloth/Qwen3.8-27B-NVFP4`, `--spec-draft` the downloaded snapshot of
`z-lab/Qwen3.8-27B-DFlash2` (BF16, read as shipped):

```sh
legion serve \
  --model unsloth/Qwen3.8-27B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 262144 \
  --kv-cache-tokens 262144 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft z-lab/Qwen3.8-27B-DFlash2 \
  --spec-draft-weights q4 \
  --spec-draft-vocab 131072 \
  --spec-draft-lm-head q4 \
  --fp8-sliced-k \
  --nvfp4-wide-mv \
  --fp8-act a8-dynamic \
  --nvfp4-a4 prefill
```

Deterministic client: 8 fixed prompts (prose, code, lists, chats, a story; thinking off and on), temperature 0,
256 tokens each, 2 rounds at 1, 4 and 16 users. At 1 user the speed depends on how many drafts the prompt
accepts: 23.4 tok/s (story) to 51.1 (code), median 34.3, mean accepted length 3.45. At a context depth of
16K the 1-user median is 36.1, at 64K 22.8. Prefill 8,240 and 32,738 tokens, one request each, from the same
server. Without drafting (the command without the `--spec*`, `--fp8-sliced-k` and `--nvfp4-wide-mv` flags):
11.5 tok/s at 1 user, 41.3 at 4, prefill 2,205 / 1,925.

16 users: 124.9 tok/s total with this command (2026-11-03; the 1- and 4-user numbers are unchanged with
16 sequences, same 1-user tokens). The gate behind `--spec-max-batch` stops DFlash at 8 or more decoding
sequences, so those 16 users decode without drafts.

### 16 users and 8K prefill: two output-moving opt-ins

Add these to the command above:

```sh
  --spec-gate-cost-model off \
  --max-batch-tokens 16384 \
  --prefill-chunk 16384
```

With these flags (2026-11-03, one round each), 16 users decode at 229.5 tok/s total, against 124.9 without
them: DFlash keeps drafting at depth 7, mean accepted length 3.48. An 8,227-token prompt prefills in one step
at 2,282 tok/s and a 32,746-token prompt at 1,900, against 2,145 / 1,888 from the same binary without them.
A 122,528-token prompt prefills at 1,218 tok/s (2026-11-04, median of two servers: 1,223 / 1,212).
Since prompt steps read back only the hidden-state rows DFlash takes in (2026-11-06, the same output): 8K
2,315 and 32K 1,953 tok/s, against 2,255 / 1,867 from the build before in the same session; 123K 1,214 against
1,189 there.
With the FP8 prompt-step GEMMs fed by TMA (2026-11-06, the same output): 8K 2,361 and 32K 1,989 tok/s, against
2,320 / 1,973 from the build before in the same session; 123K 1,226 against 1,221 (median of three servers each).
1 and 4 users decoded at 33.8 (same 1-user text) and 95.4.
With the NVFP4 prompt-step GEMMs fed by TMA as well (2026-11-07, the same output): 8K 2,518 and 32K 2,097 tok/s,
against 2,370 / 2,013 from the build before in the same session; 123K 1,268 against 1,245. 16 users decoded at
226.1 tok/s total against 228.3 there (mean accepted length 3.41 against 3.49: at 8 or more users the drafts follow
the requests' arrival timing).
With the split GDN prompt kernel and queries-as-M prompt attention for heads of 256 (2026-11-12, both default and
the same output; two servers, 2 rounds each): 8K 2,697, 32K 2,309 and 123K 1,438 tok/s (2,691 / 2,313 / 1,441 and
2,703 / 2,304 / 1,434). 1 user 23.3 (story) to 50.8 (code), median 34.1, the same tokens as before; 4 users 97.5;
16 users 235.2 (227.5-244.0). Greedy text at 8 or more users changes (other
drafts, other verify shapes), and so does a prompt longer than 4,096 tokens (other step sums). Below 8 users,
and for prompts up to 4,096 tokens, the output is the same as without the flags.
With the FP8 prompt-step GEMMs' streaming epilogue (2026-11-18, default, the same output; one binary, the old
epilogue by `LEGION_DEBUG_FP8_STREAM_EPI=0`, off / on / on / off, one server each): 8K 2,843 / 2,826 against
2,733 / 2,733 (three prompts of 8K: 2,826-2,863 against 2,733-2,803), 32K 2,466 / 2,460 against 2,420 / 2,421,
123K 1,548 / 1,546 against 1,529 / 1,527. Decode does not use these GEMMs: 1 user 35.4 / 35.6 against
35.4 / 35.5 (the same tokens), 4 users 101.5 / 100.0 against 98.7 / 102.4, 16 users 249.5 / 233.1 against
242.6 / 234.5.

### Images

The checkpoint ships its vision tower (`model.visual.*`, BF16), and the command above loads it: requests may
carry images, and `/v1/models` lists `vision` (`--no-mmproj` leaves it out). The tower runs on the GPU
(2026-11-19): a 1024 × 768 image (768 image tokens) encodes in 0.35 s and its first token comes 0.70 s after
the request; sent again, its rows come from a cache (TTFT 0.34 s). Smaller images encode in 0.05-0.15 s (TTFT
0.21-0.39 s). DFlash 2 drafts the image answers as it drafts text (mean accepted length 3.9 on the picture
description). Text-only requests give the same output as with `--no-mmproj`, at the same speed (1 user 36.5
against 36.6 tok/s, prefill 8K 2,767 against 2,751, 32K 2,407 against 2,415).

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`262144`): Maximum tokens per sequence (prompt plus output). The model's full native context (also the default when the flag is left out). The KV cache is shared, so short requests do not reserve it.
- `--kv-cache-tokens` (`262144`): Size of the shared KV cache in tokens (all sequences plus the prefix cache). At least `--ctx-size`, so one request can use the full context; shorter requests share it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`dflash`): Speculative decoding drafter. `dflash` drafts a block of tokens in one pass of a small block-diffusion model that reads the target's hidden states; one verify step then checks them. Greedy output matches plain decoding only with identical target logits and token selection at every committed position. Changed acceptance can change target step shapes and their numerics. Exact stochastic acceptance preserves the target distribution, not the plain decoder's seeded sample path.
- `--spec-draft` (`z-lab/Qwen3.8-27B-DFlash2`): The drafter: z-lab's DFlash 2 model for Qwen3.8-27B, a Hugging Face checkpoint read as shipped.
- `--spec-draft-weights` (`q4`): The drafter's matrices as 4-bit copies made at load, so a draft pass reads less. Every token is verified, but changed acceptance can change target step shapes and output, under the same conditions as `--spec` above.
- `--spec-draft-vocab` (`131072`): Drafts are scored over the first N vocabulary entries only, reading N rows of the output head. The verify step still uses the full vocabulary.
- `--spec-draft-lm-head` (`q4`): A 4-bit copy of those output head rows for drafting (the FP8 head's 131,072 rows: 671 to 377 MB a pass). Drafts only.
- `--fp8-sliced-k`: FP8 matmuls of 5-64 tokens (the verify steps) on a sliced-K tensor-core GEMM that streams the weights near the matrix-vector kernel's bandwidth. Output-moving, opt-in.
- `--nvfp4-wide-mv`: Dense NVFP4 matmuls of 33-64 tokens on the decode matrix-vector kernel instead of the GEMM. Output-moving, opt-in.
- `--fp8-act` (`a8-dynamic`): `a8-dynamic` quantizes the activations of FP8 matmuls to E4M3 per step, so prefill uses the FP8 tensor cores at about twice the BF16 throughput. Output-moving, opt-in.
- `--nvfp4-a4` (`prefill`): `prefill` runs every NVFP4 matmul of batches over 64 tokens with 4-bit activations on the GB10's block-scaled FP4 tensor cores. Faster prefill, output-moving, opt-in.
- `--spec-gate-cost-model` (`off`, opt-in above): lets DFlash keep drafting at `--spec-max-batch` (8) or more decoding sequences, at the depth its step-cost model picks. Output-moving at 8 or more users.
- `--max-batch-tokens` / `--prefill-chunk` (`16384`, opt-in above): prompt tokens per prefill step (4,096 by default on the GB10). Fewer, larger steps; output-moving for prompts over 4,096 tokens.
