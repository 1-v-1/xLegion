# Qwen4-35B-A3B Q5_K_M: gaming PC, one RTX 4090

[Back to the run docs](../README.md).

One RTX 4090 (24 GB, PCIe 4.0) with a desktop session on it (~1.3 GB of VRAM used), in a container with 11 CPU
threads of a Ryzen 9 7950X3D and ~120 GB of RAM. The Q5_K_M file is 43.6 GB. All experts (~23 GB) stay in pinned
RAM; the dense weights, the KV cache and a cache of about 7,800 of the 10,496 expert slots (17 GB) go in VRAM, and the
cache is refilled from RAM by routing heat while it decodes. The 14 GB per-layer n-gram table never goes to VRAM: it is
read into RAM (`--ngram-io auto` picks `ram` when the table fits beside a margin, locked if the process may lock it,
otherwise faulted in; with too little RAM it is read from the SSD through a RAM row cache). All of this is automatic;
the load prints the plan:

```
memory plan part=CUDA0 total_mib=24128 weights_mib=2479 kv_vram_mib=937 kv_lent_mib=1400 expert_cache_mib=16557 ...
memory plan part="host" expert_host_mib=23976 host_weights_mib=515 ngram_table_mib=14648 ...
```

The measured file is `Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf` from
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (one file,
MTP layer included).

```sh
legion serve \
  --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda \
  --max-seqs 4 \
  --ctx-size 65536 \
  --spec mtp \
  --spec-draft-vocab 65536 \
  --spec-draft-lm-head q4 \
  --spec-pad-longest on
```

The README row (2026-12-12, this command, no desktop session on the GPU): three single-user chats with thinking
off decode at 176-224 tok/s; one 8K prompt prefills at 7,482 tok/s and one 32K prompt at 7,764 tok/s (time to the
first token). Without `--spec mtp` the same chats decode at 147-157 tok/s.

`--spec mtp` drafts with the model's own multi-token-prediction layer (it is in the same file); drop it to run
without drafting. `--spec-draft-vocab 65536 --spec-draft-lm-head q4` make each guess cheaper: the head scores only the
first 65,536 tokens, from a 4-bit copy of those output-head rows. Guesses only, the target checks them with its own
head, so the text is the same (the three chats: 155-165 tok/s without them, 171-195 with them over two runs).

`--spec-pad-longest on` runs each check with only as many rows as the guesses the head is sure of. On this card every
extra row costs about 1.2-1.5 ms (one row is 6.3 ms), because each row reads its own experts. One user then guesses up
to two tokens ahead and pays for each guess as the row it adds. Over four runs each, the three chats went from
166/205/190 to 166/211/197 tok/s. Prefill and the 8K/32K prompts stayed flat. 4 users stayed inside
their run-to-run spread (about 2% lower on average).

Measured 2026-12-06: one request per cell, temperature 0, thinking off, 256 tokens out; prefill is the prompt tokens
over the last time to first token, decode the total tok/s of all users, in the same run.

| Users | Prompt | Prefill | Decode | MTP prefill | MTP decode |
|--:|--:|--:|--:|--:|--:|
| 1 | 53 | 653 | 124.4 | 738 | 158.1 |
| 1 | 4,158 | 5,383 | 116.8 | 5,073 | 137.9 |
| 1 | 16,401 | 6,572 | 85.1 | 6,035 | 92.6 |
| 4 | 198 | 1,514 | 248.3 | 1,288 | 277.1 |
| 4 | 16,606 (4 x 4K) | 5,420 | 230.1 | 4,976 | 221.2 |
| 4 | 65,614 (4 x 16K) | 5,390 | 254.8 | 4,555 | 217.3 |
