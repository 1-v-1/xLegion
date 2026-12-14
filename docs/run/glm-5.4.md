# GLM-5 and GLM-5.4 (`glm-dsa`)

Legion runs GLM-5 (`GlmMoeDsaForCausalLM`, `model_type` `glm_moe_dsa`; GLM-5.1 has the same config) from its
safetensors directory or from a llama.cpp `glm-dsa` GGUF. No benchmark yet: it has only been run on tiny random
checkpoints, so this page has no numbers.

```sh
legion serve --model GLM-5.1 --max-seqs 4
```

## GLM-5.4

GLM-5.4 is described as the GLM-5 stack with decoder layers 27 to 54 run twice per token. Its config is not public
yet, so Legion's support is built from that description:

- the loop comes from the config (`loop_start_layer` / `loop_end_layer` / `num_loops`, `loop_layers: [first, last]`
  with `loop_iterations` or `num_loops`, and a few more spellings, also inside `text_config` or `loop_config`), or
  from a GGUF's `glm-dsa.loop.start` / `loop.end` (one past the last) / `loop.count`;
- `--glm-loop START:END:COUNT` sets it whatever the checkpoint says (END is the last looped layer, included):

```sh
legion serve --model GLM-5.4 --glm-loop 27:54:2 --max-seqs 4
```

A checkpoint named GLM-5.4 with no loop in it and no `--glm-loop` is refused rather than run as plain GLM-5. Each
pass of a looped layer has its own KV cache, so the 28 looped layers cost 28 more layers of cache.

When zai-org publishes the config, check: the loop keys' names, whether the last layer is included, whether the
passes share anything beyond the weights (a per-pass embedding or norm would need code), the indexer types, rope
scaling, and the MTP layer's place.

## Limits

- **Context**: the DSA indexer's sparse selection is not in Legion yet. Up to `index_topk` (2,048) positions it
  selects every position, which is exactly the dense attention Legion runs, so the context is capped there.
- No MTP drafting (the MTP layer is not loaded), one GPU (no pipeline stages or tensor parallelism), no
  host-resident experts.
