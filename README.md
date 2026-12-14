# Legion

<p align="center">
  <img src="docs/legion.png" alt="Legion. For we are many. Many experts. Many users. One engine." width="800">
</p>

<p align="center">
  <a href="https://github.com/eelgaev/Legion/actions/workflows/ci.yml"><img src="https://github.com/eelgaev/Legion/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.99.1-orange?logo=rust" alt="Rust 1.99.1"></a>
  <a href="https://eelgaev.github.io/Legion/"><img src="https://img.shields.io/badge/website-eelgaev.github.io%2FLegion-6ff086" alt="Website"></a>
</p>

Legion is an LLM inference engine for mixture-of-experts models on NVIDIA unified-memory systems.
It is Rust first: the host side is Rust, kernels are PTX where we can, and C/C++ only where there
is no other choice (ggml reads the GGUF files).

**Website:** [eelgaev.github.io/Legion](https://eelgaev.github.io/Legion/): features, models with every engine's numbers, dashboard screenshots and the [blog](https://eelgaev.github.io/Legion/blog/).

- **Models.** First-class: [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen4 architecture),
  [GLM5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) and [DeepSeek4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).
  Also supported: [Gemma 4](https://huggingface.co/google/gemma-4-31B-it), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and smaller
  MoEs such as [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen4 architecture), [Nemotron3.5-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [Gemma4-26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it).
- **Hardware.** Built for unified memory: very good support for the IBM AC922 (V100
  over NVLink 2.0 + ATS) and the DGX Spark (GB10). Gaming PCs with one RTX card too: a MoE
  much bigger than VRAM keeps its experts in RAM, the hot ones cached in VRAM by heat. Minimum GPU: sm_70 (Volta).
- **Formats.** GGUF, and Hugging Face safetensors as shipped (BF16, FP8, NVFP4 and more), with no
  conversion step. See [GGUF and safetensors, one engine](#gguf-and-safetensors-one-engine).
- **One user or many.** Fast single-stream decode with speculative decoding (MTP, n-gram, draft
  models, EAGLE-3, DFlash), and continuous batching with paged KV. The aim is to beat vLLM and
  SGLang on concurrency and on usability.
- **Prefix caching for hybrid models too.** A radix tree of cached prompt prefixes (the approach
  SGLang popularized as RadixAttention), on by default. For hybrid models (Gated DeltaNet, Mamba)
  Legion also saves their recurrent states, including one past each reply, so a multi-turn chat or
  an agent loop computes only its new tokens: a repeated 5.8K-token prompt starts in 0.07 s instead
  of 3.6 s on a DGX Spark.
- **Images.** Qwen3.5 / 3.6, Qwen3.8-27B and Qwen3.8-Flash-Next take images through `--mmproj`, or through the
  vision tower a checkpoint ships (all three APIs and the web UI).
- **Fast prefill.** Fused expert kernels, sparse attention and pipelined prompt chunks over several
  GPUs.
- **Easy to use.** One binary: point `legion serve` at a GGUF file or a checkpoint directory.

## GGUF and safetensors, one engine

Most engines pick a side: llama.cpp-style engines run GGUF, vLLM- and SGLang-style engines run
Hugging Face checkpoints. Legion runs both, with the same scheduler, KV cache, speculative decoding
and kernels underneath. `legion serve --model` takes a GGUF file or a checkpoint directory and
figures out the rest.

- **The release as shipped.** NVFP4 (NVIDIA ModelOpt and compressed-tensors), FP8 and BF16
  safetensors load as they are: no conversion to GGUF and no dequantization to BF16. A vendor's
  official quantized release runs the day it is published, at the precision it was published in.
- **The community quants too.** unsloth's dynamic GGUFs, QAT GGUFs and smaller custom quants
  (like Maya-S for GLM5.3-Flash) for boxes where the safetensors release does not fit.
- **Mix them.** A safetensors target with a separately released drafter, or a GGUF target with
  its MTP head from another file: Qwen3.8-27B NVFP4 drafts with z-lab's BF16 DFlash 2 model.
- **Compare like with like.** One engine and one benchmark for both formats, so a GGUF and an NVFP4
  row of the same model differ only by the weights.

| Model | GGUF | Safetensors |
|---|---|---|
| Qwen3.8-Flash-Next | unsloth UD-Q4_K_XL and others | NVIDIA NVFP4 (with its own MTP head) |
| Qwen3.8-27B | yes | unsloth and RadixArk NVFP4 |
| GLM5.3-Flash | unsloth UD-Q4_K_XL, Maya-S | NVIDIA NVFP4 |
| Gemma 4 31B | QAT Q4_0 / UD-Q4_K_XL, with MTP | NVIDIA and RedHatAI NVFP4 |
| Qwen3.5 / 3.6, Nemotron-H | yes | BF16, FP8, NVFP4 |
| DeepSeek4.1-Flash | yes | FP8 / MXFP4 (being tuned) |
| Inkling-2-Mini (text) | unsloth UD-Q4_K_XL, both layouts | Thinking Machines NVFP4 |
| Muse Glimmer 30B | unsloth UD-Q4_K_XL | — |

**Status:** Qwen3.5 / 3.6 (dense and MoE), Qwen3.8-Flash-Next, Qwen3.8-27B, Gemma 4, GLM5.3-Flash
and Nemotron-H serve on CUDA, on one or several GPUs, from GGUF or safetensors; Muse Glimmer serves on CUDA from
GGUF. DeepSeek4.1-Flash is
being tuned.

## Performance

Legion next to llama.cpp (GGUF weights) and vLLM (safetensors), on the same machines, weights, drafters and
benchmark client. One section per model, one table per machine, one row per engine. **Decode** is in tokens per second at 1, 4
and 16 users: per request at 1 user, the total over all requests at 4 and 16. **Prefill** is one prompt of 8K,
32K or 123K tokens, in tokens per second. With drafting (MTP, DFlash 2) the 1-user speed
depends on the prompt: a range such as 23-51 is the slowest to the fastest of the fixed benchmark prompts (prose,
code, lists, chats), from each row's latest run (the run pages give the dates). `—`: not measured or did not finish (see the notes). **Bold**: Legion beats the other engine on the same machine with the same kind of weights (llama.cpp or Project Maya for GGUF,
vLLM for NVFP4, Strata on gaming PCs; at 1 user by median). Legion's greedy output is identical to the run without the opt-in flags unless a note
says otherwise. Every command, Legion's and the other engines', is
in [Run commands](#run-commands).

Engines: Legion `main`; llama.cpp b12062 (`29c720e`, 2026-11-02, stock build); vLLM 0.33.0 (DGX Spark only; vLLM does not
support the V100); [Project Maya](https://github.com/mw00/project-maya) v1.1.51, the engine the Maya-S GGUFs are made
for (AC922, Maya-S only, its recommended setup: one sequence, its own MTP drafting); [Strata](https://github.com/Niko1221/Strata)
v0.2.13.1 (`628f749`, gaming PCs only, its recommended setup). All with 16 sequences (`--max-seqs 16`, `-np 16 -kvu`, `--max-num-seqs 16`) and prefix caching
off. llama.cpp runs across two DGX Sparks with its RPC backend (layer split).

### Qwen3.8-Flash-Next

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | MTP | **44-64** | **83.8** | **109.4** | **1,872** | **2,008** | 1,916 |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | none ¹ | 27-28 | 55.5 | 90.0 | 955 | 891 | — |
| Legion | [NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | MTP ² | **36-59** | **91.7** | **172.9** | **2,764** | **2,848** | **2,621** |
| vLLM 0.33.0 | NVFP4 | MTP ³ | 28-39 | 72.9 | 150.3 | 1,797 | 2,381 | 1,663 |

#### 2x DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | UD-Q4_K_XL GGUF | MTP ⁴ | **55-70** | **112.6** | **216.9** | **2,933** | **2,940** | **2,758** |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | none ⁵ | 23-26 | 47.4 | 75.0 | 1,066 | 1,064 | 1,014 |
| Legion | NVFP4 | MTP ⁴ | **46-61** | **125.4** | **265.3** | **3,611** | **3,689** | **3,590** |
| vLLM 0.33.0 | NVFP4 | MTP ⁶ | 43-58 | 116.8 | 248.5 | 3,174 | 3,257 | 3,135 |

#### AC922, 2x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | UD-Q4_K_XL GGUF | MTP ⁷ | **70-90** | **86.4** | 88.5 | **2,789** | 4,094 | 4,302 |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | MTP ⁸ | 11-13 | 7.3 | — | 120 | — | — |

#### AC922, 4x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | UD-Q4_K_XL GGUF | MTP ⁷ | **79-101** | 118.6 | 136.2 | 4,370 | 6,316 | 8,050 |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | MTP ⁸ | 6-9 | — | — | — | — | — |

#### RTX 4090 gaming PC

| RAM | Engine | Weights | Drafting | Decode, 1 user | Prefill 8K | 32K |
|---|---|---|---|--:|--:|--:|
| 128 GB DDR5-4800 | Legion | UD-Q4_K_XL GGUF | MTP ¹⁷ | **66-70** | **3,258** | **5,322** |
| 128 GB DDR5-4800 | Strata v0.2.13.1 | UD-Q4_K_XL GGUF | its own ¹⁸ | 61-64 | 2,788 | 5,245 |
| 64 GB DDR5-4800 | Legion | UD-Q4_K_XL GGUF | none ¹⁷ | **50-53** | **2,460** | **3,430** |
| 64 GB DDR5-4800 | Strata v0.2.13.1 | UD-Q4_K_XL GGUF | its own ¹⁸ | 38-44 | 1,377 | 2,109 |
| 32 GB DDR5-4800 | Legion | UD-Q4_K_XL GGUF | none ¹⁷ | **30-31** | **1,458** | **1,353** |
| 32 GB DDR5-4800 | Strata v0.2.13.1 | UD-Q4_K_XL GGUF | its own ¹⁸ | 16-21 | 616 | 836 |

### Qwen3.8-27B

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | MTP ⁹ | **23-40** | **80.1** | **121.7** | **880** | **822** | 652 |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | MTP n=3 | 22-31 | 61.4 | 108.3 | 821 | 795 | — |
| Legion | [NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | DFlash 2 ⁹ | **23-51** | **97.0** | **235.2** | **2,697** | **2,309** | 1,438 |
| vLLM 0.33.0 | NVFP4 | DFlash 2 | 20-45 | 84.2 | 193.1 | 2,548 | 2,140 | — |

#### 2x DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | NVFP4 | DFlash 2 ¹⁹ | **38-82** | **141.0** | **302.2** | **3,393** | **3,159** | — |
| vLLM 0.33.0 | NVFP4 | DFlash 2 ⁶ | 38-76 | 125.6 | 248.0 | 2,913 | 2,757 | — |

#### AC922, 2x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | UD-Q4_K_XL GGUF | MTP ⁹ | 58-79 | **122.1** | **194.6** | **1,375** | **1,023** | **509** |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | MTP n=3 | 63-85 | 105.4 | 148.6 | 807 | 732 | 500 |

### Gemma 4 31B

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [QAT UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF) | MTP ⁹ | **23-49** | **93.5** | **250.5** | **1,306** | **1,122** | 738 |
| llama.cpp b12062 | QAT UD-Q4_K_XL GGUF | MTP n=3 | 24-36 | 65.1 | 213.9 | 773 | 671 | — |
| Legion | [NVFP4](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4) | DFlash 2 ¹⁰ | **22-39** | **83.9** | **252.4** | **2,041** | **1,630** | 907 |
| vLLM 0.33.0 | NVFP4 | DFlash 2 | 18-35 | 77.5 | 244.3 | 1,795 | 1,029 | — |

#### 2x DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | QAT UD-Q4_K_XL GGUF | MTP ¹¹ | 41-73 | 132.5 | 337.1 | 1,608 | 1,479 | 1,081 |
| Legion | NVFP4 | DFlash 2 ¹⁹ | **38-68** | **135.8** | **390.4** | **2,992** | **2,568** | — |
| vLLM 0.33.0 | NVFP4 | DFlash 2 ⁶ | 35-60 | 124.2 | 290.1 | 2,381 | 1,612 | — |

#### AC922, 2x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | QAT UD-Q4_K_XL GGUF | MTP ¹² | 64-106 | **141.1** | **247.2** | **1,000** | **799** | **441** |
| llama.cpp b12062 | QAT UD-Q4_K_XL GGUF | MTP n=3 | 75-102 | 129.1 | 196.4 | 774 | 489 | 288 |

### GLM-5.3-Flash Maya-S v2 IQ2_XXS

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) | MTP k=2 ⁹ | 24-29 | **42.5** | **69.3** | **689** | **633** | **498** |
| llama.cpp b12062 | GGUF | MTP n=2 | 25-27 | 39.4 | 58.6 | 331 | 313 | — ¹⁶ |

#### AC922, 4x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | GGUF | MTP k=2 ¹³ | **61-68** | **71.4** | **84.0** | **1,299** | **1,302** | **1,205** |
| Project Maya 1.1.51 | GGUF | MTP ¹⁴ | 53-63 | 52.2 | — | 859 | 1,214 | — |

### GLM-5.3-Flash UD-Q4_K_XL

#### AC922, 4x V100

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | MTP k=2 ¹³ | **39-44** | **42.7** | 55.4 | **1,198** | **1,171** | 1,120 |
| llama.cpp b12062 | UD-Q4_K_XL GGUF | MTP n=2 ¹⁵ | 3-4 | 3.4 | — | 25 | — | — |

### Qwen4-35B-A3B

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | none ²³ | 38-39 | 112.6 | 266.8 | 4,525 | 4,603 | 4,264 |
| vLLM 0.35.0rc1 ²⁴ | NVFP4 | none | 40-41 | 120.3 | 283.1 | 4,606 | 4,859 | 5,324 |
| Legion | NVFP4 | MTP ²⁵ | **57-70** | **144.6** | 299.4 | 4,397 | **4,504** | 4,181 |
| Legion | NVFP4 | DFlash 2 ²⁸ | **62-106** | **139.6** | 298.1 | 4,437 | **4,549** | 4,229 |
| vLLM 0.35.0rc1 ²⁴ | NVFP4 | MTP n=2 | 54-66 | 132.1 | 310.7 | 4,771 | 4,161 | 4,685 |
| Legion | [Q5_K_M GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | none ²⁷ | **54-55** | **116.8** | **224.2** | **3,146** | **3,154** | **2,963** |
| llama.cpp b12062 | Q5_K_M GGUF | none ²⁷ | 51-53 | 105.2 | 177.6 | 2,119 | 2,051 | 1,853 |
| Legion | Q5_K_M GGUF | MTP ²⁷ | **58-75** | **130.8** | **224.5** | **3,099** | **3,111** | **2,924** |
| llama.cpp b12062 | Q5_K_M GGUF | MTP n=3 ²⁷ | 46-63 | 109.6 | 189.5 | 1,892 | 1,855 | 1,678 |

Long context on the same DGX Spark, one request each, no drafting ²⁶:

| Engine | Weights | Decode at 128K | 262K | 524K | 1M | Prefill 128K | 262K | 524K | 1M |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Legion | NVFP4 | 34.5 | 33.2 | 31.1 | 28.0 | 3,997 | 3,653 | 2,913 | 2,123 |
| vLLM 0.35.0rc1 ²⁴ | NVFP4 | 39.3 | 38.5 | 37.4 | 35.4 | 5,527 | 5,178 | 4,435 | 3,020 |

#### RTX 4090 gaming PC

| RAM | Engine | Weights | Drafting | Decode, 1 user | Prefill 8K | 32K |
|---|---|---|---|--:|--:|--:|
| ~120 GB DDR5-4800 | Legion | Q5_K_M GGUF | MTP ²² | 176-224 | 7,482 | 7,764 |

### Muse Glimmer 30B

#### DGX Spark

| Engine | Weights | Drafting | Decode, 1 user | 4 users | 16 users | Prefill 8K | 32K | 123K |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Legion | [UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF) | none | 13.0 | 50.8 | 157.4 | 927 | 890 | 776 ²⁰ |
| Legion | UD-Q4_K_XL GGUF | DFlash ²¹ | 17-24 | 51.9 | 138.4 | 927 | 896 | 780 |

¹ No drafting: llama.cpp b12062 aborts with the MTP drafter on this model. 123K did not finish in 20 minutes.

² The checkpoint's own MTP head, with the output-moving opt-ins `--spec-gate-cost-model off`, `--nvfp4-expert-rows-bf16` and `--hc-bf16` (see the run command; decode from a 2026-11-12 run, prefill rerun on 2026-11-26; on 2026-11-12, prefill without the last two: 2,146, 2,205, 2,071).

³ A local patch maps the FP8 n-gram table from disk; stock vLLM does not fit it in memory (see the run command).

⁴ Tensor parallel over one QSFP link.

⁵ RPC backend (layer split). No drafting, as in ¹.

⁶ Tensor parallel over one QSFP link, with CUDA graphs (see the run command).

⁷ Opt-in speed flags, see the run command.

⁸ The weights do not fit the GPUs, so part runs from host memory. Empty cells did not finish in 20 minutes.

⁹ Output-moving opt-in flags, see the run command.

¹⁰ Output-moving opt-in flags, see the run command (without them: 18-33, 70.2, 154.3, 897, 710, 587).

¹¹ Tensor parallel over one QSFP link.

¹² 16 sequences of 262,144 tokens each (llama.cpp: 262,144 in all); the cache is in host memory. Output-moving opt-in flags at 8 or more users, see the run command.

¹³ 16 sequences, 131072 context. Output-moving opt-in flags past 8 users (`--glm-decode-mv`, `--spec-gate-cost-model off`), see the run command.

¹⁴ One sequence (`--parallel 1`, Maya's default): 4 users are answered one at a time. Its `--parallel 4` fails on 16 GB V100s.

¹⁵ The weights do not fit the GPUs and run from unified memory; `-sm tensor` does not support GLM, so the layers are split. 32K prefill did not finish in 20 minutes; 16 users and 123K were not run.

¹⁶ The 123K request (about 86K GLM tokens) does not fit the run command's 64K context (`-c 65536`, shared by 16 sequences).

¹⁷ One RTX 4090 (24 GB, PCIe 4.0, a desktop session using 1.3-1.6 GB of it), a Ryzen 9 7950X3D and DDR5-4800 RAM. The experts that do not fit
VRAM stay in RAM, and the CPU computes part of the RAM misses with the GPU's bits (same output; `--cpu-expert-share auto`,
the default on x86 with one GPU). 4 sequences (`--max-seqs 4`). 128 GB with MTP drafting (`--spec mtp --spec-k 1`, the head's
own GGUF; same greedy chats as without it). 64 and 32 GB: the same PC under a memory limit with no swap, no
drafting. Decode is three single-user chats
right after the load, not the fixed benchmark prompts; prefill is one request each, tok/s to the first token. 4 and
16 users and 123K were not measured.

¹⁸ Strata's own speculative decoding (`--spec 4`) and int8 KV; its output differs from Legion's. 64 and 32 GB with
`--resident-budget-gib 40` and `8` (see the run command).

¹⁹ Tensor parallel over one QSFP link, with output-moving opt-in flags (see the run command). 123K was not measured
for either engine: the prompt takes both Sparks above 80 C within a minute.

²⁰ The 123K prompt is 126,094 Muse tokens (8K: 8,466, 32K: 33,672). One round of the deterministic client; no
llama.cpp row yet.

²¹ The repo's own DFlash drafter, `dflash-kquant.gguf` (see the run command). Greedy text can differ from the row
without drafting at near ties (the verify steps run the batched matmuls). 16 users are faster without it.

²² One RTX 4090 (24 GB, no desktop session on it for this run; with one, ~7,800 slots) in a container with 11 threads of a Ryzen 9 7950X3D and ~120 GB of RAM. Dense weights, KV and ~8,300 of the 10,496 expert slots in VRAM, the rest of the experts in pinned RAM, the n-gram table in RAM (all automatic). The file's own MTP layer (`--spec mtp`, drafting with a 4-bit copy of the first 65,536 output-head rows), 4 sequences (`--max-seqs 4`). Decode is three single-user chats with thinking off (2026-12-12, the docs command); prefill one request each, tok/s to the first token. No other engine measured yet.

²³ This section's client, the same for both engines (16 sequences, prefix caching off, thinking off): 1 user is three
greedy chats of 384 tokens, 4 and 16 users the total over two rounds of 256-token essays, prefill one request each of
8,253, 32,730 and 122,217 tokens, tok/s to the first token, all from the same server run. Legion measured 2026-12-11
(the median of three servers per row, the n-gram table in RAM with `--ngram-ram all` since the test box reads the model
over NFS); vLLM 2026-12-06.

²⁴ vLLM nightly 0.35.0rc1.dev329+gca91696c6: 0.34.0 does not have this checkpoint's architecture. MTP with 2 draft
tokens (mean accepted length about 2.0).

²⁵ The checkpoint's own MTP head, `--spec mtp` with its default adaptive draft depth (see the run command): mean
accepted length 2.3 at 1 user, 1.9-2.0 at 4 users and 1.8-2.0 at 16 users (on one GB10 it keeps drafting at 16
users); prefill costs 2-3% with the head loaded (its prompt take-in). Greedy text differs from the row without
drafting, and from run to run, since the depth follows measured step times. With `--deterministic --spec-k 3`
instead (fixed depth, text repeats; 2026-12-09): 55-63, 130.7, 269.5, 3,752, 4,275, 3,971 (8K includes
`--deterministic`'s ~200 ms admission hold), accepted length 2.3 / 2.0 / 2.0.

²⁶ 2026-12-07, `--ctx-size 1048576` (vLLM `--max-model-len 1048576`), one request at a time. The prompt is text from four
public-domain novels with a passphrase inserted at 40-60% depth and a question about it at the end; 256 tokens out.
Decode is the 255 tokens after the first, at that depth; prefill is the prompt tokens over the time to the first token.
Prompts of 130,984, 261,985, 524,003 and about 1,039,500 tokens (vLLM's run: 130,983 to 1,039,982, a slightly different
copy of the text). Both engines answered with the passphrase at every length.

²⁷ `Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf`, MTP layer in the file. Measured with the client of the llama.cpp rows, not
²³'s: three greedy chats of 512 tokens (server-reported decode), 4 and 16 users 256 tokens each with `ignore_eos` (total
tok/s), prefill one request each of 8,037, 32,001 and 119,729 tokens. Legion MTP is `--spec mtp` (adaptive, as ²⁵):
accepted length 1.7-2.3 at 1 user and 2.1 at 4 users, no drafting at 16 users; with `--deterministic --spec-k 3`: 52-65,
110.7, 241.0, 2,900, 3,063, 2,908. llama.cpp drafts with the file's own MTP layer (`--spec-type draft-mtp`, 29-53% of
drafts accepted). Legion 2026-12-09 (one server without drafting, the mean of two with MTP), llama.cpp 2026-12-07
(two servers each).

²⁸ [RadixArk's DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (5 layers, blocks of 8),
`--spec dflash` with the default adaptive depth (see the run command), 2026-12-11, this section's client. On one GB10
the drafter scores its drafts with a 4-bit copy of the BF16 output head and keeps drafting past 8 users where the
depth policy finds it pays (#1373, qwen4exp targets' defaults). Mean accepted length 3.2-3.3 at 1 user (up to 7
drafts), 2.0-2.1 at 4 and 16 users. Greedy text differs from the row without drafting after 200-250 characters (the verify
steps round differently) and is the same with the adaptive depth, and (measured before #1373) `--deterministic` and
`--deterministic --spec-k 3`. vLLM cannot run this drafter for this model yet.

Measured 2026-10-20 to 2026-12-11. Each new speed record is added here.

## Roadmap

**Models.**

- **DeepSeek4.1-Flash.** Tuned decode and prefill on the AC922 and the DGX Spark (today it serves
  from GGUF but is not tuned yet), its FP8/MXFP4 safetensors as shipped, and a two-Spark setup.

**Hardware**, after the AC922 and the DGX Spark, in this order:

1. **Gaming PCs with MoE streaming** (started: the RTX 4090 rows above). RTX 30/40/50 cards with 16-32 GB of
   VRAM on PCIe. MoE models much larger than VRAM: the hot experts stay cached in VRAM, the rest are read from host
   RAM or straight from an NVMe SSD, and the next layers' experts are prefetched while the current layer runs.
2. **Grace Hopper (GH200).** H100/H200 behind NVLink-C2C to the Grace CPU, unified memory like the
   AC922 and the Spark but much faster, so host-resident experts cost far less.
3. **Grace Blackwell (GB200 / GB300).** Blackwell GPUs with Grace over NVLink-C2C, native NVFP4
   tensor cores, and several GPUs in one NVLink domain for tensor and expert parallelism.

## Run commands

The exact `legion serve` command behind every row of the tables, and how it was measured ([docs/run](docs/run/README.md)):

**llama.cpp, vLLM and Project Maya:** [the commands behind their rows](docs/run/other-engines.md), model by model, next to Legion's.

**DGX Spark**

- [Qwen3.8-Flash-Next UD-Q4_K_XL, 2x Spark (tensor parallel)](docs/run/spark/qwen38-flash-next-ud-q4-k-xl-2x-tp.md)
- [Qwen3.8-Flash-Next UD-Q4_K_XL, 1x Spark](docs/run/spark/qwen38-flash-next-ud-q4-k-xl-1x.md)
- [Qwen3.8-Flash-Next NVFP4, 1x Spark](docs/run/spark/qwen38-flash-next-nvfp4-1x.md)
- [Qwen3.8-Flash-Next NVFP4, 2x Spark (tensor parallel)](docs/run/spark/qwen38-flash-next-nvfp4-2x-tp.md)
- [GLM-5.3-Flash Maya-S v2 (IQ2_XXS), 1x Spark](docs/run/spark/glm-53-flash-maya-s-v2-iq2-xxs-1x.md)
- [Qwen3.8-27B UD-Q4_K_XL, 1x Spark](docs/run/spark/qwen38-27b-ud-q4-k-xl-1x.md)
- [Qwen3.8-27B NVFP4, 1x Spark](docs/run/spark/qwen38-27b-nvfp4-1x.md)
- [Qwen3.8-27B NVFP4, 2x Spark (tensor parallel)](docs/run/spark/qwen38-27b-nvfp4-2x-tp.md)
- [Gemma 4 31B QAT UD-Q4_K_XL, 2x Spark (tensor parallel)](docs/run/spark/gemma-4-31b-qat-ud-q4-k-xl-2x-tp.md)
- [Gemma 4 31B QAT UD-Q4_K_XL, 1x Spark](docs/run/spark/gemma-4-31b-qat-ud-q4-k-xl-1x.md)
- [Gemma 4 31B NVFP4 (RedHatAI), 1x Spark](docs/run/spark/gemma-4-31b-nvfp4-1x.md)
- [Gemma 4 31B NVFP4 (RedHatAI), 2x Spark (tensor parallel)](docs/run/spark/gemma-4-31b-nvfp4-2x-tp.md)
- [Inkling-2-Mini UD-Q4_K_XL and NVFP4, 1x Spark](docs/run/spark/inkling-2-mini-1x.md)
- [Muse Glimmer 30B UD-Q4_K_XL, 1x Spark](docs/run/spark/muse-glimmer-1x.md)
- [Qwen4-35B-A3B NVFP4 (RadixArk), 1x Spark](docs/run/spark/qwen4-35b-a3b-nvfp4-1x.md)
- [Qwen4-35B-A3B Q5_K_M, 1x Spark](docs/run/spark/qwen4-35b-a3b-q5-k-m-1x.md)

**IBM AC922**

- [Qwen3.8-Flash-Next UD-Q4_K_XL, 4x V100 SXM2 16 GB](docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md)
- [Qwen3.8-Flash-Next UD-Q4_K_XL, 2x V100 SXM2 16 GB](docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-2x.md)
- [GLM-5.3-Flash Maya-S v2 (IQ2_XXS), 4x V100 SXM2 16 GB](docs/run/ac922/glm-53-flash-maya-s-v2-iq2-xxs-4x.md)
- [GLM-5.3-Flash UD-Q4_K_XL, 4x V100 SXM2 16 GB](docs/run/ac922/glm-53-flash-ud-q4-k-xl-4x.md)
- [Gemma 4 31B QAT UD-Q4_K_XL, 2x V100 SXM2 16 GB](docs/run/ac922/gemma-4-31b-qat-ud-q4-k-xl-2x.md)
- [Qwen3.8-27B UD-Q4_K_XL, 2x V100 SXM2 16 GB](docs/run/ac922/qwen38-27b-ud-q4-k-xl-2x.md)

**Gaming PCs**

- [Qwen3.8-Flash-Next UD-Q4_K_XL, RTX 4090 + Ryzen 9 7950X3D, 128 / 64 / 32 GB DDR5-4800](docs/run/gaming-pc/qwen38-flash-next-ud-q4-k-xl-rtx4090.md)
- [Qwen4-35B-A3B Q5_K_M, RTX 4090 + Ryzen 9 7950X3D](docs/run/gaming-pc/qwen4-35b-a3b-q5-k-m-rtx4090.md)

## Build

```sh
git clone --recursive https://github.com/eelgaev/Legion.git
cd Legion
cargo build --release                          # CPU ggml
CMAKE_CUDA_ARCHITECTURES=121 cargo build --release --features cuda  # GB10; 120 = RTX 50, 70 = V100
```

Requirements: Rust (the version pinned in `rust-toolchain.toml`), cmake, a C/C++ compiler, and libclang (for bindgen); CUDA builds require nvcc. V100 (sm_70) builds need CUDA 12.x (12.2+): CUDA 13 dropped sm_70.

## Run

```sh
legion serve --port 8090                       # mock engine (no model)
legion serve --model <model.gguf|hf-dir> --device cuda --gpus 2 --port 8090   # layers split over 2 GPUs
legion serve --model <model.gguf|hf-dir> --device cuda --tp 2 --port 8090     # tensor parallel over 2 GPUs (dense models)
legion gguf inspect model.gguf
legion bench --url http://localhost:8090 --concurrency 1,8,32 # benchmark a server
legion st inspect <file|dir>                  # inspect safetensors files/checkpoints
legion completions bash > ~/.local/share/bash-completion/completions/legion
legion completions fish > ~/.config/fish/completions/legion.fish
```

Without `--device`, `legion serve` and `legion run` use CUDA when the binary was built with `--features cuda` and a CUDA GPU is present, else the CPU; the startup log says which one it picked.

**Web UI:** accessible at [http://localhost:8090/](http://localhost:8090/) after `legion serve`.
Features:
- conversation sidebar with search, rename and delete (stored in the browser's IndexedDB)
- markdown with highlighted code blocks and a copy button
- collapsible thinking block and per-reply stats (tokens, time to first token, tokens/s)
- settings dialog (system prompt, sampling parameters, custom JSON, model, theme, API key)
- stop, edit, regenerate, copy and delete for messages
Use `--no-webui` to turn it off.
Conversations are stored only in the browser (IndexedDB).

**Auth:** `legion serve --api-key KEY` (or `LEGION_API_KEY`); clients send `Authorization: Bearer KEY` or `x-api-key: KEY`.

**HTTPS:** provide both a PEM certificate chain and a PKCS#8 or RSA private key. For example:

```sh
legion serve --api-key KEY --tls-cert cert.pem --tls-key key.pem
```

The equivalent environment variables are `LEGION_TLS_CERT` and `LEGION_TLS_KEY`.

## Docs

- [docs/run](docs/run/README.md): the command lines behind the performance tables, one page per model and machine (DGX Spark, IBM AC922, gaming PCs)
- [docs/ac922.md](docs/ac922.md): running on the IBM AC922: RHEL 8, NVLink 2.0, the kernel and driver it needs (550.54.15, the power9-nvidia-nvlink2 patches), gcc-toolset-12, build and run
- [docs/serving.md](docs/serving.md): guide to running the server and connecting clients
- [docs/clients.md](docs/clients.md): curl, open-webui, openai-python, anthropic-python and Claude Code against `legion serve`
- [docs/tuning-integrated-gpus.md](docs/tuning-integrated-gpus.md): speculative-decoding settings for the DGX Spark (GB10), with measurements and recommended command lines
- [docs/tuning-multi-gpu-prefill.md](docs/tuning-multi-gpu-prefill.md): long prompts over several discrete GPUs: where a pipeline round's time goes, the layer split and chunk-size settings, with measurements
- [docs/api.md](docs/api.md): HTTP API request fields and response examples
- [docs/architecture.md](docs/architecture.md): module map, request flow, where the engine plugs in
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute: the checks a PR must pass, the code rules (Rust only, byte-identical defaults), AI-assisted work
