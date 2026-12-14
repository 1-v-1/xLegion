#!/usr/bin/env python3
"""A tiny random Kimi-K3 checkpoint in the layout of RedHatAI/Kimi-K3-NVFP4, for Legion's tests.

numpy only (run it as `python3 -I`). The routed experts are compressed-tensors NVFP4 as
llm-compressor writes them (`weight_packed` U8 E2M1 pairs, the low nibble the even element;
`weight_scale` F8_E4M3 per 16 values; `weight_global_scale` and `input_global_scale` F32 [1],
a value being `e2m1 · weight_scale / weight_global_scale`), everything else BF16 except
`A_log` (F32, one per channel of a head), `dt_bias`, the short convs, `o_norm` and the
router's selection bias (F32), as in the released checkpoint. Four layers: KDA with the dense
MLP, then MLA, KDA and MLA with the latent MoE (8 experts, top 4, two shared), attention
residual blocks of 2 layers. The tokenizer files (`tiktoken.model`, `tokenizer_config.json`)
are copied from --tokenizer, a Kimi-K3 snapshot (any of the tiny ones).

    make_tiny.py --tokenizer DIR --out DIR [--seed N]
"""

import argparse
import json
import os
import shutil
import struct

import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def e4m3_values():
    v = np.zeros(127, dtype=np.float32)  # the non-negative finite codes 0..126
    for b in range(127):
        e, m = b >> 3, b & 7
        v[b] = m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
    return v


E4M3 = e4m3_values()


def bf16_bytes(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u.tobytes()


def nvfp4(w):
    """compressed-tensors NVFP4 of `w` `[rows, k]`: (packed U8, E4M3 scale codes, global)."""
    rows, k = w.shape
    amax = float(np.abs(w).max())
    glob = np.float32(448.0 * 6.0 / amax)
    blocks = w.reshape(rows, k // 16, 16)
    want = np.abs(blocks).max(axis=-1) / 6.0 * glob  # each block's scale, times the global
    codes = np.abs(want[..., None] - E4M3[None, None, :]).argmin(axis=-1).astype(np.uint8)
    scale = E4M3[codes]
    x = blocks * glob / np.maximum(scale, 1e-30)[..., None]
    mag = np.abs(x[..., None] - np.where(x[..., None] < 0, -E2M1, E2M1)).argmin(axis=-1)
    nib = (mag | np.where(x < 0, 8, 0)).astype(np.uint8).reshape(rows, k)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed, codes, glob


class Writer:
    def __init__(self):
        self.tensors = []

    def add(self, name, dtype, shape, data):
        self.tensors.append((name, dtype, list(shape), data))

    def bf16(self, name, x):
        self.add(name, "BF16", x.shape, bf16_bytes(x))

    def f32(self, name, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.add(name, "F32", x.shape, x.tobytes())

    def save(self, path):
        header, off = {}, 0
        for name, dt, shape, data in self.tensors:
            header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
            off += len(data)
        header["__metadata__"] = {"format": "pt"}
        h = json.dumps(header, separators=(",", ":")).encode()
        h += b" " * (-len(h) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(h)))
            f.write(h)
            for _, _, _, data in self.tensors:
                f.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1223)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    e, vocab = 64, 163840
    n_layer, kda_layers, mla_layers = 4, [1, 3], [2, 4]
    kda_h, kda_d = 2, 128
    c = kda_h * kda_d
    n_head, q_lora, kv_lora, nope, rot, vd = 2, 64, 512, 128, 64, 128
    n_exp, top_k, latent, moe_ff, n_shared, dense_ff = 8, 4, 128, 128, 2, 128

    def lin(out, inp, std=None):
        return rng.normal(0.0, std if std else inp ** -0.5, (out, inp)).astype(np.float32)

    def norm(n):
        return (1.0 + 0.1 * rng.normal(size=n)).astype(np.float32)

    w = Writer()
    p = "language_model.model."
    w.bf16(p + "embed_tokens.weight", rng.normal(0.0, 1.0, (vocab, e)))
    w.bf16("language_model.lm_head.weight", lin(vocab, e, 0.5))
    w.bf16(p + "norm.weight", norm(e))
    w.bf16(p + "output_attn_res_norm.weight", norm(e))
    w.bf16(p + "output_attn_res_proj.weight", lin(1, e, 0.5))
    for il in range(n_layer):
        lp = f"{p}layers.{il}."
        for r in ("self_attention_res", "mlp_res"):
            w.bf16(lp + r + "_norm.weight", norm(e))
            w.bf16(lp + r + "_proj.weight", lin(1, e, 0.5))
        w.bf16(lp + "input_layernorm.weight", norm(e))
        w.bf16(lp + "post_attention_layernorm.weight", norm(e))
        a_ = lp + "self_attn."
        if il + 1 in kda_layers:
            for x in ("q", "k", "v"):
                w.bf16(a_ + f"{x}_proj.weight", lin(c, e))
                w.f32(a_ + f"{x}_conv1d.weight", rng.normal(0.0, 0.5, (c, 1, 4)))
            w.f32(a_ + "A_log", np.log(rng.uniform(1.0, 16.0, kda_d)))
            w.f32(a_ + "dt_bias", rng.normal(0.0, 1.0, c))
            w.bf16(a_ + "f_a_proj.weight", lin(kda_d, e))
            w.bf16(a_ + "f_b_proj.weight", lin(c, kda_d))
            w.bf16(a_ + "b_proj.weight", lin(kda_h, e))
            w.bf16(a_ + "g_proj.weight", lin(c, e))
            w.f32(a_ + "o_norm.weight", norm(kda_d))
            w.bf16(a_ + "o_proj.weight", lin(e, c))
        else:
            w.bf16(a_ + "q_a_proj.weight", lin(q_lora, e))
            w.bf16(a_ + "q_a_layernorm.weight", norm(q_lora))
            w.bf16(a_ + "q_b_proj.weight", lin(n_head * (nope + rot), q_lora))
            w.bf16(a_ + "kv_a_proj_with_mqa.weight", lin(kv_lora + rot, e))
            w.bf16(a_ + "kv_a_layernorm.weight", norm(kv_lora))
            w.bf16(a_ + "kv_b_proj.weight", lin(n_head * (nope + vd), kv_lora))
            w.bf16(a_ + "g_proj.weight", lin(n_head * vd, e))
            w.bf16(a_ + "o_proj.weight", lin(e, n_head * vd))
        if il == 0:
            m = lp + "mlp."
            w.bf16(m + "gate_proj.weight", lin(dense_ff, e))
            w.bf16(m + "up_proj.weight", lin(dense_ff, e))
            w.bf16(m + "down_proj.weight", lin(e, dense_ff))
            continue
        m = lp + "block_sparse_moe."
        w.bf16(m + "gate.weight", lin(n_exp, e))
        w.f32(m + "gate.e_score_correction_bias", rng.normal(0.0, 0.1, n_exp))
        w.bf16(m + "routed_expert_down_proj.weight", lin(latent, e))
        w.bf16(m + "routed_expert_norm.weight", norm(latent))
        w.bf16(m + "routed_expert_up_proj.weight", lin(e, latent))
        sh = moe_ff * n_shared
        w.bf16(m + "shared_experts.gate_proj.weight", lin(sh, e))
        w.bf16(m + "shared_experts.up_proj.weight", lin(sh, e))
        w.bf16(m + "shared_experts.down_proj.weight", lin(e, sh))
        for x in range(n_exp):
            for name, (out, inp) in (("w1", (moe_ff, latent)), ("w3", (moe_ff, latent)),
                                     ("w2", (latent, moe_ff))):
                b = f"{m}experts.{x}.{name}."
                packed, scale, glob = nvfp4(lin(out, inp))
                w.add(b + "weight_packed", "U8", packed.shape, packed.tobytes())
                w.add(b + "weight_scale", "F8_E4M3", scale.shape, scale.tobytes())
                w.f32(b + "weight_global_scale", np.array([glob]))
                w.f32(b + "input_global_scale", np.array([rng.uniform(100.0, 1000.0)]))

    os.makedirs(a.out, exist_ok=True)
    w.save(os.path.join(a.out, "model.safetensors"))
    for f in ("tiktoken.model", "tokenizer_config.json"):
        shutil.copyfile(os.path.join(a.tokenizer, f), os.path.join(a.out, f))
    group = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 16,
             "strategy": "tensor_group", "scale_dtype": "torch.float8_e4m3fn"}
    text = {
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"],
        "vocab_size": vocab, "hidden_size": e, "num_hidden_layers": n_layer,
        "intermediate_size": dense_ff, "rms_norm_eps": 1e-5, "hidden_act": "situ",
        "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
        "attn_res_block_size": 2, "bos_token_id": 163584, "eos_token_id": 163586,
        "pad_token_id": 163839, "tie_word_embeddings": False, "max_position_embeddings": 4096,
        "num_attention_heads": n_head, "num_key_value_heads": n_head, "head_dim": 1,
        "q_lora_rank": q_lora, "kv_lora_rank": kv_lora, "qk_nope_head_dim": nope,
        "qk_rope_head_dim": rot, "v_head_dim": vd, "mla_use_nope": True,
        "mla_use_output_gate": True,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "linear_attn_config": {"full_attn_layers": mla_layers, "kda_layers": kda_layers,
                               "gate_lower_bound": -5.0, "head_dim": kda_d, "num_heads": kda_h,
                               "short_conv_kernel_size": 4, "use_full_rank_gate": True},
        "num_experts": n_exp, "num_experts_per_token": top_k, "moe_intermediate_size": moe_ff,
        "routed_expert_hidden_size": latent, "latent_moe_use_norm": True,
        "num_shared_experts": n_shared, "first_k_dense_replace": 1, "moe_layer_freq": 1,
        "moe_renormalize": True, "moe_router_activation_func": "sigmoid",
        "routed_scaling_factor": 1.0, "num_expert_group": 1, "topk_group": 1,
        "topk_method": "noaux_tc", "num_nextn_predict_layers": 0,
    }
    cfg = {
        "model_type": "kimi_k3", "architectures": ["KimiK3ForConditionalGeneration"],
        "bos_token_id": 163584, "eos_token_id": 163586, "pad_token_id": 163839,
        "tie_word_embeddings": False, "text_config": text,
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
            "config_groups": {"group_0": {
                "format": "nvfp4-pack-quantized", "targets": ["re:.*block_sparse_moe.*"],
                "weights": dict(group, dynamic=False, observer="memoryless_minmax"),
                "input_activations": dict(group, dynamic="local", observer="static_minmax"),
            }},
            "ignore": ["re:.*self_attn.*", "re:.*block_sparse_moe.gate$",
                       "re:.*shared_experts.*", "re:.*routed_expert.*", "re:.*mlp\\..*",
                       "language_model.lm_head"],
        },
    }
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
