#!/usr/bin/env python3
"""Reference log-probabilities of a Kimi-K3 text checkpoint (small ones), for Legion's kimik3.

numpy only (run it as `python3 -I`): the safetensors are read here, every weight widened to F32
and every activation kept in F32. The forward is written after Moonshot's
`modeling_kimi_linear.py` (read as a spec, not copied): KDA layers (short convs, the
lower-bounded per-channel decay, the gated delta rule with l2-normed q and k, the sigmoid-gated
output norm), MLA without RoPE and with a sigmoid output gate, attention residuals over blocks,
a dense SITU MLP in the first layers and the latent MoE after them (sigmoid router with a
selection bias, renormalized top-k, down-projection, the experts, an RMS norm, up-projection,
shared experts on the input).

Expert layouts read: plain BF16/F16/F32 `weight`; compressed-tensors NVFP4 (`weight_packed`
E2M1 pairs, F8_E4M3 `weight_scale` per 16, `weight_global_scale` the value is divided by);
compressed-tensors MXFP4 (`weight_packed`, U8 E8M0 `weight_scale` per 32); and `F4` `weight`
with F8_E4M3 `weight_scale_inv` and `weight_scale_global` multipliers. The low nibble of a byte
is the even element. With --bf16-expert-inputs the 4-bit experts' inputs are rounded to BF16
first, as Legion's W4A16 NVFP4 matmuls take them; with --f16-kv the MLA layers' normed latents
and shared keys are rounded to F16, as Legion caches them.

    reference.py --ckpt DIR (--ids 1,2,3 | --text "hello there") [--force 4,5] [--steps N]
                 [--top K] [--bf16-expert-inputs] [--f16-kv] [--out FILE.json]

The sequence is the prompt, then `--force`'s tokens (another engine's picks, so a near tie
cannot fork the comparison), then greedy picks up to --steps outputs in all. For each output
position (the prompt's last, then one per output token but the last) it records the chosen id,
its log-probability, the --top best (id, log-probability) and the logits' standard deviation. --text encodes plain ASCII text with tiktoken.model's
ranks (a byte-level BPE over a simplified ASCII-only pre-split).
"""

import argparse
import base64
import json
import os
import re
import struct
import sys

import numpy as np

PREFIX = "language_model.model."

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def e4m3_table():
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 7
        if e == 15 and m == 7:
            t[b] = np.nan
        elif e == 0:
            t[b] = s * m / 8.0 * 2.0 ** -6
        else:
            t[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3 = e4m3_table()


class Ckpt:
    """The tensors of a safetensors checkpoint (one file or an index), as numpy arrays."""

    def __init__(self, d):
        self.dir = d
        index = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.where = {}
        for name in files:
            path = os.path.join(d, name)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
            for k, v in header.items():
                if k != "__metadata__":
                    self.where[k] = (data, v)

    def has(self, name):
        return name in self.where

    def raw(self, name):
        data, v = self.where[name]
        a, b = v["data_offsets"]
        buf = np.asarray(data[a:b])
        shape = v["shape"]
        dt = v["dtype"]
        if dt == "F32":
            return buf.view(np.float32).reshape(shape)
        if dt == "F16":
            return buf.view(np.float16).astype(np.float32).reshape(shape)
        if dt == "BF16":
            return (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F8_E4M3":
            return E4M3[buf].reshape(shape)
        if dt == "U8":
            return buf.reshape(shape)
        if dt == "F4":
            # Logical shape; two codes per byte, the low nibble first.
            codes = np.stack([buf & 0xF, buf >> 4], axis=-1).reshape(shape)
            return codes
        raise ValueError(f"{name}: dtype {dt}")

    def f(self, name):
        return self.raw(name).astype(np.float32)

    def linear(self, base):
        """`base`'s weight `[out, in]` in F32, dequantized if it is 4-bit; (weight, quantized)."""
        if self.has(base + ".weight_packed"):
            packed = self.raw(base + ".weight_packed")
            rows = packed.shape[0]
            codes = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(rows, -1)
            v = E2M1[codes]
            sc = self.raw(base + ".weight_scale")
            if self.where[base + ".weight_scale"][1]["dtype"] == "U8":
                # MXFP4: E8M0 per 32.
                s = np.exp2(sc.astype(np.float32) - 127.0)
                return v * np.repeat(s, 32, axis=1), True
            s = sc.astype(np.float32)
            g = self.f(base + ".weight_global_scale").reshape(-1)[0]
            return v * np.repeat(s, 16, axis=1) / g, True
        if self.has(base + ".weight_scale_inv"):
            v = E2M1[self.raw(base + ".weight")]
            s = self.f(base + ".weight_scale_inv")
            g = self.f(base + ".weight_scale_global").reshape(-1)[0]
            return v * np.repeat(s, 16, axis=1) * g, True
        return self.f(base + ".weight"), False


def bf16_round(x):
    """x rounded to BF16 (nearest even), as F32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def rms(x, w, eps):
    x = x.astype(np.float32)
    return w * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def situ(g, u, beta, lbeta):
    return beta * np.tanh(g / beta) * sigmoid(g) * (lbeta * np.tanh(u / lbeta))


class Model:
    def __init__(self, ckpt, bf16_expert_inputs=False, f16_kv=False):
        self.c = ckpt
        self.f16_kv = f16_kv
        with open(os.path.join(ckpt.dir, "config.json")) as f:
            cfg = json.load(f)
        self.cfg = cfg.get("text_config", cfg)
        t = self.cfg
        la = t["linear_attn_config"]
        self.n_layer = t["num_hidden_layers"]
        self.kda = [(i + 1) in la["kda_layers"] for i in range(self.n_layer)]
        self.kda_d = la["head_dim"]
        self.kda_h = la["num_heads"]
        self.lower = la["gate_lower_bound"]
        self.eps = t["rms_norm_eps"]
        self.mla_eps = 1e-6
        self.n_head = t["num_attention_heads"]
        self.nope = t["qk_nope_head_dim"]
        self.rot = t["qk_rope_head_dim"]
        self.v_dim = t["v_head_dim"]
        self.kv_lora = t["kv_lora_rank"]
        self.n_dense = t["first_k_dense_replace"]
        self.top_k = t["num_experts_per_token"]
        self.renorm = t.get("moe_renormalize", True)
        self.scaling = t.get("routed_scaling_factor", 1.0)
        self.beta = t.get("activation_situ_beta") or 1.0
        self.lbeta = t.get("activation_situ_linear_beta")
        self.block = t["attn_res_block_size"]
        self.bf16_in = bf16_expert_inputs
        p = "language_model.model." if ckpt.has("language_model.model.embed_tokens.weight") \
            else "model."
        self.p = p
        lm = p[: -len("model.")] + "lm_head.weight"
        # The first boolean of text_config then config, as the converter reads it.
        tied = next((c["tie_word_embeddings"] for c in (t, cfg)
                     if isinstance(c.get("tie_word_embeddings"), bool)), False)
        if not ckpt.has(lm) and not tied:
            raise SystemExit(f"no {lm} and tie_word_embeddings is not true")
        self.lm_head = ckpt.f(lm) if ckpt.has(lm) else ckpt.f(p + "embed_tokens.weight")
        self.embed = ckpt.f(p + "embed_tokens.weight")
        self.cache = {}

    def w(self, name):
        if name not in self.cache:
            self.cache[name] = self.c.f(self.p + name)
        return self.cache[name]

    def lin(self, name, x):
        if name not in self.cache:
            self.cache[name] = self.c.linear(self.p + name)
        w, quant = self.cache[name]
        if quant and self.bf16_in:
            x = bf16_round(x)
        return x @ w.T

    def mlp(self, pre, x):
        g = self.lin(pre + "gate_proj", x)
        u = self.lin(pre + "up_proj", x)
        return self.lin(pre + "down_proj", situ(g, u, self.beta, self.lbeta))

    def moe(self, il, x):
        pre = f"layers.{il}.block_sparse_moe."
        logits = x @ self.w(pre + "gate.weight").T
        scores = sigmoid(logits)
        choice = scores + self.w(pre + "gate.e_score_correction_bias")[None, :]
        n = x.shape[0]
        out = np.zeros((n, self.w(pre + "routed_expert_down_proj.weight").shape[0]),
                       dtype=np.float32)
        lat = self.lin(pre + "routed_expert_down_proj", x)
        for t in range(n):
            # Largest first; a stable sort breaks exact ties by the lower id.
            ids = np.argsort(-choice[t], kind="stable")[: self.top_k]
            wts = scores[t, ids]
            if self.top_k > 1 and self.renorm:
                wts = wts / (wts.sum() + 1e-20)
            wts = wts * self.scaling
            for e, wt in zip(ids, wts):
                ep = pre + f"experts.{e}."
                xe = lat[t: t + 1]
                g = self.lin(ep + "w1", xe)
                u = self.lin(ep + "w3", xe)
                out[t] += wt * self.lin(ep + "w2", situ(g, u, self.beta, self.lbeta))[0]
        y = rms(out, self.w(pre + "routed_expert_norm.weight"), self.eps)
        y = self.lin(pre + "routed_expert_up_proj", y)
        if self.c.has(self.p + pre + "shared_experts.gate_proj.weight") or \
                self.c.has(self.p + pre + "shared_experts.gate_proj.weight_packed"):
            y = y + self.mlp(pre + "shared_experts.", x)
        return y

    def kda_layer(self, il, x):
        pre = f"layers.{il}.self_attn."
        d, h = self.kda_d, self.kda_h
        n = x.shape[0]
        c = d * h

        def conv(name, y):
            w = self.w(pre + name + ".weight").reshape(c, -1)  # [c, kernel]
            kk = w.shape[1]
            pad = np.concatenate([np.zeros((kk - 1, c), np.float32), y], axis=0)
            out = np.zeros_like(y)
            for j in range(kk):
                out += pad[j: j + n] * w[:, j][None, :]
            return silu(out)

        q = conv("q_conv1d", self.lin(pre + "q_proj", x)).reshape(n, h, d)
        k = conv("k_conv1d", self.lin(pre + "k_proj", x)).reshape(n, h, d)
        v = conv("v_conv1d", self.lin(pre + "v_proj", x)).reshape(n, h, d)
        z = self.lin(pre + "f_b_proj", self.lin(pre + "f_a_proj", x)).reshape(n, h, d)
        a = np.exp(self.w(pre + "A_log").reshape(-1))
        if d == h:
            raise SystemExit(f"{pre}A_log: per head or per channel is ambiguous with {h} heads of {d}")
        a = a.reshape(1, 1, d) if a.size == d else np.repeat(a, d).reshape(1, h, d)
        dt = self.w(pre + "dt_bias").reshape(1, h, d)
        g = self.lower * sigmoid(a * (z + dt))  # log-decay per channel, in (lower, 0)
        beta = sigmoid(self.lin(pre + "b_proj", x))  # [n, h]

        def l2(y):
            return y / np.sqrt(np.sum(y * y, axis=-1, keepdims=True) + 1e-6)

        q = l2(q) * d ** -0.5
        k = l2(k)
        o = np.zeros((n, h, d), np.float32)
        for hd in range(h):
            s = np.zeros((d, d), np.float32)  # [key, value]
            for t in range(n):
                s = s * np.exp(g[t, hd])[:, None]
                kt = k[t, hd]
                delta = (v[t, hd] - kt @ s) * beta[t, hd]
                s = s + np.outer(kt, delta)
                o[t, hd] = q[t, hd] @ s
        gate = self.lin(pre + "g_proj", x).reshape(n, h, d)
        o = rms(o, self.w(pre + "o_norm.weight"), self.eps) * sigmoid(gate)
        return self.lin(pre + "o_proj", o.reshape(n, c))

    def mla_layer(self, il, x):
        pre = f"layers.{il}.self_attn."
        n = x.shape[0]
        h, nope, rot, vd, kvl = self.n_head, self.nope, self.rot, self.v_dim, self.kv_lora
        qa = rms(self.lin(pre + "q_a_proj", x), self.w(pre + "q_a_layernorm.weight"), self.mla_eps)
        q = self.lin(pre + "q_b_proj", qa).reshape(n, h, nope + rot)
        ckv = self.lin(pre + "kv_a_proj_with_mqa", x)
        lat, k_rot = ckv[:, :kvl], ckv[:, kvl:]
        lat = rms(lat, self.w(pre + "kv_a_layernorm.weight"), self.mla_eps)
        if self.f16_kv:
            lat = lat.astype(np.float16).astype(np.float32)
            k_rot = k_rot.astype(np.float16).astype(np.float32)
        kv = self.lin(pre + "kv_b_proj", lat).reshape(n, h, nope + vd)
        k_nope, val = kv[..., :nope], kv[..., nope:]
        key = np.concatenate([k_nope, np.broadcast_to(k_rot[:, None, :], (n, h, rot))], axis=-1)
        scale = (nope + rot) ** -0.5
        out = np.zeros((n, h, vd), np.float32)
        mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)
        for hd in range(h):
            sc = q[:, hd] @ key[:, hd].T * scale + mask
            sc = sc - sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            out[:, hd] = p @ val[:, hd]
        o = out.reshape(n, h * vd) * sigmoid(self.lin(pre + "g_proj", x))
        return self.lin(pre + "o_proj", o)

    def mix(self, prefix, blocks, base):
        vals = blocks + [prefix]
        w = (self.w(base + "_norm.weight") * self.w(base + "_proj.weight").reshape(-1))
        ks = [v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + self.eps) for v in vals]
        sc = np.stack([(kk * w).sum(-1) for kk in ks], axis=-1)  # [n, blocks + 1]
        sc = sc - sc.max(axis=-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=-1, keepdims=True)
        return sum(p[:, i: i + 1] * v for i, v in enumerate(vals))

    def forward(self, ids):
        """Logits `[n, vocab]` of every position."""
        hidden = self.embed[np.asarray(ids)]
        prefix, blocks = hidden, []
        for il in range(self.n_layer):
            lp = f"layers.{il}."
            h = self.mix(prefix, blocks, lp + "self_attention_res") if blocks else prefix
            if il % self.block == 0:
                blocks.append(prefix)
                prefix = None
            hn = rms(h, self.w(lp + "input_layernorm.weight"), self.eps)
            a = self.kda_layer(il, hn) if self.kda[il] else self.mla_layer(il, hn)
            prefix = a if prefix is None else prefix + a
            h = self.mix(prefix, blocks, lp + "mlp_res")
            hn = rms(h, self.w(lp + "post_attention_layernorm.weight"), self.eps)
            f = self.mlp(lp + "mlp.", hn) if il < self.n_dense else self.moe(il, hn)
            prefix = prefix + f
        h = self.mix(prefix, blocks, "output_attn_res")
        h = rms(h, self.w("norm.weight"), self.eps)
        return h @ self.lm_head.T


def ranks(ckpt_dir):
    out = {}
    with open(os.path.join(ckpt_dir, "tiktoken.model")) as f:
        for line in f:
            if line.strip():
                tok, r = line.split()
                out[base64.b64decode(tok)] = int(r)
    return out


def encode_ascii(text, rk):
    """Byte-level BPE of plain ASCII text over a simplified pre-split (words with a leading
    space, digit runs of up to 3, punctuation runs, whitespace)."""
    if not text.isascii():
        sys.exit("--text: ASCII only (pass --ids otherwise)")
    pieces = re.findall(r" ?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+", text)
    ids = []
    for piece in pieces:
        parts = [bytes([b]) for b in piece.encode()]
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                r = rk.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            parts[i: i + 2] = [parts[i] + parts[i + 1]]
        ids.extend(rk[p] for p in parts)
    return ids


def log_softmax(z):
    z = z.astype(np.float64)
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--text")
    ap.add_argument("--force", default="")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--bf16-expert-inputs", action="store_true")
    ap.add_argument("--f16-kv", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.ids:
        prompt = [int(x) for x in a.ids.split(",")]
    elif a.text is not None:
        prompt = encode_ascii(a.text, ranks(a.ckpt))
    else:
        sys.exit("--ids or --text")
    forced = [int(x) for x in a.force.split(",") if x]
    m = Model(Ckpt(a.ckpt), a.bf16_expert_inputs, a.f16_kv)
    seq = list(prompt)
    rows = []
    steps = max(a.steps, len(forced))
    for s in range(steps):
        logits = m.forward(seq)[-1]
        lp = log_softmax(logits)
        top = np.argsort(-lp, kind="stable")[: a.top]
        pick = forced[s] if s < len(forced) else int(top[0])
        rows.append({
            "pos": len(seq) - 1,
            "id": pick,
            "logprob": float(lp[pick]),
            "top": [[int(i), float(lp[i])] for i in top],
            "logit_std": float(logits.std()),
        })
        seq.append(pick)
    res = {"prompt": prompt, "output": seq[len(prompt):], "rows": rows}
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
