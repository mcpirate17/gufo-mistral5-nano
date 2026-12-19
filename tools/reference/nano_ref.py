#!/usr/bin/env python3
"""Independent NumPy forward pass of Mistral 5 Nano, read straight from a GGUF.

usage: nano_ref.py GGUF_PY_DIR MODEL.gguf ORACLE_DIR [n_layers [SAVE_DIR]]

ORACLE_DIR needs tokens.txt; layers and logits it lacks are not compared. NANO_TOPK=N in the
environment replaces the indexer's top-k, so that a short prompt exercises the indexer.

Runs the token ids in ORACLE_DIR/tokens.txt one sequence at a time and compares every layer's
stream state and the final logits with the llama.cpp dump in ORACLE_DIR (tools/oracle).
With SAVE_DIR it also writes its own results there (l_out-N.bin as [T, stream, n_embd]
float32, logits.bin as [T, vocab]) for the engine check to compare with.
Slow and simple on purpose: it is the specification the GPU engine is tested against.
"""
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

RMS_EPS = 1e-5
CLAMP = 16.0


class Model:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def kv(self, key):
        return self.r.fields[f"nemochonk.{key}"].contents()

    def has(self, name):
        return name in self.t

    def w(self, name):
        """Dense tensor as float32, NumPy order (rows = outputs)."""
        t = self.t[name]
        shape = tuple(int(x) for x in reversed(t.shape))
        return np.squeeze(dequantize(t.data, t.tensor_type).reshape(shape).astype(np.float32))

    def expert(self, name, e):
        """One expert's matrix [out, in] from a stacked MXFP4 tensor."""
        t = self.t[name]
        n_in, n_out, n_exp = (int(x) for x in t.shape[:3])
        raw = np.asarray(t.data).reshape(n_exp, -1)[e]
        return dequantize(raw, t.tensor_type).reshape(n_out, n_in).astype(np.float32)


def rms_norm(x, w, eps=RMS_EPS):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def layer_norm(x, w, b, eps):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w + b


def relu_sqr(x):
    return np.maximum(CLAMP * np.tanh(x / CLAMP), 0.0) ** 2


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


def gdn(m, il, x, st):
    """Gated delta net mixer. x: [T, n_embd]. st: dict carrying conv history and state."""
    p = f"blk.{il}."
    h, d, r = 24, 128, 3
    v = 1536 // h
    T = x.shape[0]
    qkv = np.concatenate([x @ m.w(p + "attn_q.weight").T, x @ m.w(p + "attn_k.weight").T,
                          x @ m.w(p + "attn_v.weight").T], axis=1)
    hist = np.concatenate([st.get("conv", np.zeros((3, qkv.shape[1]), np.float32)), qkv])
    st["conv"] = hist[-3:]
    kern = m.w(p + "ssm_conv1d.weight")  # [channels, 4]
    mixed = sum(hist[k:k + T] * kern[:, k] for k in range(4))
    mixed = silu(mixed)

    def l2(a):
        return a / np.sqrt(np.sum(a * a, axis=-1, keepdims=True) + 1e-6)

    q = l2(mixed[:, :h * d].reshape(T, h, d))
    k = l2(mixed[:, h * d:h * d * (1 + r)].reshape(T, r, h, d))
    val = mixed[:, h * d * (1 + r):].reshape(T, r, h, v)
    beta = sigmoid(x @ m.w(p + "ssm_beta.weight").T).reshape(T, r, h)
    g = softplus(x @ m.w(p + "ssm_alpha.weight").T + m.w(p + "ssm_dt.bias")) * m.w(p + "ssm_a.weight")
    S = st.get("state", np.zeros((h, v, d), np.float32))  # S[head, value index, key index]
    out = np.zeros((T, h, v), np.float32)
    for t in range(T):
        S = S * np.exp(g[t])[:, None, None]
        for u in range(r):
            pred = np.einsum("hvk,hk->hv", S, k[t, u])
            delta = (val[t, u] - pred) * beta[t, u][:, None]
            S = S + delta[:, :, None] * k[t, u][:, None, :]
        out[t] = np.einsum("hvk,hk->hv", S, q[t]) / np.sqrt(d)
    st["state"] = S
    out = out.reshape(T, h * v) * silu(x @ m.w(p + "attn_gate.weight").T)
    out = out.reshape(T, h, v)
    out = out / np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + RMS_EPS)
    out = out.reshape(T, h * v) * m.w(p + "ssm_norm.weight")
    return out @ m.w(p + "attn_output.weight").T


def mqa(m, il, x, st, top_k):
    """Multi-query attention without positions. A token that sees more than top_k keys
    attends to the top_k the lightning indexer scores highest (ties: lowest index)."""
    p = f"blk.{il}."
    T = x.shape[0]
    q = (x @ m.w(p + "attn_q.weight").T).reshape(T, 16, 256)
    k = np.concatenate([st.get("k", np.zeros((0, 256), np.float32)), x @ m.w(p + "attn_k.weight").T])
    v = np.concatenate([st.get("v", np.zeros((0, 256), np.float32)), x @ m.w(p + "attn_v.weight").T])
    st["k"], st["v"] = k, v
    n = k.shape[0]
    past = n - T
    scores = (q.reshape(T * 16, 256) @ k.T).reshape(T, 16, n) / 16.0
    mask = np.arange(n)[None, :] > (past + np.arange(T))[:, None]
    eps = m.kv("attention.layer_norm_epsilon")
    ik = layer_norm(x @ m.w(p + "indexer.attn_k.weight").T, m.w(p + "indexer.k_norm.weight"),
                    m.w(p + "indexer.k_norm.bias"), eps)
    keys = np.concatenate([st.get("ik", np.zeros((0, ik.shape[1]), np.float32)), ik])
    st["ik"] = keys
    if n > top_k:
        heads, dim = m.kv("attention.indexer.head_count"), keys.shape[1]
        iq = layer_norm(x, m.w(p + "indexer.q_norm.weight"), m.w(p + "indexer.q_norm.bias"), eps)
        iq = iq @ m.w(p + "indexer.attn_q_b.weight").T
        wts = x @ m.w(p + "indexer.proj.weight").T / np.sqrt(np.float32(dim * heads))
        dots = np.maximum((iq.reshape(T * heads, dim) @ keys.T).reshape(T, heads, n), 0.0)
        isc = np.einsum("thj,th->tj", dots, wts)
        isc = np.where(mask, -np.inf, isc)
        for t in range(T):
            if past + t + 1 > top_k:
                keep = np.argsort(-isc[t], kind="stable")[:top_k]
                drop = np.ones(n, bool)
                drop[keep] = False
                mask[t] |= drop
    scores = np.where(mask[:, None, :], -np.inf, scores)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    scores /= scores.sum(axis=-1, keepdims=True)
    out = np.einsum("thj,jd->thd", scores, v).reshape(T, 16 * 256)
    return out @ m.w(p + "attn_output.weight").T


def moe(m, il, x, routed, n_used, scale):
    p = f"blk.{il}."
    probs = sigmoid(routed @ m.w(p + "ffn_gate_inp.weight").T)
    select = probs + m.w(p + "exp_probs_b.bias")
    latent_in = routed @ m.w(p + "ffn_latent_down.weight").T
    latent = np.zeros_like(latent_in)
    by_expert = {}
    for t in range(x.shape[0]):
        ids = np.argsort(-select[t], kind="stable")[:n_used]
        wts = probs[t, ids]
        wts = wts / max(wts.sum(), 6.103515625e-5) * scale
        for e, wt in zip(ids, wts):
            by_expert.setdefault(int(e), []).append((t, wt))
    # Each expert is read once for all the tokens routed to it.
    for e, slots in sorted(by_expert.items()):
        up = m.expert(p + "ffn_up_exps.weight", e)
        down = m.expert(p + "ffn_down_exps.weight", e)
        ts = np.array([t for t, _ in slots])
        ws = np.array([wt for _, wt in slots], np.float32)
        latent[ts] += ws[:, None] * (relu_sqr(latent_in[ts] @ up.T) @ down.T)
    latent = rms_norm(latent, m.w(p + "ffn_routed_norm.weight"))
    shared = relu_sqr(x @ m.w(p + "ffn_up_shexp.weight").T) @ m.w(p + "ffn_down_shexp.weight").T
    return shared + latent @ m.w(p + "ffn_latent_up.weight").T


def main():
    m = Model(sys.argv[2])
    oracle = sys.argv[3]
    tokens = [int(x) for x in open(f"{oracle}/tokens.txt")]
    n_layer = m.kv("block_count") - m.kv("nextn_predict_layers")
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else n_layer
    save = sys.argv[5] if len(sys.argv) > 5 else None
    kv_heads = m.kv("attention.head_count_kv")
    ff = m.kv("feed_forward_length")
    ff_exp = m.kv("expert_feed_forward_length")
    n_used, scale = m.kv("expert_used_count"), m.kv("expert_weights_scale")
    T = len(tokens)
    top_k = int(os.environ.get("NANO_TOPK", m.kv("attention.indexer.top_k")))

    t = m.t["token_embd.weight"]
    rows = np.asarray(t.data).reshape(int(t.shape[1]), -1)[tokens]
    x = dequantize(rows, t.tensor_type).astype(np.float32)
    streams = np.repeat(x[:, None, :], 3, axis=1)  # [T, stream, n_embd]

    def read(weights, norm):
        return rms_norm(np.einsum("s,tse->te", m.w(weights), streams), m.w(norm))

    def write(mix, weights, update):
        return np.einsum("rs,tse->tre", m.w(mix), streams) + m.w(weights)[None, :, None] * update[:, None, :]

    worst = 0.0
    for il in range(min(limit, n_layer)):
        p = f"blk.{il}."
        cur = read(p + "hc_attn_read.weight", p + "attn_norm.weight")
        routed = read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") if ff_exp[il] else None
        cur = gdn(m, il, cur, {}) if kv_heads[il] == 0 else mqa(m, il, cur, {}, top_k)
        streams = write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", cur)
        if ff[il] or ff_exp[il]:
            cur = read(p + "hc_ffn_read.weight", p + "ffn_norm.weight")
            if ff_exp[il]:
                cur = moe(m, il, cur, routed, n_used, scale)
            else:
                cur = relu_sqr(cur @ m.w(p + "ffn_up.weight").T) @ m.w(p + "ffn_down.weight").T
            streams = write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", cur)
        if save:
            streams.astype(np.float32).tofile(f"{save}/l_out-{il}.bin")
        kind = ("G" if kv_heads[il] == 0 else "A") + ("E" if ff_exp[il] else "D" if ff[il] else "-")
        if not os.path.exists(f"{oracle}/l_out-{il}.0.bin"):
            print(f"layer {il:2d} {kind}  |out| {np.abs(streams).max():.3g}", flush=True)
            continue
        ref = np.fromfile(f"{oracle}/l_out-{il}.0.bin", np.float32).reshape(T, -1, 3).transpose(0, 2, 1)
        err = np.abs(streams - ref).max() / np.abs(ref).max()
        worst = max(worst, err)
        print(f"layer {il:2d} {kind}  max rel err {err:.2e}  |ref| {np.abs(ref).max():.3g}", flush=True)
    if limit >= n_layer:
        x = read("hc_head_read.weight", "output_norm.weight")
        logits = x @ m.w("output.weight").T
        if save:
            logits.astype(np.float32).tofile(f"{save}/logits.bin")
        if os.path.exists(f"{oracle}/logits.bin"):
            ref = np.fromfile(f"{oracle}/logits.bin", np.float32).reshape(T, -1)
            agree = (logits.argmax(1) == ref.argmax(1)).mean()
            print(f"logits max abs err {np.abs(logits - ref).max():.3e}  argmax agreement {agree:.3f}")
    print(f"worst layer rel err {worst:.2e}")


if __name__ == "__main__":
    main()
