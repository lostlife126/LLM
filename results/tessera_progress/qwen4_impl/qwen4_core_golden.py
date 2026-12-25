"""Independent numpy reference for Qwen4 core blocks (stage 1).

Covers:
  - RMSNorm (1 + w) (weight initialized / used as (1+w))
  - Gated DeltaNet: causal conv1d+SiLU, l2norm q/k, 2:1 grouped value heads
    (repeat_interleave), sigmoid output gate, RMSNormGated with plain weight
  - Full attention: q_proj [q, gate] per head, QK-norm (1+w), partial RoPE
    (our internal adjacent-pair layout; HF halves layout is converted on import),
    GQA, causal softmax, sigmoid output gate
  - MoE: softmax fp32, top-k, norm_topk_prob (sum=1), SwiGLU experts,
    shared expert with scalar sigmoid gate, global Switch aux-loss
  - Untied embeddings/lm_head, final (1+w) norm

Weights are generated identically to the C++ test: FNV-1a64(name) -> low 32 bits
as LCG state, value = (u*2-1)*0.25 with u = top24(full32) / 2^24, rounded to
float32. This script prints the expected logits and loss; the C++ test embeds
the printed numbers and repeats the same computation.
"""

import math
import json
import sys

import numpy as np

SCALE = 0.25

# Tiny Qwen4-core config (must match test_qwen4.cpp: golden_config()).
D_MODEL = 8
N_LAYERS = 2
N_HEADS = 2
N_KV_HEADS = 1
HEAD_DIM = 16
PARTIAL_ROPE_DIM = 4
VOCAB = 11
MAX_SEQ = 8
ROPE_THETA = 1.0e7
EPS = 1.0e-6
LINEAR_CONV_KERNEL = 3
LINEAR_HEAD_DIM = 4
N_K_HEADS = 2
N_V_HEADS = 4
N_EXPERTS = 4
TOP_K = 2
MOE_HIDDEN = 6
SHARED_HIDDEN = 6
AUX_COEF = 0.001
IDS = [1, 3, 7, 2]


def fnv1a64(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xffffffffffffffff
    return h


def lcg_fill(name: str, shape):
    state = fnv1a64(name) & 0xffffffff
    n = int(np.prod(shape)) if shape else 1
    vals = np.empty(n, dtype=np.float64)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xffffffff
        top = (state >> 8) & 0xffffff
        u = top / 16777216.0
        vals[i] = (u * 2.0 - 1.0) * SCALE
    vals = vals.astype(np.float32).astype(np.float64)
    return vals.reshape(shape)


def spec_list():
    specs = []
    specs.append(("token_embedding", (VOCAB, D_MODEL)))
    key_dim = N_K_HEADS * LINEAR_HEAD_DIM
    value_dim = N_V_HEADS * LINEAR_HEAD_DIM
    conv_dim = 2 * key_dim + value_dim
    for layer in range(N_LAYERS):
        p = f"block.{layer}"
        specs.append((p + ".attention_norm.weight", (D_MODEL,)))
        if layer == 0:
            la = p + ".linear_attention"
            specs.append((la + ".qkv.weight", (D_MODEL, conv_dim)))
            specs.append((la + ".z.weight", (D_MODEL, value_dim)))
            specs.append((la + ".alpha.weight", (D_MODEL, N_V_HEADS)))
            specs.append((la + ".beta.weight", (D_MODEL, N_V_HEADS)))
            specs.append((la + ".out.weight", (value_dim, D_MODEL)))
            specs.append((la + ".conv1d.weight",
                          (conv_dim, LINEAR_CONV_KERNEL)))
            specs.append((la + ".dt_bias", (N_V_HEADS,)))
            specs.append((la + ".a_log", (N_V_HEADS,)))
            specs.append((la + ".norm.weight", (LINEAR_HEAD_DIM,)))
        else:
            at = p + ".attention"
            specs.append((at + ".query.weight",
                          (D_MODEL, N_HEADS * HEAD_DIM * 2)))
            specs.append((at + ".key.weight",
                          (D_MODEL, N_KV_HEADS * HEAD_DIM)))
            specs.append((at + ".value.weight",
                          (D_MODEL, N_KV_HEADS * HEAD_DIM)))
            specs.append((at + ".output.weight",
                          (N_HEADS * HEAD_DIM, D_MODEL)))
            specs.append((at + ".query_norm", (HEAD_DIM,)))
            specs.append((at + ".key_norm", (HEAD_DIM,)))
        specs.append((p + ".mlp_norm.weight", (D_MODEL,)))
        moe = p + ".moe"
        specs.append((moe + ".router.weight", (D_MODEL, N_EXPERTS)))
        for e in range(N_EXPERTS):
            ep = moe + f".experts.{e}"
            specs.append((ep + ".gate.weight", (D_MODEL, MOE_HIDDEN)))
            specs.append((ep + ".up.weight", (D_MODEL, MOE_HIDDEN)))
            specs.append((ep + ".down.weight", (MOE_HIDDEN, D_MODEL)))
        sh = moe + ".shared"
        specs.append((sh + ".gate.weight", (D_MODEL, SHARED_HIDDEN)))
        specs.append((sh + ".up.weight", (D_MODEL, SHARED_HIDDEN)))
        specs.append((sh + ".down.weight", (SHARED_HIDDEN, D_MODEL)))
        specs.append((moe + ".shared_gate.weight", (D_MODEL, 1)))
    specs.append(("final_norm.weight", (D_MODEL,)))
    specs.append(("lm_head.weight", (D_MODEL, VOCAB)))
    return specs


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    # matches log1p(exp(x)) with stability for large x
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rms_norm_plain(x, weight, eps=EPS):
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * weight


def rms_norm_gemma(x, weight, eps=EPS):
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * (1.0 + weight)


def linear(x, w):
    return x @ w


def conv1d_silu(x, w):
    # x: (B, S, C), w: (C, K), causal left padding hist=K-1
    B, S, C = x.shape
    K = w.shape[1]
    hist = K - 1
    ext = np.concatenate([np.zeros((B, hist, C)), x], axis=1)
    y = np.zeros_like(x)
    for t in range(S):
        for k in range(K):
            y[:, t, :] += ext[:, t + k, :] * w[:, k][None, :]
    return silu(y)


def gdn_forward(x, P, prefix):
    la = prefix + ".linear_attention."
    B, S, _ = x.shape
    key_dim = N_K_HEADS * LINEAR_HEAD_DIM
    value_dim = N_V_HEADS * LINEAR_HEAD_DIM
    kd = vd = LINEAR_HEAD_DIM
    n_k, n_v = N_K_HEADS, N_V_HEADS
    raw = linear(x, P[la + "qkv.weight"])
    z = linear(x, P[la + "z.weight"])
    alpha_pre = linear(x, P[la + "alpha.weight"])
    beta_pre = linear(x, P[la + "beta.weight"])
    conv = conv1d_silu(raw, P[la + "conv1d.weight"])
    q_pre = conv[:, :, :key_dim]
    k_pre = conv[:, :, key_dim:2 * key_dim]
    v_pre = conv[:, :, 2 * key_dim:2 * key_dim + value_dim]
    q = q_pre.reshape(B, S, n_k, kd).transpose(0, 2, 1, 3)
    k = k_pre.reshape(B, S, n_k, kd).transpose(0, 2, 1, 3)
    v = v_pre.reshape(B, S, n_v, vd).transpose(0, 2, 1, 3)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + EPS)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + EPS)
    group = n_v // n_k
    q = np.repeat(q, group, axis=1)  # repeat_interleave heads
    k = np.repeat(k, group, axis=1)
    beta = sigmoid(beta_pre).transpose(0, 2, 1)
    alpha = softplus(alpha_pre + P[la + "dt_bias"]).transpose(0, 2, 1)
    g = alpha * (-np.exp(P[la + "a_log"]))[:, None]  # (B,n_v,S)
    # g currently (B,n_v,S) after broadcasting on last dim? check shape
    g = alpha * (-np.exp(P[la + "a_log"])[None, :, None])
    out = np.zeros((B, S, n_v, vd), dtype=np.float64)
    scale = 1.0 / math.sqrt(kd)
    for b in range(B):
        for h in range(n_v):
            state = np.zeros((kd, vd), dtype=np.float64)
            for t in range(S):
                state *= math.exp(g[b, h, t])
                k_t = k[b, h, t]
                q_t = q[b, h, t]
                v_t = v[b, h, t]
                kv_mem = k_t @ state
                delta = (v_t - kv_mem) * beta[b, h, t]
                state += np.outer(k_t, delta)
                out[b, t, h] = (q_t @ state) * scale
    z_heads = z.reshape(B, S, n_v, vd)
    normed = rms_norm_plain(out, P[la + "norm.weight"])
    gated = normed * sigmoid(z_heads)
    flat = gated.reshape(B, S, value_dim)
    return linear(flat, P[la + "out.weight"])


def apply_rope_partial(x, partial_dim, theta):
    # x: (..., S, head_dim); adjacent-pair layout, like ops/rope.cpp
    S = x.shape[-2]
    hd = x.shape[-1]
    out = x.copy()
    pairs = partial_dim // 2
    for pair in range(pairs):
        freq = theta ** (-2.0 * pair / partial_dim)
        for t in range(S):
            angle = t * freq
            c = math.cos(angle)
            s = math.sin(angle)
            even = x[..., t, 2 * pair]
            odd = x[..., t, 2 * pair + 1]
            out[..., t, 2 * pair] = even * c - odd * s
            out[..., t, 2 * pair + 1] = even * s + odd * c
    return out


def attention_forward(x, P, prefix):
    at = prefix + ".attention."
    B, S, _ = x.shape
    raw = linear(x, P[at + "query.weight"])  # (B,S,n_heads*2*hd)
    viewed = raw.reshape(B, S, N_HEADS, 2 * HEAD_DIM)
    q = viewed[:, :, :, :HEAD_DIM].transpose(0, 2, 1, 3)
    gate = viewed[:, :, :, HEAD_DIM:].reshape(B, S, N_HEADS * HEAD_DIM)
    q = rms_norm_gemma(q, P[at + "query_norm"])
    k = linear(x, P[at + "key.weight"]).reshape(
        B, S, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
    k = rms_norm_gemma(k, P[at + "key_norm"])
    v = linear(x, P[at + "value.weight"]).reshape(
        B, S, N_KV_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
    q = apply_rope_partial(q, PARTIAL_ROPE_DIM, ROPE_THETA)
    k = apply_rope_partial(k, PARTIAL_ROPE_DIM, ROPE_THETA)
    repeats = N_HEADS // N_KV_HEADS
    k = np.repeat(k, repeats, axis=1)
    v = np.repeat(v, repeats, axis=1)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    scores = (q @ k.swapaxes(-1, -2)) * scale
    mask = np.triu(np.ones((S, S), dtype=bool), k=1)
    scores = np.where(mask[None, None, :, :], -np.inf, scores)
    weights = softmax(scores, axis=-1)
    context = weights @ v  # (B,heads,S,hd)
    context = context.transpose(0, 2, 1, 3).reshape(B, S, N_HEADS * HEAD_DIM)
    context = context * sigmoid(gate)
    return linear(context, P[at + "output.weight"])


def mlp_forward(x, P, prefix):
    g = silu(linear(x, P[prefix + ".gate.weight"]))
    u = linear(x, P[prefix + ".up.weight"])
    return linear(g * u, P[prefix + ".down.weight"])


def moe_forward(x, P, prefix):
    moe = prefix + ".moe."
    B, S, _ = x.shape
    logits = linear(x, P[moe + "router.weight"])
    probs = softmax(logits, axis=-1)
    flat_probs = probs.reshape(-1, N_EXPERTS)
    mask = np.zeros_like(flat_probs)
    hits = np.zeros(N_EXPERTS, dtype=np.float64)
    for row in range(flat_probs.shape[0]):
        order = np.argsort(-flat_probs[row], kind="stable")
        for e in order[:TOP_K]:
            mask[row, e] = 1.0
            hits[e] += 1.0
    mask = mask.reshape(B, S, N_EXPERTS)
    masked = probs * mask
    denom = np.sum(masked, axis=-1, keepdims=True)
    gates = masked / denom  # norm_topk_prob=true, no epsilon
    out = np.zeros_like(x)
    for e in range(N_EXPERTS):
        expert = mlp_forward(x, P, moe + f"experts.{e}")
        out += expert * gates[:, :, e:e + 1]
    shared = mlp_forward(x, P, moe + "shared")
    shared_gate = sigmoid(linear(x, P[moe + "shared_gate.weight"]))
    out += shared * shared_gate
    mean_probs = np.mean(probs, axis=(0, 1))
    return out, (hits, mean_probs, B * S)


def forward(weights):
    ids = np.array(IDS, dtype=np.int64)
    x = weights["token_embedding"][ids][None, :, :]  # (1,S,d)
    B, S, _ = x.shape
    layer_stats = []
    for layer in range(N_LAYERS):
        prefix = f"block.{layer}"
        normed = rms_norm_gemma(x, weights[prefix + ".attention_norm.weight"])
        if layer == 0:
            y = gdn_forward(normed, weights, prefix)
        else:
            y = attention_forward(normed, weights, prefix)
        x = x + y
        mlp_in = rms_norm_gemma(x, weights[prefix + ".mlp_norm.weight"])
        m, stats = moe_forward(mlp_in, weights, prefix)
        layer_stats.append(stats)
        x = x + m
    x = rms_norm_gemma(x, weights["final_norm.weight"])
    logits = linear(x, weights["lm_head.weight"])
    return logits, layer_stats


def compute_loss(logits, layer_stats, ids=IDS):
    B, S, V = logits.shape
    targets = []
    for b in range(B):
        for pos in range(1, S):
            targets.append(ids[b * S + pos])
    pred = logits[:, :S - 1, :].reshape(B * (S - 1), V)
    m = np.max(pred, axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(pred - m), axis=-1))
    ce = np.mean([lse[r] - pred[r, targets[r]] for r in range(pred.shape[0])])
    total_rows = sum(st[2] for st in layer_stats)
    hits = np.zeros(N_EXPERTS)
    for st in layer_stats:
        hits += st[0]
    f = hits / total_rows
    prob_sum = np.zeros(N_EXPERTS)
    for st in layer_stats:
        prob_sum += (st[2] / total_rows) * st[1]
    aux = AUX_COEF * N_EXPERTS * float(np.sum(f * prob_sum))
    return ce + aux, ce, aux


def main():
    specs = spec_list()
    weights = {name: lcg_fill(name, shape) for name, shape in specs}
    logits, stats = forward(weights)
    loss, ce, aux = compute_loss(logits, stats)
    out = {
        "config": {
            "d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS,
            "n_kv_heads": N_KV_HEADS, "head_dim_override": HEAD_DIM,
            "partial_rope_dim": PARTIAL_ROPE_DIM, "vocab_size": VOCAB,
            "ids": IDS,
        },
        "logits_shape": list(logits.shape),
        "logits": [float(v) for v in logits.reshape(-1)],
        "loss": float(loss),
        "cross_entropy": float(ce),
        "aux_loss": float(aux),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
