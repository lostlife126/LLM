"""Independent numpy reference for Qwen4 PLE / hashed n-gram embeddings (stage 3).

Reuses the stage-1 core operations (GDN, full attention, MoE, RMSNorm (1+w),
global aux-loss) and stage-2 HC / Gated Residual layout, and adds the Qwen4
PLE layer transcribed from modeling_qwen4_moe.py:

  - Qwen4MoeTextNGramEmbedding (L743-901):
      splitmix64 constants, _build_layer_multipliers, prime head sizes/offsets,
      padded_vocab_size, _shift_right_ignore_eos, bigram/trigram XOR hash;
  - Qwen4MoeTextPLELayer (L905-985):
      key_proj/value_proj, grouped RMSNorm (1+w) norm_key/norm_query/norm_conv,
      gate = sign(g) * sqrt(max(|g|, 1e-6)), sigmoid(gate)*value,
      dilated depthwise conv (dilation = ngram_size) + SiLU, residual.

Tiny config matches test_qwen4.cpp ple_golden_config():
  d_model=8, hc_count=4, hc_lowrank=4, ngram_size=3, heads_per_ngram=2,
  ple_embed_dim=8 (head_dim=2), ngram_vocab_size_base=11 -> primes 11,13,17,19
  (total 60, padded to 64 with divisor 16), ple_conv_kernel_size=4 (hist=9),
  ple_seed=1234, ple_eos_token_id=5, ple_layer_ids=[1] (layer 0, GDN),
  ids = [1, 3, 5, 7, 2, 3, 5, 9] (two EOS=5 resets inside the sequence).

Weights are generated identically to the C++ test: FNV-1a64(name) -> low 32 bits
as LCG state, value = (u*2-1)*0.25 rounded to float32.
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_core_golden as core  # noqa: E402
import qwen4_hc_golden as hc  # noqa: E402

# PLE config (must match ple_golden_config() in tests/test_qwen4.cpp).
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 2
NGRAM_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM  # 4
PLE_EMBED_DIM = 8
HEAD_DIM_PER_NGRAM = PLE_EMBED_DIM // NGRAM_HEADS  # 2
NGRAM_VOCAB_BASE = 11
NGRAM_DIVISOR = 16
PLE_CONV_KERNEL = 4
PLE_SEED = 1234
PLE_EOS = 5
PLE_LAYER_IDS = [1]  # 1-based -> layer 0 (linear_attention)
PLE_LAYER_INDEX = 0  # position in ple_layer_ids
HC_COUNT = hc.HC_COUNT
D_MODEL = core.D_MODEL
HC_DIM = HC_COUNT * D_MODEL
IDS = [1, 3, 5, 7, 2, 3, 5, 9]

_MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def splitmix64(value):
    value = (value + GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * M1) & _MASK64
    value = ((value ^ (value >> 27)) * M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def find_nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def ngram_head_layout():
    sizes, offsets = [], []
    total = 0
    for h in range(NGRAM_HEADS):
        global_head = PLE_LAYER_INDEX * NGRAM_HEADS + h
        size = find_nth_prime_after(NGRAM_VOCAB_BASE - 1, global_head + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets, total


def build_layer_multipliers():
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(core.VOCAB, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = PLE_SEED + PRIME_1 * PLE_LAYER_INDEX
    mult = []
    for index in range(NGRAM_SIZE):
        value = (base_seed + GAMMA * (index + 1)) & _MASK64
        mult.append(2 * (splitmix64(value) % half_bound) + 1)
    return mult


def spec_list():
    specs = hc.spec_list()
    prefix = "block.0.ple"
    specs.append((prefix + ".ple_embedding.ngram_embedding.weight",
                  (64, HEAD_DIM_PER_NGRAM)))
    specs.append((prefix + ".key_proj.weight", (PLE_EMBED_DIM, HC_DIM)))
    specs.append((prefix + ".value_proj.weight", (PLE_EMBED_DIM, D_MODEL)))
    specs.append((prefix + ".norm_key.weight", (HC_DIM,)))
    specs.append((prefix + ".norm_query.weight", (HC_DIM,)))
    specs.append((prefix + ".norm_conv.weight", (HC_DIM,)))
    specs.append((prefix + ".conv1d.weight", (HC_DIM, PLE_CONV_KERNEL)))
    return specs


def grouped_rms_norm_gemma(x, weight):
    b, s, hd = x.shape
    d = hd // HC_COUNT
    grouped = x.reshape(b, s, HC_COUNT, d)
    var = np.mean(grouped * grouped, axis=-1, keepdims=True)
    normed = grouped / np.sqrt(var + core.EPS)
    return normed.reshape(b, s, hd) * (1.0 + weight)


def shift_right_ignore_eos(history, shift):
    # history: (B, L) int64; HF _shift_right_ignore_eos (L823-845).
    b, length = history.shape
    positions = np.arange(length, dtype=np.int64)
    eos_positions = np.where(history == PLE_EOS, positions[None, :], -1)
    previous_eos_inclusive = np.maximum.accumulate(eos_positions, axis=1)
    previous_eos = np.concatenate(
        [np.full((b, 1), -1, dtype=np.int64),
         previous_eos_inclusive[:, :-1]], axis=1)
    segment_start = previous_eos + 1
    position_in_segment = positions[None, :] - segment_start
    source_positions = positions - shift
    gather_positions = np.maximum(source_positions, 0)[None, :].repeat(b, axis=0)
    shifted = np.take_along_axis(history, gather_positions, axis=1)
    valid = (position_in_segment >= shift) & (source_positions[None, :] >= 0)
    return np.where(valid, shifted, np.int64(PLE_EOS))


def ngram_ids_for(ids):
    b = 1
    context_len = NGRAM_SIZE - 1
    previous_context = np.full((b, context_len), PLE_EOS, dtype=np.int64)
    token_history = np.concatenate(
        [previous_context, np.array(ids, dtype=np.int64)[None, :]], axis=1)
    shifted = [shift_right_ignore_eos(token_history, s)
               for s in range(NGRAM_SIZE)]
    sizes, offsets, _ = ngram_head_layout()
    mult = build_layer_multipliers()
    s_len = len(ids)
    blocks = []
    for ngram in range(2, NGRAM_SIZE + 1):
        start = (ngram - 2) * HEADS_PER_NGRAM
        end = start + HEADS_PER_NGRAM
        mixed = shifted[0] * mult[0]
        for p in range(1, ngram):
            mixed = np.bitwise_xor(mixed, shifted[p] * mult[p])
        ids_n = np.stack(
            [np.remainder(mixed, sizes[h]) + offsets[h]
             for h in range(start, end)], axis=-1)
        blocks.append(ids_n)
    ngram_ids = np.concatenate(blocks, axis=-1)[:, -s_len:]
    return ngram_ids


def ple_forward(hidden, weights, ids):
    # hidden: (B,S,hc*d)
    b, s, _ = hidden.shape
    prefix = "block.0.ple"
    global_prefix = "block.0.ple_embedding"
    sizes, offsets, total = ngram_head_layout()
    padded = int(math.ceil(total / NGRAM_DIVISOR) * NGRAM_DIVISOR)
    assert padded == 64
    table = weights["block.0.ple.ple_embedding.ngram_embedding.weight"]
    ngram_ids = ngram_ids_for(ids)
    emb = table[ngram_ids].reshape(b, s, NGRAM_HEADS * HEAD_DIM_PER_NGRAM)

    kn = grouped_rms_norm_gemma(
        emb @ weights[prefix + ".key_proj.weight"],
        weights[prefix + ".norm_key.weight"])
    value = emb @ weights[prefix + ".value_proj.weight"]
    qn = grouped_rms_norm_gemma(
        hidden, weights[prefix + ".norm_query.weight"])
    kn4 = kn.reshape(b, s, HC_COUNT, D_MODEL)
    qn4 = qn.reshape(b, s, HC_COUNT, D_MODEL)
    gate = np.sum(kn4 * qn4, axis=-1, keepdims=True) / math.sqrt(D_MODEL)
    gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
    gated = core.sigmoid(gate) * value[:, :, None, :]  # (B,S,hc,d)
    gvn = grouped_rms_norm_gemma(
        gated.reshape(b, s, HC_DIM), weights[prefix + ".norm_conv.weight"])
    wconv = weights[prefix + ".conv1d.weight"]  # (C, K)
    hist = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE  # 9
    conv_out = np.zeros_like(gvn)
    for t in range(s):
        acc = np.zeros((b, HC_DIM), dtype=np.float64)
        for k in range(PLE_CONV_KERNEL):
            ext = t + k * NGRAM_SIZE
            if ext >= hist:
                acc += gvn[:, ext - hist, :].astype(np.float64) * wconv[:, k][None, :]
        conv_out[:, t, :] = core.silu(acc)
    return gated.reshape(b, s, HC_DIM) + conv_out


def forward(weights):
    ids = np.array(IDS, dtype=np.int64)
    x = weights["token_embedding"][ids][None, :, :]
    b, s, _ = x.shape
    x = np.concatenate([x] * HC_COUNT, axis=-1)
    layer_stats = []
    for layer in range(core.N_LAYERS):
        prefix = f"block.{layer}"
        if (layer + 1) in PLE_LAYER_IDS:
            x = x + ple_forward(x, weights, IDS)
        mixed, inj = hc.gated_residual_mix(
            x, weights, prefix + ".attn_hyper_connection", combine=True)
        if layer == 0:
            y = core.gdn_forward(mixed, weights, prefix)
        else:
            y = core.attention_forward(mixed, weights, prefix)
        x = hc.inject(x, y, inj)
        mixed, inj = hc.gated_residual_mix(
            x, weights, prefix + ".mlp_hyper_connection", combine=True)
        m, stats = core.moe_forward(mixed, weights, prefix)
        layer_stats.append(stats)
        x = hc.inject(x, m, inj)
    x = hc.gated_residual_mix(x, weights, "hyper_connection_mixer", combine=False)
    logits = core.linear(x, weights["lm_head.weight"])
    return logits, layer_stats


def main():
    sizes, offsets, total = ngram_head_layout()
    mult = build_layer_multipliers()
    specs = spec_list()
    weights = {name: core.lcg_fill(name, shape) for name, shape in specs}
    logits, stats = forward(weights)
    # compute_loss uses core.IDS (length 4); pass our sequence explicitly.
    loss, ce, aux = core.compute_loss(logits, stats, ids=IDS)
    out = {
        "config": {
            "d_model": D_MODEL,
            "n_layers": core.N_LAYERS,
            "vocab_size": core.VOCAB,
            "hc_count": HC_COUNT,
            "hc_lowrank": hc.HC_LOWRANK,
            "ngram_size": NGRAM_SIZE,
            "heads_per_ngram": HEADS_PER_NGRAM,
            "ple_embed_dim": PLE_EMBED_DIM,
            "ngram_vocab_size_base": NGRAM_VOCAB_BASE,
            "ngram_vocab_divisor": NGRAM_DIVISOR,
            "ple_conv_kernel_size": PLE_CONV_KERNEL,
            "ple_seed": PLE_SEED,
            "ple_eos_token_id": PLE_EOS,
            "ple_layer_ids": PLE_LAYER_IDS,
            "ids": IDS,
            "head_vocab_sizes": sizes,
            "head_offsets": offsets,
            "padded_vocab_size": 64,
            "layer_multipliers": [int(v) for v in mult],
        },
        "logits_shape": list(logits.shape),
        "logits": [float(v) for v in logits.reshape(-1)],
        "loss": float(loss),
        "cross_entropy": float(ce),
        "aux_loss": float(aux),
    }
    print(json.dumps(out, indent=2))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "golden_ple_output.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
