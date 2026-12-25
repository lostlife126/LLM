"""Independent numpy reference for Qwen4 HC / Gated Residual (stage 2).

Reuses the stage-1 core operations (qwen4_core_golden.py) for GDN, full
attention, MoE, RMSNorm (1+w) and global aux-loss, and adds:
  - 3D residual trunk: embed repeated hc_count times along last axis;
  - grouped RMSNorm (group_size=d, weight (1+w)) per HC stream;
  - low-rank mixer: sigmoid(up(silu(down(hn)/hc))) reshaped (hc,d),
    mixed_input = mean_s(mix_s * hn_s);
  - inject gate: 2*sigmoid(block_inject(hn)/hc);
  - h_new = h_res + y[:,None,:] * inj[:,:,None] (per stream);
  - final hyper_connection_mixer (no inject) and NO final RMSNorm;
  - no separate pre-attention/pre-mlp norms in HC layers.

Weights are generated identically to the C++ test:
FNV-1a64(name) -> low 32 bits as LCG state, value = (u*2-1)*0.25,
rounded to float32.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_core_golden as core  # noqa: E402

HC_COUNT = 4
HC_LOWRANK = 4


def hc_dim():
    return HC_COUNT * core.D_MODEL


def add_hc_specs(specs, prefix):
    dim = hc_dim()
    specs.append((prefix + ".hc_norm.weight", (dim,)))
    specs.append((prefix + ".input_mix_weight_down.weight", (dim, HC_LOWRANK)))
    specs.append((prefix + ".input_mix_weight_up.weight", (HC_LOWRANK, dim)))
    specs.append((prefix + ".block_inject_weight.weight", (dim, HC_COUNT)))


def spec_list():
    specs = [("token_embedding", (core.VOCAB, core.D_MODEL))]
    key_dim = core.N_K_HEADS * core.LINEAR_HEAD_DIM
    value_dim = core.N_V_HEADS * core.LINEAR_HEAD_DIM
    conv_dim = 2 * key_dim + value_dim
    for layer in range(core.N_LAYERS):
        p = f"block.{layer}"
        add_hc_specs(specs, p + ".attn_hyper_connection")
        if layer == 0:
            la = p + ".linear_attention"
            specs.append((la + ".qkv.weight", (core.D_MODEL, conv_dim)))
            specs.append((la + ".z.weight", (core.D_MODEL, value_dim)))
            specs.append((la + ".alpha.weight", (core.D_MODEL, core.N_V_HEADS)))
            specs.append((la + ".beta.weight", (core.D_MODEL, core.N_V_HEADS)))
            specs.append((la + ".out.weight", (value_dim, core.D_MODEL)))
            specs.append((la + ".conv1d.weight",
                          (conv_dim, core.LINEAR_CONV_KERNEL)))
            specs.append((la + ".dt_bias", (core.N_V_HEADS,)))
            specs.append((la + ".a_log", (core.N_V_HEADS,)))
            specs.append((la + ".norm.weight", (core.LINEAR_HEAD_DIM,)))
        else:
            at = p + ".attention"
            specs.append((at + ".query.weight",
                          (core.D_MODEL, core.N_HEADS * core.HEAD_DIM * 2)))
            specs.append((at + ".key.weight",
                          (core.D_MODEL, core.N_KV_HEADS * core.HEAD_DIM)))
            specs.append((at + ".value.weight",
                          (core.D_MODEL, core.N_KV_HEADS * core.HEAD_DIM)))
            specs.append((at + ".output.weight",
                          (core.N_HEADS * core.HEAD_DIM, core.D_MODEL)))
            specs.append((at + ".query_norm", (core.HEAD_DIM,)))
            specs.append((at + ".key_norm", (core.HEAD_DIM,)))
        add_hc_specs(specs, p + ".mlp_hyper_connection")
        moe = p + ".moe"
        specs.append((moe + ".router.weight", (core.D_MODEL, core.N_EXPERTS)))
        for e in range(core.N_EXPERTS):
            ep = moe + f".experts.{e}"
            specs.append((ep + ".gate.weight", (core.D_MODEL, core.MOE_HIDDEN)))
            specs.append((ep + ".up.weight", (core.D_MODEL, core.MOE_HIDDEN)))
            specs.append((ep + ".down.weight", (core.MOE_HIDDEN, core.D_MODEL)))
        sh = moe + ".shared"
        specs.append((sh + ".gate.weight", (core.D_MODEL, core.SHARED_HIDDEN)))
        specs.append((sh + ".up.weight", (core.D_MODEL, core.SHARED_HIDDEN)))
        specs.append((sh + ".down.weight", (core.SHARED_HIDDEN, core.D_MODEL)))
        specs.append((moe + ".shared_gate.weight", (core.D_MODEL, 1)))
    mixer = "hyper_connection_mixer"
    dim = hc_dim()
    specs.append((mixer + ".hc_norm.weight", (dim,)))
    specs.append((mixer + ".input_mix_weight_down.weight", (dim, HC_LOWRANK)))
    specs.append((mixer + ".input_mix_weight_up.weight", (HC_LOWRANK, dim)))
    specs.append(("lm_head.weight", (core.D_MODEL, core.VOCAB)))
    return specs


def grouped_rms_norm_gemma(x, weight):
    # x: (B,S,hc*d), weight: (hc*d,), group_size=d, scale (1+w)
    b, s, hd = x.shape
    d = hd // HC_COUNT
    grouped = x.reshape(b, s, HC_COUNT, d)
    var = np.mean(grouped * grouped, axis=-1, keepdims=True)
    normed = grouped / np.sqrt(var + core.EPS)
    return normed.reshape(b, s, hd) * (1.0 + weight)


def gated_residual_mix(x, w, prefix, combine=True):
    normed = grouped_rms_norm_gemma(x, w[prefix + ".hc_norm.weight"])
    low = (normed @ w[prefix + ".input_mix_weight_down.weight"]) / HC_COUNT
    low = core.silu(low)
    up = low @ w[prefix + ".input_mix_weight_up.weight"]
    mix = core.sigmoid(up)
    b, s, hd = normed.shape
    d = hd // HC_COUNT
    mixed = np.mean(
        mix.reshape(b, s, HC_COUNT, d) * normed.reshape(b, s, HC_COUNT, d),
        axis=2,
    )
    if not combine:
        return mixed
    inj_logits = (normed @ w[prefix + ".block_inject_weight.weight"]) / HC_COUNT
    inj = 2.0 * core.sigmoid(inj_logits)
    return mixed, inj


def inject(residual, update, inj):
    b, s, _ = residual.shape
    d = update.shape[-1]
    injected = (update[:, :, None, :] * inj[:, :, :, None]).reshape(
        b, s, HC_COUNT * d
    )
    return residual + injected


def forward(weights):
    ids = np.array(core.IDS, dtype=np.int64)
    x = weights["token_embedding"][ids][None, :, :]
    b, s, _ = x.shape
    x = np.concatenate([x] * HC_COUNT, axis=-1)
    layer_stats = []
    for layer in range(core.N_LAYERS):
        prefix = f"block.{layer}"
        mixed, inj = gated_residual_mix(
            x, weights, prefix + ".attn_hyper_connection", combine=True
        )
        if layer == 0:
            y = core.gdn_forward(mixed, weights, prefix)
        else:
            y = core.attention_forward(mixed, weights, prefix)
        x = inject(x, y, inj)
        mixed, inj = gated_residual_mix(
            x, weights, prefix + ".mlp_hyper_connection", combine=True
        )
        m, stats = core.moe_forward(mixed, weights, prefix)
        layer_stats.append(stats)
        x = inject(x, m, inj)
    x = gated_residual_mix(x, weights, "hyper_connection_mixer", combine=False)
    logits = core.linear(x, weights["lm_head.weight"])
    return logits, layer_stats


def main():
    specs = spec_list()
    weights = {name: core.lcg_fill(name, shape) for name, shape in specs}
    logits, stats = forward(weights)
    loss, ce, aux = core.compute_loss(logits, stats)
    out = {
        "config": {
            "d_model": core.D_MODEL,
            "n_layers": core.N_LAYERS,
            "n_heads": core.N_HEADS,
            "n_kv_heads": core.N_KV_HEADS,
            "head_dim_override": core.HEAD_DIM,
            "partial_rope_dim": core.PARTIAL_ROPE_DIM,
            "vocab_size": core.VOCAB,
            "hc_count": HC_COUNT,
            "hc_lowrank": HC_LOWRANK,
            "ids": core.IDS,
        },
        "logits_shape": list(logits.shape),
        "logits": [float(v) for v in logits.reshape(-1)],
        "loss": float(loss),
        "cross_entropy": float(ce),
        "aux_loss": float(aux),
    }
    print(json.dumps(out, indent=2))
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "golden_hc_output.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
