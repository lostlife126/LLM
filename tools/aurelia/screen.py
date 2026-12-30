#!/usr/bin/env python3
"""Этап 1 проекта Aurelia: скрининг механизмов поверх `bare`.

Каждый кандидат — это `bare` плюс один механизм (или осмысленная связка). Если
механизм меняет число параметров, ffn_hidden подбирается так, чтобы бюджет
совпал с `bare` (apps/param_count --match). Все кандидаты идут с тем же lr, что
и `bare` (из results/aurelia/stage0/best_lr.json), на сидах отбора, и
сравниваются с прогонами `bare` на тех же сидах из stage0.

  list     показать кандидатов и их спецификации (без запуска);
  run      прогнать кандидатов (возобновляемо);
  report   таблица разностей с `bare` (первая колонка — среднее по сидам).

Скрининг только отсеивает. Двух сидов мало для вывода: прошедшие проверяются на
5 сидах на этапе 2. Порог «шума» — разброс сидов `bare`, он печатается рядом.
"""

import argparse
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as stage0  # noqa: E402

BARE_PARAMS = 1535104

# имя -> (суффикс ключей поверх bare, выравнивать ли бюджет, пояснение)
CANDIDATES = [
    ("qk_norm", "qk_norm=true", False, "QK-норма (Gemma 3, Qwen3)"),
    ("sandwich", "sandwich_norm=true", True, "сэндвич-нормы (Gemma 2/3)"),
    ("v_norm", "v_norm=true", False, "нормировка значений (Gemma 4)"),
    ("hd64", "head_dim_override=64", True, "head_dim=64"),
    ("hd64_scale", "head_dim_override=64,attn_scale_scalar=64", True,
     "head_dim=64 и масштаб 1/sqrt(64)"),
    ("gqa", "n_kv_heads=2", True, "GQA 4/2"),
    ("local5_1", "sliding_window=16,sliding_window_pattern=6", False,
     "5 локальных (окно 16) + 1 глобальный"),
    ("layers4", "n_layers=4", True, "4 слоя"),
    ("layers5", "n_layers=5", True, "5 слоёв"),
    ("local3_1", "n_layers=4,sliding_window=16,sliding_window_pattern=4", True,
     "4 слоя: 3 локальных + 1 глобальный"),
    ("local3_1_gtheta",
     "n_layers=4,sliding_window=16,sliding_window_pattern=4,"
     "global_theta=1000000,global_rope_dim=8", True,
     "то же + theta 1e6 и частичный RoPE 8 на глобальном"),
    ("attn_gate", "attn_output_gate=true", True,
     "выходной гейт внимания (Qwen3-Next)"),
    ("partial_rope", "partial_rope_dim=16", False,
     "RoPE на половине головы, остальное без позиции (Qwen3-Next)"),
    ("gemma_norm", "norm=gemma", False,
     "RMSNorm с весом (1+w); контроль для hyper-connections"),
    ("hc2", "norm=gemma,hc_count=2,hc_lowrank=16", True,
     "hyper-connections, 2 потока (Qwen4); сравнивать и с gemma_norm"),
    ("value_residual", "value_residual=true", False,
     "value-residual: значения первого слоя в значения остальных (ResFormer)"),
    ("untied", "tie_embeddings=false", True, "несвязанная выходная матрица"),
    ("softcap", "final_logit_softcapping=30", False, "softcap логитов 30"),
    ("zloss", "z_loss_coef=0.0001", False, "z-loss 1e-4"),
    ("emb_scale", "scale_embeddings=true", False, "эмбеддинг * sqrt(d_model)"),
    ("layer_scale", "layer_output_scale=true", False, "скаляр выхода слоя"),
    ("mtp", "mtp_depth=1,mtp_loss_weight=0.3", True,
     "вспомогательная потеря на 2 токена вперёд (Qwen4)"),
    ("ple", "ple_dim=16", True, "per-layer embeddings (Gemma 3n/4)"),
    ("gemma_like",
     "head_dim_override=64,qk_norm=true,sandwich_norm=true,v_norm=true,"
     "n_layers=4,sliding_window=16,sliding_window_pattern=4,"
     "global_theta=1000000,global_rope_dim=8,attn_scale_scalar=64", True,
     "связка Gemma-подобных механизмов (ядро Tessera)"),
]


def matched_spec(args, keys, match):
    spec = "bare:" + keys
    if not match:
        return spec
    out = subprocess.run([args.param_count, spec, "--match", str(BARE_PARAMS)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True)
    if out.returncode != 0:
        raise SystemExit("param_count не принял %r: %s" % (spec, out.stderr.strip()))
    return out.stdout.strip()


def selected(args):
    names = [n for n in args.only.split(",") if n]
    known = [c[0] for c in CANDIDATES]
    for name in names:
        if name not in known:
            raise SystemExit("неизвестный кандидат %r; есть: %s"
                             % (name, ", ".join(known)))
    return [c for c in CANDIDATES if not names or c[0] in names]


def bare_lr(args):
    best = stage0.load_best(args)
    if "bare" not in best:
        raise SystemExit("нет выбранного lr для bare: сначала этап 0 (sweep, select)")
    return best["bare"]


def seeds_of(args):
    return [int(x) for x in args.seeds.split(",")]


def cmd_list(args):
    for name, keys, match, note in selected(args):
        print("%-16s %s\n%16s %s" % (name, note, "", matched_spec(args, keys, match)))


def cmd_run(args):
    lr = bare_lr(args)
    for name, keys, match, _ in selected(args):
        stage0.MODELS[name] = matched_spec(args, keys, match)
        for seed in seeds_of(args):
            stage0.run_one(args, name, lr, seed)


def cmd_report(args):
    lr = bare_lr(args)
    seeds = seeds_of(args)
    base_args = argparse.Namespace(**vars(args))
    base_args.out = args.stage0_out
    base = [stage0.val_loss(base_args, "bare", lr, s) for s in seeds]
    if any(v is None for v in base):
        raise SystemExit("нет прогонов bare на сидах %s в %s: запустите этап 0 "
                         "sweep с --seeds %s и lr %s"
                         % (seeds, args.stage0_out, args.seeds, stage0.fmt_lr(lr)))
    print("bare (lr=%s): %s  среднее %.5f"
          % (stage0.fmt_lr(lr), ", ".join("%.4f" % v for v in base),
             sum(base) / len(base)))
    spread = max(base) - min(base) if len(base) > 1 else 0.0
    print("разброс bare между сидами: %.4f (разности меньше этого — шум)\n" % spread)
    rows = []
    for name, keys, match, note in selected(args):
        values = [stage0.val_loss(args, name, lr, s) for s in seeds]
        if any(v is None for v in values):
            continue
        diffs = [v - b for v, b in zip(values, base)]
        mean = sum(diffs) / len(diffs)
        wins = sum(1 for d in diffs if d < 0)
        rows.append((mean, name, diffs, wins, note))
    rows.sort()
    for mean, name, diffs, wins, note in rows:
        if wins == len(diffs) and mean < -spread / 2:
            verdict = "кандидат на этап 2"
        elif wins == len(diffs):
            verdict = "в пределах шума, но все сиды в плюс"
        elif wins == 0:
            verdict = "хуже"
        else:
            verdict = "неоднозначно"
        print("%-16s %+.4f  (%s)  лучше на %d из %d  %s -- %s"
              % (name, mean, ", ".join("%+.4f" % d for d in diffs), wins,
                 len(diffs), verdict, note))
    if not rows:
        print("законченных прогонов кандидатов нет")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "run", "report"])
    parser.add_argument("--only", default="")
    parser.add_argument("--seeds", default=",".join(str(s) for s in stage0.SWEEP_SEEDS))
    parser.add_argument("--out", default="results/aurelia/stage1")
    parser.add_argument("--stage0-out", default="results/aurelia/stage0")
    parser.add_argument("--corpus", default="data/tinyshakespeare.txt")
    parser.add_argument("--vocab", default="data/shakespeare-1024.bpe")
    parser.add_argument("--train", default="build/train")
    parser.add_argument("--eval", default="build/eval_checkpoint")
    parser.add_argument("--param-count", default="build/param_count")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps > 0:
        stage0.FIXED["steps"] = args.steps
        print("ВНИМАНИЕ: --steps %d вместо протокольных 2000" % args.steps)
    if args.command == "list":
        cmd_list(args)
        return
    # best_lr.json лежит в каталоге этапа 0, а не этапа 1.
    original_load = stage0.load_best
    stage0.load_best = lambda a: _load_best_from(args.stage0_out)
    try:
        {"run": cmd_run, "report": cmd_report}[args.command](args)
    finally:
        stage0.load_best = original_load


def _load_best_from(directory):
    import json
    path = os.path.join(directory, "best_lr.json")
    if not os.path.exists(path):
        raise SystemExit("нет %s: сначала этап 0 (sweep и select)" % path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


if __name__ == "__main__":
    sys.exit(main())
