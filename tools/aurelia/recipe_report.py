#!/usr/bin/env python3
"""Сводка рецептных прогонов Aurelia: каждая «рука» (arm) — отдельный каталог
результатов run.py с одной общей модификацией обучения (EMA, PPMI, dropout...).

Для каждой руки берётся лучший lr по среднему проверочной потере на сидах
отбора (той же сетки lr, что прошла и база), и руки сравниваются с базой на
тех же сидах: разность средних и по сидам. Минус — рука лучше базы.

  python3 tools/aurelia/recipe_report.py --baseline runs/stage0 \
      --arms ema=runs/recipe/ema,ppmi=runs/recipe/ppmi --model bare \
      --seeds 2001,2002 --lrs 1e-3,1.4e-3,2e-3
"""

import argparse
import json
import os


def fmt_lr(lr):
    return ("%g" % lr).replace("+", "")


def val(root, model, lr, seed):
    path = os.path.join(root, model, "lr" + fmt_lr(lr), "seed%d" % seed,
                        "model.llmw.metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)["loss"]["validation_final"]


def best(root, model, lrs, seeds):
    rows = []
    for lr in lrs:
        values = [val(root, model, lr, s) for s in seeds]
        if any(v is None for v in values):
            continue
        rows.append((sum(values) / len(values), lr, values))
    rows.sort()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--arms", required=True, help="имя=каталог,имя=каталог")
    parser.add_argument("--model", default="bare")
    parser.add_argument("--seeds", default="2001,2002")
    parser.add_argument("--lrs", required=True)
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    lrs = [float(x) for x in args.lrs.split(",")]

    base_rows = best(args.baseline, args.model, lrs, seeds)
    if not base_rows:
        raise SystemExit("у базы нет законченных прогонов на этих lr и сидах")
    base_mean, base_lr, base_values = base_rows[0]
    print("база %s: lr=%s  %.5f  (%s)" % (args.model, fmt_lr(base_lr), base_mean,
          ", ".join("%.4f" % v for v in base_values)))
    print("разброс базы между сидами: %.4f\n" % abs(base_values[0] - base_values[-1]))
    print("%-12s %-8s %-9s %-10s %s" % ("рука", "lr", "потеря", "разность", "по сидам (минус — лучше базы)"))
    for item in args.arms.split(","):
        name, _, root = item.partition("=")
        rows = best(root, args.model, lrs, seeds)
        if not rows:
            print("%-12s нет законченных прогонов" % name)
            continue
        mean, lr, values = rows[0]
        diffs = [v - b for v, b in zip(values, base_values)]
        edge = "  (лучший lr на краю сетки)" if lr in (min(r[1] for r in rows), max(r[1] for r in rows)) and len(rows) > 1 else ""
        incomplete = "  (прошла не вся сетка: %d из %d)" % (len(rows), len(lrs)) if len(rows) < len(lrs) else ""
        print("%-12s %-8s %.5f  %+.5f   %s%s%s" % (name, fmt_lr(lr), mean, mean - base_mean,
              " ".join("%+.4f" % d for d in diffs), edge, incomplete))


if __name__ == "__main__":
    main()
