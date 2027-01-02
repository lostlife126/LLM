#!/usr/bin/env python3
"""Этап 0 проекта Aurelia: честные базовые модели.

Подкоманды (порядок работы):

  sweep    подбор скорости обучения для каждой базовой модели (seeds отбора);
  refine   расширять сетку lr, пока лучшее значение лежит на краю пройденного;
  select   выбрать лучший lr по проверочным потерям, пометить границы сетки;
  final    5 сидов каждой модели на выбранном lr (seeds приёмки);
  test     один раз оценить отложенную тестовую часть (флаг-защита);
  compare  парное сравнение моделей по сидам (проверка и тест).

Каждая модель получает одинаковый подбор: та же сетка lr, те же сиды отбора,
те же clip/weight decay/warmup. Тестовая часть (LLM_TEST_FRACTION) обучение не
видит и открывается подкомандой test один раз.

Только стандартная библиотека Python 3. Все длинные запуски возобновляемы:
законченные (есть metrics.json) пропускаются.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

# Модели этапа 0. Бюджет параметров у всех около 1.536M (разница меньше 0.1%).
MODELS = {
    "bare": "bare",
    "gemma3": "gemma3",
    "qwen3_par": ("qwen3:d_model=128,n_layers=6,n_heads=4,n_kv_heads=2,"
                  "head_dim_override=64,ffn_hidden=353"),
    "qwen4": "qwen4",
    "gemma4_par": "gemma4_par",
}

# Второй масштаб (~6.0M параметров, d_model=256): ширина вдвое больше, число
# слоёв то же, головы добавлены пропорционально (bare: 8 голов по 32). Бюджеты
# подогнаны под bare (5 999 360): gemma3 и qwen3_par — ffn_hidden=732
# (6 001 664 и 5 998 592), gemma4_par2 — local_ffn под тот же бюджет.
# qwen4 на втором масштабе не считается: на первом он хуже всех на 0.25 нат
# при любом lr, а прогон в 3-4 раза дороже.
MODELS_6M = {
    "bare": "bare:d_model=256,n_heads=8,n_kv_heads=8,ffn_hidden=903",
    "gemma3": ("gemma3:d_model=256,n_heads=8,n_kv_heads=4,"
               "head_dim_override=64,ffn_hidden=732"),
    "qwen3_par": ("qwen3:d_model=256,n_layers=6,n_heads=8,n_kv_heads=4,"
                  "head_dim_override=64,ffn_hidden=732"),
    "gemma4_par": "gemma4_par2",
}
SCALES = {"1.5m": MODELS, "6m": MODELS_6M}

# Сетка lr: логарифмическая. Если лучшее значение на краю — сетку надо
# расширить (select печатает предупреждение).
# Полная сетка. Не каждая модель обязана пройти все значения: если лучший lr
# модели оказался на краю пройденного, сетку для неё расширяют (select
# предупреждает), и достаточно догнать недостающие значения.
LR_GRID = [1e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 1.4e-3, 2e-3, 3e-3, 4e-3, 6e-3]

SWEEP_SEEDS = [2001, 2002]          # на них принимаются решения об lr
FINAL_SEEDS = [1234, 1235, 1236, 1237, 1238]

# Одинаково для всех моделей.
FIXED = {
    "steps": 2000,
    "batch": 16,
    "dropout": 0.0,
    "grad_clip": 5.0,
    "weight_decay": 0.1,
    "test_fraction": 0.1,
}

# Критические значения двустороннего t-критерия, p = 0.05, по степеням свободы.
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262}


def fmt_lr(lr):
    return ("%g" % lr).replace("+", "")


def run_dir(out, model, lr, seed):
    return os.path.join(out, model, "lr" + fmt_lr(lr), "seed%d" % seed)


def ckpt_path(out, model, lr, seed):
    return os.path.join(run_dir(out, model, lr, seed), "model.llmw")


def metrics_of(path):
    with open(path + ".metrics.json", "r", encoding="utf-8") as handle:
        return json.load(handle)


def train_env(args, lr):
    env = dict(os.environ)
    for name in ("LLM_THREADS", "LLM_GRAD_CLIP", "LLM_LR", "LLM_WEIGHT_DECAY",
                 "LLM_EVAL_BATCHES", "LLM_WARMUP_STEPS", "LLM_TEST_FRACTION",
                 "LLM_EVAL_SPLIT", "LLM_EMA", "LLM_EMB_INIT"):
        env.pop(name, None)
    env["LLM_THREADS"] = str(args.threads)
    env["LLM_GRAD_CLIP"] = repr(FIXED["grad_clip"])
    env["LLM_LR"] = repr(lr)
    env["LLM_WEIGHT_DECAY"] = repr(FIXED["weight_decay"])
    env["LLM_EVAL_BATCHES"] = "-1"          # полная проверочная часть
    env["LLM_TEST_FRACTION"] = repr(FIXED["test_fraction"])
    # Общий для всех моделей рецепт (EMA, PPMI-инициализация и т. п.).
    for item in getattr(args, "env", None) or []:
        name, sep, value = item.partition("=")
        if not sep or not name.startswith("LLM_"):
            raise SystemExit("--env ожидает LLM_ИМЯ=значение, получено %r" % item)
        env[name] = value
    return env


def run_one(args, model, lr, seed):
    ckpt = ckpt_path(args.out, model, lr, seed)
    if os.path.exists(ckpt + ".metrics.json"):
        print("пропуск (готово): %s lr=%s seed=%d" % (model, fmt_lr(lr), seed))
        return
    os.makedirs(run_dir(args.out, model, lr, seed), exist_ok=True)
    # Незаконченный прогон (контейнер перезапустили, процесс прервали) всегда
    # начинается с нуля: остаток снимка *.resume не хранит усреднённые веса
    # EMA, и обучение отказывается продолжать с него.
    stale = ckpt + ".resume"
    if os.path.exists(stale) and not args.dry_run:
        os.remove(stale)
        print("  удалён снимок незаконченного прогона: %s" % stale)
    command = [args.train, args.corpus, args.vocab, MODELS[model],
               str(FIXED["steps"]), str(FIXED["batch"]),
               repr(args.dropout if args.dropout is not None
                    else FIXED["dropout"]), str(seed), ckpt]
    print("запуск: %s lr=%s seed=%d" % (model, fmt_lr(lr), seed))
    if args.dry_run:
        print("  " + " ".join(command))
        return
    started = time.time()
    with open(os.path.join(run_dir(args.out, model, lr, seed), "train.log"),
              "w", encoding="utf-8") as log:
        code = subprocess.call(command, env=train_env(args, lr), stdout=log,
                               stderr=subprocess.STDOUT)
    elapsed = time.time() - started
    if code != 0 or not os.path.exists(ckpt + ".metrics.json"):
        raise SystemExit("прогон %s lr=%s seed=%d упал (код %d); см. train.log"
                         % (model, fmt_lr(lr), seed, code))
    print("  готово за %.1f мин" % (elapsed / 60.0))


def chosen_models(args):
    names = [n for n in args.models.split(",") if n]
    for name in names:
        if name not in MODELS:
            raise SystemExit("неизвестная модель %r; есть: %s"
                             % (name, ", ".join(sorted(MODELS))))
    return names


def cmd_sweep(args):
    lrs = [float(x) for x in args.lrs.split(",")] if args.lrs else LR_GRID
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else SWEEP_SEEDS
    for model in chosen_models(args):
        for lr in lrs:
            for seed in seeds:
                run_one(args, model, lr, seed)


def val_loss(args, model, lr, seed):
    path = ckpt_path(args.out, model, lr, seed)
    if not os.path.exists(path + ".metrics.json"):
        return None
    return metrics_of(path)["loss"]["validation_final"]


def cmd_select(args):
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else SWEEP_SEEDS
    best = {}
    for model in chosen_models(args):
        rows = []
        for lr in LR_GRID:
            losses = [val_loss(args, model, lr, s) for s in seeds]
            if any(v is None for v in losses):
                continue
            rows.append((sum(losses) / len(losses), lr, losses))
        if not rows:
            print("%s: нет законченных прогонов" % model)
            continue
        rows.sort()
        print("\n%s" % model)
        for mean, lr, losses in sorted(rows, key=lambda r: r[1]):
            mark = "  <- лучший" if lr == rows[0][1] else ""
            print("  lr=%-8s val=%.5f  (%s)%s"
                  % (fmt_lr(lr), mean, ", ".join("%.4f" % v for v in losses),
                     mark))
        best_lr = rows[0][1]
        tried = sorted(r[1] for r in rows)
        if best_lr in (tried[0], tried[-1]) and len(tried) > 1:
            print("  ВНИМАНИЕ: лучший lr на краю сетки — расширьте её, иначе "
                  "модель недонастроена")
        best[model] = best_lr
    target = os.path.join(args.out, "best_lr.json")
    previous = {}
    if os.path.exists(target):
        with open(target, "r", encoding="utf-8") as handle:
            previous = json.load(handle)
    previous.update(best)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(previous, handle, indent=2, sort_keys=True)
    print("\nзаписано: %s" % target)


def mean_val(args, model, lr, seeds):
    values = [val_loss(args, model, lr, s) for s in seeds]
    if any(v is None for v in values):
        return None
    return sum(values) / len(values)


def cmd_refine(args):
    """Расширять сетку lr, пока лучшее значение лежит на краю пройденного.

    Для каждой модели: если лучший lr — самый большой (самый маленький) из
    пройденных, а в LR_GRID есть следующее значение, оно проходится на сидах
    отбора, и проверка повторяется. Останавливается, когда лучший lr внутри
    пройденного или сетка кончилась (тогда печатает ТРЕБУЕТ РЕШЕНИЯ).
    """
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else SWEEP_SEEDS
    grid = sorted(LR_GRID)
    for model in chosen_models(args):
        while True:
            tried = [lr for lr in grid if mean_val(args, model, lr, seeds) is not None]
            if len(tried) < 2:
                raise SystemExit("%s: для refine нужно минимум два пройденных lr"
                                 % model)
            best = min(tried, key=lambda lr: mean_val(args, model, lr, seeds))
            index = grid.index(best)
            if best == tried[-1] and index + 1 < len(grid):
                following = grid[index + 1]
            elif best == tried[0] and index > 0:
                following = grid[index - 1]
            else:
                if best in (tried[0], tried[-1]):
                    print("%s: ТРЕБУЕТ РЕШЕНИЯ: лучший lr=%s на краю всей "
                          "сетки LR_GRID" % (model, fmt_lr(best)))
                else:
                    print("%s: лучший lr=%s внутри пройденного [%s .. %s]"
                          % (model, fmt_lr(best), fmt_lr(tried[0]),
                             fmt_lr(tried[-1])))
                break
            print("%s: лучший lr=%s на краю, добавляю lr=%s"
                  % (model, fmt_lr(best), fmt_lr(following)))
            for seed in seeds:
                run_one(args, model, following, seed)
            if args.dry_run:
                break


def load_best(args):
    target = os.path.join(args.out, "best_lr.json")
    if not os.path.exists(target):
        raise SystemExit("нет %s: сначала sweep и select" % target)
    with open(target, "r", encoding="utf-8") as handle:
        return json.load(handle)


def cmd_final(args):
    best = load_best(args)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else FINAL_SEEDS
    for model in chosen_models(args):
        if model not in best:
            raise SystemExit("для %s нет выбранного lr" % model)
        for seed in seeds:
            run_one(args, model, best[model], seed)


def cmd_test(args):
    best = load_best(args)
    flag = os.path.join(args.out, "test_opened.flag")
    if os.path.exists(flag) and not args.force:
        raise SystemExit(
            "тестовая часть уже открывалась (%s). Повторное открытие делает "
            "тест выборкой для отбора; если это сознательно — --force." % flag)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else FINAL_SEEDS
    results = {}
    for model in chosen_models(args):
        for seed in seeds:
            ckpt = ckpt_path(args.out, model, best[model], seed)
            if not os.path.exists(ckpt + ".metrics.json"):
                raise SystemExit("нет готового прогона %s seed=%d" % (model, seed))
            out_json = ckpt + ".test.json"
            env = train_env(args, best[model])
            env["LLM_EVAL_SPLIT"] = "test"
            command = [args.eval, args.corpus, args.vocab, ckpt, "16", "64",
                       "-1", out_json]
            print("тест: %s seed=%d" % (model, seed))
            if args.dry_run:
                print("  " + " ".join(command))
                continue
            code = subprocess.call(command, env=env, stdout=subprocess.DEVNULL)
            if code != 0 or not os.path.exists(out_json):
                raise SystemExit("оценка теста упала для %s seed=%d" % (model, seed))
            with open(out_json, "r", encoding="utf-8") as handle:
                results[(model, seed)] = json.load(handle)["loss"]
    if not args.dry_run:
        with open(flag, "w", encoding="utf-8") as handle:
            handle.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        for model in chosen_models(args):
            values = [results[(model, s)] for s in seeds]
            mean = sum(values) / len(values)
            print("%-10s тест %.5f  (%s)" % (model, mean,
                                              ", ".join("%.4f" % v for v in values)))


def paired(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    crit = T_CRIT.get(n - 1)
    wins = sum(1 for d in diffs if d < 0)
    return mean, sd, t, wins, n, crit


def final_values(args, model, best, source):
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else FINAL_SEEDS
    values = []
    for seed in seeds:
        ckpt = ckpt_path(args.out, model, best[model], seed)
        if source == "test":
            path = ckpt + ".test.json"
            if not os.path.exists(path):
                return None
            with open(path, "r", encoding="utf-8") as handle:
                values.append(json.load(handle)["loss"])
        else:
            if not os.path.exists(ckpt + ".metrics.json"):
                return None
            values.append(metrics_of(ckpt)["loss"]["validation_final"])
    return values


def cmd_compare(args):
    best = load_best(args)
    names = chosen_models(args)
    for source in ("validation", "test"):
        data = {}
        for name in names:
            values = final_values(args, name, best, source)
            if values is not None:
                data[name] = values
        if not data:
            continue
        print("\n== %s ==" % source)
        for name in names:
            if name in data:
                v = data[name]
                mean = sum(v) / len(v)
                sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) \
                    if len(v) > 1 else 0.0
                print("%-10s lr=%-7s %.5f +/- %.5f" % (name, fmt_lr(best[name]), mean, sd))
        print("\nпарные разности (первая минус вторая; меньше нуля — первая лучше):")
        ordered = [n for n in names if n in data]
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                mean, sd, t, wins, n, crit = paired(data[ordered[i]], data[ordered[j]])
                verdict = ("различимо" if crit is not None and abs(t) > crit
                           else "ничья в пределах шума")
                print("  %s - %s: %+.5f (sd %.5f, t=%.2f, лучше на %d из %d) %s"
                      % (ordered[i], ordered[j], mean, sd, t, wins, n, verdict))


def main():
    global MODELS
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sweep", "refine", "select", "final", "test", "compare"])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--out", default="results/aurelia/stage0")
    parser.add_argument("--scale", default="1.5m", choices=sorted(SCALES),
                        help="масштаб моделей: набор спецификаций")
    parser.add_argument("--dropout", type=float, default=None,
                        help="dropout вместо протокольного 0 (рецепт; "
                             "одинаков для всех моделей)")
    parser.add_argument("--env", action="append", default=[],
                        help="LLM_ИМЯ=значение для обучения (повторяемый): "
                             "общий рецепт, одинаковый для всех моделей")
    parser.add_argument("--corpus", default="data/tinyshakespeare.txt")
    parser.add_argument("--vocab", default="data/shakespeare-1024.bpe")
    parser.add_argument("--train", default="build/train")
    parser.add_argument("--eval", default="build/eval_checkpoint")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lrs", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--steps", type=int, default=0,
                        help="только для дымовых проверок; протокол — 2000")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    MODELS = SCALES[args.scale]
    for item in args.env:
        if "=" not in item or not item.startswith("LLM_"):
            raise SystemExit("--env ожидает LLM_ИМЯ=значение, получено %r" % item)
    if args.steps > 0:
        FIXED["steps"] = args.steps
        print("ВНИМАНИЕ: --steps %d вместо протокольных 2000" % args.steps)
    {"sweep": cmd_sweep, "refine": cmd_refine, "select": cmd_select,
     "final": cmd_final, "test": cmd_test,
     "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
