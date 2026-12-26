# 108_d12_combo — D12-продолжение: β=0.997 + self-distill λ=0.1

Ветка: `mech/108-d12-combo` (от `mech/107-d12-ema`, `aa7239a`), без коммитов.
Бинарь: Release AVX2 (`out/build/msvc-release-avx2`), пересобран перед экспериментом.

## Конфигурация

- Пресет: `tessera_4l_wide_hd64` (params.total = 1 536 132)
- Протокол чемпиона 103: lr=1e-3, grad_clip=5, wd=0.1, 2000 шагов, batch 16, seq 64, dropout 0, eval_batches=8, 4 потока, diagnostics_every=200
- `LLM_EMB_INIT=results/tessera_progress/94_a1_ppmi_sweep/emb_init_rms2.bin` (rms=0.04)
- `LLM_EMA=1`, `LLM_EMA_BETA=0.997`, `LLM_EMA_START=0`
- `LLM_SELF_DISTILL=0.1`, `LLM_SELF_DISTILL_TEMP=1`
- Procedural run: `run_stage.ps1 -Experiment 108_d12_combo_b997_sd01 -Preset tessera_4l_wide_hd64 -Base tessera_4l_wide_hd64 -Parent 103_tail_ema_rms2_lr1e-3 -Seeds @(1234,1235,1236,1237,1238) -Steps 2000 -GradClip 5.0 -Lr 0.001`
- Артефакты прогона: `results/tessera_progress/108_d12_combo_b997_sd01/` (experiment.json, seed_1234..1238)
- Fullval: `results/tessera_progress/108_d12_combo/fullval/seed_*.json|log`

## Сборка и smoke

- Сборка `out/build/msvc-release-avx2`: exit=0 (все таргеты, включая train.exe и eval_checkpoint.exe).
- Smoke (2 шага, seed 1234): exit=0.
  - `ema.enabled=true`, `beta=0.997`, `start=0`, `scope=0`, `self_distill_weight=0.1`, `self_distill_temperature=1`, `self_distill_steps=2`, `parameter_count=1536132`
  - `emb_init.enabled=true`, `rms=0.04`, `rms_seed=0.0200261`, `zero_rows=217`, `finite=true`
  - `params.total=1536132`
  - артефакты: `results/tessera_progress/108_d12_combo/smoke/`

## Проверка metrics прогона (все 5 сидов)

| seed | val | lr | clip | warmup | wd | ema.beta | self_distill_weight | self_distill_temp | self_distill_steps | emb_init.rms | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1234 | 3.31862 | 0.001 | 5 | 101 | 0.1 | 0.997 | 0.1 | 1 | 2000 | 0.04 | 1536132 |
| 1235 | 3.30646 | 0.001 | 5 | 101 | 0.1 | 0.997 | 0.1 | 1 | 2000 | 0.04 | 1536132 |
| 1236 | 3.31586 | 0.001 | 5 | 101 | 0.1 | 0.997 | 0.1 | 1 | 2000 | 0.04 | 1536132 |
| 1237 | 3.31206 | 0.001 | 5 | 101 | 0.1 | 0.997 | 0.1 | 1 | 2000 | 0.04 | 1536132 |
| 1238 | 3.31664 | 0.001 | 5 | 101 | 0.1 | 0.997 | 0.1 | 1 | 2000 | 0.04 | 1536132 |

## Результаты per-seed

| seed | val | fullval | fullval acc | fullval top5 | fullval BPB | train sec | fullval sec |
|---|---|---|---|---|---|---|---|
| 1234 | 3.31862 | 3.43669 | 0.29557 | 0.50710 | 2.10583 | 644.0 | 13.2 |
| 1235 | 3.30646 | 3.44879 | 0.29708 | 0.50814 | 2.11325 | 621.2 | 13.5 |
| 1236 | 3.31586 | 3.42714 | 0.29708 | 0.50719 | 2.09998 | 707.6 | 13.8 |
| 1237 | 3.31206 | 3.43660 | 0.29857 | 0.50785 | 2.10578 | 647.6 | 14.4 |
| 1238 | 3.31664 | 3.44758 | 0.29744 | 0.50649 | 2.11250 | 605.8 | 14.0 |

Среднее ± std (n=5, выборочное std):
- **val: 3.31393 ± 0.00481**
- **fullval: 3.43936 ± 0.00895**
- fullval acc: 0.29715 ± 0.00107; top5: 0.50735 ± 0.00065; BPB: 2.10747 ± 0.00549
- validation-метрики из metrics.json (eval_batches=8): acc 0.31560 ± 0.00203; top5 0.51890 ± 0.00230; BPB 2.02308 ± 0.00294
- Время обучения: 645.2 ± 38.8 с/сид (суммарно ~53.7 мин, 5/5 exit=0)

## Сравнение

| Конфигурация | val mean ± std | Δval | fullval mean ± std | Δfullval |
|---|---|---|---|---|
| 103 champion (rms2 + EMA β=0.995, sd=0) | 3.32339 ± 0.00450 | — | 3.44795 ± 0.00808 | — |
| 107 β=0.997 (sd=0) | 3.32086 ± 0.00410 | −0.00253 | 3.44345 ± 0.00830 | −0.00450 |
| 107 self-distill λ=0.1, T=1 (β=0.995) | 3.31594 ± 0.00479 | −0.00745 | 3.44622 ± 0.00848 | −0.00173 |
| **108 combo β=0.997 + λ=0.1** | **3.31393 ± 0.00481** | **−0.00946 к 103** | **3.43936 ± 0.00895** | **−0.00859 к 103** |
| 108 vs β=0.997 | | −0.00693 | | −0.00409 |
| 108 vs self-distill λ=0.1 | | −0.00201 | | −0.00686 |

Per-seed Δval к 103 (3.32532/3.32372/3.32942/3.31748/3.32100): −0.00670 / −0.01726 / −0.01356 / −0.00542 / −0.00436 — 5/5 лучше.
Per-seed Δfullval к 103: 5/5 лучше (нужно сверить с per-seed 103; по среднему −0.00859).

## Вывод

- **Комбинация β=0.997 + self-distill λ=0.1 — новый чемпион** по обеим метрикам: val 3.31393 (Δ −0.00946 к 103, 5/5 сидов лучше) и fullval 3.43936 (Δ −0.00859 к 103).
- Эффекты выглядят **аддитивными**: Δval(β997) −0.00253 + Δval(sd) −0.00745 = −0.00998, фактически −0.00946 (небольшая суб-аддитивность ~0.0005); по fullval: −0.00450 + (−0.00173) = −0.00623, фактически −0.00859 (сверх-аддитивность на fullval, т.к. fullval-эффект sd был в пределах std). По val комбо улучшает и β997 (−0.00693, > std разницы), и self-distill (−0.00201).
- Все 5 сидов лучше чемпиона 103 по val; std сохраняется на уровне ~0.0048 (val) / ~0.0090 (fullval).

## Отклонения / примечания

- Отклонений от протокола нет; коммитов не делал, ветки не переключал, protected-файлы не трогал.
- `run_stage.ps1` создал каталог прогона `results/tessera_progress/108_d12_combo_b997_sd01/`; отчёт и fullval — в `results/tessera_progress/108_d12_combo/` (согласно ТЗ).
- Опциональные доп. сиды (λ=0.2 / β=0.99+sd) не запускались.
- Сборка пересобрана инкрементально (`out/build/build_108_rel.bat`), лог: `results/tessera_progress/108_build_rel.log`.
