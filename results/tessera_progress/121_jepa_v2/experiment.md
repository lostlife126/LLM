# 121_jepa_v2: диагностика JEPA-aux + masked/bidirectional JEPA pretraining

## Организация/ветка

- На старте ветка `mech/121-jepa-v2` отсутствовала, репозиторий был на `main`
  (`313d3a1`, docs 120_jepa). Ветка создана от `mech/120-jepa` (`47db0ae`) и
  переключена на неё; коммитов нет.
- Защищённые файлы (`PLAN.md`, `README.md`, `results/tessera_progress/README.md`,
  `results/tessera_progress/summary.md`) возвращены в worktree из `313d3a1`
  (в индексе/истории ветки они отличаются от `47db0ae`; рабочее содержимое не менялось).
- `results/reference_5seeds/` не изменялся; `IDEAS.md` не трогался.

## Часть A: диагностика 120_jepa и новые опции

### Почему в 120_jepa cos ≈ 0 (анализ)

В 120_jepa (`λ=0.1`, `K=1`, `DIM=64`, `VICReg=1`, `β=0.995`):
- `invariance_mean ≈ 0.996–0.9986`; при `L_inv = 1−cos` это `cos(p,z) ≈ 0.001–0.004`;
- `variance_mean` предсказаний падала к 0.16–0.39 при цели VICReg = 1;
- предиктор обучался тем же AdamW, что и модель (lr=3e-4), с общим `grad_clip=1.0`;
  градиент JEPA-части в 10× слабее CE (`λ=0.1`) и обрезается общим клипом;
- цель `h̄_{t+1}` — латент следующего токена в причинной LM: он почти полностью
  определяется самим токеном `t+1`, которого `h_t` не видит, поэтому оптимальный
  предсказатель близок к константе (cos≈0), а VICReg с целью var=1 конфликтует с этим.

Новые опции (все env-gated, default = 120_jepa/off; при `LLM_JEPA=0` или `λ=0`
(кроме masked-pretrain) поведение бит-в-бит прежнее):

| env | смысл | default |
|---|---|---|
| `LLM_JEPA_TARGET` | 0=next (`h̄_{t+K}`), 1=mean_span (среднее `h̄_{t+1..t+K}`), 2=masked_bidir (pretrain) | 0 |
| `LLM_JEPA_LR_MULT` | множитель lr предиктора; при !=1 предиктор получает отдельный AdamW и отдельный `grad_clip` | 1.0 |
| `LLM_JEPA_LOSS` | 0=`1−cos`, 1=нормированный MSE `‖p̂−ẑ‖² = 2(1−cos)` | 0 |
| `LLM_JEPA_VICREG_MODE` | 0=var к 1 (120), 1=variance-target по фактическому std цели `z` (stop-grad) | 0 |
| `LLM_JEPA_MASK_BLOCKS` | masked: число целевых блоков на пример | 3 |
| `LLM_JEPA_MASK_LEN` | masked: длина блока | 6 |
| `LLM_JEPA_MASK_ID` | masked: id токена-маски у студента на целевых позициях | 0 |
| `LLM_JEPA_PRETRAIN_STEPS` | masked: шагов JEPA-претрейна, затем causal CE fine-tune; 0=выкл | 0 |

Новые метрики в `metrics.json` (`jepa.*`): `target`, `lr_mult`, `loss_kind`,
`vicreg_mode`, `pretrain_steps`, `p_norm_mean/final`, `z_norm_mean/final`,
`predictor_grad_norm_mean/final`. Важно: при `loss_kind=1` поле
`invariance_*` хранит **нормированный MSE**, а не `1−cos`
(`cos = 1 − inv/2`).

### Реализация

- `src/ops/nn.{h,cpp}`, `src/autograd/nn.{h,cpp}`, `src/nn/model.{h,cpp}`:
  добавлен флаг `bidirectional` (default false) в `masked_softmax`, `Attention::forward`,
  `Attention::forward_mla`, `Block::forward`, `Model::forward`, `Model::loss`.
  При `true` causal-маска и sliding window отключаются (полное двустороннее внимание);
  при `false` путь прежний (бит-в-бит проверен тестом JepaDisabledAndZeroLambdaBitForBit
  и Model/Train тестами).
- `src/train/trainer.{h,cpp}`, `apps/train.cpp`: опции выше, отдельный optimizer
  предиктора при `LLM_JEPA_LR_MULT != 1`, диагностика норм `p`/`z` и нормы градиента
  предиктора (до клипа), VICReg-режим `target_std`, masked-pretrain.
- `tests/test_jepa.cpp`: добавлены тесты
  `BidirectionalForwardDiffersAndMaskedPretrainFinite` и
  `MeanSpanSeparateLrAndVicregTargetStdFinite` (всего 5 JEPA-тестов).

## Часть B: masked/bidirectional JEPA pretraining + causal fine-tune

- Pretrain (шаги `0..P-1`, `P = LLM_JEPA_PRETRAIN_STEPS = 1000`):
  - студент: bidirectional forward по последовательности, где целевые позиции
    заменены на `LLM_JEPA_MASK_ID=0`; маска — 3 случайных непересекающихся не
    гарантированно контигуозных блока длины 6 на пример (~28% токенов; при
    пересечении блоков доля меньше), детерминированно от `seed` и номера шага;
  - учитель: EMA-копия весов студента (`β=0.995`), чистые `ids`, bidirectional,
    stop-grad;
  - предиктор: тот же MLP `D→DIM→D` (`DIM=64`, SiLU), применяется ко всем скрытым
    состояниям студента; цель — латент учителя в замаскированных позициях;
  - лосс: взвешенный по маске `1−cos(p,z)` + `VICReg(p)` (`λ=1` в pretrain-фазе,
    CE не используется, `loss = L_jepa`);
  - оптимизатор/расписание: общий AdamW и lr-schedule 2000 шагов (warmup 101).
- Fine-tune (шаги `1000..1999`): обычный causal CE (`bidirectional=false`),
  JEPA-лосс выключен, предиктор не обучается; чекпоинт — только веса модели.
- Веса/архитектура модели не менялись; pretrain и fine-tune используют одну модель,
  causal-инференс/чекпоинт совместимы.

## Сборка, тесты, smoke

- Инкрементальная Release AVX2: exit 0 (`build_release_inc.log`).
- Clean Release AVX2 (`out/build/msvc-release-avx2`, `--clean-first`, 99 шагов):
  exit 0 (`build_release_clean.log`).
- Release AVX2 тесты (`llm_tests.exe`): `Jepa` 5/5 OK, `Model` 50/50 OK,
  `Train` 50/50 OK, `Qwen4` 22/22 OK (`test_*_rel.log`).
- Debug сборка `llm_tests` (`out/build/msvc`, инкрементальная): exit 0
  (`build_debug_inc.log`); Debug `Jepa` 5/5 OK, `Model` 50/50 OK; Debug `Train`/`Qwen4`
  не завершены за общий таймаут 300 с (отдельный прогон не делался, см. отклонения).
- Smoke: `smoke/smoke_masked.log` (4 шага, 2 pretrain + 2 CE) и
  `smoke/smoke_span.log` (2 шага mean_span+lr_mult+loss_kind=1+vicreg_mode=1) — exit 0,
  новые поля `jepa.*` присутствуют в metrics.json, значения конечны.

## Результаты

Reference-протокол: TinyShakespeare, `data/shakespeare-1024.bpe`, 2000 шагов,
batch 16, seq 64, dropout 0, eval_batches=8, lr=3e-4, grad_clip=1, warmup=101,
wd=0.1, Release AVX2, 4 потока, seeds 1234/1235.
`gemma4` ref2: 4.02768 / 4.03170 (mean 4.02969); ref5 4.03292 ± 0.02311,
fullval 4.08327. `qwen4` ref2: 3.63291 / 3.60615 (mean 3.61953); ref5 3.61841 ± 0.01120,
fullval 3.73838.

### gemma4 (`121_jepa2_g4_*`, 2 сида, 2000 шагов)

| run | seed | val loss | Δ к ref | acc | top5 | BPB | time, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref | 1234 | 4.02768 | — | 23.70% | 41.93% | 2.4588 | 303.0 |
| BYOL: next, λ=1, VICReg=0, lr_mult=5, normMSE | 1234 | 4.26066 | **+0.23298** | 19.51% | 37.97% | 2.6010 | 658.1 |
| ref | 1235 | 4.03170 | — | 23.30% | 41.63% | 2.4613 | 298.8 |
| BYOL: next, λ=1, VICReg=0, lr_mult=5, normMSE | 1235 | 4.25766 | **+0.22596** | 19.85% | 37.62% | 2.5992 | 586.9 |
| **BYOL mean±std** | | **4.25916 ± 0.00150** | **+0.22947 vs ref2** | 19.68% | 37.80% | 2.6001 | 622.5 |
| ref | 1234 | 4.02768 | — | 23.70% | 41.93% | 2.4588 | 303.0 |
| span8: mean_span K=8, λ=1, VICReg=0, lr_mult=5, normMSE | 1234 | 4.23089 | **+0.20321** | 19.63% | 37.82% | 2.5829 | 603.3 |
| ref | 1235 | 4.03170 | — | 23.30% | 41.63% | 2.4613 | 298.8 |
| span8: mean_span K=8, λ=1, VICReg=0, lr_mult=5, normMSE | 1235 | 4.20009 | **+0.16839** | 20.96% | 38.47% | 2.5641 | 545.3 |
| **span8 mean±std** | | **4.21549 ± 0.01540** | **+0.18580 vs ref2** | 20.30% | 38.15% | 2.5735 | 574.3 |
| ref | 1234 | 4.02768 | — | 23.70% | 41.93% | 2.4588 | 303.0 |
| masked_bidir: pretrain 1000 + finetune 1000 | 1234 | 4.92565 | **+0.89797** | 13.65% | 26.90% | 3.0070 | 434.5 |
| ref | 1235 | 4.03170 | — | 23.30% | 41.63% | 2.4613 | 298.8 |
| masked_bidir: pretrain 1000 + finetune 1000 | 1235 | 4.95371 | **+0.92201** | 14.32% | 28.16% | 3.0241 | 488.8 |
| **masked mean±std** | | **4.93968 ± 0.01403** | **+0.90999 vs ref2** | 13.99% | 27.53% | 3.0156 | 461.6 |

JEPA-метрики (среднее по 2 сидам, если не указано):

| run | steps (JEPA) | inv_mean | var_mean (final) | cov_mean | p_norm | z_norm | pred_grad |
|---|---:|---:|---:|---:|---:|---:|---:|
| BYOL next (`loss_kind=1`, MSE=2−2cos) | 2000 | 0.6186 (cos≈0.691) | 0 / 0 | 0 / 0 | 7.21 | 9.27 | 0.121 |
| span8 (`loss_kind=1`, MSE=2−2cos) | 2000 | 0.3508 (cos≈0.825) | 0 / 0 | 0 / 0 | 9.52 | 5.86 | 0.122 |
| masked_bidir (`loss_kind=0`, 1−cos) | 1000 | 0.7593 (cos≈0.241) | 0.234 (0.082/0.125 final) | 0.143 | 6.20 | 8.35 | 0.279 |

- **BYOL/next**: предиктор выучивается (cos≈0.69 против ≈0.004 в 120) при отдельном
  lr×5, λ=1 и без VICReg — значит, часть проблемы 120 была оптимизационной
  (общий lr и VICReg-конфликт). Но как aux-лосс λ=1 он разрушает CE: val хуже ref
  на +0.229 на обоих сидах.
- **mean_span K=8**: цель ещё предсказуемее (cos≈0.825), что подтверждает гипотезу
  о низкоэнтропийной «сводке будущего», но при λ=1 val всё равно хуже на +0.186.
- **masked/bidirectional**: pretrain-цель выучивается слабо (cos≈0.24), variance
  предсказаний коллапсирует (final 0.08–0.13) при VICReg=1; в pretrain-фазе
  causal-валидация ≈6.94–6.95 (уровень равномерного распределения), после 1000 шагов
  CE fine-tune val = 4.93–4.95 (для сравнения ref-траектория на шаге 1000: 4.265/4.272)
  — catastrophic forgetting/недостаток fine-tune, хуже ref на +0.91.
- **qwen4**: не запускался — на gemma4 все три варианта хуже ref, положительного
  сигнала для переноса нет; qwen4 JEPA дорог (~2200 с/сид в 120, teacher-forward).
- **Добор 5 сидов/fullval**: не выполнялся, критерий (лучше baseline на обоих сидах
  или Δ mean ≤ −0.005) не достигнут ни в одном варианте.

## Выводы и рекомендации

1. У JEPA-aux в причинной LM **есть learnable сигнал** в латентах (cos→0.69 для next,
   0.82 для mean_span) при достаточно мощном/отдельном предикторе (lr×5, λ=1, без
   VICReg), но использовать его как aux к CE в таком масштабе нельзя: λ=1 катастрофически
   ухудшает LM (+0.19…+0.23). В 120 при λ=0.1 эффект был нейтрально-отрицательным
   (gemma4 −0.0025 mixed, qwen4 +0.0042 хуже на обоих).
2. VICReg на предсказаниях с целью var=1 в 120 не работал (var падала) и, вероятно,
   мешал предиктору; при VICReg=0 и отдельном lr предиктор учится. Режим
   variance-target по std(z) реализован и покрыт тестом/smoke, но в 2000-шаговом
   прогоне не проверялся (не было положительного сигнала).
3. Masked/bidirectional JEPA pretraining (1000 JEPA + 1000 causal fine-tune) в текущем
   виде **не работает**: pretrain разрушает causal-способности (валидация ~6.95),
   fine-tune за 1000 шагов не восстанавливает качество (4.94 vs 4.03), цель
   предсказывается слабо (cos≈0.24), variance коллапсирует.
4. Рекомендация: **закрыть трек JEPA-aux для данного LM-протокола** в текущем виде.
   Если продолжать, то только с принципиально иной формулировкой (например,
   комбинировать JEPA только на ранней стадии с малым весом/расписанием, или
   contrastive/predictive coding на латентах без конкуренции с CE; для masked —
   отдельный mask-токен/архитектура без разрушения causal-внимания и существенно
   больший бюджет fine-tune). По имеющимся данным дальнейшие qwen4-прогоны и добор
   5 сидов не оправданы.

## Отклонения/проблемы

- Ветка `mech/121-jepa-v2` отсутствовала на старте; создана от `47db0ae`.
  Защищённые docs-файлы из `313d3a1` возвращены в worktree (не коммитились).
- `results/tessera_progress/120_jepa/` (tracked в `313d3a1`) в ветке `47db0ae`
  отсутствует; отчёт 120 читался через `git show 313d3a1:...`.
- VICReg-режим `target_std` и mean_span с `λ=1` проверены smoke/тестами, но не
  отдельными 2000-шаговыми прогонами (выбран бюджет 3 конфигураций на gemma4).
- Debug `Train`/`Qwen4` не завершились за 300 с общего вызова; Release AVX2 все
  четыре сьюта зелёные.
- В masked-pretrain блоки выбираются случайно и могут пересекаться (фактическая
  доля маскированных токенов ≤ 28%), маска-токен — id 0 (отдельного mask-токена в
  словаре нет).
- `invariance_*` при `loss_kind=1` — нормированный MSE, не `1−cos`.
- Артефакты: `results/tessera_progress/121_jepa_v2/` (логи, `driver.log`,
  `make_summary.py`, `summary_all.json`, `summary.txt`, `smoke/`),
  `results/tessera_progress/121_jepa2_g4_byol/`, `121_jepa2_g4_span8/`,
  `121_jepa2_g4_masked/`.
