# 115_c9_moe_control — matched MoE-контроль без anti для `53_anti_experts`

## Цель

Закрыть пробел отчёта `53_anti_experts`: там сравнение `tessera_4l_wide_hd64_anti`
(2 routed top-2 + 1 shared + 1 anti, ширина 164) шло только с dense-базой
`28_budget_4l_wide_hd64` (`tessera_4l_wide_hd64`), поэтому разница смешивала
dense→MoE и собственно anti-эксперт. Нужен matched-budget MoE без anti
(`n_anti_experts=0`) на тех же сидах/протоколе, чтобы выделить чистый
anti-эффект: `53_anti − matched_moe_control`.

## Конфиг matched MoE-контроля

Пресет-база `tessera_4l_wide_hd64_anti` с override (код ветки менять не
потребовалось — все ключи уже поддержаны):

`tessera_4l_wide_hd64_anti:n_routed_experts=3,top_k_experts=2,n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,moe_anti_scale=1.0`

- **Основной контроль (top2)**: `n_routed_experts=3`, `top_k_experts=2`,
  `n_shared_experts=1`, `n_anti_experts=0`, `anti_top_k_experts=0`,
  `moe_anti_scale=1.0`, `moe_ffn_hidden=164`, softmax-роутер положительных
  (как у 53), тот же 4-слойный wide_hd64-каркас (sandwich_norm,
  layer_output_scale, qk_norm, tied embeddings, окно 16, partial RoPE 8 на
  слое 3).
- **Параметры**: 3 routed × `3·128·164` = 188 928 + router `128·3` = 384 +
  shared `3·128·164` = 62 976 → 252 288 на слой, ровно как dense SwiGLU
  ширины 657 (`3·128·657 = 252 288`) и как 53 (4 эксперта ×164 + 256 + 128).
  `parameter_count()` = **1 536 132** — совпадает с 53 и 28_4l.
- **Anti-параметров нет**: `model` в логе/метриках —
  `... moe=3/top2/shared1(h=164) ... params=1536132` (без `/anti...`);
  в `metrics.json` `parameter_groups` не содержит имён с `anti`.
- Валидация при `n_anti_experts=0` требует `anti_top_k_experts=0`,
  `moe_anti_scale=1.0` — override это соблюдает.
- **Дополнительный контроль (top3, опционально)**:
  тот же override с `top_k_experts=3`
  (`...n_routed_experts=3,top_k_experts=3,n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,moe_anti_scale=1.0`),
  те же 1 536 132 параметра, но активны все 3 routed + 1 shared (4 эксперта
  ширины 164 против 3 у top2-контроля и 2 routed + 1 shared + 1 anti у 53).

## Сборка / тесты / smoke

Код ветки не менялся (override-путь и валидация уже есть).

- Release AVX2 пересобран: `out/build/msvc-release-avx2`, сборка успешна
  (exit 0, последний шаг 63/64 — линковка `llm_tests.exe`), лог
  `results/tessera_progress/115_build_rel.log` (батник `115_build_rel.bat`),
  ошибок нет.
- `llm_tests Model`: **46/46** зелёные (`115_test_model_rel.log`), включая
  `Model.SyntheticAntiExperts` и `Model.AntiExpertsWork`.
- `llm_tests Train`: **45/45** зелёные (`115_test_train_rel.log`), включая
  `Train.AntiExpertsTrainAndCheckpoints` и
  `Train.TesseraPresetsTrainAndCheckpoint`.
- Smoke (2 шага, batch 4, seed 1234, `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`,
  основной top2-контроль): `exit=0`, `params=1536132`,
  `обучаемых=1536132`, модель `moe=3/top2/shared1(h=164)`, anti-параметров
  нет; `val_loss=6.8405` (2 шага, smoke). Лог: `115_smoke_control.log`,
  чекпоинт `115_smoke_control.llmw*`.
- Debug не пересобирался: исходники не менялись; Release-тесты покрывают
  весь anti/MoE-функционал.

## Протокол скрининга

`run_stage.ps1`, TinyShakespeare (`shakespeare-1024.bpe`), 2000 шагов,
batch 16, seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`,
Release AVX2, 4 потока, `grad_clip=5.0`, `lr=0.0007`, `weight_decay=0.1`
(дефолт), сиды 1234, 1235. Оба прогона — `exit=0`, `metrics=True`.

Команда:
`& results\tessera_progress\run_stage.ps1 -Experiment '115_c9_moe_control' -Preset 'tessera_4l_wide_hd64_anti:n_routed_experts=3,top_k_experts=2,n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,moe_anti_scale=1.0' -Base tessera_4l_wide_hd64 -Parent 53_anti_experts -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`

Время: seed 1234 — 445.3 с, seed 1235 — 540.5 с (быстрее 53: активны 3
эксперта против ~4).

## Результаты (screening, 2 сида)

Метрика — `loss.validation_final` (как в отчёте 53). mean ± sample std
(ddof=1).

### Сводная таблица

| Эксперимент | Конфиг FFN | seed 1234 | seed 1235 | mean ± std | Δ к 28_4l |
|---|---|---:|---:|---:|---:|
| `115_c9_moe_control` (top2) | MoE 3 routed top2 + 1 shared, h=164, anti=0, 1 536 132 | 3.40090 | 3.39416 | **3.39753 ± 0.00477** | **+0.00612** |
| `53_anti_experts` | MoE 2 routed top2 + 1 shared + 1 anti, h=164, scale 0.5, 1 536 132 | 3.39948 | 3.39407 | **3.39678 ± 0.00383** | **+0.00537** |
| `28_budget_4l_wide_hd64` (база) | dense SwiGLU h=657, 1 536 132 | 3.39530 | 3.38752 | **3.39141 ± 0.00550** | 0 |
| `115_c9_moe_control_top3` (опц.) | MoE 3 routed top3 + 1 shared, h=164, anti=0, 1 536 132 | 3.40382 | 3.39254 | **3.39818 ± 0.00798** | **+0.00677** |

### Разности (Δ val loss, нат)

| Δ | seed 1234 | seed 1235 | mean |
|---|---:|---:|---:|
| **чистый anti-эффект: 53 − control(top2)** | **−0.00142** | **−0.00009** | **−0.00075** |
| dense→MoE: control(top2) − 28_4l | +0.00560 | +0.00664 | **+0.00612** |
| 53 − 28_4l | +0.00418 | +0.00655 | +0.00537 |
| control(top3) − 28_4l | +0.00852 | +0.00502 | +0.00677 |
| 53 − control(top3) | −0.00434 | +0.00153 | −0.00141 |
| control(top3) − control(top2) | +0.00292 | −0.00162 | +0.00065 |

Знак «минус» в первой строке = anti чуть лучше matched-контроля; величина
−0.00075 ната значительно меньше разброса между сидами (std ~0.004–0.008),
т.е. в пределах шума.

### Детальные метрики (основной top2-контроль)

| seed | val loss | ppl | acc | top5 | BPB | MRR | grad_norm mean/max | clip | update_ratio | ctx gain | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40090 | 29.991 | 29.76% | 50.22% | 2.07617 | 0.4011 | 1.708 / 3.054 | 0 | 0.004148 | 0.1674 | 444.8 |
| 1235 | 3.39416 | 29.790 | 30.17% | 50.72% | 2.07206 | 0.4047 | 1.737 / 3.157 | 0 | 0.004148 | 0.1990 | 540.1 |
| **mean** | **3.39753** | 29.89 | 29.97% | 50.47% | 2.07412 | 0.4029 | 1.723 / 3.106 | 0 | 0.004148 | 0.1832 | 492.5 |

Для сравнения (53 anti): loss 3.39678 ± 0.00383, ppl 29.87, acc 29.95%,
top5 50.52%, BPB 2.07366, MRR 0.4022, grad_norm 1.744 (max 3.044/3.157),
clip 0, update_ratio 0.004144, ctx gain 0.1811, 693.2 с/сид. У 28_4l:
loss 3.39141 ± 0.00550, ppl 29.71, acc 30.08%, top5 50.66%, BPB 2.07038,
MRR 0.4033, grad_norm 1.714 (max 3.196/3.212), clip 0, update_ratio 0.002276,
ctx gain 0.1976, 638.0 с/сид.

Детали top3-контроля: 1234 — loss 3.40382, ppl 30.079, acc 30.47%, top5
50.32%, BPB 2.07796, MRR 0.4043, grad_norm 1.754, ctx gain 0.1361, 475.1 с;
1235 — loss 3.39254, ppl 29.741, acc 30.03%, top5 50.78%, BPB 2.07107,
MRR 0.4031, grad_norm 1.738, ctx gain 0.2073, 460.7 с; clip=0 на обоих,
update_ratio 0.004143/0.004144, `params=1536132`, anti-параметров нет.

## Вывод

1. **Чистый эффект anti-экспертов ≈ 0, возможно чуть положительный**:
   `53 − matched_moe_control(top2) = −0.00075` ната (1234: −0.00142,
   1235: −0.00009). Оба сида в пользу 53, но величина на порядок меньше
   шума сидов; уверенного выигрыша/проигрыша от anti на 2 сидах нет.
2. **Вся деградация 53 относительно 28_4l объясняется заменой dense FFN→MoE**:
   matched MoE-контроль без anti проигрывает dense-базе на **+0.00612**
   (1234: +0.00560, 1235: +0.00664), то есть даже чуть сильнее, чем 53
   (+0.00537). Anti-эксперт не является причиной проигрыша; negative result
   53 относится к MoE-форме FFN при этом бюджете, а не к anti-механизму.
3. **Активная ёмкость не объясняет MoE-штраф**: top3-контроль (4 активных
   эксперта, как у 53 по числу активных ветвей) ещё хуже — +0.00677 к 28_4l
   (разница с top2: +0.00065, в шуме). Роутинг/top-k и дробление FFN на
   эксперты ширины 164 — источник штрафа ~0.006 ната на этом протоколе.
4. `update_ratio` у обоих контролей (~0.00414) такой же, как у 53, и
   ~1.82× выше dense-базы — это свойство MoE-ветки, не anti.

**Рекомендация**: не считать anti-эксперты отрицательным результатом по
существу — на matched-бюджете они нейтральны (≈−0.0008, шум). Для
практического выигрыша нужен эффект > шума (~0.005 ната, т.е. 5+ сидов);
на 2 сидах оснований для добора/тюнинга anti нет. Если развивать
MoE-архитектуру дальше — сначала лечить dense→MoE-штраф (+0.006), а не
anti-компонент. `53` как «хуже 28_4l» остаётся верным для системы целиком,
но атрибуция «anti хуже» снимается: виноват MoE-контроль без anti.

## Файлы

- `experiment.json` (основной контроль), `experiment.json` в
  `115_c9_moe_control_top3/` (опц. контроль) — от `run_stage.ps1`.
- `summary_screening.json` — сводка per-seed/mean/std/Δ для control(top2),
  control(top3), 53, 28_4l; скрипт `analyze_c9.py`.
- Логи: `stage_115_c9_moe_control.log`,
  `stage_115_c9_moe_control_top3.log`, `115_build_rel.log`,
  `115_test_model_rel.log`, `115_test_train_rel.log`,
  `115_smoke_control.log`.
- Чекпоинты/метрики: `seed_1234/`, `seed_1235/` в
  `115_c9_moe_control/` и `115_c9_moe_control_top3/`.

## Отклонения / замечания

- Правок кода и тестов не потребовалось: override существующего пресета
  принимает нужную конфигурацию, `validate()` проходит, параметры
  1 536 132, anti-параметров нет.
- Ветка не коммитилась; `PLAN.md`, `README.md`, `summary.md`, `IDEAS.md`,
  `results/reference_5seeds/` не затрагивались.
- Второй контроль (top3) запущен дополнительно (не был обязателен);
  `n_shared=2` не запускался (даёт 252 160 весов FFN на слой, т.е. −128
  параметров на слой и не совпадает по бюджету — 1 535 620 вместо 1 536 132).
- 2 сида — screening; статистическая значимость разницы в 0.0008 не
  заявляется.
- Протокольная метрика — `validation_final`, как в 53: у top2-контроля
  best совпадает с final (оба сида, step 2000), у top3-контроля best на
  step 1800 (1234: 3.40101, 1235: 3.38869), но в таблицах везде
  `validation_final` для сопоставимости с 53 и 28_4l.
- Время top2-контроля (445/540 с) меньше 53 (681/706 с) — ожидаемо из-за
  3 активных экспертов вместо 4 и меньше anti-ветки; на сравнение loss не
  влияет (шаги/батч те же).
