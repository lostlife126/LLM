# 53_anti_experts — анти-эксперты в MoE (вычитаемый вклад с обучаемым гейтом)

## Гипотеза

В FFN/MoE кроме обычных экспертов вводятся анти-эксперты, чей вклад
вычитается с обучаемым гейтом: `y = Σ_i g_i E_i(x) − anti_scale · Σ_j g_j⁻ A_j(x)`.
Модель получает возможность не только добавлять поправки, но и явно
подавлять мешающие шаблоны. Проверка — на базе `MoEFeedForward`, tiny-протокол
TinyShakespeare, 2 сида, бюджет ~1 536 132 параметра.

Prior-art: MoE с routed/shared экспертами (Shazeer et al., 2017; DeepSeekMoE,
Dai et al., 2024), гейтирование со знаковыми/отрицающими вкладами и
inhibitory-механизмы (в т.ч. signed/inhibitory event memory в ветке 47).
Новизна не заявляется: это лёгкий tiny-прототип «анти-экспертов» с отдельным
anti-router и sigmoid-гейтами в общем бюджете `28_budget_4l_wide_hd64`.

## Конфигурация

- Preset: `tessera_4l_wide_hd64_anti` — **1 536 132** параметра (ровно как
  `tessera_4l_wide_hd64` / `28_budget_4l_wide_hd64`).
- Каркас: 4 слоя, `d_model=128`, `n_heads=4/2`, `head_dim=64`, окно 16 у
  слоёв 0–2, глобальный слой 3 с partial RoPE 8 и theta=1e6,
  `sandwich_norm`, `layer_output_scale`, `qk_norm`, tied embeddings —
  как у `28_4l`.
- FFN заменён на MoE той же суммарной ёмкости: `n_routed_experts=2`,
  `top_k_experts=2`, `n_shared_experts=1`, `n_anti_experts=1`,
  `anti_top_k_experts=1`, `moe_ffn_hidden=164`, `moe_anti_scale=0.5`,
  softmax-скоринг положительных экспертов, отдельный anti-router с
  sigmoid-гейтами.
- Почему бюджет совпал: 4 эксперта ширины 164 (2 routed + 1 shared + 1 anti)
  дают `3·128·164·4 = 251 904` веса экспертов плюс router 256 и anti-router
  128 на слой = `252 288`, ровно столько же, сколько dense SwiGLU ширины 657
  (`3·128·657 = 252 288`). Остальные параметры (внимание, нормы, эмбеддинги)
  совпадают с `28_4l`; отличие от `28_4l` — dense FFN → MoE+anti, поэтому
  разница с `28_4l` включает и dense→MoE, и anti-компонент.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235; 5 сидов: 3.39715 ± 0.00741).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды скрининга: 1234, 1235.

### Контроль dense→MoE

- `28_4l` — dense SwiGLU (657).
- Наш пресет — matched-budget MoE+anti (2 routed top-2 + 1 shared + 1 anti,
  ширина 164), та же суммарная ёмкость и то же внимание/нормы.
- Отдельный прогон matched MoE без anti (`n_anti_experts=0`) в рамках
  скрининга не запускался; он нужен для выделения чистого anti-эффекта.
  Сравнение с `28_4l` поэтому отражает совокупный эффект dense→MoE+anti.
- Для контекста: `deepseek_v2` (MLA+MoE, 1 530 592, 5 сидов) даёт
  3.82123 ± 0.02217 (другой протокол без clip/lr override; MLA+MoE на
  tiny-бюджете проигрывает dense MLA на +0.1021).

## Реализация

- `src/nn/config.h/.cpp`: поля `n_anti_experts` (0 — выключено),
  `anti_top_k_experts`, `moe_anti_scale` (по умолчанию 1.0); `uses_anti_experts()`;
  валидация (anti требует MoE; `1 <= anti_top_k_experts <= n_anti_experts`;
  `0 < moe_anti_scale <= 4`; при `n_anti_experts=0` остальные anti-поля
  обязаны быть дефолтными); `parameter_count()` учитывает anti-эксперты как
  `n_anti_experts * 3*d_model*moe_ffn_hidden` + `d_model*n_anti_experts`
  anti-router; `to_string()` добавляет `/anti<N>top<K>s<scale>` только при
  включённом механизме; `operator==`; override-ключи `n_anti_experts`,
  `anti_top_k_experts`, `moe_anti_scale`; именованный пресет
  `tessera_4l_wide_hd64_anti`. Для MoE разрешены `sandwich_norm` и
  `layer_output_scale` (Block и parameter_count их уже поддерживают; старые
  MoE-пресеты не затронуты).
- `src/nn/model.h/.cpp`: в `MoEFeedForward` добавлены `anti_router_`
  (`Linear(d_model, n_anti_experts)`) и `anti_experts_` (`Mlp` той же ширины
  `moe_ffn_hidden`). Прямой проход:
  1. `anti_logits = anti_router_(x)`, `anti_scores = sigmoid(anti_logits)` —
     гейты ограничены (0, 1), поэтому anti-вклад не может взорваться;
  2. для каждого токена выбираются top `anti_top_k_experts` по `anti_scores`
     (detached argmax-маска, как у обычного MoE-router);
  3. `g_j⁻ = anti_scores_j * mask_j`; `anti_out = Σ_j g_j⁻ A_j(x)`;
  4. `output -= moe_anti_scale * anti_out` после положительных routed- и
     shared-экспертов.
  При `n_anti_experts=0` ни параметры, ни операции не создаются — старая
  MoE/FFN-ветка бит-в-бит прежняя. Anti-параметры попадают в
  `collect()/parameters()/trainable_parameters()`, поддерживают
  `enable_lora()/merge_lora()/freeze()`.
- `src/nn/kv_cache.*`: не изменялся; anti-эксперты не имеют временного
  состояния, `kv_bytes()` совпадает с конфигом без anti.
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение
  `n_anti_experts` (int64), `anti_top_k_experts` (int64), `moe_anti_scale`
  (float); старые чекпоинты читаются с `n_anti_experts=0`,
  `anti_top_k_experts=0`, `moe_anti_scale=1.0` (механизм выключен).
- `ModelConfig::by_name`: `tessera_4l_wide_hd64_anti` и
  `tessera_4l_wide_hd64:<override-строка>` дают одинаковый конфиг.

### Отклонения/упрощения

- Anti-гейты — sigmoid (а не softmax) с top-k маской: при `n_anti_experts=1`
  softmax по одному дал бы константный гейт 1 и почти нулевой градиент
  router; sigmoid даёт обучаемый гейт в (0, 1) и ненулевой градиент.
- Anti-эксперты используют ту же ширину `moe_ffn_hidden`, что и обычные
  эксперты; отдельного `anti_ffn_hidden` нет.
- Anti-router не адаптируется LoRA (как и обычный `router_` MoE); LoRA
  навешивается на anti-эксперты.
- MoE-валидатор расширен на `sandwich_norm`/`layer_output_scale` (ранее
  запрещены, хотя Block/parameter_count их поддерживали) — чтобы пресет
  сохранял каркас `28_4l` и точный бюджет.
- Отдельной метрики anti-гейтов в `metrics.json` нет; активность/вес
  anti-параметров оцениваются по сохранённым чекпоинтам (нормы весов).

## Тесты

- `Model.SyntheticAntiExperts` (синтетика на `MoEFeedForward`, d_model=8):
  - при скопированном положительном эксперте в anti-эксперт и нулевом
    anti-router (`sigmoid(0)=0.5`, `scale=1`) выход равен
    `base − 0.5·anti` (max diff < 1e-4);
  - при anti-gate → 0 (logit −100) выход совпадает с базовым MoE (< 1e-5);
  - `n_anti_experts=0` не создаёт anti-параметров;
  - backward даёт конечные ненулевые градиенты anti-router и anti-эксперта;
    шаг по anti-router меняет anti-гейт и выход; выходы конечны.
- `Model.AntiExpertsWork`:
  - `parameter_count()` пресета = **1 536 132**; старые пресеты
    (`tessera_4l_wide_hd64` 1 536 132, `deepseek_v2` 1 530 592,
    `deepseek_v3` 1 538 320) не изменились; `to_string()` старых конфигов не
    содержит `anti`;
  - `by_name` именованного пресета и override-строки дают равные конфиги;
  - forward конечен, причинность сохранена, полный forward == пошаговый
    `KvCache` (< 1e-3), `kv_bytes` без изменений;
  - backward: все градиенты конечны, anti-router и anti-эксперт получают
    ненулевые градиенты;
  - валидация отклоняет некорректные anti-поля и принимает выключение.
- `Train.AntiExpertsTrainAndCheckpoints`: overfit батча с anti, anti-router
  меняется при обучении, save/load v23, совпадение конфига/`to_string`/логитов.
- Обновлён `Train.ReadsOlderCheckpointFormat`: `v23_fields = 8+8+4 = 20`,
  старый v1-чекпоинт читается с выключенным anti.
- Clean Debug: `Model` 46/46, `Train` 45/45 — зелёные.
- Clean Release AVX2: сборка всех целей (122/122) успешна.
- Smoke (2 шага, preset `tessera_4l_wide_hd64_anti`, batch 4, seed 1234,
  `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): `params=1536132`,
  `trainable=1536132`, `model` содержит
  `moe=2/top2/shared1(h=164)/anti1top1s0.5`; чекпоинт и `metrics.json`
  созданы; `val_loss=6.8474` (2 шага, smoke).

## Результаты скрининга (2 сида, 1234–1235)

Команда:
`& results\tessera_progress\run_stage.ps1 -Experiment 53_anti_experts -Preset tessera_4l_wide_hd64_anti -Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.

Оба сида завершились с `exit=0`, `metrics=True`, `params=1536132`
(1234: 681.4 с, 1235: 706.7 с).

| seed | val loss (anti-MoE) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39948 | 3.39530 | +0.00418 | 29.95 | 29.77% | 50.19% | 2.07531 | 0.1972 | 1.740 | 0.004149 | 680.5 |
| 1235 | 3.39407 | 3.38752 | +0.00655 | 29.79 | 30.12% | 50.86% | 2.07201 | 0.1649 | 1.747 | 0.004139 | 706.0 |
| **mean ± std** | **3.39678 ± 0.00383** | 3.39141 ± 0.00550 | **+0.00537** | 29.87 | 29.95% | 50.52% | 2.07366 | 0.1811 | 1.744 | 0.004144 | 693.2 |

Дополнительно: MRR 0.4001 (1234) / 0.4042 (1235), mean 0.4022 против
0.4033 у базы; `ppl` 29.87 против 29.71; `grad_norm_max` 3.044 / 3.157;
`grad_clip_events=0` на обоих сидах; `update_ratio` ~0.004144 — примерно в
1.82 раза выше, чем у dense-базы (0.002276); среднее время 693.2 с/сид
против 638.0 с на тех же двух сидах (разница включает шум загрузки и
дополнительные MoE/anti-эксперты). `validation_gate_open_fraction` в
`metrics.json` равен `[1,1,1,1]` — это доля положительных положительных
gate-весов (top-2 из 2 routed всегда выбирает оба эксперта), не активность
anti-гейтов.

### Активность/вес anti-экспертов (по чекпоинтам)

Чекпоинт 1234 — step 2000, 1235 — сохранён best-step 1800. Все нормы
конечны; anti-параметры не выродились и не взорвались:

| сид | router L2 | anti_router L2 | experts mean\|w\| | anti_experts mean\|w\| | shared L2 |
|---|---:|---:|---:|---:|---:|
| 1234 | 1.340 | 1.151 (0.86×) | 0.01998 | 0.02076 | 11.74 |
| 1235 | 1.388 | 1.203 (0.87×) | 0.01988 | 0.02073 | 11.78 |

По слоям anti-router L2: 1234 — 0.555 / 0.536 / 0.561 / 0.644; 1235 —
0.586 / 0.611 / 0.568 / 0.639 (router L2 ~0.61–0.74). Нормы anti-router
сопоставимы с обычным router (~86–87%), anti-эксперт по среднему модулю
весов немного крупнее routed-экспертов (~1.04×), т.е. anti-ветка реально
обучается. Residual RMS по слоям: 1234 — 1.551 / 1.894 / 2.194 / 4.082,
1235 — 1.553 / 1.917 / 2.277 / 4.207 против 1.538 / 1.801 / 2.101 / 3.958
и 1.477 / 1.828 / 2.134 / 4.010 у dense-базы; роста в разы/NaN нет,
клиппирование не срабатывало.

## Вывод

**Хуже `28_4l`**: на обоих сидах анти-экспертный matched-budget MoE
проигрывает dense-базе — 1234: +0.00418 ната, 1235: +0.00655; средний
val loss 3.39678 ± 0.00383 против 3.39141 ± 0.00550 (+0.00537 ната). BPB
хуже на +0.00328 (2.07366 против 2.07038), context gain ниже
(0.1811 против 0.1976), acc/top5/MRR немного ниже. Обучение стабильно:
`clip_events=0`, все градиенты конечны, residual RMS и веса anti-ветки
в разумных пределах, `update_ratio` выше в ~1.8 раза. Оба сида в худшую
сторону — оснований для добора до 5 сидов/fullval нет.

Ограничение вывода: сравнение с `28_4l` одновременно включает замену dense
FFN на MoE (2 routed top-2 + 1 shared + 1 anti, ширина 164) и собственно
anti-эксперт; matched MoE-контроль без anti (`n_anti_experts=0`) на 2 сидах
не запускался. Для чистой изоляции anti-эффекта (и проверки других
`moe_anti_scale`/числа anti-экспертов) нужен отдельный matched MoE-контроль;
negative result скрининга сохранён, код и тесты оставлены в ветке
`mech/53-anti-experts`.
