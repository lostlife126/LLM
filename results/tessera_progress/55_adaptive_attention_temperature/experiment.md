# 55_adaptive_attention_temperature — адаптивная температура внимания (термодинамическое внимание)

## Гипотеза

Внимание можно рассматривать как распределение Гиббса по логитам `score / τ`:
низкая температура «замораживает» распределение (резкое внимание, низкая
энтропия), высокая — размывает его. Уверенный токен/голова может иметь свою
температуру. Проверяется лёгкая обучаемая per-query температура
`τ = exp(tanh_softcap(h·W, 2))` (эквивалентно `1/exp(g)` в терминах `exp(-g)`)
на слоях 1–3 пресета `tessera_4l_wide_hd64` при точном паритете бюджета
**1 536 132** параметров; при выключенном механизме или `τ=1` поведение
бит-в-бит прежнее.

Prior-art: temperature scaling / калибровка softmax (Hinton et al., 2015;
Guo et al., 2017); обучаемые температуры и энтропийные штрафы внимания
(entmax/sparsemax, learnable attention temperature, per-head temperature).
Новизна не заявляется: проверяется лёгкая адаптивная температура в
tiny-протоколе проекта (2000 шагов, seq 64), без нового состояния `KvCache`.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true`.
  - `attn_temp_layers=14` — битовая маска `(1<<1)|(1<<2)|(1<<3)`: активны
    слои 1, 2, 3; слой 0 — baseline.
  - per-query `W` на слой: `Linear(d_model=128 → n_heads=4)` без bias =
    512 параметров/слой; 3 слоя = **1536** новых параметров.
  - Компенсация: `ffn_hidden 657 → 656` убирает `4·3·128 = 1536` параметров
    FFN. Итог: **1 536 132** параметра (ровно как у `28_4l`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды: скрининг `1234, 1235`.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `attn_temp_layers` (маска
  слоёв, 0 — выключено) и `attn_temp_per_query` (false — per-head вектор,
  true — per-query проекция). Методы `uses_attention_temperature()`,
  `layer_uses_attention_temperature(layer)`; валидация отрицательной маски,
  битов вне `n_layers` и маски на `linear_attention`-слоях; учёт параметров в
  `parameter_count()`, `to_string()` (`attn_temp=14/query`), `operator==`;
  overrides `attn_temp_layers` и `attn_temp_per_query` в `by_name`.
- `src/nn/model.h`, `src/nn/model.cpp`: в `Attention` добавлен
  `attn_temp_weight_` (нулевая инициализация, RNG не тратится):
  - per-query: `raw = input @ W` формы `(batch, seq, heads)`;
  - per-head: `raw` — обучаемый вектор `n_heads` на слой, размноженный по
    токенам;
  - `g = tanh_softcap(raw, 2) = 2·tanh(raw/2)`, поэтому
    `τ = exp(g) ∈ (e^-2, e^2) ≈ (0.135, 7.39)` — температура ограничена,
    коллапс в 0/∞ невозможен; `inv_tau = exp(-g)`;
  - `queries *= inv_tau` (broadcast по `head_dim`) до `Q·K^T` — это
    эквивалентно `scores / τ`; в MLA тем же множителем масштабируются
    `q_nope` и `q_rope`.
  - Параметр попадает в `parameters()/collect()` под именем
    `block.<l>.attention.attn_temp_weight`, в `trainable_parameters()`,
    `freeze()` и оптимизатор штатно; `KvCache` не затронут (нового состояния
    нет, `kv_bytes` без изменений).
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`, запись/чтение
  `attn_temp_layers` и `attn_temp_per_query`; старые чекпоинты читаются с
  `0/false` (механизм выключен). `Train.ReadsOlderCheckpointFormat` обновлён
  (`v23_fields = 16`).

### Отклонения/упрощения

- Bias в per-query проекции отсутствует: чтобы попасть ровно в бюджет
  `1 536 132` (3 слоя × 512), а не превысить его; нулевой старт `W` даёт
  `τ=1` в точности. Это зафиксировано в отчёте.
- Entropy-бонус/штраф не добавлялся: контролировались штатные метрики
  энтропии/доли мёртвых голов; настройка — только ограниченная температура.
- Поддержаны оба режима (per-head и per-query) и MLA; в пресете выбран
  per-query на слоях 1–3.

## Синтетика

`Model.AdaptiveAttentionTemperatureSynthetic` (per-head, слой 0, `qk_norm=true`)
проверяет:
1. при `τ<1` (вес `-6`, насыщение до `e^-2≈0.135`) энтропия внимания ниже
   baseline (`τ=1`), при `τ>1` (`+6`, до `e^2≈7.39`) — выше; внимание не
   схлопывается ни в one-hot, ни в uniform;
2. при `τ=1` (нулевой вес) логиты бит-в-бит совпадают с выключенным
   механизмом (тот же seed);
3. экстремальные веса `±1e6` насыщают `tanh_softcap`, логиты и энтропия
   конечны (нет 0/∞/NaN);
4. backward: все градиенты конечны, градиент `attn_temp_weight` ненулевой.
Per-query градиенты и MLA проверяются в `Model.AdaptiveAttentionTemperatureWorks`.

## Тесты

- `Model.AdaptiveAttentionTemperatureSynthetic` — синтетика выше.
- `Model.AdaptiveAttentionTemperatureWorks`:
  `parameter_count()` пресета = **1 536 132** (базовый `tessera_4l_wide_hd64`
  тоже 1 536 132 и не изменён); 3 temp-тензора формы `(128,4)`; выключенный
  режим и `τ=1` бит-в-бит совпадают; forward конечен; причинность;
  `full forward == пошаговый KvCache`; `kv_bytes` совпадает с выключенным
  вариантом; backward — все градиенты конечны, все 3 temp-градиента
  ненулевые; валидация (отрицательная маска, слой вне `n_layers`, маска на
  `linear_attention`-слое); MLA forward/backward с temp.
- `Train.AdaptiveAttentionTemperatureTrainsAndCheckpoints`: overfit батча с
  включённым механизмом (40 шагов), параметры температуры обучились
  (ненулевые), save/load v23, совпадение `config`/`to_string`/логитов.
- `Train.ReadsOlderCheckpointFormat`: учтён `v23_fields = 16`, v1-чекпоинт
  читается с выключенным механизмом.
- Clean Debug (`out\build\msvc\llm_tests.exe`): `Model` 46/46, `Train` 45/45.
- Clean Release AVX2: сборка успешна; `Model` 46/46, `Train` 45/45.
- Smoke (2 шага, `params=1536132`): строка `model=... ffn=656 ...
  attn_temp=14/query ... params=1536132`; `metrics.json` — `params.total =
  1536132`, `checkpoint_bytes = 6148029`.

## Скрининг (2 сида, 1234–1235)

Запуск: `run_stage.ps1 -Experiment 55_adaptive_attention_temperature -Preset
'tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235
-GradClip 5.0 -Lr 0.0007`. Оба сида: `exit=0`, `metrics=True`, `params=1536132`;
elapsed 712.8 s и 572.3 s.

| seed | val loss (55) | `28_4l` | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39971 | 3.39530 | +0.00441 | 29.96 | 30.37% | 50.72% | 2.0755 | 0.1589 | 1.772 | 0.003783 | 712.1 |
| 1235 | 3.39911 | 3.38752 | +0.01159 | 29.94 | 30.22% | 51.17% | 2.0751 | 0.1913 | 1.745 | 0.003762 | 571.8 |
| **mean ± std** | **3.39941 ± 0.00042** | 3.39141 ± 0.00550 | **+0.00800** | 29.95 | 30.30% | 50.94% | 2.0753 | 0.1751 | 1.759 | 0.003772 | 641.9 |

Сравнение с 2-сидовой базой `28_4l`: acc 30.30% против 30.08%, top5 50.94%
против 50.66%, MRR 0.4045 против 0.4033, но BPB хуже (2.0753 против 2.0704),
context gain ниже (0.1751 против 0.1976), val loss хуже на **+0.00800** ната
на обоих сидах. `clip=0` на обоих сидах (`grad_norm_max` 4.292 / 3.163),
средний `grad_norm` 1.759 против 1.714. `update_ratio_mean` вырос до 0.00377
против 0.00228; temp-параметры попадают в группу `other` (1540 параметров
вместе с 4 `layer_output_scale`): `grad_norm` 0.154/0.143, `update_ratio`
0.000927/0.000955. `KvCache` без изменений: `kv_bytes_per_token=4096`,
`kv_bytes_runtime_alloc=114688`; `checkpoint_bytes=6148029`.

Контроль энтропии внимания и residual RMS (среднее по 2 сидам):

| слой | attention entropy (55) | attention entropy (`28_4l`) | residual RMS (55) | residual RMS (`28_4l`) |
|---|---:|---:|---:|---:|
| 0 | 0.391 | 0.363 | 1.490 | 1.507 |
| 1 | 0.564 | 0.568 | 1.840 | 1.815 |
| 2 | 0.568 | 0.600 | 2.199 | 2.118 |
| 3 | 0.683 | 0.684 | 4.082 | 3.984 |

Доля мёртвых голов 0 на всех слоях; энтропия без коллапса (слой 3 — глобальный,
0.683 против 0.684). Residual RMS слегка выше в глубоких слоях (+3.9% на слое 2,
+2.5% на слое 3).

Распределение температуры (веса `attn_temp_weight`, форма `128×4`, L2-норма
столбца на голову):

| seed | слой 1 (4 головы) | слой 2 | слой 3 |
|---|---|---|---|
| 1234 | 0.192–0.246 | 0.143–0.185 | 0.161–0.249 |
| 1235 | 0.168–0.261 | 0.132–0.273 | 0.167–0.240 |

Нормы столбцов малы (0.132–0.273): при RMS(h)≈1 это соответствует типичному
масштабу `|g|` порядка 0.1–0.3 и оценке `τ` около 1.14–1.31 (точное `τ`
ограничено `(0.135, 7.39)`); механизм выучивает лишь слабую модуляцию
температуры, без коллапса. Нулевой старт и малые веса объясняют, что
энтропия внимания практически не изменилась.

## Вывод

**Хуже `28_4l`**: средний val loss = **3.39941 ± 0.00042** против
**3.39141 ± 0.00550**, Δ = **+0.00800** ната; оба сида хуже (+0.0044 и
+0.0116), при этом разброс сидов маленький, а BPB и context gain также хуже.
Механизм реализован корректно (точный бюджет 1 536 132, синтетика
острота/размытие/границы/градиенты, причинность, `KvCache`, v23, MLA),
обучается стабильно (`clip=0`, градиенты конечны), но на tiny-протоколе
2000/seq64 выигрыша не даёт; дополнительная адаптивность температуры, судя по
малым весам и неизменной энтропии, почти не используется, а 1536 параметров
забраны у FFN.

**Рекомендация:** 5 сидов/fullval не запускать — отрицательный результат,
оснований для продвижения по протоколу 45–53 нет. Изменения оставлены в
рабочем дереве ветки `mech/55-adaptive-attention-temperature` без коммита;
`PLAN.md`/`README.md`/`summary.md`/`IDEAS.md` не менялись.

Артефакты: `results/tessera_progress/55_adaptive_attention_temperature/`
(`experiment.md`, `experiment.json`, `seed_1234/`, `seed_1235/` с `train.log`,
чекпоинтами и `*.metrics.json`), лог стадии
`results/tessera_progress/stage_55_adaptive_attention_temperature.log`,
smoke `out/build/smoke_struct/attn_temp.llmw*`.
