# 54_divisive_normalization — взвешенная делительная нормализация (латеральное торможение / gain control)

## Гипотеза

Нейронные сети с gain control (делительной нормализацией) подавляют слабые каналы
в присутствии сильных и насыщают общий контраст: `y_c = x_c / (σ + (Σ_j w_j |x_j|^p)^{1/p})`.
В отличие от RMSNorm, пул контекстный (взвешенная по обучаемым каналам норма), а `σ`
даёт мягкое насыщение. Проверяется лёгкая token-wise версия без нового состояния
`KvCache`: сначала синтетика gain control (контраст/насыщение/латеральное торможение),
затем `28_4l` + делительная нормализация на 0–2 слоях, 2 сида, с контролем residual
RMS и энтропии внимания.

Prior-art: divisive normalization / contrast gain control — Heeger (1992),
Carandini & Heeger (2012); нормализация в нейросетях (RMSNorm/LayerNorm).
Новизна не заявляется: проверяется лёгкая взвешенная делительная нормализация
в tiny-протоколе проекта.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3`
  (слои 1 и 2: `divnorm_layers = (1<<1)|(1<<2) = 6`; `divnorm_targets = 1|2 = 3` —
  выход внимания и выход FFN до residual-add).
- Фактическое число параметров: **1 535 116** (проверено `parameter_count()`,
  `params=1535116` в smoke и metrics). Расчёт: baseline `tessera_4l_wide_hd64`
  (`ffn_hidden=657`) = 1 536 132; `ffn_hidden -1` = −4×3×128 = −1536;
  4 активных места × (d_model 128 весов каналов + `sigma_raw` 1 + `gain_raw` 1)
  = +520; итого 1 536 132 − 1536 + 520 = 1 535 116 (на 1016 ниже бюджета,
  компенсация через `ffn_hidden=656`).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на 1234–1235;
  5 сидов: 3.39715 ± 0.00741).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64,
  dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды скрининга: `1234, 1235`.

## Реализация

- `src/nn/config.h/.cpp`: поля `divnorm_layers` (битовая маска слоёв),
  `divnorm_targets` (битовая маска целей: 1 — attention, 2 — mlp),
  `uses_divnorm()`, `divnorm_at_layer()`, `divnorm_on_attention()`,
  `divnorm_on_mlp()`, `divnorm_site_count()`, `divnorm_parameter_count()`;
  валидация (отрицательные маски, targets без layers, targets вне битов 0..1,
  биты слоёв вне `n_layers`), `to_string()` (`divnorm=6/3`), `operator==`,
  override-ключи `divnorm_layers` / `divnorm_targets` в `ModelConfig::by_name`.
  По умолчанию механизм выключен (`0/0`), baseline не меняется.
- `src/nn/model.h/.cpp`: класс `DivNorm` и включение в `Block` для выходов
  внимания/FFN (до `dropout`/post-norm/residual-add). Формула:
  - `w = softmax(channel_logits)` — обучаемые неоднородные веса каналов, `w_j > 0`, `Σ w_j = 1`;
  - `s = sqrt(Σ_j w_j x_j^2 + eps)` — взвешенная L2-норма (фиксированное `p=2`, `eps=norm_eps`);
  - `σ = softplus(sigma_raw)`, старт `0.1`; `gain = exp(gain_raw)`, старт `1`;
  - `y = gain * x / (σ + s)`.
  Параметры на место: `channel_logits` (d_model), `sigma_raw` (1), `gain_raw` (1).
  Модуль создаётся только для активных `(layer, target)`; `collect()`/`freeze()`/
  `parameters()`/`trainable_parameters()`/оптимизатор получают новые параметры
  штатно (имена `block.<l>.divnorm_attention.*`, `block.<l>.divnorm_mlp.*`).
- `KvCache` не затронут: нормализация token-wise по каналам, нового состояния нет;
  `kv_bytes` совпадает с выключенным вариантом (проверено тестом).
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение
  `divnorm_layers`, `divnorm_targets`; старые чекпоинты читаются с `0/0`
  (механизм выключен). `Train.ReadsOlderCheckpointFormat` обновлён (`v23_fields=16`).

Отклонения/упрощения:
- `p` фиксировано равным 2 (взвешенная L2-норма), а не обучаемое: в задаче это
  допустимый вариант; неоднородные обучаемые веса, `σ` и `gain` сохранены.
- Пул только по каналам (token-wise), без causal-пула по соседним позициям и без
  нового состояния `KvCache` — выбранный по условию задачи более простой вариант.

## Синтетика gain control

`Model.DivNormGainControlSynthetic` (равные веса, `p=2`, `σ=0.1`, `gain=1`):
1. Выход совпадает с `x / (0.1 + RMS)` (согласование с известной нормой; допуск 1e-5);
2. линейный режим при малом масштабе: `y(2x) ≈ 2 y(x)`;
3. насыщение при большом масштабе: `y(200x)/y(100x)` в `(0.999, 1.002)` (не 2);
4. латеральное торможение: сильный канал (`5.0`) подавляет слабый (`0.1`) более чем в 5 раз;
5. нулевой вход даёт конечный ноль (нет NaN/деления на ноль, `eps` в знаменателе).

## Тесты

- `Model.DivNormGainControlSynthetic` — синтетика выше.
- `Model.DivisiveNormalizationWorks` — выключенный режим бит-в-бит baseline;
  `parameter_count()` пресета = 1 535 116; наличие 12 тензоров divnorm (4×(128+2));
  forward конечен; причинность; `full forward == пошаговый KvCache`; `kv_bytes`
  без изменений; backward — все градиенты конечны, градиенты `channel_logits`,
  `sigma_raw`, `gain_raw` ненулевые; валидация (5 отрицательных случаев).
- `Train.DivisiveNormalizationTrainsAndCheckpoints` — overfit батча с включённым
  механизмом (40 шагов), save/load v23, совпадение конфига/`to_string`/логитов.
- `Train.ReadsOlderCheckpointFormat` — чтение v1 после добавления v23-полей.
- Debug (`out\build\msvc\llm_tests.exe`): `Model` 46/46, `Train` 45/45.
- Clean Debug и clean Release AVX2 — успешно. Release: `Model` 46/46, `Train` 45/45.
- Smoke (2 шага, `params=1535116`): `model=... ffn=656 ... divnorm=6/3 ... params=1535116`,
  `параметров: 1535116`, exit=0.

## Скрининг (2 сида, 1234–1235)

Запуск: `run_stage.ps1 -Experiment 54_divisive_normalization -Preset
'tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds 1234,1235
-GradClip 5.0 -Lr 0.0007`. Оба сида: `exit=0`, `metrics=True`, `params=1535116`,
`elapsed` 441.9 s и 559.1 s.

| seed | val loss (DN) | `28_4l` (родитель) | Δ к родителю | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40134 | 3.39530 | +0.00604 | 30.00 | 30.26% | 50.40% | 2.0764 | 0.1586 | 1.776 | 0.002218 | 441.2 |
| 1235 | 3.38509 | 3.38752 | −0.00243 | 29.52 | 30.25% | 51.48% | 2.0665 | 0.1712 | 1.735 | 0.002425 | 558.5 |
| **mean ± std** | **3.39322 ± 0.01149** | 3.39141 ± 0.00550 | **+0.00181** | 29.76 | 30.25% | 50.94% | 2.0715 | 0.1649 | 1.755 | 0.002322 | 499.9 |

Дополнительно: MRR 0.4043 / 0.4057 (среднее 0.4050 против 0.4033 у `28_4l`),
ECE 0.0268 / 0.0297 (среднее 0.0283), `grad_norm_max` 9.937 (seed 1234, 2 clip-события
= 0.1% шагов) и 3.172 (seed 1235, 0 clip), `grad_cosine_mean` 0.0698 / 0.0699.
`norm`-группа (в неё попали divnorm-параметры по имени): 2696 параметров против
2176 у baseline (+520), `grad_norm` 0.0690 / 0.0759, `update_ratio` 0.000202 / 0.000170.
`KvCache`: `kv_bytes_per_token=4096`, `kv_bytes_runtime_alloc=114688` — без изменений;
`checkpoint_bytes=6144383` (меньше эталона из-за `ffn_hidden=656`).

Контроль норм и внимания (validation, среднее по 2 сидам):

| слой | residual RMS (DN) | residual RMS (`28_4l`) | attention entropy (DN) | attention entropy (`28_4l`) |
|---|---:|---:|---:|---:|
| 0 | 1.495 | 1.507 | 0.396 | 0.363 |
| 1 | 1.851 | 1.815 | 0.582 | 0.568 |
| 2 | 2.208 | 2.118 | 0.576 | 0.600 |
| 3 | 4.106 | 3.984 | 0.678 | 0.684 |

Остаточный поток слегка выше в глубоких слоях (до ~+4% на слое 2 и ~+3% на слое 3),
энтропия внимания без коллапса (доля мёртвых голов 0 на всех слоях), но context gain
ниже: 0.1649 против 0.1976 у `28_4l`. Выраженного подавления/взрыва градиентов нет
(один выброс `grad_norm` до 9.94 у seed 1234 дал 2 клипа; seed 1235 стабилен).

## Вывод

**Ничья / в пределах шума, пользы не видно.** По 2 сидам mean ± std = **3.39322 ± 0.01149**
против **3.39141 ± 0.00550** у `28_4l`, Δ = **+0.00181** (1234 хуже на +0.0060, 1235 лучше
на −0.0024 — знак меняется, разброс сидов в 6 раз больше среднего Δ). Механизм обучается
и стабилен (все градиенты конечны, `sigma_raw`/`gain_raw`/`channel_logits` получают
ненулевой градиент; синтетика gain control/латерального торможения проходит), но на
tiny-протоколе 2000/seq64 он не даёт выигрыша, слегка снижает context gain и немного
поднимает residual RMS в глубоких слоях. При этом на seed 1234 один раз сработал clip.

**Рекомендация:** 5 сидов/fullval не запускать — кандидат нейтральный (ничья),
оснований для продвижения по протоколу 45–53 нет. Изменения оставлены в рабочем дереве
ветки `mech/54-divisive-normalization` без коммита; `PLAN.md`/`README.md`/`summary.md`/
`IDEAS.md` не менялись.

Артефакты: `results/tessera_progress/54_divisive_normalization/` (`experiment.md`,
`experiment.json`, `seed_1234/`, `seed_1235/` с `train.log`, чекпоинтами и
`*.metrics.json`), лог стадии `results/tessera_progress/stage_54_divisive_normalization.log`.
