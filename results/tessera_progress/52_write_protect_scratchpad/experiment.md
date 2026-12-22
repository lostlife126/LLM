# 52_write_protect_scratchpad — writer-reader scratchpad с write-protect

## Гипотеза

Регистровый файл/scratchpad, где у слота есть обучаемый write-protect и
read-before-write, а мягкие операции keep/overwrite/erase выбираются
контрастивным гейтом. Прототипы 38/39/44 упрощали операции записи;
write-protect может дать устойчивую долгую память без коллапса на
длинном контексте. Проверка: синтетика copy/associative recall, затем
2000 шагов TinyShakespeare seq64 (2 сида).

Prior-art: Neural Turing Machines (Graves et al., 2014), Differentiable
Neural Computers (Graves et al., 2016), идеи read-before-write и
write-protect/erase gates в дифференцируемой памяти. Новизна не
заявляется — проверяется лёгкий tiny-прототип в бюджете 1.536M.

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1`
  (база `tessera_4l_wide_hd64`, `ffn_hidden=657`).
- Параметры: **1 536 132** (точно как `28_budget_4l_wide_hd64`).
  Scratchpad: 4 слота × rank 8 на слое 1 = 6 144 параметра
  (`4*d*r` key/value/query/out = 4 096; `3*d*S` keep/overwrite/erase
  = 1 536; `d*S` write-protect = 512). Компенсация: `ffn_hidden`
  657 → 653 (−4 × 3 × 128 × 4 слоя = −6 144).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов,
  batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока.
- Сиды: 1234, 1235.

## Реализация

- `src/nn/config.h/.cpp`: поля `scratch_slots`, `scratch_rank`,
  `scratch_layer` (по умолчанию 0/0/-1 — механизм выключен),
  `uses_scratchpad()`, валидация (`slots>=2`, `rank in (0,d_model]`,
  `layer in [0,n_layers)`, только dense-модели без MLA/MoE/Qwen3.5),
  вклад в `parameter_count()`, `to_string()` (`scratch=4x8@1`),
  `operator==`, override-ключи `scratch_slots/scratch_rank/scratch_layer`.
  Существующий register file 44 не изменён.
- `src/nn/model.h/.cpp`: `Model::scratch_forward` и проекции
  `scratch_key_`, `scratch_in_`, `scratch_q_`, `scratch_gate_`,
  `scratch_protect_`, `scratch_out_`. Состояние слота — пара
  (ключ, значение) ранга `scratch_rank`; чтение content-based softmax:
  `w = softmax(q · k_slot / sqrt(r))`, `read = sum_s w_s * v_s`.
  - **Read-before-write:** чтение и выход считаются по СТАРОМУ
    состоянию слотов до любых обновлений текущего шага; затем слоты
    обновляются. В синтетике это проверяется явно: при overwrite в
    том же шаге логиты соответствуют старому значению, а состояние —
    новому.
  - **Контрастивные гейты keep/overwrite/erase:** на каждый слот
    `softmax` по 3 логитам от hidden (`scratch_gate_`, `3*S`).
    Смесь: `retain = p_keep + protect*(p_overwrite + p_erase)`,
    `overwrite_amount = (1 - protect)*p_overwrite`,
    `new = old*retain + write_value*overwrite_amount`. При protect=0
    keep сохраняет, overwrite пишет, erase обнуляет; при protect=1
    слот не меняется.
  - **Write-protect:** `protect = sigmoid(scratch_protect_(hidden))`
    на слот; обучаемый гейт от hidden, обновление взвешивается
    `(1 - protect)`.
  - Выход — `scratch_out_(read)` как residual к hidden на слое
    `scratch_layer`.
- `src/nn/kv_cache.h/.cpp`: состояние scratchpad — ключи и значения
  слотов `(batch, slots, rank)`; `reset()` обнуляет, `kv_bytes()`
  учитывает `2 * batch * slots * rank * 4` байт, `scratch_state` /
  `set_scratch_state` для prefill/step. При `scratch_slots=0` память не
  выделяется.
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, запись/чтение
  `scratch_slots/scratch_rank/scratch_layer`; старые чекпоинты читаются
  с выключенным механизмом.
- `Model::parameters()/collect()/freeze()/trainable_parameters()`
  включают новые параметры (`scratch_key/in/q/gate/protect/out`).

### Отклонения/упрощения

- Лёгкий прототип: один слой scratchpad, content-based softmax-read
  без NTM-сдвигов головы; операции keep/overwrite/erase — мягкая смесь
  с per-slot softmax, write-protect — sigmoid-гейт от hidden, без
  отдельного learnable scalar-bias на слот (чтобы точно уложиться в
  бюджет 1 536 132 без превышения).
- Нет отдельных диагностических полей активности scratchpad в
  `metrics.json`; активность проверяется синтетикой и ненулевыми
  градиентами, в тренированном чекпоинте отдельно не инструментировалась.

## Синтетика copy/associative recall

`Model.WriteProtectScratchpadSyntheticRecall`: управляемые веса на
маленькой модели (d=16, slots=2, rank=2):
- запись пар ключ→значение в слоты и ассоциативное чтение по ключу
  (pair0 → (2,0), pair1 → (0,3));
- read-before-write: при overwrite slot0 в том же шаге логиты читают
  старое значение (2,0), а состояние после шага — новое (0,2);
- protect≈1 не перезаписывает слот; protect=0.5 даёт половинную
  перезапись; erase без защиты стирает слот, erase с protect=1 —
  нет;
- keep не меняет состояние; все логиты/состояния конечны, NaN нет.

## Тесты

- `Model.WriteProtectScratchpadWorks`: preset и точный
  `parameter_count()=1 536 132`; состав параметров; выключенный режим
  (`scratch_slots=0`) эквивалентен baseline по `to_string`/`==`;
  валидация; конечность forward; причинность; `full forward ==
  пошаговый KvCache`; точный прирост `kv_bytes` (+256 байт для
  batch=1, 4 слота, rank 8, ключи+значения); reset/prefill; backward —
  все градиенты конечны, градиенты key/gate/protect/out ненулевые.
- `Model.WriteProtectScratchpadSyntheticRecall`: синтетика выше.
- `Train.WriteProtectScratchpadTrainsAndCheckpoints`: overfit батча с
  включённым механизмом, save/load v23, совпадение конфига/
  `to_string`/логитов.
- `Train.ReadsOlderCheckpointFormat`: `v23_fields = 24` (три int64),
  старое чтение с выключенным scratchpad.
- Debug: `Model` 46/46, `Train` 45/45 (включая
  `Train.WriteProtectScratchpadTrainsAndCheckpoints`). Release AVX2:
  `Model` 46/46, `Train` 45/45.
- Clean Debug и clean Release AVX2 — успешно. Smoke (2 шага, preset с
  scratchpad, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): `params=1536132`,
  модель `ffn=653 ... layer_scale scratch=4x8@1 ...`, чекпоинт и
  `metrics.json` созданы.

## Скрининг 2 сидов (1234–1235)

Команда: `run_stage.ps1 -Experiment 52_write_protect_scratchpad -Preset
'tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds
@(1234,1235) -GradClip 5.0 -Lr 0.0007`. Оба сида завершились с
`exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss | `28_4l` | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | grad_max | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40066 | 3.39530 | +0.00536 | 29.98 | 30.43% | 50.45% | 2.0760 | 0.1664 | 1.712 | 3.128 | 0.003211 | 801.3* |
| 1235 | 3.39739 | 3.38752 | +0.00987 | 29.89 | 30.00% | 51.03% | 2.0740 | 0.1986 | 1.717 | 3.155 | 0.003364 | 606.3 |
| **mean ± std** | **3.39903 ± 0.00231** | 3.39141 ± 0.00550 | **+0.00762** | 29.93 | 30.21% | 50.74% | 2.0750 | 0.1825 | 1.715 | 3.155 | 0.003288 | 703.8 |

\* сид 1234 шёл параллельно с отладочным `Train`-тестом на 4-ядерной
машине; сид 1235 (без конкуренции) — 606.3 с против 622.3 с у базы,
то есть собственная скорость механизма сопоставима с baseline.

Контроль: `grad_clipped_fraction=0` у обоих сидов, `grad_norm` тот же
уровень, что у `28_4l` (1.713/1.715), `grad_norm_max` 3.13/3.15
(база 3.20/3.21), NaN/взрывов нет. `update_ratio` выше базы
(0.00329 против 0.00228), при этом качество не улучшилось. Acc/top-5
практически на уровне базы (+0.14/+0.08 п.п.), BPB чуть хуже
(2.0750 против 2.0704), context gain ниже (0.1825 против 0.1976),
ppl 29.93 против 29.71. Активность слотов/гейтов в тренированном
чекпоинте не инструментировалась (в `metrics.json` таких полей нет);
их работоспособность и ненулевые градиенты подтверждены синтетикой и
`Model.WriteProtectScratchpadWorks`.

## Вывод

**Хуже `28_4l`**: средний val loss выше на **+0.0076**
(1234: +0.0054, 1235: +0.0099 — оба сида хуже), хотя разброс между
сидами меньше (std 0.0023 против 0.0055). BPB и context gain также
немного хуже; ускорения/улучшения долгой памяти на 2000 шагах/seq64 не
видно. Механизм реализован корректно (read-before-write, protect,
keep/overwrite/erase, KvCache, v23, синтетика и тесты зелёные), но
лёгкий tiny-прототип не даёт выигрыша над baseline. Рекомендация:
не запускать 5 сидов/fullval и длинный контекст для этого варианта;
оставить как negative result в ветке `mech/52-write-protect-scratchpad`.
