# 49_ortho_frames — обучаемое почти-ортогональное преобразование residual (Householder)

## Гипотеза

Перед блоком на выбранных транспортных слоях residual-поток пропускается через
обучаемое почти-ортогональное преобразование

`R = H_k ... H_1,  H_j = I - 2 v_j v_j^T / (||v_j||^2 + eps)`,

где `v_j` — обучаемые векторы длины `d_model`. Такое вращение каналов по
глубине должно декоррелировать координаты residual-потока, стабилизировать
нормы/масштабы перед нормировками и квантованием, оставаясь дешёвым `O(d·k)`
на токен. Механизм выключен по умолчанию (`ortho_rank = 0`, `ortho_layers`
пуст) и не меняет baseline-пресеты.

## Prior-art

- Householder-отражения как параметризация ортогональных матриц: Householder
  (1958); orthogonal RNN (Arjovsky, Shah, Bengio, 2016).
- Cayley-параметризация ортогональных операторов (Cayley transform).
- Ортогональные/почти-ортогональные слои в normalizing flows и residual-сетях
  (orthogonal flows, Glow/RealNVP и их варианты).

Новизна не заявляется: проверяется комбинация простого обучаемого
произведения Householder-отражений на 1–2 слоях `tessera_4l_wide_hd64` в
tiny-протоколе при паритете параметров.

## Конфигурация

- Preset: `tessera_4l_ortho` — **1 536 132** параметра (как у
  `tessera_4l_wide_hd64`).
  - `ffn_hidden = 656` вместо `657`: освобождает
    `4 слоя × 3 матрицы × 128 × 1 = 1536` параметров.
  - `ortho_rank = 6`, `ortho_layers = {1, 2}`: добавляет
    `2 слоя × 6 отражений × 128 = 1536` параметров.
- Механизм по умолчанию выключен: `ortho_rank = 0`, `ortho_layers` пуст;
  пресеты и чекпоинты без override бит-в-бит прежние.
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`).
- Родитель/база: `28_budget_4l_wide_hd64` (3.39141 ± 0.00550 на сидах
  1234–1235; 3.39530 / 3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока.
- Сиды: скрининг `1234, 1235`.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`:
  - поля `ortho_rank` (число Householder-отражений на выбранном слое, 0 —
    выключено), `ortho_layers` (индексы слоёв); хелперы
    `uses_ortho_frames()`, `layer_has_ortho(layer)`;
  - валидация: `ortho_rank >= 0`; при 0 `ortho_layers` пуст; при >0 список
    непуст, без повторов, все слои в `[0, n_layers)`;
  - `parameter_count()` учитывает `ortho_rank * d_model` на каждый слой из
    `ortho_layers`;
  - `to_string()` добавляет `ortho=<k>@<l1>,<l2>`, `operator==` сравнивает
    оба поля;
  - `by_name("tessera_4l_ortho")` (и алиас `tessera-4l-ortho`) возвращает
    пресет; `ortho_rank` доступен как скалярный override
    (`<preset>:ortho_rank=N`), массив слоёв задаётся пресетом;
  - пресет `ModelConfig::tessera_4l_ortho()`.
- `src/nn/model.h`, `src/nn/model.cpp`:
  - свободные функции `apply_householder` и `apply_ortho_frames` реализуют
    `H_j x = x - 2 v_j (v_j·x) / (||v_j||^2 + 1e-6)` дифференцируемо через
    существующие autograd-операции; `R = H_k ... H_1`;
  - `Block` хранит `ortho_frames_` формы `(ortho_rank, d_model)` только для
    слоёв из `ortho_layers`, инициализация `N(0, 1/sqrt(d_model))`;
  - преобразование применяется в `Block::forward` к residual-потоку перед
    всеми pre/post/sandwich-ветками (до нормировок и подслоёв, перед блоком);
  - параметр собирается в `Block::collect` как `<prefix>.ortho_frames`,
    замораживается в `Block::freeze`, попадает в `parameters()`,
    `trainable_parameters()`, `freeze()`/LoRA и оптимизатор;
  - преобразование token-wise и не хранит состояния, поэтому `KvCache` и
    `kv_bytes()` не меняются; `full forward == пошаговый KvCache`.
- `src/serialize/checkpoint.cpp`: `kVersion 22 -> 23`, в `write_config` /
  `read_config_body` добавлены `ortho_rank`, длина и значения
  `ortho_layers`; старые чекпоинты v1–v22 читаются с выключенным механизмом.
- Логирование: `ortho=6@1,2` в строке `model` metrics/чекпоинта; формат
  `metrics.json` не менялся.

### Отклонения/упрощения

- Использовано произведение Householder-отражений (не Cayley-матрица): оно
  точно ортогонально с точностью до `eps`, дёшево `O(d·k)` и проще в
  автограде.
- Не добавлено token-conditioned low-rank контекстное условие: вариант
  ограничен общими для слоя векторами `v_j` (token-wise вращение).
- Вращение применяется перед блоком на слоях 1 и 2 (два внутренних
  транспортных слоя), а не после подслоёв; на причинность и KV-кэш это не
  влияет.

## Тесты

- `Model.OrthoFramesAreOrthogonalAndStable`:
  - синтетическая матрица `R` (5 отражений, `d=16`) проверяется на
    `||R^T R - I|| < 1e-4`, отличие от `I > 0.1`, сохранение нормы случайного
    вектора (`< 1e-4`) при нескольких отражениях, точное тождество при
    `rank=0`; backward по `frames` конечен и ненулевой.
- `Model.OrthoFramesWorks`:
  - `parameter_count()` пресета = **1 536 132**, `to_string()` содержит
    `ortho=6@1,2`; в `parameters()` есть `block.1.ortho_frames` и
    `block.2.ortho_frames` по `6*128`, нет на слоях 0/3;
  - выключенный режим бит-в-бит совпадает с base-логитами, число параметров
    равно 1 536 132; валидация отклоняет отрицательный rank, rank без layers,
    layers без rank, слой вне диапазона, дубликат слоя;
  - включённый режим: forward конечен, причинность сохранена, полный forward
    совпадает с пошаговым `KvCache`, `kv_bytes()` равен baseline;
  - backward: все градиенты конечны, градиенты `block.1.ortho_frames` и
    `block.2.ortho_frames` ненулевые.
- `Train.OrthoFramesTrainsAndCheckpoints`: overfit батча с
  `tessera_4l_ortho`, save/load v23, совпадение конфига/`to_string`/логитов.
- `Train.ReadsOlderCheckpointFormat`: добавлены `v23_fields` (12 байт для
  конфига без ortho_layers), старый чекпоинт читается с выключенным
  механизмом.
- Clean Debug (`out\build\msvc`): сборка успешна; `llm_tests.exe Model` —
  **46/46**, `llm_tests.exe Train` — **45/45**.
- Clean Release AVX2 (`out\build\msvc-release-avx2`): сборка успешна;
  `llm_tests.exe Model` — **46/46**, `llm_tests.exe Train` — **45/45**.
- Smoke (Release AVX2, 2 шага, batch 4, seed 1234, `tessera_4l_ortho`,
  `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): `exit=0`, `params=1536132`,
  `trainable=1536132`, в `metrics.model` присутствует `ortho=6@1,2`
  (`ffn=656`), чекпоинт `out\build\smoke_struct\ortho.llmw` создан.
- Синтетика ортогональности подтвердила: `||R^T R - I|| < 1e-4`, отличие от
  единицы `> 0.1`, сохранение нормы при 5 отражениях `< 1e-4`, градиент по
  `frames` конечен и ненулевой, при `rank=0` результат точно равен входу.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 49_ortho_frames -Preset tessera_4l_ortho
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235)
-GradClip 5.0 -Lr 0.0007`. Оба сида завершились с `exit=0`, `metrics=True`,
`params=1536132`, `trainable=1536132`; в `metrics.model` —
`ffn=656 ... ortho=6@1,2 ... params=1536132`.

| seed | val loss (ortho) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39787 | 3.39530 | +0.00257 | 29.90 | 30.30% | 50.48% | 2.0743 | 0.2020 | 1.757 | 0.001133 | 425.1 |
| 1235 | 3.39632 | 3.38752 | +0.00880 | 29.85 | 30.32% | 50.73% | 2.0734 | 0.2289 | 1.777 | 0.001097 | 422.4 |
| **mean ± std** | **3.39710 ± 0.00110** | 3.39141 ± 0.00550 | **+0.00569** | 29.88 | 30.31% | 50.61% | 2.0739 | 0.2154 | 1.767 | 0.001115 | 423.8 |

Дополнительно: MRR 0.4047/0.4044 (среднее 0.4045), ECE 0.0291/0.0316;
`grad_norm_max` 5.710/3.187; clip 0.05% на 1234 (1 событие из 2000 шагов) и
0% на 1235. Среднее время 423.8 с/сид; у базы в предыдущем прогоне было
638.0 с на тех же сидах, но это разница загрузки машины, а не ускорение:
Householder-операции добавляют вычисления.

Контроль норм/градиентов:

- параметры по слоям: `350849, 351617, 351617, 350849` — видно, что
  `ffn_hidden=656` снял по 384 параметра с каждого слоя, а слои 1 и 2
  получили по 768 параметров `ortho_frames`;
- `ortho_frames` попадают в группу `other` (1540 параметров вместе с 4
  `layer_output_scale`): `grad_norm` 0.306/0.296, `weight_norm` 3.89/4.00,
  `update_ratio` 0.000192/0.000182 — преобразование обучается, градиенты
  ненулевые;
- `grad_norm` средний 1.757/1.777 против 1.713/1.715 у базы (чуть выше);
  один клип на 1234 (`grad_norm_max=5.710 > 5`), обучение стабильно;
- `update_ratio` ниже базы (0.00111 против 0.00228) — при том же числе
  параметров обновления в среднем меньше;
- residual RMS (validation): 1234 — `[1.431, 1.877, 2.257, 4.167]` против
  `[1.538, 1.801, 2.101, 3.958]` у базы; 1235 — `[1.438, 1.869, 2.185,
  4.087]` против `[1.477, 1.828, 2.134, 4.010]`; эксцесс остался в пределах
  ±0.13 (как у базы) — заметной стабилизации норм/тяжёлых хвостов на этом
  протоколе не видно;
- acc/top5/MRR и context gain немного выше/сопоставимы (acc 30.31% против
  30.08%, ctx gain 0.2154 против 0.1976), но BPB 2.0739 против 2.0704 и
  основной val loss хуже.

## Вывод

**Ничья/хуже** `28_4l`: средний val loss хуже на **+0.0057 ната**, оба сида
(2/2) хуже базы (+0.0026 и +0.0088), разброс по 2 сидам 0.0011. Ortho-фреймы
корректно обучаются, сохраняют причинность и KV-кэш, параметров ровно
1 536 132, но на tiny-протоколе 2000/seq64 выигрыша по loss/BPB не дают;
небольшой рост acc/MRR/context gain не компенсирует ухудшение NLL.
Механизм в такой простой форме (общие для слоя Householder-векторы, два
слоя, 6 отражений) выглядит перепараметризацией: при том же бюджете он
забирает 1536 параметров у FFN и не улучшает результат. Запускать 5
сидов/fullval нецелесообразно: эффект в пределах/за шумом в худшую сторону,
устойчивого улучшения нет ни на одном из двух сидов. Negative result
сохранён; код, тесты и чекпоинты v23 оставлены в ветке `mech/49-ortho-frames`.

## Артефакты

- Отчёт: `results/tessera_progress/49_ortho_frames/experiment.md`
- Конфиг скрининга: `results/tessera_progress/49_ortho_frames/experiment.json`
- Логи обучения: `results/tessera_progress/49_ortho_frames/seed_1234/train.log`,
  `.../seed_1235/train.log`
- Метрики: `.../seed_1234/49_ortho_frames_s1234.llmw.metrics.json`,
  `.../seed_1235/49_ortho_frames_s1235.llmw.metrics.json`
- Чекпоинты: `.../seed_1234/49_ortho_frames_s1234.llmw`,
  `.../seed_1235/49_ortho_frames_s1235.llmw`
- Лог стадии: `results/tessera_progress/stage_49_ortho_frames.log`
- Smoke: `out/build/smoke_struct/ortho.llmw` (+ `.metrics.json`)
