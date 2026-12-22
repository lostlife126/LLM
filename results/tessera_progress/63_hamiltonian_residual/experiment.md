# 63_hamiltonian_residual — symplectic/Hamiltonian residual над скрытым состоянием

## Гипотеза

Гамильтонова механика: состояние `(q, p)`, сохраняющий объём и (точно для
непрерывного потока, ограниченно для интегратора) энергию симплектический шаг;
обратимость и устойчивые градиенты в глубину. Механизм: на выбранном слое
разбить скрытые каналы `hidden` на две половины `(q, p)`, задать обучаемый
потенциал `V(q)`, выполнить `K` симметричных leapfrog-шагов с обучаемым шагом
`η` и вернуть residual-комбинацию `(q', p')` в исходный `hidden`. На 4L/seq64
механизм, скорее всего, не окупится (Tier C); проверяется лёгкий прототип в
tiny-протоколе как задел для более глубоких/длинных сетей.

Prior-art (новизна не заявляется): Hamiltonian neural networks — Greydanus et
al., 2019 («Hamiltonian Neural Networks»); симплектические интеграторы
(leapfrog / Störmer–Verlet); обратимые residual-сети — Gomez et al., 2017
(«The Reversible Residual Network»); Neural ODE / continuous-depth — Chen et al.,
2018. Здесь проверяется лишь минимальный token-wise прототип в tiny-протоколе
(TinyShakespeare, 2000 шагов, seq 64).

## Конфигурация

- Preset/override:
  `tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1`.
- Параметры: **1 536 070** (baseline `28_budget_4l_wide_hd64` — 1 536 132).
  Вклад механизма: `hamiltonian_potential` `(64 × 23) = 1 472`,
  `hamiltonian_eta` — 1, `hamiltonian_read_gate` — 1, итого 1 474.
  Один шаг `ffn_hidden` = `4 × 3 × 128 = 1 536` параметров, поэтому
  `ffn_hidden=657 → 656` (−1 536); итог `1 536 132 − 1 536 + 1 474 = 1 536 070`
  (на 62 параметра ниже baseline, без превышения).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007` (`weight_decay=0.1`,
  `warmup_steps=101`, `diagnostics_every=200`, `eval_batches=8` — как у
  baseline).
- Родитель/база: `28_budget_4l_wide_hd64` (1234–1235:
  **3.39141 ± 0.00550**, 1234=3.39530, 1235=3.38752).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока. Сиды скрининга: `1234, 1235`.
- Механизм выключен по умолчанию: `hamiltonian_rank=0`,
  `hamiltonian_layer=-1`, `hamiltonian_steps=0`, `hamiltonian_eta=0.0f`;
  параметров/состояния при этом нет, baseline бит-в-бит прежний.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `hamiltonian_rank`,
  `hamiltonian_layer`, `hamiltonian_steps`, `hamiltonian_eta`; метод
  `uses_hamiltonian()`; валидация (при `rank=0` остальные поля обязаны быть
  `-1/0/0.0`; при `rank>0` — чётный `d_model`, `layer` в диапазоне слоёв,
  `steps >= 1`, `eta > 0` и конечна); учёт в `parameter_count()`,
  `to_string()` (`ham=rank@layer/ksteps/eta`), `operator==`; overrides
  `hamiltonian_rank/layer/steps/eta` в `ModelConfig::by_name`.
- `src/nn/model.h`, `src/nn/model.cpp`:
  - `hidden` формы `(B, S, d_model)` режется по последней оси на
    `q = hidden[..., :d_model/2]` и `p = hidden[..., d_model/2:]` (по 64
    канала при `d_model=128`).
  - Потенциал `V(q) = 0.5 · ||q A||²`, где `A` — обучаемая матрица
    `(d_model/2 × rank)` (`hamiltonian_potential`, `64 × 23`), аналитический
    градиент `∇_q V = q A A^T` (`hamiltonian_potential_gradient`).
  - `K = 2` шага симметричного leapfrog/Störmer–Verlet
    (`hamiltonian_leapfrog_step`):
    `p_{1/2} = p − (η/2)·∇V(q)`, `q' = q + η·p_{1/2}`,
    `p' = p_{1/2} − (η/2)·∇V(q')`.
    Шаг `η` — обучаемый скаляр `hamiltonian_eta`, стартует с `0.1`.
    Та же схема с `−η` является обратной к шагу с `+η`.
  - Выход: `hidden' = hidden + σ(g)·(cat(q', p') − hidden)`, где `g` —
    обучаемый скаляр `hamiltonian_read_gate` (стартует с 0). Это residual в
    исходный `hidden`; при `η=0` или нулевом residual-гейте поправка нулевая.
  - Применяется на слое `hamiltonian_layer` (в пилоте слой 1) после блока
    трансформера; `parameters()/collect()`, `trainable_parameters()`,
    `freeze()`/`enable_lora()` и оптимизатор видят новые параметры.
- `KvCache`: механизм строго token-wise (не переносит состояние между
  токенами), поэтому `KvCache` и `kv_bytes()` не меняются; причинность
  сохраняется, `full forward == пошаговый KvCache`. Тесты это проверяют.
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`; запись/чтение
  `hamiltonian_rank`, `hamiltonian_layer`, `hamiltonian_steps`,
  `hamiltonian_eta`; старые чекпоинты читаются с выключенным механизмом
  (значения по умолчанию). В `Train.ReadsOlderCheckpointFormat` добавлено
  `v23_fields = 28` (int64+int64+int64+float).
- `tests/test_model.cpp`, `tests/test_train.cpp`: синтетика, Model-тест и
  Train-тест (см. ниже).

### Отклонения/упрощения

- Потенциал выбран квадратичным low-rank `V(q)=0.5||qA||²` (аналитический
  градиент `qAA^T`), а не произвольной MLP-потенциальной функцией: это даёт
  точную обратимую симплектическую схему и малый вклад в бюджет параметров
  (1 472 из 1 474).
- Схема token-wise, без межтокенного состояния (KvCache не расширяется);
  длинные последовательности проверяются только через обычный контекст
  внимания, отдельного рекуррентного состояния нет.
- `rank=23` выбран подгонкой бюджета: 1 474 параметров механизма почти точно
  компенсируют −1 536 от одного шага `ffn_hidden` (остаток −62).
- В пилоте один слой (`hamiltonian_layer=1`) и `K=2`; большее число слоёв/шагов
  не исследовалось.

## Синтетика (обратимость/энергия)

`Model.HamiltonianResidualSynthetic`:
- гармонический осциллятор `V(q)=0.5||qA||²`, `A=diag(1, 1.5, 2, 0.5)`,
  4 степени свободы, `η=0.05`;
- аналитический градиент `∇V` сверен с центральной конечной разностью;
- за 64 шага относительное отклонение энергии `H=0.5||p||²+V(q)` остаётся
  `< 2e-2`; после 64 шагов с `−η` состояние `(q,p)` возвращается в исходное
  с точностью `< 1e-4`;
- для 1 DOF конечной разностью проверен `det(D(q',p')/D(q,p)) = 1`
  (симплектичность, порог `< 1e-3`);
- `η=0` оставляет состояние без изменений; при нулевом потенциале `p` не
  меняется, а `q` движется свободно `q+ηp`;
- конечность/отсутствие взрыва при разных масштабах входа и шага проверяется
  в рамках этих прогонов и Model-теста.

## Тесты

- `Model.HamiltonianResidualSynthetic`: см. выше.
- `Model.HamiltonianResidualWorks`:
  - `parameter_count()` пресета = **1 536 070**; `hamiltonian_potential`
    (`64×23`), `hamiltonian_eta`, `hamiltonian_read_gate` присутствуют;
  - выключенный режим: baseline `tessera_4l_wide_hd64` = **1 536 132**,
    параметров с именем `hamiltonian` нет;
  - валидация отвергает `layer=4`, `steps=0`, `eta=0`, `layer` без `rank`;
  - forward конечен, причинность (изменение последнего токена не меняет
    прошлые позиции), `full forward == пошаговый KvCache`, `kv_bytes()`
    совпадает с выключенным режимом, `cache.reset()` согласован;
  - `K=2` отличается от `K=1` при тех же весах;
  - backward: все градиенты конечны, градиенты `hamiltonian_potential`,
    `hamiltonian_eta`, `hamiltonian_read_gate` ненулевые;
  - `KvCache` без изменений (token-wise).
- `Train.HamiltonianResidualTrainsAndCheckpoints`: overfit батча с
  включённым механизмом, save/load v23, совпадение конфига/`to_string`/логитов;
  `Train.ReadsOlderCheckpointFormat` дополнен `v23_fields=28`.
- Debug: `llm_tests.exe Model` — **46/46**, `llm_tests.exe Train` — **45/45**.
  Release AVX2: `Model` — **46/46**, `Train` — **45/45**.
- Clean Debug и Clean Release AVX2 — успешно. Smoke (2 шага, `ffn_hidden=656`,
  `ham=23@1/k2/eta0.1`, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`): в логе
  `params=1536070`, в `metrics.json` `params.total=1536070`,
  `model=... ham=23@1/k2/eta0.1 ...`, чекпоинт и метрики созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда: `run_stage.ps1 -Experiment 63_hamiltonian_residual -Preset
'tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1'
-Base tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64
-Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1536070`
(`STAGE_DONE experiment=63_hamiltonian_residual`).

| seed | val loss (63) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.39289 | 3.39530 | −0.00241 | 29.75 | 30.27% | 50.64% | 2.0713 | 0.1569 | 1.771 | 0.002179 | 672.5 |
| 1235 | 3.38417 | 3.38752 | −0.00335 | 29.49 | 30.20% | 51.05% | 2.0660 | 0.1853 | 1.735 | 0.002231 | 534.8 |
| **mean ± std** | **3.38853 ± 0.00617** | 3.39141 ± 0.00550 | **−0.00288** | 29.62 | 30.23% | 50.85% | 2.0686 | 0.1711 | 1.753 | 0.002205 | 603.7 |

Дополнительно: clip 0% на обоих сидах, `grad_norm_max` 3.134/3.166;
среднее время 603.7 с/сид (у базы на тех же сидах 638.0 с; сид 1234 шёл
частично параллельно с Debug-тестами, поэтому его 672.5 с завышены
фоновой нагрузкой, сид 1235 — 534.8 с); BPB 2.0686 против 2.0704 у базы
(лучше на 0.0018); context gain 0.1711 против 0.1976 (хуже на 0.0265);
acc/top5 30.23%/50.85% против 30.31%/50.59% у базы; MRR 0.4048 против
0.4038; обучение стабильно: градиенты конечны, клипов нет, `other`-группа,
включающая 1 474 параметра механизма, получает ненулевой градиент
(`grad_norm` 0.021, `update_ratio` 0.00077).

## Вывод

**Скорее ничья / слабое улучшение на seq64** относительно `28_4l`: средний
val loss лучше на **−0.0029 ната** (оба сида лучше: −0.00241 и −0.00335), но
это меньше одного baseline-разброса (std 0.0055) при всего 2 сидах; BPB
незначительно лучше (−0.0018), а context gain заметно ниже (−0.0265), т.е.
механизм не даёт выигрыша на малом контексте и может даже немного ухудшать
использование контекста. По замыслу он рассчитан на большую глубину/длину,
чем 4L/seq64, поэтому на seq64 это ожидаемо ничья в пределах шума; польза
не доказана. Запуск 5 сидов/fullval на seq64 оправдан только как дешёвая
проверка слабого сигнала, а главный интерес — длинный контекст и более
глубокие сети (там механизм и должен раскрываться).**

### Артефакты

- Отчёт: `results/tessera_progress/63_hamiltonian_residual/experiment.md`.
- Метаданные/скрининг: `results/tessera_progress/63_hamiltonian_residual/experiment.json`,
  `seed_1234/train.log`, `seed_1235/train.log`,
  `seed_*/63_hamiltonian_residual_s*.llmw.metrics.json` и чекпоинты.
- Лог стадии: `results/tessera_progress/stage_63_hamiltonian_residual.log`.
- Smoke: `out/build/smoke_struct/hamiltonian.llmw.metrics.json`.
