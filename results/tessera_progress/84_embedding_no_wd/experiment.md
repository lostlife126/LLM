# 84_embedding_no_wd — исключение tied-эмбеддинга из decoupled weight decay

## Гипотеза

Подтверждённая находка аудита `28_4l` (`audit_28_4l.md`, §5):
`src/train/optimizer.cpp` включает weight decay для всех матриц ранга ≥ 2:
`apply_decay_.push_back(value.rank() >= 2)`. Поэтому tied `token_embedding`
(1024×128, он же lm_head) получает decoupled weight decay `0.1` на каждом шаге
вместе с attention/FFN-матрицами. Стандартная практика — не применять weight
decay к эмбеддингам (и bias/norm-параметрам); целью является проверка, что
исключение эмбеддинга из wd улучшит обобщение на том же бюджете и архитектуре.

Prior-art: decoupled weight decay / AdamW — Loshchilov & Hutter, 2019
(«Decoupled Weight Decay Regularization»); исключение bias, norm и embedding
параметров из weight decay — стандартная практика обучения трансформеров
(GPT/LLaMA и др.).

Механизм **training-time**: модель, инференс, архитектура и формат чекпоинта
(`kVersion=22`, 1 536 132 параметра) не меняются. По умолчанию выключен:
без env маска не строится, шаг оптимизатора бит-в-бит прежний.

## Конфигурация

- Preset: `tessera_4l_wide_hd64`; `ModelConfig` и `kVersion=22` не менялись;
  параметров **1 536 132** (как в `28_budget_4l_wide_hd64`).
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`) — как в `28_4l`.
- Env: `LLM_NO_WD_EMB=1` — включить исключение embedding/lm_head из decay
  (по умолчанию `0`/не задано — выключено).
- Данные: TinyShakespeare, `shakespeare-1024.bpe`; split 0.9/0.1
  (411 394 train / 45 711 val токенов).
- Скрининг: 2000 шагов, batch 16, seq 64, dropout 0, `eval_batches=8`,
  `diagnostics_every=200`, Release AVX2, 4 потока; сиды 1234, 1235.
- База: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550).

## Реализация

- `src/train/optimizer.h/.cpp`: добавлен `AdamW::set_no_decay(const
  std::vector<std::size_t>& indices)` — выставляет `apply_decay_[i] = false`
  для указанных индексов (с проверкой диапазона; обратного включения нет,
  чтобы нельзя было задеть одномерные параметры). Сам шаг AdamW не менялся:
  при `apply_decay_[i] == false` пропускается только член
  `learning_rate * weight_decay * w`; моменты, нормировка и градиентный шаг
  для параметра остаются прежними.
- `src/train/trainer.h`: `TrainConfig::no_wd_emb = false` (по умолчанию
  выключено); поля диагностики в `TrainReport` (`no_wd_emb_enabled`,
  `excluded_count`, `decayed_before/after`, `excluded_names/groups`,
  `weight_norm_initial/final`).
- `src/train/trainer.cpp`: при `no_wd_emb == true` маска строится по
  `optimizer.parameters()` через ту же классификацию имён, что и аналитика
  (`parameter_group_index`): исключаются матрицы (`rank >= 2`) групп
  `embedding` (`token_embedding`, `position_embedding`,
  `per_layer_embedding`) и `lm_head`. Для `tessera_4l_wide_hd64` tied-голова
  отдельного `lm_head` не имеет — исключён ровно `token_embedding`
  (131 072 элемента). При `no_wd_emb == false` `set_no_decay` не вызывается —
  поведение и маска прежние.
- `apps/train.cpp`: чтение env `LLM_NO_WD_EMB` (только `0` или `1`, иначе
  явная ошибка); в `metrics.json` добавлен top-level блок `no_wd_emb`:
  `enabled`, `excluded_parameter_count`, `excluded_names`, `excluded_groups`,
  `decayed_parameter_count_before`, `decayed_parameter_count_after`,
  `weight_norm_initial`, `weight_norm_final`.
- stdout: строка `no_wd_emb: enabled=... excluded_params=... decayed_before=...
  decayed_after=... groups=...`.
- Resume не изменился: отдельного состояния у маски нет (она
  восстанавливается по конфигу и параметрам; resume рассчитан на тот же env).
- Модель, `ModelConfig`, инференс, `serialize/checkpoint.*` не менялись.

## Диагностика

- Исключено: `token_embedding` (группа `embedding`), **131 072** параметра
  (1024×128).
- `decayed_parameter_count`: **1 533 440 → 1 402 368** (уменьшение ровно на
  131 072; до/после совпадает у обоих сидов).
- Норма эмбеддинга до/после обучения: инициализация 7.25023 (1234) /
  7.22095 (1235), финал **43.5232 / 43.2412** против 42.4189 / 42.1867 у
  базы (+2.6% / +2.5% — эмбеддинг без decay чуть крупнее).
- Переобучение: overfit gap final 0.3295 / 0.4774 против 0.3166 / 0.4907 у
  базы; `train_final` 3.0722 / 2.9027 против 3.0788 / 2.8968 — практически
  без изменений (в разные стороны по сидам).
- Время: 570.0 / 650.5 с (среднее 610.3 с) против 653.7 / 622.3 с
  (среднее 638.0 с) у базы; сравнение времени между сессиями не
  показательно (разная загрузка машины), сам механизм лишь использует уже
  существующую проверку `apply_decay_[i]` без дополнительной работы.

## Тесты и сборки

Добавлены 4 теста в `tests/test_train.cpp`:
- `Train.NoDecayDisabledMatchesBaselineBitForBit` — без `set_no_decay` две
  независимые копии оптимизатора дают бит-в-бит одинаковый шаг, обе матрицы
  (включая эмбеддинг) получают decay;
- `Train.NoDecayMaskSkipsEmbeddingOnly` — после `set_no_decay({0})`
  `decayed_parameter_count` уменьшился на число элементов эмбеддинга; при
  нулевом градиенте эмбеддинг не меняется (wd не применяется), обычная
  матрица убывает по `lr*wd*w`;
- `Train.NoDecayEmbeddingMatchesAdamWithoutDecay` — при ненулевом градиенте
  (3 шага) шаг эмбеддинга бит-в-бит равен AdamW с `wd=0`, обычная матрица
  отличается от варианта без decay; повтор с той же маской подтверждает
  детерминизм;
- `Train.NoWdEmbeddingTrainsDeterministicallyAndCheckpoints` — короткое
  обучение (12 шагов) с `no_wd_emb=true`: loss конечен, поля диагностики и
  уменьшение `decayed_parameter_count` корректны, два прогона детерминированы,
  траектория отличается от baseline, чекпоинт v22 читается, логиты после
  roundtrip совпадают.

Результаты:
- Clean Debug (`out\build\msvc`, `--target clean`, затем `llm_tests`):
  `Model` **44/44**, `Train` **48/48**, 0 падений.
- Clean Release AVX2 (`out\build\msvc-release-avx2`, `--target clean`, полная
  сборка 122/122): `Model` **44/44**, `Train` **48/48**, 0 падений.
- Smoke (Release AVX2, `tessera_4l_wide_hd64`, 2 шага, batch 4, dropout 0,
  seed 1234, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`, `LLM_NO_WD_EMB=1`,
  чекпоинт `out\build\smoke_struct\nowd.llmw`): `exit=0`,
  `params=1536132`, stdout:
  `no_wd_emb: enabled=1 excluded_params=131072 decayed_before=1533440
  decayed_after=1402368 groups=embedding`; в `metrics.json` блок `no_wd_emb`
  присутствует (`enabled=true`, `excluded_names=["token_embedding"]`,
  `excluded_groups=["embedding"]`, `weight_norm_initial=7.25023`,
  `weight_norm_final=7.24219`), `training.weight_decay=0.1`,
  `validation_final=6.8401`.

## Скрининг (2 сида, 1234–1235)

Команда:
`run_stage.ps1 -Experiment '84_embedding_no_wd' -Preset 'tessera_4l_wide_hd64'
-Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64'
-Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`
при выставленном в том же PowerShell `LLM_NO_WD_EMB=1`.
Оба сида завершились `exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (no_wd_emb) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | MRR | BPB | ctx gain | grad_norm mean | update_ratio mean | clip | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.40171 | 3.39530 | +0.00641 | 30.02 | 30.34% | 50.45% | 0.4047 | 2.0767 | 0.1810 | 1.7169 | 0.002242 | 0 | 570.0 |
| 1235 | 3.38007 | 3.38752 | −0.00745 | 29.37 | 30.25% | 50.77% | 0.4048 | 2.0635 | 0.1849 | 1.7278 | 0.002265 | 0 | 650.5 |
| **mean ± std** | **3.39089 ± 0.01530** | 3.39141 ± 0.00550 | **−0.00052** | 29.69 | 30.30% | 50.61% | 0.4048 | 2.0701 | 0.1830 | 1.7224 | 0.002254 | 0 | 610.3 |

Доп. метрики: `grad_norm_max` 3.1956 / 3.21218 (как у базы), `clip=0%` на
обоих сидах; `train_final` 3.0722 / 2.9027 (база 3.0788 / 2.8968), overfit
gap 0.3295 / 0.4774 (база 0.3166 / 0.4907); лучший шаг 2000 / 1800 (как у
базы).

### Ранние шаги val (400 / 800 / 1200 / 1600 / 1800)

| шаг | 84 1234 | база 1234 | Δ 1234 | 84 1235 | база 1235 | Δ 1235 |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 4.18726 | 4.18851 | −0.00125 | 4.18591 | 4.18681 | −0.00090 |
| 800 | 3.72899 | 3.73738 | −0.00839 | 3.66724 | 3.67903 | −0.01179 |
| 1200 | 3.51502 | 3.50288 | +0.01214 | 3.51258 | 3.52163 | −0.00905 |
| 1600 | 3.41956 | 3.42520 | −0.00564 | 3.40594 | 3.41584 | −0.00990 |
| 1800 | 3.41289 | 3.40233 | +0.01056 | 3.37703 | 3.38443 | −0.00740 |

На 1235 механизм даёт небольшое преимущество почти на всех промежуточных
шагах, на 1234 знак скачет; к финалу выигрыш/проигрыш взаимно гасятся.

## Вывод и рекомендация

**Нейтральный результат**: средняя val loss **3.39089 ± 0.01530** против
**3.39141 ± 0.00550** у `28_4l`, Δ = **−0.00052** — в пределах шума, причём
знаки по сидам разные (1234: **+0.00641**, 1235: **−0.00745**), а разброс по
сидам вырос (std 0.0153 против 0.0055). Отдельные метрики также без
устойчивого выигрыша: acc +0.22 п.п., MRR +0.0015, BPB −0.0003, но top5
−0.05 п.п. и context gain заметно ниже (0.1830 против 0.1976); ppl 29.69
против 29.71. Диагностика подтверждает, что маска работает корректно
(исключён ровно `token_embedding`, 131 072 параметра, decayed count упал
1 533 440 → 1 402 368, норма эмбеддинга чуть выше), но на этом бюджете
выигрыша в качестве нет: при wd=0.1 и 2000 шагах вклад decay на
tied-эмбеддинге, по-видимому, не является ограничением.

**Рекомендация**: 5 сидов/fullval не запускать — по 2 сидам эффект
отсутствует, а разброс вырос; оставить механизм выключенным по умолчанию
(`LLM_NO_WD_EMB=0`). Вариант не перебирался (один разумный вариант —
исключение embedding/lm_head, wd остальных матриц прежний).

## Отклонения/проблемы

- Блок `no_wd_emb` пишется в `metrics.json` всегда (при выключенном режиме
  `enabled=false`, остальные поля нулевые/пустые) — это не меняет обучение и
  чекпоинт.
- `run_stage.ps1` не упоминает `LLM_NO_WD_EMB` в `experiment.json`/protocol;
  env был выставлен в том же PowerShell до вызова (скрипт его не очищает), а
  фактическое включение подтверждается stdout-строкой `no_wd_emb:` и блоком
  `no_wd_emb` в `metrics.json` обоих сидов.
- В пресете `tessera_4l_wide_hd64` отдельного `lm_head` нет (tied); маска
  поддерживает группу `lm_head` на случай untied-моделей, но в скрининге
  исключён только `token_embedding` (группа `embedding`).
- Resume не хранит состояние маски: при возобновлении ожидается тот же env
  `LLM_NO_WD_EMB`. В скрининге resume не использовался.
- Время 610.3 с против 638.0 с у базы не трактовать как ускорение: разные
  сессии/загрузка машины; механизм не добавляет вычислений на шаг.
- Скрининг — только 2 сида и один вариант; 5 сидов/fullval не запускались.
- Изменения оставлены в рабочем дереве ветки `mech/84-embedding-no-wd` без
  коммита; `PLAN.md`/`README.md`/`summary.md`/`IDEAS.md`,
  `results/reference_5seeds/` и `28_budget_4l_wide_hd64` не трогались.

## Артефакты

- `results/tessera_progress/84_embedding_no_wd/experiment.json`,
  `seed_1234/`, `seed_1235/` (`train.log`, чекпоинты, `*.metrics.json`,
  `*.history.csv`, `*.validation.csv`, `*.layers.csv`),
  `results/tessera_progress/stage_84_embedding_no_wd.log`.
- Код: `src/train/optimizer.h`, `src/train/optimizer.cpp`,
  `src/train/trainer.h`, `src/train/trainer.cpp`, `apps/train.cpp`,
  `tests/test_train.cpp`.
- Smoke: `out/build/smoke_struct/nowd.llmw*`, `out/build/smoke_struct/nowd.log`.
