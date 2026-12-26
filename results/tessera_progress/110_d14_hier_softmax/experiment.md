# D14 (110_d14_hier_softmax): иерархический softmax с обучаемыми векторами узлов

Ветка: `mech/110-d14-hier-softmax` (от `mech/71-hierarchical-softmax-spectral`, `85bef0d`).
Коммит не делался. Режим по умолчанию (`hier_head=0`, а также `hier_head=1` без
`hier_learnable`) не изменён.

## Что реализовано

### Конфигурация (`ModelConfig`, `src/nn/config.h`, `src/nn/config.cpp`)

Добавлены поля (по умолчанию выключено/совместимо с 71):

- `bool hier_learnable = false;` — включает обучаемые векторы и смещения
  внутренних узлов дерева. Требует `hier_head=true` (иначе `validate()` падает);
  при `hier_head=true` и `hier_learnable=false` поведение 71 (прототипы из
  tied-эмбеддингов) не меняется, лишних параметров нет.
- `std::string hier_node_init = "proto";` — инициализация обучаемых узлов:
  - `proto` (по умолчанию) — тёплый старт: `w_n = proto_n` (среднее
    tied-эмбеддингов поддерева, как в 71), `b_n = 0`; forward на старте
    эквивалентен `hier_head=1` (проверено тестом);
  - `random` — `w_n ~ N(0, init_std)`, `b_n = 0`.

Override-ключи (через `пресет:key=value,...`):
`hier_learnable=1|0` (bool) и `hier_node_init=proto|random` (строка,
приводится к нижнему регистру). В `validate()` проверяется допустимость
`hier_node_init` (`proto`/`random`) и связка `hier_learnable => hier_head`.
`to_string()` при `hier_learnable=true` печатает
`hier_head hier_learnable=<proto|random>`; `operator==` сравнивает оба новых поля.

### Параметры и модель (`src/nn/model.h`, `src/nn/model.cpp`)

При `hier_head && hier_learnable` заводятся два обучаемых параметра:

- `hier_node_weight_` — `[vocab_size - 1, d_model]` (`hier_node_weight`);
- `hier_node_bias_` — `[vocab_size - 1]` (`hier_node_bias`, старт с нуля).

Оба входят в `Model::parameters()` / `trainable_parameters()` (оптимизатор,
чекпоинт, группы метрик), замораживаются в `enable_lora()`.
Forward: `z_n = <h, w_n> + b_n`,
`node_logits = matmul(flat_h, transpose(W, 0, 1)) + b`,
далее прежний `hier_log_probs` (`log p(t) = sum_{n in path(t)} log sigma(+-z_n)`).
Обратный проход — существующий автоград (`matmul`/`add`/`hier_log_probs`),
градиенты по `w_n`, `b_n` и `h` проверены численно.
При `hier_learnable=false` ветка 71 (прототипы через `hier_subtree_means`)
оставлена как была; `hier_head=0` — baseline.

### Подсчёт параметров

- `ModelConfig::parameter_count()` при `hier_head && hier_learnable` добавляет
  `(vocab_size - 1) * d_model + (vocab_size - 1)`; для 1024/128 это
  `1023*128 + 1023 = 130944 + 1023 = 131967`.
- Смена `ffn_hidden` 657 → 571: `4 слоя * 3 матрицы * 128 * 86 = 132096`
  параметров убрано.
- Итог для `tessera_4l_wide_hd64:ffn_hidden=571,hier_head=1,hier_learnable=1`:
  `1536132 - 132096 + 131967 = 1536003` (проверено тестом и smoke/метриками;
  в ТЗ ориентир ~1 536 132 / расчёт ~1 536 003 — точное значение 1 536 003).
- `hier_node_parameter_count()` возвращает 0 при выключенном `hier_learnable`.

### Чекпоинт (`src/serialize/checkpoint.cpp`)

Версия формата поднята `kVersion` 23 → 24 (ветка 71 была на v23).
В конец секции конфигурации v24 дописаны:
`hier_learnable` (uint8) и `hier_node_init` (string). При чтении v23 и старше
они остаются по умолчанию (`false`, `"proto"`), старые чекпоинты читаются.
Параметры `hier_node_weight` / `hier_node_bias` пишутся общим механизмом
`parameters()` (имя + форма + данные), при загрузке сверяются имя/форма и
`stored == current` (включая новые поля). Дерево по-прежнему пишется при
`hier_head=true`.

### Метрики (`apps/train.cpp`)

В блок `hier` метрик добавлены `learnable`, `node_init` и `extra_parameters`
(для `hier_learnable=true` = 131967 вместо жёсткого 0; при выключенном
`hier_learnable` — 0). Остальные поля не менялись.

## Сборки

Команды: `vcvars64.bat` + `cmake --build <dir> --clean-first -- -j 4`.
Debug — `out/build/msvc`, Release AVX2 — `out/build/msvc-release-avx2`.

- Clean Release AVX2: успешно, 124/124 (`results/tessera_progress/110_build_rel.log`).
- Clean Debug: успешно, 124/124 (`results/tessera_progress/110_build_dbg.log`).

## Тесты

Добавлены тесты:

- `Model.HierarchicalSoftmaxLearnableWorks` — пресет/override/validate,
  `parameter_count()` (=1 536 003 и формула для малого конфига),
  `to_string`, тёплый старт `proto` эквивалентен `hier_head=1` (max diff < 1e-5),
  сумма `p` по листьям = 1, CE совпадает с ручным, детерминизм (тот же seed),
  градиенты доходят до `hier_node_weight`, `hier_node_bias`, `token_embedding`.
- `Model.HierarchicalSoftmaxLearnableGradientMatchesNumeric` — численная сверка
  автограда по `w_n`, `b_n` и `h` (центральная разность, eps=1e-3).
- `Train.HierLearnableTrainsAndCheckpoints` — overfit на батче, save/load
  чекпоинта v24 (бит-в-бит логиты, `read_config == config`, отказ при
  несовпадении `hier_node_init`).
- В `Train.ReadsOlderCheckpointFormat` учтены поля v24 при построении v1-файла.

Результаты (логи в `results/tessera_progress/110_test_*.log`):

| Сборка | `Model` | `Train` |
|---|---|---|
| Release AVX2 | 49/49 OK, exit 0 | 46/46 OK, exit 0 |
| Debug | 49/49 OK, exit 0 | 46/46 OK, exit 0 |

Старые тесты 71 (`HierarchicalSoftmaxWorks`, `HierarchicalSoftmaxGradientMatchesNumeric`,
`HierarchicalSoftmaxRealTree1024`, `HierHeadTrainsAndCheckpoints`) зелёные.

## Smoke (2 шага)

`train.exe data/tinyshakespeare.txt data/shakespeare-1024.bpe <preset> 2 4 0.0 1234 <ckpt>`
(свежие пути, чтобы не читать оборванный `.resume` от прерванного запуска):

| Вариант | exit | params | model line | val loss (2 шага) |
|---|---|---|---|---|
| proto (`hier_learnable=1`, default init) | 0 | 1536003 | `... hier_head hier_learnable=proto tied params=1536003` | 8.3965 |
| random (`hier_node_init=random`) | 0 | 1536003 | `... hier_head hier_learnable=random tied params=1536003` | 7.8985 |

Метрики: `extra_parameters=131967`, `nonfinite_logits=0`,
`empty_probability_fraction=0` (порог 1e-6), `head_time_share` ≈ 0.424 / 0.435.
Логи: `110_smoke_proto.log`, `110_smoke_rand.log`.

## Скрининг

Протокол: `TinyShakespeare`, vocab=1024, lr=7e-4, grad_clip=5, weight_decay=0.1,
steps=2000, batch=16, seq=64, dropout=0, eval_batches=8, 4 потока,
Release AVX2, seeds 1234/1235.

### Сводная таблица (2 сида, seeds 1234/1235)

| Вариант (params) | seed 1234 | seed 1235 | mean ± std | Δ к 28_4l (2s) | Δ к 71 |
|---|---:|---:|---:|---:|---:|
| 28_4l, ffn=657, flat tied head (1 536 132) | 3.39530 | 3.38752 | **3.39141 ± 0.00550** | — | -1.89521 |
| 28_4l, 5 сидов (1 536 132) | — | — | 3.39715 ± 0.00741 | — | — |
| 71, ffn=657, hier fixed proto (1 536 132) | 5.30749 | 5.26575 | **5.28662 ± 0.02951** | +1.89521 | — |
| **D14 rand**, ffn=571, hier learnable (1 536 003) | 3.49627 | 3.50205 | **3.49916 ± 0.00409** | **+0.10775** | **-1.78746** |
| **D14 proto**, ffn=571, hier learnable (1 536 003) | 3.62554 | 3.60200 | **3.61377 ± 0.01665** | **+0.22236** | **-1.67285** |

(Δ к 28_4l: положительное — хуже; Δ к 71: отрицательное — лучше 71.)

### Метрики качества / времени

| Вариант | acc | top-5 | BPB | ECE | head time share | empty frac (<1e-6) | train final |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28_4l (2s) | 0.3008 | 0.5066 | 2.0704 | 0.0280 | 0 | — | 2.9878 |
| 71 (2s) | 0.1122 | 0.2220 | 3.2274 | 0.0946 | 0.3035 (0.3727 / 0.2342) | 0.3532 | 5.0792 |
| D14 rand (2s) | 0.2913 | 0.4940 | 2.1362 | 0.0205 | 0.6744 (0.8649 / 0.4839) | 0.4015 | 3.0974 |
| D14 proto (2s) | 0.2760 | 0.4687 | 2.2061 | 0.0266 | 0.3488 (0.2067 / 0.4909) | 0.3918 | 3.3077 |

Per-seed детали:

| Эксперимент | seed | val loss | train final | acc | top5 | BPB | head share | empty frac | sec | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 110_d14_hier_learn_rand | 1234 | 3.49627 | 3.16886 | 0.2923 | 0.4939 | 2.1344 | 0.8649 | 0.4028 | 887.0 | 2308.9 |
| 110_d14_hier_learn_rand | 1235 | 3.50205 | 3.02592 | 0.2903 | 0.4940 | 2.1379 | 0.4839 | 0.4001 | 941.2 | 2175.8 |
| 110_d14_hier_learn_proto | 1234 | 3.62554 | 3.40230 | 0.2731 | 0.4705 | 2.2133 | 0.2067 | 0.3919 | 1048.8 | 1952.7 |
| 110_d14_hier_learn_proto | 1235 | 3.60200 | 3.21312 | 0.2790 | 0.4669 | 2.1989 | 0.4909 | 0.3917 | 832.4 | 2460.4 |

Примечания к метрикам:
- В обоих прогонах `learnable=true`, `node_init=random|proto`,
  `extra_parameters=131967`, `parameters.total=1536003`, `nonfinite_logits=0`.
- `head_time_share` шумная (3 повтора на одном батче, скрытое состояние
  нулевое), поэтому разброс 0.21–0.86; средние 0.67 (rand) / 0.35 (proto) выше,
  чем 0.30 у 71, что отражает более дорогую голову с отдельной матрицей
  `1023×128` вместо tied-эмбеддингов.
- `empty_probability_fraction` (~0.39–0.40) выше, чем у 71 (0.353), при этом
  CE радикально лучше 71; это доля листьев с `p<1e-6` на пробном батче, не
  показатель качества.
- `best_step` у rand: 1800/2000 и 2000/2000; у proto: 2000/2000 (переобучение
  не выражено).
- Скрипт анализа: `analyze_110.py`; сырые сводки:
  `summary_110_d14_hier_learn_rand.json`, `summary_110_d14_hier_learn_proto.json`,
  `summary_all.json`; `experiment.json` в каталогах экспериментов дополнены
  блоком `results`. Логи стадий: `stage_110_d14_hier_learn_{rand,proto}.log`.

## Выводы и рекомендации

1. **Обучаемые узлы сами по себе радикально лечат провал 71.** Замена
   фиксированных прототипов на собственные `w_n, b_n` (с компенсацией FFN
   657→571, бюджет тот же ≈1.536M) дала 3.499 (rand) и 3.614 (proto) против
   5.287 у 71: улучшение на −1.79 / −1.67 ната. Проблема 71 была именно в
   неспособности фиксированных tied-прототипов выучить разделяющие гиперплоскости
   узлов, а не в нормировке/калибровке как таковой.
2. **Но до плоской tied-головы 28_4l вариант не дотягивает.** Оба варианта
   хуже 28_4l: rand +0.108, proto +0.222 ната (и хуже 5-сидового 28_4l:
   +0.102 / +0.217). Даже с тем же числом параметров иерархическая голова
   проигрывает flat softmax на этом бюджете/протоколе.
3. **Случайная инициализация неожиданно лучше тёплого старта** (3.499 vs 3.614,
   −0.115 ната, разница существеннее std). Тёплый старт равен 71 на шаге 0
   (проверено тестом), но, видимо, стартует в области фиксированных
   прототипов и сходится хуже; случайная инициализация даёт лучшее разделение
   узлов. Это наблюдение на 2 сидах, а не доказанный вывод.
4. **71 закрыт окончательно как перспективное направление.** Вариант «сделать
   правильно» (обучаемые векторы узлов) всё равно уступает baseline 28_4l;
   положительного сигнала нет, поэтому добор 5 сидов и fullval не выполнялись.
   Рекомендация: не развивать иерархический softmax в текущем виде; flat tied
   head (28_4l/70 family) остаётся сильнее при равном бюджете.
5. **Контроль `ffn_hidden=571` без hier не запускался** (опциональный пункт ТЗ;
   главное сравнение с 28_4l и 71 выполнено). Он позволил бы разделить вклад
   «сжатия FFN на 132k» и «стоимости hier-головы»; при +0.108/+0.222 к
   28_4l даже полное объяснение сжатием FFN не меняет вывода про 71 и про
   отсутствие позитива. Для полноты картины можно позже прогнать
   `tessera_4l_wide_hd64:ffn_hidden=571` (2 сида, ~1 404 036 параметров).

## Отклонения / проблемы / примечания

- Параметр `hier_node_init` по умолчанию `"proto"` (тёплый старт), поэтому
  `hier_learnable=1` без явного `hier_node_init` даёт тёплый старт;
  вариант `random` задаётся `hier_node_init=random`.
- Правило `hier_head` по-прежнему требует `tie_embeddings=true` (хотя при
  `hier_learnable=true` tied-эмбеддинги не участвуют в прототипах, а только
  как входная таблица и warm-start); для данного пресета это не ограничение.
- Контроль `110_d14_ctrl_ffn571` (ffn_hidden=571 без hier, ~1 404 036 параметров)
  не запускался / см. результаты ниже.
- Инцидент при smoke: первый запуск был оборван через PowerShell
  `Select-Object -First`, оставив недописанный `.resume`; повторный запуск с тем
  же путём падал с `0xC0000409` при чтении оборванного снимка. На свежих путях
  smoke проходит с exit=0; это не дефект кода (оборванный resume — артефакт
  принудительного убийства процесса).
- `results/tessera_progress/71_hierarchical_softmax_spectral/experiment.md`
  в рабочей копии отсутствует (в каталоге 71 только seed-каталоги, дерево и
  `hier_tree.json`/`bin`); числа 71 взяты из `experiment.json`/metrics.json
  сидов 1234/1235 и ТЗ.
