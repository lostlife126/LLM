# Aurelia: протокол этапа 0 (честные базовые модели)

Цель этапа: получить таблицу базовых моделей, с которой потом сравнивается
Aurelia, и не повторить ошибку прошлого сравнения (у Tessera был подобран `lr`,
у gemma3 нет).

## Что сравнивается

| имя | пресет | параметров |
|---|---|---:|
| `bare` | «голый» трансформер: RMSNorm pre-norm, RoPE, SwiGLU, MHA 4/4, tied | 1 535 104 |
| `gemma3` | `gemma3` | 1 535 872 |
| `qwen3_par` | `qwen3` с размерами под бюджет (`d_model=128`, 6 слоёв, `head_dim=64`, `ffn=353`) | 1 536 640 |
| `qwen4` | `qwen4` | 1 535 648 |
| `gemma4_par` | `gemma4` на бюджете: `d_model=128`, голова 32/64, FFN 109/218 | 1 533 418 |

Бюджет у всех в пределах 0.2%.

## Данные и разбиение

TinyShakespeare, словарь `shakespeare-1024.bpe`. Корпус режется на три сплошных
куска: **обучение 80% | проверка 10% | тест 10%** (`LLM_TEST_FRACTION=0.1` для
`train` и `eval_checkpoint`). Тест в обучении не участвует. Решения (выбор `lr`,
отбор механизмов) принимаются только по проверке; тест открывается один раз
командой `test` (флаг `test_opened.flag` не даёт открыть повторно).

Прежний протокол был 90% | 10%, поэтому старые числа с новыми не сравниваются.

## Фиксированное для всех

2000 шагов, batch 16, seq 64, dropout 0, `grad_clip=5`, `weight_decay=0.1`,
warmup по умолчанию, полная проверка (`LLM_EVAL_BATCHES=-1`), 4 потока.
Меняется только `lr`.

## Подбор lr

Сетка: 3e-4, 5e-4, 7e-4, 1e-3, 1.4e-3, 2e-3. Сиды отбора 2001 и 2002 (не
совпадают с сидами приёмки). Лучший `lr` — по среднему `validation_final`.
Если лучшее значение на краю сетки, `select` предупредит: сетку надо расширить.

## Приёмка

Сиды 1234–1238 на выбранном `lr`. Сравнение парное по сидам (`compare`):
среднее разностей, разброс, t, число сидов в пользу первой модели. «Различимо»
только если |t| больше критического (p=0.05, двустороннее). Выигрыши порядка
разброса сидов (около 0.01) считаются ничьей.

## Порядок запуска

```
python3 tools/aurelia/run.py sweep   --models bare,gemma3,qwen3_par,qwen4
python3 tools/aurelia/run.py select  --models bare,gemma3,qwen3_par,qwen4
python3 tools/aurelia/run.py final   --models bare,gemma3,qwen3_par,qwen4
python3 tools/aurelia/run.py compare --models bare,gemma3,qwen3_par,qwen4
python3 tools/aurelia/run.py test    --models bare,gemma3,qwen3_par,qwen4   # один раз
python3 tools/aurelia/run.py compare --models bare,gemma3,qwen3_par,qwen4
```

Прогоны возобновляемы: законченные (есть `metrics.json`) пропускаются. Пути по
умолчанию: `data/tinyshakespeare.txt`, `data/shakespeare-1024.bpe`,
`build/train`, `build/eval_checkpoint`, вывод в `results/aurelia/stage0`
(меняются ключами `--corpus --vocab --train --eval --out`; на Windows укажите
свой путь к `train.exe`). `--dry-run` печатает команды, ничего не запуская.
`--steps` нужен только для дымовых проверок, протокол — 2000.

Объём: 5 моделей × 6 значений lr × 2 сида = 60 прогонов подбора и 5 × 5 = 25
прогонов приёмки.
