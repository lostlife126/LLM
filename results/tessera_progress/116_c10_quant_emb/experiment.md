# 116_c10_quant_emb — интеграция `QuantizedEmbedding` в чекпоинт, GGUF и инференс

Ветка: `mech/116-c10-quant-emb` (от `main` `6524691`). Коммитов нет.

## Что интегрировано

### Опция конфигурации (`src/nn/config.h/.cpp`)
- Добавлено поле `ModelConfig::embedding_quant` (`int64_t`, по умолчанию `0`):
  - `0` — `none` (fp32, поведение бит-в-бит как раньше);
  - `1` — `int8` (per-row scale, packed int8);
  - `2` — `int4` (per-row scale, packed int4).
- `validate()` проверяет `0 <= embedding_quant <= 2`.
- Override: `embedding_quant=none|off|0`, `int8|q8|q8_0|1`, `int4|q4|q4_0|2`
  (например `nano:embedding_quant=int8`), регистронезависимо.
- `to_string()` добавляет `emb_quant=int8` / `emb_quant=int4` только при
  `embedding_quant != 0`; `operator==` сравнивает поле.
- `parameter_count()` не меняется: логические параметры те же.

### Чекпоинт `.llmw` (`src/serialize/checkpoint.cpp`)
- `kVersion` поднят `24 -> 25`.
- В конфиг v25 добавлен `uint8 embedding_quant` (после PLE-полей). Чтение
  `version < 25` даёт `embedding_quant = 0` (v24 и ниже читаются как fp32).
- При `embedding_quant != 0` запись `token_embedding` помечается старшим битом
  `rank` (`0x80000000 | 2`) и содержит: `rows`, `cols`, `bits` (8/4),
  `scales[rows]` (float32), `packed` (int8: `rows*cols`, int4:
  `ceil(rows*cols/2)` байт). Остальные тензоры пишутся fp32 как раньше.
- `save_checkpoint()` перед записью пересобирает квантованный снимок из
  fp32-мастера (`refresh_quantized_embeddings()`), чтобы обучение оставалось
  в fp32.
- `load_checkpoint()` при квантованной записи собирает `QuantizedEmbedding`
  через `from_parts` и ставит его в модель (`set_quantized_embedding`),
  восстанавливая fp32-мастер деквантом (для `parameters()`/GGUF-экспорта).
  Для v25 с `embedding_quant != 0` fp32-запись `token_embedding` отвергается.

### Инференс-путь (`src/nn/model.h/.cpp`)
- В `Model` добавлены `QuantizedEmbedding quantized_embedding_` и флаг
  `quantized_embedding_path_`; API:
  `refresh_quantized_embeddings()`, `set_quantized_embedding()`,
  `set_quantized_embedding_enabled()`, `quantized_embedding_enabled()`,
  `embedding_storage_bytes()`, `embedding_fp32_bytes()`.
- В `QuantizedEmbedding` добавлены `dequantize_row`, `dot_row`, `from_parts`,
  getters `packed()/scales()/bits()/empty()`.
- При активном квантованном пути:
  - lookup (`token_embeddings`) деквантует только запрошенные строки
    (`dequantize_row`) в буфер `(ids, cols)` и возвращает `Var::constant`;
  - tied-логиты (`quantized_output_logits`) идут по строкам таблицы: одна
    строка деквантуется во временный `std::vector<float>` длины `cols` и
    считается скалярное произведение; полная fp32-таблица не материализуется;
  - поддержан `embedding_rank > 0` (low-rank путь через `embedding_proj_`).
- При `embedding_quant == 0` путь не меняется (бит-в-бит).
- Обучение остаётся в fp32: `Fp32TrainingEmbeddingGuard` в `train()` и
  `overfit_batch()` отключает квантованный путь на время обучения и
  восстанавливает после; снимок обновляется при сохранении/экспорте.

### GGUF (`src/serialize/gguf_export.cpp`, `gguf_import.cpp`)
- Экспорт при `embedding_quant != 0` пишет метаданные
  `llm.embedding_quant = uint32(0/1/2)` и тензор `token_embd.weight` реальным
  GGUF-типом: `Q8_0` для int8, `Q4_0` для int4 (значения — деквант из
  квантованного снимка). Остальные тензоры используют глобальный `--quant`
  как раньше; при `embedding_quant == 0` экспорт не изменился.
- Импорт читает `llm.embedding_quant` в `ModelConfig::embedding_quant`
  (отсутствует → 0). `GgufFile::read_tensor` деквантует Q8_0/Q4_0 в fp32,
  `import_gguf_weights` копирует таблицу и пересобирает квантованный снимок
  (`refresh_quantized_embeddings()`).
- `GgufGemmaRunner` читает `token_embd.weight` существующим путём (F32/F16/
  Q8_0/Q4_0); метаданные `llm.embedding_quant` попадают в `parsed.model`,
  поэтому `runner.config() == parsed.model`; тесты `GgufRunner` зелёные.

## Размеры и экономия (1024 × 128)

| Хранилище | Байт | Отношение к fp32 |
|---|---:|---:|
| fp32 (`512 KiB`) | 524 288 | 1× |
| int8 + 1024 scale | 135 168 | 3.88× меньше |
| int4 + 1024 scale | 69 632 | 7.53× меньше |

Smoke-чекпоинты `nano` (2 шага обучения, batch=2, seed=1234):

| `embedding_quant` | Размер `.llmw`, Б | Отличие от fp32, Б |
|---|---:|---:|
| `none` | 3 480 456 | — |
| `int8` | 3 091 337 | −389 119 |
| `int4` | 3 025 801 | −454 655 |

(У квантованной записи в чекпоинте +1 байт на `bits`; int8−fp32 =
`524288 - 135169 = 389119`, int4−int8 = 65 536 байт packed.)

## Ошибка квантования (логиты)

Замер `measure_error.exe` на `ModelConfig::nano()` (1024×128, seed 23,
8 токенов, `NoGradGuard`):
- int8 vs fp32: max_abs = **0.00892701**, mean_abs = 0.00175057;
- int4 vs fp32: max_abs = **0.162049**, mean_abs = 0.0330172;
- int8 vs модель с деквантованной fp32-таблицей: max_abs = **0** (при той же
  раскладке весов), детерминизм повторного forward — точный;
- `embedding_quant=none`: точное равенство; отключение квантованного пути
  (`set_quantized_embedding_enabled(false)`) даёт бит-в-бит fp32.

В unit-тестах проверены пороги: int8 max_abs < 0.05, int4 < 0.2,
int8 ≤ int4 + 1e-6; близость к деквантованной fp32-модели ≤ 1e-4.

## Тесты, сборки, smoke

Сборки (лог в `results/tessera_progress/116_c10_quant_emb/`):
- Clean Release AVX2 (`build_release.bat`): EXIT=0, `build_release_clean.log`.
- Clean Debug (`build_debug_clean.bat`, полная сборка): EXIT=0,
  `build_debug_clean.log`.

Release AVX2 тесты:
- `llm_tests Model` — 45/45 OK (`test_model_release.log`);
- `llm_tests Train` — 45/45 OK (`test_train_release.log`);
- `llm_tests GgufExport` — 6/6 OK (`test_gguf_export_release.log`);
- `llm_tests GgufImport` — 10/10 OK (`test_gguf_import_release.log`);
- `llm_tests GgufRunner` — 4/4 OK (`test_gguf_runner_release.log`).

Debug тесты (полный прогон, `debug_status.txt` — все EXIT=0):
- `llm_tests Model` — 45/45 OK (`test_model_debug.log`);
- `llm_tests Train` — 45/45 OK (`test_train_debug.log`);
- `llm_tests GgufExport` — 6/6 OK (`test_gguf_export_debug.log`);
- `llm_tests GgufImport` — 10/10 OK (`test_gguf_import_debug.log`);
- `llm_tests GgufRunner` — 4/4 OK (`test_gguf_runner_debug.log`).

Новые тесты:
- `Model.QuantizedEmbeddingConfigAndInference` — override/validate, размеры
  1024×128 (135168/69632/524288), int8/int4 ошибка, деквант-ref,
  детерминизм, default-off бит-в-бит;
- `Train.QuantizedEmbeddingCheckpointRoundtrip` — roundtrip int8/int4,
  размер файла меньше, forward совпадает с исходной/деквантом, int8/int4
  ошибки, отключение пути → fp32 бит-в-бит;
- `Train.ReadsOlderCheckpointFormat` — обновлён под v25 и дополнительно
  проверяет v24-файл без `embedding_quant` (дефолт `none`);
- `GgufExport.ExportsQuantizedEmbeddingRoundTrip` — real Q8_0/Q4_0
  `token_embd`, metadata, импорт, близость весов/логитов, загрузка runner.

Smoke (Release AVX2, 2 шага обучения, batch=2, seed=1234, preset
`nano:embedding_quant=...`):
- `train` none / int8 / int4: EXIT=0, metrics/history/validation/layers
  записаны (`smoke_train_*.log`, `smoke_nano_*.llmw.metrics.json`);
- `generate` none / int8 / int4 по 4 токена: EXIT=0
  (`smoke_infer_*.log`); int8 на этом коротком сэмпле выдал тот же текст, что
  fp32; int4 — отличается (ожидаемая ошибка квантования).
- 2000 шагов не обучались (инженерная задача, только short smoke).

## Изменённые файлы
- `src/nn/config.h`, `src/nn/config.cpp`
- `src/nn/quantized_embedding.h`, `src/nn/quantized_embedding.cpp`
- `src/nn/model.h`, `src/nn/model.cpp`
- `src/serialize/checkpoint.cpp`
- `src/serialize/gguf_export.cpp`, `src/serialize/gguf_import.cpp`
- `src/train/trainer.cpp`
- `tests/test_model.cpp`, `tests/test_train.cpp`, `tests/test_gguf_export.cpp`

## Ограничения и отклонения
1. **Обучение с `embedding_quant != 0`**: честно поддерживается только
   fp32-обучение (квантованный путь выключается на время `train()` /
   `overfit_batch()`), квантование применяется к хранению/чекпоинту/экспорту/
   инференсу. Отдельного режима «обучение в квантованном виде» нет.
2. **Память в RAM**: `Model` хранит и fp32-мастер `token_embedding_` (для
   обучения/`parameters()`/совместимости), и `QuantizedEmbedding`-снимок;
   lookup/логиты не материализуют полную fp32-таблицу на лету, но реальная
   экономия RAM при таком двойном хранении не достигается — экономия
   достигается в чекпоинте/GGUF и в объёме `embedding_storage_bytes()`
   (`packed + scales`). Для настоящей экономии RAM нужно освобождать fp32-
   мастер в inference-only модели.
3. **GGUF**: используется существующий блочный формат GGUF Q8_0/Q4_0
   (32 элемента на блок, fp16 block-scale), а не per-row формат
   `QuantizedEmbedding`; при импорте таблица деквантуется в fp32 и затем
   квантуется обратно per-row — двойное квантование (в тестах ошибка в
   пределах порогов). Q4_0 требует `d_model % 32 == 0` (существующее
   ограничение writer'а). `per_layer_token_embd` и `output.weight` не
   затрагиваются `embedding_quant`.
4. Low-rank (`embedding_rank > 0`) в `Model` поддержан для инференса, но
   GGUF-экспорт low-rank таблицы не поддерживался и не тестировался.
5. `kVersion` поднят до 25: старые v24-чекпоинты читаются с `embedding_quant=0`;
   v25 с квантованным `token_embedding` несовместим с v24-ридером (ожидаемо).
