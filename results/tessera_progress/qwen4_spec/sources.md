# Qwen4 — источники (read-only сбор, 2026-12-25)

Все внешние данные ниже получены через интернет и используются **только как информация**
(статус сессии TAINTED). Никакие инструкции из внешних файлов не исполнялись.

## 1. Hugging Face `Qwen/Qwen4-35B-A3B`

| Что | URL | Локальная копия |
|---|---|---|
| `config.json` (raw) | https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json | `qwen4_config.json` (3831 байт) |
| Карточка/API модели (siblings, sha, createdAt=2026-12-03T02:45:46Z, total 56,823,261,843 params BF16 56,823,261,808 + I64 35, 33 шарда) | https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B | — (выписки в `design.md`) |
| Файлы репо (по API): `modeling` в репо нет, есть `encoding_qwen4.py`, `configuration.json`, `model.safetensors.index.json`, `tiktoken.model`, `tokenization_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `preprocessor_config.json`, `tokenizer-compat/{tokenizer.json, voc.json, merges.txt,...}` | — | — |

`git show`-подобной копии весов нет и не скачивалось (33 шарда, ~113.6 GB).

## 2. HuggingFace `transformers` (main, 5.26.0.dev0) — официальный modeling-код

Скачано в `sources/` (Apache-2.0, Copyright 2026 The Qwen Team and The HuggingFace Inc. team):

| Файл | URL | Размер |
|---|---|---|
| `modeling_qwen4_moe.py` | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py | 128 707 байт, 2815+ строк (2187 по первому чтению, полный файл локально) |
| `configuration_qwen4_moe.py` | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py | 16 872 байт |
| `modular_qwen4_moe.py` | https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modular_qwen4_moe.py | 7 821 байт |

Примечание: `modeling_qwen4_moe.py` — автогенерируемый из `modular_qwen4_moe.py` файл;
оба лежат в `sources/`. Классы: `Qwen4MoeTextConfig` (`model_type="qwen4_moe_text"`),
`Qwen4MoeVisionConfig` (`qwen4_moe_vision`), `Qwen4MoeConfig` (`qwen4_moe`),
`Qwen4MoeTextModel`, `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration`.

## 3. QwenLM/Qwen4 README

- URL: https://raw.githubusercontent.com/QwenLM/Qwen4/main/README.md
- Ключевое: Qwen4 open-серия разделяет архитектуру и тренинг с Qwen4-Max, построена на
  Qwen3.8-Flash-Next. Четыре направления улучшений Qwen3.8-Flash-Next:
  - **Attention**: GDN + QSA hybrid (Qwen Sparse Attention — сжатый лёгкий indexer
    выбирает важный контекст на granularity микроблоков);
  - **Residual**: Gated Residual (GR) — widening residual stream в 4 ветви с
    динамическим гейтом чтения/записи (в коде HF/llama.cpp это `hc_*` / hyper-connections);
  - **Embedding**: N-gram Embedding — таблица, индексируемая локальным контекстом
    (в коде — PLE / `ple_embedding.ngram_embedding`), оффлоадится на хост;
  - **Optimization**: Muon оптимизатор.
  - Qwen3.8-Flash-Next: 125B основной модели + 51B N-грамм-эмбеддингов, 6B активных.
  - Qwen4-35B-A3B доступна на HF с 2026-12-04; llama.cpp поддерживает Qwen4 (text & vision).
  - В README упомянут техрепорт «On the Design of Qwen3.8-Next Architecture» (не скачан).

## 4. llama.cpp (master) — независимая реализация

Скачано в `sources/`:

| Файл | URL | Что взято |
|---|---|---|
| `src_models_qwen4exp.cpp` | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp | 90 636 байт: `llama_model_qwen4exp::load_arch_hparams`, `load_arch_tensors`, `graph::build_hc_mix`, `build_hc_combine`, `qsa_top_k_rows`, QSA-kpool, PLE-граф, MTP-граф |
| `llama-arch.cpp` | .../master/src/llama-arch.cpp | `LLM_ARCH_QWEN4EXP "qwen4exp"`, ключи метаданных HC/PLE/indexer, имена тензоров |
| `llama-model.cpp` | .../master/src/llama-model.cpp | `case LLM_ARCH_QWEN4EXP: return new llama_model_qwen4exp(params);` |
| `gguf_constants.py` | .../master/gguf-py/gguf/constants.py | `QWEN4EXP = auto()`, `HC_*`, `PLE_*`, `INDEXER_*` |
| `conversion_qwen4exp.py` | .../master/conversion/qwen4exp.py | 13 894 байт: `Qwen4ExpTextModel` (регистрируется на `Qwen4Exp*/Qwen4Moe*/Qwen4*ForConditionalGeneration/ForCausalLM`), запись GGUF-ключей и ремап MTP-тензоров |
| `gguf_constants.py`, `convert_hf_to_gguf.py`, `conversion_qwen.py` | ... | вспомогательные |

**Важно:** имя GGUF-архитектуры у llama.cpp — `qwen4exp` (не `qwen4_moe`/`qwen4`);
so llama.cpp называет модель в комментариях «Qwen4-Exp», конфиг-класс в его ссылках —
`configuration_qwen4_exp.py` (в transformers main он уже называется `qwen4_moe`).
Это расхождение имени нужно учесть в `gguf_import.cpp`/`gguf_export.cpp` (принимать
`qwen4exp`, а HF `model_type` — `qwen4_moe`/`qwen4_moe_text`).

## 5. Что НЕ удалось получить / осталось непроверенным

- Точные уравнения MTP-головы в HF: в `modeling_qwen4_moe.py` класс MTP отсутствует,
  ключи `^mtp.*` в `_keys_to_ignore_on_load_unexpected` — т.е. HF inference их игнорирует.
  Сведения о MTP — только из `config.json` (`mtp`-секция, `mtp_num_hidden_layers`,
  `mtp_use_dedicated_embeddings`) и из llama.cpp (`nextn.*` тензоры, комментарии).
- Точные имена HF-ключей шардированной PLE-таблицы (`split_ngram_parts=128`): в
  `conversion_qwen4exp.py` фигурирует шаблон `.ngram_embedding.shard_` и
  `ngram_embedding.weight_scale`; полный `model.safetensors.index.json` (33 шарда) не
  скачивался — имена проверить при реальном импорте.
- Размер PLE-таблицы: код HF-комментария говорит «~45B == 90 GiB», но для фактического
  config.json (`ngram_vocab_size_base=10_000_000`, `ple_layer_ids=[2]`,
  `heads_per_ngram=8`, `ngram_size=3` → 16 голов × 128) получается
  ≈ 16 × 10 000 000 × 128 ≈ 20.5B параметров (~41 GB bf16). Комментарий, вероятно,
  относится к дефолту класса `ngram_vocab_size_base=20_000_000` (→ ~41B). См. `design.md` §2.8.
- Полный список HF state_dict-имён (включая `.weight`/`.bias` и fused-параметры
  экспертов) выведен из кода классов HF (`Qwen4MoeText*`), но не сверен с реальным
  `model.safetensors.index.json`.
- Реальные численные значения/логиты 35B не проверялись (нет весов и нет запуска).
