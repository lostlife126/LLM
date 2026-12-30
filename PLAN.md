# План: этап 1 (K-кванты и тесты) и этап 2 (Gemma 4) — ВЫПОЛНЕНО

## Этап 1. Закрыть долги по Gemma 1–3 — ВЫПОЛНЕНО

- [x] K-кванты в квантованном раннере `infer/gguf_runner.*`:
      Q2_K, Q3_K, Q4_K, Q5_K, Q8_K (кроме уже поддержанных F32, F16,
      Q4_0, Q8_0, Q6_K): деквант суперблока 256 на лету для умножения
      вектора на матрицу и для чтения строки таблицы эмбеддингов.
- [x] Синтетический тест K-квантов в `GgufRunner`: GGUF с сырыми блоками
      Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K → логиты раннера против float32-модели,
      собранной через `gguf.cpp`-девант (`import_gguf_weights`).
- [x] Тест скользящего окна в `GgufRunner`: последовательность длиннее окна
      (`pos >= sliding_window`), логиты раннера против float32-`nn::Model`.
- [x] `ctest`: 33/33 наборов проходили после этапа 1 (сейчас 34/34 с
      `ChatTemplate`).

## Этап 2. Gemma 4 (текстовый MVP + полный цикл модели) — ВЫПОЛНЕНО

### Инференс, токенизатор, метаданные, шаблон чата

- [x] Скачать и разобрать метаданные `gemma4:e2b` (Ollama): 35 слоёв,
      `d_model=1536`, головы 8/1, SWA head_dim 256 / global 512, FFN
      6144/12288, PLE `ple_dim=256`, shared KV 20 слоёв, partial RoPE
      (`rope_freqs`), `layer_output_scale`, softcap 30, Q4_K/Q6_K/BF16,
      токенизатор `gemma4` (tokens/merges/token_type).
- [x] Токенизатор `gemma4` в `HfTokenizer::from_gguf_gemma4` и
      `tokenizer_from_gguf`; сверен с HF-токенизатором `gemma-4-E2B`
      (17/17 тестовых строк).
- [x] Полный разбор `general.architecture="gemma4"` в `read_gguf_config`:
      массивы `head_dim` (SWA/global) и FFN, массив шаблона окна,
      `shared_kv_layers`, `ple_dim`, `v_norm`, `layer_output_scale`,
      `rope_freqs.weight`; `gguf_info --config` на реальной `gemma4:e2b`
      показывает `per_layer_head_dim per_layer_ffn shared_kv=20 ple=256
      v_norm layer_scale rope_freqs=256`, параметров 4 628 569 379.
- [x] Квантованный раннер `infer/gguf_runner.*`: BF16, PLE, shared KV
      (слои 15..34 читают KV слоёв 13/14), разные `head_dim` SWA/global,
      частичный RoPE по `rope_freqs`, RMSNorm без веса для V, нормы без `+1`,
      масштаб внимания 1.0, `layer_output_scale`, финальный softcap 30,
      массив `sliding_window_pattern`, массив `feed_forward_length`.
- [x] Шаблон чата `tokenizer/chat_template.*`: чтение `tokenizer.chat_template`
      из GGUF (строка или массив), распознавание и сборка канонических
      форматов Gemma 1/2/3 и Gemma 4 (обрезка пробелов, `assistant -> model`,
      системное сообщение, `strip_thinking`, `add_generation_prompt`);
      неизвестный шаблон — отказ с подсказкой `--raw`. В `gguf_generate`
      добавлены `--system`, печать типа шаблона и стоп-токены Gemma 4.
      Тесты: `ChatTemplate` (6) и `GgufImport.ReadsChatTemplateFromMetadata`.

### Модель, чекпоинт, импорт/экспорт GGUF, обучение

- [x] `ModelConfig` и чекпоинт v6: `layer_head_dim`, `layer_ffn_hidden`,
      `layer_sliding`, `shared_kv_layers`, `ple_dim`, `v_norm`,
      `layer_output_scale`, `rope_freqs`; помощники `layer_*_at`,
      `layer_has_kv`, `layer_kv_source`; валидация, подсчёт параметров,
      сравнение конфигураций; пресет `ModelConfig::gemma4()` (`ple_dim=32`,
      10 слоёв с шаблоном `[локальный×4, глобальный]`, shared KV 5 слоёв,
      частичный RoPE). Чекпоинты v1–v5 по-прежнему читаются.
- [x] `nn::Model`: PLE (таблица per-layer эмбеддингов, проекция, нормировка
      с `eps * d_model` и масштабом `1/sqrt(2)`), shared KV (обучение — через
      состояния слоёв в прямом проходе, генерация — через KV-кэш с
      `KvCache::read`), per-layer `head_dim` и FFN, V-норма без веса,
      `layer_output_scale`, частичный RoPE (`ops::rope`/`autograd::rope` с
      множителями частот), масштаб внимания 1.0, softcap 30, обычный RMSNorm.
      KV-кэш хранит разную `head_dim` по слоям.
- [x] Импорт/экспорт GGUF для Gemma 4: `import_gguf_weights` переносит PLE,
      shared KV (неиспользуемые K/V shared-слоёв помечаются использованными),
      per-layer матрицы и `layer_output_scale`, нормы без сдвига; 
      `export_gguf_model` пишет архитектуру `gemma4`, массивы FFN и шаблона
      окна, `key_length_swa`/`value_length_swa`, PLE, `rope_freqs`,
      `layer_output_scale`; для собственной модели словарь остаётся
      `.bpe`/`tokenizer.ggml.model="gpt2"`.
- [x] Синтетические тесты Gemma 4 против float32-`nn::Model`:
      `GgufExport.ExportsGemmaFamiliesRoundTrip` для `gemma4` в F32/F16/Q8_0/
      Q4_0 (конфигурация, веса, токенизатор, `GgufGemmaRunner` против
      float32-`Model`), `Model.GemmaPresetsAreConsistentAndRun`,
      `Model.Gemma4ForwardMatchesKvCache`,
      `Train.Gemma4PresetTrainsAndCheckpoints` (переобучение батча и
      чекпоинт v6). Тест `Train.ReadsOlderCheckpointFormat` обновлён под
      вычитание полей v6.
- [x] `ctest`: 34/34 набора проходят (Debug, чистая пересборка).

### Реальные запуски

- [x] `gemma4:e2b` с шаблоном чата из GGUF на «привет» (окно 128, release):
      ответ «Привет! Чем я могу тебе помочь сегодня? 😊», затравка 11 токенов
      за 15.992 с, 10 токенов за 8.454 с (~845.4 мс/токен, 1.18 ток/с), всего
      24.447 с, остановка по `<turn|>` (id 106); пиковый рабочий набор
      1605.4 МБ, частная память 235.2 МБ.
- [x] Без шаблона (raw prompt) та же модель отвечала по-арабски: 3 токена
      затравки за 5.776 с, 16 токенов за 12.547 с.
- [x] Регрессия `gemma3:270m`: шаблон Gemma 1/2/3 распознан, ответ
      «Здравствуйте! Чем я могу вам помочь?».

### Ограничения и что осталось за рамками

- Полный импорт реальной `gemma4:e2b` в float32-`.llmw` на этой машине
  невозможен по памяти: 4.63 млрд параметров (~18.5 ГБ float32, одна
  PLE-таблица ~2.35 млрд параметров ≈ 9.4 ГБ). Реальная модель запускается
  квантованным раннером; `nn::Model`, импорт/экспорт и обучение проверены на
  синтетических Gemma 4.
- HuggingFace config/import/export для Gemma 4 не добавлялись: поддержаны
  GGUF и собственный чекпоинт `.llmw` v6 (`import_hf` по-прежнему для Gemma
  1–3).
- Чат-шаблон: только канонические шаблоны Gemma 1–4; произвольный Jinja2,
  инструменты и thinking-каналы Gemma 4 не интерпретируются.
- Экспорт собственной Gemma 4 пишет `.bpe` как GGUF `gpt2` (не SentencePiece
  Gemma 4); реальный `gemma4:e2b` использует свой токенизатор `gemma4`.
- Проверена только `gemma4:e2b`; остальные размеры Gemma 4 не скачивались.

## Этап 3. Qwen (Qwen2/Qwen2.5/Qwen3 dense) — ВЫПОЛНЕНО (MoE и VL — нет)

### Сделано (Qwen2/Qwen2.5 и Qwen3 dense, полный цикл)

- [x] `ModelConfig::qwen2()`/`qwen3()` и `train`/`by_name` (`qwen2.5` —
      синоним `qwen2`). Qwen2/Qwen2.5: SwiGLU, RMSNorm, RoPE, GQA, bias у
      q/k/v (`attention_bias`), без QK-нормы. Qwen3: SwiGLU, QK-норма по
      `head_dim`, `head_dim_override`. Чекпоинт v7 (добавлен `attention_bias`,
      v1–v6 читаются).
- [x] `Linear` с необязательным bias (нулевая инициализация, broadcast
      `autograd::add` с корректным `reduce_to_shape` в обратном проходе,
      заморозка и параметры); `Attention` создаёт bias у query/key/value при
      `attention_bias`.
- [x] `hf_config`/`hf_import`/экспорт: `model_type="qwen2"` и `"qwen3"`.
      Qwen2: `attention_bias=true` (поле в config.json может отсутствовать),
      `sliding_window` при `use_sliding_window=false` игнорируется; отказ на
      `attention_bias=false` (для qwen2), `mlp_bias`, `rope_scaling`,
      `use_sliding_window=true`, MoE-поля. Импорт/экспорт bias q/k/v
      (`halves_to_pairs_heads`/`pairs_to_halves_heads` для q/k, v напрямую).
      Qwen3: `head_dim`, `qk_norm`, `q_norm`/`k_norm` через
      `halves_to_pairs`/`pairs_to_halves`. `hf_config_json` пишет канонический
      `qwen2`/`qwen3`-конфиг.
- [x] Токенизатор: правило предтокенизации `kQwen2` (`\p{N}` вместо
      `\p{N}{1,3}`) в `pretokenize.*` и `HfTokenizer::parse`; `normalizer: NFC`
      распознаётся (составленный текст проходит, разложенные символы
      отвергаются); `tokenizer_from_gguf` учитывает `tokenizer.ggml.pre`
      (`qwen2`/`qwen3`), спецтокены Qwen берутся из `tokens`/`token_type`.
- [x] `ChatTemplate`: распознавание и рендер ChatML (system/developer →
      system, user/assistant, `<|im_start|>…<|im_end|>`), `ChatTemplate::chatml()`
      как шаблон по умолчанию для `qwen2`/`qwen3` (в т.ч. при отсутствии
      `tokenizer.chat_template`); `gguf_generate` добавляет стоп-токены
      `<|im_end|>` и `<|endoftext|>`; `--system` работает с ChatML.
- [x] GGUF: `read_gguf_config`/`import_gguf_weights`/`export_gguf_model`
      для `qwen2`/`qwen3`. Qwen2/Qwen2.5: SwiGLU, `attention_bias` по
      наличию `attn_q.bias`, bias-тензоры `attn_q/k/v.bias`, без QK-нормы;
      Qwen3: QK-норма без сдвига `+1`, `q_norm`/`k_norm`, `head_dim` из
      `attention.key_length` или формы `attn_q.weight`. Q/K и q/k bias — в
      половинках NEOX, v bias — напрямую. `gguf_runner` — общий проход для
      Qwen: SwiGLU/silu, RoPE по половинкам, QK-норма (Qwen3), добавление
      bias q/k/v (Qwen2/2.5), без масштаба эмбеддингов, BF16-эмбеддинги.
- [x] Тесты: `Hf.ReadsQwen2Config`, `Hf.Qwen2RejectsUnsupported`,
      `Hf.Qwen2RoundTripThroughForeignLayout`, `Hf.ReadsQwen3Config`,
      `Hf.Qwen3RejectsUnsupported`, `Hf.Qwen3RoundTripThroughForeignLayout`,
      `Pretokenize.*Qwen*`, `ChatTemplate.RendersChatML`,
      `HfTokenizer.RecognizesQwenSplitWithNfcNormalizer`,
      `Model.Qwen2PresetIsConsistentAndRuns`, `Model.Qwen2ForwardMatchesKvCache`,
      `Model.Qwen3PresetIsConsistentAndRuns`, `Model.Qwen3ForwardMatchesKvCache`,
      `GgufImport.ReadsQwen2ConfigWithBias`,
      `GgufImport.ReadsQwen3ConfigAndTokenizerRule`,
      `GgufExport.ExportsGemmaFamiliesRoundTrip` (семейства `qwen2` и `qwen3`,
      F32/F16/Q8_0/Q4_0, раннер против float32-`nn::Model`),
      `Train.Qwen2PresetTrainsAndCheckpoints`,
      `Train.Qwen3PresetTrainsAndCheckpoints`.
- [x] `ctest`: 34/34 набора проходят (Debug, чистая пересборка).

### Реальная проверка Qwen3-0.6B

- [x] Скачан `Qwen/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q8_0.gguf` (639 МБ,
      `general.architecture="qwen3"`, `tokenizer.ggml.pre="qwen2"`).
      `gguf_info --config 128`: `norm=rms/pre pos=rope ffn_kind=swiglu
      head_dim_override=128 qk_norm tied params=596049920`.
- [x] Раскладка сверена с HF `model.safetensors`: Q/K в GGUF совпадают с
      HF напрямую (`direct_mae=0.000217` при Q8_0 против `0.0336` у
      переставленных соседних пар), `q_norm`/`k_norm` — напрямую
      (`max_err=0`). То есть llama.cpp хранит Qwen3 в половинках (NEOX), и
      импорт/раннер используют `halves_to_pairs`/RoPE по половинкам.
- [x] Токенизатор из GGUF сверен с HF `tokenizer.json` (`tokenizers
      0.23.3`): 13/13 однострочных примеров, строка с переводом строки и
      ChatML-промпт дали те же id.
- [x] Реальная генерация (release, окно 512, жадный выбор) на «привет»:
      `<think>…</think>\n\nПривет! Как можно помочь? 😊`; затравка 11 токенов
      за 0.935 с (11.77 ток/с), 122 токена за 7.808 с (64.0 мс/ток,
      15.62 ток/с), всего 8.743 с, остановка по `<|im_end|>` (151645);
      пиковый рабочий набор 802.9 МБ, частная память 198.9 МБ.

### Реальная проверка Qwen2.5-0.5B

- [x] Скачан `Qwen/Qwen2.5-0.5B-Instruct-GGUF`
      `qwen2.5-0.5b-instruct-q8_0.gguf` (644 МБ,
      `general.architecture="qwen2"`, 24 слоя, d_model=896, головы 14/2,
      head_dim=64, ffn=4864, bias у q/k/v, `output.weight` отдельный,
      `tokenizer.ggml.pre="qwen2"`). `gguf_info --config 128`:
      `norm=rms/pre pos=rope ffn_kind=swiglu attn_bias untied
      params=630167424`.
- [x] Раскладка сверена с HF `model.safetensors`: `attn_q/k/v.bias`
      совпадают с HF напрямую (`max_err=0`), Q/K-веса — в половинках
      (`direct_mae=0.0158` против `0.0518` у перестановки). Импорт
      переставляет Q/K и q/k bias по головам, v bias и раннер используют
      напрямую.
- [x] Реальная генерация (release, окно 512, жадный выбор) на «привет»:
      «Привет! Как я могу помочь вам сегодня?»; затравка 11 токенов за
      0.699 с (15.74 ток/с), 13 токенов за 0.419 с (32.2 мс/ток,
      31.01 ток/с), всего 1.118 с, остановка по `<|im_end|>` (151645);
      пиковый рабочий набор 599.4 МБ, частная память 98.7 МБ.

### Гигиена тестов

- [x] Временные файлы в GGUF-тестах удаляются через RAII `llm::testing::TempFile`
      (`tests/testing.h`), а не ручным `std::remove` в конце теста: при падении
      проверки файл больше не остаётся в рабочем каталоге. Удалены 80 накопившихся
      `test_*.gguf` (19.3 МБ); `ctest` 34/34, после прогонов остатков нет.
      В `.gitignore` добавлены `.vs/` и `test_*.{gguf,llmw,safetensors,bpe}`.

### Закрытые мелкие долги Qwen2 (после этапа 3)

- [x] Скользящее окно Qwen2: `use_sliding_window=true`, `sliding_window`,
      `max_window_layers`/`layer_types` в `hf_config`; локальные слои —
      суффикс `[max_window_layers, n)`; модель/KV-кэш/раннер уже умели
      `layer_sliding`; HF-экспорт пишет `use_sliding_window`/`sliding_window`/
      `max_window_layers`; GGUF-экспорт окна Qwen2 по-прежнему отвергается.
- [x] `mlp_bias`: поле `ModelConfig`, bias у `Mlp` gate/up/down, подсчёт
      параметров, HF-импорт/экспорт (`mlp.*_proj.bias`), GGUF
      (`ffn_{gate,up,down}.bias`, определяется по наличию
      `blk.0.ffn_gate.bias`), раннер, чекпоинт v8.
- [x] `rope_scaling`: `linear`, `yarn` (с `beta_fast/beta_slow`,
      `attention_factor`, `mscale/mscale_all_dim`), `llama3`
      (`low/high_freq_factor`): разбор `config.json`, делители частот в
      `ModelConfig::rope_scaling_divisors`, модель (`Attention`), GGUF
      metadata `*.rope.scaling.*` (linear/yarn), раннер; прочие виды — отказ.
- [x] Чекпоинт v8 (v1–v7 читаются): `mlp_bias` и поля `rope_scaling`.
- [x] Тесты: `Hf.Qwen2DebtsRoundTripThroughForeignLayout`,
      `GgufExport.ExportsQwenWithMlpBiasAndRopeScaling` (F32/Q8_0, linear/yarn,
      раннер против float32-модели), обновлены `Hf.Qwen2RejectsUnsupported`/
      `Qwen3RejectsUnsupported`/`RejectsWhatWeCannotRepresent`, `ctest` 34/34.

### Этап 4. Qwen3.5 (текстовый GGUF-инференс) — ВЫПОЛНЕНО (MTP, vision, nn::Model — нет)

- [x] Разобраны `config.json` `Qwen/Qwen3.5-0.8B`/`4B` и заголовок GGUF
      `unsloth/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-Q8_0.gguf` (только HTTP Range,
      без скачивания весов).
- [x] Это **не dense-трансформер**, а гибрид + мультимодальная обёртка:
      `model_type="qwen3_5"`, архитектура `Qwen3_5ForConditionalGeneration`
      (текст — `text_config`, `model_type="qwen3_5_text"`), в GGUF
      `general.architecture="qwen35"`; vision-башня вынесена в отдельный
      `mmproj-*.gguf`, MTP — в отдельные `mtp-*.gguf`.
- [x] Текст (пример 0.8B, 24 слоя, d_model=1024, vocab=248320,
      `tokenizer.ggml.pre="qwen35"`, `eos_token_id=248046` в GGUF): шаблон
      слоёв `[linear_attention ×3, full_attention]` (`full_attention_interval=4`),
      у 18 linear-слоёв тензоры `attn_qkv` (q/k/v), `attn_gate` (выходной гейт),
      `ssm_conv1d` (kernel=4), `ssm_alpha`/`ssm_beta`/`ssm_dt.bias`/`ssm_a`
      (time_step_rank=16, ssm_a — 16), `ssm_norm` (state_size=128), `ssm_out`;
      у 6 full-слоёв — `attn_q` (4096 = 2048 query + 2048 выходной гейт),
      `attn_k`/`attn_v` (GQA 8/2, head_dim 256), `attn_q_norm`/`attn_k_norm`,
      `attn_output`, без `attn_gate`; norms `attn_norm` + `post_attention_norm`;
      partial RoPE (`rope.dimension_count=64` из 256) + mRoPE-секции,
      `rope.freq_base=1e7`; эмбеддинги связанные (`output.weight` нет).
- [x] Токенизатор Qwen3.5: новое правило `PretokenizeRule::kQwen35` —
      `pretokenize_regex` из `tokenizer_config.json` (`[\p{L}\p{M}]+`,
      исключение `\p{M}` из «прочих»), таблица `is_unicode_mark` (290
      диапазонов, Unicode 13.0.0; буквы/цифры сохранены из Unicode 14.0.0),
      узнавание в `HfTokenizer::parse`, приём `tokenizer.ggml.pre="qwen35"` в
      `gguf_import`; тесты `Pretokenize.Qwen35KeepsCombiningMarksWithLetters`,
      `GgufImport.AcceptsQwen35TokenizerRule`.
- [x] `read_gguf_config`: архитектура `qwen35`, поля `full_attention_interval`,
      `ssm.{conv_kernel,group_count,inner_size,state_size,time_step_rank}`,
      `rope.dimension_count`; `GgufConfig` хранит их отдельно (гибрид не
      описывается `ModelConfig`).
- [x] Квантованный раннер `gguf_runner`: ветка `qwen35` — необязательный
      `qwen35.attention.recurrent_layers` (явные флаги recurrent-слоёв) и
      `ssm_conv1d` в F32/F16/BF16; Gated DeltaNet (conv1d kernel=4 по времени с состоянием, L2-норма q/k по
      головам, `beta=sigmoid`, `gate=softplus(alpha+dt)*ssm_a`, рекуррентное
      состояние `[S_v,S_v]` на голову, `decay=exp(gate)`, выход `*1/sqrt(S_v)`,
      gated RMSNorm `ssm_norm * silu(z)`, `ssm_out`), full-attention слои
      (GQA, QK-норма, partial RoPE 64 из 256 по половинкам NEOX/IMROPE,
      output gate sigmoid на голову, `attn_output`), общая схема слоя
      (RMSNorm → attention → residual → `post_attention_norm` → SwiGLU FFN →
      residual), tied `token_embd` как LM head; `reset()` очищает conv/SSM
      состояния.
- [x] Синтетический тест `GgufRunner.RunsQwen35HybridModel`: 2 слоя
      (Gated DeltaNet + full attention), явный `attention.recurrent_layers`
      `[true, false]`, `ssm_conv1d` в F16, проверка метаданных, конечности
      логитов и детерминизма после `reset()`.
- [x] `HfTokenizer.RecognizesQwen35SplitWithMarks`: узнавание regex Qwen3.5
      (`\p{L}\p{M}`) в `pre_tokenizer`/`Split` и кодирование/декодирование.
- [x] Qwen1.5 GGUF: fallback правила `kQwen2` по `general.architecture`
      `qwen2`/`qwen3` при отсутствии `tokenizer.ggml.pre` (старые GGUF);
      тест `GgufImport.AcceptsOldQwenTokenizerWithoutPre`; реальная проверка
      `Qwen/Qwen1.5-0.5B-Chat-GGUF` `qwen1_5-0_5b-chat-q8_0.gguf` (664.6 МБ,
      24 слоя, d_model=1024, головы 16/16, head_dim=64, ffn=2816, bias q/k/v,
      `output.weight` отдельный): `gguf_info --config 128` →
      `vocab=151936 ... attn_bias untied params=619570176`; ChatML «привет» →
      «Привет! Как я могу помочь вам сегодня?», затравка 11 токенов за 0.511 с
      (21.54 ток/с), 13 токенов за 0.721 с (55.5 мс/ток, 18.03 ток/с), всего
      1.232 с, стоп 151645; модель удалена.
- [x] Реальная проверка `unsloth/Qwen3.5-0.8B-GGUF`
      `Qwen3.5-0.8B-Q8_0.gguf` (774.2 МБ, 24 слоя, d_model=1024, головы 8/2,
      head_dim=256, ffn=3584, `general.architecture="qwen35"`): `--raw`
      «привет» → 3 токена затравки, 24 токена за 1.570 с (15.28 ток/с),
      связное продолжение «…я хочу создать сайт для продажи товаров…»;
      с шаблоном ChatML из GGUF (распознан как `ChatML (Qwen)`) — 11 токенов
      затравки за 0.808 с, 8 токенов за 0.685 с (11.69 ток/с), ответ
      начинается с `<think>`. Модель после проверки удалена.

### Что осталось — план работ

#### Qwen3.5: полный цикл (текстовый GGUF-инференс уже сделан)

- [x] `nn::Model` / `ModelConfig`: гибридные слои (Gated DeltaNet +
      full attention), partial RoPE, output gate, QK-норма, инициализация и
      подсчёт параметров, флаги `layer_linear_attention`; пресет `qwen35`,
      тесты `Model.Qwen35PresetRunsAndMatchesKvCache`,
      `Hf.Qwen35RoundTripThroughForeignLayout`,
      `GgufExport.ExportsQwen35RoundTrip`,
      `Train.Qwen35PresetTrainsAndCheckpoints`,
      `Lora.Qwen35FreezeAndMergeKeepLogits`.
- [x] Чекпоинт v9: поля Qwen3.5 (типы слоёв, SSM-параметры, `rope_dim`,
      output gate), чтение старых v1–v8; `Train.ReadsOlderCheckpointFormat`
      обновлён под v9.
- [x] HF `config.json` / `hf_import` / `hf_config_json`: `model_type="qwen3_5"`
      и `qwen3_5_text`, `text_config`, GDN-тензоры, центрированные RMSNorm
      (`1 + w`), частичный RoPE и выходной гейт; круговой тест проходит.
- [x] `import_gguf_weights` и `export_gguf_model` для `qwen35`: bias/веса
      GDN, `ssm_a` ↔ `A_log`, conv1d, partial RoPE, output gate, recurrent
      layers; `GgufExport.ExportsQwen35RoundTrip` (F32/Q8_0, tied/untied)
      сверяет float32-модель с квантованным раннером.
- [x] Пресет `qwen35` в `train`, LoRA/заморозка, тесты обучения и чекпоинта.
- [x] Рекуррентный KV/state-кэш для GDN в `nn::Model` (история conv1d +
      состояние на голову) и тест совпадения пошагового прохода с полным,
      включая `reset()`.
- [x] Untied `output.weight` у `qwen35` проверен в
      `GgufExport.ExportsQwen35RoundTrip`.
- [x] Порядок голов значений линейных слоёв при числе голов значений больше
      числа голов ключей (крупные Qwen3.5): llama.cpp при конвертации
      переставляет их из сгруппированного (transformers) в плиточный порядок
      (`_LinearAttentionVReorderBase`), раннер читает плиточный (`h % n_k`), а
      `import_gguf_weights` / `export_gguf_model` копировали как есть, и
      `nn::Model` расходилась с раннером (0.004–0.013 на логитах вместо 6e-8).
      Теперь `qwen35_permute_value_heads` переставляет V-строки `attn_qkv`,
      `attn_gate`, `ssm_alpha`/`ssm_beta`, `ssm_a`, `ssm_dt.bias`, V-каналы
      `ssm_conv1d` и столбцы `ssm_out`; тесты `Hf.Qwen35ValueHeadsMove...` и
      `GgufExport.ExportsQwen35WithMoreValueHeadsThanKeyHeads` (2 головы
      ключей, 4 значений). Не проверено на настоящем GGUF с голов значений
      больше, чем ключей.
- [ ] Отдельный тест BF16-варианта `ssm_conv1d` (код раннера поддержан, F16
      проверен синтетикой) и повторный реальный прогон `Qwen3.5-0.8B-Q8_0`
      после последних правок раннера (`recurrent_layers`, F16-conv).
- [x] Валидация `qwen35.attention.value_length == attention.key_length`
      (общая проверка `read_gguf_config`) и чтение/проверка
      `qwen35.rope.dimension_sections` (сумма секций равна `rope_dim / 2`).
- [ ] MTP-слои (`mtp-*.gguf`), vision (`mmproj-*`) и мультимодальный mRoPE — не
      реализованы (вне текстового MVP).

#### Qwen2 / Qwen2.5

- [x] Экспорт включённого скользящего окна (`use_sliding_window=true`,
      `layer_sliding`) в GGUF: `qwen2.attention.sliding_window` +
      `attention.sliding_window_pattern` (bool-массив);
      `GgufExport.ExportsQwen2SlidingWindow` сверяет с раннером.
- [x] GGUF-импорт Qwen2 со скользящим окном меньше контекста: массив флагов,
      `attention.max_window_layers` или суффикс по умолчанию 28;
      `GgufImport.ReadsQwen2SlidingWindowWithPatternAndMaxWindow`.
- [x] `rope_scaling` типа `llama3` в GGUF: `rope.scaling.type="llama3"`,
      factor/original_context_length и (при отличии от 1/4) low/high
      freq factor; покрыто круговым тестом Qwen2.

#### Qwen1.5

- [ ] Проверить реальный HF-путь (`config.json` + `model.safetensors`: bias
      q/k/v, tied/untied). GGUF-инференс `Qwen1.5-0.5B-Chat-Q8_0` уже проверен.

#### Токенизатор, чат и формат

- [ ] Произвольный Jinja2 и инструменты/tools; управление thinking-режимом
      (`<think>`; сейчас только `--raw`/свой промпт); vision-шаблон Qwen3.5 не
      интерпретируется.
- [ ] Экспорт собственной Qwen-модели пишет `.bpe` как GGUF `gpt2`/`llm-bpe`, а
      не как Qwen-словарь (`qwen2`), который используют реальные Qwen-модели.
- [ ] NFC-таблицы: метки из Unicode 13.0.0, буквы/цифры из 14.0.0 (при желании
      перегенерировать всё на одной версии); полная NFC уже работает.
- [ ] `rope_scaling` видов `dynamic`/`longrope`/`mrope`/`su` не поддержан — только
      отказ.
- [ ] MoE (Qwen2MoE/Qwen3MoE), Qwen3-Next и не-Qwen3.5 гибриды,
      мультимодальные Qwen (VL/Audio/Omni) — вне рамок.

#### Проверки

- [ ] Другие размеры и кванты Qwen (кроме проверенных `Qwen3-0.6B-Q8_0`,
      `Qwen2.5-0.5B-Instruct-Q8_0`, `Qwen3.5-0.8B-Q8_0`,
      `Qwen1.5-0.5B-Chat-Q8_0`); пиковое потребление памяти Qwen3.5 и Qwen1.5 не
      замерялось.

## Проект собственной архитектуры с нуля: что взять из Gemma и Qwen

Статус: **базовое ядро Tessera и его варианты внедрены в код** (см. раздел 7
ниже и `README.md`). Тяжёлые опциональные этапы — кольцевой KV-кэш/banded
attention, факторизованная PLE/MoE, MTP и мультимодальность — остаются
отдельными следующими этапами. Это набор правил для собственного
decoder-only трансформера: dense-база, которую можно обучать и запускать
локально/квантованно, с запасом на длинный контекст. Классическая схема
сохраняется как каркас: эмбеддинги → позиционное кодирование → слои
«внимание + FFN» с остаточными связями → финальная нормировка → выходная
проекция → выбор токена. Меняется только то, что доказало пользу и не ломает
ядро.

Внедрено в `ModelConfig`/`nn::Model`:
- `ModelConfig::tessera()` — dense-база: pre-norm RMSNorm, SwiGLU (GeGLU
  переключается через `ffn`), RoPE `theta=1e6`, GQA 2:1, QK-норма, явный
  `head_dim=32`, tied embeddings, без bias/softcap; V-норма была включена в
  первых референсных прогонах, но отключена по итогам `01_vnorm_off`
  (`results/tessera_progress/`, доступна через `v_norm=true`);
- `tessera_long()` — 5 локальных + 1 глобальный слой, окна, `layer_rope_theta`
  по слоям (10k/1M), частичный RoPE у глобального слоя, `layer_output_scale`,
  `sandwich_norm` (компактный champion, 362 438 параметров; `08`);
- `tessera_hybrid()` — Gated DeltaNet 3:1 + полное внимание, partial RoPE,
  output gate (229 948; без изменений);
- `tessera_shared()` — явная карта `layer_kv_sources`, обучаемая low-rank
  поправка к заимствованным K/V (`shared_kv_rank`) и `sandwich_norm`
  (331 584 параметра; `09`);
- `tessera_wide()` — wide-версия `tessera_long` (`d_model=128`,
  `ffn_hidden=352`; 1 240 582 параметра; `11_wide_long_sandwich`);
- `tessera_wide_hd64()` — `tessera_wide` с `head_dim=64` (1 535 878
  параметров; паритет с `gemma3` 1 535 872; `12_wide_long_hd64`);
- чекпоинт v10 (старые v1–v9 читаются), пресеты в `train`, тесты `Model` и
  `Train`; полный `ctest` — 34/34.

### Карта источников

| Источник | Беру | Не беру в ядро |
|---|---|---|
| **Gemma 1–4** | GeGLU (как опцию), QK-норму, отдельный `head_dim`, гибрид local/global, две частоты RoPE, V-норму, `layer_output_scale`, частичный RoPE, идею перераспределения ширины по слоям, PLE/shared KV — только после переработки | Gemma-RMSNorm `(1+w)`, масштаб эмбеддингов `sqrt(d)` по умолчанию, attention-softcap, сэндвич-нормы по умолчанию, сырую PLE-таблицу, жёсткую формулу shared KV |
| **Qwen (1.5/2.5/3/3.5)** | SwiGLU, стандартный RMSNorm, RoPE с `theta=1e6`, `rope_scaling`, GQA, QK-норму, отдельный `head_dim`, output gate, Gated DeltaNet (после переработки), правила токенизатора (цифры по одной, `\p{M}`), ChatML/thinking — как уровень шаблона и обучения, а не ядра | q/k/v-bias и mlp-bias по умолчанию, экстремальный GQA 7:1, принудительный `<think>`, сырой GDN-цикл по токенам в продакшене, словарь 248k без необходимости, MoE/MTP/vision в базовый текстовый трансформер |
| **Классика** | Остаточные связи, causal mask, scaled dot-product attention, FFN, embedding + lm_head | Post-LN и LayerNorm с bias — заменяю на pre-norm RMSNorm |

### 1. Что добавляется в точности (1:1)

- [ ] **Pre-norm + финальный RMSNorm без bias** (Qwen2/3/3.5, Gemma 4).
      Обычный RMSNorm с прямым весом, вес инициализируется единицей. Дёшево,
      стабильно, стандартно для квантования. Финальная нормировка — прямо
      перед `lm_head`.
- [ ] **SwiGLU как основной FFN** (Qwen2/Qwen3/Qwen3.5). Три матрицы, вентиль
      через SiLU, ширина FFN около `8/3 d_model` с округлением до кратного 32.
      GeGLU из Gemma — переключаемая опция для абляций, но оба одновременно не
      нужны: это взаимозаменяемые GLU-варианты, а не два разных механизма.
- [ ] **RoPE с базой `theta=1e6`** (Qwen2/3, Gemma 3/4). Позиция без обучаемой
      таблицы, длинный контекст без переобучения с нуля. `1e4` — разумный
      дефолт для короткого контекста, `1e6` даёт запас.
- [ ] **GQA с умеренным соотношением** (Qwen2.5/Qwen3, Gemma): 2:1–4:1 голов
      запросов к головам KV. Прямой выигрыш по KV-кэшу и K/V-проекциям без
      такого падения специализации голов, как у MQA или 7:1.
- [ ] **QK-норма по `head_dim`** (Gemma 3/4, Qwen3/3.5). RMSNorm на Q и K перед
      скалярным произведением, по вектору длины `head_dim`. Два маленьких
      вектора на слой, зато внимание не насыщается, softmax не схлопывается,
      обучение и низкая точность устойчивее. Лучшая замена softcap.
- [ ] **Явный `head_dim`, не равный `d_model / n_heads`** (Gemma 3/4,
      Qwen3/3.5). В конфиге отдельно задаются `head_dim`, `n_heads`,
      `n_kv_heads`. Позволяет держать голову 128/256 независимо от ширины
      модели.
- [ ] **V-норма без веса** (Gemma 4) — дешёвый стабилизатор: RMSNorm на values
      по `head_dim` без обучаемых параметров. Если абляция покажет потерю
      масштаба V, добавить один обучаемый скаляр на голову/слой.
- [ ] **Связанные эмбеддинги для небольших моделей** (Qwen3, Gemma):
      `tie_embeddings` по умолчанию включён примерно до 1B; для больших —
      отдельный `lm_head` и конфигом.
- [ ] **Токенизаторные правила Qwen**: byte-level BPE, цифры режутся по одной,
      буквы с комбинирующими знаками не рвутся (`\p{L}\p{M}`), byte-fallback.
      Это не архитектура слоя, но для арифметики, точного копирования чисел и
      многоязычности влияет на ответ не меньше внимания. Размер словаря
      выбирается по бюджету, а не копируется 248k автоматически.

### 2. Что добавляется, но немного изменяется

- [ ] **GeGLU из Gemma** — не как второй параллельный FFN, а как переключатель
      `ffn_kind` рядом со SwiGLU. Полезен для воспроизведения Gemma и честных
      абляций «GELU-вентиль vs SiLU-вентиль», но два набора кернелов в ядре
      не нужны.
- [ ] **Две частоты RoPE из Gemma 3/4** — вместо жёсткой пары «локальные 10k /
      глобальные 1M» таблица `rope_theta` по слоям. Тот же механизм покрывает
      обычную модель (везде `1e6`) и гибрид с локальными слоями (`1e4`
      локально, `1e6/1e7` глобально). `rope_scaling` (`linear`, `yarn`,
      `llama3`) — конфигурационная опция для расширения контекста.
- [ ] **Гибрид local/global из Gemma 2/3/4** — идея берётся, но явным массивом
      `layer_sliding`/окон, а не периодической формулой `(i+1) % pattern`.
      Для своей модели выбирать, сколько слоёв локальные и какие именно, по
      замерам. Обязательное условие — кольцевой KV-кэш на окно и
      оконное/banded-внимание; иначе окно только маскирует, но не экономит
      вычисления.
- [ ] **Частичный RoPE** (Gemma 4 `rope_freqs`, Qwen3.5 `partial_rope_dim`) —
      параметр «доля повёрнутых пар» по слоям/головам, а не жёсткие 64 из 256.
      По умолчанию 0 (полный RoPE), включать для глобальных слоёв после
      абляции: часть каналов работает как «контентные», без позиционной фазы,
      это помогает длинному контексту, но не доказано для всех задач.
- [ ] **Output gate из Qwen3.5** — опционально и только на полных слоях
      внимания: `q_proj` выдаёт query и сигмоидный гейт на голову, результат
      умножается на `sigmoid(gate)`. Плюс — избирательность головы к контексту;
      минус — Q-проекция удваивается по параметрам. Не в первой версии, а
      после абляции на конкретном размере.
- [ ] **GQA** — доля KV-голов выбирается по размеру модели, а не копируются
      экстремальные 14/2 у Qwen2.5-0.5B или 16/8 у Qwen3-0.6B. Для общего
      случая 2:1–4:1; 7:1 и MQA — только если железо и задача требуют
      минимального KV-кэша.
- [ ] **`layer_output_scale` из Gemma 4** — опциональный обучаемый скаляр
      инициализации 1 на слой (или поканальный LayerScale) для моделей глубже
      ~24 слоёв: почти ничего не стоит и позволяет оптимизатору управлять
      вкладом слоя; в короткой модели польза незаметна.
- [ ] **Разные `head_dim`/FFN по слоям (Gemma 4)** — сначала НЕ закладывать
      жёсткий шаблон «локальные узкие, глобальные широкие». Начинать с
      равномерной ширины; массивы `layer_head_dim`/`layer_ffn_hidden` держать в
      конфиге и включать асимметрию только после замера чувствительности
      слоёв.
- [ ] **Большой словарь Qwen/Gemma** — сжатие текста берётся, но размер
      выбирается по бюджету памяти: 64k–128k для общего случая, 150k–250k
      только при сильной многоязычной нагрузке и с учётом того, что таблица
      эмбеддингов при `tied` всё равно занимает `vocab × d_model` (у
      Qwen3.5-0.8B это ~39% параметров).
- [ ] **ChatML/thinking-режим Qwen** — не механизм трансформера, а шаблон +
      пост-обучение. В ядро не зашивать. Если продукту нужно явное
      рассуждение — включать на уровне шаблона/обучения с управляемым бюджетом
      токенов, а не заставлять модель думать над каждым «привет».

### 3. Что добавляется только после серьёзной переработки

- [ ] **Shared KV из Gemma 4.** В оригинале последние 20 из 35 слоёв просто
      читают KV слоёв 13/14. Это отлично для памяти, но у поздних слоёв
      пропадает собственная K/V-проекция (меньше независимых «взглядов» на
      контекст), а формула «суффикс берёт from-2/from-1» жёсткая.
      **Переработка:** явная карта `layer_kv_source[]`, группы по 2–4 слоя,
      только часть слоёв (например, последняя треть), плюс маленькая обучаемая
      low-rank поправка к заимствованным K/V или отдельная проекция для Q.
      Управляемый компромисс памяти и специализации, а не копирование
      топологии E2B.
- [ ] **PLE из Gemma 4.** Идея «ёмкость в lookup-таблице, а не в плотных
      матрицах» сильная, но сырая таблица `vocab × n_layers × ple_dim` — это
      гигабайты памяти: у E2B её доля ~2.35 млрд параметров из 4.63 млрд,
      только в float32 ~9.4 ГБ.
      **Переработка:** факторизация (низкоранговая/иерархическая таблица),
      общие блоки между слоями + маленькие per-layer поправки, квантованное
      хранение и чтение только нужных строк, либо условный top-k выбор. И
      только если целевая платформа — устройство с быстрым хранилищем и
      ограниченным compute. Для обычной dense-модели эту роль лучше закрывает
      **MoE/условный FFN**: тот же принцип «много хранимых параметров, мало
      активных», но через маршрутизацию.
- [ ] **Gated DeltaNet и гибрид 3:1 из Qwen3.5.** Механизм перспективный:
      conv1d kernel=4 + SiLU, L2-норма Q/K, группы key/value-голов,
      `beta=sigmoid`, `alpha=softplus(alpha_pre + dt_bias)`, затухание
      `exp(-alpha*exp(A_log))`, delta-rule обновление состояния `S`, выход
      `/sqrt(kd)`, gated RMSNorm `rms_norm(out) * SiLU(z)`. Даёт O(1) состояние
      на токен и линейную стоимость длинного контекста, delta-rule умеет
      перезаписывать ассоциации, а не только накапливать.
      **Почему не сразу:** нужен chunked-parallel scan для обучения/prefill
      (последовательный цикл по токенам медленный), fused-кернелы для
      conv/L2/gated norm, аккуратная точность рекуррентного состояния (`S`
      чувствительно к fp16/bf16), и вопрос точного извлечения редких фактов из
      длинного текста — фиксированное состояние всё сжимает.
      **Переработка:** сначала опциональный тип слоя с эталонной и чанковой
      версией, проверка на 1/4 и 1/2 слоёв против гибрида «окно + глобальные
      слои», и только потом 3:1 или 4:1 как основная архитектура. Полное
      внимание оставлять в каждом 3–5-м слое как якоря точного retrieval.
- [ ] **MoE и Qwen3-Next.** В проекте не реализованы; с нуля не начинать
      dense-модель сразу с MoE. **Переработка:** после стабильной dense-базы —
      sparse FFN с маршрутизатором, load-balancing loss, экспертами и бюджетом
      активных параметров. Отдельный этап.
- [ ] **MTP (multi-token prediction).** Полезен для ускорения декодирования,
      но это отдельная голова, отдельный этап обучения и отдельный
      формат/чекпоинт. **Переработка:** опциональная вспомогательная голова
      после обучения базовой модели; в рантайме — только если нужен
      speculative/draft-режим. Не часть прямого прохода.
- [ ] **Мультимодальность, vision `mmproj`, mRoPE.** В текстовое ядро не
      тащить: vision-башня и проектор — отдельный модуль, mRoPE — отдельная
      схема позиций для мультимодальных токенов. В базовом текстовом
      трансформере это только усложнит всё.

### 4. Что вряд ли бы добавилось или под вопросом

- [ ] **Сэндвич-нормы Gemma 2/3/4.** Четыре нормы на слой добавляют
      стабильности, но и лишние операции/параметры. Сначала хватает pre-norm +
      QK-нормы + опционального `layer_output_scale`; сэндвич-нормы — только
      если на глубокой модели (>32 слоёв) по `residual_rms` видно, что
      остаточный поток разгоняется и обучение нестабильно.
- [ ] **Финальный softcap Gemma 2/4.** `tanh`-ограничение логитов может помочь
      при низкой точности, но это костыль поверх неоткалиброванного выхода.
      Сначала — **z-loss** (штраф на `logsumexp`, уже есть в проекте) и
      нормальная инициализация/weight decay; softcap — как опция для
      legacy/квантованного режима. Attention-softcap при QK-норме не нужен.
- [ ] **Масштаб эмбеддингов `sqrt(d)` из Gemma.** С обычным RMSNorm и
      pre-norm польза сомнительна; в Gemma он исторически связан с её
      нормировкой `(1+w)`. Только как флаг для воспроизведения Gemma или если
      абляция на своей модели покажет выигрыш.
- [ ] **Bias у q/k/v и FFN (Qwen2/2.5).** Небольшая прибавка к качеству на
      крошечных моделях и в legacy-совместимости, но лишние параметры/кернелы.
      Qwen3 сам от них отказался; по умолчанию не добавлять, оставить опцией
      для импорта старых чекпоинтов.
- [ ] **Экстремальный GQA/MQA.** MQA и 7:1 — только когда память важнее
      качества (телефон, очень маленькая модель). В общем случае — умеренное
      GQA.
- [ ] **Асимметрия ширины и `head_dim` по слоям (Gemma 4).** Полезно, но
      требует эмпирического подбора. Не закладывать фиксированное «2x для
      каждого пятого слоя»; массивы в конфиге и решение после
      sensitivity-анализа.
- [ ] **Огромный словарь 248k/262k.** Для сильной многоязычности — да; для
      общего случая — скорее нет: таблица эмбеддингов съедает память и у
      маленьких моделей составляет 25–40% параметров. Нужен баланс между
      длиной последовательности, словарём и памятью.
- [ ] **Очень большой `theta=1e7` и частичный RoPE без необходимости.**
      `1e6` — хороший дефолт; `1e7` и частичный RoPE — только под конкретную
      цель длинного контекста, с проверкой на retrieval-задачах.

### 5. Что не добавляется никогда

- [ ] **Gemma-RMSNorm с `(1+w)` в новые веса.** Только как адаптер
      совместимости при импорте/экспорте Gemma-чекпоинтов. В новом ядре —
      обычный RMSNorm: проще, стандартнее, без ловушек со сдвигом весов при
      конвертации.
- [ ] **Attention-softcap через `tanh`.** QK-норма решает проблему насыщения
      внимания лучше и без потери градиента на «полках» tanh. Gemma 3 сама от
      него отказалась.
- [ ] **Сырая PLE-таблица `vocab × n_layers × ple_dim` как основа обычной
      модели.** Только после факторизации/квантизации и только под конкретный
      memory-bound сценарий; иначе это способ получить 4.6B хранимых
      параметров ради ~2B активных.
- [ ] **Жёстко зашитая формула shared KV «последние N слоёв берут
      from-2/from-1».** Только явная карта и переработанная схема с
      адаптерами; иначе поздние слои теряют собственную специализацию без
      возможности это исправить.
- [ ] **Принудительный `<think>`/chain-of-thought как свойство архитектуры.**
      Рассуждение — вопрос пост-обучения и шаблона; в ядро его встраивать
      нельзя. Иначе каждый простой запрос платит сотнями лишних токенов (как
      в прогоне Qwen3-0.6B: 122 токена на «привет»).
- [ ] **Vision-башня, mRoPE и мультимодальные проекторы в текстовом
      трансформере.** Только отдельным модулем/веткой, не в базовом текстовом
      стеке.
- [ ] **Последовательный цикл по токенам для рекуррентного слоя в
      продакшене.** Не архитектурный запрет, а инженерный: GDN/линейное
      внимание в обучении и prefill должны иметь параллельную/чанковую форму;
      наивный per-token цикл — только эталон для тестов.

### 6. Итоговая сборка по классической схеме

1. **Эмбеддинги**: byte-level BPE с разделением цифр и корректными
   Unicode-метками; словарь по бюджету (64k–150k); `tie_embeddings` для
   небольших моделей, без `sqrt(d)`-масштаба по умолчанию.
2. **Позиция**: RoPE `theta=1e6`; при необходимости — таблица `theta` по слоям
   (`1e4` локально / `1e6` глобально) и опциональный `rope_scaling`; partial
   RoPE — только для глобальных слоёв после абляции.
3. **Слой трансформера**:
   - pre-norm RMSNorm → GQA (умеренный) + QK-норма + явный `head_dim` +
     опционально V-норма; опционально локальное окно для части слоёв;
   - residual;
   - pre-norm RMSNorm → SwiGLU (GeGLU — переключатель) → residual;
   - опционально `layer_output_scale` для глубоких моделей.
   Без qkv/mlp-bias, без attention-softcap, без сэндвич-норм по умолчанию.
4. **Финал**: RMSNorm → tied/untied `lm_head`; z-loss при необходимости вместо
   финального softcap.
5. **Продвинутые опции — отдельными этапами**: Gated DeltaNet-гибрид с
   чанковым параллельным сканом; переработанный shared KV; факторизованная
   PLE или MoE; MTP-голова; мультимодальность отдельной веткой.

Критерий выбора простой: **в ядро идёт только то, что либо даёт прямой выигрыш
по памяти/скорости без потери качества, либо резко стабилизирует обучение при
копеечной цене.** Всё, что является исторической особенностью конкретной
семьи — `(1+w)`, softcap, сырая PLE, жёсткий shared KV, принудительный think,
— либо заменяется более общим механизмом, либо живёт в адаптере
импорта/экспорта, а не в архитектуре новой модели.

### 7. Порядок внедрения и проверки

- [x] v1 (базовая dense-модель): pre-norm RMSNorm, SwiGLU, RoPE `1e6`, GQA,
      QK-норма, явный `head_dim`, правила токенизатора, tied-эмбеддинги для
      малых размеров. Без softcap, bias, сэндвич-норм, PLE и shared KV.
      Реализовано в `ModelConfig::tessera()` (пресет `tessera`).
- [ ] Абляции базовых развилок: SwiGLU vs GeGLU, GQA 2:1 vs 4:1, QK-норма vs
      без неё, `head_dim` 64 vs 128, tied vs untied; метрики — качество,
      активные параметры, KV-байты/токен, tok/s, пиковый RSS.
- [~] Длинный контекст: таблица `theta` по слоям, массивы
      `layer_sliding`/окон и partial RoPE для глобальных слоёв реализованы
      (`tessera_long()`); кольцевой KV-кэш и banded-attention — ещё нет
      (окно пока маскирует оценки; в GGUF-раннере оконный срез уже есть).
      `rope_scaling` поддержан конфигом.
- [~] Опциональные стабилизаторы: `layer_output_scale` включён в
      `tessera_long`, output gate и `layer_head_dim`/`layer_ffn_hidden`
      поддержаны кодом; V-норма в первых Tessera-пресетах была включена, но
      по итогам `01_vnorm_off` (4.3201 против 4.4135) отключена по умолчанию;
      остальные абляции — ещё нет.
- [~] Gated DeltaNet-гибрид: `tessera_hybrid()` использует существующий
      `LinearAttention` (3:1, partial RoPE, output gate); chunked-parallel
      scan и fused-кернелы — ещё нет.
- [ ] Отдельные крупные этапы: факторизованная PLE или MoE, переработанный
      shared KV с адаптерами, MTP-голова, мультимодальная ветка (vision/mRoPE)
      — не в базовом текстовом ядре.

Контрольный принцип: ни один механизм не считается принятым, пока он не
проверен абляцией на своей модели и не даёт выигрыш по выбранной метрике
(качество на параметр/FLOP/байт KV/токены ответа), а не только по названию.

## Первый сравнительный прогон Gemma / Qwen / Tessera на TinyShakespeare

Статус: **выполнено** (один seed, 2000 шагов; результаты — промежуточные, а не
финальные потолки).

### Метрики в коде

- `src/train/trainer.h/.cpp`: `TrainReport` расширен — train/validation
  accuracy, prediction entropy, log Z, train loss first/final/best/best_step,
  grad norm mean/max/final, update ratio mean/max/final, число срабатываний
  grad clip, обработанные токены, шаги/с, токены/с, оценочные GFLOPS,
  раздельные `final_train_stats` и `final_validation_stats` (residual RMS,
  attention entropy, gate-open fraction, loss по четвертям окна).
- `apps/train.cpp`: после обучения автоматически пишет
  `<чекпоинт>.metrics.json` — конфиг и флаги механизмов, параметры
  (всего/обучаемые/эмбеддинги/плотные), веса и оптимизатор в МБ, размер
  чекпоинта, KV-байты на токен/контекст/полный аллоцированный кэш,
  фиксированное состояние GDN, loss/perplexity/accuracy/entropy/log Z,
  grad norm, update ratio, clip events, послойные массивы диагностики, шаги
  достижения train loss 5/4/3.
- Сборка и `ctest`: 34/34 passed.

### Протокол

- Корпус: `data/tinyshakespeare.txt` (1 115 394 байт; train 411 394 токена,
  validation 45 711 токенов).
- Словарь: `data/shakespeare-1024.bpe` (1024 токена).
- Все модели: `steps=2000`, `batch=16`, `seq=64`, `seed=1234`, `dropout=0.0`,
  `max_learning_rate=3e-4`, `warmup_steps=101`, `weight_decay=0.1`,
  `grad_clip=1.0`, `eval_batches=8`, `diagnostics_every=200`.
- Сборка: Release AVX2 `out/build/msvc-release-avx2/train.exe`, одна и та же
  для всех прогонов.
- Логи/метрики/чекпоинты: `results/tessera_runs/`;
  сводка — `results/tessera_runs/summary.md`, `summary.csv`,
  `generation_metrics.csv`, `samples/*.txt`, `gen_*.log`.

### Результаты обучения

| preset | layers | d | params | train loss | val loss | val ppl | val acc % | val entropy | sec | tok/s | GFLOPS | ctx gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma1 | 4 | 128 | 869504 | 3.90204 | 4.04847 | 57.310 | 19.67 | 4.2412 | 294.56 | 6952.8 | 36.27 | 0.0780 |
| gemma2 | 4 | 128 | 870528 | 3.55331 | 3.73256 | 41.786 | 26.20 | 4.1074 | 292.07 | 7012.0 | 36.63 | 0.1040 |
| gemma3 | 6 | 128 | 1535872 | 3.39167 | 3.60010 | 36.602 | 29.02 | 3.9267 | 590.11 | 3470.6 | 31.98 | 0.1672 |
| gemma4 | 10 | 64 | 863754 | 3.88875 | 4.02768 | 56.131 | 23.70 | 4.5244 | 316.28 | 6475.2 | 33.56 | 0.0720 |
| qwen2 | 4 | 64 | 214080 | 4.30508 | 4.36811 | 78.895 | 16.90 | 4.7283 | 114.75 | 17847.2 | 22.92 | 0.0571 |
| qwen3 | 4 | 64 | 262976 | 4.25821 | 4.31711 | 74.971 | 17.84 | 4.7037 | 121.75 | 16821.1 | 26.54 | 0.0721 |
| qwen35 | 4 | 64 | 229948 | 4.21152 | 4.30843 | 74.324 | 18.15 | 4.6684 | 401.43 | 5101.8 | 7.04 | 0.0465 |
| tessera | 4 | 64 | 262976 | 4.37670 | 4.42649 | 83.637 | 16.46 | 4.7855 | 137.21 | 14926.5 | 23.55 | 0.0779 |
| tessera_long | 6 | 64 | 361670 | 4.31571 | 4.37267 | 79.255 | 16.77 | 4.7314 | 166.48 | 12301.8 | 26.70 | 0.0920 |
| tessera_shared | 6 | 64 | 330816 | 4.30919 | 4.36316 | 78.505 | 16.70 | 4.7078 | 152.15 | 13460.4 | 26.72 | 0.0934 |
| tessera_hybrid | 4 | 64 | 229948 | 4.21298 | 4.30814 | 74.302 | 18.64 | 4.6598 | 408.84 | 5009.4 | 6.91 | 0.0504 |

Дополнительно в JSON/CSV: train accuracy, overfit gap, val log Z, grad
mean/max/final, clip events, update ratio, шаги достижения loss 5/4/3,
послойные residual RMS / attention entropy / gate-open fraction, loss по
четвертям окна.

### Память архитектуры

| preset | KV байт/токен | KV на контекст (с окнами) | Полный аллоц. KV-кэша | Linear state (batch=1) |
|---|---:|---:|---:|---:|
| gemma1 | 2048 | 131072 | 131072 | 0 |
| gemma2 | 2048 | 98304 | 131072 | 0 |
| gemma3 | 6144 | 229376 | 393216 | 0 |
| gemma4 | 768 | 24576 | 98304 | 0 |
| qwen2 | 1024 | 65536 | 65536 | 0 |
| qwen3 | 2048 | 131072 | 131072 | 0 |
| qwen35 | 512 | 32768 | 32768 | 9600 |
| tessera | 2048 | 131072 | 131072 | 0 |
| tessera_long | 3072 | 73728 | 196608 | 0 |
| tessera_shared | 1024 | 65536 | 196608 | 0 |
| tessera_hybrid | 512 | 32768 | 32768 | 9600 |

### Генерация

Общий промпт `ROMEO:`, 80 токенов, `t=0.5` (фактически 62 токена до
`ctx=64`); примеры — `samples/<preset>.txt`, метрики —
`generation_metrics.csv`. На таком коротком окне diversity по словам 0.83–0.96,
повторение биграмм почти нулевое (у `tessera_hybrid` 0.038). Тексты пока
«сырые» — 2000 шагов на крошечных пресетах недостаточно для читаемой
генерации; на эти метрики смотреть как на формальность.

### Наблюдения

- **Gemma**: `gemma2` при почти том же числе параметров, что `gemma1`, резко
  улучшает val loss (4.048 -> 3.733): сэндвич-нормы + softcap + окно дают
  эффект уже на 4 слоях. `gemma3` — лучший val loss (3.600), accuracy (29.02%)
  и context gain (0.167), но у неё больше всего параметров (1.536M) и времени
  (590 с). `gemma4` при 10 слоях и 0.864M параметров практически догоняет
  `gemma1` и имеет самый маленький KV-кэш среди Gemma (768 Б/токен).
- **Qwen**: `qwen35` лучший по val loss среди Qwen (4.308), немного лучше
  `qwen3` (4.317) и `qwen2` (4.368), при этом KV 512 Б/токен против 2048 у
  `qwen3`; цена — линейное состояние 9600 Б и существенно более медленное
  обучение (401 с из-за GDN).
- **Tessera**: `tessera_hybrid` практически повторяет `qwen35`
  (val loss 4.30814 против 4.30843, val acc 18.64% против 18.15%);
  `tessera_long` и `tessera_shared` (6 слоёв) улучшают dense `tessera`
  (4.373/4.363 против 4.426), причём `tessera_shared` архитектурно вдвое
  сокращает KV/токен относительно `tessera_long` (1024 против 3072), но
  `KvCache` пока всё равно резервирует полный кэш под все слои (196 608 Б на
  контекст) — экономия ещё не реализована в рантайме.
- **V-норма подозрительна на этом масштабе**: `tessera` (263k) и `qwen3`
  (263k) почти совпадают по конфигурации, кроме `v_norm` (у Tessera включена);
  Tessera проигрывает: val loss 4.426 против 4.317, train loss 4.377 против
  4.258, больше градиенты и clip events. Это гипотеза для немедленной A/B-
  проверки: V-норму в дефолт Tessera без подтверждения не ставить.
- У **всех** моделей `best_step=2000`: за 2000 шагов они ещё не вышли на
  плато; это сравнение при фиксированном бюджете, а не финальные потолки.
- `grad_clip=1.0` срабатывал почти на каждом шаге у большинства моделей
  (~1500–2000 из 2000); для следующих прогонов стоит поднять порог или
  уменьшить lr.

### Оговорки к методике

- Одна seed (1234) — разброс по инициализациям не измерен; разница вроде
  4.3081 vs 4.3084 — шум.
- Одинаковые шаги, но разные размеры: `gemma3` 1.54M параметров против
  0.2–0.26M у Qwen/Tessera; для «качества на параметр» нужно выравнивание.
- Validation loss считается по `eval_batches=8` (8×16×63 = 8064 позиции
  предсказания из 45 711 проверочных токенов ≈ 17.6%), а не по всей проверочной
  выборке; окна одинаковы для всех моделей, но абсолютные числа шумнее.
- Скорость/GFLOPS зависят от AVX2-сборки и общей машины; GDN-модели медленнее
  из-за последовательного цикла по токенам — это цена реализации, не только
  архитектуры.
- Чекпоинты и `.resume` лежат в `results/tessera_runs/`; корпус
  `data/tinyshakespeare.txt` скачан отдельно (в `.gitignore`).

### Следующие шаги по итогам прогона

> Актуальная приоритизация после 5-сидового референса — в разделе
> «Скорректированный план работ по Tessera» в конце файла; список ниже —
> историческая канва первых выводов.

- [ ] A/B по V-норме: `tessera` с `v_norm=false` против `v_norm=true` —
      проверить, что именно она даёт отставание от `qwen3`.
- [~] 5 сидов для 11 моделей (Gemma/Qwen/Tessera) собраны в
      `results/reference_5seeds/` (см. `README.md` и `summary.md`: per-seed
      val loss, архитектура/память, verification, наблюдения); полная
      validation-выборка (все доступные батчи, а не 8) — ещё нет.
- [ ] Увеличить длину прогона (4000–8000 шагов или больше данных/словарь 4096),
      чтобы увидеть переобучение и реальные различия.
- [ ] Параметрически выровнять сравнение: `gemma3` с 4 слоями/меньшим FFN или
      Qwen/Tessera с 6 слоями.
- [ ] Повторить с `grad_clip` 2–5 (или меньшим lr), т.к. 1.0 слишком жёсткий.
- [ ] Реализовать реальную экономию shared KV в `KvCache` (сейчас
      `tessera_shared` архитектурно 1024 Б/токен, но рантайм выделяет
      196 608 Б на контекст).
- [ ] Для `qwen35`/`tessera_hybrid` — chunked-parallel GDN и fused-кернелы,
      иначе на длинном контексте преимущество по памяти/асимптотике съедается
      скоростью обучения.

## Расширенная аналитика и логирование (внедрено)

Статус: **выполнено**; прогоны из таблицы выше собраны предыдущей версией
логгера (в их `metrics.json` этих полей ещё нет).

### Что пишется

`train` рядом с чекпоинтом создаёт:

- `<чекпоинт>.metrics.json` — прежние ключи сохранены, добавлены:
  - `run_info`: команда, timestamp, platform, compiler, build flags, CPU
    features, потоки (`LLM_THREADS`/hardware), git commit/dirty, FNV-1a хеши
    корпуса/словаря/конфига, `peak_rss_bytes`;
  - `parameter_groups` (15 групп: embedding, lm_head, attention
    query/key/value/output/norm, shared_kv_adapter, linear_attention, mlp
    gate/up/down, norm, ple, other): параметры, grad norm (last/mean/max),
    weight norm, `||w_final-w_initial||/||w_initial||`, update ratio;
  - `layers`: те же групповые метрики по слоям + финальная диагностика
    (residual RMS/max abs/kurtosis, attention entropy + min/max/median по
    головам, dead head fraction, attention distance, sink/prev-token mass,
    gate open/saturated fraction, shared-KV adapter delta, GDN state/alpha/
    beta/decay/output gate);
  - `quality`: top-5/top-10 accuracy, MRR, mean rank, ECE, Brier, bits-per-byte,
    разброс по батчам (std/min/max/p10/p50/p90), bootstrap 95% CI, потери по
    10/100 самым частым токенам и хвосту, потери по позициям окна;
  - `loss`: train std/min/max/median/MAD, число и амплитуда loss-скачков,
    среднее время восстановления, шаги/токены/секунды до validation loss 5/4/3;
  - `dynamics`: перцентили grad norm и update ratio, доля clip-шагов, косинус
    градиентов соседних шагов, расширенные послойные массивы train/validation;
  - `runtime`: фазовые тайминги (forward/backward/optimizer/validation/
    checkpoint/other), перцентили времени шага и замера, аналитическая оценка
    FLOPs по компонентам (линейные слои, внимание, GDN) и avg GFLOPS;
  - `validation_history`: компактная история всех замеров по шагам.
- `<чекпоинт>.history.csv` — пошаговая история (loss, lr, grad norm/clipped/
  cosine, update ratio, фазовые тайминги, grad norm по группам).
- `<чекпоинт>.validation.csv` — история валидации (loss, accuracy/top-k/MRR,
  entropy/log Z/ECE/Brier/BPB, разброс и CI по батчам, частотные бакеты,
  четверти, позиции).
- `<чекпоинт>.layers.csv` — послойная сводка на конце прогона.

`evaluate_detailed()` в `train/trainer.cpp` считает подробные метрики по
логитам (`model->forward`), не меняя обучение и RNG; `evaluate()` сохранён для
совместимости. `ForwardStats` расширен по-слойной диагностикой внимания/остатка/
вентилей/адаптеров/GDN с выравниванием индексов по номеру слоя (NaN у
неприменимых слоёв). Добавлены ops `attention_diagnostics`, `max_absolute`,
`kurtosis`, `saturated_fraction`, `mean_value`.

### Проверка

- Clean Debug build (`out/build/msvc`) и полный `ctest`: 34/34 passed.
- Новые тесты: `Train.DetailedEvaluationReportsMetrics`,
  `Train.RecordsDetailedHistoryAndGroupStats` (согласованность с `evaluate`,
  разрезы, BPB, bootstrap CI, история, группы, сумма квадратов норм).
- Smoke-прогоны `tessera`/`nano`/`tessera_hybrid` в Debug: JSON валиден,
  NaN пишутся как `null`, CSV-файлы формируются.

## Референсные 5 сидов: Gemma / Qwen / Tessera (TinyShakespeare)

Статус: **выполнено** — 55 прогонов (11 моделей × 5 сидов), данные в
`results/reference_5seeds/` (см. `README.md`, `summary.csv`,
`summary_by_model.csv`, `summary.md`, полные лог/метрики/CSV-истории в
`<preset>/seed_<seed>/`). Канонический md — `results/reference_5seeds/README.md`:
там протокол, таблица архитектуры/памяти, mean ± std, **per-seed val loss**,
блок проверки полноты (55 metrics, 0 пропусков, 2000 строк истории, 10
замеров валидации, совпадение seed 1234 со старыми прогонами), наблюдения и
команды воспроизведения. `summary.md` генерируется `make_summary.ps1` и
содержит те же per-seed/архитектура/verification-блоки.

Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
seq 64, dropout 0, `eval_batches=8`, Release AVX2, 4 потока; сиды
1234–1238; запуск по одному пресету за раз (сиды последовательно).

| preset | val loss (mean ± std) | val ppl | val acc % | MRR | BPB | ctx gain | sec | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma1 | 4.0370 ± 0.0159 | 56.66 | 19.56 | 0.2973 | 2.4645 | 0.0773 | 264.8 | 7744 |
| gemma2 | 3.7304 ± 0.0219 | 41.70 | 25.87 | 0.3591 | 2.2773 | 0.1264 | 316.6 | 6507 |
| gemma3 | 3.5886 ± 0.0098 | 36.19 | 28.64 | 0.3856 | 2.1908 | 0.1686 | 524.0 | 3940 |
| gemma4 | 4.0329 ± 0.0231 | 56.44 | 23.19 | 0.3259 | 2.4620 | 0.0792 | 307.6 | 6679 |
| qwen2 | 4.3710 ± 0.0064 | 79.13 | 16.91 | 0.2612 | 2.6684 | 0.0519 | 104.1 | 19848 |
| qwen3 | 4.3201 ± 0.0066 | 75.20 | 17.62 | 0.2685 | 2.6373 | 0.0736 | 118.3 | 17431 |
| qwen35 | 4.2980 ± 0.0111 | 73.55 | 18.44 | 0.2769 | 2.6238 | 0.0524 | 393.5 | 5205 |
| tessera | 4.4135 ± 0.0104 | 82.56 | 16.60 | 0.2528 | 2.6944 | 0.0728 | 123.4 | 16730 |
| tessera_long | 4.3664 ± 0.0087 | 78.76 | 17.13 | 0.2611 | 2.6656 | 0.0762 | 187.2 | 10959 |
| tessera_shared | 4.3563 ± 0.0067 | 77.97 | 17.40 | 0.2640 | 2.6594 | 0.0811 | 202.5 | 10193 |
| tessera_hybrid | 4.2927 ± 0.0113 | 73.16 | 18.42 | 0.2769 | 2.6206 | 0.0567 | 414.7 | 4942 |

Сид 1234 по всем 11 моделям совпал с прежними одиночными прогонами
(`validation_final` побитово), то есть расширенное логирование не изменило
обучение. Выводы: `gemma3` — лучшее качество (но крупнее и медленнее);
`gemma2` заметно лучше `gemma1` при почти том же размере; `gemma1` и
`gemma4` неразличимы по val loss; внутри Qwen `qwen3` > `qwen2`, `qwen35`
лучший по val loss, но платит скоростью GDN. Внутри Tessera:
`tessera_shared` (4.3563) лучше `tessera_long` (4.3664) и базовой
`tessera` (4.4135); `tessera_hybrid` — лучшая из Tessera (4.2927) и
статистически неотличима от `qwen35` (4.2980 ± 0.0111), что подтверждает
корректность гибридной реализации.

## Скорректированный план работ по Tessera (приоритеты 1–3)

Ограничение: результаты Qwen/Gemma в `results/reference_5seeds/` заморожены
(референс); далее меняем и добавляем только Tessera. Старые Tessera-прогоны и
каждый промежуточный этап сохраняются, чтобы видеть прогресс.

### Правила эксперимента и хранения промежуточных результатов

- **Основные ворота сравнения** — тот же протокол, что у референса:
  TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64,
  dropout 0, `eval_batches=8`, Release AVX2, 4 потока, сиды 1234–1238. Так
  каждое изменение Tessera напрямую сравнивается с замороженной таблицей
  Qwen/Gemma/Tessera.
- **Каталог экспериментов:** `results/tessera_progress/<exp_id>/`, например
  `01_vnorm_off`, `02_sandwich_norm`, ... Внутри — `seed_<seed>/` с тем же
  набором файлов, что у референса (`.llmw`, `.resume`, `.metrics.json`,
  `.history.csv`, `.validation.csv`, `.layers.csv`, `train.log`), плюс
  `experiment.md` (гипотеза, diff конфига от родителя, протокол, результаты
  mean ± std и per-seed, вывод) и `config.json`. Референс не перезаписывается.
- **Сводка прогресса:** `results/tessera_progress/README.md` и генерируемый
  `summary.md`/`summary.csv` — таблица «эксперимент → val loss mean ± std /
  Δ к родителю / Δ к qwen3 / Δ к gemma2 / KV-байты / linear state / sec /
  tok/s / peak RSS», чтобы прогресс был виден от шага к шагу.
- **Число сидов:** каждый эксперимент — 5 сидов (1234–1238); допустим быстрый
  скрининг на 2–3 сидах, но вывод и приёмка только по 5 сидам.
- **Критерий приёмки:** парное сравнение с родителем на тех же сидах и
  сравнение с референсом по val loss/ppl, top-5/MRR/BPB, context gain,
  KV-байтам/токен, linear state, peak RSS, sec/tok/s. Ухудшение качества —
  откат/в архив. Ни один механизм не принимается без измеримого выигрыша.
- **Протокольные изменения** (полная валидация, `grad_clip` 2–5, длинные
  прогоны) — отдельная ветка после победы кандидата на основном протоколе;
  старую reference-таблицу не перезаписываем, для нового протокола при
  необходимости делаем отдельные замеры-референсы.
- После каждого этапа обновляем `PLAN.md`, `results/tessera_progress/README.md`
  и `summary.md`.

### 1-я очередь — снять главного подозреваемого и зафиксировать базовую линию

1.1. **Инфраструктура экспериментов:** производные конфиги Tessera (именованные
     пресеты или override полей `ModelConfig`), отдельные пути
     `results/tessera_progress/...`, автосборка сводки прогресса в md.
1.2. **A/B V-нормы — первый и главный эксперимент.** По `metrics.json`
     конфигурации `tessera` и `qwen3` совпадают во всём, кроме `v_norm`
     (262 976 параметров, d_model 64, 4 слоя, 4/2 головы, head_dim 32,
     FFN 128, RoPE 1e6, QK-норма, без сэндвич/окон/bias/softcap). Значит,
     отключение V-нормы должно дать baseline уровня `qwen3`
     (4.3201 ± 0.0066) и убрать текущие 0.093 ната отставания (4.4135).
     - Прогнать `tessera` с `v_norm=false` на 5 сидах, сравнить с текущей
       `tessera` и `qwen3` (ожидание: побитовое совпадение с `qwen3`).
     - Если подтвердится — `v_norm=false` становится дефолтом для всех
       Tessera-пресетов; `tessera_long` и `tessera_shared` (там сейчас тоже
       `v_norm=true`) перепрогоняются с `v_norm=false`, старые результаты
       сохраняются как история.
     - Если после отключения останется разница с `qwen3` — искать оставшееся
       расхождение в полях `ModelConfig`/путях forward.
     - **Статус (выполнено):** `01_vnorm_off` (`tessera:v_norm=false`, 5 сидов)
       дал 4.32008 ± 0.00657 — побитовое совпадение с `qwen3` на всех 5 сидах,
       Δ к старой `tessera` −0.0934 ната. `v_norm=false` переведён в дефолт
       `ModelConfig::tessera()`; подробности — `results/tessera_progress/`.
       `02_long_vnorm_off` (`tessera_long:v_norm=false`) завершён: 4.26181 ±
       0.00745 против 4.36638 ± 0.00869 у референса (Δ −0.1046 ната; лучше
       `qwen3` 4.3201 и `qwen35` 4.2980). `03_shared_vnorm_off`
       (`tessera_shared:v_norm=false`) завершён: 4.28562 ± 0.01054 против
       4.35626 ± 0.00666 в референсе (Δ −0.0706 ната; лучше `qwen3`,
       `qwen35` и `tessera_hybrid`, но хуже нового `tessera_long` 4.2618 —
       порядок shared/long после снятия V-нормы развернулся, нужен 6-слойный
       baseline из п. 2.2).
       `04_sandwich_norm` (`tessera:v_norm=false,sandwich_norm=true`) завершён:
       4.26993 ± 0.01509 против 4.32008 ± 0.00657 у родителя `01_vnorm_off`
       (Δ −0.0501 ната, 5/5 сидов; +512 параметров; лучше `qwen3` и
       `qwen35`). Сэндвич-нормы объясняют ~16% разрыва gemma1→gemma2
       (−0.050 из −0.307).
       `05_softcap` (`attn_logit_softcapping=50,final_logit_softcapping=30`)
       завершён: 4.32340 ± 0.00570 против 4.32008 ± 0.00657 у родителя
       (Δ +0.0033, хуже на всех 5 сидах) — отклонён, в дефолт не включаем.
       `06_local_window` (окно 32/pattern 2) завершён: 4.31979 ± 0.00318 против
       4.32008 ± 0.00657 (Δ −0.0003, в пределах шума; 1 сид лучше / 4 хуже) —
       как самостоятельный механизм не принят, пересмотреть в длинном
       контексте вместе с кольцевым/banded-кэшем. Запущен `07_tessera_6l`
       (6 слоёв без окон/shared) — baseline для честного разбора
       `tessera_long`/`tessera_shared` (п. 2.2). `07_tessera_6l` завершён:
       4.27730 ± 0.01128 против 4.32008 ± 0.00657 у 4-слойной базы
       (Δ −0.0428). Декомпозиция: `long` лучше чистых 6 слоёв на 0.0155
       (4.2618 при тех же ~362k параметров, +6 параметров на
       `layer_output_scale`), `shared` хуже чистых 6 слоёв на 0.0083
       (4.2856, 331k параметров, KV 1024 Б/токен).
       `08_long_sandwich` (`tessera_long:v_norm=false,sandwich_norm=true`)
       завершён: **4.19064 ± 0.01414** против 4.26181 ± 0.00745 у родителя
       (Δ −0.0712 ната, 5/5 сидов; +768 параметров). Лучший результат среди
       Tessera и лучше всех Qwen-референсов: `qwen3` −0.1294, `qwen35`
       −0.1073, `tessera_hybrid` −0.1020; но хуже `gemma1` (+0.1536 при 870k
       параметров — нужен параметрически выровненный кандидат ~0.87M).
       `09_shared_sandwich` (`tessera_shared:v_norm=false,sandwich_norm=true`)
       завершён: **4.25758 ± 0.00991** против 4.28562 ± 0.01054 у родителя
       (Δ −0.0280, 5/5 сидов; +768 параметров; 331 584 параметра). Лучше
       `qwen3`/`qwen35`/`tessera_hybrid`, примерно на уровне `02_long_vnorm_off`
       (4.2618), но хуже `08_long_sandwich` (4.1906); чемпион — `long+sandwich`.
       `10_wide_sandwich` (`tessera:v_norm=false,d_model=128,
       ffn_hidden=352,sandwich_norm=true`, 870 784 параметра) завершён:
       **3.72303 ± 0.02796** — статистически на уровне `gemma2`
       (3.73043 ± 0.02194; Δ −0.0074) при почти равных 870k параметров;
       лучше `gemma1` (4.0370) на 0.3140 и `gemma4` (4.0329) на 0.3099;
       лучше `qwen3` на 0.5970 и `qwen35` на 0.5750; хуже только `gemma3`
       (3.5886, 1.54M) на 0.1344.
       `11_wide_long_sandwich` (`tessera_long:v_norm=false,d_model=128,
       ffn_hidden=352,sandwich_norm=true`, 1 240 582 параметра) завершён:
       **3.62877 ± 0.01489** против 3.72303 ± 0.02796 у `10_wide_sandwich`
       (Δ −0.0943, 5/5 сидов). Лучше `gemma2` на 0.1017; от `gemma3`
       (3.58861 ± 0.00980) отстаёт на +0.0402, но имеет на 19% меньше
       параметров (1.24M против 1.54M). По BPB и context gain `gemma3` тоже
       впереди (2.1908 против 2.2153 и 0.1686 против 0.1481), то есть при
       равном качестве `11` пока не обгоняет, но почти догоняет её с меньшим
       бюджетом. `gemma3` лучше на всех 5 парных сидах. Это лучший
       Tessera-результат; дальше по плану — инженерные блоки 2.2/3.1
       (shared/ring KV, GDN), длинный контекст и протокольная устойчивость.
       `12_wide_long_hd64` (тот же `11` с `head_dim_override=64`,
       1 535 878 параметров против 1 535 872 у `gemma3`) завершён:
       **3.59115 ± 0.01068** против 3.58861 ± 0.00980 — Δ +0.0025 ната,
       статистическая ничья (2 сида лучше у Tessera, 3 у gemma3; по
       acc/top-5/MRR Tessera чуть выше, по BPB/ctx gain — на одном уровне).
       Остаточный разрыв `11` с `gemma3` был в основном из-за `head_dim=32`;
       `13_geglu` для закрытия разрыва не нужен. Пункт 1 очереди закрыт.
       **Пункт 2 выполнен:** чемпионы закреплены в `ModelConfig`/`by_name`:
       `tessera_long` (+`sandwich_norm`, 362 438), `tessera_shared`
       (+`sandwich_norm`, 331 584), `tessera_wide` (1 240 582),
       `tessera_wide_hd64` (1 535 878); `tessera` база без sandwich и
       `v_norm=false`; `tessera_hybrid` без изменений. Тесты
       `Model.TesseraPresetsAreConsistentAndRun` и
       `PresetOverridesAllowTesseraExperiments` расширены, clean Debug build
       и `ctest` 34/34, Release AVX2 пересобран. Старые
       `results/reference_5seeds/` заморожены и соответствуют историческим
       конфигам; новые пресеты отражают лучшие рецепты. Следующий —
       инженерный блок (реальный shared/ring KV, chunked GDN, длинный
       контекст), затем п. 4 (протокольная устойчивость).
1.3. **Зафиксировать `rope_theta=1e6` у гибрида:** `tessera_hybrid` (1e6) уже
     лучше `qwen35` (1e7) на всех 5 парных сидах (4.2927 ± 0.0113 против
     4.2980 ± 0.0111); отличие конфигов только в этом поле — оставить как
     маленькое, но воспроизводимое преимущество.

### 2-я очередь — качество и память dense-Tessera

2.1. **Механизмы Gemma 2 по одному на базе Tessera (v_norm=false):**
     - `sandwich_norm` (нормировка выхода внимания и FFN до остатка) — первый
       кандидат: в референсе `gemma2` против `gemma1` при почти равных
       параметрах даёт −0.307 ната (4.037 → 3.730) и ppl 56.7 → 41.7;
       проверить, какую долю этого забирает сэндвич-норма на Tessera.
     - `attn_logit_softcapping`/`final_logit_softcapping` — только как
       контролируемая абляция пакета Gemma 2 (ранее планировали не добавлять;
       дефолтом только при доказанном выигрыше).
     - локальные/глобальные слои (окно) и `layer_output_scale` — после
       сэндвич-нормы; `GeGLU` vs `SwiGLU` и `query_pre_attn_scalar` vs
       `1/sqrt(head_dim)` — короткая абляция, если остаётся разрыв с Gemma.
     Каждый механизм — отдельный эксперимент, 5 сидов, сравнение с родителем и
     с `gemma1`/`gemma2`.
2.2. **Честное сравнение shared/long и реальная экономия памяти:**
     - 6-слойный baseline `tessera_6l` (v_norm=false, без shared/окон) против
       `tessera_long` и `tessera_shared` — отделить эффект «+2 слоя» от
       длинного контекста и shared KV.
     - Для `tessera_shared` реализовать реальное разделение KV-кэша (слои-
       потребители читают блок источника, адаптеры применяются при чтении), а
       для локальных слоёв — кольцевой/windowed KV и banded-attention; затем
       измерить реальный peak RSS и время, а не только архитектурные байты.
     - Объединить выигравшие механизмы в dense-кандидат и прогнать 5 сидов,
       сравнить с `qwen3`, `qwen2`, `tessera_shared`.
2.3. **Масштаб под Gemma:** собрать Tessera-кандидата на ~0.87M параметров
     (ширина/FFN/слои под бюджет `gemma1/2/4`), чтобы сравнить архитектуры
     при равных параметрах, а не только с 0.23–0.26M Qwen/Tessera; цель —
     понять, догоняет ли Tessera с механизмами Gemma 2 саму `gemma2` на
     равном бюджете.

### 3-я очередь — скорость, длинный контекст и ёмкость

3.1. **Chunked-parallel GDN + fused-кернелы** для `tessera_hybrid`: сейчас
     на seq=64 он в ~3.3 раза медленнее dense-`qwen3` (414.7 с против 118.3 с
     при 229 948 параметрах) — это цена последовательного цикла. После
     ускорения — длинный контекст seq 256/512/1024: проверить, что 512 Б
     KV/токен + O(1)-состояние дают ожидаемый выигрыш по памяти/времени и не
     теряют качество/retrieval; сравнение с `qwen35`, старый seq=64-референс
     не перезаписываем.
3.2. **Протокольная устойчивость:** для кандидата-победителя проверить
     `grad_clip` 2–5/меньший lr, больше `eval_batches` (вплоть до полной
     валидации), прогоны 4000–8000 шагов или больший словарь. Сейчас
     `best_step=2000` у всех и 70–99% шагов clipped у большинства — потолок
     не виден. Это отдельный протокол; при сравнении с Qwen/Gemma на новом
     протоколе делать отдельные замеры-референсы.
3.3. **Крупные механизмы — только после 1–2:** MLA-латентное KV, attention
     sinks, MoE с shared expert, факторизованная PLE, MTP-голова,
     мультимодальность (отдельной веткой). MoE/PLE/MTP/vision не начинать,
     пока dense-база и гибрид не превзошли или не сравнялись с референсами на
     равном бюджете; каждый механизм — отдельный эксперимент с критериями
     приёмки.

### Инженерный блок (п. 3): сделано и что осталось

**Сделано (код + тесты):**

- `KvCache` (`src/nn/kv_cache.*`): shared-KV слои и `linear_attention` больше
  не резервируют собственные K/V; локальные sliding-window слои держат
  кольцевой буфер на `sliding_window`; добавлены `key_offset()` и
  `kv_bytes()`. `Attention::forward` использует
  `attention_offset = position_offset - key_base` для корректной маски
  ring-вида. Фактическая память KV при `max_seq_len=64`, batch=1:
  `tessera` 131 072 Б, `tessera_long` **73 728 Б** (было 196 608),
  `tessera_shared` **65 536 Б** (было 196 608), `tessera_hybrid`
  **32 768 Б** (linear-слои не держат KV). `metrics.json` теперь пишет
  реальные `kv_bytes_runtime_alloc` / `kv_bytes_full_alloc_current` и
  отдельно `kv_bytes_naive_full_alloc_legacy`.
- Тесты: `Infer.CacheAllocatesOnlyNeededKvBuffers`; `TesseraForwardMatchesKvCache`
  и `Gemma4ForwardMatchesKvCache` удлинены за окно (20 и 24 токена при окне
  16) — проверяют кольцевой кэш и чтение локального shared-источника.
- **Fused GDN:** `src/ops/gdn.h/.cpp` и `autograd::gated_delta_net` — один
  узел на всю последовательность, сырые циклы forward/backward; per-token
  autograd-цикл в `LinearAttention::forward` заменён. Добавлен тест
  `Nn.GradGatedDeltaNet` (центральная разность по q/k/v/beta/g/initial_state)
  — проходит. Benchmark `tessera_hybrid`, seed 1234, 200 шагов (Release AVX2):
  **27.7 с, step_p50 0.125 с, 7396 ток/с**; у референса на 2000 шагах
  среднее ~0.207 с/шаг и 4942 ток/с (сравнение с оговоркой разной длины
  прогона), ускорение по времени шага ~1.65×.
- Clean Debug build + full `ctest` (34/34) после KvCache и fused GDN;
  Release AVX2 пересобран.
- Для п. 4 добавлены env-overrides в `apps/train.cpp`:
  `LLM_GRAD_CLIP`, `LLM_LR`, `LLM_MIN_LR_RATIO`, `LLM_EVAL_BATCHES`
  (`-1` = все доступные батчи), `LLM_WARMUP_STEPS`; `run_stage.ps1` принимает
  `-GradClip/-Lr/-EvalBatches/-WarmupSteps` и сохраняет протокол в
  `experiment.json` / `metrics.json`.

**Осталось по п. 3 (следующими шагами):**

- fused GDN пока **последовательный по токенам внутри C++** (не chunked
  WY-скан); **fused conv1d+SiLU сделан:** `src/ops/conv1d.h/.cpp` +
  `autograd::causal_conv1d_silu` заменяют per-token цикл `slice/mul/add/silu`
  в `LinearAttention::forward` одним узлом; тест
  `Nn.CausalConv1dSiluMatchesComposition` (прямая формула + final_state +
  gradcheck) проходит, полный Debug `ctest` 34/34. Release-бенчмарк
  `tessera_hybrid` (seed 1234, 200 шагов, `engineering/perf_hybrid_200_conv1d`):
  **15.39 с, step_p50 0.0667 с, 13 307 ток/с** (train/val 5.81016/5.81603
  совпали с fused-GDN-only замером 27.69 с / 0.1252 с / 7396 ток/с) — ещё
  **1.80×** быстрее (forward 1.37×, backward 2.07×); против старого
  референса (~0.207 с/шаг, ~4942 ток/с) — ~3.1× по шагу.
- chunked-параллельная форма GDN (WY-скан) — отдельный шаг.
- banded-attention для обучения/prefill: попытка fused-ядра
  (QK^T→softcap→softmax→AV только по видимому отрезку ключей,
  `ops/attention.*` + `autograd::banded_attention`) реализована, проверена
  тестом совпадения с раздельной цепочкой и gradcheck, но на seq=64
  надёжного ускорения не дала: `tessera_wide_hd64` 200 шагов — 55.10 с
  (GEMM-путь) против 56.49/58.66 с (fused) и 58.62 с (контроль после
  отката); `tessera_hybrid` — 15.39 с против 17.44/18.28 с и 17.81 с после
  отката; losses совпали. Вывод: скалярный fused-цикл не обходит AVX2
  GEMM + `fast_exp`; код откачен, модель на быстром GEMM-пути, артефакты —
  `results/tessera_progress/engineering/README.md`. Для реального
  ускорения нужен векторизованный/блочный кернел (например, блочные срезы
  с вызовом существующего GEMM).
- длинный контекст `seq 256/512/1024` для hybrid/long/shared и сравнение с
  `qwen35` ещё не запускался.
- п. 4 начат: `13_protocol_clip5_wide_hd64` — чемпион `tessera_wide_hd64` с
  `grad_clip=5.0` (остальной протокол как у референса): **3.58885 ± 0.00234**
  против 3.59115 ± 0.01068 у `12` (Δ −0.0023, 3/5 сидов лучше; std упал
  0.0107 → 0.0023), обрезка 97% шагов → 0% (2 события на 10 000), редкие
  пики `grad_norm` до 11.3 проходят без обрезки; качество не хуже, ветка
  стабильнее. Следующие проверки п. 4: полная валидация
  (`eval_batches=-1`), меньший `lr`, длинные прогоны 4000–8000 шагов.
  `14_protocol_fullval_wide_hd64` завершён: `tessera_wide_hd64`, `grad_clip=5.0`,
  `eval_batches=-1` (44 полных батча / 44 352 токена), родитель `13`:
  **3.68477 ± 0.00413** против 3.58885 ± 0.00234, Δ **+0.0959** ната.
  Обучение побитово совпало с `13` — разница только в наборе проверочных
  батчей: первые 8 из 44 батчей систематически легче остальных. Ранжирование
  моделей на фиксированных 8 батчах корректно, но абсолютный `val loss`
  оптимистичен на ~0.096; для абсолютных чисел нужна полная валидация.
  `15_protocol_lr2e4_wide_hd64` завершён: `tessera_wide_hd64`, `grad_clip=5.0`,
  `lr=2e-4` (родитель `13`, `eval_batches=8`): **3.78802 ± 0.00712** против
  3.58885 ± 0.00234 (Δ **+0.1992**, все 5 сидов хуже; ppl 44.17 против
  36.19; `best_step=2000` у всех) — уменьшение lr на 2000 шагах недосыщает
  модель; рабочим для 2000-шагового протокола подтверждён `lr=3e-4`.
  Добавлен инструмент `apps/eval_checkpoint.cpp` (target `eval_checkpoint`):
  оценивает готовый `.llmw` на проверочной части без обучения, поддерживает
  `eval_batches < 0` (полная валидация) и JSON-вывод. Замороженные чекпоинты
  `gemma3` перемерены на полной валидации (44 батча / 44 352 токена):
  **3.68160 ± 0.01387** против **3.68477 ± 0.00413** у чемпиона Tessera
  (`14`) — Δ **+0.00317** ната, статистическая ничья (3/5 сидов лучше у
  Tessera; по acc/top-5/MRR/BPB практически идентично); подробности —
  `results/tessera_progress/protocol_fullval_reference/README.md`.
  Исходный `results/reference_5seeds/` не изменялся.
  `16_protocol_steps4000_wide_hd64` завершён (5 сидов): `tessera_wide_hd64`,
  `grad_clip=5.0`, `lr=3e-4`, 4000 шагов, `eval_batches=8`, родитель `13`:
  **3.43367 ± 0.00664** против 3.58885 ± 0.00234 (Δ **−0.1552** ната, 5/5
  сидов; ppl 30.99 против 36.19, acc 30.97% против 28.75%, top-5 50.84%
  против 48.39%, BPB 2.0962 против 2.1909). `best_step` 2600–3200 (loss
  3.408–3.429), к 4000 лёгкое переобучение (`overfit gap` ~0.77), клип на
  2.4–4.4% шагов. Полная валидация сохранённого `keep_best` чекпоинта
  (44 батча / 44 352 токена): **3.53987 ± 0.01452** против
  **3.68160 ± 0.01387** у `gemma3` (Δ **−0.14173**, Tessera лучше на всех
  5 сидах; acc 28.80% против 26.97%, top-5 49.33% против 47.01%, BPB 2.1691
  против 2.2559) — чемпион уверенно превосходит `gemma3` при том же числе
  параметров (1 535 878 против 1 535 872).
  **Пункт 4 (протокольная устойчивость чемпиона) закрыт:** проверены
  `grad_clip` 1→5 (`13`), полная валидация (`14`), `lr=2e-4` (`15`),
  полная валидация `gemma3` и длинный прогон 4000 шагов (`16`).

---

## План от 21.12.2026: 2000 шагов, бюджет ~1.54M, архитектуры и новые механизмы

Полная версия с карточками экспериментов и подробными код-заметками —
`IDEAS.md` (корень репозитория). Ниже зафиксированы решения и приоритеты в
каноническом плане.

### Решения, согласованные 21.12.2026

1. **Остаёмся на 2000 шагах.** `16_protocol_steps4000_wide_hd64` — архивный
   результат отдельной ветки; новые сравнения только на основном протоколе
   2000 шагов (TinyShakespeare, vocab 1024, batch 16, seq 64, dropout 0,
   `eval_batches=8`, Release AVX2, 4 потока, сиды 1234–1238).
2. **Детали Gemma — дозированно:** отдельно проверяем **GeGLU** (главное
   отличие от SwiGLU, на wide не проверялось). `scale_embeddings`,
   Gemma-RMSNorm `(1+w)`, окно 16→32, полный RoPE на глобальном слое и
   softcap по отдельности не гоняем (шум ±0.01 на 2000 шагах, часть уже
   проверена на компакте); при необходимости — одним бандлом `gemma-align`.
3. **Распределение бюджета ~1.54M — пробуем.** `lr` 4e-4/5e-4 и
   `weight_decay`, глубина против ширины (8/4 слоя против 6), GQA/head-
   аллокация, shared-KV в wide, wide-версия `tessera_hybrid`, GeGLU.
   Скрининг 2–3 сида → 5 сидов для победителя.
4. **Полная валидация** (`eval_batches=-1`) — только для финалистов и
   итоговой сверки с Gemma; скрининг — на 8 батчах (ранжирование
   сохраняется, ~1.35× быстрее).
5. **Инженерные хвосты отложены:** chunked WY-скан GDN — если
   `tessera_hybrid` станет главным кандидатом; векторизованный/блочный
   banded-attention — под цель скорости/длинного контекста;
   `seq 256/512/1024` — отдельный протокол.

### Очередь экспериментов (2000 шагов)

| № | эксперимент | суть | статус/приоритет |
|---|---|---|---|
| 17 | `17_budget_lr4e4_wide_hd64` | `lr=4e-4`, clip5, 2000 шагов; родитель `13` | **готово (5/5)**: 3.49549 ± 0.00708 (Δ −0.0934 к `13`, 5/5) |
| 18 | `18_budget_lr5e4_wide_hd64` | `lr=5e-4` | **готово (5/5)**: 3.44972 ± 0.00903 (Δ −0.0458 к `17`); fullval **3.56012 ± 0.01283** против 16 3.53987 (Δ +0.0203) и gemma3 3.68160 — второй, лучший на 2000 шагах |
| 19 | `19_deepseek_mla` | DeepSeek MLA dense, 1 535 968 | **готово (5/5)**: 3.71915 ± 0.01928 |
| 20 | `20_deepseek_v2` | DeepSeek V2-style MLA+MoE | **готово (5/5)**: 3.82123 ± 0.02217 |
| 21 | `21_deepseek_v3` | DeepSeek V3-style MLA+MoE+bias+MTP | **готово (5/5)**: 3.83068 ± 0.01713 |
| 22 | `22_mistral_dense` | Mistral 7B-style dense, 1 535 616 | **готово (5/5)**: 3.60041 ± 0.01718 |
| 23 | `23_budget_wd005_wide_hd64` | `weight_decay=0.05`, lr=5e-4, clip5 | **скрининг 2/2**: 3.46534 ± 0.01327, Δ +0.0165 к `18` (оба хуже) — не прошёл |
| 24 | `24_budget_wd02_wide_hd64` | `weight_decay=0.2`, lr=5e-4, clip5 | **скрининг 2/2**: 3.46450 ± 0.00971, Δ +0.0157 к `18` (оба хуже) — не прошёл; wd=0.1 лучший |
| 25 | `25_budget_lr6e4_wide_hd64` | `lr=6e-4`, clip5 | **готово (5/5)**: 3.42951 ± 0.01424, Δ −0.0202 к `18` (4/5 сидов лучше) |
| 26 | `26_budget_lr7e4_wide_hd64` | `lr=7e-4`, clip5 | **готово (5/5)**: 3.41329 ± 0.00862, Δ **−0.0364** к `18` и −0.0162 к `25` (5/5 сидов); fullval 3.53535 ± 0.00758 — чуть лучше `16` 3.53987 (Δ −0.0045) и `gemma3` 3.68160 (Δ −0.146) — новый чемпион на 2000 шагах |
| 27 | `27_budget_lr8e4_wide_hd64` | `lr=8e-4`, clip5 | **готово (5/5)**: 3.41937 ± 0.00963, Δ −0.0304 к `18`, но Δ +0.0061 к `26` (26 лучше 4/5 сидов), clip 0.01%; оптимум — `lr=7e-4` (`26`) |
| 28 | `28_budget_4l_wide_hd64` | 4 слоя (ffn=657, 1 536 132) | **готово (5/5)**: 3.39715 ± 0.00741, Δ −0.0161 к `26` (4/5 сидов); fullval **3.50542 ± 0.01000** — новый чемпион (лучше `26` 3.53535 на −0.0299, `31` 3.52436 на −0.0189, `16` 3.53987, `gemma3` 3.68160) |
| 28b | `28_budget_8l_wide_hd64` | 8 слоёв (ffn=200, 1 537 160) | **скрининг 2/2**: 3.44222 ± 0.01805, Δ +0.0204 к `26` (оба сида хуже) — не прошёл |
| 29 | `29_gqa4_wide_hd64` | `n_kv_heads=4, ffn_hidden=267` (1 536 646, KV-кэш 786 КБ) | **скрининг 2/2**: 3.42166 ± 0.00742, Δ −0.0002 к `26` (ничья) — не прошёл |
| 30 | `30_budget_wide_shared` | `tessera_wide_shared` (1 534 918, 3 shared-слоя + rank4, ffn=393) | **скрининг 2/2**: 3.43852 ± 0.02742, Δ +0.0167 к `26` — не прошёл |
| 31 | `31_budget_wide_hybrid` | `tessera_wide_hybrid` (1 534 712, 8 слоёв GDN 3:1, ffn=329) | **готово (5/5)**: 3.38994 ± 0.01063, Δ **−0.0234** к `26` (5/5 сидов лучше); fullval 3.52436 ± 0.00602 (второй: лучше `26` на −0.0110, хуже `28_4l` на +0.0189); 660 с/сид — лучший по 8-батчевой оценке |
| 32 | `32_geglu_wide_hd64` | `ffn=geglu` vs SwiGLU (1 535 878) | **скрининг 2/2**: 3.41713 ± 0.00178, Δ −0.0047 к `26` (ничья/шум), в 5 сидов не добираем |
| 33 | `33_gemma_align_wide_hd64` | бандл Gemma-детали | отложено (низкий приоритет) |
| 34 | `34_mistral_tied` | `mistral_dense` с tied embeddings и `ffn_hidden=353` (1 535 872) | **скрининг 2/2**: 3.67234 ± 0.01348, Δ +0.0738 к `22` (оба хуже) — не прошёл; untied лучше |
| 35 | `35_lowrank_emb_r64_4l` | факторизованные tied-эмбеддинги `r=64` на базе `28_4l` (`ffn_hidden=694`, 1 535 620) | **скрининг 2/2**: 3.46164 ± 0.01157, Δ +0.0702 к `28_4l` (оба хуже) — не прошёл |
| 36 | `36_lowrank_emb_r32_4l` | то же `r=32` (`ffn_hidden=718`, 1 535 620) | **скрининг 2/2**: 3.54660 ± 0.00147, Δ +0.1552 к `28_4l` — не прошёл; low-rank эмбеддинги закрыты как negative result |
| 37 | `37_cross_layer_memory_bus` | `CrossLayerMemory` (creative #2): банк rank 32 @ layer 1→3, `ffn_hidden=649`, 1 536 133, `KvCache` | **скрининг 2/2**: 3.39397 ± 0.02237, Δ +0.0026 к `28_4l` (ничья/чуть хуже, высокий разброс) — не прошёл; реализация/тесты v16 остаются |
| 38 | `38_event_memory` | surprise-gated event memory (creative #1), rank 16 @ layer 1, 1 536 645, causal event bank | **скрининг 2/2**: 3.40194 ± 0.01289, Δ +0.0105 к `28_4l` (оба сида хуже) — не прошёл; реализация/тесты v17 остаются |
| 39 | `39_hierarchical_segmentation` | `tessera_4l_wide_hd64:ffn_hidden=654,segment_rank=16,segment_layer=1` (1 535 879), soft-EMA fine/coarse, чекпоинт v18 | **скрининг 2/2**: 3.40726 ± 0.00103, Δ +0.0159 к `28_4l` (оба сида хуже) — не прошёл; реализация/тесты v18 остаются |
| 40 | `40_quantized_embeddings` | `src/nn/quantized_embedding.*`: int8/int4 per-row хранение таблицы (inference/export); для 1024×128 int8 135 КБ / int4 70 КБ против 524 КБ fp32 | **готово (утилита + тесты)**: `Model.QuantizedEmbeddingStorageWorks`, Debug Model 40/40; интеграция в GGUF/чекпоинт — отдельный шаг |
| 41 | `41_phasor_attention` | `tessera_4l_wide_hd64:ffn_hidden=646,phasor_rank=16,phasor_layer=1` (1 535 621), комплексные Q/K/V (re/im), causal phasor-attention, чекпоинт v19 | **скрининг 2/2**: 3.39708 ± 0.02317, Δ +0.0057 к `28_4l` (ничья/чуть хуже, высокий разброс) — не прошёл; реализация/тесты v19 остаются |
| 42 | `42_context_to_weights` | `tessera_4l_wide_hd64:ffn_hidden=652,hyper_rank=16,hyper_layer=1` (1 536 645), causal EMA-саммари + гиперсеть + rank-1 поправка, чекпоинт v20 | **скрининг 2/2**: 3.40316 ± 0.01222, Δ +0.0118 к `28_4l` (оба сида хуже) — не прошёл; реализация/тесты v20 остаются |
| 43 | `43_latent_branching` | `tessera_4l_wide_hd64:ffn_hidden=654,branch_count=4,branch_rank=8,branch_layer=1` (1 536 718), 4 ветви/branch-mix/арбитр, чекпоинт v21 | **скрининг 2/2**: 3.40004 ± 0.00036, Δ +0.0086 к `28_4l` (оба сида хуже) — не прошёл; реализация/тесты v21 остаются |
| 44 | `44_register_file` | `tessera_4l_wide_hd64:ffn_hidden=655,register_count=4,register_rank=8,register_layer=1` (1 535 621), soft-регистры 4×8, чекпоинт v22 | **скрининг 2/2**: 3.39822 ± 0.01767, Δ +0.0068 к `28_4l` (ничья/чуть хуже, высокий разброс) — не прошёл; реализация/тесты v22 остаются |
| 45 | `45_cpc_aux` | `tessera_4l_wide_hd64:cpc_weight=0.1` (1 536 132), InfoNCE aux-loss между скрытыми t и t+4 (weight 0.1, T=0.1), без новых параметров, чекпоинт v23 | **скрининг 2/2**: 3.39715 ± 0.01850, Δ +0.0057 к `28_4l` (1 сид лучше, 1 хуже, высокий разброс; BPB 2.0739, update_ratio 0.002275) — не прошёл; ветка `mech/45-cpc-aux`, реализация/тесты v23 остаются |
| 46 | `46_kwta_ffn` | `tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8` (1 535 620), hard top-k k-WTA + STE, словарь 985×8, без новых параметров кроме словаря; чекпоинт v23 | **скрининг 2/2**: 3.49772 ± 0.02490, Δ +0.1063 к `28_4l` (оба сида хуже; ppl 33.05, acc 28.22%, BPB 2.1353; update_ratio ~9× ниже) — не прошёл; ветка `mech/46-kwta-ffn`, реализация/тесты v23 остаются |
| 47 | `47_signed_event_memory` | `tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,event_memory_inhibitory=1,event_memory_lambda=1.0` (1 536 133), два банка (event + inhibitory), signed read, общий query/out; чекпоинт v23 | **скрининг 2/2**: 3.39287 ± 0.01564, Δ +0.0015 к `28_4l` (1 сид лучше, 1 хуже, разброс выше; BPB 2.0713, acc 30.05%, update_ratio 0.00381) — ничья/чуть хуже, не прошёл; ветка `mech/47-signed-event-memory`, реализация/тесты v23 остаются |
| 48 | `48_predictive_error_residual` | `tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2` (1 535 620), token-wise low-rank предиктор `p=P_l(h)`, `e=h−p`, `h'=p+Block(e)`, слой 2; чекпоинт v23 | **скрининг 2/2**: 3.39897 ± 0.01739, Δ +0.0076 к `28_4l` (1234 хуже +0.0160, 1235 −0.0009; BPB 2.0750, context gain 0.1649) — ничья/хуже, не прошёл; ветка `mech/48-predictive-error-residual`, реализация/тесты v23 остаются |
| 49 | `49_ortho_frames` | `tessera_4l_ortho` (`ffn_hidden=656,ortho_rank=6,ortho_layers={1,2}`, 1 536 132), произведение Householder-отражений перед блоком на слоях 1–2; чекпоинт v23 | **скрининг 2/2**: 3.39710 ± 0.00110, Δ +0.0057 к `28_4l` (оба сида хуже; BPB 2.0739, acc 30.31%, update_ratio 0.00111) — ничья/хуже, не прошёл; ветка `mech/49-ortho-frames`, реализация/тесты v23 остаются |
| 50 | `50_multiscale_ema` | `tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1` (1 536 132), 4 группы часов, `α=sigmoid(θ)`, low-rank чтение `W s_t`, состояние в `KvCache`; чекпоинт v23 | **скрининг 2/2**: 3.39671 ± 0.01922, Δ +0.0053 к `28_4l` (1 сид лучше, 1 хуже, разброс выше; BPB 2.0736, update_ratio 0.002273) — ничья/чуть хуже на seq64, не прошёл; ветка `mech/50-multiscale-ema`, реализация/тесты v23 остаются |
| 51 | `51_adaptive_latent_lookahead` | `tessera_4l_wide_hd64_lookahead` (`ffn_hidden=654,lookahead_steps=2,lookahead_rank=17,lookahead_layer=1`, 1 536 005), shared low-rank residual блок + per-token gate (sigmoid), K=2; чекпоинт v23 | **скрининг 2/2**: 3.40130 ± 0.00291, Δ +0.0099 к `28_4l` (оба сида хуже; BPB 2.0764, context gain 0.1578, update_ratio 0.00344; gate активен ~11%, mean ~0.26–0.29) — хуже, не прошёл; ветка `mech/51-adaptive-latent-lookahead`, реализация/тесты v23 остаются |
| 52 | `52_write_protect_scratchpad` | `tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1` (1 536 132), read-before-write, write-protect, keep/overwrite/erase softmax-гейты, состояние в `KvCache`; чекпоинт v23 | **скрининг 2/2**: 3.39903 ± 0.00231, Δ +0.0076 к `28_4l` (оба сида хуже; BPB 2.0750, context gain 0.1825, update_ratio 0.00329) — хуже, не прошёл; ветка `mech/52-write-protect-scratchpad`, реализация/тесты v23 остаются |
| 53 | `53_anti_experts` | `tessera_4l_wide_hd64_anti` (1 536 132; 2 routed top-2 + 1 shared + 1 anti, `moe_ffn_hidden=164`, `moe_anti_scale=0.5`, sigmoid-гейты), anti-router + anti-эксперт; чекпоинт v23 | **скрининг 2/2**: 3.39678 ± 0.00383, Δ +0.0054 к `28_4l` (оба сида хуже; BPB 2.0737, context gain 0.1811, update_ratio 0.00414; anti-ветка обучается) — хуже, не прошёл; ветка `mech/53-anti-experts`, реализация/тесты v23 остаются |
| 54 | `54_divisive_normalization` | `tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3` (1 535 116), взвешенная L2-делительная нормализация (`w=softmax(channel_logits)`, `σ=softplus`, `gain=exp`) на attention+MLP слоёв 1–2; чекпоинт v23 | **скрининг 2/2**: 3.39322 ± 0.01149, Δ +0.0018 к `28_4l` (1 сид лучше, 1 хуже; BPB 2.0715, update_ratio 0.00232; context gain 0.1649) — ничья/в пределах шума, не прошёл; ветка `mech/54-divisive-normalization`, реализация/тесты v23 остаются |
| 55 | `55_adaptive_attention_temperature` | `tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true` (1 536 132), per-query `τ=exp(tanh_softcap(hW,2))` на слоях 1–3, ограничение `(e^-2,e^2)`; чекпоинт v23 | **скрининг 2/2**: 3.39941 ± 0.00042, Δ +0.0080 к `28_4l` (оба сида хуже; BPB 2.0753, context gain 0.1751, update_ratio 0.00377; τ≈1.14–1.31, энтропия почти не изменилась) — хуже, не прошёл; ветка `mech/55-adaptive-attention-temperature`, реализация/тесты v23 остаются |
| 56 | `56_sleep_replay` | training-time replay: буфер 64, каждый 8-й шаг replay, priority=loss^0.5, decay 0.99 (env), `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22) | **скрининг 2/2**: 3.39995 ± 0.02300, Δ +0.0085 к `28_4l` (1234 хуже +0.0209, 1235 лучше −0.0038; BPB 2.0756, context gain 0.1952; 250 replay-шагов, покрытие токенов 0.79) — ничья/хуже, не прошёл; ветка `mech/56-sleep-replay`, реализация/тесты остаются |
| 57 | `57_homeostatic_synaptic_scaling` | training-time optimizer homeostasis: per-row EMA `mean(g²)`, `wd_mult`/`lr_mult` по `rel=activity/mean` (env), `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22) | **скрининг 2/2**: 3.39754 ± 0.02116, Δ +0.0061 к `28_4l` (1234 хуже +0.0172, 1235 лучше −0.0049; BPB 2.0741, context gain 0.1814; activity cv 1.40/1.31→~1.10) — ничья/чуть хуже, не прошёл; ветка `mech/57-homeostatic-synaptic-scaling`, реализация/тесты остаются |
| 58 | `58_natural_gradient` | training-time Muon-подобный спектральный preconditioner (28 матриц / 1 402 368 параметров; 3 шага Newton–Schulz, RMS=1, clamp ±8, AdamW-fallback; env), `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22) | **скрининг 2/2**: 3.38297 ± 0.01774, Δ **−0.0085** к `28_4l` (1234 ничья +0.0002, 1235 лучше −0.0171; BPB 2.0652, acc 30.80%; std 0.0177; NG-время ~+104 с) — слабый положительный сигнал/ничья с высокой дисперсией; ветка `mech/58-natural-gradient`, реализация/тесты остаются |
| 59 | `59_wavelet_lifting` | `tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1` (1 536 132), causal multi-resolution lifting (predict/update low-rank, 3 уровня, обратимость), состояние в `KvCache`; чекпоинт v23 | **скрининг 2/2 (seq64 пилот)**: 3.39962 ± 0.01948, Δ +0.0082 к `28_4l` (1234 хуже +0.0181, 1235 −0.0017; BPB 2.0754, context gain 0.1858) — хуже/ничья на seq64, 5 сидов не запускались; ветка `mech/59-wavelet-lifting`, реализация/тесты v23 остаются; главный смысл — длинный контекст |
| 60 | `60_morphogen_field` | `tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59` (1 536 129), causal reaction-diffusion поле `D∇²m+f(m,h)`, 2 шага, состояние в `KvCache` (+64 Б); чекпоинт v23 | **скрининг 2/2 (seq64 пилот)**: 3.39661 ± 0.01352, Δ +0.0052 к `28_4l` (1234 хуже +0.0109, 1235 ничья −0.0005; BPB 2.0736, context gain 0.1697) — хуже/ничья, не прошёл; ветка `mech/60-morphogen-field`, реализация/тесты v23 остаются; главный смысл — длинный контекст |
| 61 | `61_neuromodulation` | `tessera_4l_wide_hd64:ffn_hidden=655,nm_rank=4,nm_layer_mask=15,nm_beta=0.8` (1 535 620), causal `m_t=βm_{t-1}+(1−β)tanh(W_in h_t)`, gain `1+tanh(W_l m_t)` на всех слоях, состояние в `KvCache` (+16 Б); чекпоинт v23 | **скрининг 2/2**: 3.39978 ± 0.02449, Δ +0.0084 к `28_4l` (1234 хуже +0.0218, 1235 лучше −0.0051; BPB 2.0755, context gain 0.1880; `m_t`/gain активны) — ничья/хуже, не прошёл; ветка `mech/61-neuromodulation`, реализация/тесты v23 остаются |
| 62 | `62_developmental_pruning` | training-time overgrowth `ffn_hidden=700` (1 602 180) → 1000 шагов → magnitude-прунинг 172 нейронов → baseline `ffn_hidden=657` (1 536 132), 1000 шагов finetune; env, финальный чекпоинт v22 | **скрининг 2/2**: 3.40497 ± 0.01335, Δ +0.0136 к `28_4l` (оба сида хуже; BPB 2.0787, context gain 0.1710; overgrown-фаза тоже без выигрыша) — хуже, не прошёл; ветка `mech/62-developmental-pruning`, реализация/тесты остаются |
| 63 | `63_hamiltonian_residual` | `tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1` (1 536 070), symplectic leapfrog `(q,p)` с low-rank `V(q)=0.5||qA||²`, 2 шага, residual-gate; чекпоинт v23 | **скрининг 2/2**: 3.38853 ± 0.00617, Δ −0.0029 к `28_4l` (оба сида чуть лучше; BPB 2.0686, context gain 0.1711; energy drift/обратимость проверены) — слабый сигнал/ничья в пределах шума, 5 сидов не запускались; ветка `mech/63-hamiltonian-residual`, реализация/тесты v23 остаются |
| 64 | `64_predictive_coding_equilibrium` | `tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2` (1 535 989), 2 латентных уровня, error-нейроны, precision, K=2 релаксации, token-wise; чекпоинт v23 | **скрининг 2/2**: 3.39838 ± 0.01903, Δ +0.0070 к `28_4l` (1234 хуже +0.0165, 1235 −0.0026; BPB 2.0746, context gain 0.1924) — ничья/хуже, 5 сидов не запускались; ветка `mech/64-predictive-coding-equilibrium`, реализация/тесты v23 остаются |
| 65 | `65_kfac_natural_gradient` | training-time: `KfacPreconditioner` — 28 матриц (Q/K/V/O + FFN gate/up/down), `A=E[xxᵀ]`, `G=E[δδᵀ]` (EMA 0.9, факторы раз в 10 шагов, демпфированные обратные раз в 50), momentum 0.9, RMS-нормировка, клэмп ±8, fallback на AdamW; embedding/нормы — AdamW; `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22) | **скрининг 2/2**: 3.46914 ± 0.01530, Δ **+0.0777** к `28_4l` (оба сида хуже; BPB 2.1178, overfit gap 0.577/0.726 против 0.317/0.491; на 400/800 лучше базы, к 1200 сходятся, к 2000 хуже; ~+17% времени) — ускоряет оптимизацию, но усиливает переобучение; хуже, не прошёл; 5 сидов не запускались; ветка `mech/65-kfac-natural-gradient` (`badc30f`) |
| 66 | `66_gauge_fixing` | training-time: точная 1D-симметрия SwiGLU `up_j→b·up_j, down_j→down_j/b` (SiLU не однородна: буквальная 2D `gate/up` ломает forward, max|Δlogit| 1.7e-3); фикс `up_j←up_j/‖up_j‖`, `down_j←down_j·‖up_j‖` после `optimizer.step` (`LLM_GAUGE=1`), моменты AdamW не пересчитываются; 0 параметров, v22 | **скрининг 2/2**: 3.40852 ± 0.00842, Δ **+0.0171** к `28_4l` (оба сида хуже: +0.0192/+0.0151; BPB 2.0808, clip 9/9 против 0/0, grad_norm max 6.45/6.85, update_ratio ~в 2× ниже) — хуже, 5 сидов не запускать; дрейф орбиты и без фикса мал (~0.04%/шаг); ветка `mech/66-gauge-fixing` (`cdbeade`) |
| 67 | `67_polyak_ema_selfdistill` | training-time: EMA весов `θ̄←β_t·θ̄+(1−β_t)·θ` (β=0.995, warmup `min(β,1−1/(t+1))`, `LLM_EMA=1`, start 0), финальный val/чекпоинт на `θ̄` (v22, 0 параметров); self-distill не реализован (λ>0 отклоняется) | **5 сидов — УСТОЙЧИВО ЛУЧШЕ (новый чемпион)**: 3.38764 ± 0.00892 против `28_4l` 3.39715 ± 0.00741, Δ **−0.00950** (5/5 сидов лучше, paired t=−11.75; BPB 2.06808 против 2.07388, acc 30.57% против 30.31%, MRR 0.40567 против 0.40383); **fullval 3.49628 ± 0.01109 против 3.50542 ± 0.01000, Δ −0.00914, 5/5 сидов**; 0 параметров, инференс/чекпоинт v22 без изменений; ветка `mech/67-polyak-ema-selfdistill` (`0fc7efe`) |
| 68 | `68_loss_importance_sampling` | training-time: `ImportanceSampler` — 6428 блоков×64, EMA потерь блоков 0.99, warmup 300, `q=mix·(1/N)+(1−mix)·loss_ema^α/Σ` (α=1.0, mix=0.5), self-normalized веса `1/(N·q)`; env `LLM_IS=1`, модель/v22 не менялись | **скрининг 2/2**: 3.42709 ± 0.01972, Δ **+0.0357** к `28_4l` (оба сида хуже: +0.0457/+0.0256; BPB 2.0922, context gain 0.1964; покрытие 98%, ESS ~6346/6428, corr(loss_ema,freq) 0.23/0.24) — хуже, 5 сидов не запускать; ветка `mech/68-loss-importance-sampling` (`fce7efe`) |
| 69 | `69_multi_token_prediction` | training-time: tied-голова, доп. CE на `x_{t+2}` (λ₂=0.3) и `x_{t+3}` (λ₃=0.1) с линейным decay (`LLM_MTP=1`), 0 новых параметров, v22 | **скрининг 2/2**: 3.42769 ± 0.00277, Δ **+0.0363** к `28_4l` (оба сида хуже; BPB 2.0925, context gain 0.1666; aux CE₂ 6.005, CE₃ 6.730) — хуже, 5 сидов не запускать; ветка `mech/69-multi-token-prediction` (`e74dccc`) |
| 70 | `70_spectral_ppmi_init` | инициализация tied `W_emb` = `U·Σ^0.5` из top-128 SVD PPMI (окно 8, shift 1, train-only; `build_ppmi_init.py`, `emb_init_ppmi.bin` 1024×128 float32), env `LLM_EMB_INIT`; масштаб до init_std=0.02; модель/v22 не менялись | **5 сидов — УСТОЙЧИВО ЛУЧШЕ (новый чемпион)**: 3.38015 ± 0.00583 против `28_4l` 3.39715 ± 0.00741, Δ **−0.01699** (5/5 сидов лучше, paired t=−3.27); **fullval 3.49207 ± 0.01203 против 3.50542 ± 0.01000, Δ −0.01335** (4/5 сидов; t=−1.88); BPB 2.06351, acc 30.50%, top5 50.96%, MRR 0.40665; лучше `67` (3.38764/3.49628) на 5 сидах; ветка `mech/70-spectral-ppmi-init` (`45112c1`) |
| 71 | `71_hierarchical_softmax_spectral` | `tessera_4l_wide_hd64:hier_head=1` (1 536 132, 0 новых параметров): дерево Ward-агломерации по PPMI-строкам (1024 листа, 1023 узла, mean depth 11.52, max 17), прототипы узлов = mean tied-эмбеддингов поддерева, `log p(t)=Σ log σ(±⟨h,proto_n⟩)`; чекпоинт v23 (v22 читается) | **скрининг 2/2**: 5.28662 ± 0.02951, Δ **+1.895** к `28_4l` (оба сида хуже; ppl 197.7, acc 11.22%, MRR 0.1709, empty_prob 35.3%, train loss 5.03–5.13 — недообучение; выигрыша по FLOPs нет) — сильно хуже, 5 сидов не запускать; ветка `mech/71-hierarchical-softmax-spectral` (`85bef0d`) |
| 72 | `72_lowrank_tied_head_to_ffn` | `tessera_4l_wide_hd64:emb_rank=96,ffn_hidden=670` (1 535 620, v23): tied `W=U·V` (1024×96 + 96×128, −20 480) → ffn +13 (657→670); диагностика: PPMI top-96 энергия 59.4%, обученные эмбеддинги top-96 98.95% | **скрининг 2/2**: 3.46829 ± 0.02521, Δ **+0.0769** к `28_4l` (оба сида хуже: +0.0908/+0.0629; BPB 2.1173, MRR 0.3951; согласуется с 35/36) — хуже, 5 сидов не запускать; ветка `mech/72-lowrank-tied-head-to-ffn` (`898f598`) |
| 73 | `73_attention_window_realloc` | `tessera_4l_wide_hd64_gfirst` (1 536 132): глобальный слой первым — `layer_sliding={0,1,1,1}`, theta=1e6 + partial RoPE 8 на слое 0; 0 параметров, чекпоинт v22; бонус-пакет (SGHMC/Armijo/Штифель) не делался | **скрининг 2/2**: 3.41696 ± 0.01058, Δ **+0.0256** к `28_4l` (оба сида хуже: +0.0366/+0.0145; BPB 2.0860, context gain 0.1885; distance глобального слоя ~5.2–5.7 вместо 14.7) — порядок слоёв не симметрия, хуже; 5 сидов не запускать; ветка `mech/73-attention-window-realloc` (`6c9ceee`) |
| — | отложено | hash/VQ/PQ/byte-level/PKM эмбеддинги; adaptive/hierarchical/sampled softmax; `mixtral_moe`; `deepseek_moe`/`v3_2_sparse`/V4; long-context | **Tier 4**: только при смене цели/большом словаре/длинном контексте |

### Радикальные переосмысления алгоритма (23.12.2026, кандидаты 74+)

**Переосмысление обработки знания.** В рабочем режиме модель выполняет две
операции одним и тем же примитивом «query·keys → softmax → взвешенная сумма
values»: attention читает *эпизодическую* память (контекст), FFN — *семантическую*
(веса как слоты key-value памяти, Geva et al.). Оба — чтение ассоциативной
памяти; разница только в источнике ключей. Отсюда три направления: объединить
примитив (74), заменить примитив (76/77/80), исправить его вырождения (75).

**Аудит «что может замедлять или портить результат» (проверить до/параллельно):**
1. `wd=0.1` по tied-эмбеддингу: изотропное стягивание всех 1024×128 токенных
   векторов — обычно эмбеддинги исключают из weight decay; диагностика;
2. attention sink / коллапс энтропии паттернов при d=128 — диагностика по логам
   `28_4l`; 3. глобальный слой стоит последним: дальний контекст доступен только
   после 3 локальных слоёв (порядок слоёв — симметрия, 0 параметров);
4. финальный итерат без усреднения (→67); 5. Zipf-доминация CE: градиент
   голодает по редким токенам (per-token loss-диагностика); 6. dropout=0 при
   ~7 эпохах: лёгкий embedding-dropout (training-time).

| No | идея | суть | статус/приоритет |
|---|---|---|---|
| 74 | `74_unified_associative_memory` | `tessera_4l_wide_hd64:uam_slots=986` (1 535 624), один блок = один softmax по {прошлые токены (GQA, RoPE, окно 16/global) ∪ 986 слотов `uam_key/uam_value` (×128) + обучаемый `uam_slot_bias`}, FFN удалён; чекпоинт v23 | **скрининг 2/2**: 3.64537 ± 0.04533, Δ **+0.254** к `28_4l` (оба сида хуже: +0.282/+0.226; BPB 2.2254, MRR 0.3642, ~2.1× медленнее, ~2.5× памяти) — идея не подтвердилась; 5 сидов не запускать; ветка `mech/74-unified-associative-memory` (`bc5bdec`) |
| 75 | `75_attention_repulsion` | `tessera_4l_wide_hd64:attn_repulsion=0.2` (1 536 132, λ — конфиг-скаляр): вариант A — межслойное отталкивание `logits_l = scale·QKᵀ − λ·w_{l−1}` (веса предыдущего слоя, слои 1–2; stateless, `KvCache` не менялся); чекпоинт v23 (v22 читается) | **скрининг 2/2**: 3.39386 ± 0.00401, Δ **+0.00245** к `28_4l` (оба сида хуже: +0.0014/+0.0035; BPB 2.0719, context gain 0.1780; синтетика: при λ=8 энтропия растёт) — ничья/чуть хуже, 5 сидов не запускать; ветка `mech/75-attention-repulsion` (`64a0e3b`) |
| 76 | `76_iterated_single_block` | `tessera_4l_wide_hd64:tie=2,ffn_hidden=1571` (1 535 618), weight tying 2×2: слои 0,2 → блок A, 1,3 → блок B; `layer_output_scale` общий на блок; чекпоинт v23 | **скрининг 2/2**: 3.44374 ± 0.02934, Δ **+0.0523** к `28_4l` (оба сида хуже: +0.069/+0.035; BPB 2.1023, context gain 0.1580, ~1.39× медленнее) — гипотеза не подтвердилась; 5 сидов не запускать; ветка `mech/76-iterated-single-block` (`1eec3f1`) |
| 77 | `77_pure_ssm_stack` | `tessera_4l_pure_gdn`: 4 слоя, все Gated DeltaNet, ни одного softmax-attention, QKVO-бюджет → FFN (`ffn_hidden=858`, 1 535 696), состояние GDN 800 float/слой (12.8 КБ против 114.7 КБ KV), чекпоинт v22 | **скрининг 2/2**: 3.42962 ± 0.00216, Δ **+0.0382** к `28_4l` (оба сида хуже; BPB 2.0937, context gain 0.1565; ~10% быстрее) — хуже, 5 сидов/fullval не запускать; чистая рекуррентная форма проигрывает, выигрыш семейства даёт гибрид `31`; ветка `mech/77-pure-ssm-stack` (`4009e23`), реализация/тесты остаются |
| 78 | `78_knn_lm_retrieval` | kNN-LM (Khandelwal 2020): датастор скрытых состояний корпуса + блендинг распределений; знание в данных, а не в весах | требует согласования протокола (меняет инференс) |
| 79 | `79_riemannian_head` | линейная tied-голова = изотропная гауссова плотность `‖h−w_t‖²`; обобщить: `logits=−½‖h−w_t‖²_{M(h)}`, `M(h)=I+low-rank(h)` — контекстная метрика | **скрининг 2/2**: 3.44521 ± 0.00308, Δ **+0.0538** к `28_4l` (оба сида хуже: +0.0521/+0.0555; BPB 2.1032, MRR 0.3991; `riemann_rank=16,ffn_hidden=646`, 1 523 348, v23; `g_mean` 1.61/2.09, `|Δlogit|` 116, log_z −103 — метрика доминирует по масштабу) — хуже, 5 сидов не запускать; ветка `mech/79-riemannian-head` (`29bb1a2`) |
| 80 | `80_log_domain_mixing` | мультипликативное микширование в log-пространстве: `y=exp(Σ w_i log v_i)` вместо `Σ w_i v_i` (произведение экспертов, AND-взаимодействия; n-граммы = произведения переходов) | curiosity; низкая уверенность |

**Порядок запуска серии 65+ (23.12.2026; исторический план — ВЫПОЛНЕН, итоги
по всем пунктам см. ниже: «Автономная очередь 23.12.2026»):**
1. **Аудит порчи** (почти бесплатно): диагностика attention-энтропии и
   per-token loss по логам `28_4l`; исключение tied-эмбеддинга из weight
   decay; порядок слоёв (глобальный первым); финальный итерат vs EMA (`67`).
2. **`65_kfac_natural_gradient`** — сильнейший кандидат фундаментальной
   серии (строгий апгрейд `58`: эвристика → геометрия Фишера).
3. **`74_unified_associative_memory`** и **`76_iterated_single_block`** —
   самые смелые перестройки примитива.
4. Далее по убыванию ожидания: `69` → `68` → `70` → `71` → `66` → `75` →
   `79` → `73` → `72`; `78` — только после согласования протокола (меняет
   инференс), `80` — curiosity.
Каждый механизм — отдельная ветка от `main`, unit/synthetic/Train-тесты,
clean Debug/Release, smoke, 2 сида против `28_4l`, отчёт
`results/tessera_progress/<exp>/experiment.md`; правила серии 45–64
сохраняются (изоляция, бюджет ~1.536M, выключено по умолчанию).

**Замер оси «данные вместо весов» (23.12.2026):** standalone KT-статистика на
протокольных 8192 токенах (окна 64) — биграмма **4.374**, триграмма 5.364,
blend 4.861 ната (`results/tessera_progress/ctw_benchmark/ctw_bench_results.md`)
против чемпиона **3.39141** — чистая статистика отстаёт на ~0.98 ната;
гибрид (`78`) — ограниченный бонус, не прорыв. Приоритет копания тогда:
`77_pure_ssm_stack`, затем скетч-произведения (ось 1) — **оба выполнены
23.12.2026: `77` — хуже (+0.0382), `83` — хуже (+0.0118), не прошли**.

### Собственные мысли по улучшению кода (код-уровень)

- **Конфиги/override.** `ModelConfig::by_name` поддерживает скалярные
  override, но `layer_sliding`, `layer_rope_theta`, `layer_partial_rope_dim`,
  `layer_kv_sources`, `layer_linear_attention` — векторы фиксированной длины.
  Для экспериментов 20–23 нужны явные пресеты с корректными массивами; затем
  рефакторинг — хелпер пересборки layer-расписаний (`rebuild_layer_schedules`)
  + тесты на override `n_layers`, проверка `parameter_count()`/`validate()` в
  `Model.TesseraPresetsAreConsistentAndRun`.
- **Протокол/метрики.** Добавить `LLM_WEIGHT_DECAY` в `apps/train.cpp`
  (рядом с `LLM_GRAD_CLIP`/`LLM_LR`), `-WeightDecay` в
  `results/tessera_progress/run_stage.ps1`, колонку `weight_decay` в
  `make_summary.ps1`/`metrics.json`; тест на попадание env в metrics.
- **Автоподбор бюджета.** Мини-утилита/тест перебирает `d_model`,
  `ffn_hidden`, `n_layers`, `n_heads`, `head_dim_override` и печатает
  `parameter_count()` с целью 1 535 878 ± 1% — ускорит выбор 8L/4L и GQA.
- **Wide hybrid.** Для 23: `layer_linear_attention` длины `n_layers` (3 GDN +
  1 attention или 7:1), проверка `validate()` (QK-норма/`v_norm=false`),
  тесты `TesseraForwardMatchesKvCache` и
  `Infer.CacheAllocatesOnlyNeededKvBuffers` с новыми байтами KV; GDN-слои не
  резервируют KV.
- **Banded-attention (альтернатива откаченной скалярной версии):** не писать
  fused-цикл, а делать блочные срезы `Q_block × K_band` через существующий
  оптимизированный GEMM: для блока запросов `[q0, q0+B)` брать ключи
  `[max(0, q0-W+1), q0+B)`, сдвигать `query_offset` на `q0 - k0`, вызывать
  `matmul -> masked_softmax -> matmul`, склеивать `cat`; тест на совпадение с
  полным путём (1e-5) и бенчмарк `wide_hd64` 200 шагов. Диагностику либо
  отключать (`stats == nullptr`), либо собирать из блоков.
- **Chunked GDN (когда hybrid станет главным):** WY-скан блоками 16/32 с
  параллельным вычислением внутри блока и переносом состояния между
  блоками; backward через сохранённые состояния; тест `Nn.GradGatedDeltaNet`
  + сравнение с текущим `ops/gdn.cpp`; пока не трогаем.
- **Инфраструктура:** `eval_checkpoint` для fullval финалистов; сохранять все
  замеры в `engineering/README.md` (включая negative results); повторять
  бенчмарки на одной загрузке машины (разброс 5–15%); после правок — Debug
  `ctest` 34/34 и Release AVX2 `train.exe`.

### Разбор открытых архитектур (Mistral, DeepSeek, другие)

- **DeepSeek (V2/V3/R1/V3.2):** MLA (низкоранговое сжатие K/V в латент +
  decoupled RoPE — прямая линия нашей KV-памяти), DeepSeekMoE
  (fine-grained эксперты + shared expert, aux-loss-free балансировка), MTP
  (доп. головы предсказания t+2… — дешёвый aux-loss), NSA/DSA (sparse
  attention для длинного контекста).
- **Mistral:** 7B — GQA + SWA + SwiGLU/RMSNorm/RoPE (SWA у нас уже есть);
  Mixtral 8x7B/8x22B — top-2 MoE; Codestral Mamba — SSM-ветка.
- **Другие открытые/бесплатные:** Llama 2/3/4 (в основном dense LLaMA-схема;
  Llama 4 — MoE), Qwen2/2.5/3/3.5 (уже в референсе; Qwen3.5 — GDN),
  Gemma 2/3/4 (уже), Phi-3/4, SmolLM2/3, OLMo/OLMo 2/OLMoE (полностью
  открытые данные/код), Falcon/Falcon-H1, Yi, GLM-4/4.5, MiniCPM, InternLM2/3,
  Granite, Nemotron, Kimi K2/Moonlight (MoE + Muon), MiniMax, Apple
  OpenELM/MobileLLM, BitNet b1.58 (тернарные веса), T5/UL2 (encoder-decoder),
  диффузионные LM (LLaDA/Mercury); альтернативные последовательностные:
  Mamba/Mamba-2, RWKV-7, RetNet, Jamba/Zamba/Bamba, Hymba, Gated DeltaNet.
- **Что переносить в код (план):** (1) MLA — `mla_kv_rank`, down/up
  проекции, латент в `KvCache`, тесты gradcheck/cache/`kv_bytes`; (2) MoE —
  `MoEFeedForward` (router top-k, shared expert, балансировка), тесты
  градиентов/детерминизма/загрузки экспертов; (3) MTP — aux-голова, вес
  `mtp_weight` в `TrainConfig`, отдельные поля в metrics, совместимость
  чекпоинтов; (4) Mistral SWA/MoE — SWA уже есть, Mixtral = top-2 MoE;
  (5) SSM/гибриды — соотношение GDN:attention 3:1 vs 7:1; (6) sparse/long —
  позже. Перед «новым» механизмом — обязательная проверка prior art.

### Творческие идеи (7 механизмов, подробные код-планы — в `IDEAS.md`)

1. **Событийная консолидация памяти (surprise-gated event memory):** запись
   в low-rank память только по триггеру удивления/энтропии, фоновая
   консолидация и content-addressed чтение. Код: `nn/event_memory.*`,
   состояние `(batch, slots, kdim, vdim)`, гейт `sigmoid(a*(surprise-thr))`,
   стирание/запись, surprise из логитов detach; тест recall на длинном
   контексте, память в байтах.
2. **Межслойная шина памяти (cross-layer memory bus):** ранние слои пишут
   сжатые представления в общий банк, поздние читают cross-attention-ом.
   Код: `CrossLayerMemory` в `model.cpp`, `W_write`, `W_q`, residual-гейт,
   расширение `KvCache`; тест head-to-head с `tessera_wide_hd64` и синтетика.
3. **Фазовое/интерференционное внимание (phasor attention):** обучаемые фазы
   Q/K, комплексная интерференция вместо softmax. Код: `ops/phasor_attention.*`
   (пары re/im, частоты `theta[h,d]`), autograd-backward, тест gradcheck,
   эквивариантность, recall/copy.
4. **Ветвящееся латентное планирование (latent what-if branching):** K
   латентных ветвей через общий блок, cross-branch mixing, обучаемый арбитр.
   Код: `n_branches` в `Block`/`Model`, aux-loss на диверсити, тесты формы/
   градиентов; риск compute ×K и коллапса.
5. **Динамическая иерархическая сегментация:** обучаемые split/merge-гейты
   строят сегменты (токен→фраза→абзац), внимание на выбранной гранулярности.
   Код: `SegmentPooler` (boundary-логиты из `[h_t, h_{t+1}]`, soft/STE
   пулинг, 2 уровня, обратный unpolling); тест причинности/шума/длины.
6. **Гиперсеть «контекст → low-rank веса»:** гиперсеть генерирует `A_l,B_l`
   к весам блоков во время forward. Код: `ContextHyperNet` → low-rank ветка
   в `Linear::forward` `y = xW^T + scale*(xB^T)A^T`, causal-саммари, тесты
   градиентов/кэша; риск вырождения в обычное внимание.
7. **Дифференцируемая регистровая машина:** регистры + мягкие операции
   copy/add/compare/swap (Gumbel/STE). Код: `RegisterFile` в `model.cpp`/
   `ops/register.*`, тесты причинности/градиентов, бенчмарк на copy/sort/
   арифметике; риск хрупкости дискретных градиентов.

Перед запуском каждой идеи: prior-art обзор (fast weights/TTT/Titans,
VSA/HRR, NTM/DNC, MoE, MTP, adaptive compute, BLT уже существуют),
минимальный прототип + gradcheck на синтетике, затем сравнение на равных
параметрах/FLOPs/памяти; критерий — измеримое преимущество, а не «стало
интересно».

### Приоритетный план по перспективности (21.12.2026)

**Уже сделано / не повторяем:** 1–32 (референс, бюджет, DeepSeek/Mistral,
структурные). Чемпион по полной валидации — `28_budget_4l_wide_hd64`
(3.50542 ± 0.01000); по 8-батчевой оценке — `31_budget_wide_hybrid`
(3.38994 ± 0.01063, fullval 3.52436). Все новые механизмы — отдельные
эксперименты с сохранением архива; 2 сида скрининг → 5 сидов + fullval
только при пользе.

**Быстрые тактические добивки (не новые механизмы; дёшево, можно до/рядом
с Tier 1):**
- `lr` 6e-4/8e-4 для `28_4l` и `31_hybrid` (по 2 сида; `lr=7e-4` подобран
  на 6-слойной модели, у 4L/гибрида оптимум может отличаться);
- sweep глубины 3L/2L (`ffn_hidden≈962/1571`, ~1.536M): тренд 8L→6L→4L
  улучшался; продолжить, если 3L даст выигрыш, иначе зафиксировать `28_4l`.

**Новые механизмы и подходы — порядок от самых перспективных:**

*Tier 1 — делать первыми (низкая цена, прямая проверка на нашем бюджете):*
1. **`34_mistral_tied`** — tied-эмбеддинги для `mistral_dense` + `ffn_hidden=353`
   (ровно 1 535 872 параметра). Только новый пресет, без изменения ядра;
   2 сида. Ожидание: небольшой эффект ±0.01–0.02, но почти бесплатно.
2. **`35_lowrank_emb_r64_4l` / `36_lowrank_emb_r32_4l`** — факторизованные
   tied-эмбеддинги `E_low(vocab×r) @ V(r×d)` на базе `28_4l`, с компенсацией
   бюджета в FFN (`ffn_hidden≈694` при `r=64`, `≈718` при `r=32`, оба
   ~1 535 620). Экономия 57k/94k параметров и ускорение выходной головы
   (`d·r + r·V` вместо `V·d`); нужен чекпоинт v15, тесты forward/backward/
   cache, затем 2 сида. Главный архитектурный кандидат из «эмбеддингов».
3. **`37_cross_layer_memory_bus`** — самый дешёвый из творческих механизмов:
   ранние слои пишут сжатый банк rank r, поздние читают cross-attention;
   переиспользует `matmul`/`masked_softmax`/`KvCache`. Прототип + тесты
   причинности и full-vs-cache, затем 2 сида против `28_4l`.

*Tier 2 — после Tier 1 (средняя цена/риск, польза скорее для длинного
контекста/памяти):*
4. **`38_event_memory`** — surprise-gated event memory: сначала синтетический
   recall/needle-in-haystack, затем LM при появлении длинного контекста.
5. **`39_hierarchical_segmentation`** — динамические split/merge-сегменты:
   сначала тесты причинности/длины/шума, потом LM.
6. **`40_quantized_embeddings`** — int8/int4-хранение таблицы эмбеддингов для
   inference/export (per-row scale): практичная память/чекпоинт, не quality.
   Делать после фиксации архитектуры.

*Tier 3 — позже (нишевые/рискованные/дорогие):*
7. **`41_phasor_attention`** — фазовое/интерференционное внимание: нужен
   отдельный ops + backward, сначала synthetic binding/recall.
8. **`42_context_to_weights`** — гиперсеть «контекст → low-rank веса»:
   ниша адаптации к документу, риск вырождения/нестабильности.
9. **`43_latent_branching`** — K латентных ветвей: compute ×K, риск коллапса.
10. **`44_register_file`** — soft register file: алгоритмическая синтетика
    (copy/sort/арифметика), не приоритет для TinyShakespeare.

*Tier 4 — отложено/заморожено:*
- hash-эмбеддинги, VQ/PQ, byte-level/tokenizer-free, PKM — ниша больших
  словарей/памяти, для `vocab=1024` проигрывают по ожидаемой пользе;
- adaptive/hierarchical/sampled softmax — только для `vocab` 100k+;
- `33_gemma_align_wide_hd64`, `mixtral_moe`, `deepseek_moe`,
  `deepseek_v3_2_sparse`, V4 — низкий приоритет/опционально;
- long-context `seq 256/512/1024`, chunked WY-скан GDN, блочный/IO-aware
  attention (FlashAttention-подобный) — отдельный протокол; если цель
  смещается в длинный контекст, поднять в Tier 2.

### Предложение 21.12.2026 (обсуждается): расширенный референс Mistral/DeepSeek

Завести отдельный замороженный набор `results/reference_extended_5seeds/`
(основной протокол 2000 шагов, 5 сидов), не трогая `results/reference_5seeds/`:
`mistral_dense` (SWA+GQA+SwiGLU+RMSNorm+RoPE; масштабы ~0.26/0.87/1.54M),
`mixtral_moe` (top-2), `deepseek_mla` (латентный K/V, ~0.26M и ~1.54M),
`deepseek_moe` (fine-grained + shared expert), опционально `deepseek_v3_lite`
(MLA+MoE) и MTP как aux-loss. Порядок: Mistral dense → MLA → MoE → MTP →
заморозка extended reference. Это маленькие синтетические пресеты, не
реальные веса Mistral/DeepSeek; детали и код-заметки — в `IDEAS.md` (§6).
**Проверка реальных весов Mistral выполнена (21.12.2026):** `Ministral 3B`
в Q4_K_M GGUF (`out/models/Ministral-3b-instruct.Q4_K_M.gguf`, ~1.997 ГБ,
SHA-256 совпал) запущен через `gguf_generate --raw` **без f32 и без `.llmw`**
(mmap + деквант на лету): форма `vocab=32000 d_model=4096 layers=14
heads=32/8 head_dim=128 ffn=14336`, KV-кэш 28 МБ; ответ на `"The capital of
France is"` — связный текст, но медленно (2339 мс/ток, скалярный `matvec`).
Подробности и логи — `results/tessera_progress/mistral_q4/README.md`.

**Бюджет/lr (21.12.2026):** `17_budget_lr4e4_wide_hd64` (`lr=4e-4`,
`grad_clip=5.0`, 2000 шагов, 5 сидов) завершён: **3.49549 ± 0.00708** против
**3.58885 ± 0.00234** у `13` (Δ **−0.0934**, 5/5 сидов; ppl 32.97, acc
29.36%, top-5 49.53%, BPB 2.1339, ctx gain 0.1856; clip ~0%, best_step=2000
у всех). `18_budget_lr5e4_wide_hd64` (`lr=5e-4`, `grad_clip=5.0`, 2000
шагов, 5 сидов 1234–1238) завершён: **3.44972 ± 0.00903** против
**3.49549 ± 0.00708** у `17` (Δ **−0.0458**, 5/5 сидов лучше; ppl 31.49,
acc 29.58%, top-5 50.05%, MRR 0.3970, BPB 2.1060, ctx gain 0.1785; clip
~0.02%, `best_step=2000` у всех) — новый лучший результат на 2000 шагах.
Полный Debug `ctest` после GGUF/Mistral/MTP правок — 34/34; после
добавления `Train.DeepSeekPresetsTrainAndCheckpoint` группа `Train` —
35/35. Release `train.exe` пересобирается с DeepSeek-пресетами.

**DeepSeek MLA (21.12.2026):** первый пресет DeepSeek реализован и покрыт
тестами: `ModelConfig::deepseek_mla()` (~1 535 968 параметров: d_model=128,
6 слоёв, 4 головы, head_dim=64, ffn=385, `mla_kv_rank=16`,
`mla_rope_dim=16`). В `Attention` добавлена ветка `forward_mla` (Q
content+rope, латент K/V → RMSNorm → up K/V, общий decoupled K rope,
scores = content+rope, scale `1/sqrt(head_dim+rope_dim)`); `KvCache`
хранит только латент и k_rope (`append_mla`, 49 152 байта на 6 слоёв при
ctx=64); формат чекпоинта v11 (старые v1–v10 читаются). Тесты:
`Model.DeepSeekMlaPresetAndKvCacheMatches`, `DeepSeekMlaBackwardIsFinite`,
`DeepSeekMlaValidationRejectsBadConfigs`, `Infer.CacheAllocatesOnlyNeededKvBuffers`;
Debug `ctest` — 34/34. Детали — `IDEAS.md` (§7),
`results/tessera_progress/deepseek/README.md`.

**DeepSeekMoE, V2/V3 и MTP (21.12.2026):** добавлены `MoEFeedForward`
(router top-k, routed SwiGLU-эксперты + shared, softmax/sigmoid, aux-loss
V2), поля конфига (`n_routed_experts`, `top_k_experts`, `n_shared_experts`,
`moe_ffn_hidden`, `moe_sigmoid_score`, `moe_aux_loss_coef`,
`moe_routed_scale`), пресеты `deepseek_v2` (MLA+MoE 8 routed top-2 + 2
shared, h=38, **1 530 592** параметра) и `deepseek_v3` (MLA+MoE 8 routed
top-2 + 1 shared, h=41, sigmoid/routed_scale=2.5, aux-loss-free bias,
MTP — **1 538 320** параметров). MTP (`mtp_depth=1`, `mtp_loss_weight=0.3`):
`RMSNorm(hidden_t) + RMSNorm(Emb(t+1)) → Linear(2d→d) → общая голова`,
aux-CE на `t+2` в `Model::loss`.

**Aux-loss-free bias V3 и Mistral dense (21.12.2026):** добавлено поле
`moe_balance_bias_gamma` (V3: 0.001), non-trainable буфер
`block.i.moe.balance_bias` на MoE-слой (выбор top-k по
`sigmoid + bias`, обновление после `optimizer.step()` через
`Model::update_moe_balance_bias()`); чекпоинт **v14** (v11 MLA, v12 MoE,
v13 MTP, v14 gamma). Добавлен пресет `mistral_dense` (Mistral 7B-style:
SwiGLU, RMSNorm, RoPE theta=10000, GQA 4/2, head_dim=64, ffn=296, untied
embeddings, без bias/QK-нормы) — **1 535 616 параметров**. Тесты:
`Model.DeepSeekMoePresetsWork` (с обновлением bias),
`Model.MistralDensePresetAndKvCacheMatches`,
`Train.MistralPresetTrainsAndCheckpoints`, `Train.ReadsOlderCheckpointFormat`
(v14); Model — 34/34, Train — 36/36. Упрощения/отклонения: плотный проход по всем
экспертам с нулевыми гейтами; MTP — один Linear без полного блока;
aux-loss-free bias — знаковый шаг ±gamma по среднему за батч, в resume-снимке
trainer не сохраняется. Детали —
`results/tessera_progress/deepseek/README.md`,
`results/tessera_progress/mistral/README.md`.

**Правило сравнения DeepSeek/Mistral (21.12.2026):** все модели DeepSeek и
Mistral сравниваются на **5 сидах** `1234–1238` (как `gemma`/`qwen`/
`tessera`: 11 пресетов × 5 = 55 прогонов в `reference_5seeds`). 2 сида —
только ранний скрининг (проверка обучаемости/стабильности), не финальная
аналитика. `19_deepseek_mla` после скрининга 1234–1235 добирается до
1236–1238; `20_deepseek_v2` и `21_deepseek_v3` — сразу 5 сидов;
`22_mistral_dense` — 5 сидов для Mistral 7B-style dense (1 535 616
параметров). Реальный Ministral 3B Q4 — отдельная проверка весов, не
5-сидовый бенчмарк. `mixtral_moe` (top-2 MoE) — опционально позже.

**Структурные эксперименты и новый чемпион (21.12.2026):** `32_geglu` —
ничья с SwiGLU (Δ −0.0047 на 2 сидах), `29_gqa4` — ничья (Δ −0.0002),
`28_8l` — хуже (+0.0204), `30_wide_shared` — хуже (+0.0167). Прошли:
`28_budget_4l_wide_hd64` (4 слоя, ffn=657, 1 536 132) — **3.39715 ± 0.00741**
на 5 сидах (Δ −0.0161 к `26`, 4/5 сидов), fullval **3.50542 ± 0.01000** —
новый чемпион по полной валидации (5/5 сидов лучше `26`); и
`31_budget_wide_hybrid` (GDN 3:1, 8 слоёв, 1 534 712) — **3.38994 ± 0.01063**
(Δ −0.0234 к `26`, 5/5 сидов, лучший по 8-батчевой оценке), fullval
**3.52436 ± 0.00602** (второй, лучше `26` на −0.0110, хуже 4L на +0.0189;
медленнее ~660 с против ~550 с).

**Результаты 5-сидовых DeepSeek/Mistral (21.12.2026, завершено):**
`19_deepseek_mla` — **3.71915 ± 0.01928** (ppl 41.24, acc 25.21%, BPB 2.2705,
608.7 с); `20_deepseek_v2` — **3.82123 ± 0.02217** (ppl 45.67, acc 23.37%,
BPB 2.3328, 671.1 с); `21_deepseek_v3` — **3.83068 ± 0.01713** (ppl 46.10,
acc 23.46%, BPB 2.3385, 680.5 с); `22_mistral_dense` — **3.60041 ± 0.01718**
(ppl 36.62, acc 26.80%, BPB 2.1980, 429.4 с). Всего 22 эксперимента, 110
прогонов; сводное сравнение — `results/tessera_progress/family_comparison.md`.
Вывод: `mistral_dense` — лучшая из новых (в пределах +0.012 ната от `gemma3`
3.58861 и +0.009 от `tessera_wide_hd64` 3.59115) и быстрее; `deepseek_mla`
хуже dense-лидеров на +0.119…+0.131 ната; DeepSeekMoE на tiny-бюджете хуже
чистой MLA (V2 +0.1021, V3 +0.1115), V3 с bias+MTP не лучше V2 (+0.0094 в
пределах разброса).

### Новые идеи механизмов (22.12.2026, до prior-art проверки)

После прохождения Tier 1–3 (34–44) все механизмы дали ≤ базы на TinyShakespeare
2000/seq64; ниже — свежие идеи, которые стоит проверить в первую очередь.
Полные карточки (суть, почему может сработать, код, тест, риски) — в
`IDEAS.md` §9. Перед любой реализацией — обязательный prior-art обзор и
минимальный synthetic/unit-тест.

**Быстрые кандидаты на текущем 2000-шаговом протоколе:**
1. `45_cpc_aux` — contrastive predictive coding (InfoNCE) между hidden_t и
   hidden_{t+k}/слоями; не меняет инференс и число параметров.
2. `46_kwta_ffn` — sparse dictionary FFN: overcomplete словарь + top-k
   k-WTA без router; прямой конкурент dense FFN при равном бюджете.
3. `47_signed_event_memory` — возбуждающие + тормозящие слоты event memory;
   сначала synthetic recall/needle, затем LM.
4. `48_predictive_error_residual` — «delta-слои»: передавать инновацию
   `h − P_l(h)` с дешёвым low-rank предиктором.

**Средний приоритет / длинный контекст:**
5. `49_ortho_frames` — обучаемые Householder/Cayley фреймы между слоями.
6. `50_multiscale_ema` — per-channel адаптивные multi-timescale EMA-часы
   (основной смысл — seq 256/512/1024, после chunked GDN/блочного attention).
7. `51_adaptive_latent_lookahead` — латентные шаги только для неуверенных
   токенов; сначала синтетика на алгоритмику.

**Позже / выше риск:**
8. `52_write_protect_scratchpad` — scratchpad с write-protect и
   read-before-write (модернизированный NTM/DNC).
9. `53_anti_experts` — отрицательные эксперты/анти-эксперты в FFN/MoE.

Оценка: `45` и `46` — самые дешёвые и вероятные для 2000 шагов; `47/48` —
следом; `50/51` — только после перехода к длинному контексту/синтетике.

**Итог 45–53 (22.12.2026):** все 9 механизмов реализованы, покрыты тестами
и скринированы на 2 сидах против `28_4l`; ни один не превзошёл базу, в 5
сидов/fullval не добирался. Δ val loss к `28_4l` (1234–1235): `47` +0.0015
(лучший, ничья/чуть хуже), `50` +0.0053 (на seq64), `53` +0.0054, `45` +0.0057,
`49` +0.0057, `48` +0.0076, `52` +0.0076, `51` +0.0099, `46` +0.1063.
Реализации/тесты/отчёты/чекпоинты сохранены в ветках `mech/45-cpc-aux` …
`mech/53-anti-experts`; `main` содержит baseline-код и сводную документацию.

**Ретроспектива 45–53 и новые принципы (22.12.2026):** разбор того, что
именно пробовали и почему не сработало, — `results/tessera_progress/postmortem_45_53.md`.
Новые кандидаты (обсуждение, ещё не реализованы) — карточки в `IDEAS.md` §10:
- Tier A (текущий 2000/seq64, без кражи FFN): `54_divisive_normalization`,
  `55_adaptive_attention_temperature`, `56_sleep_replay`,
  `57_homeostatic_synaptic_scaling`, `58_natural_gradient`;
- Tier B (длинный контекст/синтетика): `59_wavelet_lifting`,
  `60_morphogen_field`, `61_neuromodulation`;
- Tier C (смелые/высокий риск): `62_developmental_pruning`,
  `63_hamiltonian_residual`, `64_predictive_coding_equilibrium`.

**Итог серии 54–64 (22–23.12.2026):** все 11 механизмов реализованы, покрыты
тестами и скринированы на 1234–1235 против `28_4l`; устойчивого улучшения
нет, в 5 сидов/fullval ни один не расширялся. Δ val loss к `28_4l`:
`58` **−0.0085** (слабый позитив, высокая дисперсия), `63` **−0.0029**
(оба сида чуть лучше, в пределах шума), `54` +0.0018, `60` +0.0052, `57`
+0.0061, `64` +0.0070, `55` +0.0080, `59` +0.0082, `61` +0.0084, `56` +0.0085,
`62` +0.0136. Подробный разбор — `results/tessera_progress/postmortem_54_64.md`;
все ветки `mech/54-...` … `mech/64-...` сохранены, `main` содержит baseline-код
и сводную документацию.

### Протокол выполнения механизмов 45–53 (согласовано 22.12.2026)

- **Последовательно, по одному:** реализовать → протестировать → clean
  Debug/Release → smoke → скрининг → вывод → следующий механизм. Не
  реализовывать все девять сразу и не смешивать механизмы в одном прогоне.
- **Делегирование агентам:** каждая из задач 45–53 поручается отдельному
  субагенту (как при создании Gemma/Qwen): агент получает ТЗ и baseline-ветку,
  сам пишет код, unit/synthetic/Train-тесты, делает clean Debug/Release,
  smoke-тест, обучение/скрининг, проверяет аналитику и оформляет
  `results/tessera_progress/<эксперимент>/experiment.md`; в ответ возвращает
  полный отчёт (результаты, метрики, логи, файлы, вывод/negative result).
  Главный агент ставит задачу, проверяет отчёт и обновляет сводные
  `PLAN.md`/`README.md`/`summary.md`, не засоряя основное окно деталями.
  Агенты работают по одному (или в отдельных worktree) из-за общих файлов
  `config.*`, `model.*`, `kv_cache.*`, `checkpoint.cpp`, `tests`; параллельная
  запись в один и тот же файл запрещена.
- **Git:** сначала зафиксировать текущее проверенное состояние (`28_4l`,
  механизмы 34–44, документация) как baseline-коммит на `main`; каждый
  механизм — отдельная ветка от этого baseline (`mech/45-cpc-aux`,
  `mech/46-kwta-ffn`, …). Механизм не прошёл — ветка/negative result
  сохраняются, `main`/baseline не меняется; при пользе — merge/кандидат.
- **Изоляция и бюджет:** каждый механизм включается отдельно поверх
  неизменной базы `28_budget_4l_wide_hd64`; целевой бюджет ~1.536M
  параметров (компенсация через `ffn_hidden` или явный расчёт), по
  умолчанию механизмы выключены (`0`/`-1`) и не меняют baseline-пресеты.
- **До LM-прогона обязательно:**
  1. prior-art check по идее;
  2. unit/synthetic-тесты: forward, backward (конечные и ненулевые
     градиенты), причинность, `full forward == пошаговый KvCache` и
     `kv_bytes` (если есть состояние/кэш), детерминизм; для дискретных/
     синтетических механизмов — отдельный synthetic-тест (copy/recall/
     needle/сортировка/причинность);
  3. Train-тест: overfit батча, save/load чекпоинта с инкрементом версии
     формата, совпадение логитов; тесты `Model` и `Train` зелёные;
  4. clean Debug-сборка и тесты → clean Release AVX2-сборка → smoke-тест
     (2 шага).
- **Скрининг:** TinyShakespeare, `data/shakespeare-1024.bpe`, 2000 шагов,
  batch 16, seq 64, dropout 0, `eval_batches=8`, Release AVX2, 4 потока,
  `lr=7e-4`, `grad_clip=5.0`, `weight_decay=0.1`, сиды `1234–1235`.
  Сравнение с **неизменной** базой `28_budget_4l_wide_hd64` на тех же
  сидах (при необходимости вторая точка — `31_budget_wide_hybrid`).
- **Расширение:** 2-сидовый скрининг — только ранний отсев. Если механизм
  устойчиво лучше на обоих сидах / выше шума — добор до **5 сидов
  `1234–1238`** и **полной валидации** (`eval_batches=-1`); затем итоговое
  сравнение на 5 сидах с Gemma, Qwen, DeepSeek, Mistral и Tessera
  (замороженные `results/reference_5seeds/` не изменять). Если ничья/хуже —
  negative result фиксируется, в 5 сидов не добираем.
- **Документация:** на механизм — `results/tessera_progress/<эксперимент>/`
  (`experiment.md`, `experiment.json`, чекпоинты, метрики, логи); обновлять
  `PLAN.md`, `IDEAS.md`, `results/tessera_progress/README.md`,
  `summary.md`; все отрицательные результаты сохранять.
- **Порядок:** `45_cpc_aux` → `46_kwta_ffn` → `47_signed_event_memory` →
  `48_predictive_error_residual` → `49_ortho_frames` → `50_multiscale_ema`
  → `51_adaptive_latent_lookahead` → `52_write_protect_scratchpad` →
  `53_anti_experts`. Для `50/51` основной смысл раскрывается на длинном
  контексте (`seq 256/512/1024`) / синтетике; на 2000/seq64 они тоже
  проверяются, но длинный контекст — отдельный этап.

### Автономная очередь 23.12.2026 (согласовано: работать без переспросов)

Порядок исполнения (каждый — ветка от `main` → субагент: код/тесты/clean
Debug+Release/smoke → 2 сида против `28_4l` → отчёт → коммит ветки →
сводные доки → следующий):

0. **Аудит порчи по логам `28_4l`** — выполнен
   (`results/tessera_progress/audit_28_4l.md`): sink не критичен
   (энтропия 0.36–0.69, dead heads 0, sink mass 6–18%), переобучение
   реально (overfit gap 0.32–0.49, best step 1800–2000), хвост доминирует
   в loss (37% токенов × 4.42 ната), wd=0.1 применяется к tied-эмбеддингу
   (`optimizer.cpp:25` — rank ≥ 2), глобальный слой последний.
1. `65_kfac_natural_gradient` — Gauss–Newton/K-FAC, точные факторы 128×128 /
   657×657, апгрейд `58` — **выполнен: хуже (+0.0777), не прошёл**
   (3.46914 ± 0.01530; ветка `mech/65-kfac-natural-gradient`, `badc30f`).
2. `67_polyak_ema_selfdistill` — EMA-веса θ̄ (Поляк–Рупперт) + само-дистилляция —
   **выполнен: позитив 5/5** (val 3.38764 ± 0.00892, Δ −0.00950; fullval 3.49628,
   Δ −0.00914; ветка `mech/67-polyak-ema-selfdistill`, `0fc7efe`; компонент
   чемпиона `87`).
3. `74_unified_associative_memory` — один блок = одна Хопфилд-память —
   **выполнен: хуже (+0.254), не прошёл**.
4. `76_iterated_single_block` — weight tying (2×2 блока, ffn ~1400) —
   **выполнен: хуже (+0.052), не прошёл**.
5. `69_multi_token_prediction` — головы на t+2/t+3 — **выполнен: хуже
   (+0.036), не прошёл**.
6. `68_loss_importance_sampling` — важностная выборка по потерям — **выполнен:
   хуже (+0.036), не прошёл**.
7. `70_spectral_ppmi_init` — спектральная инициализация tied-эмбеддинга —
   **выполнен: позитив 5/5** (val 3.38015 ± 0.00583, Δ −0.01699; fullval 3.49207,
   Δ −0.01335; ветка `mech/70-spectral-ppmi-init`, `45112c1`; компонент чемпиона
   `87`).
8. `71_hierarchical_softmax_spectral` — иерархический softmax на PPMI-дереве —
   **выполнен: сильно хуже (+1.895), не прошёл**.
9. `66_gauge_fixing` — калибровочная нормировка строк SwiGLU — **выполнен:
   хуже (+0.017), не прошёл**.
10. `75_attention_repulsion` — отталкивание в attention (низкий приоритет —
    аудит не показал sink-коллапса) — **выполнен: ничья/чуть хуже (+0.0025),
    не прошёл**.
11. `79_riemannian_head` — контекстная метрика головы — **выполнен: хуже
    (+0.054), не прошёл**.
12. `73_attention_window_realloc` — окно/порядок слоёв (0 параметров) —
    **выполнен: хуже (+0.026), не прошёл**.
13. `72_lowrank_tied_head_to_ffn` — усечение ранга головы → FFN — **выполнен:
    хуже (+0.077), не прошёл**.
14. `83_sketch_second_order_attention` — степень-2 скетч-ветка (ось 1) —
    **выполнен: хуже (+0.0118), не прошёл**.
15. `84_embedding_no_wd` — исключить tied-эмбеддинг из weight decay —
    **выполнен: нейтрально (Δ −0.0005 в шуме), не прошёл** (3.39089 ± 0.01530;
    1234 +0.0064, 1235 −0.0075; `LLM_NO_WD_EMB=1`, v22).
16. `85_layer_order_2l2g` — 2 локальных + 2 глобальных слоя (0 параметров;
    «глобальный слой первым» уже проверен в `73` — Δ +0.0256, хуже) —
    **выполнен: хуже (+0.0222), не прошёл** (3.41364 ± 0.02663; пресет
    `tessera_4l_wide_hd64_2l2g`, `layer_sliding={1,1,0,0}`; distance слоя 2
    стал ~10.9–13.6).
17. `86_small_dropout` — лёгкий dropout (лечение переобучения) — **выполнен:
    хуже (+0.0254), не прошёл** (3.41686 ± 0.00911, `dropout=0.05`; overfit gap
    0.292 против 0.404 — переобучение меньше, но train медленнее, val хуже;
    код не менялся, v22).

Парковка: `78` (kNN-LM) — после согласования протокола; `80` (log-domain) —
curiosity; `81`/`82` (MPS, CTW-гибрид) — отложены по итогам замеров
(CTW-замер: статистика 4.374 против 3.391).

Правила те же (45–64): изоляция, бюджет ~1.536M, выключено по умолчанию,
2 сида 1234–1235; 5 сидов/fullval — только при устойчивом улучшении
(решение главного агента по отчёту).

**Итог серии 65–86:** два устойчивых позитива (5 сидов + fullval):
`70_spectral_ppmi_init` (3.38015 ± 0.00583, Δ −0.01699; fullval 3.49207,
Δ −0.01335) и `67_polyak_ema_selfdistill` (3.38764 ± 0.00892, Δ −0.00950;
fullval 3.49628, Δ −0.00914). **Комбинация `87_combined_70_67` (70+67,
5 сидов): val 3.36816 ± 0.00619, Δ −0.02899 (5/5, t=−6.14); fullval
3.47965 ± 0.01241, Δ −0.02577 (5/5, t=−3.39) — новый чемпион, сверх-аддитивно**
(ожидание 3.37065 / 3.48293). Подробное описание изменений, per-seed таблицы,
способ включения/воспроизведения — `results/tessera_progress/champion_70_67.md`;
отчёт по комбинации — `results/tessera_progress/87_combined_70_67/experiment.md`.

**Перенос на реальные архитектуры (отдельные ветки):** `qwen35` — ветка
`mech/88-qwen35-ema-ppmi`: PPMI-init (70) переносится — 5 сидов
**3.76110 ± 0.02840** против matched control 3.79288 ± 0.02186 (Δ **−0.03178**,
5/5, t≈−5.0); fullval 3.85658 против 3.88230 (Δ **−0.02572**, 5/5, t=−7.97).
EMA (67) на qwen35 вредит (+0.00875), both хуже PPMI. NB: reference_5seeds/qwen35
обучен с другим lr/clip (0.0003/1) — сравнение с matched control. Отчёт —
`results/tessera_progress/88_qwen35/experiment.md`.

**`gemma3`** — ветка `mech/89-gemma3-ema-ppmi`, matched control (reference
обучен с lr=0.0003/clip=1; control 5 сидов 3.40398 ± 0.01507):
- EMA: 3.39762 ± 0.01409 (Δ −0.00636, 5/5); fullval 3.51297 против 3.52042 (Δ −0.00745, 5/5);
- PPMI-init (`emb_init_ppmi.bin` 1024×128): 3.37601 ± 0.01083 (Δ −0.02797, 4/5); fullval 3.49264 (Δ −0.02778, 5/5);
- **both (70+67)**: **3.36602 ± 0.01193** (Δ **−0.03796**, 5/5, t=−3.39);
  fullval **3.48318 ± 0.01495** (Δ **−0.03724**, 5/5, t=−4.39); BPB 2.0549/2.1343.
Оба механизма переносятся на gemma3; лучший — both. Отчёт —
`results/tessera_progress/89_gemma3/experiment.md`.

**`gemma4`** — ветка `mech/90-gemma4-ema-ppmi`, matched control (reference
обучен с lr=0.0003/clip=1; control 5 сидов 3.55903 ± 0.01585):
- EMA: 2 сида хуже control (+0.0053, 0/2) → не добран; `val_gain` отрицателен;
- PPMI-init (`emb_init_ppmi_r64.bin`): 3.52722 ± 0.01726 (Δ **−0.03181**, 5/5,
  t=−3.90); fullval 3.62673 ± 0.00738 против 3.65838 ± 0.01553 (Δ **−0.03165**,
  5/5, t=−5.90);
- both (70+67): 3.52800 ± 0.01571 (Δ −0.03103, 5/5); fullval 3.62525 ± 0.00648
  (Δ −0.03314, 5/5) — вклад EMA поверх PPMI в пределах шума.
PPMI-init переносится на gemma4; EMA — нет. Отчёт —
`results/tessera_progress/90_gemma4/experiment.md`.

**Итог переноса:** `70` (PPMI/SVD-init) переносится на все три архитектуры
(5/5, val и fullval); `67` (EMA θ̄) — только на gemma3 (слабо); на qwen35 и
gemma4 EMA вредит/нейтральна. См. §10 `champion_70_67.md`.

**Честный gemma4 (`91_gemma4_wide`):** бюджетно-выровненный пресет
`gemma4_wide` (1 536 130 параметров; d_model=112, per-layer ffn 160/320,
head_dim 16/24, PLE, shared KV, v_norm, layer_output_scale, partial RoPE,
softcap 30) — ветка `mech/91-gemma4-wide` (`3f14682`). Reference-протокол
(lr=0.0003, clip=1, warmup=101), 5 сидов 1234–1238:
- val **3.71165 ± 0.02022** против `gemma4` 4.03292 ± 0.02311 (Δ **−0.32127**,
  5/5, t=−20.21) и `gemma3` 3.58861 ± 0.00980 (Δ **+0.12304**, 0/5, t=+16.27);
- fullval **3.79635 ± 0.01796** против `gemma4` 4.08327 ± 0.02165 (Δ −0.28692)
  и `gemma3` 3.68160 ± 0.01387 (Δ +0.11475);
вывод: бюджет объясняет ~71–72% разрыва, но при равных параметрах `gemma4` всё
ещё статистически значимо хуже `gemma3`. Отчёт —
`results/tessera_progress/91_gemma4_wide/experiment.md`.

**`92_gemma4_moe`** (ветка от 91-й, `512a458`): MoE на gemma4 — `MoEFeedForward`
переведён на GeGLU (эксперты наследуют `config.ffn`), `validate()` разрешает MoE
с gemma4-фичами (PLE, shared KV, v_norm, layer_output_scale, rope_freqs,
sandwich norm, scale_embeddings, per-layer head_dim, softcap). Пресет
`gemma4_moe` = `gemma4_wide` + DeepSeek-V3-стиль MoE: 8 routed top-2 + 1 shared,
`moe_ffn_hidden=21` (per-layer ffn → единая; −1040 от бюджета), sigmoid-скоринг,
`moe_routed_scale=2.5`, balance bias 0.001; `params=1 535 090`. Reference-протокол,
2 сида: val **3.72472 ± 0.02428** (1234 3.74189 / 1235 3.70755) против
`gemma4_wide` (dense) 3.71165 ± 0.02022 (2-сид 3.71576) — **хуже на обоих сидах**
(+0.00808/+0.00984); throughput ниже. MoE на gemma4 при равном бюджете не
окупается; 5 сидов/fullval не запускались. Отчёт —
`results/tessera_progress/92_gemma4_moe/experiment.md`.

**`93_gemma4_moe_transfer`** (ветка `mech/93-gemma4-moe-transfer` = 92 + cherry-pick 67 и 70):
PPMI-init r112 (`emb_init_ppmi_r112.bin`, 1024×112, энергия top-112 = 0.6294) —
2 сида 3.64443 ± 0.00496 против control 3.72472 (Δ −0.08029, 2/2); 5 сидов
**3.65295 ± 0.01121** против control 3.72818 ± 0.01598 (Δ **−0.07523**, 5/5,
t=−15.36); fullval **3.73676 ± 0.01135** против 3.81662 ± 0.01811
(Δ **−0.07987**, 5/5, t=−9.10) — лучше dense `gemma4_wide` (3.79635). EMA (67) на
gemma4_moe вредит (+0.00530, 0/2); both хуже PPMI (5/5). Отчёт —
`results/tessera_progress/93_gemma4_moe_transfer/experiment.md`.

### Открытые гипотезы на проверку (24.12.2026)

Статус: серии 45–93 закрыты (включая перенос 70/67 на qwen35/gemma3/gemma4/
gemma4_moe, честный gemma4 `91`, MoE `92`). Ниже — что осталось не проверенным;
время — оценка последовательной работы (субагенты: код/тесты/сборки/скрининг/
отчёт).

#### A. Прямое продолжение того, что даёт сигнал (дёшево, 2–5 сидов) — ~12–18 ч

1. **PPMI-init (70): тюнинг и границы применимости** (~5–8 ч):
   - sweep W, shift, p, ранга (64/96/112/128), масштаба RMS (~2–3 ч) — **A1.1
     выполнен 24.12.2026** (ветка `mech/94-a1-ppmi-sweep`): W=4/16, p=0.25, k=2,
     RMS=0.04/0.01, zero-fill, rank96 (2 сида; добор 5 сидов для rms2/zfill):
     **RMS=0.04 — лучший**: val 3.35419 ± 0.00456 (Δ к 70 −0.02597, 5/5; Δ к 28_4l
     −0.04296), fullval 3.47758 ± 0.00410 (Δ70 −0.01449, 4/5; Δ28 −0.02784);
     RMS=0.01 хуже (+0.041); W/p/k/rank — шум/хуже; zfill — слабый вторичный плюс
     (fullval −0.00559, 5/5; val −0.00185 н.з.). Отчёт —
     `results/tessera_progress/94_a1_ppmi_sweep/experiment.md`.
     **A1.2a (контроль масштаба + RMS sweep, ветка `mech/95-a1-ppmi-control`)
     выполнен 24.12.2026:** random-embedding RMS=0.04 — 3.39384 ± 0.01844 (Δ28 +0.00243,
     одна шкала без PPMI выигрыша не даёт); random RMS=0.02 — 3.40955; `init_std=0.04`
     на всю модель — 3.41806 (+0.02665, вредно); RMS sweep PPMI (2 сида): 0.03 — 3.36033,
     0.05 — 3.35784, 0.06 — 3.35598 (плато 0.04–0.06). **Вывод: масштаб важен для PPMI
     (0.02→0.04 −0.02488), но не причина — PPMI@0.04 лучше random@0.04 на −0.03855;
     лучший подтверждённый (5 сидов/fullval) — RMS=0.04 (rms2).** Отчёт —
     `results/tessera_progress/95_a1_ppmi_control/experiment.md`.
     **A1.2b (untied + blend + 4000 шагов, ветка `mech/96-a1-ppmi-limits`, коммит
     `abc4fb3`) выполнен 24.12.2026:** пресет `tessera_4l_wide_hd64_untied`
     (ffn_hidden=571, params 1 535 108); PPMI применяется и к `lm_head`; blend
     `LLM_EMB_INIT_BLEND=α` (W = α·file + (1−α)·seed_scaled).
     (а) untied base — 3.41143 ± 0.01648; untied+PPMI(rms2) — **3.34742 ± 0.00915**
     (Δ к untied base −0.06919, оба сида; лучше tied rms2 на −0.00787);
     (б) blend: α=0.75 — 3.36401, α=0.5 — 3.37965 (монотонно хуже α=1: жёсткий init нужен);
     (в) 4000 шагов: base 3.40137 ± 0.00632, rms2 **3.42089 ± 0.00019** (+0.01952 к base,
     оба сида хуже; на 2000 было −0.03613) — выигрыш PPMI-init обращается к 2400–2800
     шагам: ускорение ранней сходимости, а не постоянное улучшение; ECE 0.0864 vs 0.0741.
     Отчёт — `results/tessera_progress/96_a1_ppmi_limits/experiment.md`.
     Итог A1: **rms2 (PPMI W=8,k=1,p=0.5,R=128,RMS=0.04) — лучшая инициализация для
     2000-шагового протокола; работает и на untied; для длинного обучения (>2400 шагов)
     не рекомендуется.**;
   - 217 train-невиданных токенов (сейчас ~нулевые строки): заполнение средним/соседями (~0.5–1 ч);
   - untied-эмбеддинги (реальные Gemma): инициализировать ли `lm_head` той же матрицей — новый пресет + 2 сида (~1–1.5 ч);
   - мягкий вариант — регуляризатор к PPMI-спектру вместо жёсткого init (~1–1.5 ч);
   - устойчивость за пределами 2000 шагов / 7 эпох (4000–8000 шагов, 2–3 сида) (~1.5–2 ч).
2. **Слабые позитивы 58 и 63 — 5 сидов/fullval** (~2.5–3.5 ч) — **A2 выполнен
   24.12.2026** (ветка `mech/97-a2-stacks`, коммиты `43b3f0e`, `c9388bf`, `a4732ba`,
   `5469411`; отчёт `results/tessera_progress/97_a2_stacks/experiment.md`):
   - **58_natural_gradient** подтвердился на 5 сидах: val **3.37929 ± 0.01581**
     (Δ к 28_4l −0.01786, paired t=−2.97, 4/5), fullval **3.48567 ± 0.00733**
     (Δ −0.01975, t=−2.86, 5/5); разброс вдвое выше, до rms2 (+0.0251) не дотягивает;
   - **63_hamiltonian_residual** НЕ подтвердился: val 3.39916 ± 0.01596 (+0.00201,
     t=+0.41), fullval 3.50802 ± 0.01324 (+0.00260); 2/5 хуже — закрыть;
   - **стеки с rms2 (2 сида):** `70+58` — 3.36197 ± 0.00680 (хуже rms2 на обоих
     сидах, +0.00668, t=+2.91; аддитивности нет); `70+63` — 3.35289 ± 0.02628
     (Δ −0.00240, t=−0.15, смешанный сигнал: 1234 хуже, 1235 лучше; добор не
     делался). В чемпиона ни 58, ни 63, ни стеки не ставить; чемпион — rms2.
3. **Тактический sweep чемпиона** (~2–3 ч) — **A3 выполнен 24–25.12.2026** (ветка
   `mech/98-a3-champion-sweep`, коммит `7ff0c7b`; отчёт
   `results/tessera_progress/98_a3_champion_sweep/experiment.md`):
   - lr sweep rms2 (2 сида): 5e-4 — 3.38713 (хуже), 6e-4 — 3.37186 (хуже), 7e-4 —
     3.35529, 8e-4 — 3.34684 (смешанный, 1234 хуже), **1e-3 — 3.34521 (лучше на обоих)**;
     добор 5 сидов: val **3.34213 ± 0.00394** (Δ к rms2 −0.01206), fullval
     **3.46690 ± 0.00620** (Δ −0.01068);
   - **EMA + rms2 (новый чемпион)**: 5 сидов val **3.33540 ± 0.00579** (Δ к rms2
     −0.01879, к 87 −0.03276, к 28_4l −0.06175), fullval **3.46217 ± 0.00295**
     (Δ к rms2 −0.01541, к 87 −0.01748);
   - **3-слойный** `tessera_3l_wide_hd64` (ffn=961, params 1 535 107): base 3.41725
     (хуже 4l base +0.02584), +rms2 3.35850 (хуже 4l rms2 +0.00321) — 3 слоя не
     выигрывают; override `n_layers=3` невозможен без именованного пресета;
   - **не проверено:** комбинация EMA + rms2 + lr=1e-3 (логичный следующий шаг);
     wd/clip sweep не делался.
   - Итог: новый чемпион — **rms2 + EMA (67), lr=7e-4** (полный рецепт ниже);
4. **PPMI-init на других MoE/гибридных пресетах** (~2–3 ч) — **A4 выполнен
   25.12.2026** (ветка `mech/99-a4-ppmi-moe` от `96`; отчёт
   `results/tessera_progress/99_a4_ppmi_moe/experiment.md`):
   - `mixtral_moe` в `config.cpp` отсутствует; `31_hybrid` = `tessera_wide_hybrid`;
   - PPMI RMS=0.04, W=8,k=1,p=0.5, rank=min(128,d): файлы
     `emb_init_ppmi_r64_rms04.bin` и `emb_init_ppmi_r128_rms04.bin` (d=128
     совпал с `94/emb_init_rms2.bin` бит-в-бит); все 4 пресета tied;
   - 2 сида: `deepseek_v2` Δ −0.03041; `deepseek_v3` Δ −0.06986;
     `tessera_hybrid` Δ −0.05993; `tessera_wide_hybrid` Δ −0.00357 (ниже порога);
   - добор 5 сидов + fullval (ctrl и ppmi, 1234–1238), 5/5 лучше:
     * `deepseek_v2`: val Δ −0.03114 (t=−4.62), fullval Δ −0.03454 (t=−4.24, 5/5);
     * `deepseek_v3`: val Δ −0.04997 (t=−3.76), fullval Δ −0.05502 (t=−4.93, 5/5);
     * `tessera_hybrid`: val Δ −0.07296 (t=−7.94), fullval Δ −0.06049 (t=−6.56, 5/5);
   - `tessera_wide_hybrid`: оставлены 2 сида (Δ −0.00357, t=−1.88), fullval не делался;
   - **вывод:** PPMI-init уверенно переносится на MLA+MoE (`deepseek_v2/v3`) и
     GDN-гибрид (`tessera_hybrid`); на широком гибриде эффект в шуме.
   - **Группа A завершена** (A1–A4). Итоговый чемпион — rms2 + EMA, lr=7e-4.
5. **Qwen4: базовая архитектура** (25.12.2026, после A4): спецификация и дизайн
   собраны — `results/tessera_progress/qwen4_spec/design.md` (+ `sources.md`,
   `qwen4_config.json`, локальные копии HF `modeling_qwen4_moe.py` и llama.cpp
   `qwen4exp`). Реализация — в ветке `arch/qwen4` от `main` (чистая архитектура,
   без env-флагов; новые поля по умолчанию выключены), **мерж в `main` — `911266c`**:
   - **этап 1 (ядро, `9a1b3ca`)**: `linear_output_gate` (sigmoid для Qwen4),
     `moe_shared_sigmoid_gate`, `moe_norm_topk_prob`, `shared_expert_hidden`,
     `moe_aux_loss_global`; GDN sigmoid-гейт + grouped v-heads 2:1; full attention
     `[q, gate]` per-head; `kGemmaRmsNorm` (1+w); untied; `kVersion=24` (чтение v22
     сохранено); golden-эталон numpy + `tests/test_qwen4.cpp`;
   - **этап 2 (HC / Gated Residual, `8af098a`)**: `hc_count`/`hc_lowrank`, 3D-residual
     trunk `[B,S,hc·d]`, grouped RMSNorm `(1+w)`, low-rank mixer, inject
     `2·sigmoid(W_inj·hn/hc)`, финальный mixer **без финальной RMSNorm**; при
     `hc_count≤1` — старый путь;
   - **этап 3 (PLE / n-gram, `a1cc4f5`)**: SplitMix64 (`_SPLITMIX_GAMMA=0x9E3779B97F4A7C15`,
     M1/M2, `_PRIME_1=10007`), простые размеры голов, офсеты/padding, n-граммные id
     (биграммы+триграммы, 16 голов), сброс контекста по EOS (`Bpe::kEos=257`;
     `-1` отключает), PLE-слой (key/value proj, grouped norm `(1+w)`, gate
     `sign·√|·|`, sigmoid·value, dilated depthwise conv `dilation=ngram_size`+SiLU),
     PLE/conv-кэш в KV; golden-эталон numpy;
   - **этап 4 (чистый пресет `qwen4`, `911266c`)**: `d_model=128`, 4 слоя
     (3 GDN + 1 full), `n_heads=4`, `n_kv_heads=2`, `head_dim=32`, partial RoPE 8,
     `rope_theta=1e7`, `kGemmaRmsNorm`, untied, GDN 4 k-головы/8 v-голов×16,
     MoE 4 эксперта top-2 + shared h=32 (`moe_norm_topk_prob`, shared sigmoid gate,
     aux 0.001), HC `4/16`, PLE слой `{2}` (16 голов, `base=3804`, padded 62 464,
     EOS 257); **`parameter_count() = 1 535 648`** (−484 от цели 1 536 132:
     embed+lm_head 262 144, GDN 205 920, full 65 600, MoE 248 320, HC 168 448,
     PLE 585 216); Clean Debug/Release: Qwen4 22/0, Model 44/0, Train 44/0;
     smoke 2 шага `qwen4` — exit=0, params 1 535 648; отчёты `qwen4_impl/phase1–4*.md`;
   - **этап 5 (выполнен 25.12.2026)**: 5 сидов `reference_5seeds` (1234–1238,
     lr=3e-4, clip=1, warmup=101, wd=0.1, eval_batches=8, 2000 шагов;
     протокол подтверждён по metrics) → **val 3.61841 ± 0.01120** (per-seed:
     3.63291 / 3.60615 / 3.61310 / 3.62730 / 3.61257), ppl 37.28 ± 0.42,
     acc 28.31 %, top-5 47.41 %, MRR 0.3790, BPB 2.2090 ± 0.0068, ECE 0.0224,
     ctx gain 0.1571, sec 956.96 ± 18.82, tok/s 2140.8 ± 41.7; params 1 535 648,
     KV 512 Б/токен, linear state 33 792; **2-е место среди 12 референсных
     пресетов** (после gemma3 3.5886; лучше qwen35 4.2980, qwen3 4.3201,
     qwen2 4.3710, gemma2 3.7304, gemma4 4.0329, tessera_hybrid 4.2927);
     в `family_comparison.md` — 7-е место из 20; самый медленный в референсе
     (~957 с/сид, в 1.83× медленнее gemma3 и в 2.43× медленнее qwen35);
     обновлены `results/reference_5seeds` (`summary*`, `README.md`, 60 прогонов /
     12 моделей, `make_summary.ps1`) и `family_comparison.md`; отчёт —
     `results/tessera_progress/qwen4_ref/report.md`.
   **Qwen4-базовая архитектура готова и проверена на референсном протоколе.**
   Фаза 2 (HF/GGUF импорт `qwen4_moe_text`/`qwen4exp`) — отложена, не блокирует.
   Отложено: QSA indexer (при seq≤2048 ≡ плотному attention), MTP, vision,
   HF/GGUF `qwen4_moe_text`/`qwen4exp` импорт (фаза 2, на синтетических tiny
   чекпоинтах; реальную 35B на нашей машине не запускаем). Checkpoint version
   на main: 24 (23 занята веткой 63).

#### B. Парковка — без проверки (нужно согласование) — ~8–14 ч

5. `78_knn_lm_retrieval` / `82` CTW-гибрид — статистическая память по корпусу; датастор на
   инференсе (меняет протокол); ожидаемый выигрыш мал ~0.03–0.10 ната; ~3–5 ч.
6. `81_memory_particle_system` — единый примитив (attract + repel + conserve + концепт-словарь);
   не тестировался; ~5–8 ч (механизм + тесты + скрининг).
7. `80_log_domain_mixing` — мультипликативное микширование в log-пространстве (curiosity); ~0.5–1 ч.

#### C. Другой протокол / инфраструктура — ~8–14 ч

8. seq 256/512/1024: `59_wavelet_lifting`, `60_morphogen_field`, `50_multiscale_ema`,
   `51_adaptive_latent_lookahead`, `77_pure_ssm`, `31_wide_hybrid` — все проверены только
   seq64-пилотом; нужен новый протокол (~6–10 ч) — **C8 выполнен 26.12.2026** (ветки
   механизмов, отчёт `results/tessera_progress/105_c8_long_context/experiment.md`):
   - **протокол**: seq задаётся `max_seq_len` override (работает для всех 6);
     равный токенный бюджет 2.048M (seq256 — 500 шагов, seq512 — 250, seq1024 — 125),
     lr=7e-4, clip=5, wd=0.1, batch 16, dropout 0, warmup=steps/20+1, eval_batches
     клампится: seq256 — 8, seq512 — 5, seq1024 — 2; сиды 1234/1235, 2 потока × 2;
     скорость/память: seq256 0.99 с/шаг 639 МБ; seq512 2.15 с/шаг 1373 МБ;
     seq1024 7.28 с/шаг 3446 МБ (2 сида параллельно не влезают в 7.4 ГБ);
   - **seq256 (2 сида; control `tessera_4l_wide_hd64` = 3.75779 ± 0.01773):**
     * **`77_pure_ssm`** (`tessera_4l_pure_gdn`, 4 слоя GDN) — **3.64173 ± 0.00336**
       (Δ **−0.11606**, оба сида; BPB 2.2028);
     * **`31_wide_hybrid`** (`tessera_wide_hybrid`, 8 слоёв GDN 3:1) — **3.64009 ± 0.00003**
       (Δ **−0.11770**, оба сида; BPB 2.2018) — паритет с 77;
     * **`60_morphogen_field`** — 3.72370 ± 0.00919 (Δ −0.03409, оба сида, BPB 2.2524);
     * `59_wavelet_lifting` — 3.74945 (−0.00834, оба сида, ниже порога); `50_multiscale_ema`
       — 3.75659 (−0.00120, шум); `51_adaptive_latent_lookahead` — 3.77571 (+0.01792, хуже);
   - **seq512 (2 сида; control = 4.30080 ± 0.03827):** **`77_s512` = 4.01389 ± 0.00210**
     (Δ **−0.28691**, BPB 2.4422), **`31_s512` = 4.01810 ± 0.00377** (Δ **−0.28270**,
     BPB 2.4448) — отрыв вырос; `60_s512` прерван на 50/250 шагов (~40 с/шаг из-за
     per-token цикла в autograd — практический блокер); `50/51/59` на 512 не гнались;
     **seq1024 (125 шагов, 2 сида, последовательно по 1 процессу из-за RAM) выполнен
     26.12.2026:** control **4.75168 ± 0.00513** (acc 15.59 %, BPB 2.8740, 1134 с/сид,
     3446 МБ); **`77_pure_gdn` = 4.41184 ± 0.01406** (Δ **−0.33984**, оба сида; BPB
     2.6684; 580 с/сид, 1833 МБ), **`31_wide_hybrid` = 4.44573 ± 0.01696** (Δ **−0.30595**,
     BPB 2.6889; 1046 с/сид, 3392 МБ); на 1024 `77` впервые заметно лучше `31` (−0.0339,
     оба сида) и ~1.8× быстрее/легче; тренд Δ 77: −0.116 (256) → −0.287 (512) →
     −0.340 (1024) — рост с затуханием (3.1 % → 6.7 % → 7.2 % от ctrl);
   - **вывод:** на длинном контексте выигрывают именно GDN-архитектуры (`77_pure_gdn`,
     `31_wide_hybrid`): на seq64 они были tie/worse, на seq256 −0.116/−0.118, на seq512
     −0.287/−0.283, на seq1024 −0.340/−0.306 к matched-budget dense control; выигрыш
     равномерен по позициям; dense-механизмы (50/51/59/60) — tie/worse/малый плюс;
     **рекомендация: для seq≥1024 — `77_pure_gdn` (O(1) состояние, быстрее и легче),
     `31_wide_hybrid` — паритет на 256/512.**
9. matched MoE-контроль для `53_anti_experts` (~20–30 мин) — **C9 выполнен 26.12.2026** (ветка `mech/115-c9-moe-control` от 53; отчёт `results/tessera_progress/115_c9_moe_control/experiment.md`): matched MoE-контроль без anti — `tessera_4l_wide_hd64_anti:n_routed_experts=3,top_k_experts=2,n_shared_experts=1,n_anti_experts=0,anti_top_k_experts=0,moe_anti_scale=1.0` (params 1 536 132, 4 эксперта ×164, router 384) — 2 сида **3.39753 ± 0.00477** (+0.00612 к 28_4l); 53 anti = 3.39678 ± 0.00383 (+0.00537); чистый anti-эффект **−0.00075** (в шуме); опц. top3-контроль 3.39818 (+0.00677). **Вывод: anti-эксперты нейтральны; вся деградация 53 — от замены dense FFN→MoE; атрибуцию «anti хуже» снять; 53 закрыт.**
10. `40_quantized_embeddings` — интеграция в GGUF/чекпоинт/инференс (~2–4 ч) — **C10 выполнен 27.12.2026** (ветка `mech/116-c10-quant-emb` от `main`, коммит `5cf009d`; отчёт `results/tessera_progress/116_c10_quant_emb/experiment.md`): `ModelConfig::embedding_quant` (0=none, 1=int8, 2=int4; override `embedding_quant=none|int8|int4|...`), инференс-lookup с деквантом строки и построчными tied-логитами (без материализации fp32-таблицы), обучение остаётся fp32 (`Fp32TrainingEmbeddingGuard`); **чекпоинт `kVersion 24→25`** (v24 читается, `embedding_quant` = 0; квантованная запись `token_embedding` с scales+packed); **GGUF**: экспорт `token_embd.weight` как `Q8_0`/`Q4_0` + metadata `llm.embedding_quant`, импорт деквантует/пересобирает снимок; `GgufGemmaRunner` грузит. Размеры 1024×128: fp32 524 288 → int8 135 168 (×3.88) → int4 69 632 Б (×7.53); smoke nano-чекпоинт 3.48→3.09/3.03 МБ; ошибка логитов int8 max_abs 0.0089 (mean 0.00175), int4 max_abs 0.162 (mean 0.033); int8 vs деквант fp32 — 0; Clean Debug/Release: Model 45/45, Train 45/45, GgufExport 6/6, GgufImport 10/10, GgufRunner 4/4. Ограничения: обучение только fp32; в RAM Model держит и fp32-мастер, и квантованный снимок (экономия в чекпоинте/GGUF и `embedding_storage_bytes()`); GGUF Q4_0 требует `d_model % 32 == 0`; `per_layer_token_embd`/`output.weight` не затронуты. **Вывод: интеграция quantized embeddings завершена (inference/чекпоинт/GGUF); активный план C+D закрыт.**

#### D. Переосмысление отрицательных результатов — ~13–20 ч

11. MoE на gemma4: другие конфигурации (больше активной ёмкости, V2-softmax/aux, top-1,
    per-layer MoE-ширина) (~2–3 ч) — **D11 выполнен 26.12.2026** (ветка
    `mech/102-d11-gemma4-moe` от 93; отчёт
    `results/tessera_progress/102_d11_gemma4_moe/experiment.md`):
    - `gemma4_moe` унаследовал `attn_scale_scalar=1.0` от `gemma4_wide`; **фикс масштаба
      переносится на MoE**: `102_moe_scale24` (5 сидов) **3.68307 ± 0.01326**
      (Δ к control −0.04511, 5/5, t=−24.62; fullval −0.05305);
    - **`102_moe_combo_scale24_cap`** (`attn_scale_scalar=24,top_k=4`, 5 сидов) —
      лучший MoE: **3.66939 ± 0.01414** (Δ control −0.05879, 5/5, t=−17.25; Δ dense
      `gemma4_wide` −0.04226; fullval 3.75346 ± 0.01268, Δ −0.06317), но всё равно
      хуже dense `gemma4_wide+scale24` (3.65246, +0.01693, 0/5) и `gemma4_moe+PPMI`
      (3.65295, +0.01645), и далёк от `gemma3` (3.58861);
    - `top-1` (5 экспертов, ширина 32) +0.00514 (хуже); `top-4` (cap) −0.01063
      (2 сида, чуть лучше); V2-softmax/aux роутер −0.00145 (шум); per-layer MoE-ширина
      не поддерживается конфигом;
    - вывод: для бюджета ~1.536M предпочтительнее dense `gemma4_wide+scale24` или
      `gemma4_moe+PPMI`; если нужен «чистый» MoE — `scale24+top4`; следующий кандидат —
      `combo+PPMI`.
    - **106_quick_tails (быстрые хвосты, 26.12.2026, ветка `mech/106-quick-tails` от 102;
      отчёт `results/tessera_progress/106_quick_tails/experiment.md`):**
      * `gemma4:attn_scale_scalar=24` (5 сидов) **3.99400 ± 0.00499** (Δ ref −0.03892, 5/5;
        Δ scale32 −0.00977, 5/5; fullval **4.04338 ± 0.01049**, Δ scale32 −0.00719, 4/5);
        `scale16` 3.99547 ± 0.00513; **победитель — scale24**;
      * fullval `gemma4_wide+scale24` = **3.74064 ± 0.01889** (Δ wide fullval 3.79635
        −0.05571, 5/5);
      * **`gemma4_moe:scale24,top_k=4 + PPMI rms0.04`** (5 сидов) **3.54304 ± 0.01103**
        (Δ control 3.72818 −0.18514; Δ PPMI 3.65295 −0.10991; Δ combo 3.66939 −0.12635;
        Δ dense wide+scale24 3.65246 −0.10942; fullval **3.63511 ± 0.01116**, Δ PPMI
        3.73676 −0.10164, 5/5) — **новый лучший результат линии gemma4** и по val, и по
        fullval; оба фактора (scale24+top4 и PPMI rms0.04) складываются при бюджете
        1 535 090.
12. EMA (67): β=0.99/0.997, self-distill KL, EMA части параметров (~1.5–2.5 ч) — **хвост 1 (EMA+rms2+lr=1e-3) выполнен 26.12.2026** (ветка `mech/103-tail1-ema-rms2-lr1e-3` от 98; отчёт `results/tessera_progress/103_tail_ema_rms2_lr1e-3/experiment.md`): **lr=1e-3 складывается с EMA+rms2** — 5 сидов **val 3.32339 ± 0.00450** (Δ к прежнему чемпиону 3.33540 **−0.01201**; 4/5 лучше, 1236 на уровне), **fullval 3.44795 ± 0.00808** (Δ −0.01422, 5/5 лучше); acc 31.62 %, top5 51.73 %, BPB 2.0289 (fullval acc 29.72 %, BPB 2.1127); **новый чемпион — EMA + rms2 + lr=1e-3**. **D12 выполнен 26.12.2026** (ветка `mech/107-d12-ema` от 103, коммит `aa7239a`; отчёт `results/tessera_progress/107_d12_ema/experiment.md`): реализованы `LLM_EMA_PARTIAL`/`LLM_EMA_SCOPE` (0=все, 1=только `block.*`, 2=блоки без norm/scale) и self-distill KL (`LLM_SELF_DISTILL=λ`, `LLM_SELF_DISTILL_TEMP=T`; учитель — EMA-веса, KL(p_student‖p_teacher), градиент только в студента); Clean Debug/Release: Model 49/49, Train 58/58. Результаты на рецепте чемпиона (2 сида → 5+fullval при позитиве): β=0.99 хуже (+0.00695, 2 сида); partial EMA хуже (+0.00477, 2 сида); **β=0.997** 5 сидов val **3.32086 ± 0.00410** (Δ −0.00253, 5/5), fullval **3.44345 ± 0.00830** (Δ −0.00450, 5/5); **self-distill λ=0.1, T=1** 5 сидов val **3.31594 ± 0.00479** (Δ −0.00745, 5/5; top5 51.94 %, BPB 2.0243), fullval **3.44622 ± 0.00848** (Δ −0.00173, 3/5 — в пределах std). Однозначного нового чемпиона нет: кандидат по val — self-distill, наиболее устойчив по обеим метрикам β=0.997; рекомендуется проверить комбинацию β=0.997 + self-distill λ=0.1. **Комбо `β=0.997 + self-distill λ=0.1, T=1` (108, ветка `mech/108-d12-combo` от 107, выполнено 26.12.2026; отчёт `results/tessera_progress/108_d12_combo/experiment.md`):** 5 сидов **val 3.31393 ± 0.00481** (Δ к 103 −0.00946, 5/5), **fullval 3.43936 ± 0.00895** (Δ −0.00859); Δ к β=0.997 −0.00693 val / −0.00409 fullval, к self-distill −0.00201 / −0.00686; **новый чемпион** — `PPMI rms0.04 + EMA β=0.997 + self-distill λ=0.1 (T=1) + lr=1e-3, clip=5, 2000 шагов` (val 3.31393, fullval 3.43936; ~645 с/сид). **Хвост 2 (наш рецепт на `qwen4`) выполнен 26.12.2026** (ветка `mech/104-tail2-qwen4-transfer` от `main`, коммит `b5ef6df`; отчёт `results/tessera_progress/104_tail2_qwen4_transfer/experiment.md`): 67 EMA + 70 PPMI-init (+untied `lm_head` из 96) портированы на ветку с чистой Qwen4 (`kVersion=24`, `main` не тронут); reference-протокол 5 сидов, `main` qwen4 ref 3.61841 (fullval 3.73838 по 5 реф-чекпоинтам): **`q4_ppmi` = 3.59260 ± 0.01130** (Δ −0.02580, 5/5; fullval 3.68963, Δ −0.04875, 5/5), **`q4_ppmi_ema` = 3.59040 ± 0.01096** (Δ −0.02801, 5/5; fullval 3.68659, Δ −0.05179, 5/5) — EMA поверх PPMI на qwen4 слабоположительный (−0.0022 val), не вредит; qwen4 с рецептом практически догоняет `gemma3` (3.58861, разрыв +0.00179).
13. K-FAC (65): ослаблять во второй половине / комбинировать с dropout/EMA (~1.5–2 ч) — **D13 выполнен 26.12.2026** (ветка `mech/109-d13-kfac` от 65, коммит `1715693`; отчёт `results/tessera_progress/109_d13_kfac/experiment.md`): добавлены `LLM_KFAC_UNTIL_STEP` и `LLM_KFAC_BLEND_START/END` (линейное затухание доли K-FAC с тёплым переносом моментов AdamW), тест `KfacScheduleUntilAndBlendHandOffToAdamW`; Clean Debug/Release: Train 50/50, Model 44/44. 2 сида: `28_4l` = 3.39141; `65 K-FAC` = 3.46914; `until1000` = 3.46676 (Δ к 65 −0.0024); **`blend 400→1200` = 3.45461 ± 0.0134** (Δ к 65 −0.0145, но +0.0632 к 28_4l); `drop05` = 3.44729 (Δ к 65 −0.0219, но +0.0559 к 28_4l и хуже контроля `86_small_dropout` 3.41686); dobор/fullval не делался — позитива нет. **Вывод: K-FAC ослаблением/dropout не спасён, направление 65/D13 закрыть для основного трека** (EMA 67 не комбинировался — кода 67 на ветке нет, ожидаемый эффект на порядок меньше разрыва).
14. Иерархический softmax (71): вариант с обучаемыми векторами узлов (с компенсацией FFN) (~2–3 ч) — **D14 выполнен 26.12.2026** (ветка `mech/110-d14-hier-softmax` от 71, коммит `3b5276d`; отчёт `results/tessera_progress/110_d14_hier_softmax/experiment.md`): реализованы `hier_learnable` + `hier_node_init=proto|random`, `hier_node_weight [1023×128]` + `hier_node_bias [1023]` (131 967 параметров), `z_n = <h,w_n>+b_n`, FFN компенсирован `ffn_hidden 657→571`, итого **1 536 003**; `kVersion 24` (v23 читается); Clean Debug/Release: Model 49/49, Train 46/46; тесты градиентов/чекпоинта. 2 сида: `28_4l` 3.39141; `71` (фикс. прототипы) 5.28662; **D14 rand = 3.49916 ± 0.00409** (+0.10775 к 28_4l, −1.78746 к 71); **D14 proto = 3.61377 ± 0.01665** (+0.22236 к 28_4l, −1.67285 к 71); acc/BPB rand 29.13 %/2.1362; добор не делался. **Вывод: обучаемые узлы радикально лечат 71 (−1.79 ната), но иерархическая голова всё равно хуже flat tied head (+0.108/+0.222); 71 закрыть окончательно; random неожиданно лучше proto (+0.115, 2 сида).**
15. `76`: вариант 1 блок × 4 итерации (ffn ~3480) (~1–1.5 ч) — **D15 выполнен 26.12.2026** (ветка `mech/111-d15-tie4` от 76, коммит `642c320`; отчёт `results/tessera_progress/111_d15_tie4/experiment.md`): `tie=1` (1 уникальный блок × 4 итерации) уже поддерживался; точный компенсирующий `ffn_hidden=3401` → **params 1 536 129** (Δ −3 от 28_4l); добавлены тесты (один блок на 4 слоя, params, градиенты, чекпоинт); Clean Debug/Release: Model 48/48, Train 46/46. 2 сида: `28_4l` 3.39141; `76 tie=2` 3.44374 (+0.052); **D15 tie=1 = 3.46528 ± 0.01596** (+0.0813/+0.0665, mean **+0.07387** к 28_4l; **+0.02154** к 76 tie=2); ~4.36× медленнее baseline; 5 сидов/fullval не делались. **Вывод: 1 блок × 4 итерации хуже 28_4l и хуже 2×2; 76 закрыт окончательно.**
16. `79`: центрировать/нормировать `d_t`, меньший scale/рег `g` (~1 ч) — **D16 выполнен 26.12.2026** (ветка `mech/112-d16-riemann` от 79, коммит `d8d44d8`; отчёт `results/tessera_progress/112_d16_riemann/experiment.md`): добавлены `riemann_dt_mode` (0 — исходное, 1 — центрирование по словарю, 2 — центрирование + деление на RMS), `riemann_bg_init`, `riemann_g_max`; `kVersion 24`; Clean Debug/Release: Model 45/45, Train 45/45. 2 сида: `28_4l` 3.39141; `79` 3.44520 (+0.05380); `norm_dt` 3.43902 (+0.04761); `scale=0.1` 3.41293 (+0.02152); `small_g` (`bg_init=-4,g_max=0.25`) 3.41221 (+0.02080); `center_dt` — алгебраический no-op для softmax (подтверждено тестом/smoke). Добор/fullval не делался. **Вывод: 79 не спасён ни нормировкой/центрированием `d_t`, ни меньшим scale/g; варианты всё ещё хуже 28_4l; 79 закрыт.**
17. `69`: отдельные readout-головы (не tied), другие λ (~1–1.5 ч) — **D17 выполнен 26.12.2026** (ветка `mech/113-d17-mtp` от 69, коммит `759803f`; отчёт `results/tessera_progress/113_d17_mtp/experiment.md`): добавлены `mtp_readout_heads` / override `mtp_readout=tied|shared|separate`, `LLM_MTP_READOUT`; отдельные untied-головы (shared: 657→571 → 1 535 108 params; separate: 657→486 → 1 535 620), `kVersion 23`; Clean Debug/Release: Model 46/46, Train 46/46. 2 сида: `28_4l` 3.39141; `69 tied 0.3/0.1` 3.42769 (+0.03628); `untied shared 0.3/0.1` 3.41435 (+0.02294; −0.01334 к 69); `untied shared 0.1/0.05` 3.40610 (+0.01469; −0.02160 к 69); `tied 0.1/0.0` 3.40669 (+0.01528; −0.02100 к 69). Добор/fullval не делался. **Вывод: untied-голова улучшает 69 (−0.013), но не спасает (всё равно +0.023 к 28_4l); основной фактор — уменьшение λ; 69 закрыт как negative result.**
18. `73`-бонусы: окно 32, SGHMC-шум, Armijo, Штифель (~1–2 ч) — **D18 выполнен 26.12.2026** (ветка `mech/114-d18-bonuses` от 73, коммит `c761f01`; отчёт `results/tessera_progress/114_d18_bonuses/experiment.md`): реализованы env-опции `LLM_SGHMC_NOISE`/`LLM_SGHMC_ANNEAL` (детерминированный шум, аннил), `LLM_ARMIJO_INTERVAL`/`LLM_ARMIJO_FACTOR` (периодический контроль шага), `LLM_STIEFEL_LAMBDA` (penalty λ·mean((EEᵀ−I)²)); `window32` — существующий override `sliding_window=32`; Clean Debug/Release: Model 47/47, Train 47/47; тесты. 2 сида: `28_4l` 3.39141; `73 gfirst` 3.41696; `window32` **3.39832 ± 0.01283** (+0.00691 к 28_4l, −0.01864 к 73, оба сида хуже базы); `sghmc σ0=0.002` 3.44463 (+0.05322, слишком сильный шум); `armijo` 3.39141 — бит-в-бит база (lr не менялся); `stiefel` — реализован/протестирован/smoke, не скринился по времени. Добор/fullval не делался. **Вывод: 73-бонусы в проверенных конфигурациях пользы не дали (window32 — небольшой минус, SGHMC — заметный минус, Armijo — no-op); 73 закрыт как negative result.**
19. Почему `gemma4_wide` хуже gemma3 (+0.123): ablation PLE/shared KV/partial RoPE/per-layer head_dim (~2–3 ч) — **D19 выполнен 25.12.2026** (ветка `mech/100-d19-gemma4-ablation`, коммит `24ff675`; отчёт `results/tessera_progress/100_d19_gemma4_ablation/experiment.md`):
   - **главная причина — `attn_scale_scalar=1.0` у `gemma4_wide` против `24` (=head_dim, т.е. 1/√d) у `gemma3`**: `attn_scale24` на 5 сидах даёт **3.65246 ± 0.01488**, Δ к базе **−0.05919** (5/5, t=−9.94), закрывает **48 %** разрыва; при `qk_norm` логиты были слишком острыми (√24≈4.9 vs 1.0);
   - `v_norm_off` (5 сидов): 3.70388 ± 0.01982, Δ −0.00777 (4/5, t=−0.78) — шум (2-сидовый −0.024 не подтвердился); `norm_gemma` −0.0035;
   - `ple_off` (2 сида): 3.85037 (+0.1346) — PLE полезен; `uniform_hd24` (2 сида): 3.73559 (+0.0198) — per-layer head_dim полезен; `shared_kv_off` −0.0164, `full_rope` −0.0121 (2 сида); `combo3` 3.71782 (+0.002, не аддитивна); `combo_attn_vnorm` 3.65591 (2 сида, хуже attn_scale24);
   - остаток +0.064 после масштаба — вероятно, бюджетно-нейтральные различия (d=112 vs 128, 10 vs 6 слоёв, head_dim 16/24 vs 64, MQA vs GQA, per-layer FFN, окно 16/5, layer_output_scale, softcap); `layer_scale_off`/`softcap_off`/`uniform_ffn192`/`sliding_off` — только smoke (не гонялись 2000 шагов);
   - рекомендация: использовать масштаб `1/sqrt(head_dim)` для моделей с `qk_norm`; пересмотреть `gemma4_wide` (и как причину учитывать при переносах/новых пресетах).

   - **101_gemma4_attn_scale (механизм-проверка на оригинальной `gemma4`, 25.12.2026)** — ветка `mech/101-gemma4-attn-scale` от `main`; чистый `gemma4` не менялся (`attn_scale_scalar=1.0f` — оригинал по метаданным `gemma4:e2b`): `gemma4:attn_scale_scalar=32` на reference-протоколе 5 сидов **4.00377 ± 0.00806** (Δ к ref gemma4 4.03292 **−0.02915**, 5/5, t=−2.69), fullval **4.05057** (Δ −0.03270, 5/5); `scale24`/`scale16` на 2 сидах — 3.99695 / 3.99891 (лучше 32 на ~0.014); на screening-протоколе (lr=7e-4) эффекта нет (+0.00076); разрыв с `gemma3` (3.58861) закрывается лишь на 6.6 %. Вывод: масштаб внимания — умеренный механизм для mech-веток/наших сборок (кандидат 24/16 при доборе 5 сидов), не правка чистого `gemma4`. Отчёт — `results/tessera_progress/101_gemma4_attn_scale/experiment.md`.

#### E. Tier 4 — отложено до смены цели

hash/VQ/PQ/byte-level/PKM-эмбеддинги, adaptive/sampled softmax, `mixtral_moe`/`deepseek_moe`/V4,
long-context — только при большом словаре/длинном контексте; активного времени сейчас не требует.

**Ориентир по времени:** A — ~12–18 ч; B — ~8–14 ч (при согласовании протокола для 78/82);
C — ~8–14 ч; D — ~13–20 ч; E — не сейчас.

**Приоритет (предложение):** A1–A3 → D19 (разобраться с `gemma4_wide`) → C8/D11 по ресурсу.

### Gemma4 Lab — улучшение Gemma 4 на отдельной ветке (28.12.2026)

Ветка **`arch/gemma4-lab`** (от `mech/102-d11-gemma4-moe`); оригинальный пресет `gemma4` не изменяется
(все варианты — override/новые имена). План: Волна 0 (диагностика) → Волна 1 (проверенные фиксы + бюджет)
→ Волна 2 (PLE 2.0 / MoE глубже / MoD) → далее гибридизация GDN и топология.

- **Волна 0 — выполнена 28.12.2026** (коммит ветки `d87443b`; отчёт
  `results/tessera_progress/117_gemma4_wave0/experiment.md`): портированы override-ключи D19
  (`layer_head_dim`, `layer_ffn_hidden`, `partial_rope=false`, `sliding_window_off=true`) и
  добавлен `attn_scale_per_layer` (масштаб `1/√head_dim(layer)`). `gemma4_wide` (ref-протокол, 2 сида;
  база 3.71576, scale24 3.64467): **`sliding_window_off` −0.06627** (3.64949, 2/2 — скользящее окно
  вредит на seq64), **`softcap_off` −0.01763** (3.69813, 2/2), `attn_scale_per_layer` −0.00421
  (3.64046, 2/2), GQA2 −0.00106 (1/2, шум), `layer_output_scale_off` +0.00195, `uniform_ffn192` −0.00630.
  Оригинальная `gemma4`: разница ref 4.03 vs screening 3.56 объясняется **lr** (3e-4→7e-4: −0.475…−0.483),
  не grad_clip (±0.003–0.005); warmup 201 −0.008. Выводы: главные вредные фичи gemma4_wide —
  `attn_scale_scalar=1`, sliding window, softcap, shared KV, partial RoPE; полезна PLE (+0.135 при off)
  и per-layer head_dim; GQA2 не нужен; для gemma4 использовать lr≈7e-4.
- **Волна 1 — выполнена 28.12.2026** (коммит ветки `39ed69a`, отчёт
  `results/tessera_progress/118_gemma4_wave1/experiment.md`): найден и исправлен баг сериализации
  `attn_scale_per_layer` (kVersion 22→23; старые v22 — через `LLM_EVAL_ATTN_SCALE_PER_LAYER=1`).
  Ref-протокол, 5 сидов:
  * **лучший dense — `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04: val 3.51311 ± 0.00926,
    fullval 3.60855 ± 0.00695** — лучше `gemma4_moe` combo+PPMI (3.54304/3.63511) и gemma3 ref
    (3.58861/3.68160); PPMI на dense wide даёт −0.127 к perscale;
  * `perscale + untied lm_head` (бюджет-компенсация FFN): **3.59467 ± 0.01156 / fullval 3.68910** —
    сильный структурный фикс (−0.058 к scale24), уступает только PPMI-dense;
  * `perscale + shared_kv_rank=4` (адаптеры shared KV): **3.63834 ± 0.01156 / fullval 3.72938** —
    небольшой плюс (−0.014 к scale24), +1408 params;
  * `lr=7e-4, clip=5` на wide `scale24`: **3.41469 ± 0.03203** (2 сида, −0.230 к ref scale24) —
    большой буст и на wide; нужен matched-протокол (Волна 2);
  * комбинации `sliding_window_off`/`softcap_off`/`partial_rope=false` с scale24/perscale не
    аддитивны (≈уровень scale24/perscale).
- **Волна 2 — выполнена 28.12.2026** (коммит ветки `ad339ed`, отчёт
  `results/tessera_progress/119_gemma4_wave2/experiment.md`): реализованы `ple_shared_table`
  (общая PLE-таблица, `gemma4_wide` 1 536 130 → 1 241 218, −19.2 %), `LLM_PLE_INIT`
  (PPMI-инициализация PLE), `moe_layer_mask`, `moe_expert_choice`, `mod_capacity`
  (Mixture-of-Depths прототип); `kVersion 24`; `Model`/`Train`/smoke зелёные.
  * **Новый лучший gemma4:** `gemma4_wide:attn_scale_per_layer=true` + PPMI rms0.04 +
    **lr=7e-4, clip=5**: 5с val **3.38405 ± 0.01276**, fullval **3.50012 ± 0.00936** —
    лучше `gemma3` screening val (3.40398) на −0.0199, `gemma3` ref fullval (3.68160) на
    −0.1815, `gemma4_moe combo+PPMI` (3.54304/3.63511) на −0.159/−0.135, прежнего
    `perscale+PPMI` (3.51311/3.60855) на −0.129/−0.108; matched lr7e-4 control wide
    3.43841; perscale lr7e-4 3.40562; PPMI поверх perscale lr7e-4 −0.0214.
  * **PLE 2.0:** `ple_shared_table` + perscale + PPMI (ref): 5с val **3.51587 ± 0.00663**,
    fullval **3.61100 ± 0.00475** — паритет с `perscale+PPMI` (3.51311/3.60855) при
    −19.2 % параметров (лучший efficiency-вариант); `LLM_PLE_INIT` +0.0052 (не помогает);
    `ple_dim=16` +0.0163 (хуже); `ple_dim=64` не запускался.
  * **PPMI+untied:** 3.53098 (+0.018 к tied `perscale+PPMI` — хуже); **PPMI+kvrank4
    strict-budget** (1 536 194): 3.50626 (2с, −0.014 к 2с-базе, 5 сидов не добирались).
  * **MoE глубже:** `gemma4_moe perscale top4+PPMI` 3.53838 (≈ combo+PPMI, хуже dense);
    16 routed top4 h11 3.55034 (хуже); MoD/MoE top8/2shared/mask/EC — не запускались.
  * **lr7e-4 matched:** lr/clip даёт большой буст (control 3.43841 против ref 3.71165);
    perscale (−0.0328) и PPMI (−0.0214) складываются.
- **Волна 3 (следующая, обсуждается)**: Gemma4-GDN hybrid (local→GDN, global→full),
  топологический ребаланс (6L/8L×128 vs 10L×112), контекстный/n-gram PLE (порт Qwen4 PLE),
  `ple_shared + ple_dim=64`, MoD causal 2 сида, MoE top8/2shared/mask/EC; плюс проверка
  соседних lr/clip и EMA на новом лучшем рецепте; 5-сидовый `gemma3` на lr7e-4 для
  честного сравнения.
- **Волна 3 (позже)**: Gemma4-GDN hybrid (local→GDN, global→full), топологический ребаланс
  (6L/8L×128 vs 10L×112).

#### 120_jepa — JEPA aux-loss на оригинальных gemma4 и qwen4 (29.12.2026)

Ветка `mech/120-jepa` от `mech/104-tail2-qwen4-transfer` (коммит `47db0ae`; оригинальные
пресеты `gemma4`/`qwen4` не изменены, `kVersion=24`), отчёт
`results/tessera_progress/120_jepa/experiment.md`.

- Реализован env-gated JEPA-aux (вариант A): предиктор MLP `D→DIM→D` (training-only,
  8 320 params для gemma4 / 16 576 для qwen4, не в `parameter_count`/чекпоинте) предсказывает
  **stop-gradient** финальное скрытое состояние EMA-учителя `h̄_{t+K}` (K=1, свой EMA β=0.995,
  forward под `NoGradGuard`); `L = CE + λ·(1 − cos + VICReg·(var + cov))`, VICReg на
  предсказаниях; при `LLM_JEPA=0`/`λ=0` — бит-в-бит база. Clean Debug/Release: JEPA 3/3,
  Model 50/50, Train 50/50, Qwen4 22/22; smoke 2 шага OK.
- Reference-протокол, 2 сида 1234/1235 (λ=0.1, K=1, DIM=64, VICReg=1, β=0.995):
  * **gemma4** (ref 4.02768/4.03170): 4.03674/4.01766 → **4.02720 ± 0.00954** (Δ −0.00249,
    смешанный знак);
  * **qwen4** (ref 3.63291/3.60615): 3.63786/3.60953 → **3.62369 ± 0.01416** (Δ +0.00416,
    хуже на обоих сидах).
- Добор 5 сидов/fullval не делался (нет позитива). Диагностика: `cos≈0.001–0.004`
  (инвариантность почти не растёт), variance предсказаний падает ниже цели (gemma4 0.29→0.16)
  — анти-коллапс при VICReg=1 слабый; teacher-forward удваивает время (gemma4 ~960 с/сид,
  qwen4 ~2197 с/сид). Вариант B (masked JEPA) и λ=0.5/K=2 не запускались.
- **Вывод: JEPA-aux-loss в варианте A не улучшает оригинальные gemma4/qwen4; переносить на
  `gemma4-lab`/чемпиона без усиления VICReg/пересмотра цели не рекомендуется.**

#### 121_jepa_v2 — диагностика и masked/bidirectional JEPA (29.12.2026)

Ветка `mech/121-jepa-v2` от `120` (коммит `d025e87`), отчёт
`results/tessera_progress/121_jepa_v2/experiment.md`; оригинальные пресеты и `kVersion=24`
не изменялись. Реализованы опции `LLM_JEPA_TARGET=next|mean_span|masked_bidir`,
`LLM_JEPA_LR_MULT` (отдельный AdamW и grad-clip предиктора), `LLM_JEPA_LOSS` (cos /
нормированный MSE), `LLM_JEPA_VICREG_MODE` (var→1 / variance-target по std(z)),
`LLM_JEPA_MASK_BLOCKS/LEN/ID`, `LLM_JEPA_PRETRAIN_STEPS`; добавлен `bidirectional`-режим
внимания (default false, causal-инференс не ломается) и pretrain-хуки. Release:
Jepa 5/5, Model 50/50, Train 50/50, Qwen4 22/22 (Debug Jepa/Model OK); smoke masked/span OK.

- **Диагностика (часть A):** предиктор в 120 не учился из-за общего AdamW при lr=3e-4,
  λ=0.1 и VICReg-конфликта. При отдельном `lr×5`, λ=1, VICReg=0, нормированном MSE
  предиктор **выучивается**: cos≈0.691 (next) и ≈0.825 (mean_span K=8) — сигнал
  learnable. Но как aux при λ=1 JEPA сильно ухудшает LM (gemma4, ref2 4.02969):
  BYOL(next) **4.25916 ± 0.00150** (+0.22947); span8 **4.21549 ± 0.01540** (+0.18580).
- **Masked/bidirectional JEPA (часть B):** 1000 шагов pretrain (3 блока по 6 токенов,
  студент bidirectional с маской, EMA-учитель bidirectional на чистых ids, предиктор,
  взвешенный `1−cos` + VICReg) + 1000 шагов causal CE fine-tune: **4.93968 ± 0.01403**
  (+0.90999 к ref2); causal val в pretrain ≈6.94; за 1000 шагов CE не восстанавливается.
- qwen4 не запускался (на gemma4 все варианты хуже); добор 5 сидов/fullval не делался.
- **Вывод: JEPA-сигнал в латентах выучивается, но JEPA-aux и masked/bidirectional
  pretraining ухудшают LM на нашем протоколе; трек JEPA-aux/JEPA-pretraining закрыт.
  Перспектива JEPA остаётся только как мир-модель (game AI), а не как LM-механизм.**

#### 122_jepa_v3 — малая λ/ramp, masked-view aux без порчи CE, InfoNCE (29.12.2026)

Ветка `mech/122-jepa-v3` от `121` (коммит `599a25b`), отчёт
`results/tessera_progress/122_jepa_v3/experiment.md`; оригинальные пресеты и `kVersion=24`
не изменялись. Реализованы `LLM_JEPA_LAMBDA_RAMP` (линейный рост λ), `LLM_JEPA_STOP`
(окно JEPA), `LLM_JEPA_VIEW=0|1` (masked-view aux: CE на чистом causal-forward студента,
JEPA-ветка — отдельный forward по замаскированным ids; цель `LLM_JEPA_VIEW_TARGET=ema|self` —
EMA-учитель или stop-grad чистый студент), `LLM_JEPA_LOSS=2` (InfoNCE с температурой).
Release/Debug: Jepa 10/10, Model 50/50, Train 50/50, Qwen4 22/22; smoke OK.

- **Малая λ с работающим предиктором** (gemma4, mean_span K=8, lr×5, normMSE, VICReg=0):
  λ=0.05 → **4.03681 ± 0.00581** (+0.00711 к ref2); λ=0.02 → **4.03859 ± 0.00893**
  (+0.00890) — хуже ref на обоих сидах.
- **Ramp λ=0.05/500** дал 2-сидовый позитив 4.02521 (−0.00448), но после добора 5 сидов:
  **4.03082 ± 0.01555** (Δ ref5 −0.00210), fullval **4.08536** против 4.08327 (+0.00209)
  — нейтрально, шум.
- **Masked-view aux** (clean CE + маскированный второй forward): `self` λ=0.1 →
  4.04029 ± 0.00192 (+0.01060); `self` λ=0.05 → 4.03080 ± 0.00309 (+0.00111) — пользы нет;
  `view_ema` не запускался.
- **InfoNCE** (next K=1, λ=0.05): **4.14959 ± 0.00811** (+0.11989) — коллапс p_norm≈2.5,
  CE разрушается.
- qwen4 не запускался (на gemma4 позитива нет); добор/fullval для остальных конфигов не делался.
- **Вывод: JEPA-aux для данного LM-протокола закрыт — малая λ и ramp нейтральны,
  masked-view без пользы, InfoNCE вреден; продолжение имеет смысл только как отдельная
  мир-модель вне LM-протокола (или принципиально иная постановка).**

#### 123_jepa_world_model — JEPA как латентная мир-модель на GridWorld (30.12.2026)

Ветка `mech/123-jepa-world-model` от `main` (коммиты `ee6a3e4` — код, `06c6e2e` — артефакты),
отчёт `results/tessera_progress/123_jepa_world_model/experiment.md`; standalone
Python/PyTorch стенд `experiments/jepa_world_model/` (C++ проект не трогался), 21.5 мин CPU.

- **Среда:** GridWorld 8×8, 4 связных лабиринта, 4 действия, детерминированная динамика;
  obs `(3,8,8)` = agent/goal/walls (192), `distractor=True` добавляет 2 канала шума
  (320). Train 4000 эп. / eval 500 эп. (T=24), 120 held-out эпизодов планирования.
- **Модели:** JEPA-WM — MLP-энкодер 192/320→128→128→128, EMA-target β=0.995,
  residual предиктор `z + g(z, onehot(a))`, лосс `normMSE(p, sg z̄) + 1.0·VICReg_var +
  0.04·VICReg_cov`; Recon-WM — AE-реконструкция `MSE(dec(z),o) + 0.1·normMSE(p, sg z_next)`;
  абляции `jepa_novicreg`, `jepa_k2`; 2 сида (0/1).
- **Метрики:** ridge-пробы (agent/goal row-col, dist, cell acc), 1-step cos/nMSE, open-loop
  rollout k=1/2/4/8, эффективный ранг/std/pair-cos, CEM-MPC (R=128, H=6, 2 итерации)
  с latent-cost и probe-cost, random policy, oracle BFS.
- **Clean env (2 сида, mean±std):**
  * **jepa:** agent pos R² **0.031 ± 0.000**, cell acc 1.7% (шанс 1.7%), goal R² 0.790;
    1-step cos 0.9997, rollout k8 cos 0.9957; erank 101, pair-cos 0.122; planning
    latent 24.2 ± 1.2%, probe 4.6 ± 0.6% — **коллапс к статическому shortcut'у**
    (предиктор ≈ тождество, латент игнорирует движущегося агента);
  * **recon:** agent R² **0.956 ± 0.002**, goal R² 0.927, cell acc 55.6%; rollout k8 0.935,
    pos L2 k8 2.27; **planning probe-cost 57.5 ± 1.2%** (10.59 шага, final dist 1.68),
    latent-cost 18.8%; random 2.2%, oracle BFS 100% (6.67 шага);
  * **jepa_novicreg:** agent R² 0.425, goal 0.712, planning latent 48.8% / probe 42.9%
    (частичный коллапс, std 0.25); **jepa_k2:** agent R² 0.025, planning 30.0% / 5.4%.
- **Distractor env:** recon деградирует (agent R² 0.956→0.207, goal 0.927→0.243,
  rollout k8 0.935→0.983 по cos но pair-cos 0.927, planning probe 57.5%→3.8%);
  jepa стабилен (agent R² 0.191, goal 0.970, rollout k8 0.9925, planning latent 22.1%),
  но преимущества в планировании нет — он и так игнорировал агента; `jepa_novicreg`
  в distractor не проверялся.
- **Вывод:** чистый JEPA с маргинальным VICReg имеет вырожденный оптимум «игнорировать
  управляемую динамику» — диагностики выглядят здоровыми (std≈1.03, erank 101/128),
  а информации об агенте нет; rollout-cos как метрика обманывает. Recon-WM + probe-cost —
  единственная модель с содержательным планированием (57.5% vs random 2.2%).
- **Рекомендация:** развивать JEPA-мир-модель только с механизмом против коллапса к
  статике: VICReg по внутриконтекстной вариации (conditioned on layout/goal),
  action-contrastive/delta-лосс, inverse-dynamics голова, лёгкий auxiliary декодер
  позиции/маскирование статических каналов; затем прогнать рабочий JEPA-вариант в
  distractor-среде против recon.




---

# Aurelia: целевая архитектура и план разработки (ветка `aurelia`)

Статус: проект. Всё ниже — гипотезы, выведенные из журнала Tessera и кода
Gemma/Qwen; ни один пункт не считается доказанным, пока не пройдёт отбор
(этап 1–3). Перед стартом все числа Tessera считаются устаревшими: исправлен
частичный RoPE с `theta` по слоям (`9bd0d58`), и полный перепрогон обязателен.

## 1. Что такое Aurelia и чем она должна быть

Aurelia — компактная декодерная модель для малого бюджета (первая ступень
~1.54 млн параметров, вторая ~6 млн), которая должна быть **лучше gemma3, qwen3
и qwen4 при равном бюджете параметров, шагов и подбора гиперпараметров**.

Мерило успеха (фиксируется до экспериментов, не пересматривается задним числом):
1. Потеря на отложенной **тестовой** части (80/10/10, тест открывается один раз)
   ниже, чем у каждой базовой модели, парно по 5 сидам, различимо по t-критерию
   (p=0.05) и больше разброса сидов.
2. Тот же вывод на втором корпусе (другой язык или код) и на втором масштабе
   (~6 млн параметров).
3. Выигрыш не пропадает, если базовым моделям дать те же приёмы обучения
   (EMA, инициализация эмбеддинга) — иначе заслуга рецепта, а не архитектуры.
4. Архитектура реализуется в `nn::Model` и в раннере, совпадает с ним по логитам
   и экспортируется в GGUF/HF (без этого это только заготовка для статьи).

Честная оговорка: Tessera показала, что при 1.5 млн параметров и 450 тысячах
токенов выигрыши в сотые доли нат лежат в пределах шума. Реалистичная цель
этапа — **небольшой, но различимый и воспроизводимый выигрыш**, а не разрыв.

## 2. Принципы дизайна

- **От проверенного к новому.** Сначала собираем то, что у Gemma/Qwen
  доказано масштабом и подтверждено нашим журналом; новые идеи — только после
  скрининга поверх базы.
- **Каждый механизм обязан окупаться.** Включается, только если даёт парный
  выигрыш на отборочной выборке и остаётся полезным в сборке (обратная абляция).
- **Бюджет параметров неприкосновенен.** Механизм, добавляющий параметры, сравнивается
  с базой после выравнивания `ffn_hidden` (`param_count --match`).
- **Простота важнее.** Два механизма с одинаковым эффектом — берём тот, что
  дешевле по коду, памяти и скорости; экзотику Tessera (event memory, phasor,
  k-WTA и т.п.) не переносим: в журнале все они дали ничью или ухудшение.

## 3. Целевая архитектура (гипотеза v0)

Размеры первой ступени: словарь 1024, `d_model=128`, ширина FFN подбирается под
бюджет, контекст 64. Число слоёв 4–6 решается скринингом (у Tessera 4 слоя
оказались лучше 6 на ~0.016 нат).

### 3.1 Каркас (нулевой уровень, из `bare`)
Эмбеддинг → N блоков → финальная RMSNorm → проекция в словарь.
Блок: `x + Attn(Norm(x))`, затем `x + FFN(Norm(x))`; RMSNorm; SwiGLU; RoPE;
связанные эмбеддинги.

### 3.2 Внимание (главный источник выигрыша по журналу)
| Механизм | Откуда | Зачем | Статус в коде |
|---|---|---|---|
| Чередование локальных (окно 16) и глобальных слоёв, шаблон «3 локальных + 1 глобальный» | Gemma 3/4 | дёшево по вычислениям и KV; в журнале ядро Tessera | есть (`sliding_window`, `sliding_window_pattern`) |
| Разные `theta` для локальных и глобальных слоёв | Gemma 3 | локальные слои — высокие частоты, глобальный — дальняя позиция | есть (`rope_local_theta`) |
| Частичный RoPE и своя `theta` на глобальном слое (часть головы без позиции) | Qwen3-Next/4, Gemma 3 | глобальное внимание получает позиционно-независимую часть | есть через `global_rope_dim` и `global_theta` (новые ключи, только для глобальных слоёв); скалярный `partial_rope_dim` отвязан от Qwen3.5 (в HF/GGUF без неё не экспортируется) |
| `head_dim=64` при малом `d_model` | Gemma 3, Qwen3 | у Tessera и gemma4_wide дало заметный выигрыш | есть (`head_dim_override`) |
| GQA (4 головы Q / 2 KV) | оба | экономия параметров и KV-кэша | есть (`n_kv_heads`) |
| QK-норма | Gemma 3, Qwen3 | стабильность логитов внимания, позволяет выше `lr` | есть (`qk_norm`) |
| Масштаб внимания `1/sqrt(head_dim)` вместо `1/sqrt(d_model/n_heads)` | Gemma | на gemma4_wide −0.059 | есть (`attn_scale_scalar`) |
| Выходной гейт внимания (сигмоида от входа на выход внимания) | Qwen3-Next | убирает «attention sink»-эффекты | есть (`attn_output_gate`); отвязан от Qwen3.5, в HF/GGUF без раскладки Qwen3.5 не экспортируется |
| Value-residual (значения первого слоя подмешиваются в значения последующих) | ResFormer/Value Residual Learning | по данным статьи улучшает модели при почти нулевой цене (у нас не проверено) | есть (`value_residual=true`): `v_l = a_l*v_l + b_l*v_0`, два скаляра на слой, старт 0.5/0.5, работает с KV-кэшем; чекпоинт v25; в HF/GGUF не экспортируется |
| Дифференциальное внимание | Differential Transformer | шумоподавление в весах внимания | **новый код** (кандидат; удвоенные Q/K) |
| Обучаемые sink-токены / логит-смещение | gpt-oss, StreamingLLM | снимает «лишнюю» массу с первого токена | **новый код** (кандидат) |
| NoPE на глобальном слое | SmolLM3, Llama 4 | лучшая экстраполяция длины | есть через `partial_rope_dim=0`-вариант; проверить |

### 3.3 Нормировка и остаточные пути
| Механизм | Откуда | Статус |
|---|---|---|
| Сэндвич-нормы (пост-норма после внимания и FFN) | Gemma 2/3 | есть (`sandwich_norm`) |
| `v_norm` (нормировка значений) | Gemma 4 | есть (`v_norm`) |
| Скаляр выхода слоя (`layer_output_scale`) | Gemma 3n/4 | есть |
| Масштабирование эмбеддинга `sqrt(d_model)` | Gemma | есть (`scale_embeddings`) |
| Hyper-connections (несколько параллельных остаточных потоков) | Qwen4 | есть (`hc_count`, `hc_lowrank`); требует RMSNorm (1+w), поэтому скринится парой `gemma_norm` и `hc2` |

### 3.4 FFN
SwiGLU с шириной под бюджет. MoE и MLA из набора исключены: на таком бюджете
эксперты слишком малы, а выигрыш MLA — это экономия KV, не качество (в журнале
не окупились). Возможный кандидат: небольшой «per-layer embedding» (PLE,
Gemma 3n) — проверить отдельно (`ple_dim`).

### 3.5 Выход
Связанные эмбеддинги (на gemma4 несвязанная выходная матрица давала выигрыш, но
стоит параметров — решается скринингом), мягкое ограничение логитов
(`final_logit_softcapping`), z-loss (`z_loss_coef`), вспомогательная потеря
multi-token prediction (`mtp_depth`, Qwen4) как кандидат.

### 3.6 Рецепт обучения (оценивается отдельно от архитектуры)
- Подбор `lr` для каждой модели по одной сетке (`tools/aurelia/run.py`).
- EMA весов (β≈0.995) и PPMI-инициализация эмбеддинга: в журнале Tessera дали по
  −0.0095 и −0.017 нат и переносятся на gemma3/qwen4. **В `main` их нет** — они
  лежат в ветках `mech/*`, портировать как отдельный шаг и давать всем моделям.
- `grad_clip=5`, `weight_decay=0.1`, warmup 5%.

### 3.7 Что сознательно не берём
Event memory, cross-memory, phasor-attention, k-WTA, hypernet, latent
branching, регистры (Tessera) — результат ничья или хуже. MoE, MLA, Gated
DeltaNet — на 1.5 млн параметров нет оснований ожидать выигрыша; возвращаемся
ко второй ступени (6 млн) только если скрининг покажет выигрыш линейного
внимания на длинном контексте.

## 4. Порядок работ

Этап 0 — **сделан** (`e32ac26`): тестовая часть корпуса, пресет `bare`, скрипт
подбора `lr` и парного сравнения, протокол `results/aurelia/PROTOCOL.md`.

Этап 1 — **скрининг механизмов поверх `bare`** (текущий):
1. `apps/param_count` — выравнивание бюджета (сделано).
2. `tools/aurelia/screen.py` (сделано: 19 кандидатов на существующих
   переключателях — qk_norm, sandwich, v_norm, head_dim 64, масштаб внимания,
   GQA, локальные/глобальные слои, 4–5 слоёв, theta и частичный RoPE на
   глобальном слое, несвязанные эмбеддинги, softcap, z-loss, масштаб эмбеддинга,
   скаляр слоя, MTP, PLE, связка Gemma-подобных); каждый как `bare` + механизм, `ffn_hidden` выровнен под бюджет, 2 сида отбора, парная разность
   с `bare` на тех же сидах и `lr` базы.
3. (сделано) `attn_output_gate` и скалярный `partial_rope_dim` отвязаны от
   признаков Qwen3.5 (теперь `has_qwen35_features()` — только Gated DeltaNet);
   hyper-connections скринятся на `bare` с `norm=gemma`. Экспорт HF/GGUF таких
   конфигураций отказывает с понятным сообщением.
4. Новый код (по одному, с forward/backward, градиентным тестом и тестом против
   раннера): value-residual (сделано: градиенты, KV-кэш, эквивалентность при
   a=1, b=0, чекпоинт; теста против раннера нет — раннер его не поддерживает),
   затем дифференциальное внимание, затем sink-логит.
5. Порт EMA и PPMI-инициализации из `mech/*` (даётся всем моделям).

Этап 2 — **жадная сборка**: добавляем победителей скрининга по одному на 5
сидах; фиксируем, где выигрыши складываются, а где съедают друг друга.

Этап 3 — **обратная абляция**: убираем по одному механизму из сборки, лишнее
выбрасываем.

Этап 4 — **финал**: сравнение с `gemma3`, `qwen3_par`, `qwen4` на тесте, втором
корпусе и втором масштабе (~6 млн).

Этап 5 — **инженерия**: поддержка в раннере/KV-кэше, тест «`nn::Model` против
раннера» для пресета, экспорт GGUF/HF, пресеты `aurelia`, `aurelia_wide`.

## 5. Риски и как с ними быть
- **Шум.** Эффект механизмов порядка 0.005–0.02 нат, разброс сидов 0.006–0.015.
  Скрининг на 2 сидах только отсеивает; решение — на 5 сидах.
- **Подгонка под проверку.** Решения принимаются по проверочной части, тест —
  один раз; число проверенных гипотез записывается (поправка на множественные
  сравнения при выводах).
- **Один корпус.** TinyShakespeare мал и своеобразен; нужен второй корпус до
  любых громких выводов.
- **Малый масштаб ≠ большой.** Выигрыш на 1.5 млн может не перенестись; поэтому
  вторая ступень обязательна, а утверждение о «превосходстве» ограничивается
  проверенными масштабами.
- **Стык реализаций.** Новые механизмы должны сразу получать тест совпадения с
  раннером, иначе повторится класс ошибок, найденный в Gemma 4 и RoPE.
