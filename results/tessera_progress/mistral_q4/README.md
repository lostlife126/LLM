# Мини-проверка Mistral: Ministral 3B Q4_K_M (GGUF, без f32)

Цель: проверить правильность реализации Mistral/Llama в нашем загрузчике и
квантованном GGUF-раннере на реальных весах, без перевода в float32
(ограниченная память).

## Файл и метаданные

- `out/models/Ministral-3b-instruct.Q4_K_M.gguf` — 1 997 337 472 байт,
  SHA-256 `88d665cbee7f074f3b283c64d0ea5c356c5d923d635c9ab65d5c17329d41f734`
  (совпал с HF LFS).
- Источник: `QuantFactory/Ministral-3b-instruct-GGUF` (старый Ministral 3B
  2024, Apache 2.0), конвертация `llama.cpp`.
- `gguf_info`: `general.architecture="llama"`, 14 слоёв, context 131072,
  embedding 4096, feed_forward 14336, heads 32 / KV 8, rope.freq_base 10000,
  rms_eps 1e-5, vocab 32000, 129 тензоров (`Q4_K` / `Q6_K` / `F32`);
  `tokenizer.ggml.model="llama"` (SentencePiece), bos=1, eos=2.
- Копии логов: `gguf_info.log`, `ministral_smoke.log` (в этом каталоге).

## Запуск

Команда:

```text
out\build\msvc-release-avx2\gguf_generate.exe ^
  out\models\Ministral-3b-instruct.Q4_K_M.gguf ^
  "The capital of France is" 12 0 256 --raw --threads 4
```

Результат (`ministral_smoke.log`):

- форма: `vocab=32000 d_model=4096 layers=14 heads=32/8 head_dim=128
  ffn=14336 ctx=256 norm=rms/pre pos=rope ffn_kind=swiglu untied
  params=3315716096`;
- вес: **1 997 337 472 байт (mmap по GGUF, без перевода в float32)**;
- KV-кэш: 28.0 МБ;
- затравка: `"The capital of France is"` → 6 токенов;
- ответ: `located in the heart of the French Capital of France, France`
  (12 токенов, жадный выбор);
- время: затравка 32.4 с (0.18 ток/с), генерация 28.1 с (2338.7 мс/ток),
  всего 60.5 с.

## Вывод

Реальные веса Mistral/Llama загружаются корректно, форма и конфиг
совпадают, модель генерирует связный текст. Запуск идёт напрямую по
квантованному GGUF через `mmap` + деквант на лету, без `.llmw` и без
float32-копии (~2 ГБ файла + 28 МБ KV). Скорость низкая, потому что это
скалярный учебный `matvec`, а не оптимизированный GEMM; для проверки
корректности это приемлемо.

## Изменения кода

- `src/serialize/gguf_import.cpp`: `read_gguf_config` поддерживает
  `general.architecture="llama"` (Llama/Mistral): `kRmsNorm`, `SwiGlu`,
  `scale_embeddings=false`, `qk_norm=false`, нет bias, `tie_embeddings` по
  наличию `output.weight`;
- `src/infer/gguf_runner.cpp`: для `llama` добавлен `apply_rope_pairs_ext`
  (RoPE по соседним парам, `LLAMA_ROPE_TYPE_NORM`; в GGUF Q/K уже
  переставлены конвертером llama.cpp);
- `tests/test_gguf_import.cpp`: тест `GgufImport.ReadsLlamaMistralConfig`
  (синтетический `llama`-GGUF) — проходит (`GgufImport` 10/10);
- Release/Debug `gguf_info`, `gguf_generate` пересобраны; `train.exe` не
  пересобирался, чтобы не мешать фоновому эксперименту `17`.
