# Mistral family — синтетический пресет и сравнение на 5 сидах

## Что есть

1. **Реальная проверка весов:** `Ministral 3B Q4_K_M` через квантованный
   GGUF-раннер (без float32-конверсии) — `../mistral_q4/README.md`. Это
   отдельная проверка запуска реальных весов, не 5-сидовый бенчмарк.
2. **Синтетический пресет `mistral_dense`** (21.12.2026): Mistral 7B-style
   dense в бюджете ~1.5M для общего сравнения архитектур.

## `mistral_dense`

- `vocab=1024, d_model=128, n_layers=6, n_heads=4, n_kv_heads=2 (GQA 2:1),
  head_dim_override=64, ffn_hidden=296, RMSNorm, SwiGLU, RoPE theta=10000,
  norm_eps=1e-5, untied embeddings (отдельный lm_head), без bias и QK-нормы`.
- Sliding-window Mistral 7B (4096) на `ctx=64` не срабатывает — обучение на
  полном внимании (зафиксировано).
- Параметров: **1 535 616** — паритет с `gemma3` (1 535 872),
  `tessera_wide_hd64` (1 535 878), `deepseek_mla` (1 535 968).
- Алиасы в `ModelConfig::by_name`: `mistral_dense`, `mistral-dense`,
  `mistral`.
- Тесты: `Model.MistralDensePresetAndKvCacheMatches`,
  `Train.MistralPresetTrainsAndCheckpoints`.
- Прогон: `22_mistral_dense`, **5 сидов 1234–1238**, протокол TinyShakespeare
  2000 шагов, `eval_batches=8`, Release AVX2, 4 потока.

## Результаты `22_mistral_dense` (5 сидов, завершено)

| seed | val loss | ppl | acc | top-5 | MRR | BPB | ctx gain | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.60378 | 36.74 | — | — | — | — | — | 474.5 |
| 1235 | 3.59339 | 36.32 | — | — | — | — | — | 401.4 |
| 1236 | 3.58471 | 36.02 | — | — | — | — | — | 454.4 |
| 1237 | 3.62861 | 37.66 | — | — | — | — | — | 405.3 |
| 1238 | 3.59155 | 36.29 | — | — | — | — | — | 413.7 |
| **mean ± std** | **3.60041 ± 0.01718** | 36.62 | 26.80% | 47.27% | 0.3706 | 2.1980 | 0.1551 | 429.4 |

Итог: `mistral_dense` — лучшая из новых архитектур и практически на уровне
лидеров dense-бюджета: `gemma3` 3.58861 ± 0.00980 (Δ +0.0118),
`tessera_wide_hd64` 3.59115 ± 0.01068 (Δ +0.0093); по скорости заметно
быстрее (429.4 с против 524.0 с у `gemma3`). DeepSeek-пресеты хуже:
`deepseek_mla` +0.1187, `deepseek_v2` +0.2208, `deepseek_v3` +0.2303 ната.
Полное сравнение — `../family_comparison.md`, детали —
`../22_mistral_dense/experiment.md`.

## Правило сравнения

Все модели DeepSeek и Mistral сравниваются на **5 сидах `1234–1238`** — как
`gemma`/`qwen`/`tessera` в `results/reference_5seeds` (11 пресетов × 5 = 55
прогонов). 2 сида — только ранний скрининг, не финальная аналитика.

## Опционально позже

`mixtral_moe` — top-2 MoE (например, 8 экспертов) на уже готовом
`MoEFeedForward`; отдельный прогон на 5 сидах при интересе.
