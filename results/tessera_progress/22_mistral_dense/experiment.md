# 22_mistral_dense — Mistral 7B-style dense на 5 сидах (~1.5M)

## Гипотеза

Добавляем в общее сравнение архитектур семейство Mistral: плотную
Mistral 7B-style модель (SwiGLU, RMSNorm, RoPE, GQA 4/2, без bias и
QK-нормы, untied embeddings) в том же бюджете ~1.5M, что `gemma3`
(1 535 872), `tessera_wide_hd64` (1 535 878), `deepseek_mla` (1 535 968).

## Конфигурация

- Preset: `mistral_dense`: `vocab=1024, d_model=128, n_layers=6,
  n_heads=4, n_kv_heads=2, head_dim_override=64, ffn_hidden=296,
  norm=kRmsNorm, ffn=SwiGlu, rope_theta=10000, norm_eps=1e-5,
  tie_embeddings=false, attention_bias=false, mlp_bias=false,
  qk_norm=false`.
- Параметров: **1 535 616**.
- Sliding window Mistral 7B (4096) на `ctx=64` не срабатывает — обучение на
  полном внимании.
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока, без `grad_clip`/override lr.
- Сиды: **все 5** (`1234–1238`).

## Результаты (5 сидов, завершено)

| seed | val loss | ppl | acc | top-5 | MRR | BPB | ctx gain | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.60378 | 36.74 | — | — | — | — | — | 474.5 |
| 1235 | 3.59339 | 36.32 | — | — | — | — | — | 401.4 |
| 1236 | 3.58471 | 36.02 | — | — | — | — | — | 454.4 |
| 1237 | 3.62861 | 37.66 | — | — | — | — | — | 405.3 |
| 1238 | 3.59155 | 36.29 | — | — | — | — | — | 413.7 |
| **mean ± std** | **3.60041 ± 0.01718** | 36.62 | 26.80% | 47.27% | 0.3706 | 2.1980 | 0.1551 | 429.4 |

Общие метрики: ppl 36.62, acc 26.80%, top-5 47.27%, MRR 0.3706, BPB 2.1980,
context gain 0.1551; среднее время 429.4 с/сид (~4791 ток/с) — быстрее
`gemma3` (524.0 с) и `tessera_wide_hd64` (656.1 с).

## Сравнение на том же протоколе (5 сидов)

| модель | params | val loss | Δ к `mistral_dense` |
|---|---:|---:|---:|
| `gemma3` | 1 535 872 | 3.58861 ± 0.00980 | −0.01180 |
| `tessera_wide_hd64` (`12`) | 1 535 878 | 3.59115 ± 0.01068 | −0.00926 |
| `mistral_dense` (`22`) | 1 535 616 | 3.60041 ± 0.01718 | — |
| `deepseek_mla` (`19`) | 1 535 968 | 3.71915 ± 0.01928 | +0.11874 |
| `deepseek_v2` (`20`) | 1 530 592 | 3.82123 ± 0.02217 | +0.22082 |
| `deepseek_v3` (`21`) | 1 538 320 | 3.83068 ± 0.01713 | +0.23027 |

## Вывод

`mistral_dense` — **лучшая из новых архитектур** и практически на уровне
лидеров dense-бюджета: отставание от `gemma3` всего **+0.0118 ната**
(разница в пределах 1–2 std; на сиде 1236 Mistral даже лучше: 3.58471),
от `tessera_wide_hd64` — **+0.0093 ната**; при этом Mistral заметно быстрее
(429 с против 524 с у `gemma3`). На порядок лучше DeepSeek-пресетов
(`deepseek_mla` +0.119, `v2` +0.221, `v3` +0.230 ната).
Полное сравнение — `../family_comparison.md`.
