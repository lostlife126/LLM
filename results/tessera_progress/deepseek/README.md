# DeepSeek family — реализация в проекте

## Согласованный состав

1. `deepseek_mla` — dense MLA без MoE (изолирует MLA) — **готово**.
2. `deepseek_v2` — MLA + DeepSeekMoE (8 routed top-2 + 2 shared, softmax,
   aux-loss) — **готово**.
3. `deepseek_v3` — MLA + DeepSeekMoE (8 routed top-2 + 1 shared, sigmoid +
   routed_scale=2.5 + aux-loss-free bias `gamma=0.001`) + MTP — **готово**.
4. Опционально позже: `deepseek_moe` (MoE без MLA), `deepseek_v3_2_sparse`
   (DSA) и V4/V4.1.

## Статус (21.12.2026)

### `deepseek_mla` — реализовано

- Пресет: `vocab=1024, d_model=128, n_layers=6, n_heads=4, n_kv_heads=4,
  head_dim_override=64, ffn_hidden=385, mla_kv_rank=16, mla_rope_dim=16,
  rope_theta=10000, tie_embeddings=true` → **1 535 968 параметров**
  (паритет с `gemma3` 1 535 872 и `tessera_wide_hd64` 1 535 878).
- Поля: `mla_kv_rank`, `mla_rope_dim`, `uses_mla()` (+ override-ключи).
- `Attention::forward_mla`: Q nope (`query_`), Q rope (`mla_q_rope_`, RoPE по
  головам), латент KV (`mla_kv_down_` → RMSNorm `mla_kv_norm_` →
  `mla_k_up_`/`mla_v_up_`), общий `mla_k_rope_` (RoPE + broadcast); scores =
  `q_nope·k_nope + q_rope·k_rope`, scale `1/sqrt(head_dim + mla_rope_dim)`.
- `KvCache`: только латент `(batch, capacity, rank)` + `k_rope`
  `(batch, capacity, mla_rope_dim)`; `append_mla`; для `deepseek_mla` при
  batch=1, ctx=64 — **49 152 байта**.

### `deepseek_v2` / `deepseek_v3` — MoE + MTP реализованы

- Поля MoE: `n_routed_experts`, `top_k_experts`, `n_shared_experts`,
  `moe_ffn_hidden`, `moe_sigmoid_score`, `moe_aux_loss_coef`,
  `moe_routed_scale`, `moe_balance_bias_gamma`; `MoEFeedForward`: router (без
  bias), top-k, softmax (V2) или sigmoid (V3), нормировка выбранных весов ×
  routed_scale, routed SwiGLU эксперты + shared `Mlp`; aux-loss V2
  добавляется в `Model::loss`.
- Aux-loss-free bias (V3): при `moe_balance_bias_gamma > 0` в каждом
  MoE-слое есть non-trainable буфер `block.i.moe.balance_bias` (нулевой на
  старте). При выборе top-k сравнивается `sigmoid(router) + bias` (на гейт
  bias не влияет); после `optimizer.step()` `Model::update_moe_balance_bias()`
  сдвигает bias перегруженных экспертов на `−gamma`, недогруженных на
  `+gamma` по статистике последнего обучающего forward. Буфер входит в
  `parameters()` (сохраняется в чекпоинте), но не в `trainable_parameters()`.
- Поля MTP: `mtp_depth` (0/1), `mtp_loss_weight`; `deepseek_v3`:
  `mtp_depth=1`, `mtp_loss_weight=0.3`. Реализация: `RMSNorm(hidden_t)` и
  `RMSNorm(Emb(t+1))` → concat → `Linear(2d → d)` → общая выходная голова
  (`token_embedding`); CE на `t+2`, взвешенный `mtp_loss_weight`, идёт в
  `Model::loss` (и в отдельный aux-поток, не в `stats->cross_entropy`).
- Пресеты:
  - `deepseek_v2`: MLA + MoE 8 routed top-2 + 2 shared, `moe_ffn_hidden=38`,
    softmax, `moe_aux_loss_coef=0.01` → **1 530 592 параметра**;
  - `deepseek_v3`: MLA + MoE 8 routed top-2 + 1 shared,
    `moe_ffn_hidden=41`, sigmoid, `routed_scale=2.5`,
    `moe_balance_bias_gamma=0.001`, `mtp_depth=1`, `mtp_loss_weight=0.3` →
    **1 538 320 параметров** (MTP 33 024 + 6×8=48 non-trainable balance_bias).
- Чекпоинт: **v14** (v11 — MLA, v12 — MoE, v13 — MTP, v14 — `moe_balance_bias_gamma`);
  старые v1–v10 читаются; `Train.ReadsOlderCheckpointFormat` обновлён
  (v11+v12+v13+v14).
- Тесты: `Model.DeepSeekMoePresetsWork` (параметры/имена/forward vs KV-cache/
  backward для V2 и V3, включая aux-loss V2, MTP-потери V3 и обновление
  balance_bias), `Train.DeepSeekPresetsTrainAndCheckpoint` (обучение +
  сохранение/чтение чекпоинта + сверка логитов для `deepseek_mla`/`v2`/`v3`),
  `Model.DeepSeekMla*`, `Infer.CacheAllocatesOnlyNeededKvBuffers`;
  Model — 34/34, Train — 36/36 (включая `DeepSeekPresetsTrainAndCheckpoint`
  и `MistralPresetTrainsAndCheckpoints`).

### Текущие упрощения/отклонения

- MoE плотно считает всех экспертов и умножает на нулевые гейты (вместо
  sparse-gather) — для tiny-модели проще и корректно по градиентам.
- Aux-loss-free bias для V3 — упрощённая версия: знаковый шаг `±gamma` по
  среднему числу токенов на эксперта за один батч, обновление идёт по
  последнему обучающему forward; в resume-снимке trainer (`snapshot`) bias
  не сохраняется (в чекпоинте — сохраняется).
- MTP — упрощённая голова (один Linear 2d→d и общая выходная голова), без
  полноценного transformer-блока MTP; тоже зафиксированное упрощение.
- V2 aux-loss — упрощённая формула
  `coef * n_experts * Σ f_i * mean_prob_i` (f_i по top-k назначениям).

## Результаты 5-сидовых прогонов (21.12.2026)

| эксперимент | preset | params | val loss (mean ± std) | ppl | acc | top-5 | MRR | BPB | ctx gain | sec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `19_deepseek_mla` | `deepseek_mla` | 1 535 968 | **3.71915 ± 0.01928** | 41.24 | 25.21% | 45.85% | 0.3553 | 2.2705 | 0.1229 | 608.7 |
| `20_deepseek_v2` | `deepseek_v2` | 1 530 592 | **3.82123 ± 0.02217** | 45.67 | 23.37% | 43.29% | 0.3352 | 2.3328 | 0.1099 | 671.1 |
| `21_deepseek_v3` | `deepseek_v3` | 1 538 320 | **3.83068 ± 0.01713** | 46.10 | 23.46% | 43.41% | 0.3352 | 2.3385 | 0.1219 | 680.5 |

Все три DeepSeek-пресета обучены и оценены на 5 сидах `1234–1238` в одном
протоколе с `gemma`/`qwen`/`tessera`/`mistral`. Итоги:

- `deepseek_mla` уступает dense-лидерам (`gemma3` 3.58861, `mistral_dense`
  3.60041, `tessera_wide_hd64` 3.59115) на +0.119…+0.131 ната; причина —
  латент K/V ранга 16 + RoPE 16 при tiny-бюджете; зато KV-кэш 49 152 Б.
- `deepseek_v2` хуже чистой MLA на +0.1021 ната: MoE top-2 из 8 при
  `moe_ffn_hidden=38` и aux-loss `0.01` не окупает плотную ёмкость на
  2000 шагах.
- `deepseek_v3` (sigmoid + `routed_scale=2.5` + aux-loss-free bias
  `gamma=0.001` + MTP) не лучше V2 (+0.0094 ната, в пределах разброса) и хуже
  MLA на +0.1115 ната; упрощённые MTP-голова и bias на tiny-бюджете выигрыша
  не дали.
- Полное сравнение — `../family_comparison.md`; детали — `experiment.md`
  в `19_deepseek_mla/`, `20_deepseek_v2/`, `21_deepseek_v3/`.

## Следующие шаги

1. **Правило сравнения (согласовано 21.12.2026):** все модели DeepSeek и
   Mistral сравниваются на **5 сидах** `1234–1238` (как `gemma`/`qwen`/
   `tessera` в `results/reference_5seeds`, 11 пресетов × 5 = 55 прогонов).
   Для DeepSeek и `mistral_dense` это выполнено.
2. DeepSeek: опционально позже — `deepseek_moe` (MoE без MLA),
   `deepseek_v3_2_sparse` (DSA), V4/V4.1; более точная MTP-структура и
   проверка bias на больших шагах/бюджете.
3. Mistral: при желании — отдельный `mixtral_moe` (top-2 MoE) на
   `MoEFeedForward` с 5-сидовым прогоном.
