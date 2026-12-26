# Tessera progress

Журнал экспериментов по развитию Tessera. Qwen/Gemma и старые Tessera-пресеты
заморожены в `results/reference_5seeds/` (референс, 11 моделей × 5 сидов).
Здесь хранятся только новые/changed варианты Tessera, каждый этап — отдельно,
ничего не перезаписывается.

## Правила

- **Основные ворота:** тот же протокол, что у референса — TinyShakespeare,
  `shakespeare-1024.bpe`, 2000 шагов, batch 16, seq 64, dropout 0,
  `eval_batches=8`, `diagnostics_every=200`, Release AVX2, 4 потока, сиды
  `1234–1238`. Каждый результат сравнивается с замороженной таблицей
  `results/reference_5seeds/`.
- **Число сидов:** приёмка — по 5 сидам; быстрый скрининг можно делать на
  2–3 сидах, но в сводку как окончательный результат идёт только 5-сидовый.
- **Хранение:** `results/tessera_progress/<exp_id>/seed_<seed>/`:
  - `<exp_id>_s<seed>.llmw` и `.resume`;
  - `<exp_id>_s<seed>.llmw.metrics.json`;
  - `.history.csv`, `.validation.csv`, `.layers.csv`;
  - `train.log`;
  - в корне эксперимента — `experiment.md` (гипотеза, diff, результаты,
    вывод) и `experiment.json` (метаданные запуска).
- **Сводка прогресса:** `summary.md` / `summary.csv` /
  `summary_by_experiment.csv` (генерируются `make_summary.ps1`). Таблица
  показывает `val loss` mean ± std, Δ к базовому пресету референса, Δ к
  `qwen3` и `gemma2`, а также ppl/acc/top-5/MRR/BPB/context gain/время/память.
- **Критерий приёмки:** парное сравнение с родителем на тех же сидах и
  сравнение с референсом; смотрим качество, KV-байты/токен, linear state,
  peak RSS, sec/tok/s. Ухудшение качества — откат/архив (результат остаётся
  как исторический).
- **Протокольные изменения** (полная валидация, `grad_clip` 2–5, длинные
  прогоны) — отдельная ветка после победы кандидата на основном протоколе;
  reference-таблица не перезаписывается.

## Запуск и сводка

```powershell
# запуск 5 сидов одного эксперимента (пример: 01_vnorm_off)
& powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File 'results\tessera_progress\run_stage.ps1' `
  -Experiment '01_vnorm_off' -Preset 'tessera:v_norm=false' -Base 'tessera'

# пересборка сводки и проверки файлов
& powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File 'results\tessera_progress\make_summary.ps1'
```

Производные конфиги задаются строкой `<пресет>:key=value[,key=value...]`
(например, `tessera:v_norm=false` или
`tessera:v_norm=false,sandwich_norm=true`); полный фактический конфиг
сохраняется в `metrics.json` каждого прогона.

## План (из `PLAN.md`)

1. **1-я очередь:** инфраструктура + A/B `v_norm=false` для `tessera`,
   перепрогон `long`/`shared` с `v_norm=false` при подтверждении; закрепить
   `rope_theta=1e6` у гибрида.
2. **2-я очередь:** механизмы Gemma 2 по одному на базе Tessera
   (`sandwich_norm`, softcap и т.д.), честное сравнение `shared`/`long` с
   6-слойным baseline, реальный shared/ring KV-кэш, кандидат ~0.87M под Gemma.
3. **3-я очередь:** chunked-parallel GDN + fused-кернелы, длинный контекст
   (256/512/1024), протокольная устойчивость (`grad_clip`, длинные прогоны,
   полная валидация), затем крупные механизмы (MLA, sinks, MoE, PLE, MTP,
   мультимодальность).

## Закреплённые именованные пресеты (п. 2 плана)

По итогам экспериментов лучшие рецепты закреплены в `ModelConfig`/`by_name`:

| preset | параметров | что это | val loss (5 сидов) |
|---|---:|---|---:|
| `tessera` | 262 976 | чистая база (`v_norm=false`, без sandwich); совпадает с `qwen3` | 4.32008 ± 0.00657 (`01`) |
| `tessera_long` | 362 438 | 6 слоёв long-пакет + `sandwich_norm` — компактный champion | 4.19064 ± 0.01414 (`08`) |
| `tessera_shared` | 331 584 | 6 слоёв shared KV rank=4 + `sandwich_norm` | 4.25758 ± 0.00991 (`09`) |
| `tessera_hybrid` | 229 948 | GDN 3:1 + attention, partial RoPE, output gate (без изменений) | 4.29267 ± 0.01130 (референс) |
| `tessera_wide` | 1 240 582 | wide-версия long+sandwich (`d_model=128`, `ffn=352`, `head_dim=32`) | 3.62877 ± 0.01489 (`11`) |
| `tessera_wide_hd64` | 1 535 878 | `tessera_wide` с `head_dim=64` — паритет с `gemma3` 1 535 872 | 3.59115 ± 0.01068 (`12`) |

Важно: `results/reference_5seeds/` заморожен и содержит исторические
конфигурации (например, `tessera` с `v_norm=true`, `tessera_long`/`shared` без
`sandwich_norm`). Текущие именованные пресеты отражают лучшие найденные
рецепты; старое поведение воспроизводится override-ами, например
`tessera:v_norm=true` или `tessera_long:v_norm=true,sandwich_norm=false`.
Статус плана: п. 1 (v_norm, softcap, window, sandwich, long/shared, wide,
hd64), п. 2 (закрепление пресетов) и п. 4 (протокольная устойчивость
чемпиона: grad_clip, полная валидация, lr, 4000 шагов, сверка с gemma3 на
полной валидации) выполнены. Инженерный блок (п. 3) закрыт по реальным
механизмам: KvCache, fused GDN, fused conv1d+SiLU; попытка fused
banded-attention проверена и откачена (надёжного ускорения не дала);
остались chunked WY-скан GDN и длинные контекстные прогоны seq 256/512/1024.

Подробный план на 21.12.2026 (протокол 2000 шагов, бюджет ~1.54M, разбор
Mistral/DeepSeek и других открытых моделей, творческие идеи и код-заметки) —
в `IDEAS.md` (корень репозитория) и в конце `PLAN.md`.

## Инженерный блок (п. 3)

- **KvCache:** shared и `linear_attention` слои не занимают KV; локальные слои
  — кольцо на `sliding_window` (`key_offset()` в маске). Фактическая память при
  `max_seq_len=64`, batch=1: `tessera` 131 072 Б, `tessera_long` 73 728 Б
  (было 196 608), `tessera_shared` 65 536 Б (было 196 608), `tessera_hybrid`
  32 768 Б. В `metrics.json` — поля `kv_bytes_runtime_alloc` /
  `kv_bytes_full_alloc_current` (реальные) и `kv_bytes_naive_full_alloc_legacy`
  (старая оценка).
- **Fused GDN:** `src/ops/gdn.h/.cpp` + `autograd::gated_delta_net`; forward и
  backward по состоянию — сырые циклы, один узел ленты на всю
  последовательность. Тест `Nn.GradGatedDeltaNet` (численная проверка
  градиентов) проходит. Benchmark `tessera_hybrid`, seed 1234, 200 шагов:
  27.7 с, step_p50 0.125 с, 7396 ток/с (у референса на 2000 шагах среднее
  ~0.207 с/шаг и 4942 ток/с).
- **Fused conv1d+SiLU:** `src/ops/conv1d.h/.cpp` + `autograd::causal_conv1d_silu`
  — causal depthwise conv1d + SiLU для Gated DeltaNet одним узлом ленты
  (вместо per-token цикла `slice/mul/add/silu`); тест
  `Nn.CausalConv1dSiluMatchesComposition` (ручная формула, `final_state`,
  gradcheck) проходит, Debug `ctest` 34/34. Benchmark `tessera_hybrid`, seed
  1234, 200 шагов (Release AVX2), `engineering/perf_hybrid_200_conv1d.*`:
  **15.39 с, step_p50 0.0667 с, 13 307 ток/с**, train/val loss совпали со
  старым замером (5.81016 / 5.81603). Против fused-GDN-only версии
  (`perf_hybrid_200`: 27.69 с, step_p50 0.1252 с, 7396 ток/с) — **в 1.80×
  быстрее** (forward 1.37×, backward 2.07×); против старого референса
  (~0.207 с/шаг, ~4942 ток/с) — ~3.1× по шагу и ~2.7× по tok/s.
- **Banded-attention (попытка, откачено):** реализовано fused-ядро
  QK^T→масштаб/softcap→softmax→AV только по видимому отрезку ключей
  (`ops/attention.*` + `autograd::banded_attention`); корректность
  подтверждена тестом совпадения с раздельной цепочкой и gradcheck. Но на
  seq=64 надёжного ускорения не дало: `tessera_wide_hd64` 200 шагов —
  55.10 с (GEMM-путь) против 56.49 с (первая версия) и 58.66 с
  (оптимизированная); `tessera_hybrid` — 15.39 с против 17.44/18.28 с;
  контрольный замер после отката — 58.62 с / 17.81 с (дрейф нагрузки
  машины ~5–15%). Losses совпали (5.33755/5.38038, 5.81603/5.81016).
  Вывод: скалярный fused-цикл не обходит AVX2 GEMM+fast_exp; код откачен,
  модель использует быстрый путь. Артефакты: `engineering/perf_*_banded*`,
  `engineering/perf_*_restored*`.
- **Осталось по п. 3:** chunked-параллельный WY-скан GDN;
  banded-attention только через векторизованный/блочный кернел (скалярная
  fused-версия откачена); длинный контекст `seq 256/512/1024`.
- **Протокольные overrides:** `run_stage.ps1 -GradClip/-Lr/-EvalBatches/`
  `-WarmupSteps` → env `LLM_GRAD_CLIP`, `LLM_LR`, `LLM_EVAL_BATCHES`
  (`-1` = полная проверочная выборка), `LLM_WARMUP_STEPS`.
- **Оценка готовых чекпоинтов:** `apps/eval_checkpoint.cpp` (target
  `eval_checkpoint`, Release: `out/build/msvc-release-avx2/eval_checkpoint.exe`)
  — `eval_checkpoint <corpus> <vocab.bpe> <ckpt.llmw> [batch=16] [seq=64]
  [eval_batches=-1] [out.json]`. Позволяет перемерить замороженные чекпоинты
  на полной валидации без переобучения и без изменения
  `results/reference_5seeds/`. Smoke-тест на `gemma3` seed 1234 (1 батч):
  loss 3.481267 — совпал с первым батчем референса.
  Скрипт `eval_fullval_reference.ps1 -Models gemma3,...` гоняет полную
  валидацию по чекпоинтам референса и кладёт JSON/логи в
  `results/tessera_progress/protocol_fullval_reference/<model>/seed_<seed>.json`
  (исходный `results/reference_5seeds/` не затрагивается).

## Текущие эксперименты

| exp_id | гипотеза / diff | статус | подробности |
|---|---|---|---|
| `01_vnorm_off` | `tessera` с `v_norm=false`: **4.32008 ± 0.00657**, побитово совпала с `qwen3` на всех 5 сидах; Δ к старой `tessera` −0.0934 ната | **готово (5/5)** | `01_vnorm_off/experiment.md` |
| `02_long_vnorm_off` | `tessera_long` с `v_norm=false`: **4.26181 ± 0.00745**, Δ к старому `tessera_long` −0.1046 ната; лучше `qwen3` и `qwen35` | **готово (5/5)** | `02_long_vnorm_off/experiment.md` |
| `03_shared_vnorm_off` | `tessera_shared` с `v_norm=false`: **4.28562 ± 0.01054**, Δ к старому `tessera_shared` −0.0706 ната; лучше `qwen3`/`qwen35`/`hybrid`, но хуже `tessera_long:v_norm=false` (4.2618) | **готово (5/5)** | `03_shared_vnorm_off/experiment.md` |
| `04_sandwich_norm` | `tessera:v_norm=false,sandwich_norm=true`: **4.26993 ± 0.01509**, Δ к родителю `01_vnorm_off` −0.0501 ната (5/5 сидов), +512 параметров; лучше `qwen3`/`qwen35` | **готово (5/5)** | `04_sandwich_norm/experiment.md` |
| `05_softcap` | `tessera:v_norm=false,attn_logit_softcapping=50,final_logit_softcapping=30`: **4.32340 ± 0.00570**, Δ к родителю **+0.0033** (хуже на всех 5 сидах) — отклонено | **готово (5/5), отклонено** | `05_softcap/experiment.md` |
| `06_local_window` | `tessera:v_norm=false,sliding_window=32,sliding_window_pattern=2`: **4.31979 ± 0.00318**, Δ к родителю −0.0003 (в пределах шума; 1 сид лучше / 4 хуже) — самостоятельного выигрыша нет, отложено до длинного контекста | **готово (5/5), нейтрально** | `06_local_window/experiment.md` |
| `07_tessera_6l` | `tessera:v_norm=false,n_layers=6`: **4.27730 ± 0.01128**, Δ к родителю −0.0428; чистые 6 слоёв — база для сравнения `long` (−0.0155) и `shared` (+0.0083) | **готово (5/5)** | `07_tessera_6l/experiment.md` |
| `08_long_sandwich` | `tessera_long:v_norm=false,sandwich_norm=true`: **4.19064 ± 0.01414**, Δ к родителю `02_long_vnorm_off` −0.0712 ната (5/5 сидов); лучший результат Tessera, лучше всех Qwen-референсов (qwen3 −0.1294, qwen35 −0.1073) | **готово (5/5)** | `08_long_sandwich/experiment.md` |
| `09_shared_sandwich` | `tessera_shared:v_norm=false,sandwich_norm=true`: **4.25758 ± 0.00991**, Δ к родителю `03_shared_vnorm_off` −0.0280 (5/5); лучше Qwen-референсов, но хуже `08_long_sandwich` (4.1906) | **готово (5/5)** | `09_shared_sandwich/experiment.md` |
| `10_wide_sandwich` | `tessera:v_norm=false,d_model=128,ffn_hidden=352,sandwich_norm=true` (870 784 параметров): **3.72303 ± 0.02796**, Δ к родителю `04_sandwich_norm` −0.5469; на равном бюджете совпал с `gemma2` (3.7304) и лучше `gemma1`/`gemma4`; хуже только `gemma3` (1.54M) | **готово (5/5)** | `10_wide_sandwich/experiment.md` |
| `11_wide_long_sandwich` | `tessera_long:v_norm=false,d_model=128,ffn_hidden=352,sandwich_norm=true` (1 240 582 параметра): **3.62877 ± 0.01489**, Δ к родителю `10_wide_sandwich` −0.0943; лучше `gemma2` на 0.1017, почти `gemma3` (+0.0402 при −19% параметров) | **готово (5/5)** | `11_wide_long_sandwich/experiment.md` |
| `12_wide_long_hd64` | `11` + `head_dim_override=64`: 1 535 878 параметров (как `gemma3` 1 535 872): **3.59115 ± 0.01068**, Δ к `gemma3` +0.0025 (статистическая ничья), Δ к `11` −0.0376; по acc/top-5/MRR чуть выше `gemma3` | **готово (5/5)** | `12_wide_long_hd64/experiment.md` |
| `13_protocol_clip5_wide_hd64` | `tessera_wide_hd64` с `grad_clip=5.0` (прочий протокол как у референса); родитель `12_wide_long_hd64`: **3.58885 ± 0.00234** (Δ −0.0023, 3/5 лучше; std упал 0.0107 → 0.0023), обрезка 97% → 0% шагов (2 события на 10 000), редкие пики до 11.3 проходят; устойчивость чемпиона к порогу клипа подтверждена | **готово (5/5)** | `13_protocol_clip5_wide_hd64/experiment.md` |
| `14_protocol_fullval_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0` + полная валидация (`eval_batches=-1`, 44 батча / 44 352 токена вместо 8 064); родитель `13`: **3.68477 ± 0.00413** против 3.58885 ± 0.00234 (Δ +0.0959). Обучение побитово совпало с `13`; вскрыто смещение 8-батчевой оценки: первые 8 из 44 батчей легче остальных | **готово (5/5)** | `14_protocol_fullval_wide_hd64/experiment.md` |
| `15_protocol_lr2e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=2e-4` (остальное как в `13`, `eval_batches=8`); родитель `13`: **3.78802 ± 0.00712** (Δ **+0.1992**, все 5 сидов хуже; ppl 44.17, `best_step=2000` у всех) — уменьшение lr на 2000 шагах недосыщает модель; `lr=3e-4` подтверждён как рабочий | **готово (5/5)** | `15_protocol_lr2e4_wide_hd64/experiment.md` |
| `16_protocol_steps4000_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=3e-4`, 4000 шагов, `eval_batches=8`; родитель `13`: **3.43367 ± 0.00664** (Δ **−0.1552**, 5/5 сидов; ppl 30.99, acc 30.97%, top-5 50.84%, BPB 2.0962; `best_step` 2600–3200, лёгкое переобучение к 4000). Полная валидация лучшего чекпоинта: **3.53987 ± 0.01452** против **3.68160 ± 0.01387** у `gemma3` (Δ −0.1417, 5/5 сидов) — чемпион уверенно превосходит `gemma3` | **готово (5/5)** | `16_protocol_steps4000_wide_hd64/experiment.md` |
| `17_budget_lr4e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=4e-4` (остальное как в `13`, 2000 шагов, `eval_batches=8`); родитель `13`: **3.49549 ± 0.00708** (Δ **−0.0934**, 5/5 сидов; ppl 32.97, acc 29.36%, top-5 49.53%, BPB 2.1339, ctx gain 0.1856; clip ~0%, `best_step=2000` у всех) — крупный устойчивый выигрыш | **готово (5/5)** | `17_budget_lr4e4_wide_hd64/experiment.md` |
| `18_budget_lr5e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=5e-4` (2000 шагов, `eval_batches=8`); родитель `17_budget_lr4e4_wide_hd64`: **3.44972 ± 0.00903** (Δ **−0.0458** к `17`, 5/5 сидов лучше; clip ~0.02%, `best_step=2000`, ppl 31.49, acc 29.58%, BPB 2.1060) — лучший результат на 2000 шагах; fullval **3.56012 ± 0.01283** (лучше gemma3 3.68160, но хуже 4000-шагового `16` 3.53987 на +0.0203) | 5/5 готов | `18_budget_lr5e4_wide_hd64/experiment.md` |
| `19_deepseek_mla` | `deepseek_mla` (MLA: латент K/V ранга 16 + decoupled RoPE 16, 1 535 968 параметров), базовый протокол 2000 шагов, `eval_batches=8`; 5 сидов: **3.71915 ± 0.01928** (ppl 41.24, acc 25.21%, top-5 45.85%, MRR 0.3553, BPB 2.2705, ctx 0.1229; 608.7 с) — хуже `gemma3`/`tessera`/`mistral_dense` на +0.119…+0.131 ната, но KV-кэш 49 152 Б | готово (5/5) | `19_deepseek_mla/experiment.md` |
| `20_deepseek_v2` | `deepseek_v2` (MLA + MoE 8 routed top-2 + 2 shared, softmax, aux-loss, 1 530 592 параметра), 5 сидов: **3.82123 ± 0.02217** (ppl 45.67, acc 23.37%, BPB 2.3328; 671.1 с) — MoE при tiny-бюджете хуже чистой MLA на +0.1021 ната | готово (5/5) | `20_deepseek_v2/experiment.md` |
| `21_deepseek_v3` | `deepseek_v3` (MLA + MoE 8 routed top-2 + 1 shared, sigmoid, routed_scale=2.5, aux-loss-free bias, MTP, 1 538 320 параметров), 5 сидов: **3.83068 ± 0.01713** (ppl 46.10, acc 23.46%, BPB 2.3385; 680.5 с) — не лучше V2 (+0.0094 ната), хуже MLA на +0.1115 | готово (5/5) | `21_deepseek_v3/experiment.md` |
| `22_mistral_dense` | `mistral_dense` (Mistral 7B-style dense, GQA 4/2, untied embeddings, 1 535 616 параметров), 5 сидов: **3.60041 ± 0.01718** (ppl 36.62, acc 26.80%, top-5 47.27%, MRR 0.3706, BPB 2.1980, ctx 0.1551; 429.4 с) — в пределах ~+0.01 ната от `gemma3`/`tessera_wide_hd64`, лучшая из новых архитектур | готово (5/5) | `22_mistral_dense/experiment.md` |
| `23_budget_wd005_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=5e-4`, **`weight_decay=0.05`**; скрининг 1234–1235: **3.46534 ± 0.01327** (Δ +0.0165 к `18` на тех же сидах, оба сида хуже; clip 0) — `wd=0.1` лучше, в 5 сидов не добираем | скрининг 2/2 (не прошёл) | `23_budget_wd005_wide_hd64/experiment.md` |
| `24_budget_wd02_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, `lr=5e-4`, **`weight_decay=0.2`**; скрининг 1234–1235: **3.46450 ± 0.00971** (Δ +0.0157 к `18`, оба сида хуже; clip 0) — `wd=0.1` лучше, в 5 сидов не добираем | скрининг 2/2 (не прошёл) | `24_budget_wd02_wide_hd64/experiment.md` |
| `25_budget_lr6e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, **`lr=6e-4`**, weight_decay=0.1; 5 сидов: **3.42951 ± 0.01424** (Δ −0.0202 к `18`, 4/5 сидов лучше; ppl 30.86, acc 30.14%, BPB 2.0936; clip 0, grad_norm 1.88) | готово (5/5) | `25_budget_lr6e4_wide_hd64/experiment.md` |
| `26_budget_lr7e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, **`lr=7e-4`**; 5 сидов: **3.41329 ± 0.00862** (Δ **−0.0364** к `18` и −0.0162 к `25`, 5/5 сидов лучше обоих; ppl 30.37, acc 29.91%, PBV 2.0837; clip 0, grad_norm 1.69); fullval **3.53535 ± 0.00758** — чуть лучше `16` (3.53987, Δ −0.0045) и `gemma3`/`14` (Δ −0.146…−0.149) | готово (5/5, новый чемпион на 2000 шагах) | `26_budget_lr7e4_wide_hd64/experiment.md` |
| `27_budget_lr8e4_wide_hd64` | `tessera_wide_hd64`, `grad_clip=5.0`, **`lr=8e-4`**; 5 сидов: **3.41937 ± 0.00963** (Δ −0.0304 к `18`, но Δ **+0.0061** к `26`: 26 лучше на 4/5 сидов; clip 0.01%, grad_norm 1.55, update_ratio 0.00239) — оптимум подтверждён на `lr=7e-4` (`26`) | готово (5/5) | `27_budget_lr8e4_wide_hd64/experiment.md` |
| `32_geglu_wide_hd64` | `tessera_wide_hd64:ffn=geglu` (GeGLU вместо SwiGLU, 1 535 878 параметров), `lr=7e-4`, clip5; скрининг 1234–1235: **3.41713 ± 0.00178** (Δ −0.0047 к `26` на тех же сидах — ничья/шум; clip 0) | скрининг 2/2 (ничья), в 5 не добираем | `32_geglu_wide_hd64/experiment.md` |
| `29_gqa4_wide_hd64` | `tessera_wide_hd64:n_kv_heads=4,ffn_hidden=267` (GQA 4 KV-головы, 1 536 646 параметров, KV-кэш 786 КБ), `lr=7e-4`, clip5; скрининг 1234–1235: **3.42166 ± 0.00742** (Δ −0.0002 к `26` — ничья, один сид лучше, другой хуже) | скрининг 2/2 (ничья, не прошёл) | `29_gqa4_wide_hd64/experiment.md` |
| `28_budget_4l_wide_hd64` | `tessera_4l_wide_hd64` (4 слоя, `ffn=657`, 1 536 132), `lr=7e-4`, clip5; 5 сидов: **3.39715 ± 0.00741** (Δ −0.0161 к `26`, 4/5 сидов лучше; ppl 29.88, acc 30.31%, BPB 2.0739, 549.7 с); fullval **3.50542 ± 0.01000** — новый чемпион (лучше `26` на −0.0299, `31` на −0.0189, `16` 3.53987, `gemma3` 3.68160; 5/5 сидов) | готово (5/5, чемпион на 2000 шагах по fullval) | `28_budget_4l_wide_hd64/experiment.md` |
| `28_budget_8l_wide_hd64` | `tessera_8l_wide_hd64` (8 слоёв, `ffn=200`, 1 537 160); скрининг 1234–1235: **3.44222 ± 0.01805** (Δ +0.0204 к `26`, оба сида хуже) — глубина не окупила потерю ширины | скрининг 2/2 (не прошёл) | `28_budget_8l_wide_hd64/experiment.md` |
| `30_budget_wide_shared` | `tessera_wide_shared` (1 534 918; 3 shared-слоя, rank4, ffn=393); скрининг 1234–1235: **3.43852 ± 0.02742** (Δ +0.0167 к `26`, разброс) | скрининг 2/2 (не прошёл) | `30_budget_wide_shared/experiment.md` |
| `31_budget_wide_hybrid` | `tessera_wide_hybrid` (1 534 712; 8 слоёв, GDN 3:1, ffn=329); 5 сидов: **3.38994 ± 0.01063** (Δ **−0.0234** к `26`, 5/5 сидов лучше; ppl 29.66, acc 30.68%, top-5 50.85%, MRR 0.4070, BPB 2.0695; clip 0; 659.8 с); fullval **3.52436 ± 0.00602** (второй: лучше `26` на −0.0110, но хуже `28_4l` на +0.0189) — лучший по 8-батчевой оценке | готово (5/5) | `31_budget_wide_hybrid/experiment.md` |
| `34_mistral_tied` | `mistral_dense_tied` (tied embeddings + `ffn_hidden=353`, 1 535 872 параметра), протокол как у `22`; скрининг 1234–1235: **3.67234 ± 0.01348** (Δ **+0.0738** к `22_mistral_dense` на тех же сидах, оба хуже; ppl ~39.3) — tied не окупается | скрининг 2/2 (не прошёл) | `34_mistral_tied/experiment.md` |
| `35_lowrank_emb_r64_4l` | `tessera_4l_wide_hd64:embedding_rank=64,ffn_hidden=694` (1 535 620, факторизованные tied-эмбеддинги), `lr=7e-4`, clip5; скрининг 1234–1235: **3.46164 ± 0.01157** (Δ **+0.0702** к `28_4l`, оба хуже; ppl 31.87, update_ratio 0.00077) | скрининг 2/2 (не прошёл) | `35_lowrank_emb_r64_4l/experiment.md` |
| `36_lowrank_emb_r32_4l` | `tessera_4l_wide_hd64:embedding_rank=32,ffn_hidden=718` (1 535 620, r=32), `lr=7e-4`, clip5; скрининг 1234–1235: **3.54660 ± 0.00147** (Δ **+0.1552** к `28_4l`, оба хуже; ppl 34.70, update_ratio 0.00062) | скрининг 2/2 (не прошёл) | `36_lowrank_emb_r32_4l/experiment.md` |
| `37_cross_layer_memory_bus` | `tessera_4l_wide_hd64:ffn_hidden=649,cross_memory_rank=32,cross_memory_source_layer=1,cross_memory_target_layer=3` (1 536 133), `lr=7e-4`, clip5; скрининг 1234–1235: **3.39397 ± 0.02237** (Δ +0.0026 к `28_4l` — ничья/чуть хуже, один сид лучше, другой хуже; acc 30.52%, BPB 2.0719, update_ratio 0.00384) | скрининг 2/2 (ничья, не прошёл) | `37_cross_layer_memory_bus/experiment.md` |
| `38_event_memory` | `tessera_4l_wide_hd64:ffn_hidden=652,event_memory_rank=16,event_memory_layer=1` (1 536 645), `lr=7e-4`, clip5; скрининг 1234–1235: **3.40194 ± 0.01289** (Δ +0.0105 к `28_4l`, оба сида хуже; ppl 30.02, BPB 2.0768, update_ratio 0.00369) | скрининг 2/2 (не прошёл) | `38_event_memory/experiment.md` |
| `39_hierarchical_segmentation` | `tessera_4l_wide_hd64:ffn_hidden=654,segment_rank=16,segment_layer=1` (1 535 879), `lr=7e-4`, clip5; скрининг 1234–1235: **3.40726 ± 0.00103** (Δ +0.0159 к `28_4l`, оба сида хуже; ppl 30.18, BPB 2.0801, update_ratio 0.00306) | скрининг 2/2 (не прошёл) | `39_hierarchical_segmentation/experiment.md` |
| `40_quantized_embeddings` | `QuantizedEmbedding` (int8/int4 per-row, `src/nn/quantized_embedding.*`): инженерное хранение таблицы для inference/export; для таблицы 1024×128 int8 135 168 Б / int4 69 632 Б против 524 288 Б fp32; 2000-шаговый прогон не требуется | готово (утилита + тесты, Model 40/40) | `40_quantized_embeddings/experiment.md` |
| `41_phasor_attention` | `tessera_4l_wide_hd64:ffn_hidden=646,phasor_rank=16,phasor_layer=1` (1 535 621), `lr=7e-4`, clip5; скрининг 1234–1235: **3.39708 ± 0.02317** (Δ +0.0057 к `28_4l` — ничья/чуть хуже, высокий разброс; acc 30.57%, BPB 2.0739, update_ratio 0.00378) | скрининг 2/2 (не прошёл) | `41_phasor_attention/experiment.md` |
| `42_context_to_weights` | `tessera_4l_wide_hd64:ffn_hidden=652,hyper_rank=16,hyper_layer=1` (1 536 645), `lr=7e-4`, clip5; скрининг 1234–1235: **3.40316 ± 0.01222** (Δ +0.0118 к `28_4l`, оба сида хуже; ppl 30.06, BPB 2.0776, update_ratio 0.00360) | скрининг 2/2 (не прошёл) | `42_context_to_weights/experiment.md` |
| `43_latent_branching` | `tessera_4l_wide_hd64:ffn_hidden=654,branch_count=4,branch_rank=8,branch_layer=1` (1 536 718), `lr=7e-4`, clip5; скрининг 1234–1235: **3.40004 ± 0.00036** (Δ +0.0086 к `28_4l`, оба сида хуже; ppl 29.97, BPB 2.0757, update_ratio 0.00311) | скрининг 2/2 (не прошёл) | `43_latent_branching/experiment.md` |
| `44_register_file` | `tessera_4l_wide_hd64:ffn_hidden=655,register_count=4,register_rank=8,register_layer=1` (1 535 621), `lr=7e-4`, clip5; скрининг 1234–1235: **3.39822 ± 0.01767** (Δ +0.0068 к `28_4l` — ничья/чуть хуже, высокий разброс; acc 30.28%, BPB 2.0745, update_ratio 0.00372) | скрининг 2/2 (не прошёл) | `44_register_file/experiment.md` |
| `45_cpc_aux` | `tessera_4l_wide_hd64:cpc_weight=0.1` (1 536 132), `lr=7e-4`, clip5; InfoNCE между `h_t` и `h_{t+4}` (T=0.1, negatives — позиции той же последовательности, stop-gradient target), чекпоинт v23; скрининг 1234–1235: **3.39715 ± 0.01850** (Δ +0.0057 к `28_4l` — ничья/чуть хуже, высокий разброс; BPB 2.0739, update_ratio 0.002275) | скрининг 2/2 (не прошёл) | `45_cpc_aux/experiment.md` |
| `46_kwta_ffn` | `tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8` (1 535 620), `lr=7e-4`, clip5; sparse dictionary FFN (hard top-k + STE), словарь 985×8, чекпоинт v23; скрининг 1234–1235: **3.49772 ± 0.02490** (Δ +0.1063 к `28_4l` — оба сида хуже; ppl 33.05, acc 28.22%, BPB 2.1353, update_ratio ~0.00025) | скрининг 2/2 (не прошёл) | `46_kwta_ffn/experiment.md` |
| `47_signed_event_memory` | `tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,event_memory_inhibitory=1,event_memory_lambda=1.0` (1 536 133), `lr=7e-4`, clip5; два банка (event + inhibitory), signed read, общий query/out, чекпоинт v23; скрининг 1234–1235: **3.39287 ± 0.01564** (Δ +0.0015 к `28_4l` — ничья/чуть хуже, разброс выше; BPB 2.0713, acc 30.05%, update_ratio 0.00381) | скрининг 2/2 (не прошёл) | `47_signed_event_memory/experiment.md` |
| `48_predictive_error_residual` | `tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2` (1 535 620), `lr=7e-4`, clip5; delta-слой `p=P_l(h)`, `e=h-p`, `h'=p+Block(e)`, token-wise rank 16 на слое 2, чекпоинт v23; скрининг 1234–1235: **3.39897 ± 0.01739** (Δ +0.0076 к `28_4l` — ничья/хуже; BPB 2.0750, context gain 0.1649, update_ratio 0.00380) | скрининг 2/2 (не прошёл) | `48_predictive_error_residual/experiment.md` |
| `49_ortho_frames` | `tessera_4l_ortho` (`ffn_hidden=656,ortho_rank=6,ortho_layers={1,2}`, 1 536 132), `lr=7e-4`, clip5; Householder-фреймы перед блоком (слои 1–2), token-wise, чекпоинт v23; скрининг 1234–1235: **3.39710 ± 0.00110** (Δ +0.0057 к `28_4l` — оба сида хуже; BPB 2.0739, acc 30.31%, update_ratio 0.00111) | скрининг 2/2 (не прошёл) | `49_ortho_frames/experiment.md` |
| `50_multiscale_ema` | `tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1` (1 536 132), `lr=7e-4`, clip5; 4 группы часов, `α=sigmoid(θ)`, low-rank чтение `W s_t`, состояние в `KvCache`, чекпоинт v23; скрининг 1234–1235: **3.39671 ± 0.01922** (Δ +0.0053 к `28_4l` — ничья/чуть хуже, 1 лучше/1 хуже; BPB 2.0736, acc 30.43%, update_ratio 0.002273) | скрининг 2/2 (не прошёл) | `50_multiscale_ema/experiment.md` |
| `51_adaptive_latent_lookahead` | `tessera_4l_wide_hd64_lookahead` (`ffn_hidden=654,lookahead_steps=2,lookahead_rank=17,lookahead_layer=1`, 1 536 005), `lr=7e-4`, clip5; shared low-rank residual (`W_down→SiLU→W_up`) + per-token sigmoid gate, K=2, чекпоинт v23; скрининг 1234–1235: **3.40130 ± 0.00291** (Δ +0.0099 к `28_4l` — оба сида хуже; BPB 2.0764, context gain 0.1578, update_ratio 0.00344; gate активен ~11%) | скрининг 2/2 (не прошёл) | `51_adaptive_latent_lookahead/experiment.md` |
| `52_write_protect_scratchpad` | `tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1` (1 536 132), `lr=7e-4`, clip5; read-before-write, write-protect, keep/overwrite/erase, состояние в `KvCache`, чекпоинт v23; скрининг 1234–1235: **3.39903 ± 0.00231** (Δ +0.0076 к `28_4l` — оба сида хуже; BPB 2.0750, acc 30.21%, update_ratio 0.00329) | скрининг 2/2 (не прошёл) | `52_write_protect_scratchpad/experiment.md` |
| `53_anti_experts` | `tessera_4l_wide_hd64_anti` (1 536 132; 2 routed top-2 + 1 shared + 1 anti, ширина 164, `moe_anti_scale=0.5`, sigmoid-гейты), `lr=7e-4`, clip5; anti-router + anti-эксперт, чекпоинт v23; скрининг 1234–1235: **3.39678 ± 0.00383** (Δ +0.0054 к `28_4l` — оба сида хуже; BPB 2.0737, context gain 0.1811, update_ratio 0.00414) | скрининг 2/2 (не прошёл) | `53_anti_experts/experiment.md` |
| `54_divisive_normalization` | `tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3` (1 535 116), `lr=7e-4`, clip5; взвешенная L2-делительная нормализация (`w=softmax(channel_logits)`, `σ=softplus`, `gain=exp`) на attention+MLP слоёв 1–2, чекпоинт v23; скрининг 1234–1235: **3.39322 ± 0.01149** (Δ +0.0018 к `28_4l` — ничья/в пределах шума; BPB 2.0715, context gain 0.1649, update_ratio 0.00232) | скрининг 2/2 (ничья, не прошёл) | `54_divisive_normalization/experiment.md` |
| `55_adaptive_attention_temperature` | `tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true` (1 536 132), `lr=7e-4`, clip5; per-query `τ=exp(tanh_softcap(hW,2))` на слоях 1–3, ограничение `(e^-2,e^2)`, чекпоинт v23; скрининг 1234–1235: **3.39941 ± 0.00042** (Δ +0.0080 к `28_4l` — оба сида хуже; BPB 2.0753, context gain 0.1751, update_ratio 0.00377; τ≈1.14–1.31) | скрининг 2/2 (не прошёл) | `55_adaptive_attention_temperature/experiment.md` |
| `56_sleep_replay` | `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22, 1 536 132), `lr=7e-4`, clip5; training-time replay: buffer=64, every=8, alpha=0.5, decay=0.99 (env), 250 replay-шагов (12.5%), покрытие токенов ~0.79; скрининг 1234–1235: **3.39995 ± 0.02300** (Δ +0.0085 к `28_4l` — 1 сид хуже/1 лучше; BPB 2.0756, context gain 0.1952) | скрининг 2/2 (ничья/хуже, не прошёл) | `56_sleep_replay/experiment.md` |
| `57_homeostatic_synaptic_scaling` | `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22, 1 536 132), `lr=7e-4`, clip5; training-time optimizer homeostasis: per-row EMA `mean(g²)`, `wd_mult`/`lr_mult` (env), 7 236 строк / 1 533 440 параметров; скрининг 1234–1235: **3.39754 ± 0.02116** (Δ +0.0061 к `28_4l` — 1 сид хуже/1 лучше; BPB 2.0741, context gain 0.1814; activity cv ↓ к ~1.10) | скрининг 2/2 (ничья/чуть хуже, не прошёл) | `57_homeostatic_synaptic_scaling/experiment.md` |
| `58_natural_gradient` | `tessera_4l_wide_hd64` без изменения модели/чекпоинта (v22, 1 536 132), `lr=7e-4`, clip5; training-time Muon-подобный спектральный preconditioner (28 матриц / 1 402 368 параметров, ns_steps=3, RMS=1, clamp ±8, AdamW-fallback; env); скрининг 1234–1235: **3.38297 ± 0.01774** (Δ **−0.0085** к `28_4l` — 1234 ничья, 1235 лучше; BPB 2.0652, acc 30.80%, context gain 0.1747; NG ~+104 с) | скрининг 2/2 (слабый положительный сигнал/ничья с высокой дисперсией; 5 сидов не запускались) | `58_natural_gradient/experiment.md` |
| `59_wavelet_lifting` | `tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1` (1 536 132), `lr=7e-4`, clip5; causal multi-resolution lifting (predict/update low-rank rank 8, 3 уровня, обратимый, `KvCache` +3072 Б), чекпоинт v23; скрининг 1234–1235 (seq64-пилот): **3.39962 ± 0.01948** (Δ +0.0082 к `28_4l` — 1234 хуже/1235 на уровне; BPB 2.0754, context gain 0.1858) | скрининг 2/2 (хуже/ничья на seq64; длинный контекст не запускался) | `59_wavelet_lifting/experiment.md` |
| `60_morphogen_field` | `tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59` (1 536 129), `lr=7e-4`, clip5; causal reaction-diffusion поле (`D∇²m+f(m,h)`, 2 шага, `KvCache` +64 Б), чекпоинт v23; скрининг 1234–1235 (seq64-пилот): **3.39661 ± 0.01352** (Δ +0.0052 к `28_4l` — 1234 хуже/1235 ничья; BPB 2.0736, context gain 0.1697) | скрининг 2/2 (хуже/ничья на seq64; длинный контекст не запускался) | `60_morphogen_field/experiment.md` |
| `61_neuromodulation` | `tessera_4l_wide_hd64:ffn_hidden=655,nm_rank=4,nm_layer_mask=15,nm_beta=0.8` (1 535 620), `lr=7e-4`, clip5; causal `m_t=βm_{t-1}+(1−β)tanh(W_in h_t)`, gain `1+tanh(W_l m_t)` на слоях 0–3, `KvCache` +16 Б, чекпоинт v23; скрининг 1234–1235: **3.39978 ± 0.02449** (Δ +0.0084 к `28_4l` — 1234 хуже/1235 лучше; BPB 2.0755, context gain 0.1880) | скрининг 2/2 (ничья/хуже, не прошёл) | `61_neuromodulation/experiment.md` |
| `62_developmental_pruning` | `tessera_4l_wide_hd64` финал (1 536 132, v22); training-time overgrowth `ffn_hidden=700` (1 602 180) 1000 шагов → magnitude-прунинг 172 нейронов → 657 + 1000 шагов finetune, env; скрининг 1234–1235: **3.40497 ± 0.01335** (Δ +0.0136 к `28_4l` — оба сида хуже; BPB 2.0787, context gain 0.1710) | скрининг 2/2 (хуже, не прошёл) | `62_developmental_pruning/experiment.md` |
| `63_hamiltonian_residual` | `tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1` (1 536 070), `lr=7e-4`, clip5; symplectic leapfrog `(q,p)` с low-rank `V(q)=0.5||qA||²`, 2 шага, residual-gate, чекпоинт v23; скрининг 1234–1235: **3.38853 ± 0.00617** (Δ −0.0029 к `28_4l` — оба сида чуть лучше; BPB 2.0686, context gain 0.1711) | скрининг 2/2 (слабый сигнал/ничья в шуме; 5 сидов не запускались) | `63_hamiltonian_residual/experiment.md` |
| `64_predictive_coding_equilibrium` | `tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2` (1 535 989), `lr=7e-4`, clip5; 2 латентных уровня `z1,z2`, error-нейроны, precision, K=2 релаксации, residual-гейт, token-wise, чекпоинт v23; скрининг 1234–1235: **3.39838 ± 0.01903** (Δ +0.0070 к `28_4l` — 1234 хуже/1235 лучше; BPB 2.0746, context gain 0.1924) | скрининг 2/2 (ничья/хуже, не прошёл) | `64_predictive_coding_equilibrium/experiment.md` |
| `77_pure_ssm_stack` | `tessera_4l_pure_gdn` (1 535 696), `lr=7e-4`, clip5; 4 слоя, все Gated DeltaNet, ни одного softmax-attention, QKVO-бюджет → FFN (`ffn_hidden=858`), состояние GDN 12.8 КБ вместо KV-кэша 114.7 КБ, чекпоинт v22; скрининг 1234–1235: **3.42962 ± 0.00216** (Δ +0.0382 к `28_4l` — оба сида хуже; BPB 2.0937, context gain 0.1565; ~10% быстрее) | скрининг 2/2 (хуже, не прошёл; чистый SSM проигрывает гибриду `31`) | `77_pure_ssm_stack/experiment.md` |
| `65_kfac_natural_gradient` | `tessera_4l_wide_hd64` + env `LLM_KFAC=1` (28 матриц QKVO/FFN, `A⊗G` EMA 0.9, демпфинг 0.05, инверсии раз в 50, momentum 0.9, RMS-нормировка, клэмп ±8; embedding/нормы — AdamW), чекпоинт v22; скрининг 1234–1235: **3.46914 ± 0.01530** (Δ +0.0777 к `28_4l` — оба сида хуже; на 400/800 лучше базы, к 1200 сходятся, к 2000 хуже из-за переобучения; BPB 2.1178, overfit gap 0.577/0.726) | скрининг 2/2 (хуже, не прошёл; ускоряет оптимизацию, но усиливает переобучение) | `65_kfac_natural_gradient/experiment.md` |
| `67_polyak_ema_selfdistill` | `tessera_4l_wide_hd64` + env `LLM_EMA=1` (β=0.995, warmup, финальный eval/чекпоинт на `θ̄`, v22, 0 параметров), `lr=7e-4`, clip5; **5 сидов 1234–1238**: **3.38764 ± 0.00892** против `28_4l` 3.39715 ± 0.00741 (Δ **−0.00950**, 5/5 сидов лучше, paired t=−11.75); **fullval 3.49628 ± 0.01109** против 3.50542 ± 0.01000 (Δ −0.00914, 5/5); BPB 2.06808, MRR 0.40567, acc 30.57% | **новый чемпион** (5 сидов + fullval, устойчиво) | `67_polyak_ema_selfdistill/experiment.md` |
| `74_unified_associative_memory` | `tessera_4l_wide_hd64:uam_slots=986` (1 535 624), `lr=7e-4`, clip5; один блок = один softmax по {прошлые токены ∪ 986 слотов `uam_key/uam_value`}, FFN удалён, `uam_slot_bias`, чекпоинт v23; скрининг 1234–1235: **3.64537 ± 0.04533** (Δ +0.254 к `28_4l` — оба сида хуже; BPB 2.2254, MRR 0.3642, ~2.1× медленнее) | скрининг 2/2 (хуже, не прошёл) | `74_unified_associative_memory/experiment.md` |
| `76_iterated_single_block` | `tessera_4l_wide_hd64:tie=2,ffn_hidden=1571` (1 535 618), `lr=7e-4`, clip5; weight tying 2×2 (слои 0,2 → A; 1,3 → B), чекпоинт v23; скрининг 1234–1235: **3.44374 ± 0.02934** (Δ +0.0523 к `28_4l` — оба сида хуже; BPB 2.1023, ~1.39× медленнее) | скрининг 2/2 (хуже, не прошёл) | `76_iterated_single_block/experiment.md` |
| `69_multi_token_prediction` | `tessera_4l_wide_hd64` + env `LLM_MTP=1` (λ₂=0.3, λ₃=0.1, linear decay), tied-голова, 0 новых параметров, v22; скрининг 1234–1235: **3.42769 ± 0.00277** (Δ +0.0363 к `28_4l` — оба сида хуже; BPB 2.0925, aux CE₂ 6.005, CE₃ 6.730) | скрининг 2/2 (хуже, не прошёл) | `69_multi_token_prediction/experiment.md` |
| `68_loss_importance_sampling` | `tessera_4l_wide_hd64` + env `LLM_IS=1` (6428 блоков×64, EMA потерь 0.99, warmup 300, α=1.0, mix=0.5, self-normalized веса), модель/v22 без изменений; скрининг 1234–1235: **3.42709 ± 0.01972** (Δ +0.0357 к `28_4l` — оба сида хуже; BPB 2.0922, ESS 6346/6428) | скрининг 2/2 (хуже, не прошёл) | `68_loss_importance_sampling/experiment.md` |
| `70_spectral_ppmi_init` | `tessera_4l_wide_hd64` + env `LLM_EMB_INIT` (PPMI W=8, top-128 SVD `U·Σ^0.5`, train-only, RMS=0.02, `emb_init_ppmi.bin`), модель/v22 без изменений; **5 сидов 1234–1238**: **3.38015 ± 0.00583** против `28_4l` 3.39715 ± 0.00741 (Δ **−0.01699**, 5/5 сидов лучше, paired t=−3.27); **fullval 3.49207 ± 0.01203** против 3.50542 ± 0.01000 (Δ −0.01335, 4/5); BPB 2.06351, MRR 0.40665, acc 30.50% | **новый чемпион** (5 сидов + fullval; лучше `67`) | `70_spectral_ppmi_init/experiment.md` |
| `71_hierarchical_softmax_spectral` | `tessera_4l_wide_hd64:hier_head=1` (1 536 132, 0 новых параметров), `lr=7e-4`, clip5; Ward-дерево по PPMI (1024 листа, mean depth 11.52), прототипы узлов = mean tied-эмбеддингов поддерева, чекпоинт v23; скрининг 1234–1235: **5.28662 ± 0.02951** (Δ +1.895 к `28_4l` — оба сида хуже; ppl 197.7, train loss 5.03–5.13) | скрининг 2/2 (сильно хуже, не прошёл) | `71_hierarchical_softmax_spectral/experiment.md` |
| `66_gauge_fixing` | `tessera_4l_wide_hd64` + env `LLM_GAUGE=1` (1D up/down gauge: `up_j←up_j/‖up_j‖`, `down_j←down_j·‖up_j‖` после шага, моменты AdamW не пересчитываются), 0 параметров, v22; скрининг 1234–1235: **3.40852 ± 0.00842** (Δ +0.0171 к `28_4l` — оба сида хуже; BPB 2.0808, clip 9/9) | скрининг 2/2 (хуже, не прошёл) | `66_gauge_fixing/experiment.md` |
| `75_attention_repulsion` | `tessera_4l_wide_hd64:attn_repulsion=0.2` (1 536 132), `lr=7e-4`, clip5; межслойное отталкивание `logits_l=scale·QKᵀ−λ·w_{l−1}` (слои 1–2, stateless), чекпоинт v23; скрининг 1234–1235: **3.39386 ± 0.00401** (Δ +0.00245 к `28_4l` — оба сида хуже; context gain 0.1780) | скрининг 2/2 (ничья/чуть хуже, не прошёл) | `75_attention_repulsion/experiment.md` |
| `79_riemannian_head` | `tessera_4l_wide_hd64:riemann_rank=16,ffn_hidden=646` (1 523 348), `lr=7e-4`, clip5; голова с контекстной метрикой `ΔM(h)=U diag(g(h)) Uᵀ`, `logits'=logits−½·Σ g_j z_j²`, чекпоинт v23; скрининг 1234–1235: **3.44521 ± 0.00308** (Δ +0.0538 к `28_4l` — оба сида хуже; BPB 2.1032) | скрининг 2/2 (хуже, не прошёл) | `79_riemannian_head/experiment.md` |
| `73_attention_window_realloc` | `tessera_4l_wide_hd64_gfirst` (1 536 132, 0 параметров): глобальный слой первым (`layer_sliding={0,1,1,1}`, theta/partial RoPE на слое 0), v22; скрининг 1234–1235: **3.41696 ± 0.01058** (Δ +0.0256 к `28_4l` — оба сида хуже; BPB 2.0860, context gain 0.1885) | скрининг 2/2 (хуже, не прошёл) | `73_attention_window_realloc/experiment.md` |
| `72_lowrank_tied_head_to_ffn` | `tessera_4l_wide_hd64:emb_rank=96,ffn_hidden=670` (1 535 620, v23): tied `W=U·V` (1024×96 + 96×128) → ffn +13; PPMI top-96 энергия 59.4%, обученные эмбеддинги top-96 98.95%; скрининг 1234–1235: **3.46829 ± 0.02521** (Δ +0.0769 к `28_4l` — оба сида хуже; BPB 2.1173, MRR 0.3951) | скрининг 2/2 (хуже, не прошёл) | `72_lowrank_tied_head_to_ffn/experiment.md` |
| `83_sketch_second_order_attention` | `tessera_4l_wide_hd64:attn_quad=0.1` (1 536 132, 0 параметров), `lr=7e-4`, clip5; `logits=z+λz²` (полиномиальное ядро степени 2 в логитах, v23); скрининг 1234–1235: **3.40317 ± 0.01546** (Δ +0.0118 к `28_4l` — оба сида хуже; BPB 2.0776, энтропия внимания 0.29–0.62) | скрининг 2/2 (хуже, не прошёл) | `83_sketch_second_order_attention/experiment.md` |
| `84_embedding_no_wd` | `tessera_4l_wide_hd64` + env `LLM_NO_WD_EMB=1` (исключение tied `token_embedding` 131 072 параметров из decoupled wd; моменты/шаг без изменений), v22; скрининг 1234–1235: **3.39089 ± 0.01530** (Δ −0.0005 к `28_4l` — в шуме: 1234 +0.0064, 1235 −0.0075; BPB 2.0701, context gain 0.1830) | скрининг 2/2 (нейтрально, не прошёл) | `84_embedding_no_wd/experiment.md` |
| `85_layer_order_2l2g` | `tessera_4l_wide_hd64_2l2g` (1 536 132, 0 параметров): `layer_sliding={1,1,0,0}`, слои 2–3 глобальные (theta 1e6/partial 8), v22; скрининг 1234–1235: **3.41364 ± 0.02663** (Δ +0.0222 к `28_4l` — оба сида хуже; BPB 2.0840, context gain 0.1897) | скрининг 2/2 (хуже, не прошёл) | `85_layer_order_2l2g/experiment.md` |
| `86_small_dropout` | `tessera_4l_wide_hd64` + `dropout=0.05` (существующий dropout: post-attention + post-MLP после sandwich-норм; инвертированный, rng на шаг), 1 536 132, v22, код не менялся; скрининг 1234–1235: **3.41686 ± 0.00911** (Δ +0.0254 к `28_4l` — оба сида хуже; overfit gap 0.212/0.372 против 0.317/0.491) | скрининг 2/2 (хуже, не прошёл) | `86_small_dropout/experiment.md` |
| `87_combined_70_67` | `tessera_4l_wide_hd64` + env `LLM_EMB_INIT=...emb_init_ppmi.bin` + `LLM_EMA=1 LLM_EMA_BETA=0.995 LLM_EMA_START=0` (комбинация 70+67; ветка `mech/87-combined-70-67` = main + cherry-pick 67 и 70), 1 536 132, v22; **5 сидов 1234–1238**: **3.36816 ± 0.00619** против `28_4l` 3.39715 ± 0.00741 (Δ **−0.02899**, 5/5, t=−6.14); **fullval 3.47965 ± 0.01241** против 3.50542 ± 0.01000 (Δ −0.02577, 5/5); сверх-аддитивно (ожидание 3.37065/3.48293); BPB 2.05619, MRR 0.40882, acc 30.87% | **новый чемпион** (70+67) | `87_combined_70_67/experiment.md` |
| `88_qwen35_ppmi` (перенос 70 на qwen35) | `qwen35` (229 948; d_model=64, 3 GDN + 1 full, tied) + env `LLM_EMB_INIT=...emb_init_ppmi_r64.bin` (PPMI/SVD r64, 1024×64, RMS=0.02), ветка `mech/88-qwen35-ema-ppmi`; **5 сидов 1234–1238**: **3.76110 ± 0.02840** против matched control 3.79288 ± 0.02186 (Δ **−0.03178**, 5/5, t≈−5.0); **fullval 3.85658 ± 0.01518** против 3.88230 ± 0.01030 (Δ −0.02572, 5/5, t=−7.97); EMA (67) на qwen35 хуже (+0.00875), both хуже PPMI | **позитив: 70 переносится**, 67 — нет | `88_qwen35/experiment.md` |
| `89_gemma3` (перенос 70/67 на gemma3) | `gemma3` (1 535 872; d_model=128, 6 слоёв, head_dim 64, qk_norm, softcap, tied) + ветка `mech/89-gemma3-ema-ppmi`; matched control (протокол reference — lr 0.0003/clip1; скрининг 7e-4/clip5): 5 сидов control 3.40398 ± 0.01507; **EMA** 3.39762 (−0.00636, 5/5), fullval 3.51297 (−0.00745); **PPMI-init** 3.37601 (−0.02797), fullval 3.49264; **both** **3.36602 ± 0.01193** (Δ **−0.03796**, 5/5, t=−3.39), **fullval 3.48318 ± 0.01495** (Δ −0.03724, 5/5) | **позитив: оба механизма переносятся**, лучший — both | `89_gemma3/experiment.md` |
| `90_gemma4` (перенос 70/67 на gemma4) | `gemma4` (863 754; d_model=64, 10 слоёв, PLE, shared KV, tied) + ветка `mech/90-gemma4-ema-ppmi`; matched control (протокол reference — lr 0.0003/clip1; скрининг 7e-4/clip5): 5 сидов control 3.55903 ± 0.01585; EMA — хуже (+0.0053, 0/2); **PPMI-init** `emb_init_ppmi_r64.bin`: 3.52722 ± 0.01726 (Δ −0.03181, 5/5, t=−3.90), fullval 3.62673 (Δ −0.03165, 5/5); both 3.52800 (Δ −0.03103) — вклад EMA в шуме | **позитив: 70 переносится**, 67 — нет | `90_gemma4/experiment.md` |
| `91_gemma4_wide` (честный gemma4) | пресет `gemma4_wide` (1 536 130; d_model=112, 10 слоёв, per-layer ffn 160/320, head_dim 16/24, PLE 32, shared KV 5, v_norm, layer_output_scale, partial RoPE, softcap 30; ветка `mech/91-gemma4-wide`, `3f14682`); reference-протокол (lr=0.0003, clip=1, warmup=101), 5 сидов: **3.71165 ± 0.02022** против `gemma4` 4.03292 (Δ −0.32127, 5/5) и `gemma3` 3.58861 (Δ +0.12304, 0/5); **fullval 3.79635 ± 0.01796** против `gemma4` 4.08327 и `gemma3` 3.68160 | бюджет объясняет ~71–72% разрыва, но gemma4 всё ещё хуже gemma3 при равном бюджете | `91_gemma4_wide/experiment.md` |
| `92_gemma4_moe` | пресет `gemma4_moe` = `gemma4_wide` + DeepSeek-V3-стиль MoE (8 routed top-2 + 1 shared, `moe_ffn_hidden=21`, sigmoid, scale 2.5, balance bias 0.001; GeGLU-эксперты; `MoEFeedForward` и `validate()` расширены под gemma4-фичи), 1 535 090; ветка `mech/92-gemma4-moe` (`512a458`); reference-протокол, 2 сида: **3.72472 ± 0.02428** против `gemma4_wide` (dense) 3.71165 ± 0.02022 (хуже на обоих сидах: +0.008/+0.010) | **MoE на gemma4 не окупается**; 5 сидов/fullval не запускались | `92_gemma4_moe/experiment.md` |
| `93_gemma4_moe_transfer` | `gemma4_moe` (1 535 090) + ветка `mech/93-gemma4-moe-transfer` (92 + cherry-pick 67/70); env `LLM_EMB_INIT=...emb_init_ppmi_r112.bin` (PPMI/SVD r112, 1024×112, energy 0.6294), `LLM_EMA...`; reference-протокол, matched control `gemma4_moe` 5 сидов 3.72818 ± 0.01598 / fullval 3.81662 ± 0.01811; **PPMI-init**: **3.65295 ± 0.01121** (Δ **−0.07523**, 5/5, t=−15.36), **fullval 3.73676 ± 0.01135** (Δ **−0.07987**, 5/5, t=−9.10) — лучше dense `gemma4_wide` (3.79635); EMA — хуже (+0.00530, 0/2); both хуже PPMI | **позитив: 70 переносится**, 67 — нет | `93_gemma4_moe_transfer/experiment.md` |
| `94_a1_ppmi_sweep` (A1.1: PPMI-init tuning) | ветка `mech/94-a1-ppmi-sweep` (87 + тюнинг): варианты W=4/16, p=0.25, k=2, RMS=0.04/0.01, zero-fill, rank96; **RMS=0.04** — val **3.35419 ± 0.00456** (Δ к 70 −0.02597, 5/5; Δ к 28_4l −0.04296), fullval **3.47758 ± 0.00410** (Δ70 −0.01449, 4/5); RMS=0.01 хуже; W/p/k/rank — шум; zfill слабый плюс (fullval −0.00559, 5/5) | **позитив: масштаб критичен (rms2)**; нужен контроль масштаба | `94_a1_ppmi_sweep/experiment.md` |
| `95_a1_ppmi_control` (A1.2a: контроль масштаба + RMS sweep) | ветка `mech/95-a1-ppmi-control`; random-embedding RMS=0.04 — 3.39384 ± 0.01844 (Δ28 +0.00243), random RMS=0.02 — 3.40955, `init_std=0.04` на модель — 3.41806 (+0.02665); RMS sweep PPMI 0.03/0.05/0.06 — 3.36033/3.35784/3.35598 (2 сида); **масштаб важен для PPMI, но не причина**: PPMI@0.04 лучше random@0.04 на −0.03855; оптимум — плато 0.04–0.06, лучший — rms2 (0.04) | **масштаб не объясняет выигрыш PPMI; rms2 подтверждён** | `95_a1_ppmi_control/experiment.md` |
| `96_a1_ppmi_limits` (A1.2b: untied + blend + 4000 шагов) | ветка `mech/96-a1-ppmi-limits` (коммит `abc4fb3`): пресет `tessera_4l_wide_hd64_untied` (ffn=571, 1 535 108); PPMI и на `lm_head`; blend `LLM_EMB_INIT_BLEND`. untied base 3.41143 ± 0.01648 → **untied+PPMI 3.34742 ± 0.00915** (Δ −0.06919, оба сида; −0.00787 к tied rms2); blend 0.75/0.5 — 3.36401/3.37965 (хуже α=1); 4000 шагов: base 3.40137 → rms2 3.42089 (+0.01952, оба сида хуже) | **PPMI работает и на untied, жёсткий init нужен; но выигрыш обращается к 2400–2800 шагам — ускорение сходимости, не постоянный плюс** | `96_a1_ppmi_limits/experiment.md` |
| `97_a2_stacks` (A2: 5 сидов 58/63 + стеки с rms2) | ветка `mech/97-a2-stacks` (87 + 58 + 63; коммиты `43b3f0e`,`c9388bf`,`a4732ba`,`5469411`): **58** val 3.37929 ± 0.01581 (Δ к 28_4l −0.01786, t=−2.97, 4/5), fullval 3.48567 ± 0.00733 (Δ −0.01975, 5/5) — подтвердился, разброс ×2; **63** val 3.39916 ± 0.01596 (+0.00201, t=+0.41), fullval 3.50802 (+0.00260) — НЕ подтвердился; **70+58** 3.36197 (хуже rms2, +0.00668); **70+63** 3.35289 ± 0.02628 (−0.00240, смешанный, добор не делался) | **58 подтверждён, 63 закрыт; стеки с rms2 не аддитивны; чемпион — rms2** | `97_a2_stacks/experiment.md` |
| `98_a3_champion_sweep` (A3: lr sweep + EMA+rms2 + 3 слоя) | ветка `mech/98-a3-champion-sweep` (коммит `7ff0c7b`): lr для rms2: 5e-4/6e-4 хуже, 8e-4 3.34684 (смешанный), **1e-3** 5 сидов val **3.34213 ± 0.00394** (Δ к rms2 −0.01206), fullval **3.46690 ± 0.00620**; **EMA+rms2** — **новый чемпион**: 5 сидов val **3.33540 ± 0.00579** (Δ к rms2 −0.01879, к 87 −0.03276), fullval **3.46217 ± 0.00295**; 3-слойный `tessera_3l_wide_hd64` (ffn=961, 1 535 107) base 3.41725, +rms2 3.35850 — хуже 4 слоёв | **новый чемпион: EMA + rms2 (lr=7e-4); 3 слоя не выигрывают; не проверено EMA+rms2+lr1e-3** | `98_a3_champion_sweep/experiment.md` |
| `99_a4_ppmi_moe` (A4: PPMI-init на MoE/гибридах) | ветка `mech/99-a4-ppmi-moe` (от `96`): PPMI RMS=0.04 → `deepseek_v2` 5s val Δ −0.03114 / fullval Δ −0.03454 (t=−4.24, 5/5), `deepseek_v3` val Δ −0.04997 / fullval Δ −0.05502 (t=−4.93, 5/5), `tessera_hybrid` val Δ −0.07296 / fullval Δ −0.06049 (t=−6.56, 5/5); `tessera_wide_hybrid` Δ −0.00357 (2 сида, шум); `mixtral_moe` в коде нет; все пресеты tied | **PPMI переносится на MLA+MoE и GDN-гибрид (5/5); группа A закрыта** | `99_a4_ppmi_moe/experiment.md` |
| `qwen4_impl` (базовая архитектура Qwen4, этапы 1–4) | ветка `arch/qwen4` → `main` (`9a1b3ca`, `8af098a`, `a1cc4f5`, `911266c`): ядро (MoE shared sigmoid gate/norm_topk/global aux, GDN sigmoid-гейт, RMSNorm `(1+w)`, untied, `kVersion=24`), HC/Gated Residual, PLE/n-gram (splitmix64, EOS 257), чистый пресет **`qwen4`** `d=128` 4 слоя (3 GDN + 1 full), MoE 4/top2+shared, HC 4/16, PLE слой `{2}`, untied; **params 1 535 648**; golden-эталоны numpy; Clean Debug/Release: Qwen4 22/0, Model 44/0, Train 44/0; smoke exit=0 | **базовая архитектура Qwen4 в `main`; пресет `qwen4` готов к 5-сидам** | `qwen4_impl/phase4_preset.md` |
| `qwen4_ref` (Qwen4, этап 5: референсные 5 сидов) | `reference_5seeds/qwen4`, `main` `250d7bf` + docs; 5 сидов: **val 3.61841 ± 0.01120** (ppl 37.28, acc 28.31 %, top-5 47.41 %, BPB 2.2090, ECE 0.0224, ctx gain 0.1571, sec 956.96 ± 18.82, tok/s 2140.8); 2-е место из 12 референсных (после gemma3 3.5886; лучше qwen35/qwen3/qwen2/gemma2/gemma4/tessera_hybrid); в `family_comparison.md` 7/20; самый медленный (×1.83 к gemma3); 60 прогонов / 12 моделей, исторические 55 не менялись | **Qwen4-база готова и на референсе; этап 5 закрыт** | `qwen4_ref/report.md` |
| `100_d19_gemma4_ablation` (D19: ablation `gemma4_wide`) | ветка `mech/100-d19-gemma4-ablation` (коммит `24ff675`): **`attn_scale24`** (1.0→24 = 1/√head_dim) 5 сидов **3.65246 ± 0.01488**, Δ к базе −0.05919 (5/5, t=−9.94), закрывает **48 %** разрыва `gemma4_wide`↔`gemma3`; `v_norm_off` 5 сидов 3.70388 ± 0.01982 (−0.00777, шум); `ple_off` +0.1346 (PLE полезен), `uniform_hd24` +0.0198 (per-layer head_dim полезен), `shared_kv_off` −0.0164, `full_rope` −0.0121, `norm_gemma` −0.0035, `combo3` +0.002 (2 сида); `combo_attn_vnorm` 3.65591 (2 сида, хуже attn_scale24) | **причина — `attn_scale_scalar=1.0` вместо 1/√d у `gemma4_wide`; PLE и per-layer head_dim полезны; остальное мелочь/шум** | `100_d19_gemma4_ablation/experiment.md` |
| `101_gemma4_attn_scale` (механизм: attn scale на оригинальной gemma4) | ветка `mech/101-gemma4-attn-scale` (от `main`; без изменений кода/чистого `gemma4`): `gemma4:attn_scale_scalar=32` 5 сидов **4.00377 ± 0.00806** (Δ к ref gemma4 4.03292 −0.02915, 5/5, t=−2.69), fullval 4.05057 (−0.03270, 5/5); `scale24`/`scale16` (2 сида) 3.99695/3.99891 — оптимум ~16–24; screening lr=7e-4 — эффекта нет (+0.0008); разрыв с gemma3 закрывает 6.6 % | **умеренный механизм для mech-веток; чистый gemma4 (1.0) не менять** | `101_gemma4_attn_scale/experiment.md` |
| `102_d11_gemma4_moe` (D11: альтернативные MoE-конфигурации gemma4) | ветка `mech/102-d11-gemma4-moe` (от 93): `gemma4_moe` унаследовал `attn_scale_scalar=1.0`; **`moe_scale24`** 5 сидов **3.68307 ± 0.01326** (Δ control −0.04511, 5/5, t=−24.62; fullval −0.05305); **`combo_scale24_cap`** (`scale24,top_k=4`) 5 сидов **3.66939 ± 0.01414** (Δ control −0.05879, 5/5, t=−17.25; fullval 3.75346, −0.06317) — лучший «чистый» MoE, но хуже dense `gemma4_wide+scale24` 3.65246 (+0.0169) и `gemma4_moe+PPMI` 3.65295; `top1` +0.005 хуже; `cap` −0.011; V2-роутер −0.0015 (шум); per-layer MoE не поддержан | **scale-фикс переносится на MoE (−0.045); лучший MoE (scale24+top4) всё ещё хуже dense+scale24/PPMI; для бюджета 1.536M — dense или MoE+PPMI** | `102_d11_gemma4_moe/experiment.md` |
| `103_tail_ema_rms2_lr1e-3` (хвост 1: EMA+rms2+lr=1e-3) | ветка `mech/103-tail1-ema-rms2-lr1e-3` (от 98, код 67+70+58+63): **новый чемпион EMA+rms2+lr=1e-3**: 5 сидов **val 3.32339 ± 0.00450** (Δ к EMA+rms2 7e-4 −0.01201; 4/5 лучше, 1236 на уровне), **fullval 3.44795 ± 0.00808** (Δ −0.01422, 5/5); acc 31.62 %, top5 51.73 %, BPB 2.0289 (fullval acc 29.72 %, BPB 2.1127); lr=1e-3 и EMA аддитивны | **новый чемпион: EMA + rms2 + lr=1e-3 (val 3.32339 / fullval 3.44795)** | `103_tail_ema_rms2_lr1e-3/experiment.md` |
| `104_tail2_qwen4_transfer` (хвост 2: PPMI/EMA на `qwen4`) | ветка `mech/104-tail2-qwen4-transfer` от `main` (коммит `b5ef6df`): портированы 67 EMA + 70 PPMI (+untied `lm_head` из 96) на чистый `qwen4` (main не тронут, kVersion 24). Reference-протокол 5 сидов: ref qwen4 3.61841 (fullval 3.73838) → **`q4_ppmi` 3.59260 ± 0.01130** (Δ −0.02580, 5/5; fullval 3.68963, −0.04875, 5/5) → **`q4_ppmi_ema` 3.59040 ± 0.01096** (Δ −0.02801, 5/5; fullval 3.68659, −0.05179, 5/5); EMA поверх PPMI слабоположителен (−0.0022 val); qwen4+рецепт ≈ gemma3 (3.58861, +0.00179) | **PPMI переносится на Qwen4 (5/5); qwen4 с рецептом догоняет gemma3** | `104_tail2_qwen4_transfer/experiment.md` |
| `105_c8_long_context` (C8: seq 256/512/1024) | ветки механизмов/main, равный токенный бюджет 2.048M (seq256=500 шагов, seq512=250): seq256 control 3.75779 → **`77_pure_ssm` 3.64173** (Δ −0.11606), **`31_wide_hybrid` 3.64009** (Δ −0.11770), `60_morphogen` 3.72370 (−0.03409), `59` 3.74945 (−0.00834), `50` 3.75659 (−0.0012), `51` 3.77571 (+0.0179); seq512 control 4.30080 → **`77_s512` 4.01389** (−0.28691), **`31_s512` 4.01810** (−0.28270); `60_s512` прерван (~40 с/шаг); **seq1024** control 4.75168 → **`77_s1024` 4.41184 ± 0.01406** (Δ **−0.33984**, BPB 2.6684, 580 с/сид, 1833 МБ), **`31_s1024` 4.44573 ± 0.01696** (Δ −0.30595, 1046 с/сид, 3392 МБ); тренд Δ 77: −0.116 → −0.287 → −0.340 (рост с затуханием) | **на длинном контексте выигрывают GDN-архитектуры; на 1024 `77_pure_gdn` впервые лучше `31` (−0.034) и ~1.8× быстрее/легче; dense-механизмы tie/worse** | `105_c8_long_context/experiment.md` |
| `106_quick_tails` (быстрые хвосты: scale24/16 5с, fullval wide+scale24, gemma4_moe combo+PPMI) | ветка `mech/106-quick-tails` (от 102): `gemma4:scale24` 5с **3.99400 ± 0.00499** (Δ ref −0.03892, 5/5; Δ scale32 −0.00977; fullval 4.04338, Δ scale32 −0.00719), `scale16` 3.99547; `gemma4_wide+scale24` fullval 3.74064 ± 0.01889 (Δ wide −0.05571, 5/5); **`gemma4_moe(scale24+top4)+PPMI rms0.04`** 5с **3.54304 ± 0.01103** (Δ control −0.18514; Δ PPMI −0.10991; fullval **3.63511 ± 0.01116**, Δ PPMI −0.10164, 5/5) — лучший gemma4-результат | **scale24 — лучший масштаб gemma4; combo+PPMI — новый лучший gemma4 (val 3.543 / fullval 3.635)** | `106_quick_tails/experiment.md` |
| `107_d12_ema` (D12: EMA β, partial EMA, self-distill KL) | ветка `mech/107-d12-ema` от 103 (коммит `aa7239a`): реализованы `LLM_EMA_PARTIAL`/`LLM_EMA_SCOPE` и self-distill KL (`LLM_SELF_DISTILL`, temp; учитель — EMA-веса); тесты Model 49, Train 58. На рецепте чемпиона (3.32339 / 3.44795): β=0.99 хуже (+0.007); partial EMA хуже (+0.005); **β=0.997** val **3.32086 ± 0.00410** (−0.00253, 5/5), fullval **3.44345 ± 0.00830** (−0.00450, 5/5); **self-distill λ=0.1,T=1** val **3.31594 ± 0.00479** (−0.00745, 5/5; BPB 2.0243), fullval 3.44622 (−0.00173, 3/5 — в std) | **β=0.997 устойчив по обеим метрикам; self-distill силён по val, fullval в пределах std; partial EMA вредна; рекомендована комбинация β=0.997+self-distill** | `107_d12_ema/experiment.md` |
| `108_d12_combo` (D12-продолжение: β=0.997 + self-distill λ=0.1) | ветка `mech/108-d12-combo` от 107: 5 сидов **val 3.31393 ± 0.00481** (Δ к 103 −0.00946, 5/5), **fullval 3.43936 ± 0.00895** (Δ −0.00859); Δ к β=0.997 −0.00693/−0.00409, к self-distill −0.00201/−0.00686; ~645 с/сид | **новый чемпион: PPMI rms0.04 + EMA β=0.997 + self-distill KL λ=0.1 (T=1) + lr=1e-3, clip=5** | `108_d12_combo/experiment.md` |
| `109_d13_kfac` (D13: K-FAC — ослабление/dropout) | ветка `mech/109-d13-kfac` от 65 (коммит `1715693`): добавлены `LLM_KFAC_UNTIL_STEP`, `LLM_KFAC_BLEND_START/END` (+тёплый перенос AdamW-моментов), тест; Clean Debug/Release Train 50/50, Model 44/44. 2 сида: `28_4l` 3.39141; `65` 3.46914; `until1000` 3.46676; **`blend 400→1200` 3.45461** (лучший, −0.0145 к 65, но +0.0632 к 28_4l); `drop05` 3.44729 (хуже контроля `86_small_dropout` 3.41686) | **K-FAC не спасён ни ослаблением, ни dropout; напр. 65/D13 закрыть** | `109_d13_kfac/experiment.md` |

**Все 9 идей 45–53 попробованы** (реализованы, протестированы, скринированы
на 2 сидах против `28_4l`); ни одна не дала устойчивого улучшения и не была
расширена до 5 сидов/fullval. Разбор попыток и причин —
`postmortem_45_53.md`; новые принципы-кандидаты — `IDEAS.md` §10.

**Итог новой серии 54–64:** все 11 механизмов реализованы, протестированы и
скринированы на 2 сидах против `28_4l`; устойчивого улучшения нет, в 5
сидов/fullval ни один не расширялся. Слабые положительные сигналы —
`58_natural_gradient` (Δ −0.0085, высокая дисперсия) и
`63_hamiltonian_residual` (Δ −0.0029, оба сида чуть лучше, но в пределах шума).
Подробный итог серии — `postmortem_54_64.md`.

Полная таблица прогресса и per-seed значения — в `summary.md` (обновляется
скриптом `make_summary.ps1`). Сводное сравнение всех семейств (Qwen / Gemma /
Tessera / Mistral / DeepSeek) на 5 сидах в одном протоколе —
`family_comparison.md` (скрипт `make_family_comparison.ps1`).
