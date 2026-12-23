# 79_riemannian_head — голова с контекстной метрикой (low-rank Mahalanobis)

## Гипотеза

Базовая tied-голова задаёт `logits_t = <h, w_t>` (`w_t` — строки
`token_embedding`, 1024×128), то есть евклидово/изотропное скалярное
произведение без учёта контекста. Обобщаем его на контекстно-зависимую
метрику:

```
logits'_t = logits_t - 0.5 * scale * d_t
d_t = (h - w_t)^T dM(h) (h - w_t)
dM(h) = U diag(g(h)) U^T >= 0
g(h) = softplus(W_g h + b_g) in R^r,  g_j(h) > 0
U: d_model x r,  W_g: r x d_model,  b_g: r
```

`M(h) = I + dM(h)` положительно определена; при `g=0` (или выключенном
механизме) `logits' == logits` бит-в-бит. Голова per-token, поэтому
причинность и `KvCache` не меняются.

Prior-art:
- метрическое обучение и расстояние Махаланобиса: Xing et al., 2002;
  Kulis, 2012 (Metric Learning: A Survey); Weinberger & Saul, 2009 (LMNN);
- Fisher-геометрия категориальных/softmax-распределений: Amari (Information
  Geometry); естественный градиент/Fisher-Rao для выхода;
- низкоранговые/билинейные логиты: Neural Tensor Network (Socher et al.,
  2013), low-rank bilinear scoring в LM-головах;
- спектральная связь tied-эмбеддингов с PMI/LSA: Deerwester et al., 1990;
  Levy & Goldberg, 2014 (см. также `70_spectral_ppmi_init`,
  `71_hierarchical_softmax_spectral`).

Новизна не заявляется: это дешёвая контекстная low-rank поправка к
tied-голове в tiny-протоколе (2000 шагов, seq 64).

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:riemann_rank=16,ffn_hidden=646`
  (по умолчанию `riemann_rank=0`, `riemann_scale=1.0`; выключено —
  baseline бит-в-бит).
- Новые параметры: `U` (128×16) + `W_g` (128×16, без bias) + `b_g` (16) =
  **4 112** (= `r·(2·128+1)`).
- Фактический `parameter_count()`: **1 523 348**.
  Уточнение к оценке в ТЗ: одна единица `ffn_hidden` стоит
  `3·d_model·n_layers = 3·128·4 = 1536` параметров (а не 384), поэтому
  `ffn_hidden 657→646` теряет `11·1536 = 16 896`, а не 4224:
  `1 536 132 - 16 896 + 4 112 = 1 523 348 <= 1 536 132`.
  Пресет/команда скрининга оставлены как в ТЗ; бюджет не превышен
  (запас 12 784 параметра).
- Override обучения: `LLM_GRAD_CLIP=5.0`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`).
- База: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550).
- Протокол: TinyShakespeare, `shakespeare-1024.bpe`, 2000 шагов, batch 16,
  seq 64, dropout 0, `eval_batches=8`, `diagnostics_every=200`, Release AVX2,
  4 потока; сиды скрининга `1234, 1235`.

## Реализация

- `src/nn/config.h`, `src/nn/config.cpp`: поля `riemann_rank` (0 —
  выключено), `riemann_scale` (1.0 по умолчанию), `uses_riemann_head()`;
  валидация (`riemann_rank >= 0`, конечный scale; при `rank > 0`:
  `tie_embeddings=true`, `embedding_rank==0`, `riemann_scale > 0`,
  `riemann_rank <= d_model`); `parameter_count()` (+`2*d_model*r + r`);
  `to_string()` — тег `riem=16` (при `scale != 1` добавляется `/scale=...`);
  `operator==`; overrides `riemann_rank`, `riemann_scale`.
- `src/nn/model.h`, `src/nn/model.cpp`: `riemann_u_` (Var d×r, init
  N(0, init_std²)), `riemann_wg_` (Linear d→r без bias, init_std),
  `riemann_bg_` (Var r, старт −2.0, чтобы `g≈0.127` и поправка логитов на
  старте была малой ~0.05); `Model::riemann_output_logits`.
  - Устойчивый `softplus`: локальный autograd-узел
    `max(x,0)+log1p(exp(-|x|))` с производной `sigmoid(x)` — конечен при
    больших/малых `x` (важно для полуопределённости и теста крайних `g`).
  - Эффективная формула: `hu = h·U` (N×r), `wu = W_emb·U` (V×r, одна
    матрица на forward), `wu2 = wu²`; разложение квадрата
    `d_t = Σ_j g_j(hu_j - wu_{t,j})² = Σ_j g_j hu_j²
    - 2 (g⊙hu)·wu_t + g·wu2_t` считается двумя маленькими matmul
    `(N,r)×(r,V)` без материализации тензора `(N,V,r)` (эквивалентно
    `z_t = U^T(h-w_t)`; память и время существенно меньше). При `g=0` все
    три члена ровно 0 → `logits' == base` бит-в-бит.
  - Применяется после `final_norm_` и tied-логитов, до
    `final_logit_softcapping`; MTP-голова (не включена в пресете) остаётся
    на базовом tied-логите (упрощение: MTP не тестируется в 79).
  - `parameters()/collect()`: `riemann_u`, `riemann_wg.weight`, `riemann_bg`;
    `trainable_parameters()`, `optimizer` и `enable_lora()/freeze()`
    учитывают их автоматически.
  - `ForwardStats` (`src/nn/diagnostics.h`): `riemann_rank`, `riemann_g_mean`,
    `riemann_g_std`, `riemann_delta_logits_abs_mean`,
    `riemann_delta_logits_changed_fraction` (доля `|Δ| > 1e-4`),
    `riemann_head_time_share` (доля времени forward на голову, замер
    `steady_clock` только при переданном `stats`).
- `src/train/trainer.cpp`: усреднение полей `riemann_*` по батчам в
  `evaluate()` и `evaluate_detailed()`.
- `apps/train.cpp`: в `metrics.json` добавлены поля `config.riemann_rank`,
  `config.riemann_scale` и блок `"riemann"`: `enabled`, `rank`, `scale`,
  `extra_parameters`, `g_mean`, `g_std`, `delta_logits_abs_mean`,
  `delta_logits_changed_fraction`, `head_time_share`,
  `extra_flops_per_token_estimate` (оценка: `2·(2·d·r + 2·V·r + V·d·r/(batch·seq))`).
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`; запись/чтение
  `riemann_rank` (int64) и `riemann_scale` (float) после v22-полей;
  чекпоинты v22 читаются с `riemann_rank=0`, `riemann_scale=1.0`
  (механизм выключен).
- `KvCache` не меняется (голова per-token, без состояния).

### Отклонения/упрощения

- Фактический бюджет пресета `ffn_hidden=646` — 1 523 348 (см. выше:
  потеря FFN в 4 слоях, а не в одном; пресет не менялся, чтобы совпадать с
  командой ТЗ). При желании `ffn_hidden=654` дал бы 1 535 636
  (ближе к потолку), но это отдельный вариант.
- Использована эквивалентная развёрнутая форма `d_t` (два matmul по рангу)
  вместо явного `(N,V,r)`; математически то же самое, тесты проверяют
  `g=0` и численные свойства.
- MTP-ветка не использует riemann-метрику (в пресете MTP выключен).
- Инициализация `b_g = -2.0` — выбор для мягкого старта около baseline
  (при `g≈0.127`, средний `|Δ logits|≈0.054` на smoke); это не меняет
  формулу.

## Тесты, сборки, smoke

- `Model.RiemannianHeadWorks`:
  - выключенный режим (`riemann_rank=0`, в т.ч. с иным `riemann_scale`)
    даёт baseline бит-в-бит и `parameter_count()=1536132`;
  - пресет `riemann_rank=16,ffn_hidden=646`: `parameter_count()=1523348`,
    тег `riem=16`, валидация (отрицательный rank, untied/embedding_rank,
    нулевой/NaN scale, rank>d_model), имена параметров;
  - диагностика в `ForwardStats` заполнена (rank, g_mean>0, g_std, |Δ|>0,
    changed_fraction in [0,1], head_time_share);
  - детерминизм, причинность (изменение последнего токена не движет прошлые
    логиты), сумма вероятностей по 1024 = 1, CE == -log p(target),
    `full forward == пошаговый KvCache`, `kv_bytes` не вырос;
  - при `g=0` (`b_g=-1000`) логиты бит-в-бит равны baseline;
  - градиенты `riemann_u`, `riemann_wg.weight`, `riemann_bg` конечны и
    ненулевые; forward конечен при `b_g=±1000`.
- `Train.RiemannianHeadTrainsAndCheckpoints`: overfit батча, save/load v23,
  совпадение конфига/`to_string`/логитов; `Train.ReadsOlderCheckpointFormat`
  обновлён (`v23_fields = 8+4`).
- Clean Debug (`out\build\msvc`, `llm_tests`): успешно.
  `Model` **45/45**, `Train` **45/45** (включая новые
  `Model.RiemannianHeadWorks` и `Train.RiemannianHeadTrainsAndCheckpoints`).
- Clean Release AVX2 (`out\build\msvc-release-avx2`, все цели): успешно.
  `Model` **45/45**, `Train` **45/45**.
- Smoke (2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  `tessera_4l_wide_hd64:riemann_rank=16,ffn_hidden=646`):
  `params=1523348`; train loss 6.9774 → 6.9221, val loss 6.8458;
  `riemann`: `rank=16`, `extra_parameters=4112`, `g_mean=0.126041`,
  `g_std=0.0284627`, `delta_logits_abs_mean=0.0543787`,
  `delta_logits_changed_fraction=1.0`, `head_time_share=0.02278`,
  `extra_flops_per_token_estimate=90112`; чекпоинт v23
  `out\build\smoke_struct\riem.llmw` и `metrics.json` созданы.

## Результаты скрининга (2 сида, 1234–1235)

Команда:
`run_stage.ps1 -Experiment 79_riemannian_head -Preset
'tessera_4l_wide_hd64:riemann_rank=16,ffn_hidden=646' -Base
tessera_4l_wide_hd64 -Parent 28_budget_4l_wide_hd64 -Seeds @(1234,1235)
-GradClip 5.0 -Lr 0.0007`.
Оба сида завершились с `exit=0`, `metrics=True`, `params=1523348`.

| seed | val loss (79) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 3.44738 | 3.39530 | +0.05208 | 31.42 | 30.07% | 49.79% | 2.1046 | 0.1576 | 2.023 | 0.002007 | 618.7 |
| 1235 | 3.44303 | 3.38752 | +0.05551 | 31.28 | 29.45% | 50.69% | 2.1019 | 0.1799 | 2.008 | 0.002018 | 499.0 |
| **mean ± std** | **3.44521 ± 0.00308** | 3.39141 ± 0.00550 | **+0.05380** | 31.35 | 29.76% | 50.24% | 2.1032 | 0.1687 | 2.016 | 0.002012 | 558.9 |

Дополнительно:
- `grad_norm_max` 3.183 / 3.131, clip 0% на обоих сидах; `grad_cosine_mean`
  0.0654 / 0.0690 (база 0.0698 / 0.0713); `update_ratio_mean`
  0.002012 против 0.002276 у базы.
- MRR 0.4002 / 0.3981 (база 0.4031 / 0.4034);
  `validation_loss_tail_tokens` 4.4817 / 4.4980 (база 4.4229 / 4.4192);
  `train_final` 3.0846 / 2.9608 (база 3.0788 / 2.8968);
  `validation_best` 3.43793@1800 / 3.42912@1800 (best_step 1800, а не
  2000 на обоих сидах; `overfit_gap_final` 0.363 / 0.482).
- Диагностика `riemann` в `metrics.json`:
  | seed | g_mean | g_std | mean\|Δ logit\| | changed frac | head_time_share | extra params | extra flops/tok |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 1234 | 1.613 | 1.364 | 116.376 | 1.000 | 0.0226 | 4112 | 77 824 |
  | 1235 | 2.091 | 1.503 | 117.246 | 1.000 | 0.0281 | 4112 | 77 824 |
  `g(h)` за обучение выросла с ~0.127 на старте (smoke) до 1.6–2.1;
  средний `|Δ logit|` ~116 при базовых логитах порядка ~±10, из-за чего
  `final_validation_log_z` ушёл в **−102.6 / −103.6** (у базы +9.10 / +9.12):
  метрика даёт большой почти-общий (по токенам различный) сдвиг логитов.
  Это же объясняет возросший `grad_norm` (~2.02 против 1.71): оптимизатор
  тратит градиент на масштаб метрики, а не только на относительные логиты.
- Время: 618.7 / 499.0 с (среднее 558.9 с против 638.0 с у базы), но
  сравнение по времени нечистое: seed 1234 шёл параллельно с фоновым
  Debug-прогоном `Train`-тестов на 4-ядерной машине (load 100%), seed 1235 —
  уже без него. Замеренная доля головы в forward `head_time_share` 2.3–2.8%
  (только сам блок `riemann_output_logits`); оценка дополнительных FLOPs
  ~77.8k/токен (batch 16 × seq 64).

## Вывод

**Хуже `28_4l` на обоих сидах**: средний val loss **3.44521 ± 0.00308**
против **3.39141 ± 0.00550**, Δ = **+0.05380 ната** (+1.59%); per-seed
+0.05208 и +0.05551 — оба сида заметно хуже. Ухудшились ppl (+1.64),
accuracy (−0.32 п.п.), top-5 (−0.42 п.п.), BPB (+0.0328), context gain
(0.1687 против 0.1976), MRR (−0.0042), хвостовые токены (+0.0688);
`best_step` сместился на 1800. Механизм обучается стабильно (`clip=0`,
конечные градиенты `riemann_u`/`riemann_wg`/`riemann_bg`), чекпоинт v23
читается, но выигрыша не даёт.

Наблюдение о причине: `g(h)` не остаётся малым, а растёт до 1.6–2.1, при
этом `|Δ logits| ~116` и `log_z ~ −103` — контекстная метрика доминирует
по масштабу над исходными логитами (мягкий старт `b_g=−2.0` не
удерживает её). Это указывает, что при продолжении идеи нужны
нормировка/центрирование `d_t` по токенам (чтобы убрать общий сдвиг) или
сильно меньший `riemann_scale`/регуляризация `g`, а также возврат
недостающих 12 784 параметров FFN (`ffn_hidden=654` вместо 646). Но в
текущем виде — **negative result**.

**Рекомендация**: в 5 сидов и fullval **не добирать**; `79` закрыт как
отрицательный результат. Код, тесты и скрининг оставлены в рабочем дереве
ветки `mech/79-riemannian-head` без коммита; `PLAN.md`/`README.md`/
`summary.md`/`IDEAS.md` и `results/reference_5seeds/` не менялись.

### Файлы

- Отчёт: `results/tessera_progress/79_riemannian_head/experiment.md`.
- Скрининг: `experiment.json`, `seed_1234/`, `seed_1235/` (train.log,
  `*_s*.llmw`, `*.metrics.json`, history/validation/layers CSV),
  `results/tessera_progress/stage_79_riemannian_head.log`.
- Smoke: `out\build\smoke_struct\riem.llmw*`, `out\build\riem_smoke.log`.

## Примечания к сборке

- В окружении сборки CMake-кэши `out\build\msvc` и
  `out\build\msvc-release-avx2` ссылались на отсутствующий MSVC
  14.51.36231; конфигурация пересоздана (`cmake --fresh -G Ninja`) с
  установленным MSVC 14.52.37025 (Debug и Release `/arch:AVX2`), после чего
  обе clean-сборки и тесты прошли.
- Логи: `out\build\riem_dbg_clean_build.log`,
  `out\build\riem_rel_clean_build.log`, `out\build\riem_model_dbg.log`,
  `out\build\riem_train_dbg.log`, `out\build\riem_model_rel.log`,
  `out\build\riem_train_rel.log`, `out\build\riem_smoke.log`.
