# IDEAS.md — планы, разбор архитектур и собственные идеи механизмов

Дата: 21.12.2026. Документ дополняет `PLAN.md` и
`results/tessera_progress/README.md`: здесь собраны решения по протоколу,
очередь экспериментов на 2000 шагов, разбор открытых архитектур и подробные
инженерные/научные идеи (включая код-уровень).

## 0. Зафиксированные решения от 21.12.2026

1. **Остаёмся на протоколе 2000 шагов.** `16_protocol_steps4000_wide_hd64`
   остаётся в архиве как отдельный результат, но новые сравнения идут только
   на 2000 шагах (TinyShakespeare, vocab 1024, batch 16, seq 64, dropout 0,
   `eval_batches=8`, Release AVX2, 4 потока, сиды `1234–1238`).
2. **Детали Gemma:** отдельно проверяем только **GeGLU** (главное
   архитектурное отличие от SwiGLU, на wide-кандидате не проверялось).
   `scale_embeddings`, Gemma-RMSNorm `(1+w)`, окно 16→32, полный RoPE на
   глобальном слое и softcap по отдельности сейчас не гоняем: на 2000 шагах
   шум ±0.01, часть механизмов уже проверялась на компакте. При необходимости
   они проверяются одним бандлом `gemma-align`.
3. **Распределение бюджета при ~1.54M параметров — пробуем.** Приоритет:
   `lr` 4e-4/5e-4 и `weight_decay`, глубина против ширины (8/4 слоя против
   6), GQA/head-аллокация, shared-KV в wide, wide-версия `tessera_hybrid`,
   GeGLU. Скрининг — 2–3 сида, приёмка — 5 сидов.
4. **Полная валидация** (`eval_batches=-1`) — только для финалистов и
   итоговой сверки с Gemma; для скрининга используем основной протокол с
   8 батчами (ранжирование сохраняется, быстрее в ~1.35×).
5. **Инженерные хвосты отложены:** chunked WY-скан GDN — если `tessera_hybrid`
   станет главным кандидатом; векторизованный/блочный banded-attention — под
   цель скорости/длинного контекста; `seq 256/512/1024` — отдельный протокол.

## 1. Очередь экспериментов на 2000 шагов (бюджет ~1.54M)

Все эксперименты — отдельные каталоги в `results/tessera_progress/`, со своим
`experiment.md`, `experiment.json`, чекпоинтами и метриками; ничего не
перезаписывается. Родитель по умолчанию — `13_protocol_clip5_wide_hd64`
(3.58885 ± 0.00234, `grad_clip=5.0`, `lr=3e-4`, 2000 шагов, 5 сидов).

| № | эксперимент | что меняем | как задаётся | статус / приоритет |
|---|---|---|---|---|
| 17 | `17_budget_lr4e4_wide_hd64` | `lr=4e-4` | `run_stage.ps1 -GradClip 5.0 -Lr 0.0004` | **готово (5/5)**: 3.49549 ± 0.00708 (Δ −0.0934 к `13`, 5/5; clip ~0%, best_step 2000) |
| 18 | `18_budget_lr5e4_wide_hd64` | `lr=5e-4` | то же с `-Lr 0.0005` | **запущен** (скрининг 1234–1235), родитель `17` |
| 19 | `19_budget_wd_wide_hd64` | `weight_decay` 0.05 / 0.2 | нужен env `LLM_WEIGHT_DECAY` + `-WeightDecay` | средний |
| 20 | `20_budget_8l_wide_hd64` / `_4l` | глубина 8 / 4 слоя при ~1.54M | новый пресет/-override с пересборкой layer-массивов | высокий |
| 21 | `21_budget_gqa_wide_hd64` | `n_kv_heads` 2→4 (MHA), head-аллокация | override `n_kv_heads=4` (проверить парсер) | средний/высокий |
| 22 | `22_budget_wide_shared` | shared-KV в wide-бюджете | новый пресет `tessera_wide_shared` | средний |
| 23 | `23_budget_wide_hybrid` | wide-версия `tessera_hybrid` (GDN 3:1) | новый пресет/массивы `layer_linear_attention` | средний, после 20–21 |
| 24 | `24_geglu_wide_hd64` | `ffn=geglu` vs SwiGLU | override `ffn=geglu` (проверить парсер) | средний, дешёвая абляция |
| 25 | `25_gemma_align_wide_hd64` | бандл: `scale_embeddings`, Gemma-RMSNorm, window 32, полный RoPE global | новый пресет/бандл-override | низкий, только если GeGLU/бюджет не дадут |

Правила постановки: скрининг 2–3 сида (1234–1235/1236), затем добор до 5;
метрики — `val loss` mean ± std, ppl/acc/top-5/MRR/BPB/ctx gain, `best_step`,
`grad_norm`/clip/update_ratio; полная валидация — только для финалиста.

### 1.1. Код-уровень для бюджета и конфигов (мои мысли)

- **Overrides и layer-массивы.** `ModelConfig::by_name` умеет скалярные
  override, но `layer_sliding`, `layer_rope_theta`, `layer_partial_rope_dim`,
  `layer_kv_sources`, `layer_linear_attention` — векторы фиксированной длины.
  При override `n_layers`/`d_model` их нужно пересобирать/валидировать, иначе
  `validate()` упадёт. План: (а) для экспериментов 20–23 завести явные
  именованные/временные пресеты в `src/nn/config.cpp` с корректными
  массивами; (б) отдельным рефакторингом — хелпер
  `rebuild_layer_schedules()` в `ModelConfig` + тесты на override `n_layers`;
  (в) проверить `parameter_count()` и `validate()` тестом
  `Model.TesseraPresetsAreConsistentAndRun`.
- **Weight decay / протокол.** Добавить `LLM_WEIGHT_DECAY` в env-парсер
  `apps/train.cpp` (рядом с `LLM_GRAD_CLIP`, `LLM_LR`, ...), параметр
  `-WeightDecay` в `results/tessera_progress/run_stage.ps1` и колонку
  `weight_decay` в `make_summary.ps1`/`metrics.json` (поле `training` уже
  есть). Тест: env-значение попадает в `metrics.json`, дефолт 0.1 не меняется.
- **Автоподбор конфигурации под бюджет.** Небольшая утилита/тест перебирает
  `d_model`, `ffn_hidden`, `n_layers`, `n_heads`, `head_dim_override` и
  печатает `parameter_count()`; цель — 1 535 878 ± 1%. Это ускорит выбор
  кандидатов 20–21 без ручного счёта.
- **Проверка wide-hybrid.** Для 23 нужны: корректный
  `layer_linear_attention` длины `n_layers` (обычно 3 GDN + 1 attention или
  7:1), проверка `validate()` (QK-норма/`v_norm=false` для full-attention),
  тесты `TesseraForwardMatchesKvCache` (уже покрывает `tessera_hybrid`) и
  `Infer.CacheAllocatesOnlyNeededKvBuffers` с обновлёнными байтами KV для
  нового пресета. GDN-слои не должны резервировать KV-буфер.

## 2. Разбор открытых архитектур: Mistral, DeepSeek и другие

Изучать стоит **механизмы**, а не только имена: большинство открытых моделей —
dense LLaMA-подобные (RMSNorm + RoPE + SwiGLU + GQA), они полезны рецептами
обучения/данными, а не новой архитектурой.

### 2.1. DeepSeek (V2/V3/R1/V3.2)

- **MLA (Multi-head Latent Attention):** K/V сжимаются в низкоранговый
  латент `c_kv` (rank r), затем проецируются в головы; decoupled RoPE для
  позиционной компоненты. Прямо относится к нашей линии памяти: KV-кэш
  хранит латент вместо полных K/V, экономия памяти при сохранении качества.
- **DeepSeekMoE:** fine-grained эксперты (много маленьких) + общий shared
  expert; top-k роутинг; aux-loss-free балансировка (смещение к логитам
  роутера по знаку ошибки загрузки). Альтернатива dense FFN при фиксированном
  compute.
- **MTP (Multi-Token Prediction):** дополнительные головы предсказывают
  токены t+2, t+3... из скрытого состояния; дешёвый aux-loss, ускоряет
  декодирование, может улучшать представления.
- **NSA/DSA (Native/DeepSeek Sparse Attention):** разреженное внимание для
  длинного контекста; пока отложить до long-context этапа.

### 2.2. Mistral

- Mistral 7B: GQA + sliding-window attention (4096 в v0.1), SwiGLU, RMSNorm,
  RoPE; у нас SWA уже реализовано через `sliding_window`/`layer_sliding`.
- Mixtral 8x7B/8x22B: sparse top-2 MoE; интересен роутинг/балансировка (тот
  же класс, что DeepSeekMoE).
- Codestral Mamba / Mamba-ветка: SSM-альтернатива вниманию.

### 2.3. Другие открытые/бесплатные семейства

- **Llama 2/3/4:** в основном та же dense-схема (Llama 4 — MoE);
  полезны рецепты и данные.
- **Qwen2/2.5/3/3.5:** уже в референсе; Qwen3.5 использует Gated DeltaNet —
  у нас это `tessera_hybrid`.
- **Gemma 2/3/4:** уже в референсе; механизмы (sandwich, softcap, QK-norm,
  GeGLU, shared KV, PLE) частично перенесены/отклонены.
- **Phi-3/4, SmolLM2/3, OLMo/OLMo 2/OLMoE, Falcon/Falcon-H1, Yi, GLM-4/4.5,
  MiniCPM, InternLM2/3, Granite, Nemotron, Kimi K2/Moonlight (MoE + Muon),
  MiniMax, Apple OpenELM/MobileLLM, BitNet b1.58 (тернарные веса), T5/UL2
  (encoder-decoder), диффузионные LM (LLaDA/Mercury).** Большинство — та же
  dense-схема; выделяются OLMo (полностью открытые данные/код), MoE-семейства,
  SSM/гибриды, BitNet (квантование) и диффузионные LM.
- **Альтернативные последовательностные механизмы:** Mamba/Mamba-2, RWKV-7,
  RetNet, Jamba/Zamba/Bamba, Gated DeltaNet (уже используем), Hymba.

### 2.4. Что и как переносить в наш код (план)

1. **MLA (первый приоритет по механизмам).** В `ModelConfig` добавить
   `mla_kv_rank` (например, 16/32), опционально `mla_q_rank`,
   `mla_rope_dim`. В `Attention` (или отдельный `MlaAttention` в `model.cpp`)
   заменить `key_`/`value_` на проекции `down_kv` (d_model → r) и `up_k`/`up_v`
   (r → n_kv_heads*head_dim); decoupled RoPE применять к отдельной
   позиционной части. В `KvCache` хранить латент `(batch, seq, r)` и
   rope-часть вместо K/V полной размерности; пересчитать `kv_bytes()` и
   `metrics.json`. Тесты: `GradThroughAttentionShapedChain`/новый gradcheck
   MLA, `TesseraForwardMatchesKvCache` (полный проход vs пошаговый),
   `Infer.CacheAllocatesOnlyNeededKvBuffers`. Сравнение на 2000 шагах:
   MLA vs GQA vs shared-KV при равных параметрах/памяти.
2. **DeepSeekMoE (после MLA или параллельно).** Новый модуль
   `MoEFeedForward` в `src/nn/model.*`: роутер `Linear(d_model, n_experts)`,
   top-k (k=2), отдельный shared expert; выход — сумма вкладов с весами
   softmax; опционально aux-loss-free bias-коррекция загрузки. В
   `ModelConfig`: `n_experts`, `top_k`, `shared_experts`,
   `moe_aux_loss_coef`/`moe_balance`. Тесты: градиенты роутера (straight
   параметры), детерминизм, отсутствие NaN при малом батче, проверка
   распределения экспертов. На 1.54M параметров: 4 эксперта top-2 + shared
   (маленькие FFN) vs dense; риск коллапса роутера — логировать загрузку.
3. **MTP.** Новый aux-голова(ы) `mtp_head` над скрытым состоянием (для
   t+2); в `TrainConfig` — `mtp_weight`, число шагов; в `trainer.cpp` —
   дополнительный CE-loss и отдельные поля в `metrics.json`; чекпоинт —
   аккуратно с совместимостью (v10/v11, старые читаются). Тесты: форма
   выхода/градиент, эквивалентность при `mtp_weight=0`. Плюс: почти без
   параметров и кода.
4. **Mistral SWA/MoE:** SWA уже есть (`sliding_window`, `layer_sliding`);
   Mixtral = top-2 MoE (тот же модуль, что DeepSeekMoE, без shared).
5. **SSM/гибриды:** Gated DeltaNet уже в `tessera_hybrid`; следующие шаги —
   соотношение GDN:attention (3:1 vs 7:1), опционально Mamba-2-подобный слой.
6. **Sparse/long-context:** после стабилизации 2000-шагового качества —
   attention sinks / блочно-разреженное внимание / ring KV.

Перед любым «новым» механизмом — проверка prior art (MLA, MoE, MTP и
гибриды уже существуют; нам нужны либо перенос, либо честно новая комбинация).

## 3. Творческие идеи: механизмы, которых (почти) нет в LLM сегодня

Ниже 7 направлений; часть пересекается с известными работами (fast weights/TTT,
VSA, adaptive compute, NTM), поэтому новизна — в конкретной комбинации.
Для каждой идеи: суть → отличие → как встроить в код → тест → риски.

### 3.1. Событийная консолидация памяти (surprise-gated event memory)

- **Суть:** запись в низкоранговую память происходит не каждый токен, а при
  событии: высокое удивление (`-log p(token)`), энтропия или расхождение
  предсказаний; затем фоновая стадия сжимает/консолидирует близкие записи;
  чтение — content-addressed по ключам.
- **Отличие:** Gated DeltaNet/TTT обновляют состояние на каждом шаге; здесь
  событийный триггер + двухвременная консолидация (быстрая эпизодическая +
  медленная семантическая память).
- **Код:** новый модуль `src/nn/event_memory.*` (или `ops/event_memory.*`):
  состояние `(batch, slots, key_dim, value_dim)`, low-rank `W_k/W_v/W_q`,
  гейт `g = sigmoid(a * (surprise - threshold))`, правило записи с
  забыванием/стиранием, периодическая консолидация (порог по usage/косинусу,
  straight-through/stop-grad на границах). Surprise берётся из уже
  посчитанных логитов (detach, чтобы не ломать основной CE); backward — по
  чтению и взвешенной записи, при необходимости truncated BPTT.
- **Проверка:** ассоциативный recall/needle-in-haystack на длинном контексте,
  метрики recall vs длина/байты памяти/скорость; сравнение с GDN и обычным
  attention при равном бюджете. Риски: нестабильность гейта, коллапс памяти.
- **Ожидание:** выигрыш там, где важна долговременная память без роста KV.

### 3.2. Межслойная шина памяти (cross-layer memory bus)

- **Суть:** ранние слои складывают сжатые представления токенов (rank r) в
  общий банк; поздние слои достают их обучаемыми запросами (cross-attention к
  банку), а не только к K/V своего слоя.
- **Отличие:** обычный Transformer переиспользует признаки только через
  глубину; shared-KV шарит K/V между слоями, но не даёт «вернуться» к
  ранним признакам и не хранит сжатые семантические представления.
- **Код:** `CrossLayerMemory` в `model.cpp`: в `Block::forward` после
  нескольких ранних слоёв писать `W_write(h)` в буфер `(batch, seq, r)`;
  поздние слои делают `memory_attn = AttentionLike(q=W_q(h), k=bank,
  v=bank)` с маленькой головой и residual-гейтом; всё на существующих
  `autograd::matmul`/`masked_softmax`. На инференсе — расширить `KvCache`
  полем bank (или отдельный буфер), потом сравнить full vs step.
- **Проверка:** head-to-head с `tessera_wide_hd64` на 2000 шагах (малый
  overhead параметров), синтетика на композицию/копирование; мерить
  качество/память/скорость. Риски: банк превращается в дубликат внимания.
- **Ожидание:** дешёвая композиционность и лучшее использование ранних
  признаков.

### 3.3. Фазовое/интерференционное внимание (phasor attention)

- **Суть:** Q/K несут обучаемые фазы/частоты; агрегация — комплексная
  интерференция (поворот + сумма), а не только softmax-взвешивание;
  амплитуда/фаза позволяют кодировать связывание «сущность–роль».
- **Отличие:** RoPE вращает пары, но attention остаётся вещественным
  dot-product+softmax; здесь фаза — часть механизма смешивания и
  интерференции.
- **Код:** `src/ops/phasor_attention.h/.cpp` + autograd-обёртка: хранить
  пары `(re, im)` для q/k/v или вещественные 2D-блоки; обучаемые частоты
  `theta[h, d]`; скор — `Re(<q, conj(k)>)` или сумма модулей интерференции
  по головам; softmax по модулю/фазе (варианты), backward через комплексные
  производные. Тест gradcheck, эквивариантность к сдвигу фазы, затем
  маленькая LM-голова.
- **Проверка:** ассоциативный recall, copy/permutation, systematic
  generalization; сравнение с RoPE-вниманием на равных параметрах. Риски:
  устойчивость, скорость, сложность backward.
- **Ожидание:** ниша — задачи связывания и обобщения на длину, не обязательно
  общий LM-loss.

### 3.4. Ветвящееся латентное планирование (latent what-if branching)

- **Суть:** на токен/сегмент порождаются K латентных гипотез-ветвей; они
  дешёво проходят общие слои с cross-branch attention и сливаются обучаемым
  арбитром. Модель «пробует» несколько продолжений в латентном пространстве,
  не генерируя токены.
- **Отличие:** MTP предсказывает несколько токенов, MoE маршрутизирует
  экспертов, а здесь — ветвление траектории вычислений с последующей
  консолидацией.
- **Код:** в `Block`/`Model` добавить `n_branches` (2–4): расширить batch/ось
  токенов, прогнать общий блок, сделать cross-branch mixing (маленькое
  внимание между ветвями), арбитр `softmax(gate(h))` по ветвям и сумму;
  auxiliary loss на диверсити/согласованность (не коллапсировать в одну
  ветвь). Тесты формы/градиенты; память растёт в K раз — ограничить
  ветвление одним блоком/слоем.
- **Проверка:** алгоритмические/планировочные задачи, многошаговая
  согласованность; сравнение с обычным блоком при равных параметрах.
  Риски: compute ×K, коллапс ветвей, шум градиента.
- **Ожидание:** качество на задачах с планированием/неоднозначностью.

### 3.5. Динамическая иерархическая сегментация внутри модели

- **Суть:** вместо фиксированных токенов модель учится split/merge-гейтами
  строить сегменты (токен → фраза → абзац) и считать внимание на выбранной
  гранулярности с обратимым пулингом.
- **Отличие:** byte/token-level LM и фиксированные патчи (ViT/BLT) не имеют
  обучаемых обратимых границ внутри причинного прохода; здесь границы
  выбираются по содержанию и могут менять гранулярность.
- **Код:** `SegmentPooler` источник `(batch, seq, d)`: boundary-логиты из
  соседних скрытых состояний (`MLP([h_t, h_{t+1}])`), soft/straight-through
  пулинг в сегменты (среднее/внимание), иерархия из 2 уровней, обратный
  unpolling для residual; внимание — по сегментам/токенам. Сначала —
  обучение на фиксированной длине 64, потом 256; тесты на причинность
  (нельзя смотреть в будущее) и permutation/длину.
- **Проверка:** длинный контекст, retrieval, шум/опечатки; метрики
  качество/скорость/память. Риски: дискретные границы, сложность backward,
  нестабильность на малых данных.
- **Ожидание:** эффективность на длинных последовательностях (меньше
  токенов после пулинга), потенциально лучше перенос на шум.

### 3.6. Гиперсеть «контекст → low-rank веса» (context-to-weights)

- **Суть:** маленькая гиперсеть превращает сжатый контекст (префикс/документ)
  в low-rank поправки `A_l, B_l` к весам блоков **во время forward**, без
  fine-tune и тест-тайм градиентов; адаптация под документ/задачу.
- **Отличие:** LoRA/адаптеры обучаются офлайн, fast weights/TTT обновляют
  веса градиентом; здесь low-rank дельты генерируются гиперсетью из
  контекста за один проход.
- **Код:** `ContextHyperNet` (2–3 слоя MLP/attention over summary) →
  для каждого целевого Linear (`q/k/v/o/ffn`) генерировать `A_l (r×d)`,
  `B_l (d×r)`; в `Linear::forward` добавить ветку
  `y = x W^T + scale * (x B^T) A^T` (или применять к выбранным слоям);
  контекст-саммари — пул/рекуррентное состояние предыдущего сегмента.
  Тесты: градиенты по гиперсети/контексту, inference-кэш саммари, отсутствие
  утечки будущего (causal).
- **Проверка:** длинные документы, следование инструкциям/стилю, адаптация
  к новому сегменту; сравнение с обычным attention при равных параметрах.
  Риски: нестабильность, вырождение в обычное внимание/константу, стоимость
  генерации дельт на сегмент.
- **Ожидание:** ниша — адаптация под контекст без роста KV.

### 3.7. Дифференцируемая регистровая машина (soft register file)

- **Суть:** небольшой набор регистров обновляется выбранными через
  Gumbel/straight-through операциями (`copy`, `add`, `compare`, `swap`),
  встроенными в блок трансформера; регистры доступны следующим слоям.
- **Отличие:** NTM/DNC существуют, но здесь минимальный набор операций и
  современный блок-трансформер с обучаемым выбором операций; фокус на
  алгоритмическом обобщении при крошечных параметрах.
- **Код:** `RegisterFile` в `model.cpp`/`ops/register.*`: R регистров
  `(batch, R, d)`, MLP выдаёт логиты операций и индексы (Gumbel-softmax),
  мягкое исполнение операций (взвешенная сумма результатов), запись в
  регистры с гейтом; чтение — cross-attention/конкатенация. Тесты:
  причинность, градиенты через soft-операции, детерминизм inference.
- **Проверка:** copy, сортировка, арифметика на маленьких синтетических
  задачах; сравнение с обычным трансформером на тех же данных. Риски:
  дискретные градиенты, хрупкость, взрыв сложности.
- **Ожидание:** алгоритмическое обобщение/точные вычисления, не общий LM.

### 3.8. Что проверить до запуска любой из идей

- Патентно-литературный обзор (MLA/TTT/Titans, VSA/HRR, NTM/DNC, MoE,
  MTP, adaptive compute, BLT/иерархическая токенизация уже существуют).
- Минимальный прототип на синтетической задаче (unit-тест + gradcheck) до
  обучения LM.
- Критерий успеха: не «стало интересно», а измеримое преимущество на
  согласованном протоколе (2000 шагов или synthetic benchmark) при
  сопоставимых параметрах/FLOPs/памяти.

## 4. Код-улучшения общего характера (без новых механизмов)

- **Оценка/данные:** `eval_checkpoint` уже есть; для финалистов — полная
  валидация и опционально второй корпус; в `metrics.json` сохранять
  `eval_batches`, `weight_decay`, `steps`, `lr`.
- **Бенчмарки:** `results/tessera_progress/engineering/README.md` — хранить
  все замеры (включая negative results); для сравнения скорости делать
  повторные замеры на одной загрузке машины, т.к. разброс 5–15%.
- **Banded-attention:** вместо скалярного fused-цикла (не дал ускорения)
  попробовать блочные срезы `Q_block × K_band` с вызовом существующего
  оптимизированного GEMM и `masked_softmax`; `query_offset` для блока
  сдвигать на `q0 - k0`; склеивать выходы `cat`; применять только при
  `stats == nullptr` или собирать диагностику из блоков. Тест на совпадение
  с полным путём (допуск 1e-5) и бенчмарк `wide_hd64` 200 шагов.
- **Chunked GDN:** WY-скан по блокам (chunk 16/32) с параллельным
  вычислением внутри блока и последовательным переносом состояния между
  блоками; backward через сохранённые состояния/чекпойнты; тест
  `Nn.GradGatedDeltaNet` + сравнение с текущим `ops/gdn.cpp`; включать
  только если `tessera_hybrid` станет основным кандидатом.
- **Тесты/сборка:** после любых правок конфигов/модели — Debug `ctest` 34/34,
  затем Release AVX2 `train.exe`; новые пресеты — с `static_assert`/тестами
  на `parameter_count`, валидацию и KV-cache.

## 5. Что НЕ делаем сейчас

- Не запускаем 4000/8000-шаговые прогоны (до отдельного решения).
- Не гоним полную валидацию на каждый скрининг (только финалисты).
- Не трогаем `results/reference_5seeds/` (заморожен).
- Не начинаем chunked GDN / banded / long-context, пока не закроем бюджет
  архитектуры на 2000 шагах (если только hybrid не станет главным кандидатом).

## 6. Предложение 21.12.2026: расширенный референс Mistral/DeepSeek

**Уточнение от 21.12.2026:** для Mistral главная цель — не большой
extended-референс, а **проверка правильности нашей реализации Mistral
загрузкой реальных весов** (маленькая модель: `Ministral 3B` 3B, при
недоступности — `Mistral-7B-v0.3` 7.3B, `MistralForCausalLM`, Apache 2.0)
и проверка, что модель работает (forward/generate). Extended-референс
Mistral/DeepSeek — вторичная цель.

**Решение от 21.12.2026 (память ограничена):** запускаем **Q4-версию без
перевода в f32** — через `gguf_generate`/`GgufGemmaRunner` (mmap +
поквантованный `matvec`, без `.llmw` во float32). Выбранный файл:
`out/models/Ministral-3b-instruct.Q4_K_M.gguf` (~1.997 ГБ,
`QuantFactory/Ministral-3b-instruct-GGUF`, старый Ministral 3B 2024:
`general.architecture="llama"`, `tokenizer.ggml.model="llama"`
(SentencePiece), 14 слоёв, hidden 4096, 32 головы / 8 KV, vocab 32000,
`rope_theta=10000`, `output.weight` отдельно → `tie_embeddings=false`).

Что уже сделано в коде под этот путь:
- `src/serialize/gguf_import.cpp`: `read_gguf_config` принимает
  `general.architecture="llama"` (Llama/Mistral): `kRmsNorm`, `SwiGlu`,
  `scale_embeddings=false`, `qk_norm=false`, `attention_bias/mlp_bias=false`
  (по отсутствию тензоров), `tie_embeddings` по наличию `output.weight`;
- `src/infer/gguf_runner.cpp`: для `general.architecture="llama"` добавлен
  `apply_rope_pairs_ext` — RoPE по соседним парам `(2p, 2p+1)`
  (`LLAMA_ROPE_TYPE_NORM`; в GGUF Q/K уже переставлены конвертером llama.cpp),
  а не по половинкам, как у Gemma/Qwen; квантованный проход поддерживает
  `Q4_K`/`Q6_K`/`Q5_K`/`Q8_K`/`Q4_0`/`Q8_0` и др. без f32-копии;
- Debug и Release цели `gguf_info`/`gguf_generate` собраны;
- добавлен тест `GgufImport.ReadsLlamaMistralConfig` (синтетический GGUF
  `general.architecture="llama"`: проверяет `kRmsNorm`, `SwiGlu`,
  `scale_embeddings=false`, отсутствие bias/QK-нормы, `tie_embeddings=false`,
  `head_dim`, `rope_theta`), проходит (`GgufImport` 10/10).

### Проверка Q4 Ministral 3B (выполнено 21.12.2026)

- **Файл:** `out/models/Ministral-3b-instruct.Q4_K_M.gguf`, 1 997 337 472
  байт; SHA-256 `88d665cbee7f074f3b283c64d0ea5c356c5d923d635c9ab65d5c17329d41f734`
  совпал с LFS-хэшем HF.
- **`gguf_info`:** `general.architecture="llama"`, 14 слоёв, context 131072,
  embedding 4096, feed_forward 14336, heads 32 / KV 8, rope.freq_base 10000,
  rms_eps 1e-5, vocab 32000, 129 тензоров: `Q4_K` / `Q6_K` / `F32`;
  `tokenizer.ggml.model="llama"` (SentencePiece), bos=1, eos=2.
- **`gguf_generate --raw --threads 4`** (жадный выбор, окно 256, 12 токенов):
  форма `vocab=32000 d_model=4096 layers=14 heads=32/8 head_dim=128
  ffn=14336 ctx=256 norm=rms/pre pos=rope ffn_kind=swiglu untied
  params=3315716096`; вес **1 997 337 472 байт (mmap, без float32)**; KV-кэш
  28.0 МБ; затравка `"The capital of France is"` → 6 токенов.
  Ответ: **`located in the heart of the French Capital of France, France`**
  (осмысленное продолжение, жадный выбор даёт повторы — нормально для
  temperature=0).
- **Время:** затравка 6 ток. — 32.4 с (0.18 ток/с), генерация 12 ток. —
  28.1 с (2339 мс/ток, 0.43 ток/с), всего 60.5 с. Медленно, потому что
  `GgufGemmaRunner` — скалярный построчный `matvec` с деквантом на лету, а
  не оптимизированный AVX2 GEMM; для проверки правильности это не важно,
  для скорости — отдельная задача.
- **Вывод:** реализация Mistral/Llama в нашем `ModelConfig`/GGUF-пути
  корректна: реальные веса загружаются, конфиг и форма совпадают, модель
  выдаёт связный текст. Запуск идёт **без перевода в f32 и без `.llmw`**,
  вписывается в ограниченную память. Логи: `out/models/gguf_info.log`,
  `out/models/ministral_smoke.log` (копии —
  `results/tessera_progress/mistral_q4/`).

HF-путь (`import_hf` с sharded safetensors) остаётся необязательным: он
требует перевода в float32 (~12 ГБ для 3B) и при нехватке памяти не
используется.

Статус: обсуждается с пользователем. Существующий `results/reference_5seeds/`
не трогаем; для новых архитектур заводим отдельный замороженный набор
`results/reference_extended_5seeds/` (тот же основной протокол 2000 шагов,
5 сидов `1234–1238`, Release AVX2).

- **Состав (предложение):**
  - `mistral_dense` — Mistral-стиль: RMSNorm, SwiGLU, RoPE, GQA, sliding
    window (все/часть слоёв), `qk_norm=false`; масштабы ~0.26M, ~0.87M,
    ~1.54M для сравнения с существующими бюджетами;
  - `mixtral_moe` — top-2 MoE (4/8 экспертов) поверх Mistral-стиля;
  - `deepseek_mla` — DeepSeek-стиль с MLA (низкоранговый латент K/V +
    decoupled RoPE), ~0.26M и ~1.54M;
  - `deepseek_moe` — DeepSeekMoE: fine-grained эксперты + shared expert,
    aux-loss-free балансировка; опционально `deepseek_v3_lite` = MLA + MoE;
  - MTP — как вспомогательный aux-loss вариант, не отдельный пресет.
- **Этапы:** (1) Mistral dense — почти всё есть в `ModelConfig`/`Model`
  (новые пресеты + тесты + 5 seeds); (2) MLA — новые проекции и латентный
  `KvCache`, тесты gradcheck/cache/`kv_bytes`; (3) Mixtral/DeepSeekMoE —
  роутер, shared expert, балансировка, тесты; (4) MTP; (5) заморозка
  extended reference, README/сводка, обновление docs.
- **Честность:** это маленькие синтетические пресеты (1024 vocab, seq 64,
  d_model/FFN под ~0.26–1.54M), а не реальные веса Mistral/DeepSeek;
  отличия от оригинальных архитектур и уровень точности фиксируем в
  `results/reference_extended_5seeds/README.md`.
- **Код-заметки:** Mistral — пресеты в `src/nn/config.cpp`, тесты
  `Model.TesseraPresets...`/`ForwardMatchesKvCache`; MLA — поля
  `mla_kv_rank`/`mla_rope_dim` в `ModelConfig`, проекции в `Attention`,
  латент в `KvCache`, обратная совместимость чекпоинтов; MoE — новый
  `MoEFeedForward`, поля `n_experts/top_k/shared_experts`, логирование
  загрузки экспертов; MTP — `mtp_weight` в `TrainConfig` и aux-голова.
- **Реальные модели Mistral (ориентир, по Mistral Docs/HF на 2026):** это не
  одна модель, а несколько архитектурных классов: плотные decoder-only
  трансформеры (Mistral 7B v0.1/v0.2/v0.3, Mistral NeMo 12B, Mistral Small
  3/3.1/3.2/4, Codestral 22B/25.01, Mathstral 7B, Magistral Small, Devstral
  Small, Ministral 3B/8B/14B), разреженные MoE (Mixtral 8x7B — top-2 из 8
  экспертов, 46.7B total/12.9B active; Mixtral 8x22B — 141B/39B; новые
  Mistral 5 Nano/Flash по docs — open-weight MoE), SSM/Mamba (Codestral
  Mamba 7B), мультимодальные (Pixtral 12B/Large, Ministral 3 с vision),
  аудио (Voxtral), OCR/embeddings/moderation/time-series (Timestral,
  Crashstral). Крупные/коммерческие Mistral Medium/Large и часть новых
  моделей могут быть API-only или под research-лицензией; на платформе
  Mistral также хостятся чужие модели (DeepSeek, GLM) — это не Mistral
  architecture. Для нашего текстового референса достаточно двух классов:
  `mistral_dense` (аналог Mistral 7B/Small/NeMo) и `mixtral_moe` (top-2);
  Mamba/мультимодальность — отдельные ветки, не обязательные для TinyShakespeare.

## 7. DeepSeek MLA: реализовано (21.12.2026)

Первый этап DeepSeek-референса — `deepseek_mla` (dense MLA без MoE).

- **Конфиг** (`src/nn/config.h/.cpp`): добавлены `mla_kv_rank` и
  `mla_rope_dim` (+ `uses_mla()`, override-ключи `mla_kv_rank`/
  `mla_rope_dim`). Валидация MLA требует: `mla_kv_rank>0`, чётный
  `mla_rope_dim>0`, `mla_rope_dim <= head_dim`, `n_kv_heads == n_heads`,
  RoPE, обычный RMSNorm, SwiGLU, pre-norm, без bias/QK-нормы/V-нормы/
  output gate/shared-KV/rope_scaling/partial_rope/sliding window/Qwen3.5/
  Gemma4-механизмов.
- **Пресет `deepseek_mla`**: `vocab=1024, d_model=128, n_layers=6,
  n_heads=4, n_kv_heads=4, head_dim=64, ffn_hidden=385, mla_kv_rank=16,
  mla_rope_dim=16, rope_theta=10000, tied embeddings` → **1 535 968
  параметров** (паритет с `gemma3` 1 535 872 / `tessera_wide_hd64`
  1 535 878). Имя доступно в `ModelConfig::by_name` и `train`.
- **`Attention`** (`src/nn/model.h/.cpp`): отдельная ветка `forward_mla`:
  - Q nope: `query_` → `n_heads * head_dim`; Q rope: `mla_q_rope_` →
    `n_heads * mla_rope_dim` (RoPE по головам);
  - KV: `mla_kv_down_` (`d_model → rank`) → RMSNorm (`mla_kv_norm_`) →
    `mla_k_up_` и `mla_v_up_` (`rank → n_heads * head_dim`);
  - K rope: `mla_k_rope_` (`d_model → mla_rope_dim`) общий на токен,
    RoPE, broadcast на головы;
  - scores = `q_nope·k_nope + q_rope·k_rope`, scale по умолчанию
    `1/sqrt(head_dim + mla_rope_dim)`, causal `masked_softmax`, output
    projection; `key_`/`value_` для MLA не создаются.
- **`KvCache`** (`src/nn/kv_cache.h/.cpp`): для MLA-слоёв хранит только
  латент `(batch, capacity, rank)` и общий `k_rope`
  `(batch, capacity, mla_rope_dim)`; новый `append_mla`, `kv_bytes()`
  учитывает только эти буферы; для `deepseek_mla` (batch=1, ctx=64) —
  **49 152 байта** (6 × 64 × (16+16) × 4) вместо полного K/V.
- **Чекпоинт:** формат поднят до **v11** (пишутся `mla_kv_rank`,
  `mla_rope_dim`); старые v1–v10 читаются (тест
  `Train.ReadsOlderCheckpointFormat` обновлён).
- **Тесты:** `Model.DeepSeekMlaPresetAndKvCacheMatches` (форма/полный
  forward vs пошаговый кэш/reset/prefill, отсутствие обычных key/value),
  `Model.DeepSeekMlaBackwardIsFinite` (backward, все параметры получают
  конечные градиенты, включая `mla_*`), `Model.DeepSeekMlaValidationRejectsBadConfigs`,
  `Infer.CacheAllocatesOnlyNeededKvBuffers` (+49 152 байт для MLA);
  полный Debug `ctest` — **34/34**.
### DeepSeekMoE: реализовано (21.12.2026)

- **Поля конфига:** `n_routed_experts`, `top_k_experts`, `n_shared_experts`,
  `moe_ffn_hidden`, `moe_sigmoid_score`, `moe_aux_loss_coef`,
  `moe_routed_scale` (+ override-ключи, `uses_moe()`, валидация).
- **`MoEFeedForward`** (`src/nn/model.h/.cpp`): router `d_model→n_experts`
  (без bias); top-k по логитам; softmax (V2) / sigmoid (V3); нормировка
  выбранных весов + `moe_routed_scale`; routed-эксперты — `Mlp` (SwiGLU)
  ширины `moe_ffn_hidden`; shared-эксперты — один `Mlp` ширины
  `moe_ffn_hidden * n_shared_experts`; для V2 aux-loss подмешивается в
  `Model::loss` через `std::vector<Var>* moe_aux_losses`, `stats->cross_entropy`
  остаётся чистой CE. Параметры: `block.i.moe.router.*`,
  `block.i.moe.experts.<e>.*`, `block.i.moe.shared.*`; dense `.mlp.` у MoE
  отсутствует.
- **Пресеты:**
  - `deepseek_v2`: MLA + MoE 8 routed top-2 + 2 shared, `moe_ffn_hidden=38`,
    softmax, `moe_aux_loss_coef=0.01`, `routed_scale=1` →
    **1 530 592 параметра**;
  - `deepseek_v3`: MLA + MoE 8 routed top-2 + 1 shared, `moe_ffn_hidden=41`,
    sigmoid, `routed_scale=2.5`, `moe_balance_bias_gamma=0.001`,
    `mtp_depth=1`, `mtp_loss_weight=0.3` → **1 538 320 параметров**
    (в т.ч. MTP 33 024 и 6×8=48 non-trainable `balance_bias`).
- **MTP:** поля `mtp_depth` (пока только 0/1) и `mtp_loss_weight`; в
  `Model::forward` при переданном `moe_aux_losses` (`Model::loss`) голова
  строит `[RMSNorm(hidden_t); RMSNorm(Emb(t+1))] → Linear(2d→d) → общая
  выходная голова`, CE на `t+2` с весом `mtp_loss_weight` добавляется в
  `Model::loss` (не в `stats->cross_entropy`). Параметры: `mtp_h_norm`,
  `mtp_e_norm`, `mtp_proj.*`.
- **Aux-loss-free bias (DeepSeek-V3):** поле `moe_balance_bias_gamma`
  (0 — выкл., V3: 0.001, требуется sigmoid-скоринг); в `MoEFeedForward`
  non-trainable буфер `balance_bias_` (shape `[n_routed_experts]`, нулевой
  на старте), при выборе top-k сравнивается `sigmoid(router) + bias`
  (в гейт bias не входит). После `optimizer.step()` вызывается
  `Model::update_moe_balance_bias()`: по статистике последнего обучающего
  forward bias перегруженных экспертов уменьшается на `gamma`, недогруженных
  увеличивается на `gamma`. Буфер входит в `parameters()` и чекпоинт, но не в
  `trainable_parameters()`.
- **Чекпоинт:** формат **v14** (v11 MLA, v12 MoE, v13 MTP, v14 gamma);
  старые v1–v10 читаются; тест `Train.ReadsOlderCheckpointFormat` обновлён с
  v12/v13/v14.
- **Тесты:** `Model.DeepSeekMoePresetsWork` (пресеты/параметры/уникальные
  имена/отсутствие dense mlp, forward vs пошаговый KV-кэш для V2 и V3,
  backward с конечными градиентами, aux-loss V2, MTP-потери V3 и обновление
  `balance_bias`); `Train.DeepSeekPresetsTrainAndCheckpoint` (обучение +
  сохранение/чтение чекпоинта + сверка логитов для
  `deepseek_mla`/`v2`/`v3`); Model — 34/34, Train — 36/36.
- **Текущие упрощения/отклонения (зафиксировано):**
  - MoE-проход плотно считает всех экспертов и умножает на нулевые гейты
    (вместо sparse-gather) — для tiny-модели проще и корректно по градиентам;
  - aux-loss-free bias V3 — упрощённая версия (знаковый шаг ±gamma по
    среднему числу токенов на эксперта за батч; в resume-снимке trainer не
    сохраняется);
  - MTP — упрощённая голова (один Linear 2d→d + общая выходная голова),
    без полного transformer-блока MTP;
  - aux-loss V2 — упрощённая формула
    `coef * n_experts * Σ f_i * mean_prob_i` (f_i по top-k назначениям).

### Mistral (21.12.2026)

- **Пресет `mistral_dense`**: Mistral 7B-style dense —
  `vocab=1024, d_model=128, n_layers=6, n_heads=4, n_kv_heads=2,
  head_dim_override=64, ffn_hidden=296, RMSNorm, SwiGLU, RoPE theta=10000,
  norm_eps=1e-5, untied embeddings (lm_head), без bias и QK-нормы` →
  **1 535 616 параметров** (в бюджете `gemma3` 1 535 872; −256).
  Sliding-window Mistral 7B (4096) на `ctx=64` не срабатывает → полное
  внимание. Алиасы в `by_name`: `mistral_dense`, `mistral-dense`, `mistral`.
- **Тесты:** `Model.MistralDensePresetAndKvCacheMatches` (параметры/алиасы/
  forward vs пошаговый KV-кэш), `Train.MistralPresetTrainsAndCheckpoints`
  (обучение + сохранение/чтение чекпоинта + сверка логитов).
- **План:** прогон `22_mistral_dense` на **5 сидах 1234–1238** в общем
  протоколе; при желании позже `mixtral_moe` (top-2 MoE на `MoEFeedForward`).

### Итоги DeepSeek/Mistral на 5 сидах (21.12.2026)

Все четыре прогона завершены на **5 сидах 1234–1238** (как Gemma/Qwen/Tessera
в `reference_5seeds`); 2 сида использовались только для раннего скрининга MLA.
Сводная таблица — `results/tessera_progress/family_comparison.md` (15 строк,
110 прогонов; скрипты `make_summary.ps1`, `make_family_comparison.ps1`).

- `19_deepseek_mla` (1 535 968): **3.71915 ± 0.01928**, ppl 41.24, acc
  25.21%, top-5 45.85%, MRR 0.3553, BPB 2.2705, ctx 0.1229, 608.7 с — хуже
  `gemma3`/`mistral_dense`/`tessera_wide_hd64` на +0.119…+0.131 ната; KV-кэш
  49 152 Б.
- `20_deepseek_v2` (1 530 592): **3.82123 ± 0.02217**, ppl 45.67, acc 23.37%,
  BPB 2.3328, 671.1 с — MoE хуже чистой MLA на +0.1021 ната.
- `21_deepseek_v3` (1 538 320): **3.83068 ± 0.01713**, ppl 46.10, acc 23.46%,
  BPB 2.3385, 680.5 с — с bias+MTP не лучше V2 (+0.0094, в пределах разброса)
  и хуже MLA на +0.1115 ната.
- `22_mistral_dense` (1 535 616): **3.60041 ± 0.01718**, ppl 36.62, acc
  26.80%, top-5 47.27%, MRR 0.3706, BPB 2.1980, ctx 0.1551, 429.4 с — лучшая
  из новых: отставание от `gemma3` 3.58861 всего +0.0118 ната, от
  `tessera_wide_hd64` 3.59115 +0.0093; заметно быстрее (429 с против 524 с).

**Порядок моделей по val loss на 5 сидах (2000 шагов, default lr):**
`gemma3` 3.58861 → `tessera_wide_hd64` 3.59115 → `mistral_dense` 3.60041 →
`deepseek_mla` 3.71915 → `gemma2` (0.87M) 3.73043 → `deepseek_v2` 3.82123 →
`deepseek_v3` 3.83068 → `gemma4` 4.03292 → `gemma1` 4.03702 →
`tessera_hybrid` 4.29267 → `qwen35` 4.29797 → `qwen3` 4.32008 →
`tessera_shared` 4.35626 → `tessera_long` 4.36638 → `qwen2` 4.37103 →
`tessera` 4.41350. (Бюджетные `17`/`18` с lr=4e-4/5e-4 — отдельная ветка.)

### Осталось по DeepSeek/Mistral

- DeepSeek: опционально позже `deepseek_moe` (MoE без MLA),
  `deepseek_v3_2_sparse` (DSA), V4/V4.1; более точная MTP-структура и
  проверка bias на больших шагах/бюджете.
- Mistral: опционально позже `mixtral_moe` (top-2 MoE) на 5 сидах.

## 8. Альтернативное хранение эмбеддингов и приоритетный план (21.12.2026)

### 8.1. Способы хранить эмбеддинги иначе

- **Tied embeddings:** общая таблица `vocab×d` для входа и `lm_head`; уже
  используется почти везде, но `mistral_dense` — untied. Вариант
  `34_mistral_tied`: tied + `ffn_hidden=353` → ровно **1 535 872**
  параметра (паритет с `gemma3`).
- **Факторизованные (low-rank) tied-эмбеддинги (ALBERT-style):** хранить
  `E_low (vocab×r)` + `V (r×d)`, вход = `lookup(E_low)@V`, выход =
  `(hidden@V^T)@E_low^T`. На базе `28_budget_4l_wide_hd64` (`vocab=1024,
  d=128, 1 536 132`):
  - `r=64`: 65 536 + 8 192 = 73 728 вместо 131 072 (−57 344); `ffn_hidden`
    657→694, бюджет ~1 535 620;
  - `r=32`: 32 768 + 4 096 = 36 864 (−94 208); `ffn_hidden` 657→718,
    бюджет ~1 535 620; выходная голова дешевле ~в 3 раза по FLOPs.
  - Требуется поле конфига (например, `embedding_rank`), чекпоинт v15,
    тесты forward/backward/cache; эксперименты `35_lowrank_emb_r64_4l` и
    `36_lowrank_emb_r32_4l` (2 сида скрининг → 5 + fullval при пользе).
- **Квантизация таблицы:** int8/int4 per-row/per-channel хранение, деквант
  при lookup; экономия памяти/чекпоинта в 2–4×, для инференса/export.
  В обучении — мастер-копия fp32 + sparse-обновления. Не уменьшает число
  параметров, поэтому не про val loss; `40_quantized_embeddings` — после
  фиксации архитектуры.
- **Хеш-эмбеддинги / VQ / Product Quantization / PKM:** меньшие таблицы с
  коллизиями/кодбуками/большими банками; полезны для `vocab` 100k+ или
  жёсткой памяти, для `vocab=1024` ожидаемо проигрывают по качеству.
- **Byte-level / tokenizer-free композиция:** маленькая таблица байтов/сабвордов
  + энкодер; радикально меняет токенизацию/длину последовательности —
  несовместимо с замороженным протоколом, отдельная ветка.
- **Выходная голова:** adaptive/hierarchical/sampled softmax — только для
  больших словарей; low-rank выход покрывается факторизованными tied
  эмбеддингами.

### 8.2. Отсортированный план по перспективности

**Сделано / не повторяем:** 1–32; чемпион fullval — `28_budget_4l_wide_hd64`
(3.50542 ± 0.01000), лучший 8-батчевый — `31_budget_wide_hybrid`
(3.38994 ± 0.01063, fullval 3.52436 ± 0.00602).

**Быстрые тактические добивки (дёшево, до/рядом с Tier 1):**
`lr` 6e-4/8e-4 для `28_4l` и `31_hybrid` (2 сида); sweep глубины 3L/2L
(`ffn_hidden≈962/1571`, ~1.536M) — если 3L продолжит тренд 8→6→4, иначе
зафиксировать `28_4l`.

**Tier 1 — новые механизмы/подходы первыми:**
1. `34_mistral_tied` — tied + `ffn_hidden=353` (1 535 872), только пресет.
2. `35_lowrank_emb_r64_4l` / `36_lowrank_emb_r32_4l` — факторизованные
   tied-эмбеддинги с компенсацией в FFN; чекпоинт v15.
3. `37_cross_layer_memory_bus` — `CrossLayerMemory`: ранние слои пишут банк
   rank r, поздние читают cross-attention; прототип + тесты причинности/
   cache, затем 2 сида против `28_4l`.

**Tier 2 — средняя цена/риск, польза для длинного контекста/памяти:**
4. `38_event_memory` — surprise-gated event memory (сначала synthetic recall).
5. `39_hierarchical_segmentation` — динамические split/merge-сегменты
   (сначала synthetic causality/длина).
6. `40_quantized_embeddings` — int8/int4 хранение таблицы для inference/export.

**Tier 3 — позже (нишевые/дорогие/рискованные):**
7. `41_phasor_attention` — ops+backward, synthetic binding/recall.
8. `42_context_to_weights` — гиперсеть «контекст → low-rank веса».
9. `43_latent_branching` — K латентных ветвей (compute ×K).
10. `44_register_file` — soft register file для алгоритмической синтетики.

**Tier 4 — отложено:** hash/VQ/PQ/byte-level/PKM эмбеддинги;
adaptive/hierarchical/sampled softmax; `33_gemma_align`; `mixtral_moe`;
`deepseek_moe`/`v3_2_sparse`/V4; long-context `seq 256/512/1024`, chunked
WY-скан GDN, блочный/IO-aware attention (поднять в Tier 2, если цель
смещается в длинный контекст).

## 9. Свежие идеи механизмов (22.12.2026, до prior-art проверки)

Оговорка: «никем никогда не применялось» без патентно-литературного обзора
гарантировать нельзя. У идей есть родственники (predictive coding,
fast weights/TTT, NTM/DNC, k-WTA/sparse coding, CPC/InfoNCE, adaptive
compute, xLSTM/SSM), но конкретные комбинации ниже — неочевидные и
проверяемые. Перед реализацией — prior-art check, synthetic/unit-тест,
затем 2 сида скрининга против `28_4l` (5 сидов + fullval при пользе).
Полный согласованный протокол (по одному механизму, git-ветки от baseline,
обязательные тесты, критерии скрининга/расширения, сравнение с Gemma/Qwen/
DeepSeek/Mistral/Tessera, сохранение negative results) — в `PLAN.md`,
раздел «Протокол выполнения механизмов 45–53 (согласовано 22.12.2026)».

### 9.1. Contrastive predictive coding aux-loss (`45_cpc_aux`)

- **Суть:** не менять архитектуру; добавить InfoNCE между скрытым `h_t`
  (или слоем `l`) и скрытым `h_{t+k}` как позитивом, отрицательные —
  сдвинутые/случайные позиции того же батча. Вес 0.05–0.2.
- **Почему может сработать:** дополнительный сигнал о долговременной
  структуре без новых параметров на инференсе; улучшает представления
  для BPB/context gain на маленьком корпусе.
- **Проверка:** 2 сида против `28_4l` на 2000 шагах; смотреть val loss,
  BPB, context gain.
- **Риск:** шумный aux-loss, нужно temperature/нормировка.
- **Приоритет:** 1 (самый дешёвый).
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:cpc_weight=0.1` (1 536 132 параметра),
  `cpc_horizon=4`, `cpc_temperature=0.1`: **3.39715 ± 0.01850** против
  `28_4l` 3.39141 ± 0.00550 (Δ +0.0057; 1235 лучше на −0.0035, 1234 хуже
  на +0.0149; BPB/context gain не улучшились). Ничья/чуть хуже, в 5 сидов
  не добираем; ветка `mech/45-cpc-aux`, negative result сохранён.

### 9.2. Sparse dictionary FFN через k-WTA (`46_kwta_ffn`)

- **Суть:** FFN = overcomplete словарь `D (m×d)` + разреженный код
  `a = top-k(W h)` (k-WTA, soft-threshold/STE), `y = D a`; без отдельного
  router/экспертов. `m ≈ 2–4×ffn_hidden`, k=4/8/16, бюджет ~1.536M.
- **Почему может сработать:** общий словарь покрывает больше «навыков»,
  чем dense FFN; разреженность естественна и интерпретируема.
- **Проверка:** сравнение с dense FFN `28_4l` при равных параметрах;
  контроль мёртвых атомов (usage-loss/инициализация).
- **Риск:** мёртвые словарные атомы, нестабильность top-k.
- **Приоритет:** 1–2.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn=kwta,kwta_dict=985,kwta_topk=8`
  (1 535 620 параметров; hard top-k + STE): **3.49772 ± 0.02490** против
  `28_4l` 3.39141 ± 0.00550 (Δ **+0.1063**; оба сида хуже; ppl 33.05,
  acc 28.22%, BPB 2.1353, update_ratio ~0.00025 против ~0.00227).
  Negative result: заменa dense SwiGLU на k-WTA словарь при равном бюджете
  существенно хуже; в 5 сидов не добираем. Ветка `mech/46-kwta-ffn`.

### 9.3. Signed / inhibitory event memory (`47_signed_event_memory`)

- **Суть:** в event memory кроме возбуждающих слотов хранить тормозящие
  (anti-events: частые шаблоны/служебные токены); чтение
  `score = sim(q,event) − λ·sim(q,inhibitory)`, запись по surprise с
  конкуренцией банков.
- **Почему может сработать:** обычная память разбавляется шаблонами;
  тормозящий банк обостряет доступ к редким событиям.
- **Проверка:** synthetic needle-in-haystack с шумными повторами, затем
  LM/длинный контекст.
- **Риск:** коллапс в нулевое чтение, нужна нормировка/λ-контроль.
- **Приоритет:** 2–3.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=649,event_memory_rank=16,event_memory_layer=1,event_memory_inhibitory=1,event_memory_lambda=1.0`
  (1 536 133 параметра): **3.39287 ± 0.01564** против `28_4l`
  3.39141 ± 0.00550 (Δ +0.0015; 1235 лучше на −0.0057, 1234 хуже на
  +0.0086; BPB 2.0713, acc 30.05%, update_ratio 0.00381). Ничья/чуть хуже,
  разброс вырос; в 5 сидов не добираем. Ветка `mech/47-signed-event-memory`.

### 9.4. Predictive-error residual stream / «delta-слои» (`48_predictive_error_residual`)

- **Суть:** дешёвый предиктор `P_l` (low-rank/EMA) предсказывает выход
  подслоя; слой работает с инновацией `e = h − P_l(h)`, остаток
  `h' = P_l(h) + block(e)` (или attention/FFN видят дельту).
- **Почему может сработать:** residual-поток сильно коррелирован по
  глубине; вычитание предсказуемой части повышает контрастность признаков
  и обусловленность без роста параметров.
- **Проверка:** low-rank предиктор (rank 8/16) на 1–2 слоях `28_4l`;
  контроль норм/градиентов; 2 сида.
- **Риск:** вырождение в тождество; нужен нелинейный/EMA-вариант.
- **Приоритет:** 2.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=654,delta_rank=16,delta_layer=2`
  (1 535 620 параметров; token-wise low-rank предиктор без EMA): **3.39897 ±
  0.01739** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0076; 1234 хуже на
  +0.0160, 1235 лучше на −0.0009; BPB 2.0750, context gain 0.1649).
  Ничья/хуже, в 5 сидов не добираем. Ветка `mech/48-predictive-error-residual`.

### 9.5. Обучаемые орто-фреймы между слоями (`49_ortho_frames`)

- **Суть:** перед/после блока — обучаемое почти-ортогональное
  преобразование residual (произведение Householder-отражений или
  Cayley-матрица низкого ранга), возможно token-conditioned через общий
  low-rank контекст.
- **Почему может сработать:** декорреляция каналов по глубине,
  стабилизация норм/квантования, дёшево O(d·k).
- **Проверка:** 1–2 транспортных слоя на `28_4l`, 2 сида, контроль
  параметров/FLOPs.
- **Риск:** может оказаться перепараметризацией.
- **Приоритет:** 3.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_ortho` (`ffn_hidden=656,ortho_rank=6,ortho_layers={1,2}`,
  1 536 132 параметра): **3.39710 ± 0.00110** против `28_4l`
  3.39141 ± 0.00550 (Δ +0.0057; оба сида хуже; BPB 2.0739, acc 30.31%,
  update_ratio 0.00111). Ортогональность и нормы сохранены, но на
  tiny-протоколе выигрыша нет; в 5 сидов не добираем. Ветка
  `mech/49-ortho-frames`.

### 9.6. Per-channel multi-timescale EMA residual (`50_multiscale_ema`)

- **Суть:** для каналов `d` обучаемые константы времени
  `s_t = α_c·s_{t-1} + (1−α_c)·h_t`, `α_c=sigmoid(θ_c)` (несколько групп
  быстрых/медленных часов); читать `h_t + W s_t`.
- **Почему может сработать:** многомасштабная память без квадратичного
  attention/SSM-ядра; на длинном контексте может заменить часть полного
  внимания.
- **Проверка:** seq 256/512/1024 (после длинного протокола); на seq64
  эффект скорее мал.
- **Риск:** prior art gated/EMA/SSM сильный.
- **Приоритет:** 3 (длинный контекст).
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=650,ema_groups=4,ema_rank=16,ema_layer=1`
  (1 536 132 параметра; 4 группы часов с α≈0.12…0.99): **3.39671 ± 0.01922**
  против `28_4l` 3.39141 ± 0.00550 (Δ +0.0053; 1235 лучше на −0.0044,
  1234 хуже на +0.0150; BPB 2.0736, update_ratio 0.002273). На seq64 —
  ничья/чуть хуже; в 5 сидов не добираем, длинный контекст — отдельный
  этап. Ветка `mech/50-multiscale-ema`.

### 9.7. Adaptive latent lookahead (`51_adaptive_latent_lookahead`)

- **Суть:** для неуверенных токенов (гейт по энтропии/норме/uncertainty)
  запускать K дополнительных шагов маленького shared latent-блока над
  скрытым состоянием, не порождая токены; для уверенных — 0 шагов.
- **Почему может сработать:** распределение вычислений по токенам;
  «второй проход» на структурных/алгоритмических токенах.
- **Проверка:** сначала синтетика (копирование/сортировка/скобки/
  арифметика), потом LM.
- **Риск:** коллапс гейтов, compute ×K, кредит-ассайнмент; prior art
  universal/looped transformers, Coconut.
- **Приоритет:** 3–4.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64_lookahead` (`ffn_hidden=654,lookahead_steps=2,lookahead_rank=17,lookahead_layer=1`;
  1 536 005 параметров; shared low-rank residual + sigmoid per-token gate):
  **3.40130 ± 0.00291** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0099; оба
  сида хуже; BPB 2.0764, context gain 0.1578, update_ratio 0.00344).
  Гейт адаптивный (~11% токенов с g≥0.5, mean 0.26–0.29), но мягкая
  реализация выполняет K шагов для всех токенов; на tiny-протоколе выигрыша
  нет. В 5 сидов не добираем; ветка `mech/51-adaptive-latent-lookahead`.

### 9.8. Writer-reader scratchpad с write-protect (`52_write_protect_scratchpad`)

- **Суть:** регистровый файл/память, где у слота есть обучаемый
  write-protect и read-before-write; мягкие операции
  сохранить/перезаписать/стереть выбираются контрастивным гейтом.
- **Почему может сработать:** наши прототипы 38/39/44 упрощали операции;
  write-protect может дать устойчивую долгую память без коллапса.
- **Проверка:** synthetic copy/associative recall, затем длинный контекст.
- **Риск:** сложность обучения гейтов; prior art NTM/DNC сильный.
- **Приоритет:** 4.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=653,scratch_slots=4,scratch_rank=8,scratch_layer=1`
  (1 536 132 параметра; read-before-write, write-protect, keep/overwrite/erase):
  **3.39903 ± 0.00231** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0076; оба
  сида хуже; BPB 2.0750, context gain 0.1825, update_ratio 0.00329).
  Синтетика copy/recall и `KvCache` корректны, но на tiny-протоколе выигрыша
  нет; в 5 сидов не добираем. Ветка `mech/52-write-protect-scratchpad`.

### 9.9. Отрицательные / анти-эксперты (`53_anti_experts`)

- **Суть:** в FFN/MoE кроме обычных экспертов иметь анти-эксперты, чей
  вклад вычитается с обучаемым gate:
  `y = Σ g_i E_i(x) − Σ g_j⁻ A_j(x)`; или знаковые router-гейты с
  отдельной нормировкой.
- **Почему может сработать:** модель может явно подавлять мешающие
  шаблоны, а не только добавлять поправки.
- **Проверка:** на базе `MoEFeedForward`, 2 сида, параметры в бюджете.
- **Риск:** нестабильность/взрыв, нужна регуляризация.
- **Приоритет:** 4.
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64_anti` (1 536 132 параметра; 2 routed top-2 + 1
  shared + 1 anti, ширина 164, `moe_anti_scale=0.5`, sigmoid-гейты):
  **3.39678 ± 0.00383** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0054; оба
  сида хуже; BPB 2.0737, context gain 0.1811, update_ratio 0.00414).
  Anti-ветка обучается и не взрывается, но сравнение включает dense→MoE;
  matched MoE-контроль без anti не запускался. В 5 сидов не добираем;
  ветка `mech/53-anti-experts`.

**Рекомендуемый порядок:** `45_cpc_aux` → `46_kwta_ffn` →
`47_signed_event_memory` / `48_predictive_error_residual` → (длинный
контекст) `50_multiscale_ema`, `51_adaptive_latent_lookahead` →
`49_ortho_frames`, `52_write_protect_scratchpad`, `53_anti_experts`.

**Итог прогона 45–53 (22.12.2026):** все 9 механизмов реализованы,
протестированы и скринированы на 1234–1235 против `28_4l`; ни один не
победил, в 5 сидов/fullval не добирались. Δ val loss к `28_4l`: `47`
+0.0015 (лучший), `50` +0.0053, `53` +0.0054, `45` +0.0057, `49` +0.0057,
`48` +0.0076, `52` +0.0076, `51` +0.0099, `46` +0.1063. Negative results и
код сохранены в соответствующих ветках `mech/45-cpc-aux` …
`mech/53-anti-experts`; на `main` — baseline `28_4l` и сводные документы.

## 10. Новые принципы-кандидаты (22.12.2026, обсуждение)

Контекст: ретроспектива `results/tessera_progress/postmortem_45_53.md`.
Главный вывод: на 2000 шагах / seq64 / 1.536M узкое место — данные,
оптимизация и перераспределение ёмкости, а не отсутствие «ещё одного
модуля памяти». Поэтому сначала пробуем принципы, не отнимающие FFN и
проверяемые на текущем протоколе; длинный контекст и смелые идеи — позже.
Все идеи имеют prior art; новизна — в конкретной комбинации и проверке.

### 10.1. Tier A — быстрые проверки на 2000/seq64

#### `54_divisive_normalization` — латеральное торможение / делительная нормализация
- **Метафора:** нейронные сети коры и сенсорные системы используют
  gain control: ответ нейрона делится на суммарную активность соседей
  (divisive normalization), что даёт контраст-инвариантность и конкуренцию.
- **Механизм:** для residual/активаций `y_c = x_c / (σ + (Σ_j w_j |x_j|^p)^{1/p})`
  (или пул по каналам/позициям с обучаемым ядром и показателем p); можно
  применить к attention-выходу или FFN. В отличие от RMSNorm, пул
  контекстный (соседние каналы/позиции), параметров почти нет.
- **Проверка:** сначала synthetic gain-control (контраст/насыщение), затем
  `28_4l` + делительная нормализация (0–2 слоя), 2 сида; следить за
  residual RMS/энтропией внимания.
- **Риск/приоритет:** может чрезмерно подавить слабые признаки; малые
  параметры. **Tier A, приоритет 1.**
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=656,divnorm_layers=6,divnorm_targets=3`
  (1 535 116 параметров; `w=softmax(channel_logits)`, `p=2` фиксировано,
  `σ=softplus`, `gain=exp`): **3.39322 ± 0.01149** против `28_4l`
  3.39141 ± 0.00550 (Δ +0.0018; 1235 лучше на −0.0024, 1234 хуже на
  +0.0060; BPB 2.0715, context gain 0.1649). Ничья/в пределах шума;
  в 5 сидов не добираем. Ветка `mech/54-divisive-normalization`.

#### `55_adaptive_attention_temperature` — термодинамическое внимание
- **Метафора:** температура/энтропия в статистической механике: при низкой
  температуре распределение «замерзает» (резкое внимание), при высокой —
  размывается. Уверенный токен должен иметь свою температуру.
- **Механизм:** per-head/per-query обучаемая `τ = softplus(w·h + b)` или
  `1/exp(g)`; `scores/τ`, возможно лёгкий entropy-бонус/штраф; параметров
  единицы на голову (или low-rank). Ноль/константа = baseline.
- **Проверка:** синтетика на «резкое vs размытое» внимание, затем 2 сида на
  `28_4l`; контролировать энтропию/долю attention-массы, не дать схлопнуться
  в one-hot/uniform.
- **Риск/приоритет:** коллапс температуры; **Tier A, приоритет 1–2.**
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=656,attn_temp_layers=14,attn_temp_per_query=true`
  (1 536 132 параметра; per-query `τ=exp(tanh_softcap(hW,2))` на слоях 1–3):
  **3.39941 ± 0.00042** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0080; оба
  сида хуже; BPB 2.0753, context gain 0.1751, update_ratio 0.00377).
  Веса `attn_temp_weight` малы (τ≈1.14–1.31), энтропия внимания почти не
  изменилась; в 5 сидов не добираем. Ветка `mech/55-adaptive-attention-temperature`.

#### `56_sleep_replay` — сон/консолидация (training-time)
- **Метафора:** гиппокамп—неокортекс: во сне мозг повторяет значимые
  эпизоды и консолидирует память; важное/редкое повторяется чаще.
- **Механизм:** без изменения архитектуры и инференса: небольшой replay-буфер
  батчей/окон с приоритетом по surprise (`loss` или `grad_norm` в момент
  прихода); каждые K шагов вставка replay-батча (с тем же lr/clip/wd), можно
  с «консолидацией» — затуханием старого приоритета. Это не меняет число
  параметров и не крадёт FFN.
- **Проверка:** 2 сида против `28_4l` (тот же протокол, тот же корпус);
  логировать долю replay и покрытие редких токенов; отдельно проверить, не
  просто ли это замедление (сравнить при равном числе уникальных батчей).
- **Риск/приоритет:** переобучение на повторах/недообучение свежим данным;
  но это самый дешёвый способ атаковать data-efficiency. **Tier A, приоритет 1.**
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64` + env `LLM_SLEEP_REPLAY=1`, buffer=64, every=8,
  alpha=0.5, decay=0.99 (250 replay-шагов, 12.5%, без изменения модели/чекпоинта):
  **3.39995 ± 0.02300** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0085; 1234
  хуже на +0.0209, 1235 лучше на −0.0038; BPB 2.0756, context gain 0.1952).
  Replay работает (токен-покрытие 0.79, clip=0), но data-efficiency выигрыша
  нет; в 5 сидов не добираем. Ветка `mech/56-sleep-replay`.

#### `57_homeostatic_synaptic_scaling` — гомеостатическая пластичность
- **Метафора:** синаптическое масштабирование (synaptic scaling): нейрон
  поддерживает целевой уровень активности, усиливая слабые и ослабляя
  перевозбуждённые синапсы; это гомеостаз, а не новый блок.
- **Механизм:** адаптивный per-parameter/per-channel weight decay или
  масштаб шага: параметры, которые долго «молчат»/активны, получают разный
  effective wd/lr; целевая активность каналов/нейронов; применять в
  оптимизаторе/trainer, без новых inference-параметров.
- **Проверка:** synthetic на выравнивание активностей каналов, затем 2 сида
  vs `28_4l`; сравнить с простым weight decay и с gradient clipping.
- **Риск/приоритет:** можно стабилизировать мёртвые каналы или помешать
  обучению; **Tier A, приоритет 2 (в паре с 56).**
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64` + env `LLM_HOMEOSTATIC=1`, rate=0.01, target=1.0,
  wd_scale=1.0, step_scale=0.5 (per-row EMA `mean(g²)` для 7 236 строк,
  1 533 440 параметров; модель/чекпоинт v22 не менялись):
  **3.39754 ± 0.02116** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0061; 1234
  хуже на +0.0172, 1235 лучше на −0.0049; BPB 2.0741, context gain 0.1814).
  Контроллер работает (`activity_cv` падает к ~1.10, `wd/lr` множители
  осмысленны), но выигрыша на tiny-протоколе нет; в 5 сидов не добираем.
  Ветка `mech/57-homeostatic-synaptic-scaling`.

#### `58_natural_gradient` — информация/Риманова геометрия
- **Метафора:** градиентный спуск в евклидовой метрике не учитывает кривизну
  параметрического пространства; natural gradient двигается по Fisher-Rao
  метрике (как физическая система по метрике свободной энергии).
- **Механизм:** предобусловливание шага диагональной/блочной Fisher
  (K-FAC-подобное для Linear/attention/FFN) или Shampoo/Muon-подобное
  обновление; без изменения архитектуры; можно только для матриц FFN/ATTN.
  Это training-time, не ломает checkpoint v22 и inference.
- **Проверка:** 2000 шагов vs AdamW `28_4l`, 2 сида; измерить время шага,
  стабильность, чувствительность к lr; если выигрыш только от lr — не
  считать механизмом.
- **Риск/приоритет:** сложнее/дороже шаг; на 1.5M может не окупиться, но это
  principled ответ на «2000 шагов и узкое место оптимизации». **Tier A,
  приоритет 2–3.**
- **Результат (22.12.2026, скрининг 1234–1235):**
  `tessera_4l_wide_hd64` + `LLM_NATURAL_GRADIENT=1` (Muon-подобный
  спектральный preconditioner, 28 матриц / 1 402 368 параметров, ns_steps=3,
  freq=1, scale=1.0, eps=1e-8, clamp=8; модель/чекпоинт v22 не менялись):
  **3.38297 ± 0.01774** против `28_4l` 3.39141 ± 0.00550 (Δ **−0.0085**;
  1234 ничья +0.0002, 1235 лучше −0.0171; BPB 2.0652, acc 30.80%,
  context gain 0.1747). Слабый положительный сигнал/ничья с высокой
  дисперсией; 5 сидов не запускались (нет устойчивости на обоих сидах),
  накладные расходы NG ~+104 с optimizer-времени. Ветка
  `mech/58-natural-gradient`.

### 10.2. Tier B — длинный контекст / алгоритмическая синтетика

#### `59_wavelet_lifting` — ренормгруппа / обратимый multi-resolution
- **Метафора:** RG/вейвлеты: на каждом масштабе выделяем грубый тренд и
  детали; в отличие от lossy-сегментации (39), lifting-схема обратима.
- **Механизм:** обучаемые lifting-шаги над последовательностью: split
  чётных/нечётных → predict (малая MLP/linear) → update; несколько уровней;
  residual-поток получает точные multi-scale признаки. Можно causal-вариант
  с задержкой/маской. Новых «памятных» слотов нет, вычисление O(L log L).
- **Проверка:** синтетика copy/needle на длинных seq (256/512/1024) после
  введения длинного протокола; на seq64 — только как быстрый пилот.
- **Риск/приоритет:** сложная причинность; **Tier B, приоритет 2.**
- **Результат (22.12.2026, seq64-пилот 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=649,wavelet_rank=8,wavelet_levels=3,wavelet_layer=1`
  (1 536 132 параметра; causal lifting, 3 уровня, обратимый, `KvCache` +3072 Б):
  **3.39962 ± 0.01948** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0082; 1234
  хуже на +0.0181, 1235 лучше на −0.0017; BPB 2.0754, context gain 0.1858).
  На seq64 выигрыша нет; полноценный seq 256/512/1024 не запускался — только
  отдельный длинный этап. Ветка `mech/59-wavelet-lifting`.

#### `60_morphogen_field` — реакционно-диффузионное поле / морфогенез
- **Метафора:** морфогены и реакция-диффузия (Turing patterns): локальные
  химические поля создают глобальную позиционную информацию без
  квадратичного attention.
- **Механизм:** low-dim поле `m_{i,t}` на позицию; K шагов causal
  обновления `∂m/∂t = D ∇²m + f(m,h)` с обучаемой диффузией/реакцией;
  поле модулирует attention-гейты/значения. Это нелинейный аналог
  depthwise conv/SSM; хранить состояние в `KvCache` для инференса.
- **Проверка:** synthetic «волна/копирование на расстоянии», затем длинный
  контекст; на seq64 может быть слабо.
- **Риск/приоритет:** prior art conv/SSM/CA; вычислительная цена K шагов;
  **Tier B, приоритет 3.**
- **Результат (22.12.2026, seq64-пилот 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=655,morphogen_rank=8,morphogen_layer=1,morphogen_steps=2,morphogen_hidden=59`
  (1 536 129 параметров; causal reaction-diffusion, `KvCache` +64 Б):
  **3.39661 ± 0.01352** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0052; 1234
  хуже на +0.0109, 1235 ничья −0.0005; BPB 2.0736, context gain 0.1697).
  На seq64 выигрыша нет; длинный контекст/волна не запускались. Ветка
  `mech/60-morphogen-field`.

#### `61_neuromodulation` — глобальное состояние / аллостаз
- **Метафора:** дофамин/ацетилхолин/норадреналин — глобальные
  нейромодуляторы, которые перестраивают gain/пластичность всех слоёв под
  текущую ситуацию (новизна, неопределённость, усталость).
- **Механизм:** low-dim (2–8) состояние `m_t = β m_{t-1} + (1−β) f(surprise/энтропия/h)`
  обновляется causal по последовательности; каждый слой получает
  `gain = 1 + tanh(W_l m_t)` или модуляцию температуры/гейтов. Параметров
  мало, состояние в `KvCache`.
- **Проверка:** synthetic на смену режима/трудности токенов; 2 сида на seq64;
  позже — длинный контекст. Следить, чтобы `m_t` не стал константой.
- **Риск/приоритет:** коллапс глобального состояния; **Tier B, приоритет 2–3.**
- **Результат (22.12.2026, seq64 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=655,nm_rank=4,nm_layer_mask=15,nm_beta=0.8`
  (1 535 620 параметров; causal `m_t`, gain на всех слоях, `KvCache` +16 Б):
  **3.39978 ± 0.02449** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0084; 1234
  хуже на +0.0218, 1235 лучше на −0.0051; BPB 2.0755, context gain 0.1880).
  `m_t` и gain не вырождаются, но на seq64 выигрыша нет; длинный контекст
  не проверялся. Ветка `mech/61-neuromodulation`.

### 10.3. Tier C — смелые / высокий риск

#### `62_developmental_pruning` — перерост → прунинг (критический период)
- **Метафора:** развитие мозга: избыточная синаптогенез → опыт-зависимый
  прунинг; критический период ранней пластичности.
- **Механизм:** первые N% шагов обучать временно более широкую модель
  (например, ffn 700–750 / больше голов), затем важностный (magnitude/gradient)
  структурированный прунинг и дообучение до ровно 1.536M; в конце — бюджет
  baseline. **Меняет training-протокол** (нужно согласование), но inference
  и финальная цена те же.
- **Проверка:** 2 сида; сравнить с моделью сразу 657 при равном числе шагов
  и с distillation; ключевой риск — переобучение на early capacity.
- **Риск/приоритет:** требует отдельного правила честности; **Tier C.**
- **Результат (22.12.2026, 2 сида 1234–1235):**
  overgrowth `ffn_hidden=700` (1 602 180) 1000 шагов → magnitude-прунинг
  172 нейронов (score по нормам gate/up/down) → baseline `ffn_hidden=657`
  (1 536 132) 1000 шагов finetune, суммарно 2000 шагов, чекпоинт v22:
  **3.40497 ± 0.01335** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0136; оба
  сида хуже; BPB 2.0787, context gain 0.1710). Overgrown-фаза также не
  дала устойчивого выигрыша; в 5 сидов не добираем. Ветка
  `mech/62-developmental-pruning`.

#### `63_hamiltonian_residual` — симплектический/обратимый residual
- **Метафора:** гамильтонова механика: состояние `(q,p)`, сохраняющий
  объём/энергию симплектический шаг; обратимость и стабильные градиенты в
  глубину.
- **Механизм:** разбить каналы hidden на `q,p`; слой-потенциал `V(q)`;
  обновление `q' = q + η p`, `p' = p − η ∇V(q)` (learnt potential/symplectic
  integrator), residual-выход; можно использовать как замену/дополнение
  блока. Требует больше глубины/контекста, чем 4 слоя; состояние в кэше.
- **Проверка:** synthetic на обратимость/сохранение нормы и длинные
  последовательности; только потом LM/длинный протокол.
- **Риск/приоритет:** на 4L/seq64 вероятно не окупится; **Tier C, высокая
  новизна.**
- **Результат (22.12.2026, 2 сида 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=656,hamiltonian_rank=23,hamiltonian_layer=1,hamiltonian_steps=2,hamiltonian_eta=0.1`
  (1 536 070 параметров; leapfrog `(q,p)`, `V(q)=0.5||qA||²`, 2 шага):
  **3.38853 ± 0.00617** против `28_4l` 3.39141 ± 0.00550 (Δ −0.0029; оба
  сида чуть лучше; BPB 2.0686, context gain 0.1711). Сигнал слабый, в
  пределах шума; 5 сидов не запускались, смысл — длинный контекст/глубина.
  Ветка `mech/63-hamiltonian-residual`.

#### `64_predictive_coding_equilibrium` — иерархический predictive coding
- **Метафора:** кора как иерархия предсказаний и ошибок; восприятие —
  итеративная релаксация к минимуму свободной энергии, а не один прямой
  проход.
- **Механизм:** на каждом слое хранить prediction `ĥ_l` и error-единицы
  `ε_l`; K шагов рассылки ошибок вверх/вниз с precision-весами (обучаемыми
  inverse variance), обновление скрытых состояний; в конце — обычная
  LM-голова. Отличается от 48 тем, что это итеративная рекуррентная
  релаксация с error-нейронами, а не одношаговый `h−P(h)`.
- **Проверка:** синтетика на заполнение пропусков/denoising, затем 2 сида;
  дорого по compute, поэтому только после Tier A/B.
- **Риск/приоритет:** нестабильность/стоимость; **Tier C, высокая новизна.**
- **Результат (22.12.2026, 2 сида 1234–1235):**
  `tessera_4l_wide_hd64:ffn_hidden=655,pc_rank=10,pc_layer=1,pc_steps=2`
  (1 535 989 параметров; 2 латентных уровня, error-нейроны, precision, K=2):
  **3.39838 ± 0.01903** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0070; 1234
  хуже на +0.0165, 1235 лучше на −0.0026; BPB 2.0746, context gain 0.1924).
  Синтетика релаксации ошибки пройдена, но на seq64 выигрыша нет; в 5
  сидов не добираем. Ветка `mech/64-predictive-coding-equilibrium`.

---

## §11. Фундаментальные: геометрия оптимизации и спектр данных (серия 65–73)

Диагностика режима: 2000 шагов × 1024 токена ≈ 2M токенов ≈ **~7 эпох**
корпуса. Это стохастическая аппроксимация ERM, где дорог каждый градиент.
Рычаги — не новые модули, а четыре объекта: (1) направление шага (кривизна,
симметрии), (2) информация в одном градиенте (дисперсия, супервизия),
(3) начальная точка (спектр данных), (4) параметризация целевой функции.

### 11.1. `65_kfac_natural_gradient` — точный блочный Gauss–Newton/K-FAC (ТОП)

- **Математика:** для линейного слоя `y=Wx` блок Фишера ≈ `A⊗G`,
  `A=E[xxᵀ]`, `G=E[δδᵀ]`; естественный шаг `W←W−η·G⁻¹(∇L)A⁻¹`. При
  d=128/ffn=657 это **точные** матрицы 128×128 и 657×657; инверсии с
  демпфингом раз в ~50 шагов стоят <1% FLOPs. Для головы это mirror descent
  в logits-пространстве (KL-брегманова геометрия категориальных семейств).
- **Отличие от 58:** там была эвристика Muon; здесь строгая геометрия
  Фишера, и размерности позволяют точную версию.
- **Проверка:** loss на 400/800/1200 шагах должен быть заметно ниже базы;
  2 сида. Риск: демпфинг, взаимодействие с AdamW.
- **Результат (23.12.2026, 2 сида 1234–1235):** K-FAC на 28 матрицах
  (`A⊗G`, EMA 0.9, демпфинг 0.05, инверсии раз в 50, momentum 0.9,
  RMS-нормировка, клэмп ±8; embedding/нормы — AdamW):
  **3.46914 ± 0.01530** против `28_4l` 3.39141 ± 0.00550 (Δ +0.0777; оба
  сида хуже; BPB 2.1178). На шагах 400/800 val лучше базы, к 1200 кривые
  сходятся, к 2000 K-FAC хуже: ускоряет оптимизацию, но при dropout=0 и
  фиксированном бюджете 2000 усиливает переобучение (overfit gap
  0.577/0.726 против 0.317/0.491). fallback=0, механизм корректен;
  ~+17% времени. Вывод: в текущем виде хуже; перспектива — ослаблять
  K-FAC во второй половине / сочетать с EMA или dropout. 5 сидов не
  запускались. Ветка `mech/65-kfac-natural-gradient`.

### 11.2. `66_gauge_fixing` — калибровочная фиксация SwiGLU-симметрий

- Инвариантность `(gate_j,up_j)↦c(gate_j,up_j)`, `down_j↦down_j/c` порождает
  плоские орбиты; SGD дрейфует вдоль них, завышая эффективное число
  обусловленности. Фикс: нормировка строк gate/up после шага (проекция на
  фактор-пространство, риманова ретракция). 0 параметров, inference тот же.
- **Результат (23.12.2026, 2 сида 1234–1235):** точная симметрия SwiGLU
  оказалась 1D: `up_j→b·up_j, down_j→down_j/b` (SiLU не однородна, буквальная
  2D `gate/up` ломает forward: max|Δlogit| 1.7e-3); фикс
  `up_j←up_j/‖up_j‖`, `down_j←down_j·‖up_j‖` после `optimizer.step`
  (`LLM_GAUGE=1`, 2000 применений, skipped=0): **3.40852 ± 0.00842** против
  `28_4l` 3.39141 ± 0.00550 (Δ **+0.0171**; оба сида хуже: +0.0192/+0.0151;
  BPB 2.0808, clip 9/9 против 0/0, grad_norm max 6.45/6.85, update_ratio
  ~в 2× ниже). Дрейф вдоль орбиты и без фикса мал (~0.04%/шаг) — проекция
  не даёт выигрыша и меняет динамику AdamW. В 5 сидов не добираем.
  Ветка `mech/66-gauge-fixing`.

### 11.3. `67_polyak_ema_selfdistill` — усреднение Поляка–Рупперта + само-дистилляция

- Классика стохастической аппроксимации: хвостовое среднее итераций
  асимптотически оптимально. Практика: EMA весов `θ̄` для финальной оценки +
  `KL(p_θ‖p_θ̄)` как проксимальный регуляризатор. Почти бесплатно; EMA-вариант
  можно проверить на снапшотах `28_4l` без нового обучения.
- **Результат (23.12.2026, 2 сида 1234–1235):** EMA весов `θ̄` (β=0.995,
  warmup `β_t=min(β,1−1/(t+1))`, start 0), финальный val и чекпоинт на `θ̄`
  (v22, без изменения модели/инференса; 0 параметров, время как база):
  **3.38064 ± 0.00807** против `28_4l` 3.39141 ± 0.00550 (Δ **−0.0108**;
  оба сида лучше: 1234 −0.0090, 1235 −0.0126; BPB 2.0638, MRR 0.4059,
  acc 30.62%; `dist_rel` 1.4%, `val_gain` +0.0090/+0.0126). **Первый
  позитивный результат автономной серии** — запущен добор 5 сидов
  1234–1238 + fullval (`eval_batches=-1`). Self-distill KL не реализован
  (отклоняется при λ>0). Ветка `mech/67-polyak-ema-selfdistill`.
- **Добор 5 сидов 1234–1238 + fullval:** val **3.38764 ± 0.00892** против
  `28_4l` 3.39715 ± 0.00741 (Δ **−0.00950**, 5/5 сидов лучше, paired
  t=−11.75); fullval **3.49628 ± 0.01109** против 3.50542 ± 0.01000
  (Δ **−0.00914**, 5/5 сидов). BPB 2.06808 против 2.07388, acc 30.57%
  против 30.31%, MRR 0.40567 против 0.40383. **Новый чемпион** — пост-хок
  поверх `28_4l` (EMA весов θ̄, 0 параметров, инференс и чекпоинт v22 без
  изменений).

### 11.4. `68_loss_importance_sampling` — важностная выборка батчей по потерям

- Оптимум дисперсии градиентной оценки при `q(x)∝‖∇ℓ‖`; плагин-оценка
  `q∝ℓ` (Katharopoulos & Fleuret 2018): EMA потерь по ~4.7k последовательностям,
  warmup 200–300 шагов, дебиасинг. Меняется порядок данных, не модель;
  «сжимает» больше обучения в те же 2000 шагов.
- **Результат (23.12.2026, 2 сида 1234–1235):** 6428 блоков×64, EMA потерь 0.99,
  warmup 300, `q=mix·(1/N)+(1−mix)·loss_ema^α/Σ` (α=1.0, mix=0.5), self-normalized
  веса `1/(N·q)`; **3.42709 ± 0.01972** против `28_4l` 3.39141 ± 0.00550
  (Δ **+0.0357**; оба сида хуже: +0.0457/+0.0256; BPB 2.0922, context gain
  0.1964). Покрытие 98.6%, ESS 6346/6428, corr(loss_ema, freq) 0.23/0.24.
  Механизм работал штатно, выигрыша нет; есть и побочный факт: нарезка на
  фиксированные блоки вместо скользящих окон. В 5 сидов не добираем.
  Ветка `mech/68-loss-importance-sampling`.

### 11.5. `69_multi_token_prediction` — предсказание нескольких будущих токенов

- Головы на `x_{t+2}, x_{t+3}` из `h_t` (Meta 2024: ускорение обучения и
  качество). Шаг несёт 2–3× больше пар (context→target). Цена: +2×16k
  параметров (ffn −10), +2 softmax. λ=0.1–0.3 с decay.
- **Результат (23.12.2026, 2 сида 1234–1235):** tied-голова (0 новых параметров,
  v22), λ₂=0.3, λ₃=0.1, линейный decay; aux CE на t+2/t+3: **3.42769 ± 0.00277**
  против `28_4l` 3.39141 ± 0.00550 (Δ **+0.0363**; оба сида хуже:
  +0.0344/+0.0382; BPB 2.0925, context gain 0.1666). Aux-лоссы корректно
  обучаются (CE₂ 6.005/6.012, CE₃ 6.730/6.732), но на tiny-протоколе
  2000/seq64 выигрыша нет. В 5 сидов не добираем. Ветка
  `mech/69-multi-token-prediction`.

### 11.6. `70_spectral_ppmi_init` — спектральная инициализация tied-эмбеддинга

- Топ-128 SVD матрицы PPMI токенов (окно 8–16; LSA/Levy-Goldberg): строки
  `U_rΣ^p` как инициализация `W_emb`. Модель стартует в правильной геометрии
  токенов; ранние шаги не тратятся на её переоткрытие. Скрипт на 1024×1024 —
  секунды; обучение/бюджет не меняются. Проверка: val 400/800/1200.
- **Результат (23.12.2026, 2 сида 1234–1235):** PPMI (W=8, shift 1, train-only)
  → top-128 SVD → `U·Σ^0.5`, RMS=init_std=0.02, env `LLM_EMB_INIT`
  (`emb_init_ppmi.bin`, 1024×128 float32): **3.38017 ± 0.00499** против `28_4l`
  3.39141 ± 0.00550 (Δ **−0.01124**; оба сида лучше: 1234 −0.01866 → 3.37664,
  1235 −0.00382 → 3.38370; BPB 2.0635, acc 30.49%, MRR 0.4069). Ранние шаги
  значимо лучше: 400 — −0.101, 800 — −0.043, 1200 — −0.029. 217
  train-невиданных токенов стартуют с ~нулевых строк (caveat); context
  gain слегка ниже (0.1826 vs 0.1976). **Позитив — запущен добор 5 сидов
  1234–1238 + fullval.** Ветка `mech/70-spectral-ppmi-init`.
- **Добор 5 сидов 1234–1238 + fullval:** val **3.38015 ± 0.00583** против
  `28_4l` 3.39715 ± 0.00741 (Δ **−0.01699**, 5/5 сидов лучше, paired
  t=−3.27); fullval **3.49207 ± 0.01203** против 3.50542 ± 0.01000
  (Δ **−0.01335**, 4/5 сидов, t=−1.88). BPB 2.06351, acc 30.50%, top5 50.96%,
  MRR 0.40665. Лучше `67` (3.38764 / 3.49628) на 5 сидах. **Новый чемпион**.
- **Комбинация `70+67` — `87_combined_70_67` (5 сидов 1234–1238):** val
  **3.36816 ± 0.00619** против `28_4l` 3.39715 ± 0.00741 (Δ **−0.02899**,
  5/5, t=−6.14); fullval **3.47965 ± 0.01241** против 3.50542 ± 0.01000
  (Δ **−0.02577**, 5/5, t=−3.39); сверх-аддитивно (ожидание 3.37065/3.48293);
  BPB 2.05619, MRR 0.40882, acc 30.87%. **Новый чемпион** (ветка
  `mech/87-combined-70-67`; отчёт `87_combined_70_67/experiment.md`).

### 11.7. `71_hierarchical_softmax_spectral` — иерархический softmax на спектральном дереве

- Точная перепараметризация CE (Morin & Bengio 2005): бинарное дерево по
  спектральной кластеризации строк PPMI; голова −10–20× FLOPs, бонус редким
  токенам. NB: `73`/это — то же разложение PPMI, что и `70`: единая
  «спектральная» линейка идей.
- **Результат (23.12.2026, 2 сида 1234–1235):** Ward-дерево по PPMI-строкам
  (train-only, 1024 листа, mean depth 11.52), прототипы узлов = mean tied-
  эмбеддингов поддерева (`hier_head=1`, 0 новых параметров, v23):
  **5.28662 ± 0.02951** против `28_4l` 3.39141 ± 0.00550 (Δ **+1.895**; оба
  сида хуже; ppl 197.7, acc 11.22%, MRR 0.1709, train loss 5.03–5.13 —
  недообучение; empty_prob 35.3%; выигрыша по FLOPs нет — полный набор log p
  по дереву стоит как плоская голова). Сильно хуже; 5 сидов не добираем.
  Ветка `mech/71-hierarchical-softmax-spectral`.

### 11.8. `72_lowrank_tied_head_to_ffn` — усечение ранга головы → параметры в FFN

- `W=UV` (1024×r, r×128), r≈96 → −33k → ffn +21. Предварительная диагностика:
  доля энергии PPMI, объясняемая top-96 сингулярными векторами (>98% —
  эксперимент осмыслен). NB: 35/36 провалились, но без спектрального
  обоснования и с переносом не в FFN.
- **Результат (23.12.2026, 2 сида 1234–1235):** диагностика: PPMI top-96 энергия
  59.4% (ниже порога 98%), обученные эмбеддинги 28_4l top-96 98.95%/98.98%;
  `emb_rank=96,ffn_hidden=670` (1 535 620, v23; `W=U·V` −20 480 параметров →
  ffn +13): **3.46829 ± 0.02521** против `28_4l` 3.39141 ± 0.00550
  (Δ **+0.0769**; оба сида хуже: +0.0908/+0.0629; BPB 2.1173, MRR 0.3951).
  Согласуется с 35/36 (r=64: +0.070; r=32: +0.155); спектральное обоснование
  по обученным эмбеддингам не спасло сжатие 128→96. 5 сидов не добираем.
  Ветка `mech/72-lowrank-tied-head-to-ffn`.

### 11.9. `73_attention_window_realloc` — окно/порядок слоёв + бонусы

- 0 параметров: глобальный слой первым / 2+2 / окно 32. Геометрия потока
  взаимной информации `I(x_1;x_64)` вдоль слоёв. Бонусы: SGHMC-шум с
  аннилем (Chen et al. 2014), периодический Armijo-шаг по подвыборке,
  слабая ортогональность строк эмбеддинга (Штифель).
- **Результат (23.12.2026, 2 сида 1234–1235):** `tessera_4l_wide_hd64_gfirst`
  (глобальный слой первым: `layer_sliding={0,1,1,1}`, theta=1e6/partial RoPE 8
  на слое 0; 0 параметров, 1 536 132, v22): **3.41696 ± 0.01058** против
  `28_4l` 3.39141 ± 0.00550 (Δ **+0.0256**; оба сида хуже: +0.0366/+0.0145;
  BPB 2.0860, context gain 0.1885; distance глобального слоя ~5.2–5.7 вместо
  14.7; скачок residual RMS на последнем слое сохранился). Порядок слоёв не
  является симметрией в этом протоколе; варианты 2+2/окно 32 и бонус-пакет
  не проверялись. 5 сидов не добираем. Ветка `mech/73-attention-window-realloc`.

---

## §12. Перетряхнуть алгоритм: радикальные переосмысления (кандидаты 74+)

### Как обрабатывается знание (переосмысление)

В рабочем режиме модель выполняет **два чтения ассоциативной памяти одним
примитивом** `q·k → softmax → Σ w v`:
- attention читает **эпизодическую** память (ключи — прошлые токены);
- FFN читает **семантическую** память (ключи/значения — веса слотов, Geva
  et al. 2021; SwiGLU ≈ пара gate/up = key/value).

Всё остальное — обвязка: residual = шаг Эйлера динамической системы,
RMSNorm = проекция на сферу, голова = «ближайший сосед» с изотропной
метрикой (линейный логарифм-логит = гауссова плотность `−½‖h−w_t‖²`).
Значит, фундаментальные ходы: **объединить примитив (74), заменить примитив
(76/77/80), исправить его вырождения (75)** — плюс геометрия выхода (79).

### Аудит «что может замедлять или портить результат»

1. **wd=0.1 по tied-эмбеддингу** — изотропное стягивание 1024×128 токенных
   векторов каждый шаг; в практике эмбеддинги обычно исключают из decay.
2. **attention sink / коллапс энтропии** — известная порча softmax-attention
   при малых d; проверить энтропию паттернов по логам `28_4l`.
3. **Порядок слоёв** — глобальный слой последним: дальний контекст доступен
   только после трёх локальных; порядок — симметрия, 0 параметров.
4. **Финальный итерат** без усреднения (→67).
5. **Zipf-доминация CE** — градиент голодает по редким токенам (per-token
   loss-диагностика).
6. **dropout=0 при ~7 эпохах** — лёгкий embedding-dropout (training-time).

### Карточки

#### 74. `74_unified_associative_memory` — один блок = одна память

- Ключи: {прошлые токены} ∪ {~657 обученных слотов}; один softmax; выход —
  взвешенная сумма всех values. Слоты 2×657×128 дешевле SwiGLU (252k) → 
  можно поднять число слотов. Математика: современные сети Хопфилда
  (Ramsauer 2020), FFN-как-память (Geva 2021), memorizing transformers.
- **Результат (23.12.2026, 2 сида 1234–1235):** `tessera_4l_wide_hd64:uam_slots=986`
  (1 535 624; один softmax по прошлым токенам и 986 слотам `uam_key/uam_value`,
  FFN удалён, `uam_slot_bias`, чекпоинт v23): **3.64537 ± 0.04533** против
  `28_4l` 3.39141 ± 0.00550 (Δ **+0.254**; оба сида хуже: +0.282/+0.226;
  BPB 2.2254, MRR 0.3642, context gain 0.1339; ~2.1× медленнее, ~2.5×
  памяти). Слоты в общем softmax с ≤16–64 токенами на старте забирают массу
  (лечили bias −log S); идея унифицированного блока не подтвердилась.
  В 5 сидов не добираем. Ветка `mech/74-unified-associative-memory`.

#### 75. `75_attention_repulsion` — отталкивание в attention (лекарство от sink)

- Attention = градиентный поток ядерной энергии взаимодействия частиц;
  softmax-нормализация не выражает отталкивание → коллапс на sink-токены.
  Добавить дешёвый объёмный/отталкивающий член (перенормировка, минус-лог
  перекрытия паттернов). Принципиальный фикс известной порчи, а не эвристика.
- **Результат (23.12.2026, 2 сида 1234–1235):** вариант A — межслойное
  отталкивание `logits_l = scale·QKᵀ − λ·w_{l−1}` (веса предыдущего слоя,
  слои 1–2, stateless, `attn_repulsion=0.2`, 1 536 132, v23):
  **3.39386 ± 0.00401** против `28_4l` 3.39141 ± 0.00550 (Δ **+0.00245**;
  оба сида хуже; BPB 2.0719, context gain 0.1780 — −0.02). Синтетика
  подтвердила работу члена (при λ=8 энтропия слоя 1 растёт >+0.3 ната), но
  на обученной модели внимание уже концентрированное — эффект слабый.
  Слой 3 (глобальный) не отталкивается из-за несовпадения маски.
  В 5 сидов не добираем. Ветка `mech/75-attention-repulsion`.

#### 76. `76_iterated_single_block` — один блок, повторённый 4 раза

- Weight tying: параметры блока ×1, итерации ×4 → ffn ~3300 при 1.536M.
  Математически — фиксированная точка / дискретизация автономной ODE
  (Universal Transformer, DEQ, ALBERT). Вычисления те же, но все параметры
  концентрируются в одном высокоёмком преобразовании. Самый смелый из
  литературно обоснованных ходов.
- **Результат (23.12.2026, 2 сида 1234–1235):** `tessera_4l_wide_hd64:tie=2,ffn_hidden=1571`
  (1 535 618; слои 0,2 → блок A, 1,3 → блок B; `layer_output_scale` общий на
  блок; чекпоинт v23): **3.44374 ± 0.02934** против `28_4l` 3.39141 ± 0.00550
  (Δ **+0.0523**; оба сида хуже: +0.069/+0.035; BPB 2.1023, context gain
  0.1580; ~1.39× медленнее). Механизм корректен (sharing, градиенты, KV,
  причинность), но концентрация в 2 блоках с широким FFN на tiny-протоколе
  не окупается. В 5 сидов не добираем. Ветка `mech/76-iterated-single-block`.

#### 77. `77_pure_ssm_stack` — чистый GDN/SSM без attention

- Параметры attention (262k) → размерность состояния/FFN. Семейство
  Mamba/H3/Hyena — сильнейший «другой примитив»; в проекте гибрид `31` —
  второй результат. Чистый вариант при 4L/1.5M ещё не испытан.

#### 78. `78_knn_lm_retrieval` — непараметрическая память по корпусу

- kNN-LM (Khandelwal 2020): датастор скрытых состояний обучения + блендинг
  распределений. Знание живёт в данных, а не в весах; идеально для режима
  ~7 эпох. Меняет инференс → нужно согласование протокола.

#### 79. `79_riemannian_head` — голова с контекстной метрикой

- `logits_t = −½‖h−w_t‖²_{M(h)}`, `M(h)=I+low-rank(h)` — обучаемая метрика,
  зависящая от контекста. Линейная голова = частный случай (M=I). Это
  Fisher-геометрия категориального выхода; сочетается с 71/70.
- **Результат (23.12.2026, 2 сида 1234–1235):** `riemann_rank=16, ffn_hidden=646`
  (1 523 348; `U` 128×16 + `W_g`+`b_g` = 4112 параметров; `g=softplus(W_g h+b_g)`,
  старт `b_g=−2`; `logits'=logits−½·scale·Σ_j g_j(h)(hu_j−wu_{t,j})²`; v23):
  **3.44521 ± 0.00308** против `28_4l` 3.39141 ± 0.00550 (Δ **+0.0538**;
  оба сида хуже; BPB 2.1032, MRR 0.3991). `g_mean` выросла 0.13→1.6–2.1,
  `|Δ logit|` ≈116, log_z ушёл в −103 — метрика доминирует по масштабу.
  В 5 сидов не добираем. Ветка `mech/79-riemannian-head`.

#### 80. `80_log_domain_mixing` — мультипликативное микширование

- `y=exp(Σ w_i log v_i)` вместо `Σ w_i v_i`: произведение экспертов,
  AND-взаимодействия; n-граммы — это произведения переходов, поэтому
  лог-пространство математически естественно. Curiosity: численная
  аккуратность (shifted log), низкая уверенность.

### Честная оценка «более гениального алгоритма»

«Алгоритм гениальнее трансформера» за один сеанс не придумывается; но
пространство, где он может жить, очерчено: **единый примитив памяти (74),
итерация вместо стека (76), SSM-семейство (77)** — все три литературно
подкреплены и проверяемы нашим протоколом. Плюс геометрические исправления
существующего примитива (75, 79) — самые дешёвые из фундаментальных ходов.

### Порядок запуска (23.12.2026, предлагаемый)

1. **Аудит порчи** (почти бесплатно): диагностика attention-энтропии и
   per-token loss по логам `28_4l`; исключение tied-эмбеддинга из weight
   decay; порядок слоёв (глобальный первым); финальный итерат vs EMA (`67`).
2. **`65_kfac_natural_gradient`** — сильнейший кандидат фундаментальной серии.
3. **`74_unified_associative_memory`** и **`76_iterated_single_block`** —
   самые смелые перестройки примитива.
4. Далее: `69` → `68` → `70` → `71` → `66` → `75` → `79` → `73` → `72`;
   `78` — после согласования протокола, `80` — curiosity.
Правила серии 45–64 сохраняются: ветка от `main`, тесты, clean Debug/Release,
smoke, 2 сида против `28_4l`, отчёт в `results/tessera_progress/<exp>/`.

---

## §13. Куда копать: карта нитей (разбор 23.12.2026)

Разбор «алгоритма гениальнее трансформера» по пяти осям плюс тропическое
зеркало. Каждая нить развёрнута и получила вердикт.

### Ось 1. Суммы → произведения — копать одним механизмом

Второй порядок по позициям через TensorSketch/Count Sketch
(`Φ(Σ w_i v_i) ⊙ Φ(h)` — все попарные произведения по цене O(d log d)).
Проект уже знает, что произведения окупаются: `31` (GDN, outer-product
память) — второй результат. Риск — взрыв нормы (лечится нормировкой).
Действие: **механизм «степень-2 скетч-ветка к attention»** (кандидат 83),
не глубже одного эксперимента — это расширение, а не парадигма.
- **Результат (23.12.2026, 2 сида 1234–1235):** полиномиальное ядро степени 2 в
  логитах (`logits = z + λ z²`, `z = scale·⟨q,k⟩`, `λ=0.1`, 0 параметров,
  1 536 132, v23): **3.40317 ± 0.01546** против `28_4l` 3.39141 ± 0.00550
  (Δ **+0.0118**; оба сида хуже: +0.0188/+0.0047; BPB 2.0776, context gain
  0.2042). Квадратичный член ~16–19% логитов, энтропия внимания упала ещё
  ниже (0.29–0.62 против 0.36–0.69) — заостряет и без того острое внимание.
  Скетч-вариант выхода не реализовывался. В 5 сидов не добираем.
  Ветка `mech/83-sketch-second-order-attention`.

### Ось 2. Иерархия/CTW — замер сделан: нить слабее, чем ожидалось

Context Tree Weighting — теорема об оптимальной избыточности для
древовидных источников; для нас — эмпирические статистики с оптимальным
сглаживанием, а сеть моделирует отклонение. **Замер выполнен 23.12.2026**
(`results/tessera_progress/ctw_benchmark/ctw_bench_results.md`): лучшая
чистая статистика — KT-биграмма **4.374 ната** на протокольных 8192 токенах
(окна 64); глубже — хуже (триграмма 5.364, 4-грамма 6.485): корпус 411k
токенов при словаре 1024 делает контексты глубины 2+ критически
разреженными, KT-сглаживание прижимает их к равномерному. Чемпион `28_4l`
на тех же окнах 3.39141 — статистика отстаёт на ~0.98 ната. Вывод:
**«знание в данных» не является коротким путём на этом размере корпуса**;
гибрид сохраняет ограниченный смысл (интерполяция биграммы, ~0.03–0.10
ната по литературе kNN-LM), но не прорыв. Нить понижена; приоритет
переходит к оси 5 (`77`) и оси 1 (скетч). Уточнение Kneser-Ney/backoff
(потолок ~4.1–4.4) вывода не меняет.

### Ось 3. Поток — только weight tying, осторожно

- **76 (weight tying/DEQ):** копать как архитектурный эксперимент, не
  первым. 1 блок × 4 итерации = 5× FFN-FLOPs (слишком медленно для 2000
  шагов); компромисс 2 блока × 2 итерации, ffn ~1400 (~2.1× FLOPs).
- **Дискретный diffusion:** НЕ копать — это смена задачи предсказания и
  новый протокол оценки (ELBO ≠ AR CE), а не механизм. Вернуться только
  при отдельном согласовании параллельного протокола.
- **Осцилляции/фазы (Kuramoto):** НЕ копать — `41_phasor_attention` уже
  провалился как добавка; чистый фазовый примитив — спекуляция с
  отрицательным предварительным сигналом.

### Ось 4. Связность — не копать (семейство закрыто бюджетом)

MoE/жёсткая маршрутизация стабильно проигрывает на нашем бюджете:
`46_kwta` (+0.106 — жёсткий провал), `53_anti_experts` (+0.0054). Причина:
разрыв градиентного потока; выигрыш по compute на seq64 бессмыслен.
Нейронные клеточные автоматы = связка «окно + weight tying» — сливаются
в 76, отдельной нити нет. Interaction nets / граф-переписывание — парковка
(нет нейронной литературы и проверяемости).

### Ось 5. Память — чистый SSM испытан (77): отрицательный результат

Вывод, а не изобретение: онлайн-вариационная задача о компактной памяти с
квадратичными потерями решается калмановским обновлением = семейство SSM
(Mamba/GDN). Семейство уже доказано в проекте (`31` — второй). **Замер
выполнен 23.12.2026** (`results/tessera_progress/77_pure_ssm_stack/`):
чистый 4-слойный GDN (`tessera_4l_pure_gdn`, ffn=858, 1 535 696, ни одного
softmax-attention, KV-кэша нет, состояние 12.8 КБ) дал **3.42962 ± 0.00216**,
Δ +0.0382 к `28_4l` (оба сида хуже; BPB 2.0937, context gain 0.1565;
~10% быстрее). Вывод: при равном бюджете чистая рекуррентная форма не
восполняет убранное внимание — преимущество семейства даёт именно гибрид
`31`, а не чистота. 5 сидов/fullval не запускались. Ветка
`mech/77-pure-ssm-stack`. Pontryagin/вложенный оптимизатор на слой —
парковка (≥2× compute на шаг, нулевая база).

### Тропическое зеркало — не копать, наблюдение зафиксировать

ReLU/silu уже тропические (max-plus) объекты, softmax — тропическая сумма
с температурой: трансформер наполовину тропический. Точная тропическая
переформулировка уничтожает градиенты (нужно сглаживание → возврат к
softmax) — замкнутый круг. Оставить как заметку.

### Итоговый порядок копания

1. **CTW/KT-замер — выполнен 23.12.2026:** лучшая чистая статистика 4.374
   ната против чемпиона 3.39141 — нить «данные вместо весов» закрыта как
   прорыв (остаётся только малый гибрид-бонус, ~0.03–0.10 ната).
2. **`77_pure_ssm_stack` — выполнен 23.12.2026:** 3.42962 ± 0.00216,
   Δ +0.0382 к `28_4l` — чистый GDN без attention проигрывает; семейство
   даёт выигрыш только в гибриде (`31`). Ось 5 на чистом стеке закрыта.
3. **Скетч-произведения (ось 1)** — выполнены 23.12.2026: `83` (степень-2
   логиты) 3.40317 ± 0.01546, Δ +0.0118 — хуже, не прошёл.
4. **76 (2×2 weight tying)** — при ресурсе.
Парковка с причинами: diffusion, осцилляции, MoE/LSH, interaction nets,
Pontryagin, тропика.
