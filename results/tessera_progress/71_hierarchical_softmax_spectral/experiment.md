# 71_hierarchical_softmax_spectral — иерархический softmax по спектральному дереву PPMI

## Гипотеза

Плоская выходная голова `tied lm_head` (1024-way softmax) требует
`rows × vocab × d_model` умножений на каждый токен и не использует
распределительную близость токенов. Точная перепараметризация CE через
бинарное дерево (hierarchical softmax, Morin & Bengio 2005) снижает стоимость
цели до `O(глубина)` сигмоид на токен; если дерево построено по спектральной
(агломеративной) кластеризации строк PPMI, близкие по контексту токены
оказываются в общих поддеревьях, а редкие/невиданные в train токены — в
отдельной компактной ветви.

Бюджет сохраняется: веса внутренних узлов не заводятся как новые параметры,
а выводятся из tied-эмбеддингов (прототип узла = среднее эмбеддингов листьев
его поддерева). `parameter_count()` остаётся **1 536 132**, FFN не трогаем,
механизм по умолчанию выключен (`hier_head=0`) — baseline бит-в-бит.

Prior-art: hierarchical softmax для LM — Morin & Bengio, 2005 («Hierarchical
Probabilistic Neural Network Language Model»); Mnih & Hinton, 2009 (WSABIE /
scalable log-bilinear); PPMI/LSA — Deerwester et al., 1990; Levy & Goldberg,
2014 («Neural Word Embedding as Implicit Matrix Factorization»); дерево и
PPMI-статистика переиспользуют рецепт `70_spectral_ppmi_init`.

## Конфигурация

- Preset/override: `tessera_4l_wide_hd64:hier_head=1`
  (по умолчанию `hier_head=0`; путь к дереву по умолчанию —
  `results/tessera_progress/71_hierarchical_softmax_spectral/hier_tree.bin`,
  можно задать `hier_tree_path=...`).
- Параметров: **1 536 132** (как у `28_budget_4l_wide_hd64`; новых
  параметров 0, bias узлов нет).
- Override обучения: `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`
  (`weight_decay=0.1`, `warmup_steps=101`) — как в `28_4l`.
- Данные: TinyShakespeare, `shakespeare-1024.bpe`; split 0.9 train / 0.1 val.
- Протокол скрининга: 2000 шагов, batch 16, seq 64, dropout 0,
  `eval_batches=8`, `diagnostics_every=200`, Release AVX2, 4 потока; сиды
  1234, 1235.
- База: `28_budget_4l_wide_hd64` (1234=3.39530, 1235=3.38752,
  mean 3.39141 ± 0.00550).

## Построение дерева

Скрипт: `results/tessera_progress/71_hierarchical_softmax_spectral/build_tree.py`.
Токенизатор и PPMI — реплика `70_spectral_ppmi_init/build_ppmi_init.py`;
статистика **только по train-части** (val-токены не участвуют):

1. Токенизация `data/tinyshakespeare.txt` → 457 105 токенов; train = первые
   411 394 (val 45 711 отброшен).
2. Симметричная ко-встречаемость в окне **W=8**, PPMI с shift **k=1**.
   Ненулевых строк 807; **217** токенов не встречались в train и имеют
   нулевую PPMI-строку.
3. Кластеризация: **Ward-агломерация** по евклидову расстоянию между
   нормированными PPMI-строками (для единичных векторов это эквивалентно
   косинусной геометрии, `d² = 2(1 − cos)`) для 807 train-seen токенов.
   Варианты average/complete/weighted linkage давали «гусеницу» из-за
   равноудалённых нулевых строк и почти равных косинусов (mean depth 34–51,
   max 217–218), поэтому выбран Ward (mean depth 13.9 до добавления нулевых).
   Нулевые (train-unseen) строки не имеют косинусной геометрии и собраны в
   детерминированное сбалансированное поддерево по id токенов; оно
   прикреплено к корню как отдельная ветвь (root split = seen vs unseen).
4. Структура: 1024 листа, 1023 внутренних узла; глубина листьев
   **mean 11.5234**, min 5, **max 17**, энтропия распределения глубин
   **3.0946 бит**; Ward merge distance mean 1.2351 / median 1.1731 /
   min 0.2777 / max 5.5134; средняя косинусная близость на разрезах
   (cut cosine) mean 0.2723, min 0.0, max 0.9614; `cluster_energy` = 0.1216.
   Дерево детерминировано, digest `77f984bad7fdc3af`.
5. Сохранены: `hier_tree.bin` (компактные L/R-пути листьев для C++/чекпоинта)
   и `hier_tree.json` (полная структура children/leaves + метаданные).

## Параметризация узлов и бюджет

Для каждого внутреннего узла `n`:

- `proto_n = mean_{t ∈ subtree(n)} E[t]` — среднее tied-эмбеддингов листьев
  поддерева (без нормировки; считается кастомной autograd-операцией
  `ops::hier_subtree_mean_forward/backward`, O(vocab·d), обратный проход
  раздаёт градиент прототипа листьям);
- `z_n = ⟨h, proto_n⟩`;
- `log p(t) = Σ_{n ∈ path(t)} log σ(± z_n)` (устойчиво через
  `min(x,0) − log1p(exp(−|x|))`, кастомная autograd-операция
  `ops::hier_log_probs_forward/backward`, O(rows·vocab));
- сумма `p(t)` по 1024 листьям равна 1 тождественно (телескопирование), поэтому
  `logits = log p(t)` и `cross_entropy(logits, target) = −log p(target)` —
  точная CE; argmax/acc/top5/MRR/BPB/val-loss считаются по полному набору
  вероятностей без изменений в `KvCache` и метриках.

| вариант | новые параметры | итого params | FFN | примечание |
|---|---:|---:|---:|---|
| `28_4l` / `tessera_4l_wide_hd64` | — | 1 536 132 | 657 | плоская tied-голова |
| `71` (выбранный) | **0** | **1 536 132** | **657** | прототипы = средние tied-эмбеддингов, bias нет |

Отдельные векторы узлов (1023×128+1023 ≈ 132k) не заводились: это потребовало
бы урезать `ffn_hidden` с 657 до ~313 и смешало бы эффект.

### Калибровка прототипов (важное решение)

Первая версия использовала **нормированные** прототипы
`proto/||proto||`; на smoke (2 шага) это дало val-loss **13.2583**,
`empty_probability_fraction` **0.4648** (46.5% токенов с p<1e-6) и
`head_time_share` 0.663: при `||h||≈sqrt(d)` и единичных прототипах логиты
узлов имеют std ≈ 1, и произведение по ~11.5 узлам даёт переуверенное
распределение. Среднее эмбеддингов без нормировки калибрует старт как у
плоской головы (логиты ~0.1–0.2): smoke val-loss **8.3495**,
`empty_probability_fraction` **0**, `head_time_share` **0.237**.
В скрининге использован вариант со средним без нормировки.

## Реализация

- `src/nn/hier_tree.h/.cpp`: загрузка/валидация `hier_tree.bin`, построение
  детей, глубин, `subtree_sizes`, digest; запись/чтение путей для чекпоинта.
- `src/ops/hier.h/.cpp` + `src/autograd/nn.h/.cpp`: дифференцируемые
  `hier_subtree_means` и `hier_log_probs` (устойчивые `log σ`, `σ`).
- `src/nn/config.h/.cpp`: `hier_head`, `hier_tree_path`, `uses_hier_head()`,
  overrides `hier_head`, `hier_tree_path`/`hier_tree`, валидация (требует
  `tie_embeddings`, `vocab_size>=2`, несовместим с
  `final_logit_softcapping>0` и MTP), `to_string` (`hier_head`),
  `operator==`.
- `src/nn/model.h/.cpp`: `hier_tree_`, `hier_output_logits`, переключение
  головы в `Model::forward`, `hier_head_time_share()` для диагностики.
- `src/serialize/checkpoint.cpp`: `kVersion 22 → 23`; в конфиг пишутся
  `hier_head` и `hier_tree_path`; при `hier_head` дерево целиком пишется в
  чекпоинт и при загрузке сверяется с деревом модели (self-contained +
  проверка структуры). v22 читается с выключенным механизмом.
- `apps/train.cpp`: блок `"hier"` в `metrics.json`: enabled, vocab_size,
  internal_nodes, mean_depth, max_depth, depth_entropy_bits, tree_digest,
  extra_parameters=0, empty_probability_fraction (порог 1e-6, probe-батч
  валидации), nonfinite_logits, head_time_share.
- `CMakeLists.txt`: добавлены `src/ops/hier.cpp`, `src/nn/hier_tree.cpp`.

### Отклонения/упрощения

- Вместо average-linkage по косинусу — Ward-агломерация по нормированным
  PPMI-строкам (та же косинусная геометрия) + сбалансированное поддерево для
  217 нулевых строк: average/complete/weighted дают глубины 34–51 и хвост 217.
- Прототипы — среднее без нормировки (обоснование калибровки выше).
- `KvCache` не меняется; причинность сохраняется.
- Полный набор `log p(t)` по всем 1024 листьям считается в каждом forward
  (нужен для eval-метрик), поэтому обучение **не** получает заявленного
  −10–20× FLOPs: стоимость головы ≈ плоская голова (node logits
  `rows×1023×128`) + дешёвая агрегация по дереву. Доля времени головы в
  probe: 0.23–0.37 (см. метрики); время скрининга 657.6 с/сид против 638 с
  у базы (разные сессии/загрузка, но выигрыша по скорости нет).
- Тест `Train.ReadsOlderCheckpointFormat` обновлён: `v23_fields = 1 + 4 +
  path.size()` (для пустого пути 5 байт).

## Тесты, сборки, smoke

- Clean Debug (`out\build\msvc`, `llm_tests`): успешно.
  `Model` **47/47**, `Train` **45/45**.
- Clean Release AVX2 (`out\build\msvc-release-avx2`): успешно.
  `Model` **47/47**, `Train` **45/45**; полный `llm_tests` — **481/481**.
- Новые тесты:
  - `Model.HierarchicalSoftmaxWorks`: сумма p по 32 листьям == 1
    (машинная точность), CE == −log p, выключенный механизм бит-в-бит
    совпадает с baseline, детерминизм, причинность, `KvCache` == full
    forward, градиенты конечны/ненулевые (включая `token_embedding`),
    валидация конфига, `parameter_count()==1536132`, overrides/`to_string`.
  - `Model.HierarchicalSoftmaxGradientMatchesNumeric`: численная проверка
    градиентов `hier_log_probs` и `hier_subtree_means` (central differences).
  - `Model.HierarchicalSoftmaxRealTree1024`: реальное дерево 1024 листа
    (mean depth 11.52, max 17), сумма 1024 вероятностей == 1, CE == −log p,
    параметров 1 536 132.
  - `Train.HierHeadTrainsAndCheckpoints`: overfit батча, v23 save/load,
    совпадение конфига/`to_string`/логитов, отказ при подмене дерева.
- Smoke (2 шага, `LLM_GRAD_CLIP=5`, `LLM_LR=0.0007`,
  `tessera_4l_wide_hd64:hier_head=1`):
  `params=1536132`, `hier`-блок присутствует (`mean_depth=11.5234`,
  `max_depth=17`, `extra_parameters=0`, `empty_probability_fraction=0`,
  `nonfinite_logits=0`, `head_time_share=0.237`); train loss
  8.7047 → 8.5121, val loss 8.3495. Лог: `out\build\hier_smoke.log`,
  чекпоинт `out\build\smoke_struct\hier.llmw`.
- Замечание по сборке: инкрементальная сборка в существующем каталоге не
  пересобрала часть `.obj` после изменения `model.h` (устаревший
  `trainer.cpp.obj` дал access violation в тестах). Помогло обязательное
  чистое пересобирание (clean Debug/Release); на чистых сборках всё зелено.

## Скрининг (2 сида, 1234–1235)

Команда:
`run_stage.ps1 -Experiment 71_hierarchical_softmax_spectral -Preset
'tessera_4l_wide_hd64:hier_head=1' -Base tessera_4l_wide_hd64 -Parent
28_budget_4l_wide_hd64 -Seeds @(1234,1235) -GradClip 5.0 -Lr 0.0007`.
Оба сида завершились `exit=0`, `metrics=True`, `params=1536132`.

| seed | val loss (71) | `28_4l` (база) | Δ к базе | ppl | acc | top5 | BPB | ctx gain | grad_norm | update_ratio | sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 5.30749 | 3.39530 | +1.91219 | 201.84 | 10.94% | 21.83% | 3.2401 | 0.0408 | 1.075 | 0.001916 | 665.0 |
| 1235 | 5.26575 | 3.38752 | +1.87823 | 193.59 | 11.51% | 22.57% | 3.2146 | 0.0510 | 1.092 | 0.001946 | 650.2 |
| **mean ± std** | **5.28662 ± 0.02951** | 3.39141 ± 0.00550 | **+1.89521** | 197.7 | 11.22% | 22.20% | 3.2274 | 0.0459 | 1.084 | 0.001931 | 657.6 |

Доп. метрики: MRR 0.1709/0.1773 (база 0.4031/0.4034);
`validation_loss_tail_tokens` 6.5686/6.5393 (база 4.4229/4.4192);
`grad_norm_max` 2.283/3.680, `clip=0%`; train loss
8.581→5.127 / 8.570→5.032 (база 6.962→3.079 / ...); валидационная энтропия
4.525/4.504 (база 3.329/3.296); `log_z` ≈ 0 (точная CE-параметризация,
`logsumexp(log p)≈0`).
Диагностика `hier`: `empty_probability_fraction` 0.3530/0.3534,
`nonfinite_logits=0`, `head_time_share` 0.373/0.234.

### Ранние шаги val

| шаг | 71 1234 | база 1234 | Δ 1234 | 71 1235 | база 1235 | Δ 1235 | 71 mean | база mean | Δ mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 6.55800 | 4.69387 | +1.86413 | 6.55570 | 4.70249 | +1.85321 | 6.55685 | 4.69818 | +1.85867 |
| 400 | 6.11116 | 4.18851 | +1.92265 | 6.07761 | 4.18681 | +1.89080 | 6.09439 | 4.18766 | +1.90673 |
| 800 | 5.71553 | 3.73738 | +1.97815 | 5.66481 | 3.67903 | +1.98578 | 5.69017 | 3.70821 | +1.98196 |
| 1200 | 5.46805 | 3.50288 | +1.96517 | 5.46157 | 3.52163 | +1.93994 | 5.46481 | 3.51226 | +1.95255 |
| 1600 | 5.34631 | 3.42520 | +1.92111 | 5.31982 | 3.41584 | +1.90398 | 5.33307 | 3.42052 | +1.91255 |
| 2000 | 5.30749 | 3.39530 | +1.91219 | 5.26575 | 3.38752 | +1.87823 | 5.28662 | 3.39141 | +1.89521 |

## Вывод и рекомендация

**Сильно хуже** `28_4l`: средний val-loss **5.28662 ± 0.02951** против
**3.39141 ± 0.00550**, Δ = **+1.89521 ната** (+55.9%); оба сида хуже более
чем на 1.87 ната. Модель недообучается: train loss за 2000 шагов падает
лишь до 5.03–5.13 против ~3.08 у базы, accuracy 11.2% против 30.1%, top5
22.2% против 50.7%, BPB 3.227 против 2.070, context gain 0.046 против
0.198, MRR 0.174 против 0.403. Разрыв максимален на ранних шагах
(+1.86…+1.98) и сохраняется к 2000 шагу.

Причина согласуется с устройством механизма: без обучаемых векторов узлов и
bias решения узлов жёстко привязаны к геометрии средних tied-эмбеддингов;
градиент цели проходит через произведение ~11.5 сигмоид и делится между
всеми листьями поддерева, что при том же lr=7e-4 и 2000 шагах даёт заметно
более слабый обучающий сигнал на уровне токена. Нормированные прототипы
дополнительно давали переуверенный старт (46% «пустых» вероятностей, val
13.26), поэтому даже калиброванный вариант (среднее без нормировки,
val старт 8.35) не спасает. Полный набор вероятностей по 1024 листьям к
тому же не даёт выигрыша по времени (657.6 с/сид против 638 с у базы).

**Рекомендация**: 5 сидов/fullval **не запускать**; `71` отклонён.
Механизм оставлен выключенным по умолчанию (`hier_head=0`), baseline не
затронут. Возможные направления, если возвращаться к идее: обучаемые
векторы узлов + bias с честной компенсацией бюджета (ffn −132k, ожидаемо
сильно деградирует), частотно-взвешенное дерево (Huffman) для бонуса редким
токенам, либо loss только по целевому пути с отдельной калибровкой
(температура/масштаб прототипов) и большим числом шагов.

## Артефакты и отклонения

- Отчёт: `results/tessera_progress/71_hierarchical_softmax_spectral/experiment.md`.
- Дерево/скрипт: `build_tree.py`, `hier_tree.bin`, `hier_tree.json`.
- Скрининг: `experiment.json`, `seed_1234/`, `seed_1235/` (train.log,
  `*_s*.llmw`, `*.metrics.json`, history CSV), `stage_71_...log`.
- Smoke: `out\build\hier_smoke.log`, `out\build\smoke_struct\hier.llmw*`.
- Сборки/тесты: `out\build\hier_dbg_clean_build.log`,
  `out\build\hier_rel_clean_build.log`, `out\build\hier_model_*.log`,
  `out\build\hier_train_*.log`.
- `results/reference_5seeds/`, `28_budget_4l_wide_hd64`,
  `PLAN.md`/`README.md`/`summary.md`/`IDEAS.md` не менялись; коммит не
  делался; изменения в рабочем дереве ветки
  `mech/71-hierarchical-softmax-spectral`.
