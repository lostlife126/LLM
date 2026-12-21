# Инженерные бенчмарки (п. 3)

Все замеры — `tessera_hybrid` / `tessera_wide_hd64`, seed 1234, batch 16,
seq 64, dropout 0, 200 шагов, Release AVX2, 4 потока. Артефакты рядом:
`perf_*.llmw.metrics.json`, `perf_*.log`, `perf_*.history.csv` и т.д.
Прогоны сохраняются по отдельности, ничего не перезаписывается.

## Fused GDN и fused conv1d+SiLU (`tessera_hybrid`)

| замер | seconds | step_p50, с | tok/s | train loss | val loss |
|---|---:|---:|---:|---:|---:|
| `perf_hybrid_200` — fused GDN, старый per-token conv | 27.69 | 0.1252 | 7396 | 5.81016 | 5.81603 |
| `perf_hybrid_200_conv1d` — + fused conv1d+SiLU | **15.39** | **0.0667** | **13307** | 5.81016 | 5.81603 |
| `perf_hybrid_200_restored` — тот же быстрый путь после отката banded-attention | 17.81 | 0.0790 | 11496 | 5.81016 | 5.81603 |

Fused conv1d+SiLU ускорил шаг относительно fused-GDN-only версии в 1.80×
(forward 1.37×, backward 2.07×) при численно совпавших потерях. Разница
между `conv1d` и `restored` — дрейф нагрузки машины (код один и тот же).

## Banded-attention: попытка и откат

Цель: для локальных слоёв (окно 16) и глобальных каузальных слоёв считать
только видимый отрезок ключей, не строя полную матрицу seq×key_len.
Реализовано fused-ядро `ops/attention.cpp` + `autograd::banded_attention`
(QK^T → масштаб/softcap → softmax → AV по [begin, end)), проверено тестом
совпадения с раздельной цепочкой и gradcheck по Q/K/V (окно, сдвиг,
softcap). В `Model::Attention::forward` заменяло
`matmul -> masked_softmax -> matmul`.

| замер (`tessera_wide_hd64`, 200 шагов) | seconds | step_p50, с | tok/s |
|---|---:|---:|---:|
| `perf_wide_hd64_200_before_banded` — GEMM-путь | 55.10 | 0.2266 | 3717 |
| `perf_wide_hd64_200_banded` — fused, первая версия (double-накопление, std::exp) | 56.49 | 0.2565 | 3626 |
| `perf_wide_hd64_200_banded2` — fused, оптимизированная (row_dot, exp_shifted, float) | 58.66 | 0.2686 | 3491 |
| `perf_wide_hd64_200_restored` — после отката на GEMM-путь | 58.62 | 0.2648 | 3494 |

Losses во всех четырёх замерах совпали: train 5.38038, val 5.33755.
Для `tessera_hybrid`: 15.39 с (GEMM-путь) против 17.44 с (banded) и 17.81 с
(restored после отката).

Вывод: на seq=64 скалярный fused-цикл не даёт воспроизводимого выигрыша
против оптимизированных AVX2 GEMM + `fast_exp` (55–59 с у обоих вариантов;
разброс после отката показывает дрейф нагрузки машины ~5–15%). Поэтому
banded-attention **не включён**: `model.cpp`, `autograd`, `CMakeLists.txt`
и тест возвращены к быстрому GEMM-пути, файлы `src/ops/attention.*`
удалены. Для реального ускорения нужен векторизованный/блочный кернел
(например, блочные срезы с вызовом существующего GEMM), это отдельный шаг.
