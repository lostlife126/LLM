// Цикл обучения.
//
// Вынесен из приложения, чтобы его можно было запустить из теста: проверка
// «модель переобучается на одном батче до нулевых потерь» — единственный
// способ убедиться, что оптимизатор, градиенты и модель работают вместе, а не
// по отдельности.

#ifndef LLM_TRAIN_TRAINER_H_
#define LLM_TRAIN_TRAINER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "data/dataset.h"
#include "nn/model.h"
#include "train/optimizer.h"
#include "train/schedule.h"

namespace llm {
namespace train {

struct TrainConfig {
  int64_t steps = 2000;
  int64_t batch_size = 16;
  int64_t seq_len = 0;  // 0 означает полный контекст модели

  float max_learning_rate = 3e-4f;
  int64_t warmup_steps = 100;
  float min_lr_ratio = 0.1f;
  float weight_decay = 0.1f;

  // Обрезка градиента по глобальной норме. Один неудачный батч способен дать
  // огромный градиент и одним шагом разрушить всё обученное; обрезка
  // ограничивает ущерб, сохраняя направление шага.
  float grad_clip = 1.0f;

  int64_t log_every = 50;

  // Как часто печатать полную диагностику: послойные величины и разбивку
  // потерь по позициям. Считать их на каждом шаге дорого и незачем —
  // меняются они медленно.
  int64_t diagnostics_every = 200;
  // Сколько батчей проверочной выборки брать на одну оценку. Частота оценки —
  // это diagnostics_every: отдельной ручки для неё нет намеренно. Она была,
  // называлась eval_every, и её никто не читал — прогоны, просившие считать
  // проверочные потери один раз в конце, считали их каждые двести шагов.
  // Настройка, которая ничего не делает, хуже отсутствующей.
  int64_t eval_batches = 8;
  int64_t checkpoint_every = 0;  // 0 — не сохранять
  std::string checkpoint_path;

  // Сохранять лучший по проверочным потерям, а не последний.
  //
  // Это не удобство, а исправление ошибки. Проверочные потери проходят
  // минимум и дальше растут: модель начинает запоминать корпус вместо того,
  // чтобы обобщать. Если сохранять последний чекпоинт, на диске окажется
  // именно переобученный, а лучший будет затёрт — ровно это и случилось на
  // первом длинном прогоне tiny, где минимум пришёлся на тысячный шаг из
  // трёх тысяч, а сохранился трёхтысячный.
  //
  // Работает только когда есть что мерить: при eval_batches == 0 сохранение
  // остаётся периодическим.
  bool keep_best = true;

  // Путь к снимку для возобновления. Пустой — возобновление выключено.
  //
  // Снимок пишется вместе с чекпоинтом и хранит другое: последние веса,
  // моменты Адама и номер шага. Если файл уже есть при запуске, обучение
  // продолжается с него, а не начинается заново.
  std::string resume_path;

  // Остановиться раньше конца расписания, сохранив снимок. Ноль — до конца.
  //
  // Расписание при этом остаётся прежним: оно считается от steps, а не от
  // того, сколько успели за один запуск. Именно поэтому прерванное и
  // продолженное обучение совпадает с непрерывным, а не просто похоже на него.
  //
  // Нужно прежде всего затем, чтобы прерывание можно было проверить тестом:
  // иначе «возобновление работает» пришлось бы принимать на веру.
  int64_t stop_at_step = 0;

  // Поляк-Руперт EMA весов: θ̄ ← β_t·θ̄ + (1−β_t)·θ.
  // Выключено по умолчанию: при false обучение и артефакты не меняются.
  // β_t = min(beta, 1 − 1/(t+1)), где t — номер обновления EMA (с нуля):
  // ранний warmup даёт точное среднее итератов, затем экспоненциальное окно.
  bool ema = false;
  float ema_beta = 0.999f;
  // Номер шага (0-based), с которого ведётся EMA. При start=0 θ̄ стартует с θ_0.
  int64_t ema_start = 0;
  // Вес KL(p_θ ‖ p_θ̄) (self-distillation). 0 — выключено. В этой ветке
  // механизм не реализован; ненулевое значение отклоняется явной ошибкой.
  float self_distill_weight = 0.0f;

  // 120_jepa: JEPA aux-loss (предсказание латента EMA-учителя). Выключено по
  // умолчанию; при jepa=false или lambda<=0 поведение бит-в-бит как без JEPA.
  bool jepa = false;
  float jepa_lambda = 0.1f;
  int64_t jepa_k = 1;            // сдвиг предсказываемой позиции (t+K)
  int64_t jepa_dim = 64;         // скрытый размер MLP-предиктора
  float jepa_vicreg = 1.0f;      // вес VICReg (var+cov), 0 — выключить
  float jepa_ema_beta = 0.995f;  // EMA-учитель (θ̄ учитель, θ студент)
  int64_t jepa_start = 0;        // шаг старта JEPA (0-based)
  // 121_jepa_v2: расширения (env-gated, default = поведение 120_jepa).
  int64_t jepa_target = 0;       // 0=next (t+K), 1=mean_span, 2=masked_bidir
  float jepa_lr_mult = 1.0f;     // множитель lr предиктора (отдельный AdamW)
  int64_t jepa_loss_kind = 0;    // 0=1-cos, 1=нормированный MSE
  int64_t jepa_vicreg_mode = 0;  // 0=pred (120), 1=target_std (var target по z)
  int64_t jepa_mask_blocks = 3;  // masked: число блоков на пример
  int64_t jepa_mask_len = 6;     // masked: длина блока
  int64_t jepa_mask_id = 0;      // masked: id токена-маски
  int64_t jepa_pretrain_steps = 0;  // masked: шагов JEPA-претрейна (затем CE)
  // 122_jepa_v3: расписание lambda и masked-view aux (env-gated, default off).
  int64_t jepa_lambda_ramp = 0;   // шагов линейного роста lambda от 0 до jepa_lambda (0 = без ramp)
  int64_t jepa_stop = 0;          // шаг (0-based), с которого JEPA выключается (0 = до конца)
  int64_t jepa_view = 0;          // 0 = A/B (next/mean_span/masked_pretrain), 1 = masked-view aux
  int64_t jepa_view_target = 0;   // view=1: 0 = EMA-учитель (ema), 1 = stop-grad чистого студента (self)
  float jepa_temperature = 0.1f;  // loss_kind=2 (InfoNCE): температура

  uint64_t seed = 1234;
  bool verbose = true;

  // Длина в байтах для каждого id токена (из словаря). Нужна только для
  // bits-per-byte; пустой вектор — BPB не считается (-1).
  std::vector<int32_t> token_bytes;

  // Косинус между градиентами соседних шагов: дешёвая оценка шума батча.
  // Выключается, если модель настолько велика, что копия градиента дорога.
  bool track_gradient_cosine = true;
};

// Сводка по группе параметров (embedding, Q/K/V/O, FFN, нормы, GDN, ...).
struct GroupStats {
  std::string name;
  int64_t parameter_count = 0;
  float grad_norm = 0.0f;           // на последнем шаге
  float grad_norm_mean = 0.0f;      // среднее по шагам (RMS)
  float grad_norm_max = 0.0f;
  float weight_norm = 0.0f;         // L2 на конце прогона
  float weight_change_ratio = 0.0f; // ||w_final - w_initial|| / ||w_initial||
  float update_ratio = 0.0f;        // взвешенный RMS последнего шага
};

// Сводка по слою.
struct LayerStats {
  int64_t layer = 0;
  int64_t parameter_count = 0;
  float grad_norm = 0.0f;
  float grad_norm_mean = 0.0f;
  float grad_norm_max = 0.0f;
  float weight_norm = 0.0f;
  float weight_change_ratio = 0.0f;
  float update_ratio = 0.0f;
};

// Подробная сводка одного замера на проверочной выборке.
struct ValidationSummary {
  int64_t step = 0;
  int64_t batches = 0;
  int64_t tokens = 0;
  double seconds = 0.0;         // длительность самого замера
  double elapsed_seconds = 0.0; // время от старта обучения до конца замера
  float loss = 0.0f;
  float batch_loss_std = 0.0f;
  float batch_loss_min = 0.0f;
  float batch_loss_max = 0.0f;
  float batch_loss_p10 = 0.0f;
  float batch_loss_p50 = 0.0f;
  float batch_loss_p90 = 0.0f;
  float ci95_low = 0.0f;
  float ci95_high = 0.0f;
  std::vector<float> batch_losses;
  float accuracy = 0.0f;
  float top5_accuracy = 0.0f;
  float top10_accuracy = 0.0f;
  float mrr = 0.0f;
  float mean_rank = 0.0f;
  float prediction_entropy = 0.0f;
  float log_z = 0.0f;
  float ece = 0.0f;
  float brier = 0.0f;
  float bits_per_byte = -1.0f;
  // Потери по позициям предсказания 0..seq-2 (позиция 0 — первый токен окна,
  // у которого контекста ещё нет).
  std::vector<float> loss_by_position;
  std::vector<float> loss_by_quarter;
  // Разрез по частоте целевого токена на проверочной выборке: 10 самых
  // частых типов токенов, следующие 90 и весь хвост.
  float loss_top10_tokens = 0.0f;
  float loss_top100_tokens = 0.0f;
  float loss_tail_tokens = 0.0f;
  float fraction_top10_tokens = 0.0f;
  float fraction_top100_tokens = 0.0f;
  float fraction_tail_tokens = 0.0f;
  nn::ForwardStats stats;
};

struct TrainReport {
  std::vector<float> train_loss;  // потери на каждом шаге
  std::vector<float> grad_norm;  // норма градиента до обрезки
  std::vector<float> update_ratio;  // отношение длины шага к длине веса
  std::vector<float> learning_rate; // скорость обучения на шаге
  std::vector<uint8_t> grad_was_clipped;  // сработала ли обрезка на шаге
  // Косинус сырых градиентов соседних шагов; на первом шаге 0.
  std::vector<float> grad_cosine;
  std::vector<float> step_seconds;
  std::vector<float> forward_seconds;
  std::vector<float> backward_seconds;
  std::vector<float> optimizer_seconds;

  // Группы параметров и их норма градиента по шагам ([группа][шаг]).
  std::vector<std::string> group_names;
  std::vector<std::vector<float>> group_grad_norms;
  std::vector<GroupStats> groups;
  std::vector<LayerStats> layers;

  // Все замеры на проверочной выборке по шагам (включая финальный).
  std::vector<ValidationSummary> validation_history;

  // Агрегаты динамики.
  float grad_norm_p50 = 0.0f;
  float grad_norm_p90 = 0.0f;
  float grad_norm_p99 = 0.0f;
  float grad_norm_std = 0.0f;
  float update_ratio_p50 = 0.0f;
  float update_ratio_p90 = 0.0f;
  float update_ratio_p99 = 0.0f;
  float grad_cosine_mean = 0.0f;
  float grad_cosine_final = 0.0f;

  // Агрегаты по траектории потерь.
  float train_loss_std = 0.0f;
  float train_loss_min = 0.0f;
  float train_loss_max = 0.0f;
  float train_loss_median = 0.0f;
  float train_loss_mad = 0.0f;
  int64_t loss_spike_count = 0;
  float loss_spike_max = 0.0f;
  float loss_spike_recovery_steps_mean = 0.0f;

  // Тайминг фаз и распределение времени шага/замера.
  double forward_seconds_total = 0.0;
  double backward_seconds_total = 0.0;
  double optimizer_seconds_total = 0.0;
  double validation_seconds_total = 0.0;
  double checkpoint_seconds_total = 0.0;
  double other_seconds_total = 0.0;
  double step_time_mean = 0.0;
  double step_time_p50 = 0.0;
  double step_time_p95 = 0.0;
  double step_time_max = 0.0;
  double validation_time_mean = 0.0;
  double validation_time_p95 = 0.0;

  float final_train_loss = 0.0f;
  float final_validation_loss = 0.0f;

  // Лучшее значение проверочных потерь и шаг, на котором оно достигнуто.
  // Расхождение между best_step и общим числом шагов — это и есть мера
  // переобучения, видимая одним числом.
  float best_validation_loss = 0.0f;
  int64_t best_step = 0;

  // С какого шага начался этот запуск. Ноль — начали с начала.
  int64_t resumed_from = 0;
  float final_accuracy = 0.0f;
  float final_prediction_entropy = 0.0f;

  // Снимок внутренностей модели на последней диагностике.
  nn::ForwardStats final_stats;

  // Диагностика EMA (Поляк-Руперт). При выключенном механизме нули.
  bool ema_enabled = false;
  float ema_beta = 0.0f;
  int64_t ema_start = 0;
  int64_t ema_updates = 0;
  double ema_distance_l2 = 0.0;
  double ema_distance_rms = 0.0;
  double ema_distance_rel = 0.0;
  double ema_theta_norm = 0.0;
  double ema_weight_norm = 0.0;
  float ema_val_loss_theta = 0.0f;
  float ema_val_loss_ema = 0.0f;
  int64_t ema_parameter_count = 0;

  // Диагностика JEPA aux-loss. При выключенном механизме нули/пусто.
  bool jepa_enabled = false;
  float jepa_lambda = 0.0f;
  int64_t jepa_k = 0;
  int64_t jepa_dim = 0;
  float jepa_vicreg = 0.0f;
  float jepa_ema_beta = 0.0f;
  int64_t jepa_start = 0;
  int64_t jepa_steps = 0;
  int64_t jepa_predictor_parameters = 0;
  float jepa_loss_mean = 0.0f;
  float jepa_loss_final = 0.0f;
  float jepa_inv_mean = 0.0f;
  float jepa_inv_final = 0.0f;
  float jepa_var_mean = 0.0f;
  float jepa_var_final = 0.0f;
  float jepa_cov_mean = 0.0f;
  float jepa_cov_final = 0.0f;
  int64_t jepa_target = 0;
  float jepa_lr_mult = 1.0f;
  int64_t jepa_loss_kind = 0;
  int64_t jepa_vicreg_mode = 0;
  int64_t jepa_pretrain_steps = 0;
  int64_t jepa_lambda_ramp = 0;
  int64_t jepa_stop = 0;
  int64_t jepa_view = 0;
  int64_t jepa_view_target = 0;
  float jepa_temperature = 0.0f;
  float jepa_lambda_eff_mean = 0.0f;
  float jepa_p_norm_mean = 0.0f;
  float jepa_p_norm_final = 0.0f;
  float jepa_z_norm_mean = 0.0f;
  float jepa_z_norm_final = 0.0f;
  float jepa_pred_grad_norm_mean = 0.0f;
  float jepa_pred_grad_norm_final = 0.0f;
  std::vector<float> jepa_loss;
  std::vector<float> jepa_inv_loss;
  std::vector<float> jepa_var_loss;
  std::vector<float> jepa_cov_loss;

  // Расширенная сводка для сравнения архитектур (Tessera metrics).
  nn::ForwardStats final_train_stats;
  nn::ForwardStats final_validation_stats;
  bool has_validation_stats = false;
  float final_train_accuracy = 0.0f;
  float final_train_prediction_entropy = 0.0f;
  float final_train_log_z = 0.0f;
  float final_validation_accuracy = 0.0f;
  float final_validation_prediction_entropy = 0.0f;
  float final_validation_log_z = 0.0f;
  float train_loss_first = 0.0f;
  float train_loss_best = 0.0f;
  int64_t train_loss_best_step = 0;
  float grad_norm_mean = 0.0f;
  float grad_norm_max = 0.0f;
  float grad_norm_final = 0.0f;
  float update_ratio_mean = 0.0f;
  float update_ratio_max = 0.0f;
  float update_ratio_final = 0.0f;
  int64_t grad_clip_events = 0;
  int64_t tokens_processed = 0;
  double steps_per_second = 0.0;
  double tokens_per_second = 0.0;
  double approx_total_gflops = 0.0;

  double seconds = 0.0;
};

// Коэффициент EMA на t-м обновлении (t = 0, 1, ...):
// min(beta, 1 - 1/(t+1)); без деления на ноль и с точным ранним warmup.
float ema_decay_at(float beta, int64_t update_index);

// Средние потери на проверочной части, по фиксированным неперекрывающимся
// окнам: сравнение прогонов должно идти на одних и тех же данных.
//
// Если передана stats, она заполняется диагностикой, усреднённой по всем
// проверочным батчам. Это существенно: те же величины, снятые с одного
// обучающего батча, тонут в шуме — разбивка потерь по четвертям окна на нём
// скакала от -0.15 до +0.27 без всякой системы.
float evaluate(nn::Model* model, const data::TokenDataset& dataset,
               int64_t batch, int64_t seq, int64_t max_batches,
               nn::ForwardStats* stats = nullptr);

// Подробный замер проверочной выборки: loss, разброс по батчам,
// bootstrap-доверительный интервал, top-k/MRR/калибровка, BPB, потери по
// позициям и по частоте целевых токенов, плюс послойная диагностика.
// max_batches < 0 означает «все доступные батчи».
ValidationSummary evaluate_detailed(
    nn::Model* model, const data::TokenDataset& dataset, int64_t batch,
    int64_t seq, int64_t max_batches,
    const std::vector<int32_t>& token_bytes = std::vector<int32_t>());

TrainReport train(nn::Model* model, const data::TokenDataset& dataset,
                  const TrainConfig& config);

// Обучение на одном и том же батче — проверка, что связка модели,
// градиентов и оптимизатора вообще способна что-то выучить. Потери обязаны
// уйти почти в нуль: батч маленький, и модель может его просто запомнить.
std::vector<float> overfit_batch(nn::Model* model,
                                 const std::vector<int32_t>& ids, int64_t batch,
                                 int64_t seq, int64_t steps,
                                 float learning_rate);

}  // namespace train
}  // namespace llm

#endif  // LLM_TRAIN_TRAINER_H_
