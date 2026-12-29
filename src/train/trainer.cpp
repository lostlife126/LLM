#include "train/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"
#include "core/util.h"
#include "nn/dropout.h"
#include "serialize/checkpoint.h"
#include "train/resume.h"

namespace llm {
namespace train {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Номер слоя из имени параметра вида "block.3.attention.query.weight".
// Возвращает -1 для параметров вне слоёв (эмбеддинги, финальная нормировка).
int64_t layer_of(const std::string& name) {
  const std::string prefix = "block.";
  if (name.compare(0, prefix.size(), prefix) != 0) {
    return -1;
  }
  const std::size_t dot = name.find('.', prefix.size());
  if (dot == std::string::npos) {
    return -1;
  }
  return std::atoll(name.substr(prefix.size(), dot - prefix.size()).c_str());
}

// Группы параметров для аналитики. Порядок фиксирован: по нему строятся
// столбцы истории и JSON.
const std::vector<std::string>& group_names() {
  static const std::vector<std::string> names = {
      "embedding",        "lm_head",           "attention_query",
      "attention_key",    "attention_value",   "attention_output",
      "attention_norm",   "shared_kv_adapter", "linear_attention",
      "mlp_gate",         "mlp_up",            "mlp_down",
      "norm",             "ple",               "other"};
  return names;
}

int parameter_group_index(const std::string& name) {
  const auto has = [&](const char* needle) {
    return name.find(needle) != std::string::npos;
  };
  if (has("token_embedding") || has("position_embedding") ||
      has("per_layer_embedding")) {
    return 0;  // embedding
  }
  if (has("lm_head")) {
    return 1;
  }
  if (has("shared_key_") || has("shared_value_")) {
    return 7;  // shared_kv_adapter
  }
  if (has(".linear_attention.")) {
    return 8;  // linear_attention
  }
  if (has(".attention.query_norm") || has(".attention.key_norm")) {
    return 6;  // attention_norm
  }
  if (has(".attention.query")) {
    return 2;
  }
  if (has(".attention.key")) {
    return 3;
  }
  if (has(".attention.value")) {
    return 4;
  }
  if (has(".attention.output")) {
    return 5;
  }
  if (has(".mlp.gate")) {
    return 9;
  }
  if (has(".mlp.up")) {
    return 10;
  }
  if (has(".mlp.down")) {
    return 11;
  }
  if (has("ple_") || has("per_layer_")) {
    return 13;  // ple
  }
  if (has("norm")) {
    return 12;  // norm
  }
  return 14;  // other
}

struct ParamInfo {
  int64_t group = 14;
  int64_t layer = -1;
  int64_t offset = 0;
  int64_t numel = 0;
};

float quantile_sorted(const std::vector<float>& sorted, double q) {
  if (sorted.empty()) {
    return 0.0f;
  }
  if (sorted.size() == 1) {
    return sorted[0];
  }
  if (q <= 0.0) {
    return sorted.front();
  }
  if (q >= 1.0) {
    return sorted.back();
  }
  const double position = q * static_cast<double>(sorted.size() - 1);
  const std::size_t low = static_cast<std::size_t>(std::floor(position));
  std::size_t high = static_cast<std::size_t>(std::ceil(position));
  if (high >= sorted.size()) {
    high = sorted.size() - 1;
  }
  const double fraction = position - static_cast<double>(low);
  return static_cast<float>(
      static_cast<double>(sorted[low]) * (1.0 - fraction) +
      static_cast<double>(sorted[high]) * fraction);
}

float percentile(std::vector<float> values, double q) {
  if (values.empty()) {
    return 0.0f;
  }
  std::sort(values.begin(), values.end());
  return quantile_sorted(values, q);
}

// Собирает нормы градиентов по группам и слоям, копирует сырой градиент в
// плоский буфер (для косинуса с предыдущим шагом) и считает сам косинус.
void analyze_gradients(const std::vector<nn::NamedParameter>& parameters,
                       const std::vector<ParamInfo>& info,
                       int64_t group_count, int64_t layer_count,
                       std::vector<double>* group_squares,
                       std::vector<double>* layer_squares,
                       std::vector<float>* gradient_buffer,
                       const std::vector<float>* previous_gradient,
                       bool* have_cosine, float* cosine) {
  group_squares->assign(static_cast<std::size_t>(group_count), 0.0);
  layer_squares->assign(static_cast<std::size_t>(layer_count), 0.0);
  const bool want_cosine = gradient_buffer != nullptr;
  if (want_cosine) {
    int64_t total = 0;
    for (std::size_t i = 0; i < info.size(); ++i) {
      total += info[i].numel;
    }
    gradient_buffer->assign(static_cast<std::size_t>(total), 0.0f);
  }
  double dot = 0.0;
  double current_squares = 0.0;
  double previous_squares = 0.0;
  const bool compare = want_cosine && previous_gradient != nullptr &&
                       !previous_gradient->empty();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const Tensor& grad = parameters[i].value->grad();
    if (!grad.defined()) {
      continue;
    }
    const Tensor dense = grad.contiguous();
    const float* data = dense.data();
    const int64_t count = dense.numel();
    double local_sq = 0.0;
    for (int64_t e = 0; e < count; ++e) {
      const double value = static_cast<double>(data[e]);
      local_sq += value * value;
    }
    group_squares->at(static_cast<std::size_t>(info[i].group)) += local_sq;
    if (info[i].layer >= 0 && info[i].layer < layer_count) {
      layer_squares->at(static_cast<std::size_t>(info[i].layer)) += local_sq;
    }
    if (want_cosine) {
      float* destination = gradient_buffer->data() + info[i].offset;
      for (int64_t e = 0; e < count; ++e) {
        destination[e] = data[e];
      }
      if (compare) {
        const float* previous = previous_gradient->data() + info[i].offset;
        for (int64_t e = 0; e < count; ++e) {
          const double now = static_cast<double>(data[e]);
          const double before = static_cast<double>(previous[e]);
          dot += now * before;
          current_squares += now * now;
          previous_squares += before * before;
        }
      }
    }
  }
  if (compare && current_squares > 0.0 && previous_squares > 0.0) {
    *cosine = static_cast<float>(dot /
                                 std::sqrt(current_squares * previous_squares));
    *have_cosine = true;
  }
}

// Параметры в порядке optimizer.parameters() с метаданными для аналитики.
void build_param_info(const std::vector<nn::NamedParameter>& parameters,
                      int64_t layer_count, int64_t group_count,
                      std::vector<ParamInfo>* info) {
  info->clear();
  info->reserve(parameters.size());
  int64_t offset = 0;
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    ParamInfo entry;
    entry.group = parameter_group_index(parameters[i].name);
    if (entry.group < 0 || entry.group >= group_count) {
      entry.group = group_count - 1;
    }
    entry.layer = layer_of(parameters[i].name);
    if (entry.layer < 0 || entry.layer >= layer_count) {
      entry.layer = -1;
    }
    entry.offset = offset;
    entry.numel = parameters[i].value->numel();
    offset += entry.numel;
    info->push_back(entry);
  }
}

// Снимок весов до обучения: нужен для ||w_final - w_initial|| / ||w_initial||.
void snapshot_weights(const std::vector<nn::NamedParameter>& parameters,
                      std::vector<Tensor>* snapshot) {
  snapshot->clear();
  snapshot->reserve(parameters.size());
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    snapshot->push_back(parameters[i].value->value().clone());
  }
}

// Считает для групп/слоёв нормы весов, относительное изменение и update ratio.
// --- EMA весов (Поляк-Руперт) ---

// θ̄ ← β·θ̄ + (1−β)·θ по всем обучаемым параметрам.
void ema_update_weights(const std::vector<nn::NamedParameter>& params,
                        std::vector<Tensor>* ema, float beta) {
  LLM_CHECK_EQ(ema->size(), params.size());
  const float keep = beta;
  const float take = 1.0f - beta;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor current = params[i].value->value().contiguous();
    Tensor& target = (*ema)[i];
    const float* src = current.data();
    float* dst = target.data();
    const int64_t count = current.numel();
    for (int64_t e = 0; e < count; ++e) {
      dst[e] = keep * dst[e] + take * src[e];
    }
  }
}

// Записать веса из src в обучаемые параметры модели (in-place).
void ema_copy_weights(const std::vector<nn::NamedParameter>& params,
                      const std::vector<Tensor>& src) {
  LLM_CHECK_EQ(src.size(), params.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor target = params[i].value->value();
    const Tensor value = src[i].contiguous();
    LLM_CHECK_EQ(target.numel(), value.numel());
    std::memcpy(target.data(), value.data(),
                static_cast<std::size_t>(value.numel()) * sizeof(float));
  }
}

// Снять текущие веса параметров в буфер (для временной подмены на учителя).
void copy_params_to_tensors(const std::vector<nn::NamedParameter>& params,
                            std::vector<Tensor>* out) {
  LLM_CHECK_EQ(out->size(), params.size());
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor current = params[i].value->value().contiguous();
    Tensor& target = (*out)[i];
    LLM_CHECK_EQ(target.numel(), current.numel());
    std::memcpy(target.data(), current.data(),
                static_cast<std::size_t>(current.numel()) * sizeof(float));
  }
}

// ||θ̄ − θ||_2, RMS, ||θ̄||_2, ||θ||_2.
void ema_distance_stats(const std::vector<nn::NamedParameter>& params,
                        const std::vector<Tensor>& ema, double* diff_l2,
                        double* diff_rms, double* ema_norm, double* theta_norm,
                        int64_t* total_count) {
  double diff_sq = 0.0;
  double ema_sq = 0.0;
  double theta_sq = 0.0;
  int64_t total = 0;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor current = params[i].value->value().contiguous();
    const Tensor averaged = ema[i].contiguous();
    const float* c = current.data();
    const float* e = averaged.data();
    const int64_t count = current.numel();
    for (int64_t k = 0; k < count; ++k) {
      const double delta = static_cast<double>(e[k]) -
                           static_cast<double>(c[k]);
      diff_sq += delta * delta;
      ema_sq += static_cast<double>(e[k]) * e[k];
      theta_sq += static_cast<double>(c[k]) * c[k];
    }
    total += count;
  }
  *diff_l2 = std::sqrt(diff_sq);
  *diff_rms = total > 0 ? std::sqrt(diff_sq / static_cast<double>(total)) : 0.0;
  *ema_norm = std::sqrt(ema_sq);
  *theta_norm = std::sqrt(theta_sq);
  *total_count = total;
}

void build_group_and_layer_stats(
    const std::vector<nn::NamedParameter>& params,
    const std::vector<ParamInfo>& info, int64_t group_count,
    int64_t layer_count, const std::vector<Tensor>& initial,
    const std::vector<float>& last_update_ratios,
    const std::vector<double>& last_group_grad_sq,
    const std::vector<double>& group_grad_sums,
    const std::vector<double>& group_grad_max_sq,
    const std::vector<double>& last_layer_grad_sq,
    const std::vector<double>& layer_grad_sums,
    const std::vector<double>& layer_grad_max_sq, int64_t steps,
    std::vector<GroupStats>* groups, std::vector<LayerStats>* layers) {
  std::vector<double> group_weight_sq(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> group_initial_sq(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> group_change_sq(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> group_update_sum(static_cast<std::size_t>(group_count), 0.0);
  std::vector<int64_t> group_count_params(static_cast<std::size_t>(group_count), 0);
  std::vector<double> layer_weight_sq(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<double> layer_initial_sq(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<double> layer_change_sq(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<double> layer_update_sum(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<int64_t> layer_count_params(static_cast<std::size_t>(layer_count), 0);

  for (std::size_t i = 0; i < params.size(); ++i) {
    const Tensor current = params[i].value->value().contiguous();
    const Tensor start = initial[i].contiguous();
    const float* now = current.data();
    const float* before = start.data();
    const int64_t count = current.numel();
    double weight_sq = 0.0;
    double initial_sq = 0.0;
    double change_sq = 0.0;
    for (int64_t e = 0; e < count; ++e) {
      const double w = now[e];
      const double w0 = before[e];
      weight_sq += w * w;
      initial_sq += w0 * w0;
      const double delta = w - w0;
      change_sq += delta * delta;
    }
    const double ratio = last_update_ratios.empty()
                             ? 0.0
                             : static_cast<double>(last_update_ratios[i]);
    const double update_weighted = ratio * ratio * static_cast<double>(count);
    const std::size_t g = static_cast<std::size_t>(info[i].group);
    group_weight_sq[g] += weight_sq;
    group_initial_sq[g] += initial_sq;
    group_change_sq[g] += change_sq;
    group_update_sum[g] += update_weighted;
    group_count_params[g] += count;
    if (info[i].layer >= 0 && info[i].layer < layer_count) {
      const std::size_t l = static_cast<std::size_t>(info[i].layer);
      layer_weight_sq[l] += weight_sq;
      layer_initial_sq[l] += initial_sq;
      layer_change_sq[l] += change_sq;
      layer_update_sum[l] += update_weighted;
      layer_count_params[l] += count;
    }
  }

  groups->clear();
  for (int64_t g = 0; g < group_count; ++g) {
    GroupStats stat;
    stat.name = group_names()[static_cast<std::size_t>(g)];
    stat.parameter_count = group_count_params[static_cast<std::size_t>(g)];
    stat.weight_norm = static_cast<float>(
        std::sqrt(group_weight_sq[static_cast<std::size_t>(g)]));
    stat.weight_change_ratio =
        group_initial_sq[static_cast<std::size_t>(g)] > 0.0
            ? static_cast<float>(std::sqrt(
                  group_change_sq[static_cast<std::size_t>(g)] /
                  group_initial_sq[static_cast<std::size_t>(g)]))
            : 0.0f;
    stat.update_ratio =
        stat.parameter_count > 0
            ? static_cast<float>(std::sqrt(
                  group_update_sum[static_cast<std::size_t>(g)] /
                  static_cast<double>(stat.parameter_count)))
            : 0.0f;
    const int64_t grad_steps = steps > 0 ? steps : 1;
    stat.grad_norm = static_cast<float>(
        std::sqrt(last_group_grad_sq[static_cast<std::size_t>(g)]));
    stat.grad_norm_mean = static_cast<float>(std::sqrt(
        group_grad_sums[static_cast<std::size_t>(g)] /
        static_cast<double>(grad_steps)));
    stat.grad_norm_max = static_cast<float>(
        std::sqrt(group_grad_max_sq[static_cast<std::size_t>(g)]));
    groups->push_back(stat);
  }

  layers->clear();
  for (int64_t l = 0; l < layer_count; ++l) {
    LayerStats stat;
    stat.layer = l;
    stat.parameter_count = layer_count_params[static_cast<std::size_t>(l)];
    stat.weight_norm = static_cast<float>(
        std::sqrt(layer_weight_sq[static_cast<std::size_t>(l)]));
    stat.weight_change_ratio =
        layer_initial_sq[static_cast<std::size_t>(l)] > 0.0
            ? static_cast<float>(std::sqrt(
                  layer_change_sq[static_cast<std::size_t>(l)] /
                  layer_initial_sq[static_cast<std::size_t>(l)]))
            : 0.0f;
    stat.update_ratio =
        stat.parameter_count > 0
            ? static_cast<float>(std::sqrt(
                  layer_update_sum[static_cast<std::size_t>(l)] /
                  static_cast<double>(stat.parameter_count)))
            : 0.0f;
    const int64_t grad_steps = steps > 0 ? steps : 1;
    stat.grad_norm = static_cast<float>(
        std::sqrt(last_layer_grad_sq[static_cast<std::size_t>(l)]));
    stat.grad_norm_mean = static_cast<float>(std::sqrt(
        layer_grad_sums[static_cast<std::size_t>(l)] /
        static_cast<double>(grad_steps)));
    stat.grad_norm_max = static_cast<float>(std::sqrt(
        layer_grad_max_sq[static_cast<std::size_t>(l)]));
    layers->push_back(stat);
  }
}

// Норма градиента по каждому слою отдельно.
//
// Общая норма говорит, велик ли градиент; послойная — где именно он велик.
// Затухание к первым слоям или взрыв в последних видно только так.
std::vector<float> grad_norm_by_layer(
    const std::vector<nn::NamedParameter>& parameters, int64_t layers) {
  std::vector<double> squares(static_cast<std::size_t>(layers), 0.0);
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    const int64_t layer = layer_of(parameters[i].name);
    if (layer < 0 || layer >= layers) {
      continue;
    }
    const Tensor& grad = parameters[i].value->grad();
    if (!grad.defined()) {
      continue;
    }
    const float* data = grad.data();
    for (int64_t element = 0; element < grad.numel(); ++element) {
      squares[static_cast<std::size_t>(layer)] +=
          static_cast<double>(data[element]) * data[element];
    }
  }
  std::vector<float> norms;
  for (std::size_t i = 0; i < squares.size(); ++i) {
    norms.push_back(static_cast<float>(std::sqrt(squares[i])));
  }
  return norms;
}

void print_progress_bar(int64_t step, int64_t total) {
  const int width = 20;
  const int filled = static_cast<int>(step * width / total);
  std::printf("[");
  for (int i = 0; i < width; ++i) {
    std::printf("%s", i < filled ? "=" : " ");
  }
  std::printf("]");
}

std::string format_duration(double seconds) {
  char buffer[64];
  if (seconds < 90.0) {
    std::snprintf(buffer, sizeof(buffer), "%.0f с", seconds);
  } else if (seconds < 5400.0) {
    std::snprintf(buffer, sizeof(buffer), "%.1f мин", seconds / 60.0);
  } else {
    std::snprintf(buffer, sizeof(buffer), "%.1f ч", seconds / 3600.0);
  }
  return std::string(buffer);
}

// Полная диагностика: что происходит внутри модели, а не только чему равны
// потери.
void print_diagnostics(const nn::ForwardStats& stats,
                       const std::vector<float>& layer_grad_norms,
                       float validation_loss, float train_loss) {
  std::printf("\n  --- диагностика ---\n");
  if (validation_loss > 0.0f) {
    std::printf(
        "  проверочные потери %.4f  перплексия %.1f  расхождение с обучающими "
        "%+.3f\n",
        validation_loss, std::exp(validation_loss),
        validation_loss - train_loss);
  }

  const std::size_t layers = stats.residual_rms.size();
  if (layers != 0) {
    // Ширины считаются в символах: в подписях есть кириллица и знак набла, а
    // printf выравнивает по байтам.
    std::printf(
        "\n  %s%s%s%s%s\n", pad_utf8("слой", 7).c_str(),
        pad_utf8("норма∇", 10).c_str(), pad_utf8("RMS остатка", 14).c_str(),
        pad_utf8("внимание", 11).c_str(), pad_utf8("вентили", 9).c_str());

    for (std::size_t layer = 0; layer < layers; ++layer) {
      std::printf("  %-7zu", layer);
      if (layer < layer_grad_norms.size()) {
        std::printf("%-10.4f", layer_grad_norms[layer]);
      } else {
        std::printf("%-10s", "-");
      }
      std::printf("%-14.4f", stats.residual_rms[layer]);
      if (layer < stats.attention_entropy.size()) {
        std::printf("%-11.3f", stats.attention_entropy[layer]);
      } else {
        std::printf("%-11s", "-");
      }
      if (layer < stats.gate_open_fraction.size()) {
        std::printf("%.0f%%", stats.gate_open_fraction[layer] * 100.0);
      } else {
        std::printf("%s", "-");
      }
      std::printf("\n");
    }
  }

  if (layers != 0) {
    // Пояснение строкой, а не подписью под столбцами: выравнивать его пришлось
    // бы вручную, а смысл от этого понятнее не становится.
    std::printf(
        "  энтропия внимания: 1 — равномерно, 0 — сосредоточено; "
        "вентили — доля открытых каналов\n");
  }

  if (stats.loss_by_quarter.size() == 4) {
    std::printf("\n  потери по четвертям окна: %.3f / %.3f / %.3f / %.3f",
                stats.loss_by_quarter[0], stats.loss_by_quarter[1],
                stats.loss_by_quarter[2], stats.loss_by_quarter[3]);
    // Конец окна должен предсказываться лучше начала: там больше контекста.
    // Положительная величина означает, что контекст помогает; ноль или
    // отрицательная — что модель им ещё не пользуется.
    const float gain = stats.loss_by_quarter[0] - stats.loss_by_quarter[3];
    std::printf("   выигрыш от контекста %+.3f\n", gain);
  }

  // log Z выходных логитов: softmax к нему нечувствителен, поэтому дрейф от
  // нуля ничего не меняет в предсказаниях и виден только здесь. Это то, что
  // штрафует Z-loss, — и по этому числу видно, есть ли что штрафовать.
  std::printf("  log Z выходных логитов %+.2f\n", stats.log_z);
  std::printf("\n");
}

}  // namespace

float evaluate(nn::Model* model, const data::TokenDataset& dataset,
               int64_t batch, int64_t seq, int64_t max_batches,
               nn::ForwardStats* stats) {
  LLM_CHECK(model != nullptr);
  const int64_t available = dataset.validation_batch_count(batch, seq);
  if (available == 0) {
    return 0.0f;
  }
  const int64_t count = available < max_batches ? available : max_batches;

  // Лента не нужна: считается только значение, и без неё не расходуется
  // память на промежуточные величины.
  autograd::NoGradGuard no_grad;

  double total = 0.0;
  double accuracy_total = 0.0;
  double entropy_total = 0.0;
  double log_z_total = 0.0;
  std::vector<double> quarter_totals(4, 0.0);
  nn::ForwardStats last_batch_stats;

  for (int64_t index = 0; index < count; ++index) {
    const std::vector<int32_t> ids =
        dataset.validation_batch(batch, seq, index);
    // Диагностика собирается всегда, даже если вызывающий её не просил: из неё
    // берётся чистая перекрёстная энтропия. Без этого проверочные потери
    // включали бы вспомогательные штрафы и были бы несравнимы между
    // конфигурациями.
    nn::ForwardStats batch_stats;
    model->loss(ids, batch, seq, &batch_stats);
    total += batch_stats.cross_entropy;

    if (stats != nullptr) {
      accuracy_total += batch_stats.top1_accuracy;
      entropy_total += batch_stats.prediction_entropy;
      log_z_total += batch_stats.log_z;
      for (std::size_t i = 0; i < batch_stats.loss_by_quarter.size() && i < 4;
           ++i) {
        quarter_totals[i] += batch_stats.loss_by_quarter[i];
      }
      last_batch_stats = batch_stats;
    }
  }

  if (stats != nullptr) {
    const double denominator = static_cast<double>(count);
    // Послойные величины берутся с последнего батча: они устойчивы и почти не
    // зависят от того, какой именно текст подан, так что усреднять их незачем.
    *stats = last_batch_stats;
    stats->top1_accuracy = static_cast<float>(accuracy_total / denominator);
    stats->prediction_entropy = static_cast<float>(entropy_total / denominator);
    stats->log_z = static_cast<float>(log_z_total / denominator);
    stats->loss_by_quarter.clear();
    for (std::size_t i = 0; i < 4; ++i) {
      stats->loss_by_quarter.push_back(
          static_cast<float>(quarter_totals[i] / denominator));
    }
  }
  return static_cast<float>(total / static_cast<double>(count));
}

ValidationSummary evaluate_detailed(
    nn::Model* model, const data::TokenDataset& dataset, int64_t batch,
    int64_t seq, int64_t max_batches,
    const std::vector<int32_t>& token_bytes) {
  LLM_CHECK(model != nullptr);
  const Clock::time_point eval_start = Clock::now();
  ValidationSummary summary;
  const int64_t available = dataset.validation_batch_count(batch, seq);
  if (available == 0) {
    summary.seconds = seconds_since(eval_start);
    return summary;
  }
  const int64_t count = max_batches < 0
                            ? available
                            : (available < max_batches ? available : max_batches);
  LLM_CHECK_GT(count, 0);
  LLM_CHECK_MSG(seq >= 2, "для подробной оценки нужно окно длины хотя бы 2");
  const int64_t vocab = model->config().vocab_size;
  const int64_t positions = seq - 1;
  const int64_t rows_per_batch = batch * positions;
  const int64_t total_rows = count * rows_per_batch;

  summary.batches = count;
  summary.tokens = total_rows;

  autograd::NoGradGuard no_grad;

  double total_loss_nats = 0.0;
  double total_bytes = 0.0;
  const bool have_bytes = !token_bytes.empty();
  std::vector<double> position_loss(static_cast<std::size_t>(positions), 0.0);
  std::vector<int64_t> position_count(static_cast<std::size_t>(positions), 0);
  std::vector<double> token_loss(static_cast<std::size_t>(vocab), 0.0);
  std::vector<int64_t> token_count(static_cast<std::size_t>(vocab), 0);
  double accuracy_sum = 0.0;
  double top5_sum = 0.0;
  double top10_sum = 0.0;
  double mrr_sum = 0.0;
  double rank_sum = 0.0;
  double entropy_sum = 0.0;
  double log_z_sum = 0.0;
  double brier_sum = 0.0;
  const int calibration_bins = 15;
  std::vector<double> bin_confidence(static_cast<std::size_t>(calibration_bins), 0.0);
  std::vector<double> bin_correct(static_cast<std::size_t>(calibration_bins), 0.0);
  std::vector<int64_t> bin_count(static_cast<std::size_t>(calibration_bins), 0);
  std::vector<float> batch_losses;
  batch_losses.reserve(static_cast<std::size_t>(count));

  nn::ForwardStats stats_acc;
  const auto add_vector = [](std::vector<float>* destination,
                             const std::vector<float>& source) {
    if (destination->size() < source.size()) {
      destination->resize(source.size(), 0.0f);
    }
    for (std::size_t i = 0; i < source.size(); ++i) {
      (*destination)[i] += source[i];
    }
  };

  for (int64_t index = 0; index < count; ++index) {
    const std::vector<int32_t> ids =
        dataset.validation_batch(batch, seq, index);
    nn::ForwardStats batch_stats;
    const autograd::Var logits =
        model->forward(ids, batch, seq, 0, nullptr, &batch_stats);
    const Tensor dense = logits.value().contiguous();
    LLM_CHECK_MSG(dense.numel() == batch * seq * vocab,
                  "логиты подробной оценки другой формы: " << dense.shape());
    const float* data = dense.data();
    double batch_loss = 0.0;
    for (int64_t item = 0; item < batch; ++item) {
      for (int64_t position = 0; position < positions; ++position) {
        const int32_t target =
            ids[static_cast<std::size_t>(item * seq + position + 1)];
        LLM_CHECK_MSG(target >= 0 && target < vocab,
                      "целевой токен " << target << " вне словаря " << vocab);
        const float* row = data + (item * seq + position) * vocab;
        float maximum = row[0];
        for (int64_t v = 1; v < vocab; ++v) {
          if (row[v] > maximum) {
            maximum = row[v];
          }
        }
        double sum_exp = 0.0;
        for (int64_t v = 0; v < vocab; ++v) {
          sum_exp += std::exp(static_cast<double>(row[v] - maximum));
        }
        const double log_z = static_cast<double>(maximum) + std::log(sum_exp);
        const double target_logit = static_cast<double>(row[target]);
        const double loss = log_z - target_logit;
        const double p_target =
            std::exp(target_logit - static_cast<double>(maximum)) / sum_exp;

        int64_t rank = 1;
        for (int64_t v = 0; v < vocab; ++v) {
          if (row[v] > row[target]) {
            ++rank;
          }
        }
        double sum_p2 = 0.0;
        double mean_logit = 0.0;
        for (int64_t v = 0; v < vocab; ++v) {
          const double p = std::exp(static_cast<double>(row[v] - maximum)) /
                           sum_exp;
          sum_p2 += p * p;
          mean_logit += p * static_cast<double>(row[v]);
        }
        const double entropy = log_z - mean_logit;
        const double confidence = 1.0 / sum_exp;
        const bool correct = rank == 1;
        int bin = static_cast<int>(confidence * calibration_bins);
        if (bin < 0) {
          bin = 0;
        }
        if (bin >= calibration_bins) {
          bin = calibration_bins - 1;
        }
        bin_confidence[static_cast<std::size_t>(bin)] += confidence;
        bin_correct[static_cast<std::size_t>(bin)] += correct ? 1.0 : 0.0;
        bin_count[static_cast<std::size_t>(bin)] += 1;
        const double brier = 1.0 + sum_p2 - 2.0 * p_target;

        total_loss_nats += loss;
        batch_loss += loss;
        position_loss[static_cast<std::size_t>(position)] += loss;
        position_count[static_cast<std::size_t>(position)] += 1;
        token_loss[static_cast<std::size_t>(target)] += loss;
        token_count[static_cast<std::size_t>(target)] += 1;
        if (have_bytes &&
            static_cast<std::size_t>(target) < token_bytes.size() &&
            token_bytes[static_cast<std::size_t>(target)] > 0) {
          total_bytes += token_bytes[static_cast<std::size_t>(target)];
        }
        accuracy_sum += correct ? 1.0 : 0.0;
        top5_sum += rank <= 5 ? 1.0 : 0.0;
        top10_sum += rank <= 10 ? 1.0 : 0.0;
        mrr_sum += 1.0 / static_cast<double>(rank);
        rank_sum += static_cast<double>(rank);
        entropy_sum += entropy;
        log_z_sum += log_z;
        brier_sum += brier;
      }
    }
    batch_losses.push_back(
        static_cast<float>(batch_loss / static_cast<double>(rows_per_batch)));

    add_vector(&stats_acc.residual_rms, batch_stats.residual_rms);
    add_vector(&stats_acc.residual_max_abs, batch_stats.residual_max_abs);
    add_vector(&stats_acc.residual_kurtosis, batch_stats.residual_kurtosis);
    add_vector(&stats_acc.attention_entropy, batch_stats.attention_entropy);
    add_vector(&stats_acc.attention_entropy_head_min,
               batch_stats.attention_entropy_head_min);
    add_vector(&stats_acc.attention_entropy_head_max,
               batch_stats.attention_entropy_head_max);
    add_vector(&stats_acc.attention_entropy_head_median,
               batch_stats.attention_entropy_head_median);
    add_vector(&stats_acc.attention_dead_head_fraction,
               batch_stats.attention_dead_head_fraction);
    add_vector(&stats_acc.attention_distance, batch_stats.attention_distance);
    add_vector(&stats_acc.attention_sink_mass, batch_stats.attention_sink_mass);
    add_vector(&stats_acc.attention_prev_token_mass,
               batch_stats.attention_prev_token_mass);
    add_vector(&stats_acc.gate_open_fraction, batch_stats.gate_open_fraction);
    add_vector(&stats_acc.gate_saturated_fraction,
               batch_stats.gate_saturated_fraction);
    add_vector(&stats_acc.shared_kv_delta_ratio,
               batch_stats.shared_kv_delta_ratio);
    add_vector(&stats_acc.linear_state_rms, batch_stats.linear_state_rms);
    add_vector(&stats_acc.linear_alpha_mean, batch_stats.linear_alpha_mean);
    add_vector(&stats_acc.linear_beta_mean, batch_stats.linear_beta_mean);
    add_vector(&stats_acc.linear_decay_mean, batch_stats.linear_decay_mean);
    add_vector(&stats_acc.linear_output_gate_fraction,
               batch_stats.linear_output_gate_fraction);
  }

  const double denominator = static_cast<double>(total_rows);
  summary.loss = static_cast<float>(total_loss_nats / denominator);
  summary.accuracy = static_cast<float>(accuracy_sum / denominator);
  summary.top5_accuracy = static_cast<float>(top5_sum / denominator);
  summary.top10_accuracy = static_cast<float>(top10_sum / denominator);
  summary.mrr = static_cast<float>(mrr_sum / denominator);
  summary.mean_rank = static_cast<float>(rank_sum / denominator);
  summary.prediction_entropy = static_cast<float>(entropy_sum / denominator);
  summary.log_z = static_cast<float>(log_z_sum / denominator);
  summary.brier = static_cast<float>(brier_sum / denominator);
  double ece = 0.0;
  for (int b = 0; b < calibration_bins; ++b) {
    const int64_t n = bin_count[static_cast<std::size_t>(b)];
    if (n == 0) {
      continue;
    }
    const double average_confidence =
        bin_confidence[static_cast<std::size_t>(b)] / static_cast<double>(n);
    const double average_accuracy =
        bin_correct[static_cast<std::size_t>(b)] / static_cast<double>(n);
    ece += (static_cast<double>(n) / denominator) *
           std::fabs(average_confidence - average_accuracy);
  }
  summary.ece = static_cast<float>(ece);
  if (have_bytes && total_bytes > 0.0) {
    summary.bits_per_byte =
        static_cast<float>((total_loss_nats / std::log(2.0)) / total_bytes);
  }

  summary.loss_by_position.clear();
  for (int64_t position = 0; position < positions; ++position) {
    const int64_t n = position_count[static_cast<std::size_t>(position)];
    summary.loss_by_position.push_back(
        n > 0 ? static_cast<float>(
                    position_loss[static_cast<std::size_t>(position)] /
                    static_cast<double>(n))
              : 0.0f);
  }
  summary.loss_by_quarter.assign(4, 0.0f);
  {
    std::vector<double> quarter_sum(4, 0.0);
    std::vector<int64_t> quarter_count(4, 0);
    for (int64_t position = 0; position < positions; ++position) {
      int quarter = static_cast<int>(position * 4 / positions);
      if (quarter > 3) {
        quarter = 3;
      }
      quarter_sum[static_cast<std::size_t>(quarter)] +=
          position_loss[static_cast<std::size_t>(position)];
      quarter_count[static_cast<std::size_t>(quarter)] +=
          position_count[static_cast<std::size_t>(position)];
    }
    for (int q = 0; q < 4; ++q) {
      summary.loss_by_quarter[static_cast<std::size_t>(q)] =
          quarter_count[static_cast<std::size_t>(q)] > 0
              ? static_cast<float>(
                    quarter_sum[static_cast<std::size_t>(q)] /
                    static_cast<double>(
                        quarter_count[static_cast<std::size_t>(q)]))
              : 0.0f;
    }
  }

  // Разрез по частоте целевого токена: 10 самых частых типов, следующие 90
  // (до сотни) и хвост.
  {
    std::vector<std::pair<int64_t, int32_t> > ordered;
    for (int64_t id = 0; id < vocab; ++id) {
      if (token_count[static_cast<std::size_t>(id)] > 0) {
        ordered.push_back(std::make_pair(
            token_count[static_cast<std::size_t>(id)],
            static_cast<int32_t>(id)));
      }
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const std::pair<int64_t, int32_t>& a,
                 const std::pair<int64_t, int32_t>& b) {
                if (a.first != b.first) {
                  return a.first > b.first;
                }
                return a.second < b.second;
              });
    double bucket_loss[3] = {0.0, 0.0, 0.0};
    int64_t bucket_count[3] = {0, 0, 0};
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      const int bucket = i < 10 ? 0 : (i < 100 ? 1 : 2);
      const int64_t n = ordered[i].first;
      bucket_loss[bucket] += token_loss[static_cast<std::size_t>(ordered[i].second)];
      bucket_count[bucket] += n;
    }
    summary.loss_top10_tokens =
        bucket_count[0] > 0
            ? static_cast<float>(bucket_loss[0] /
                                 static_cast<double>(bucket_count[0]))
            : 0.0f;
    summary.loss_top100_tokens =
        bucket_count[1] > 0
            ? static_cast<float>(bucket_loss[1] /
                                 static_cast<double>(bucket_count[1]))
            : 0.0f;
    summary.loss_tail_tokens =
        bucket_count[2] > 0
            ? static_cast<float>(bucket_loss[2] /
                                 static_cast<double>(bucket_count[2]))
            : 0.0f;
    summary.fraction_top10_tokens =
        static_cast<float>(static_cast<double>(bucket_count[0]) / denominator);
    summary.fraction_top100_tokens =
        static_cast<float>(static_cast<double>(bucket_count[1]) / denominator);
    summary.fraction_tail_tokens =
        static_cast<float>(static_cast<double>(bucket_count[2]) / denominator);
  }

  // Разброс по батчам и bootstrap-интервал для среднего.
  summary.batch_losses = batch_losses;
  {
    const double n = static_cast<double>(batch_losses.size());
    const double mean = total_loss_nats / denominator;
    double variance = 0.0;
    double minimum = batch_losses.empty() ? 0.0 : batch_losses[0];
    double maximum = minimum;
    for (std::size_t i = 0; i < batch_losses.size(); ++i) {
      const double value = batch_losses[i];
      variance += (value - mean) * (value - mean);
      if (value < minimum) minimum = value;
      if (value > maximum) maximum = value;
    }
    const double denom = batch_losses.size() > 1 ? n - 1.0 : 1.0;
    summary.batch_loss_std =
        static_cast<float>(std::sqrt(variance / denom));
    summary.batch_loss_min = static_cast<float>(minimum);
    summary.batch_loss_max = static_cast<float>(maximum);
    std::vector<float> sorted = batch_losses;
    std::sort(sorted.begin(), sorted.end());
    summary.batch_loss_p10 = quantile_sorted(sorted, 0.10);
    summary.batch_loss_p50 = quantile_sorted(sorted, 0.50);
    summary.batch_loss_p90 = quantile_sorted(sorted, 0.90);
    // Детерминированный bootstrap: результат не зависит от времени запуска.
    const int samples = 400;
    Rng rng(0x9E3779B97F4A7C15ULL ^
            static_cast<uint64_t>(batch_losses.size() * 1315423911u));
    std::vector<float> means;
    means.reserve(static_cast<std::size_t>(samples));
    for (int s = 0; s < samples; ++s) {
      double total = 0.0;
      for (std::size_t i = 0; i < batch_losses.size(); ++i) {
        total += batch_losses[static_cast<std::size_t>(
            rng.index(static_cast<uint64_t>(batch_losses.size())))];
      }
      means.push_back(static_cast<float>(total / n));
    }
    std::sort(means.begin(), means.end());
    summary.ci95_low = quantile_sorted(means, 0.025);
    summary.ci95_high = quantile_sorted(means, 0.975);
  }

  // Послойная диагностика: среднее по батчам (NaN у неподходящих слоёв
  // остаётся NaN — writer превратит его в null).
  const auto average_vector = [&](std::vector<float>* values) {
    for (std::size_t i = 0; i < values->size(); ++i) {
      (*values)[i] = static_cast<float>(
          static_cast<double>((*values)[i]) / static_cast<double>(count));
    }
  };
  average_vector(&stats_acc.residual_rms);
  average_vector(&stats_acc.residual_max_abs);
  average_vector(&stats_acc.residual_kurtosis);
  average_vector(&stats_acc.attention_entropy);
  average_vector(&stats_acc.attention_entropy_head_min);
  average_vector(&stats_acc.attention_entropy_head_max);
  average_vector(&stats_acc.attention_entropy_head_median);
  average_vector(&stats_acc.attention_dead_head_fraction);
  average_vector(&stats_acc.attention_distance);
  average_vector(&stats_acc.attention_sink_mass);
  average_vector(&stats_acc.attention_prev_token_mass);
  average_vector(&stats_acc.gate_open_fraction);
  average_vector(&stats_acc.gate_saturated_fraction);
  average_vector(&stats_acc.shared_kv_delta_ratio);
  average_vector(&stats_acc.linear_state_rms);
  average_vector(&stats_acc.linear_alpha_mean);
  average_vector(&stats_acc.linear_beta_mean);
  average_vector(&stats_acc.linear_decay_mean);
  average_vector(&stats_acc.linear_output_gate_fraction);
  stats_acc.cross_entropy = summary.loss;
  stats_acc.top1_accuracy = summary.accuracy;
  stats_acc.prediction_entropy = summary.prediction_entropy;
  stats_acc.log_z = summary.log_z;
  stats_acc.loss_by_quarter = summary.loss_by_quarter;
  summary.stats = stats_acc;
  summary.seconds = seconds_since(eval_start);
  return summary;
}

float ema_decay_at(float beta, int64_t update_index) {
  LLM_CHECK_MSG(update_index >= 0, "отрицательный индекс обновления EMA");
  const double warmup =
      1.0 - 1.0 / static_cast<double>(update_index + 1);
  const double result =
      beta < warmup ? static_cast<double>(beta) : warmup;
  return static_cast<float>(result);
}

TrainReport train(nn::Model* model, const data::TokenDataset& dataset,
                  const TrainConfig& config) {
  LLM_CHECK(model != nullptr);
  LLM_CHECK_MSG(!config.ema || config.self_distill_weight == 0.0f,
                "self-distill (KL p_theta || p_ema) в этой ветке не "
                "реализован; LLM_SELF_DISTILL должен быть 0");
  LLM_CHECK_MSG(!config.ema || (config.ema_beta >= 0.0f &&
                                config.ema_beta < 1.0f),
                "EMA: beta должна быть в [0, 1) (1 дало бы замороженный "
                "инициализационный вес); получено "
                    << config.ema_beta);
  LLM_CHECK_MSG(!config.ema || config.ema_start >= 0,
                "EMA: ema_start не может быть отрицательным");
  const int64_t seq =
      config.seq_len > 0 ? config.seq_len : model->config().max_seq_len;
  LLM_CHECK_LE(seq, model->config().max_seq_len);
  // 120_jepa: активен только при явном флаге и lambda>0. lambda=0/off даёт
  // бит-в-бит поведение как без механизма (ни предиктора, ни учителя).
  const bool jepa_active =
      config.jepa &&
      (config.jepa_lambda > 0.0f ||
       (config.jepa_view == 0 && config.jepa_target == 2 &&
        config.jepa_pretrain_steps > 0));
  const bool jepa_needs_teacher =
      jepa_active && !(config.jepa_view == 1 && config.jepa_view_target == 1);
  if (config.jepa) {
    LLM_CHECK_MSG(std::isfinite(config.jepa_lambda) &&
                      config.jepa_lambda >= 0.0f,
                  "JEPA: lambda должна быть конечной и >= 0, задано "
                      << config.jepa_lambda);
  }
  if (config.jepa) {
    LLM_CHECK_MSG(config.jepa_view >= 0 && config.jepa_view <= 1,
                  "JEPA: view must be 0|1");
    LLM_CHECK_MSG(config.jepa_view_target >= 0 && config.jepa_view_target <= 1,
                  "JEPA: view_target must be 0|1");
    LLM_CHECK_MSG(config.jepa_lambda_ramp >= 0,
                  "JEPA: lambda_ramp must be >= 0");
    LLM_CHECK_MSG(config.jepa_stop >= 0 &&
                      (config.jepa_stop == 0 || config.jepa_stop <= config.steps),
                  "JEPA: stop out of [0, steps]");
    LLM_CHECK_MSG(std::isfinite(config.jepa_temperature) &&
                      config.jepa_temperature > 0.0f,
                  "JEPA: temperature must be finite and > 0");
    LLM_CHECK_MSG(config.jepa_target >= 0 && config.jepa_target <= 2,
                  "JEPA: target должен быть 0|1|2");
    LLM_CHECK_MSG(config.jepa_loss_kind >= 0 && config.jepa_loss_kind <= 2,
                  "JEPA: loss_kind должен быть 0|1");
    LLM_CHECK_MSG(config.jepa_vicreg_mode >= 0 &&
                      config.jepa_vicreg_mode <= 1,
                  "JEPA: vicreg_mode должен быть 0|1");
    LLM_CHECK_MSG(std::isfinite(config.jepa_lr_mult) &&
                      config.jepa_lr_mult > 0.0f,
                  "JEPA: lr_mult должен быть конечным и > 0");
    LLM_CHECK_MSG(config.jepa_mask_blocks >= 1 && config.jepa_mask_len >= 1,
                  "JEPA: mask_blocks и mask_len должны быть >= 1");
    LLM_CHECK_MSG(config.jepa_pretrain_steps >= 0 &&
                      config.jepa_pretrain_steps <= config.steps,
                  "JEPA: pretrain_steps вне [0, steps]");
    LLM_CHECK_MSG(config.jepa_view != 0 || config.jepa_target != 2 ||
                      config.jepa_pretrain_steps > 0,
                  "JEPA: target=masked требует pretrain_steps > 0");
    LLM_CHECK_MSG((config.jepa_view == 0 && config.jepa_target != 2) ||
                      (config.jepa_mask_len <= seq &&
                       config.jepa_mask_id >= 0 &&
                       config.jepa_mask_id < model->config().vocab_size),
                  "JEPA: некорректные параметры masked-режима");
  }
  if (jepa_active) {
    LLM_CHECK_MSG(config.jepa_stop == 0 || config.jepa_stop > config.jepa_start,
                  "JEPA: stop must be greater than start");
    LLM_CHECK_MSG(config.jepa_k >= 1, "JEPA: K должен быть >= 1, задано "
                                          << config.jepa_k);
    LLM_CHECK_MSG(config.jepa_dim > 0, "JEPA: DIM должен быть > 0, задано "
                                           << config.jepa_dim);
    LLM_CHECK_MSG(config.jepa_start >= 0,
                  "JEPA: start не может быть отрицательным");
    LLM_CHECK_MSG(std::isfinite(config.jepa_vicreg) &&
                      config.jepa_vicreg >= 0.0f,
                  "JEPA: vicreg должна быть конечной и >= 0, задано "
                      << config.jepa_vicreg);
    LLM_CHECK_MSG(config.jepa_ema_beta >= 0.0f &&
                      config.jepa_ema_beta < 1.0f,
                  "JEPA: ema_beta должна быть в [0, 1), задано "
                      << config.jepa_ema_beta);
    LLM_CHECK_MSG(seq > config.jepa_k + 1,
                  "JEPA: seq=" << seq << " слишком мал для K="
                               << config.jepa_k);
    LLM_CHECK_MSG(!config.ema,
                  "JEPA использует собственного EMA-учителя; не включайте "
                  "LLM_EMA=1 одновременно с LLM_JEPA=1");
  }

  AdamWConfig optimizer_config;
  optimizer_config.weight_decay = config.weight_decay;
  // Обучаемые, а не все: при дообучении адаптерами базовые веса заморожены,
  // и заводить на них моменты Адама — чистая трата памяти.
  std::vector<nn::NamedParameter> model_params = model->trainable_parameters();
  std::vector<nn::NamedParameter> jepa_predictor_params;
  nn::Linear jepa_fc1;
  nn::Linear jepa_fc2;
  int64_t jepa_predictor_parameter_count = 0;
  if (jepa_active) {
    Rng jepa_rng(config.seed ^ 0x9e3779b97f4a7c15ULL);
    const int64_t d_model = model->config().d_model;
    const float fc1_std =
        1.0f / std::sqrt(static_cast<float>(d_model));
    const float fc2_std =
        1.0f / std::sqrt(static_cast<float>(config.jepa_dim));
    jepa_fc1 = nn::Linear(d_model, config.jepa_dim, fc1_std, &jepa_rng, true);
    jepa_fc2 = nn::Linear(config.jepa_dim, d_model, fc2_std, &jepa_rng, true);
    jepa_fc1.collect("jepa.predictor.fc1", &jepa_predictor_params);
    jepa_fc2.collect("jepa.predictor.fc2", &jepa_predictor_params);
    for (std::size_t i = 0; i < jepa_predictor_params.size(); ++i) {
      jepa_predictor_parameter_count += jepa_predictor_params[i].value->numel();
    }
  }
  // JEPA-предиктор: при lr_mult == 1 обучается тем же AdamW (120_jepa
  // бит-в-бит); при lr_mult != 1 — отдельный AdamW со своим клипом.
  std::vector<nn::NamedParameter> optimizer_params = model_params;
  const bool separate_predictor_optimizer =
      jepa_active && config.jepa_lr_mult != 1.0f;
  if (!separate_predictor_optimizer) {
    optimizer_params.insert(optimizer_params.end(),
                            jepa_predictor_params.begin(),
                            jepa_predictor_params.end());
  }
  AdamW optimizer(optimizer_params, optimizer_config);
  std::unique_ptr<AdamW> jepa_predictor_optimizer;
  if (separate_predictor_optimizer) {
    jepa_predictor_optimizer =
        std::make_unique<AdamW>(jepa_predictor_params, optimizer_config);
  }

  ScheduleConfig schedule;
  schedule.max_learning_rate = config.max_learning_rate;
  schedule.min_ratio = config.min_lr_ratio;
  schedule.warmup_steps = config.warmup_steps;
  schedule.total_steps = config.steps;

  Rng rng(config.seed);
  TrainReport report;
  // Стало ли сохранение «лучшим». Пока не стало, работает периодическое: иначе
  // прогон без проверочной выборки не сохранил бы ничего.
  bool saved_best = false;
  const Clock::time_point start_time = Clock::now();

  // Возобновление. Веса и моменты берутся из снимка, а порядок батчей
  // переигрывается: генератор создан с тем же зерном, и достаточно прокрутить
  // выборку столько раз, сколько шагов уже сделано. Так порядок совпадает не
  // «примерно», а по построению, и хранить состояние генератора не нужно.
  int64_t start_step = 0;
  if (!config.resume_path.empty() && resume_exists(config.resume_path)) {
    LLM_CHECK_MSG(!jepa_active,
                  "JEPA несовместим с resume: снимок *.resume не хранит "
                  "предиктор и EMA-веса учителя; запускайте без resume");
    LLM_CHECK_MSG(!config.ema,
                  "EMA (Поляк-Руперт) несовместим с resume: снимок *.resume "
                  "не хранит усреднённые веса θ̄; запускайте без resume "
                  "или с выключенным EMA");
    const ResumeState state =
        load_resume(config.resume_path, model, &optimizer);
    start_step = state.step;
    report.best_validation_loss = state.best_validation_loss;
    report.best_step = state.best_step;
    report.resumed_from = start_step;
    LLM_CHECK_MSG(start_step <= config.steps,
                  "снимок сделан на шаге " << start_step
                                           << ", а расписание кончается на "
                                           << config.steps);
    for (int64_t skipped = 0; skipped < start_step; ++skipped) {
      dataset.sample_batch(config.batch_size, seq, &rng, false);
    }
    if (config.verbose) {
      std::printf("возобновлено с шага %lld, лучшее пока %.4f на шаге %lld\n",
                  static_cast<long long>(start_step),
                  state.best_validation_loss,
                  static_cast<long long>(state.best_step));
    }
  }

  const int64_t stop_step =
      config.stop_at_step > 0 && config.stop_at_step < config.steps
          ? config.stop_at_step
          : config.steps;

  if (config.verbose) {
    std::printf(
        "параметров: %lld, обучаемых: %lld, из них с распадом веса: %lld\n",
        static_cast<long long>(model->parameter_count()),
        static_cast<long long>(model->trainable_parameter_count()),
        static_cast<long long>(optimizer.decayed_parameter_count()));
    std::printf("обучающих токенов: %lld, проверочных: %lld\n",
                static_cast<long long>(dataset.train_size()),
                static_cast<long long>(dataset.validation_size()));
  }

  // --- Аналитика: метаданные параметров, снимок весов, аккумуляторы. ---
  const std::vector<nn::NamedParameter>& params = optimizer.parameters();
  const int64_t group_count = static_cast<int64_t>(group_names().size());
  const int64_t layer_count = model->config().n_layers;
  report.group_names = group_names();
  report.group_grad_norms.assign(static_cast<std::size_t>(group_count),
                                 std::vector<float>());
  std::vector<ParamInfo> param_info;
  build_param_info(params, layer_count, group_count, &param_info);
  std::vector<Tensor> initial_weights;
  snapshot_weights(params, &initial_weights);
  // EMA весов: θ̄ инициализируется θ_0; при выключенном механизме пусто.
  std::vector<Tensor> ema_weights;
  bool ema_initialized = false;
  int64_t ema_updates = 0;
  if (config.ema) {
    snapshot_weights(params, &ema_weights);
    ema_initialized = true;
  }
  // JEPA: собственный EMA-учитель (только параметры модели, без предиктора),
  // буфер восстановления весов студента и маска off-diagonal для VICReg-cov.
  std::vector<Tensor> jepa_teacher_weights;
  std::vector<Tensor> jepa_student_backup;
  Tensor jepa_cov_mask;
  if (jepa_active) {
    if (jepa_needs_teacher) {
      snapshot_weights(model_params, &jepa_teacher_weights);
      jepa_student_backup.reserve(model_params.size());
      for (std::size_t i = 0; i < model_params.size(); ++i) {
        jepa_student_backup.push_back(
            Tensor::zeros(model_params[i].value->value().shape()));
      }
    }
    const int64_t d_model = model->config().d_model;
    if (config.jepa_vicreg > 0.0f) {
      jepa_cov_mask = Tensor::full(Shape({d_model, d_model}), 1.0f);
      float* mask_data = jepa_cov_mask.data();
      for (int64_t i = 0; i < d_model; ++i) {
        mask_data[i * d_model + i] = 0.0f;
      }
    }
    report.jepa_enabled = true;
    report.jepa_lambda = config.jepa_lambda;
    report.jepa_k = config.jepa_k;
    report.jepa_dim = config.jepa_dim;
    report.jepa_vicreg = config.jepa_vicreg;
    report.jepa_ema_beta = config.jepa_ema_beta;
    report.jepa_start = config.jepa_start;
    report.jepa_predictor_parameters = jepa_predictor_parameter_count;
    report.jepa_target = config.jepa_target;
    report.jepa_lr_mult = config.jepa_lr_mult;
    report.jepa_loss_kind = config.jepa_loss_kind;
    report.jepa_vicreg_mode = config.jepa_vicreg_mode;
    report.jepa_pretrain_steps = config.jepa_pretrain_steps;
    report.jepa_lambda_ramp = config.jepa_lambda_ramp;
    report.jepa_stop = config.jepa_stop;
    report.jepa_view = config.jepa_view;
    report.jepa_view_target = config.jepa_view_target;
    report.jepa_temperature = config.jepa_temperature;
  }
  std::vector<double> group_grad_sums(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> group_grad_max_sq(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> last_group_grad_sq(static_cast<std::size_t>(group_count), 0.0);
  std::vector<double> layer_grad_sums(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<double> layer_grad_max_sq(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<double> last_layer_grad_sq(static_cast<std::size_t>(layer_count), 0.0);
  std::vector<float> previous_gradient;
  std::vector<float> current_gradient;
  bool have_cosine = false;
  double cosine_sum = 0.0;
  int64_t cosine_count = 0;
  double forward_total = 0.0;
  double jepa_p_norm_sum = 0.0;
  double jepa_z_norm_sum = 0.0;
  double jepa_pred_grad_norm_sum = 0.0;
  double jepa_lambda_eff_sum = 0.0;
  double backward_total = 0.0;
  double optimizer_total = 0.0;
  double validation_total = 0.0;
  double checkpoint_total = 0.0;

  for (int64_t step = start_step; step < stop_step; ++step) {
    const std::vector<int32_t> ids =
        dataset.sample_batch(config.batch_size, seq, &rng, false);

    // «Последний» — последний в этом запуске, а не в расписании: на нём надо
    // снять диагностику и сохраниться, даже если расписание не кончилось.
    const bool last = step + 1 == stop_step;
    const bool wants_log =
        config.log_every > 0 && ((step + 1) % config.log_every == 0 || last);
    const bool wants_diagnostics =
        config.diagnostics_every > 0 &&
        ((step + 1) % config.diagnostics_every == 0 || last);

    // Диагностика считается только когда её собираются показать: редукции по
    // всем активациям стоят заметной доли шага, а меняются эти величины
    // медленно.
    nn::ForwardStats stats;
    nn::ForwardStats* stats_pointer =
        (wants_log || wants_diagnostics || last) ? &stats : nullptr;

    // Режим обучения включается ровно на прямой и обратный проход шага.
    // Дальше по коду идут оценка на проверочной выборке и диагностика, и там
    // дропаут был бы прямым враньём: проверочные потери зависели бы от
    // случайной маски.
    //
    // Зерно связано с номером шага, поэтому маски у каждого шага свои, но весь
    // прогон воспроизводится в точности.
    const Clock::time_point step_start = Clock::now();
    float loss_value = 0.0f;
    autograd::Var loss;
    double forward_seconds = 0.0;
    double backward_seconds = 0.0;
    const bool jepa_in_window =
        jepa_active && (config.jepa_stop <= 0 || step < config.jepa_stop);
    const bool jepa_view_masked = jepa_active && config.jepa_view == 1;
    const bool masked_pretrain =
        jepa_in_window && config.jepa_view == 0 && config.jepa_target == 2 &&
        step < config.jepa_pretrain_steps;
    const bool jepa_step =
        jepa_in_window &&
        (jepa_view_masked
             ? step >= config.jepa_start
             : (masked_pretrain ||
                (config.jepa_target != 2 && step >= config.jepa_start)));
    float jepa_lambda_eff = config.jepa_lambda;
    if (config.jepa_lambda_ramp > 0) {
      int64_t since = step - config.jepa_start + 1;
      if (since < 0) {
        since = 0;
      }
      if (since > config.jepa_lambda_ramp) {
        since = config.jepa_lambda_ramp;
      }
      jepa_lambda_eff *= static_cast<float>(since) /
                         static_cast<float>(config.jepa_lambda_ramp);
    }
    float jepa_loss_step = 0.0f;
    float jepa_inv_step = 0.0f;
    float jepa_var_step = 0.0f;
    float jepa_cov_step = 0.0f;
    float jepa_p_norm_step = 0.0f;
    float jepa_z_norm_step = 0.0f;
    float jepa_pred_grad_norm_step = 0.0f;
    Tensor jepa_teacher_hidden;
    std::vector<int32_t> student_ids = ids;
    std::vector<uint8_t> jepa_mask;  // 1 = целевая (замаскированная) позиция
    if (masked_pretrain || (jepa_step && jepa_view_masked)) {
      jepa_mask.assign(static_cast<std::size_t>(config.batch_size * seq), 0);
      Rng mask_rng(config.seed * 0x9e3779b97f4a7c15ULL ^
                   (static_cast<std::uint64_t>(step) + 1) *
                       0xbf58476d1ce4e5b9ULL);
      const int64_t len = config.jepa_mask_len;
      const int64_t max_start = seq - len;
      for (int64_t b = 0; b < config.batch_size; ++b) {
        for (int64_t blk = 0; blk < config.jepa_mask_blocks; ++blk) {
          const int64_t start =
              max_start > 0 ? static_cast<int64_t>(mask_rng.index(
                                  static_cast<std::uint64_t>(max_start + 1)))
                            : 0;
          for (int64_t t = start; t < start + len && t < seq; ++t) {
            jepa_mask[static_cast<std::size_t>(b * seq + t)] = 1;
          }
        }
      }
      for (std::size_t i = 0; i < student_ids.size(); ++i) {
        if (jepa_mask[i] != 0) {
          student_ids[i] = static_cast<int32_t>(config.jepa_mask_id);
        }
      }
    }
    if (jepa_step) {
      // Учитель: временно подменяем веса модели на EMA-веса θ̄, считаем
      // скрытые состояния без графа и без dropout (вне TrainingScope),
      // затем восстанавливаем веса студента θ до прямого прохода студента.
      if (jepa_needs_teacher) {
        copy_params_to_tensors(model_params, &jepa_student_backup);
        ema_copy_weights(model_params, jepa_teacher_weights);
        {
          const autograd::NoGradGuard no_grad;
          autograd::Var teacher_hidden;
          model->forward(ids, config.batch_size, seq, 0, nullptr, nullptr,
                         nullptr, &teacher_hidden, masked_pretrain);
          jepa_teacher_hidden = teacher_hidden.value().clone().contiguous();
        }
        ema_copy_weights(model_params, jepa_student_backup);
      }
    }
    {
      const nn::TrainingScope training(config.seed * 1000003u +
                                       static_cast<uint64_t>(step));
      const Clock::time_point forward_start = Clock::now();
      autograd::Var student_hidden;
      autograd::Var masked_student_hidden;
      if (masked_pretrain) {
        model->forward(student_ids, config.batch_size, seq, 0, nullptr,
                       nullptr, nullptr, &student_hidden, true);
      } else {
        loss = model->loss(ids, config.batch_size, seq, stats_pointer,
                           jepa_step ? &student_hidden : nullptr);
        if (jepa_step && jepa_view_masked) {
          model->forward(student_ids, config.batch_size, seq, 0, nullptr,
                         nullptr, nullptr, &masked_student_hidden, false);
        }
      }
      if (jepa_step) {
        const int64_t k = config.jepa_k;
        const int64_t d_model = model->config().d_model;
        const bool jepa_masked_weighting = masked_pretrain || jepa_view_masked;
        const int64_t count = jepa_masked_weighting ? seq : seq - k;
        const int64_t rows = config.batch_size * count;
        // Предиктор g(h): MLP d -> hidden -> d с SiLU.
        autograd::Var p_flat;
        autograd::Var z_flat;
        if (masked_pretrain) {
          const autograd::Var pred3d = jepa_fc2.forward(
              autograd::silu(jepa_fc1.forward(student_hidden)));
          p_flat = autograd::reshape(pred3d, Shape({rows, d_model}));
          z_flat = autograd::reshape(
              autograd::Var::constant(jepa_teacher_hidden),
              Shape({rows, d_model}));
        } else if (jepa_view_masked) {
          const autograd::Var pred3d = jepa_fc2.forward(
              autograd::silu(jepa_fc1.forward(masked_student_hidden)));
          p_flat = autograd::reshape(pred3d, Shape({rows, d_model}));
          Tensor target_hidden;
          if (config.jepa_view_target == 1) {
            target_hidden = student_hidden.value().clone().contiguous();
          } else {
            target_hidden = jepa_teacher_hidden;
          }
          z_flat = autograd::reshape(autograd::Var::constant(target_hidden),
                                     Shape({rows, d_model}));
        } else {
          const autograd::Var h_slice =
              autograd::slice(student_hidden, 1, 0, count);
          const autograd::Var predicted_3d =
              jepa_fc2.forward(autograd::silu(jepa_fc1.forward(h_slice)));
          p_flat = autograd::reshape(predicted_3d, Shape({rows, d_model}));
          if (config.jepa_target == 1) {
            const autograd::Var th =
                autograd::Var::constant(jepa_teacher_hidden);
            autograd::Var span;
            for (int64_t j = 1; j <= k; ++j) {
              const autograd::Var s = autograd::slice(th, 1, j, count);
              span = (j == 1) ? s : autograd::add(span, s);
            }
            const autograd::Var z_3d = autograd::mul_scalar(
                span, 1.0f / static_cast<float>(k));
            z_flat = autograd::reshape(z_3d, Shape({rows, d_model}));
          } else {
            const autograd::Var z_3d = autograd::slice(
                autograd::Var::constant(jepa_teacher_hidden), 1, k, count);
            z_flat = autograd::reshape(z_3d, Shape({rows, d_model}));
          }
        }
        const autograd::Var p_sq =
            autograd::sum(autograd::mul(p_flat, p_flat), {1}, true);
        const autograd::Var p_hat = autograd::div(
            p_flat, autograd::sqrt(autograd::add_scalar(p_sq, 1e-8f)));
        const autograd::Var z_sq =
            autograd::sum(autograd::mul(z_flat, z_flat), {1}, true);
        const autograd::Var z_hat = autograd::div(
            z_flat, autograd::sqrt(autograd::add_scalar(z_sq, 1e-8f)));
        const autograd::Var diff = autograd::sub(p_hat, z_hat);
        const autograd::Var mse_row =
            autograd::sum(autograd::mul(diff, diff), {1}, false);
        autograd::Var inv_loss;
        if (config.jepa_loss_kind == 2) {
          const autograd::Var logits = autograd::mul_scalar(
              autograd::matmul(p_hat, autograd::transpose(z_hat, 0, 1)),
              1.0f / config.jepa_temperature);
          std::vector<int32_t> targets(static_cast<std::size_t>(rows));
          for (int64_t i = 0; i < rows; ++i) {
            targets[static_cast<std::size_t>(i)] = static_cast<int32_t>(i);
          }
          inv_loss = autograd::cross_entropy(logits, targets);
        } else if (jepa_masked_weighting) {
          const autograd::Var cos_row =
              autograd::sum(autograd::mul(p_hat, z_hat), {1}, false);
          Tensor w_tensor = Tensor::uninitialized(Shape({rows}));
          float* wd = w_tensor.data();
          double wsum = 0.0;
          for (int64_t b = 0; b < config.batch_size; ++b) {
            for (int64_t t = 0; t < seq; ++t) {
              const float v =
                  jepa_mask[static_cast<std::size_t>(b * seq + t)] != 0
                      ? 1.0f
                      : 0.0f;
              wd[b * seq + t] = v;
              wsum += v;
            }
          }
          const float inv_w =
              wsum > 0.0 ? static_cast<float>(1.0 / wsum) : 0.0f;
          const autograd::Var w = autograd::Var::constant(w_tensor);
          if (config.jepa_loss_kind == 1) {
            inv_loss = autograd::mul_scalar(
                autograd::sum_all(autograd::mul(mse_row, w)), inv_w);
          } else {
            const autograd::Var weighted_cos = autograd::mul_scalar(
                autograd::sum_all(autograd::mul(cos_row, w)), inv_w);
            inv_loss =
                autograd::add_scalar(autograd::neg(weighted_cos), 1.0f);
          }
        } else {
          if (config.jepa_loss_kind == 1) {
            inv_loss = autograd::mean_all(mse_row);
          } else {
            const autograd::Var cos_mean =
                autograd::mean_all(autograd::mul(p_hat, z_hat));
            inv_loss =
                autograd::add_scalar(autograd::neg(cos_mean), 1.0f);
          }
        }
        // Анти-коллапс VICReg: var к 1 (или к std цели) + off-diag cov к 0.
        autograd::Var var_loss;
        autograd::Var cov_loss;
        if (config.jepa_vicreg > 0.0f) {
          const autograd::Var mean_row = autograd::mean(p_flat, {0}, true);
          const autograd::Var centered = autograd::sub(p_flat, mean_row);
          const autograd::Var var = autograd::mean(
              autograd::mul(centered, centered), {0}, false);
          const autograd::Var std = autograd::sqrt(
              autograd::add_scalar(var, 1e-4f));
          autograd::Var target_std;
          if (config.jepa_vicreg_mode == 1) {
            const autograd::Var z_mean = autograd::mean(z_flat, {0}, true);
            const autograd::Var zc = autograd::sub(z_flat, z_mean);
            const autograd::Var zv = autograd::mean(
                autograd::mul(zc, zc), {0}, false);
            target_std = autograd::sqrt(autograd::add_scalar(zv, 1e-4f));
          } else {
            target_std = autograd::Var::constant(
                Tensor::full(Shape({d_model}), 1.0f));
          }
          var_loss = autograd::mean_all(autograd::clamp_min(
              autograd::sub(target_std, std), 0.0f));
          const autograd::Var cov = autograd::mul_scalar(
              autograd::matmul(autograd::transpose(centered, 0, 1),
                               centered),
              1.0f / static_cast<float>(rows - 1));
          const autograd::Var off_diag =
              autograd::mul(cov, autograd::Var::constant(jepa_cov_mask));
          cov_loss = autograd::mul_scalar(
              autograd::sum_all(autograd::mul(off_diag, off_diag)),
              1.0f / static_cast<float>(d_model));
        }
        autograd::Var jepa_total = inv_loss;
        if (config.jepa_vicreg > 0.0f) {
          jepa_total = autograd::add(
              jepa_total,
              autograd::mul_scalar(autograd::add(var_loss, cov_loss),
                                   config.jepa_vicreg));
        }
        if (masked_pretrain) {
          loss = jepa_total;
        } else {
          loss = autograd::add(
              loss, autograd::mul_scalar(jepa_total, jepa_lambda_eff));
        }
        jepa_lambda_eff_sum +=
            masked_pretrain ? 0.0 : static_cast<double>(jepa_lambda_eff);
        jepa_loss_step = *jepa_total.value().data();
        jepa_inv_step = *inv_loss.value().data();
        jepa_var_step =
            config.jepa_vicreg > 0.0f ? *var_loss.value().data() : 0.0f;
        jepa_cov_step =
            config.jepa_vicreg > 0.0f ? *cov_loss.value().data() : 0.0f;
        const Tensor p_val = p_flat.value().contiguous();
        const Tensor z_val = z_flat.value().contiguous();
        double p_norm_sum = 0.0;
        double z_norm_sum = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
          double ps = 0.0;
          double zs = 0.0;
          for (int64_t c = 0; c < d_model; ++c) {
            const double pv = p_val.data()[r * d_model + c];
            const double zv = z_val.data()[r * d_model + c];
            ps += pv * pv;
            zs += zv * zv;
          }
          p_norm_sum += std::sqrt(ps);
          z_norm_sum += std::sqrt(zs);
        }
        jepa_p_norm_step =
            static_cast<float>(p_norm_sum / static_cast<double>(rows));
        jepa_z_norm_step =
            static_cast<float>(z_norm_sum / static_cast<double>(rows));
      }
      forward_seconds = seconds_since(forward_start);
      loss_value = *loss.value().data();
      LLM_CHECK_MSG(std::isfinite(loss_value),
                    "потери перестали быть конечными на шаге " << step);

      const Clock::time_point backward_start = Clock::now();
      optimizer.zero_grad();
      if (jepa_predictor_optimizer) {
        jepa_predictor_optimizer->zero_grad();
      }
      loss.backward();
      if (jepa_step) {
        double pred_sq = 0.0;
        for (std::size_t i = 0; i < jepa_predictor_params.size(); ++i) {
          const Tensor& g = jepa_predictor_params[i].value->grad();
          if (g.defined()) {
            pred_sq += AdamW::sum_squares(g);
          }
        }
        jepa_pred_grad_norm_step =
            static_cast<float>(std::sqrt(pred_sq));
      }
      backward_seconds = seconds_since(backward_start);
    }

    // Сырые градиенты до обрезки: нормы по группам и слоям, косинус с
    // предыдущим шагом. Ничего в графе и весах не меняется.
    std::vector<double> group_squares;
    std::vector<double> layer_squares;
    float cosine = 0.0f;
    analyze_gradients(params, param_info, group_count, layer_count,
                      &group_squares, &layer_squares,
                      config.track_gradient_cosine ? &current_gradient : nullptr,
                      config.track_gradient_cosine ? &previous_gradient : nullptr,
                      &have_cosine, &cosine);
    for (int64_t g = 0; g < group_count; ++g) {
      const std::size_t gi = static_cast<std::size_t>(g);
      const float value = static_cast<float>(std::sqrt(group_squares[gi]));
      report.group_grad_norms[gi].push_back(value);
      group_grad_sums[gi] += group_squares[gi];
      if (group_squares[gi] > group_grad_max_sq[gi]) {
        group_grad_max_sq[gi] = group_squares[gi];
      }
      last_group_grad_sq[gi] = group_squares[gi];
    }
    for (int64_t l = 0; l < layer_count; ++l) {
      const std::size_t li = static_cast<std::size_t>(l);
      layer_grad_sums[li] += layer_squares[li];
      if (layer_squares[li] > layer_grad_max_sq[li]) {
        layer_grad_max_sq[li] = layer_squares[li];
      }
      last_layer_grad_sq[li] = layer_squares[li];
    }
    if (config.track_gradient_cosine) {
      previous_gradient.swap(current_gradient);
    }
    if (have_cosine) {
      cosine_sum += cosine;
      ++cosine_count;
    }

    const Clock::time_point optimize_start = Clock::now();
    const float raw_norm = optimizer.clip_grad_norm(config.grad_clip);
    const float norm = raw_norm;
    const bool was_clipped = raw_norm > config.grad_clip;
    if (was_clipped) {
      ++report.grad_clip_events;
    }
    const float learning_rate = learning_rate_at(schedule, step);
    optimizer.step(learning_rate);
    if (jepa_predictor_optimizer) {
      jepa_predictor_optimizer->clip_grad_norm(config.grad_clip);
      jepa_predictor_optimizer->step(learning_rate * config.jepa_lr_mult);
    }
    model->update_moe_balance_bias();
    if (config.ema && ema_initialized && step >= config.ema_start) {
      const float beta_t = ema_decay_at(config.ema_beta, ema_updates);
      ema_update_weights(params, &ema_weights, beta_t);
      ++ema_updates;
    }
    if (jepa_active) {
      // Учитель — EMA весов студента, обновляется после шага оптимизатора.
      if (jepa_needs_teacher) {
        ema_update_weights(model_params, &jepa_teacher_weights,
                           config.jepa_ema_beta);
      }
    }
    const double optimizer_seconds = seconds_since(optimize_start);
    const double step_seconds = seconds_since(step_start);

    report.train_loss.push_back(loss_value);
    report.grad_norm.push_back(norm);
    report.update_ratio.push_back(optimizer.last_update_ratio());
    report.learning_rate.push_back(learning_rate);
    report.grad_was_clipped.push_back(was_clipped ? 1 : 0);
    report.grad_cosine.push_back(have_cosine ? cosine : 0.0f);
    if (jepa_step) {
      report.jepa_steps += 1;
      report.jepa_loss.push_back(jepa_loss_step);
      report.jepa_inv_loss.push_back(jepa_inv_step);
      report.jepa_var_loss.push_back(jepa_var_step);
      report.jepa_cov_loss.push_back(jepa_cov_step);
      report.jepa_loss_final = jepa_loss_step;
      report.jepa_inv_final = jepa_inv_step;
      report.jepa_var_final = jepa_var_step;
      report.jepa_cov_final = jepa_cov_step;
      report.jepa_p_norm_final = jepa_p_norm_step;
      report.jepa_z_norm_final = jepa_z_norm_step;
      report.jepa_pred_grad_norm_final = jepa_pred_grad_norm_step;
      jepa_p_norm_sum += jepa_p_norm_step;
      jepa_z_norm_sum += jepa_z_norm_step;
      jepa_pred_grad_norm_sum += jepa_pred_grad_norm_step;
    }
    report.step_seconds.push_back(static_cast<float>(step_seconds));
    report.forward_seconds.push_back(static_cast<float>(forward_seconds));
    report.backward_seconds.push_back(static_cast<float>(backward_seconds));
    report.optimizer_seconds.push_back(static_cast<float>(optimizer_seconds));
    forward_total += forward_seconds;
    backward_total += backward_seconds;
    optimizer_total += optimizer_seconds;
    if (last) {
      report.final_train_stats = stats;
      report.final_train_accuracy = stats.top1_accuracy;
      report.final_train_prediction_entropy = stats.prediction_entropy;
      report.final_train_log_z = stats.log_z;
    }

    if (config.verbose && wants_log) {
      const double elapsed =
          std::chrono::duration<double>(Clock::now() - start_time).count();
      const double tokens =
          static_cast<double>((step + 1) * config.batch_size * seq);
      const double per_step = elapsed / static_cast<double>(step + 1);
      const double remaining =
          per_step * static_cast<double>(config.steps - step - 1);

      std::printf("шаг %6lld/%lld ", static_cast<long long>(step + 1),
                  static_cast<long long>(config.steps));
      print_progress_bar(step + 1, config.steps);
      std::printf(
          "  потери %7.4f  перпл %7.1f  точность %5.1f%%  энтропия %5.3f\n",
          loss_value, std::exp(loss_value), 100.0 * stats.top1_accuracy,
          stats.prediction_entropy);
      // Полезная арифметика: общепринятое приближение 6 * параметров * токенов
      // на прямой и обратный проход вместе. Рядом с пропускной способностью
      // GEMM видно, сколько времени уходит не на умножение матриц.
      const double flops = 6.0 * static_cast<double>(model->parameter_count()) *
                           static_cast<double>(config.batch_size * seq);
      std::printf(
          "                                 норма∇ %6.3f  шаг/вес %.1e  "
          "скорость %.2e  %.0f ток/с  %.1f GFLOPS  осталось %s\n",
          norm, static_cast<double>(optimizer.last_update_ratio()),
          static_cast<double>(learning_rate), tokens / elapsed,
          flops / per_step / 1e9, format_duration(remaining).c_str());
      std::fflush(stdout);
    }

    if (wants_diagnostics) {
      float validation = 0.0f;
      // Диагностика снимается с проверочной выборки и усредняется по всем её
      // батчам. На одном обучающем батче разбивка потерь по четвертям окна
      // тонула в шуме: она скакала от -0.15 до +0.27 без всякой системы, то
      // есть не говорила ничего.
      nn::ForwardStats shown = stats;
      // Ноль проверочных батчей бывает не только по просьбе, но и когда
      // выборка короче одного окна. Тогда evaluate вернул бы ноль, и этот
      // ноль стал бы «лучшим» результатом навсегда.
      if (config.eval_batches != 0 &&
          dataset.validation_batch_count(config.batch_size, seq) > 0) {
        const Clock::time_point eval_start = Clock::now();
        ValidationSummary summary = evaluate_detailed(
            model, dataset, config.batch_size, seq, config.eval_batches,
            config.token_bytes);
        const double evaluation_seconds = seconds_since(eval_start);
        validation_total += evaluation_seconds;
        summary.seconds = evaluation_seconds;
        summary.elapsed_seconds = seconds_since(start_time);
        summary.step = step + 1;
        report.validation_history.push_back(summary);
        validation = summary.loss;
        shown = summary.stats;
        report.final_validation_loss = validation;
        report.final_validation_stats = shown;
        report.has_validation_stats = true;
        report.final_validation_accuracy = shown.top1_accuracy;
        report.final_validation_prediction_entropy =
            shown.prediction_entropy;
        report.final_validation_log_z = shown.log_z;

        if (report.best_step == 0 || validation < report.best_validation_loss) {
          report.best_validation_loss = validation;
          report.best_step = step + 1;
          // Сохраняем ровно здесь, а не в конце: к концу этот набор весов уже
          // не существует.
          if (config.keep_best && !config.checkpoint_path.empty()) {
            const Clock::time_point save_start = Clock::now();
            serialize::save_checkpoint(config.checkpoint_path, model, step + 1);
            checkpoint_total += seconds_since(save_start);
            saved_best = true;
          }
        }
      }
      report.final_accuracy = shown.top1_accuracy;
      report.final_prediction_entropy = shown.prediction_entropy;
      report.final_stats = shown;

      if (config.verbose) {
        print_diagnostics(shown,
                          grad_norm_by_layer(optimizer.parameters(),
                                             model->config().n_layers),
                          validation, loss_value);
        std::fflush(stdout);
      }
    }
    // Периодическое сохранение остаётся для случая, когда мерить нечем: без
    // проверочной выборки «лучший» определить невозможно, и последний —
    // единственный разумный выбор.
    if (!saved_best && config.checkpoint_every > 0 &&
        !config.checkpoint_path.empty() &&
        ((step + 1) % config.checkpoint_every == 0 || last)) {
      const Clock::time_point save_start = Clock::now();
      serialize::save_checkpoint(config.checkpoint_path, model, step + 1);
      checkpoint_total += seconds_since(save_start);
    }

    // Снимок пишется по тому же расписанию, что и чекпоинт, и обязательно на
    // последнем шаге запуска: иначе прерванный прогон потеряет всё, что успел
    // после предыдущего сохранения.
    if (!config.resume_path.empty() && config.checkpoint_every > 0 &&
        ((step + 1) % config.checkpoint_every == 0 || last)) {
      const Clock::time_point save_start = Clock::now();
      ResumeState state;
      state.step = step + 1;
      state.best_validation_loss = report.best_validation_loss;
      state.best_step = report.best_step;
      save_resume(config.resume_path, model, optimizer, state);
      checkpoint_total += seconds_since(save_start);
    }
  }

  if (config.ema) {
    report.ema_enabled = true;
    report.ema_beta = config.ema_beta;
    report.ema_start = config.ema_start;
    report.ema_updates = ema_updates;
    ema_distance_stats(params, ema_weights, &report.ema_distance_l2,
                       &report.ema_distance_rms, &report.ema_weight_norm,
                       &report.ema_theta_norm, &report.ema_parameter_count);
    report.ema_distance_rel =
        report.ema_theta_norm > 0.0
            ? report.ema_distance_l2 / report.ema_theta_norm
            : 0.0;
    if (!report.validation_history.empty()) {
      report.ema_val_loss_theta = report.validation_history.back().loss;
    }
    // Финальная оценка и чекпоинт — на усреднённых весах θ̄.
    ema_copy_weights(params, ema_weights);
    if (config.eval_batches != 0 &&
        dataset.validation_batch_count(config.batch_size, seq) > 0) {
      const Clock::time_point eval_start = Clock::now();
      ValidationSummary summary = evaluate_detailed(
          model, dataset, config.batch_size, seq, config.eval_batches,
          config.token_bytes);
      const double evaluation_seconds = seconds_since(eval_start);
      validation_total += evaluation_seconds;
      summary.seconds = evaluation_seconds;
      summary.elapsed_seconds = seconds_since(start_time);
      summary.step = stop_step;
      if (!report.validation_history.empty() &&
          report.validation_history.back().step == stop_step) {
        report.validation_history.back() = summary;
      } else {
        report.validation_history.push_back(summary);
      }
      report.final_validation_loss = summary.loss;
      report.final_validation_stats = summary.stats;
      report.has_validation_stats = true;
      report.final_validation_accuracy = summary.stats.top1_accuracy;
      report.final_validation_prediction_entropy =
          summary.stats.prediction_entropy;
      report.final_validation_log_z = summary.stats.log_z;
      report.final_accuracy = summary.stats.top1_accuracy;
      report.final_prediction_entropy = summary.stats.prediction_entropy;
      report.final_stats = summary.stats;
      report.ema_val_loss_ema = summary.loss;
      if (report.best_step == 0 ||
          summary.loss < report.best_validation_loss) {
        report.best_validation_loss = summary.loss;
        report.best_step = stop_step;
      }
    }
    if (!config.checkpoint_path.empty()) {
      const Clock::time_point save_start = Clock::now();
      serialize::save_checkpoint(config.checkpoint_path, model, stop_step);
      checkpoint_total += seconds_since(save_start);
    }
    if (config.verbose) {
      std::printf(
          "\nema: beta=%.6f start=%lld updates=%lld dist_l2=%.6f "
          "dist_rms=%.6e rel=%.6e val_theta=%.4f val_ema=%.4f\n",
          static_cast<double>(config.ema_beta),
          static_cast<long long>(config.ema_start),
          static_cast<long long>(ema_updates), report.ema_distance_l2,
          report.ema_distance_rms, report.ema_distance_rel,
          static_cast<double>(report.ema_val_loss_theta),
          static_cast<double>(report.ema_val_loss_ema));
      std::fflush(stdout);
    }
  }

  if (report.jepa_enabled && !report.jepa_loss.empty()) {
    const double count = static_cast<double>(report.jepa_loss.size());
    double loss_sum = 0.0;
    double inv_sum = 0.0;
    double var_sum = 0.0;
    double cov_sum = 0.0;
    for (std::size_t i = 0; i < report.jepa_loss.size(); ++i) {
      loss_sum += report.jepa_loss[i];
      inv_sum += report.jepa_inv_loss[i];
      var_sum += report.jepa_var_loss[i];
      cov_sum += report.jepa_cov_loss[i];
    }
    report.jepa_loss_mean = static_cast<float>(loss_sum / count);
    report.jepa_inv_mean = static_cast<float>(inv_sum / count);
    report.jepa_var_mean = static_cast<float>(var_sum / count);
    report.jepa_cov_mean = static_cast<float>(cov_sum / count);
    report.jepa_p_norm_mean = static_cast<float>(jepa_p_norm_sum / count);
    report.jepa_z_norm_mean = static_cast<float>(jepa_z_norm_sum / count);
    report.jepa_pred_grad_norm_mean =
        static_cast<float>(jepa_pred_grad_norm_sum / count);
    report.jepa_lambda_eff_mean =
        static_cast<float>(jepa_lambda_eff_sum / count);
  }
  report.seconds = seconds_since(start_time);
  const int64_t steps_run = static_cast<int64_t>(report.train_loss.size());
  if (!report.train_loss.empty()) {
    report.final_train_loss = report.train_loss.back();
    report.train_loss_first = report.train_loss.front();
    report.train_loss_best = report.train_loss.front();
    report.train_loss_best_step = start_step + 1;
    double grad_squares = 0.0;
    double update_squares = 0.0;
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      if (report.train_loss[i] < report.train_loss_best) {
        report.train_loss_best = report.train_loss[i];
        report.train_loss_best_step = start_step + static_cast<int64_t>(i) + 1;
      }
      const float g = report.grad_norm[i];
      const float u = report.update_ratio[i];
      grad_squares += static_cast<double>(g) * g;
      update_squares += static_cast<double>(u) * u;
      if (g > report.grad_norm_max) {
        report.grad_norm_max = g;
      }
      if (u > report.update_ratio_max) {
        report.update_ratio_max = u;
      }
    }
    const double count = static_cast<double>(report.train_loss.size());
    report.grad_norm_mean =
        static_cast<float>(std::sqrt(grad_squares / count));
    report.update_ratio_mean =
        static_cast<float>(std::sqrt(update_squares / count));
    report.grad_norm_final = report.grad_norm.back();
    report.update_ratio_final = report.update_ratio.back();

    // Распределения нормы градиента и update ratio.
    std::vector<float> sorted_grad = report.grad_norm;
    std::sort(sorted_grad.begin(), sorted_grad.end());
    report.grad_norm_p50 = quantile_sorted(sorted_grad, 0.50);
    report.grad_norm_p90 = quantile_sorted(sorted_grad, 0.90);
    report.grad_norm_p99 = quantile_sorted(sorted_grad, 0.99);
    {
      double sum = 0.0;
      for (std::size_t i = 0; i < report.grad_norm.size(); ++i) {
        const double value = report.grad_norm[i];
        sum += value;
      }
      const double mean = sum / count;
      double variance = 0.0;
      for (std::size_t i = 0; i < report.grad_norm.size(); ++i) {
        const double delta = report.grad_norm[i] - mean;
        variance += delta * delta;
      }
      report.grad_norm_std =
          static_cast<float>(std::sqrt(variance / count));
    }
    std::vector<float> sorted_update = report.update_ratio;
    std::sort(sorted_update.begin(), sorted_update.end());
    report.update_ratio_p50 = quantile_sorted(sorted_update, 0.50);
    report.update_ratio_p90 = quantile_sorted(sorted_update, 0.90);
    report.update_ratio_p99 = quantile_sorted(sorted_update, 0.99);

    // Агрегаты траектории потерь и скачки.
    std::vector<float> sorted_loss = report.train_loss;
    std::sort(sorted_loss.begin(), sorted_loss.end());
    report.train_loss_min = sorted_loss.front();
    report.train_loss_max = sorted_loss.back();
    report.train_loss_median = quantile_sorted(sorted_loss, 0.50);
    double loss_sum = 0.0;
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      loss_sum += report.train_loss[i];
    }
    const double loss_mean = loss_sum / count;
    double loss_variance = 0.0;
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      const double delta = report.train_loss[i] - loss_mean;
      loss_variance += delta * delta;
    }
    report.train_loss_std =
        static_cast<float>(std::sqrt(loss_variance / count));
    std::vector<float> deviations;
    deviations.reserve(report.train_loss.size());
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      deviations.push_back(std::fabs(report.train_loss[i] -
                                     report.train_loss_median));
    }
    std::sort(deviations.begin(), deviations.end());
    report.train_loss_mad = quantile_sorted(deviations, 0.50);
    double spread = static_cast<double>(
        report.train_loss_mad > 0.0f ? report.train_loss_mad
                                     : report.train_loss_std);
    if (spread <= 1e-6) {
      spread = 1e-6;
    }
    const double spike_threshold =
        static_cast<double>(report.train_loss_median) + 5.0 * spread;
    double recovery_sum = 0.0;
    int64_t recovery_count = 0;
    for (std::size_t i = 0; i < report.train_loss.size(); ++i) {
      if (static_cast<double>(report.train_loss[i]) > spike_threshold) {
        ++report.loss_spike_count;
        if (report.train_loss[i] > report.loss_spike_max) {
          report.loss_spike_max = report.train_loss[i];
        }
        for (std::size_t j = i + 1; j < report.train_loss.size(); ++j) {
          if (report.train_loss[j] <= report.train_loss_median) {
            recovery_sum += static_cast<double>(j - i);
            ++recovery_count;
            break;
          }
        }
      }
    }
    report.loss_spike_recovery_steps_mean =
        recovery_count > 0
            ? static_cast<float>(recovery_sum /
                                 static_cast<double>(recovery_count))
            : 0.0f;

    report.grad_cosine_mean =
        cosine_count > 0
            ? static_cast<float>(cosine_sum /
                                 static_cast<double>(cosine_count))
            : 0.0f;
    report.grad_cosine_final =
        report.grad_cosine.empty() ? 0.0f : report.grad_cosine.back();
  }

  // Времена фаз и распределения длительности шага/замера.
  report.forward_seconds_total = forward_total;
  report.backward_seconds_total = backward_total;
  report.optimizer_seconds_total = optimizer_total;
  report.validation_seconds_total = validation_total;
  report.checkpoint_seconds_total = checkpoint_total;
  const double known_seconds =
      forward_total + backward_total + optimizer_total + validation_total +
      checkpoint_total;
  report.other_seconds_total =
      report.seconds > known_seconds ? report.seconds - known_seconds : 0.0;
  if (!report.step_seconds.empty()) {
    double sum = 0.0;
    for (std::size_t i = 0; i < report.step_seconds.size(); ++i) {
      sum += report.step_seconds[i];
    }
    report.step_time_mean =
        sum / static_cast<double>(report.step_seconds.size());
    std::vector<float> sorted_steps = report.step_seconds;
    std::sort(sorted_steps.begin(), sorted_steps.end());
    report.step_time_p50 = quantile_sorted(sorted_steps, 0.50);
    report.step_time_p95 = quantile_sorted(sorted_steps, 0.95);
    report.step_time_max = sorted_steps.back();
  }
  if (!report.validation_history.empty()) {
    std::vector<float> times;
    double sum = 0.0;
    for (std::size_t i = 0; i < report.validation_history.size(); ++i) {
      const float value =
          static_cast<float>(report.validation_history[i].seconds);
      times.push_back(value);
      sum += value;
    }
    std::sort(times.begin(), times.end());
    report.validation_time_mean =
        sum / static_cast<double>(times.size());
    report.validation_time_p95 = quantile_sorted(times, 0.95);
  }

  // Сводки по группам и слоям: нормы весов, относительное изменение,
  // градиенты и update ratio.
  build_group_and_layer_stats(
      params, param_info, group_count, layer_count, initial_weights,
      optimizer.update_ratios(), last_group_grad_sq, group_grad_sums,
      group_grad_max_sq, last_layer_grad_sq, layer_grad_sums,
      layer_grad_max_sq, steps_run, &report.groups, &report.layers);

  report.tokens_processed = static_cast<int64_t>(report.train_loss.size()) *
                            config.batch_size * seq;
  if (report.seconds > 0.0) {
    report.steps_per_second =
        static_cast<double>(report.train_loss.size()) / report.seconds;
    report.tokens_per_second =
        static_cast<double>(report.tokens_processed) / report.seconds;
  }
  report.approx_total_gflops =
      6.0 * static_cast<double>(model->parameter_count()) *
      static_cast<double>(report.tokens_processed) / 1e9;
  return report;
}

std::vector<float> overfit_batch(nn::Model* model,
                                 const std::vector<int32_t>& ids, int64_t batch,
                                 int64_t seq, int64_t steps,
                                 float learning_rate) {
  LLM_CHECK(model != nullptr);
  AdamWConfig optimizer_config;
  // Регуляризация здесь мешает: цель — именно запомнить батч.
  optimizer_config.weight_decay = 0.0f;
  // Обучаемые, а не все: при дообучении адаптерами базовые веса заморожены,
  // и заводить на них моменты Адама — чистая трата памяти.
  AdamW optimizer(model->trainable_parameters(), optimizer_config);

  std::vector<float> history;
  for (int64_t step = 0; step < steps; ++step) {
    autograd::Var loss = model->loss(ids, batch, seq);
    history.push_back(*loss.value().data());
    optimizer.zero_grad();
    loss.backward();
    optimizer.clip_grad_norm(1.0f);
    optimizer.step(learning_rate);
    model->update_moe_balance_bias();
  }
  return history;
}

}  // namespace train
}  // namespace llm
