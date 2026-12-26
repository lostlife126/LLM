#include "nn/model.h"

#include <cmath>
#include <limits>
#include <sstream>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"
#include "nn/dropout.h"
#include "ops/elementwise.h"
#include "ops/loss.h"
#include "ops/matmul.h"
#include "ops/nn.h"

namespace llm {
namespace nn {
namespace {

using autograd::Var;

Tensor normal_tensor(const Shape& shape, float stddev, Rng* rng) {
  Tensor tensor = Tensor::uninitialized(shape);
  Span<float> values = tensor.flat();
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = rng->normal(0.0f, stddev);
  }
  return tensor;
}

// Сумма квадратов элементов плотного тензора — для отношения норм адаптера.
double tensor_sum_squares(const Tensor& tensor) {
  const Tensor dense = tensor.contiguous();
  const float* data = dense.data();
  double total = 0.0;
  for (int64_t i = 0; i < dense.numel(); ++i) {
    total += static_cast<double>(data[i]) * data[i];
  }
  return total;
}

// Среднее exp(x) по элементам — средний коэффициент затухания GDN.
float mean_exp_value(const Tensor& tensor) {
  if (tensor.numel() == 0) {
    return 0.0f;
  }
  const Tensor dense = tensor.contiguous();
  const float* data = dense.data();
  double total = 0.0;
  for (int64_t i = 0; i < dense.numel(); ++i) {
    total += std::exp(static_cast<double>(data[i]));
  }
  return static_cast<float>(total / static_cast<double>(dense.numel()));
}

float quiet_nan() {
  return std::numeric_limits<float>::quiet_NaN();
}

// Веса выходных проекций инициализируются меньшими, чем остальные.
//
// Каждый слой добавляет в остаточный поток два вклада — от внимания и от FFN.
// Без поправки дисперсия потока растёт пропорционально глубине, и к последнему
// слою активации выходят из рабочего диапазона. Деление на sqrt(2 * n_layers)
// держит дисперсию примерно постоянной по глубине.
float residual_init_std(const ModelConfig& config) {
  return config.init_std /
         std::sqrt(2.0f * static_cast<float>(config.n_layers));
}

// Grouped RMSNorm с весом (1 + w) (Qwen4MoeTextRMSNorm, group_size=d_model):
// вход (B,S,hc*d) делится на hc групп по d_model, каждая нормируется по RMS,
// затем поэлементно умножается на (1 + weight). Используется PLE-слоем
// (norm_key, norm_query, norm_conv); арифметика та же, что в GatedResidual.
Var grouped_rms_norm_one_plus_w(const Var& input, const Var& weight,
                                int64_t hc_count, int64_t d_model, float eps) {
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  LLM_CHECK_MSG(input.shape().rank() == 3 &&
                    input.shape().dim(2) == hc_count * d_model,
                "grouped_rms_norm: ожидается (batch, seq, hc*d_model)");
  Var grouped =
      autograd::reshape(input, Shape({batch, seq, hc_count, d_model}));
  const Var sq = autograd::mul(grouped, grouped);
  const Var variance = autograd::mean(sq, {3}, true);
  const Var denom = autograd::sqrt(autograd::add_scalar(variance, eps));
  grouped = autograd::div(grouped, denom);
  const Var flat = autograd::reshape(
      grouped, Shape({batch, seq, hc_count * d_model}));
  return autograd::mul(flat, autograd::add_scalar(weight, 1.0f));
}

}  // namespace

Norm::Norm(const ModelConfig& config, Rng* rng)
    : kind_(config.norm), eps_(config.norm_eps) {
  // Генератор не используется: нормировка стартует с тождественного
  // преобразования, а не со случайных весов. Аргумент оставлен ради
  // единообразия с остальными слоями.
  (void)rng;
  // У Gemma нормировка умножает на (1 + w), поэтому её вектор стартует с нуля:
  // так эффективный масштаб на старте равен единице, как у обычной RMSNorm с
  // единичным весом.
  const float initial_weight = kind_ == NormKind::kGemmaRmsNorm ? 0.0f : 1.0f;
  weight_ = Var::leaf(Tensor::full(Shape({config.d_model}), initial_weight),
                      true, "norm.weight");
  if (kind_ == NormKind::kLayerNorm) {
    bias_ =
        Var::leaf(Tensor::zeros(Shape({config.d_model})), true, "norm.bias");
  }
}

Var Norm::forward(const Var& input) const {
  if (kind_ == NormKind::kLayerNorm) {
    return autograd::layer_norm(input, weight_, bias_, eps_);
  }
  if (kind_ == NormKind::kGemmaRmsNorm) {
    // (1 + w) собирается из того же сложения, что и в автограде: градиент по
    // весу тогда течёт через него без отдельного ядра.
    return autograd::rms_norm(input, autograd::add_scalar(weight_, 1.0f), eps_);
  }
  return autograd::rms_norm(input, weight_, eps_);
}

void Norm::freeze() {
  weight_ = Var::constant(weight_.value());
  if (kind_ == NormKind::kLayerNorm) {
    bias_ = Var::constant(bias_.value());
  }
}

void Norm::collect(const std::string& prefix,
                   std::vector<NamedParameter>* out) {
  NamedParameter weight;
  weight.name = prefix + ".weight";
  weight.value = &weight_;
  out->push_back(weight);
  if (kind_ == NormKind::kLayerNorm) {
    NamedParameter bias;
    bias.name = prefix + ".bias";
    bias.value = &bias_;
    out->push_back(bias);
  }
}

Linear::Linear(int64_t in_features, int64_t out_features, float init_std,
               Rng* rng, bool use_bias)
    : weight_(Var::leaf(
          normal_tensor(Shape({in_features, out_features}), init_std, rng),
          true, "linear.weight")) {
  if (use_bias) {
    // Bias стартует с нуля: при обучении с нуля модель на старте совпадает с
    // моделью без bias, а готовые веса Qwen2 приходят из файла.
    bias_ =
        Var::leaf(Tensor::zeros(Shape({out_features})), true, "linear.bias");
    has_bias_ = true;
  }
}

Var Linear::forward(const Var& input) const {
  Var base = autograd::matmul(input, weight_);
  if (has_bias_) {
    // ops::add растягивает bias (out) до (batch, seq, out), а обратный проход
    // суммирует градиент обратно к форме bias (reduce_to_shape).
    base = autograd::add(base, bias_);
  }
  if (!has_lora_) {
    return base;
  }
  // Порядок умножения существен: (x * A) * B требует двух умножений на узкие
  // матрицы, а (A * B) сначала построило бы полную матрицу размера
  // вход x выход — то есть ровно ту экономию, ради которой всё затевалось, и
  // потеряло бы.
  const Var adapter =
      autograd::matmul(autograd::matmul(input, lora_a_), lora_b_);
  return autograd::add(base, autograd::mul_scalar(adapter, lora_scale_));
}

void Linear::freeze() {
  // Значение остаётся, узел графа исчезает: градиент до веса больше не
  // доходит, и оптимизатор его не увидит.
  weight_ = Var::constant(weight_.value());
  if (has_bias_) {
    bias_ = Var::constant(bias_.value());
  }
}

void Linear::enable_lora(int64_t rank, float alpha, Rng* rng) {
  LLM_CHECK_GT(rank, static_cast<int64_t>(0));
  const int64_t in_features = weight_.shape().dim(0);
  const int64_t out_features = weight_.shape().dim(1);
  LLM_CHECK_MSG(rank < in_features && rank < out_features,
                "ранг " << rank << " не меньше размеров матрицы "
                        << weight_.shape() << " — экономии не будет");

  lora_a_ = Var::leaf(normal_tensor(Shape({in_features, rank}), 0.02f, rng),
                      true, "lora_a");
  // B начинается с нуля: пока она нулевая, адаптер не даёт вклада, и модель в
  // начале дообучения в точности совпадает с исходной.
  lora_b_ =
      Var::leaf(Tensor::zeros(Shape({rank, out_features})), true, "lora_b");
  lora_scale_ = alpha / static_cast<float>(rank);
  has_lora_ = true;
}

void Linear::merge_lora() {
  if (!has_lora_) {
    return;
  }
  // W += scale * A * B. После этого адаптер не нужен: он растворён в весе.
  const Tensor product = ops::matmul(lora_a_.value(), lora_b_.value());
  const Tensor scaled = ops::mul_scalar(product, lora_scale_);
  Tensor updated = weight_.value();
  ops::add_into(scaled, &updated);

  const bool trainable = weight_.requires_grad();
  weight_ = trainable ? Var::leaf(updated, true, "linear.weight")
                      : Var::constant(updated);
  lora_a_ = Var();
  lora_b_ = Var();
  lora_scale_ = 0.0f;
  has_lora_ = false;
}

std::vector<float> Linear::weight_values() const {
  const Tensor dense = weight_.value().contiguous();
  const float* data = dense.data();
  return std::vector<float>(data, data + dense.numel());
}

void Linear::set_weight_values(const std::vector<float>& values) {
  Tensor& weight = weight_.value();
  LLM_CHECK_MSG(weight.defined(), "linear.weight не инициализирован");
  LLM_CHECK_MSG(static_cast<int64_t>(values.size()) == weight.numel(),
                "размер веса linear не совпадает: " << values.size() << " != "
                                                    << weight.numel());
  float* data = weight.data();
  for (std::size_t i = 0; i < values.size(); ++i) {
    data[i] = values[i];
  }
}

void Linear::collect(const std::string& prefix,
                     std::vector<NamedParameter>* out) {
  NamedParameter parameter;
  parameter.name = prefix + ".weight";
  parameter.value = &weight_;
  out->push_back(parameter);

  if (has_bias_) {
    NamedParameter bias;
    bias.name = prefix + ".bias";
    bias.value = &bias_;
    out->push_back(bias);
  }

  if (has_lora_) {
    NamedParameter a;
    a.name = prefix + ".lora_a";
    a.value = &lora_a_;
    out->push_back(a);

    NamedParameter b;
    b.name = prefix + ".lora_b";
    b.value = &lora_b_;
    out->push_back(b);
  }
}

GatedResidual::GatedResidual(const ModelConfig& config, bool use_combine,
                             Rng* rng)
    : use_combine_(use_combine),
      hc_count_(config.hc_count),
      d_model_(config.d_model),
      eps_(config.norm_eps) {
  LLM_CHECK_MSG(hc_count_ > 1 && config.hc_lowrank > 0,
                "GatedResidual требует hc_count > 1 и hc_lowrank > 0");
  const int64_t hc_dim = hc_count_ * d_model_;
  // HF Qwen4MoeTextRMSNorm: weight zeros, forward умножает на (1 + weight).
  norm_weight_ = Var::leaf(Tensor::zeros(Shape({hc_dim})), true,
                           "hc_norm.weight");
  // Все проекции — nn.Linear(..., bias=False) с generic init HF (normal,
  // std=initializer_range=config.init_std).
  input_mix_weight_down_ =
      Linear(hc_dim, config.hc_lowrank, config.init_std, rng, false);
  input_mix_weight_up_ =
      Linear(config.hc_lowrank, hc_dim, config.init_std, rng, false);
  if (use_combine_) {
    block_inject_weight_ =
        Linear(hc_dim, hc_count_, config.init_std, rng, false);
  }
}

Var GatedResidual::normalize(const Var& hyper_input) const {
  const int64_t batch = hyper_input.shape().dim(0);
  const int64_t seq = hyper_input.shape().dim(1);
  LLM_CHECK_MSG(hyper_input.shape().rank() == 3 &&
                    hyper_input.shape().dim(2) == hc_count_ * d_model_,
                "GatedResidual: ожидается (batch, seq, hc_count*d_model)");
  // Grouped RMSNorm: нормировка отдельно по каждому потоку (group_size=d),
  // затем масштаб (1+w) поэлементно по hc*d.
  Var grouped = autograd::reshape(
      hyper_input, Shape({batch, seq, hc_count_, d_model_}));
  const Var sq = autograd::mul(grouped, grouped);
  const Var variance = autograd::mean(sq, {3}, true);
  const Var denom =
      autograd::sqrt(autograd::add_scalar(variance, eps_));
  grouped = autograd::div(grouped, denom);
  const Var flat = autograd::reshape(
      grouped, Shape({batch, seq, hc_count_ * d_model_}));
  const Var gamma = autograd::add_scalar(norm_weight_, 1.0f);
  return autograd::mul(flat, gamma);
}

Var GatedResidual::mix_from_normalized(const Var& normalized) const {
  const int64_t batch = normalized.shape().dim(0);
  const int64_t seq = normalized.shape().dim(1);
  Var low = input_mix_weight_down_.forward(normalized);
  low = autograd::mul_scalar(low, 1.0f / static_cast<float>(hc_count_));
  const Var up = input_mix_weight_up_.forward(autograd::silu(low));
  const Var mix = autograd::sigmoid(up);
  const Var hn4 = autograd::reshape(
      normalized, Shape({batch, seq, hc_count_, d_model_}));
  const Var mix4 =
      autograd::reshape(mix, Shape({batch, seq, hc_count_, d_model_}));
  const Var weighted = autograd::mul(mix4, hn4);
  return autograd::mean(weighted, {2}, false);
}

Var GatedResidual::forward_combine(const Var& hyper_input, Var* residual,
                                   Var* injection_weights) const {
  LLM_CHECK_MSG(use_combine_,
                "forward_combine вызван у финального mixer без inject");
  const Var normalized = normalize(hyper_input);
  const Var mixed = mix_from_normalized(normalized);
  if (residual != nullptr) {
    *residual = hyper_input;
  }
  if (injection_weights != nullptr) {
    Var logits = block_inject_weight_.forward(normalized);
    logits =
        autograd::mul_scalar(logits, 1.0f / static_cast<float>(hc_count_));
    *injection_weights =
        autograd::mul_scalar(autograd::sigmoid(logits), 2.0f);
  }
  return mixed;
}

Var GatedResidual::forward_mixer(const Var& hyper_input) const {
  LLM_CHECK_MSG(!use_combine_,
                "forward_mixer вызван у GatedResidual с use_combine=true");
  const Var normalized = normalize(hyper_input);
  return mix_from_normalized(normalized);
}

void GatedResidual::collect(const std::string& prefix,
                            std::vector<NamedParameter>* out) {
  NamedParameter norm;
  norm.name = prefix + ".hc_norm.weight";
  norm.value = &norm_weight_;
  out->push_back(norm);
  input_mix_weight_down_.collect(prefix + ".input_mix_weight_down", out);
  input_mix_weight_up_.collect(prefix + ".input_mix_weight_up", out);
  if (use_combine_) {
    block_inject_weight_.collect(prefix + ".block_inject_weight", out);
  }
}

void GatedResidual::freeze() {
  norm_weight_ = Var::constant(norm_weight_.value());
  input_mix_weight_down_.freeze();
  input_mix_weight_up_.freeze();
  if (use_combine_) {
    block_inject_weight_.freeze();
  }
}

Qwen4Ple::Qwen4Ple(const ModelConfig& config, int64_t layer,
                   int64_t ple_layer_index, Rng* rng)
    : layer_(layer), ple_layer_index_(ple_layer_index) {
  ngram_size_ = config.ngram_size;
  context_len_ = ngram_size_ - 1;
  heads_per_ngram_ = config.heads_per_ngram;
  ngram_heads_ = config.ngram_heads();
  embed_dim_ = config.qwen4_ple_embed_dim();
  head_dim_ = config.ngram_head_dim();
  hidden_size_ = config.d_model;
  hc_count_ = config.hc_count;
  hc_dim_ = hc_count_ * hidden_size_;
  conv_kernel_ = config.ple_conv_kernel_size;
  conv_dilation_ = ngram_size_;
  conv_state_len_ = config.qwen4_ple_conv_state_len();
  eos_token_id_ = config.ple_eos_token_id;
  eos_fill_ = static_cast<int32_t>(config.qwen4_ple_eos_fill());
  eps_ = config.norm_eps;

  config.ngram_head_layout(ple_layer_index_, &head_vocab_sizes_,
                           &head_offsets_);
  layer_multipliers_ = config.ngram_layer_multipliers(ple_layer_index_);
  const int64_t padded_vocab = config.qwen4_ple_padded_vocab(ple_layer_index_);

  // HF _init_weights: nn.Embedding/Linear — normal(std=initializer_range);
  // RMSNorm — zeros ((1+w)); PLE conv1d.weight — zeros (L1031-1032).
  ngram_embedding_ = Var::leaf(
      normal_tensor(Shape({padded_vocab, head_dim_}), config.init_std, rng),
      true, "ngram_embedding.weight");
  key_proj_ = Linear(embed_dim_, hc_dim_, config.init_std, rng, false);
  value_proj_ = Linear(embed_dim_, hidden_size_, config.init_std, rng, false);
  norm_key_ = Var::leaf(Tensor::zeros(Shape({hc_dim_})), true,
                        "norm_key.weight");
  norm_query_ = Var::leaf(Tensor::zeros(Shape({hc_dim_})), true,
                          "norm_query.weight");
  norm_conv_ = Var::leaf(Tensor::zeros(Shape({hc_dim_})), true,
                         "norm_conv.weight");
  conv_weight_ = Var::leaf(
      Tensor::zeros(Shape({hc_dim_, conv_kernel_})), true, "conv1d.weight");
}

Var Qwen4Ple::forward(const Var& hidden_states,
                      const std::vector<int32_t>& ids, int64_t batch,
                      int64_t seq, KvCache* cache) const {
  LLM_CHECK_MSG(static_cast<int64_t>(ids.size()) == batch * seq,
                "Qwen4 PLE: ids.size() != batch*seq");
  LLM_CHECK_MSG(hidden_states.shape() ==
                    Shape({batch, seq, hc_dim_}),
                "Qwen4 PLE: ожидается (batch, seq, hc_count*d_model)");
  LLM_CHECK_MSG(ngram_size_ >= 2 && conv_kernel_ >= 1 && ngram_heads_ > 0,
                "Qwen4 PLE: некорректные параметры конфигурации");

  // Предыдущий n-граммный контекст (context_len id) на батч.
  std::vector<int32_t> previous;
  if (cache != nullptr) {
    LLM_CHECK_MSG(cache->batch() == batch,
                  "Qwen4 PLE: батч кэша не совпадает с батчем входа");
    cache->read_ple_token_state(layer_, &previous);
  } else {
    previous.assign(static_cast<std::size_t>(batch * context_len_), eos_fill_);
  }

  // token_history = [previous_context, ids] (B, L), L = context_len + seq.
  const int64_t history_len = context_len_ + seq;
  std::vector<int32_t> history(
      static_cast<std::size_t>(batch * history_len));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < context_len_; ++c) {
      history[static_cast<std::size_t>(b * history_len + c)] =
          previous[static_cast<std::size_t>(b * context_len_ + c)];
    }
    for (int64_t t = 0; t < seq; ++t) {
      history[static_cast<std::size_t>(b * history_len + context_len_ + t)] =
          ids[static_cast<std::size_t>(b * seq + t)];
    }
  }

  // _shift_right_ignore_eos для shift = 0..ngram_size-1. Нужны только
  // выходные позиции p = context_len + t (последние seq позиций истории).
  std::vector<int32_t> shifted(
      static_cast<std::size_t>(batch * seq * ngram_size_));
  for (int64_t b = 0; b < batch; ++b) {
    const int32_t* row =
        history.data() + static_cast<std::size_t>(b * history_len);
    int64_t last_eos_before = -1;
    for (int64_t p = 0; p < history_len; ++p) {
      if (p >= context_len_) {
        const int64_t t = p - context_len_;
        const int64_t position_in_segment =
            p - (last_eos_before + 1);
        for (int64_t shift = 0; shift < ngram_size_; ++shift) {
          int32_t value = eos_fill_;
          if (shift == 0) {
            value = row[p];
          } else {
            const int64_t source = p - shift;
            const bool valid = position_in_segment >= shift && source >= 0;
            value = valid ? row[source] : eos_fill_;
          }
          shifted[static_cast<std::size_t>(
              (b * seq + t) * ngram_size_ + shift)] = value;
        }
      }
      if (eos_token_id_ >= 0 && row[p] == eos_token_id_) {
        last_eos_before = p;
      }
    }
  }

  // Хэш n-грамм: биграммы (heads 0..heads_per_ngram-1), триграммы и т.д.
  // shifted[0] * mult[0] XOR shifted[1] * mult[1] ...; затем id = mixed mod
  // size_h + offset_h (int64-арифметика, произведение < 2^63).
  std::vector<int32_t> ngram_ids(static_cast<std::size_t>(
      batch * seq * ngram_heads_));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const int32_t* sh = shifted.data() +
                          static_cast<std::size_t>(
                              (b * seq + t) * ngram_size_);
      int32_t* out = ngram_ids.data() +
                     static_cast<std::size_t>((b * seq + t) * ngram_heads_);
      for (int64_t ngram = 2; ngram <= ngram_size_; ++ngram) {
        const int64_t start = (ngram - 2) * heads_per_ngram_;
        uint64_t mixed = static_cast<uint64_t>(
                             static_cast<int64_t>(sh[0])) *
                         layer_multipliers_[0];
        for (int64_t position = 1; position < ngram; ++position) {
          mixed ^= static_cast<uint64_t>(
                       static_cast<int64_t>(sh[position])) *
                   layer_multipliers_[static_cast<std::size_t>(position)];
        }
        for (int64_t head = 0; head < heads_per_ngram_; ++head) {
          const int64_t global_head = start + head;
          const uint64_t size = static_cast<uint64_t>(
              head_vocab_sizes_[static_cast<std::size_t>(global_head)]);
          const int64_t id =
              static_cast<int64_t>(mixed % size) +
              head_offsets_[static_cast<std::size_t>(global_head)];
          out[global_head] = static_cast<int32_t>(id);
        }
      }
    }
  }

  if (cache != nullptr) {
    std::vector<int32_t> next(static_cast<std::size_t>(batch * context_len_));
    for (int64_t b = 0; b < batch; ++b) {
      const int32_t* row =
          history.data() + static_cast<std::size_t>(b * history_len);
      for (int64_t c = 0; c < context_len_; ++c) {
        next[static_cast<std::size_t>(b * context_len_ + c)] =
            row[history_len - context_len_ + c];
      }
    }
    cache->write_ple_token_state(layer_, next);
  }

  const Var flat_embedding =
      autograd::embedding(ngram_embedding_, ngram_ids);
  const Var embeddings =
      autograd::reshape(flat_embedding, Shape({batch, seq, embed_dim_}));

  const Var key_normed = grouped_rms_norm_one_plus_w(
      key_proj_.forward(embeddings), norm_key_, hc_count_, hidden_size_, eps_);
  const Var value = value_proj_.forward(embeddings);
  const Var query_normed = grouped_rms_norm_one_plus_w(
      hidden_states, norm_query_, hc_count_, hidden_size_, eps_);

  const Var key4 = autograd::reshape(
      key_normed, Shape({batch, seq, hc_count_, hidden_size_}));
  const Var query4 = autograd::reshape(
      query_normed, Shape({batch, seq, hc_count_, hidden_size_}));
  const Var dot = autograd::sum(autograd::mul(key4, query4), {3}, true);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hidden_size_));
  Var gate = autograd::mul_scalar(dot, scale);
  // gate = sign(g) * sqrt(max(|g|, 1e-6)) (HF L976).
  gate = autograd::mul(autograd::sqrt(autograd::clamp_min(
                           autograd::absolute(gate), 1.0e-6f)),
                       autograd::sign(gate));
  const Var gated = autograd::mul(
      autograd::sigmoid(gate),
      autograd::reshape(value, Shape({batch, seq, 1, hidden_size_})));
  const Var gated_flat = autograd::reshape(
      gated, Shape({batch, seq, hc_dim_}));
  const Var gated_normed = grouped_rms_norm_one_plus_w(
      gated_flat, norm_conv_, hc_count_, hidden_size_, eps_);

  Tensor conv_state;
  if (cache != nullptr) {
    conv_state = cache->ple_conv_state(layer_);
  }
  const autograd::CausalConv1dSiluResult conv =
      autograd::causal_conv1d_silu(gated_normed, conv_weight_, conv_state,
                                   conv_dilation_);
  if (cache != nullptr) {
    cache->write_ple_conv_state(layer_, conv.final_state);
  }
  return autograd::add(gated_flat, conv.output);
}

void Qwen4Ple::collect(const std::string& prefix,
                       std::vector<NamedParameter>* out) {
  NamedParameter embedding;
  embedding.name = prefix + ".ple_embedding.ngram_embedding.weight";
  embedding.value = &ngram_embedding_;
  out->push_back(embedding);
  key_proj_.collect(prefix + ".key_proj", out);
  value_proj_.collect(prefix + ".value_proj", out);
  NamedParameter norm_key;
  norm_key.name = prefix + ".norm_key.weight";
  norm_key.value = &norm_key_;
  out->push_back(norm_key);
  NamedParameter norm_query;
  norm_query.name = prefix + ".norm_query.weight";
  norm_query.value = &norm_query_;
  out->push_back(norm_query);
  NamedParameter norm_conv;
  norm_conv.name = prefix + ".norm_conv.weight";
  norm_conv.value = &norm_conv_;
  out->push_back(norm_conv);
  NamedParameter conv;
  conv.name = prefix + ".conv1d.weight";
  conv.value = &conv_weight_;
  out->push_back(conv);
}

void Qwen4Ple::freeze() {
  ngram_embedding_ = Var::constant(ngram_embedding_.value());
  key_proj_.freeze();
  value_proj_.freeze();
  norm_key_ = Var::constant(norm_key_.value());
  norm_query_ = Var::constant(norm_query_.value());
  norm_conv_ = Var::constant(norm_conv_.value());
  conv_weight_ = Var::constant(conv_weight_.value());
}

Attention::Attention(const ModelConfig& config, Rng* rng)
    : Attention(config, 0, rng) {}

Attention::Attention(const ModelConfig& config, int64_t layer, Rng* rng)
    : config_(config),
      layer_(layer),
      has_kv_(config.layer_has_kv(layer)) {
  const int64_t d_model = config.d_model;
  const int64_t head_dim = config.layer_head_dim_at(layer);
  const int64_t query_out = config.n_heads * head_dim *
                            (config.attn_output_gate ? 2 : 1);
  query_ = Linear(d_model, query_out, config.init_std, rng,
                  config.attention_bias);
  if (has_kv_ && !config.uses_mla()) {
    key_ = Linear(d_model, config.n_kv_heads * head_dim, config.init_std, rng,
                  config.attention_bias);
    value_ = Linear(d_model, config.n_kv_heads * head_dim, config.init_std, rng,
                    config.attention_bias);
  }
  output_ = Linear(config.n_heads * head_dim, d_model,
                   residual_init_std(config), rng);
  if (config.uses_mla()) {
    // DeepSeek MLA: сжатие KV в латент, восстановление K/V и отдельные
    // RoPE-проекции для Q (по головам) и K (общая на токен).
    mla_kv_down_ = Linear(d_model, config.mla_kv_rank, config.init_std, rng,
                          false);
    mla_k_up_ = Linear(config.mla_kv_rank, config.n_heads * head_dim,
                       config.init_std, rng, false);
    mla_v_up_ = Linear(config.mla_kv_rank, config.n_heads * head_dim,
                       config.init_std, rng, false);
    mla_q_rope_ = Linear(d_model, config.n_heads * config.mla_rope_dim,
                         config.init_std, rng, false);
    mla_k_rope_ = Linear(d_model, config.mla_rope_dim, config.init_std, rng,
                         false);
    mla_kv_norm_ = Var::leaf(
        Tensor::full(Shape({config.mla_kv_rank}), 1.0f), true, "mla_kv_norm");
  }

  if (config.qk_norm) {
    // Масштабы начинаются с единицы: на старте нормировка только делит на
    // длину и ничего больше не меняет. У Gemma 3 нормировка та же (1 + w), и
    // вес стартует с нуля; у Gemma 4 — обычный RMSNorm с единичным весом.
    const float initial_weight =
        config.norm == NormKind::kGemmaRmsNorm ? 0.0f : 1.0f;
    query_norm_ = Var::leaf(
        Tensor::full(Shape({head_dim}), initial_weight), true, "query_norm");
    if (has_kv_) {
      key_norm_ = Var::leaf(
          Tensor::full(Shape({head_dim}), initial_weight), true, "key_norm");
    }
  }
  if (config.v_norm) {
    // RMSNorm без веса на значениях Gemma 4: множитель единичный и не
    // обучается, но идёт через тот же autograd::rms_norm, чтобы градиент
    // проходил через нормировку.
    value_norm_ = Var::constant(Tensor::full(Shape({head_dim}), 1.0f));
  }
  if (config_.uses_rope_scaling()) {
    rope_divisors_ = config_.rope_scaling_divisors();
  }
  const int64_t partial_dim = config_.partial_rope_dim_at(layer);
  if (partial_dim > 0) {
    const int64_t pairs = head_dim / 2;
    const int64_t rotated_pairs = partial_dim / 2;
    partial_rope_factors_.assign(static_cast<std::size_t>(pairs), 1.0e30f);
    for (int64_t pair = 0; pair < rotated_pairs; ++pair) {
      // rope.cpp считает частоту как theta^(-2p/head_dim) / factor, где theta —
      // основание именно этого слоя (rope_theta_at), а не общее.
      // Чтобы получить theta^(-2p/partial_dim), нужен
      // factor = theta^(2p * (1/partial_dim - 1/head_dim)).
      const double exponent =
          2.0 * static_cast<double>(pair) *
          (1.0 / static_cast<double>(partial_dim) -
           1.0 / static_cast<double>(head_dim));
      partial_rope_factors_[static_cast<std::size_t>(pair)] =
          static_cast<float>(std::pow(static_cast<double>(config_.rope_theta_at(layer)),
                                      exponent));
    }
  }
  if (config_.value_residual && layer > 0) {
    // Старт 0.5 и 0.5: слой в начале обучения видит среднее своих значений и
    // значений первого слоя (так в ResFormer); дальше смесь учится.
    value_mix_ = Var::leaf(Tensor::full(Shape({2}), 0.5f), true, "value_mix");
  }
  if (!has_kv_ && config_.shared_kv_rank > 0) {
    const int64_t rank = config_.shared_kv_rank;
    shared_key_a_ = Var::leaf(
        normal_tensor(Shape({head_dim, rank}), 0.02f, rng), true,
        "shared_key_a");
    shared_key_b_ =
        Var::leaf(Tensor::zeros(Shape({rank, head_dim})), true, "shared_key_b");
    shared_value_a_ = Var::leaf(
        normal_tensor(Shape({head_dim, rank}), 0.02f, rng), true,
        "shared_value_a");
    shared_value_b_ = Var::leaf(Tensor::zeros(Shape({rank, head_dim})), true,
                                "shared_value_b");
  }
}

Var Attention::split_heads(const Var& input, int64_t batch, int64_t seq,
                           int64_t heads, int64_t head_dim) const {
  // (b, t, heads * hd) -> (b, heads, t, hd).
  //
  // Головы — это просто разбиение выходной размерности одной проекции, а не
  // отдельные матрицы. Перестановка нужна, чтобы позиция оказалась
  // предпоследней осью: этого требуют и RoPE, и умножение запросов на ключи.
  const Var reshaped =
      autograd::reshape(input, Shape({batch, seq, heads, head_dim}));
  return autograd::permute(reshaped, {0, 2, 1, 3});
}

Var repeat_kv(const Var& input, int64_t batch, int64_t kv_heads,
              int64_t repeats, int64_t seq, int64_t head_dim) {
  if (repeats == 1) {
    return input;  // обычное многоголовое внимание, размножать нечего
  }
  // Голова ключей повторяется подряд: голова запроса h пользуется головой
  // ключей h / repeats. Альтернативная раскладка (циклическая, h % kv_heads)
  // при обучении с нуля равноценна, но с чужими весами несовместима.
  const Var wide =
      autograd::reshape(input, Shape({batch, kv_heads, 1, seq, head_dim}));
  const Var repeated =
      autograd::expand(wide, Shape({batch, kv_heads, repeats, seq, head_dim}));
  return autograd::reshape(repeated,
                           Shape({batch, kv_heads * repeats, seq, head_dim}));
}

Var Attention::forward(const Var& input, int64_t position_offset,
                       KvCache* cache, int64_t layer,
                       ForwardStats* stats,
                       std::vector<SharedKvState>* kv_states) const {
  LLM_CHECK_MSG(
      input.shape().rank() == 3,
      "внимание ждёт (батч, позиция, канал), получено " << input.shape());
  if (config_.uses_mla()) {
    return forward_mla(input, position_offset, cache, layer, stats, kv_states);
  }
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.n_heads;
  const int64_t head_dim = config_.layer_head_dim_at(layer_);

  Var queries;
  Var output_gate;
  if (config_.attn_output_gate) {
    // Qwen3.5: q_proj выдаёт на голову [query (head_dim), gate (head_dim)].
    const Var raw = query_.forward(input);
    const Var viewed = autograd::reshape(
        raw, Shape({batch, seq, heads, 2 * head_dim}));
    queries = autograd::permute(autograd::slice(viewed, 3, 0, head_dim),
                               {0, 2, 1, 3});
    const Var gate = autograd::slice(viewed, 3, head_dim, head_dim);
    output_gate =
        autograd::reshape(gate, Shape({batch, seq, heads * head_dim}));
  } else {
    queries = split_heads(query_.forward(input), batch, seq, heads, head_dim);
  }
  const auto apply_qk_norm = [&](const Var& tensor, const Var& weight) {
    if (config_.norm == NormKind::kGemmaRmsNorm) {
      return autograd::rms_norm(tensor, autograd::add_scalar(weight, 1.0f),
                                config_.norm_eps);
    }
    return autograd::rms_norm(tensor, weight, config_.norm_eps);
  };
  if (config_.qk_norm) {
    queries = apply_qk_norm(queries, query_norm_);
  }

  // Поворот применяется к запросам и ключам, но не к значениям: позиция должна
  // влиять на то, куда смотреть, а не на то, что оттуда взять.
  //
  // Частота RoPE берётся по слою (таблица Tessera, затем локальная частота
  // скользящих слоёв, затем общая rope_theta). У глобальных слоёв Gemma 4
  // дополнительно применяются множители rope_freqs.
  const float rope_theta = config_.rope_theta_at(layer_);
  const std::vector<float>* rope_factors = nullptr;
  if (config_.layer_uses_rope_freqs(layer_)) {
    rope_factors = &config_.rope_freqs;
  } else if (!rope_divisors_.empty() && !config_.layer_has_local_rope(layer_)) {
    // Масштабирование частот (linear, YaRN, llama3) у Gemma 3 касается только
    // глобальных слоёв: у слоёв с локальным основанием RoPE обычный (в
    // transformers rope_parameters задаются по виду слоя).
    rope_factors = &rope_divisors_;
  } else if (!partial_rope_factors_.empty()) {
    rope_factors = &partial_rope_factors_;
  }
  if (config_.position == PositionKind::kRope) {
    queries = autograd::rope(queries, position_offset, rope_theta, rope_factors);
  }

  // Ключей и значений может быть больше, чем запросов: при генерации запрос
  // один, а ключи накоплены за весь предыдущий текст.
  int64_t key_length = seq;
  // Абсолютная позиция первого ключа в key_length-виде. Для глобального кэша
  // всегда 0; у локальных слоёв с кольцевым буфером растёт по мере вытеснения
  // старых позиций, поэтому маске нужна поправка position_offset - key_base.
  int64_t key_base = 0;
  Var keys;
  Var values;
  if (has_kv_) {
    keys = split_heads(key_.forward(input), batch, seq, config_.n_kv_heads,
                       head_dim);
    values = split_heads(value_.forward(input), batch, seq, config_.n_kv_heads,
                         head_dim);
    if (config_.qk_norm) {
      keys = apply_qk_norm(keys, key_norm_);
    }
    if (config_.v_norm) {
      // Gemma 4 нормирует V по размерности головы без обучаемого веса.
      values = autograd::rms_norm(values, value_norm_, config_.norm_eps);
    }
    if (config_.value_residual) {
      LLM_CHECK_MSG(kv_states != nullptr && !kv_states->empty(),
                    "value_residual: нужен массив состояний слоёв, чтобы "
                    "передавать значения первого слоя");
      if (layer_ == 0) {
        (*kv_states)[0].first_values = values;
        (*kv_states)[0].has_first_values = true;
      } else {
        const Var& first = (*kv_states)[0].first_values;
        LLM_CHECK_MSG((*kv_states)[0].has_first_values &&
                          first.shape() == values.shape(),
                      "value_residual: значения первого слоя недоступны или "
                      "другой формы (слой " << layer_ << ")");
        const Var own =
            autograd::mul(values, autograd::slice(value_mix_, 0, 0, 1));
        const Var inherited =
            autograd::mul(first, autograd::slice(value_mix_, 0, 1, 1));
        values = autograd::add(own, inherited);
      }
    }
    if (config_.position == PositionKind::kRope) {
      keys = autograd::rope(keys, position_offset, rope_theta, rope_factors);
    }
    if (cache != nullptr) {
      LLM_CHECK_MSG(!autograd::grad_enabled(),
                    "KV-кэш несовместим с построением ленты: градиент через "
                    "сохранённые ключи не идёт");
      Tensor cached_keys;
      Tensor cached_values;
      cache->append(layer, keys.value(), values.value(), &cached_keys,
                    &cached_values);
      keys = Var::constant(cached_keys);
      values = Var::constant(cached_values);
      key_length = cached_keys.shape().dim(2);
      key_base = cache->key_offset(layer);
    } else if (kv_states != nullptr) {
      LLM_CHECK_MSG(layer >= 0 &&
                        static_cast<std::size_t>(layer) < kv_states->size(),
                    "слой " << layer << " вне массива shared-KV состояний");
      SharedKvState& state = (*kv_states)[static_cast<std::size_t>(layer)];
      state.ready = true;
      state.keys = keys;
      state.values = values;
    }
  } else {
    // Shared-KV слой Gemma 4: своими K/V не пользуется, читает источник.
    const int64_t source = config_.layer_kv_source(layer_);
    if (cache != nullptr) {
      LLM_CHECK_MSG(!autograd::grad_enabled(),
                    "KV-кэш несовместим с построением ленты: градиент через "
                    "сохранённые ключи не идёт");
      Tensor cached_keys;
      Tensor cached_values;
      cache->read(source, seq, &cached_keys, &cached_values);
      keys = Var::constant(cached_keys);
      values = Var::constant(cached_values);
      key_length = cached_keys.shape().dim(2);
      key_base = cache->key_offset(source);
    } else {
      LLM_CHECK_MSG(kv_states != nullptr && source >= 0 &&
                        static_cast<std::size_t>(source) < kv_states->size() &&
                        (*kv_states)[static_cast<std::size_t>(source)].ready,
                    "shared-KV слою " << layer << " нужны ключи слоя "
                                      << source);
      keys = (*kv_states)[static_cast<std::size_t>(source)].keys;
      values = (*kv_states)[static_cast<std::size_t>(source)].values;
      key_length = keys.shape().dim(2);
    }
  }

  // Tessera: у shared-KV слоёв заимствованные K/V можно скорректировать
  // маленькой low-rank поправкой, чтобы поздние слои не теряли специализацию.
  float shared_kv_delta_ratio = 0.0f;
  if (!has_kv_ && config_.shared_kv_rank > 0) {
    const int64_t rank = config_.shared_kv_rank;
    const int64_t rows = batch * config_.n_kv_heads * key_length;
    double base_squares = 0.0;
    double delta_squares = 0.0;
    const auto apply_adapter = [&](const Var& tensor, const Var& a,
                                   const Var& b) -> Var {
      const Var flat = autograd::reshape(tensor, Shape({rows, head_dim}));
      const Var delta = autograd::matmul(autograd::matmul(flat, a), b);
      if (stats != nullptr) {
        base_squares += tensor_sum_squares(flat.value());
        delta_squares += tensor_sum_squares(delta.value());
      }
      const Var corrected = autograd::add(
          flat, autograd::mul_scalar(
                    delta, 1.0f / static_cast<float>(rank)));
      return autograd::reshape(
          corrected,
          Shape({batch, config_.n_kv_heads, key_length, head_dim}));
    };
    keys = apply_adapter(keys, shared_key_a_, shared_key_b_);
    values = apply_adapter(values, shared_value_a_, shared_value_b_);
    if (stats != nullptr && base_squares > 0.0) {
      const double scale = 1.0 / static_cast<double>(rank);
      shared_kv_delta_ratio = static_cast<float>(
          std::sqrt(delta_squares * scale * scale / base_squares));
    }
  }

  keys = repeat_kv(keys, batch, config_.n_kv_heads, config_.heads_per_kv(),
                   key_length, head_dim);
  values = repeat_kv(values, batch, config_.n_kv_heads, config_.heads_per_kv(),
                     key_length, head_dim);

  // Умножение матриц работает по последним двум осям, поэтому батч и головы
  // сворачиваются в одну ось: голова — такой же независимый пример, как
  // элемент батча.
  queries = autograd::reshape(queries, Shape({batch * heads, seq, head_dim}));
  keys = autograd::reshape(keys, Shape({batch * heads, key_length, head_dim}));
  values =
      autograd::reshape(values, Shape({batch * heads, key_length, head_dim}));

  // Деление на корень из размерности головы удерживает дисперсию оценок
  // около единицы. Без него при большой размерности softmax насыщается,
  // превращаясь в почти детерминированный выбор, и градиент исчезает.
  // У Gemma 2/3 масштаб задаётся отдельно (query_pre_attn_scalar).
  float scale = config_.attn_scale_scalar > 0.0f
                    ? 1.0f / std::sqrt(config_.attn_scale_scalar)
                    : 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (config_.rope_attention_factor != 1.0f) {
    // YaRN масштабирует cos/sin, то есть и Q, и K; вклад в логиты — квадрат.
    scale *= config_.rope_attention_factor * config_.rope_attention_factor;
  }

  // Скользящее окно — только у локальных слоёв Gemma 2/3/Tessera long.
  const int64_t window =
      config_.layer_is_sliding(layer) ? config_.sliding_window : 0;
  const int64_t attention_offset = position_offset - key_base;
  LLM_CHECK_MSG(attention_offset >= 0,
                "отрицательный сдвиг маски: position_offset=" << position_offset
                                                              << ", key_base="
                                                              << key_base);

  // Масштаб, мягкое ограничение, маска и softmax — одной операцией. Порознь
  // это шесть проходов по тензору оценок, слитно четыре и только по видимой
  // половине строки. При выключенных окне и softcap результат совпадает с
  // раздельной цепочкой побитово, и это проверяется тестом.
  //
  // Пробовали заменить эту цепочку fused-ядром banded-attention (QK^T ->
  // softmax -> AV только по видимому отрезку ключей): на seq=64 оно
  // оказалось медленнее (wide_hd64 58.7 с против 55.1 с на 200 шагов,
  // hybrid 18.3 с против 15.4 с), потому что оптимизированные GEMM и
  // fast_exp быстрее скалярного fused-цикла. Оставлено быстрым путём;
  // подробности и замеры — в results/tessera_progress/README.md.
  const Var weights = autograd::masked_softmax(
      autograd::matmul(queries, autograd::transpose(keys, -2, -1)), scale,
      attention_offset, window, config_.attn_logit_softcapping);
  if (stats != nullptr) {
    const ops::AttentionDiagnostics diag = ops::attention_diagnostics(
        weights.value(), attention_offset, window, heads);
    stats->attention_entropy.push_back(diag.entropy_mean);
    stats->attention_entropy_head_min.push_back(diag.entropy_min);
    stats->attention_entropy_head_max.push_back(diag.entropy_max);
    stats->attention_entropy_head_median.push_back(diag.entropy_median);
    stats->attention_dead_head_fraction.push_back(diag.dead_head_fraction);
    stats->attention_distance.push_back(diag.distance_mean);
    stats->attention_sink_mass.push_back(diag.sink_mass);
    stats->attention_prev_token_mass.push_back(diag.prev_token_mass);
    stats->shared_kv_delta_ratio.push_back(shared_kv_delta_ratio);
  }
  Var result = autograd::matmul(weights, values);

  result = autograd::reshape(result, Shape({batch, heads, seq, head_dim}));
  result = autograd::permute(result, {0, 2, 1, 3});
  result = autograd::reshape(result, Shape({batch, seq, heads * head_dim}));
  if (config_.attn_output_gate) {
    result = autograd::mul(result, autograd::sigmoid(output_gate));
  }
  return output_.forward(result);
}

Var Attention::forward_mla(const Var& input, int64_t position_offset,
                           KvCache* cache, int64_t layer,
                           ForwardStats* stats,
                           std::vector<SharedKvState>* kv_states) const {
  (void)kv_states;
  LLM_CHECK_MSG(
      input.shape().rank() == 3,
      "MLA ждёт (батч, позиция, канал), получено " << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t heads = config_.n_heads;
  const int64_t head_dim = config_.layer_head_dim_at(layer_);
  const int64_t rope_dim = config_.mla_rope_dim;

  // Q: содержательная (nope) часть по головам + decoupled RoPE-часть.
  Var q_nope = split_heads(query_.forward(input), batch, seq, heads, head_dim);
  Var q_rope = split_heads(
      mla_q_rope_.forward(input), batch, seq, heads, rope_dim);
  const float rope_theta = config_.rope_theta_at(layer_);
  if (config_.position == PositionKind::kRope) {
    q_rope = autograd::rope(q_rope, position_offset, rope_theta, nullptr);
  }

  // KV-латент: down-projection + RMSNorm; из него же восстанавливаются K/V.
  const Var latent_raw = mla_kv_down_.forward(input);
  const Var latent =
      autograd::rms_norm(latent_raw, mla_kv_norm_, config_.norm_eps);

  // Общий для голов decoupled RoPE-ключ: (batch, seq, rope_dim).
  Var k_rope_raw = mla_k_rope_.forward(input);
  if (config_.position == PositionKind::kRope) {
    k_rope_raw = autograd::rope(k_rope_raw, position_offset, rope_theta,
                                nullptr);
  }

  int64_t key_length = seq;
  int64_t key_base = 0;
  Var latent_use = latent;
  Var k_rope_use = k_rope_raw;
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "MLA KV-кэш несовместим с построением ленты");
    Tensor cached_latent;
    Tensor cached_rope;
    cache->append_mla(layer, latent.value().contiguous(),
                      k_rope_raw.value().contiguous(), &cached_latent,
                      &cached_rope);
    latent_use = Var::constant(cached_latent);
    k_rope_use = Var::constant(cached_rope);
    key_length = cached_latent.shape().dim(1);
    key_base = cache->key_offset(layer);
  }

  // K/V восстанавливаются из латента по всем головам.
  Var k_nope = split_heads(mla_k_up_.forward(latent_use), batch, key_length,
                           heads, head_dim);
  Var values = split_heads(mla_v_up_.forward(latent_use), batch, key_length,
                           heads, head_dim);

  // k_rope общий на токен; размножаем по головам запросов.
  Var k_rope = autograd::reshape(k_rope_use,
                                 Shape({batch, 1, key_length, rope_dim}));
  k_rope = autograd::expand(k_rope,
                            Shape({batch, heads, key_length, rope_dim}));

  q_nope = autograd::reshape(q_nope, Shape({batch * heads, seq, head_dim}));
  q_rope = autograd::reshape(q_rope, Shape({batch * heads, seq, rope_dim}));
  k_nope =
      autograd::reshape(k_nope, Shape({batch * heads, key_length, head_dim}));
  values = autograd::reshape(values,
                             Shape({batch * heads, key_length, head_dim}));
  k_rope = autograd::reshape(
      k_rope, Shape({batch * heads, key_length, rope_dim}));

  const Var scores = autograd::add(
      autograd::matmul(q_nope, autograd::transpose(k_nope, -2, -1)),
      autograd::matmul(q_rope, autograd::transpose(k_rope, -2, -1)));
  float scale = config_.attn_scale_scalar > 0.0f
                    ? 1.0f / std::sqrt(config_.attn_scale_scalar)
                    : 1.0f / std::sqrt(static_cast<float>(head_dim + rope_dim));
  if (config_.rope_attention_factor != 1.0f) {
    scale *= config_.rope_attention_factor * config_.rope_attention_factor;
  }
  const int64_t window =
      config_.layer_is_sliding(layer_) ? config_.sliding_window : 0;
  const int64_t attention_offset = position_offset - key_base;
  LLM_CHECK_MSG(attention_offset >= 0,
                "MLA: отрицательный сдвиг маски: position_offset="
                    << position_offset << ", key_base=" << key_base);
  const Var weights = autograd::masked_softmax(
      scores, scale, attention_offset, window, config_.attn_logit_softcapping);
  if (stats != nullptr) {
    const ops::AttentionDiagnostics diag = ops::attention_diagnostics(
        weights.value(), attention_offset, window, heads);
    stats->attention_entropy.push_back(diag.entropy_mean);
    stats->attention_entropy_head_min.push_back(diag.entropy_min);
    stats->attention_entropy_head_max.push_back(diag.entropy_max);
    stats->attention_entropy_head_median.push_back(diag.entropy_median);
    stats->attention_dead_head_fraction.push_back(diag.dead_head_fraction);
    stats->attention_distance.push_back(diag.distance_mean);
    stats->attention_sink_mass.push_back(diag.sink_mass);
    stats->attention_prev_token_mass.push_back(diag.prev_token_mass);
    stats->shared_kv_delta_ratio.push_back(0.0f);
  }
  Var result = autograd::matmul(weights, values);
  result = autograd::reshape(result, Shape({batch, heads, seq, head_dim}));
  result = autograd::permute(result, {0, 2, 1, 3});
  result = autograd::reshape(result, Shape({batch, seq, heads * head_dim}));
  return output_.forward(result);
}

void Attention::enable_lora(const LoraConfig& config, Rng* rng) {
  if (config.attention_query) {
    query_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_key && has_kv_ && !config_.uses_mla()) {
    key_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_value && has_kv_ && !config_.uses_mla()) {
    value_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_output) {
    output_.enable_lora(config.rank, config.alpha, rng);
  }
}

void Attention::merge_lora() {
  query_.merge_lora();
  if (has_kv_ && !config_.uses_mla()) {
    key_.merge_lora();
    value_.merge_lora();
  }
  output_.merge_lora();
}

void Attention::freeze() {
  if (config_.value_residual && layer_ > 0) {
    value_mix_ = Var::constant(value_mix_.value());
  }
  if (config_.qk_norm) {
    query_norm_ = Var::constant(query_norm_.value());
    if (has_kv_) {
      key_norm_ = Var::constant(key_norm_.value());
    }
  }
  query_.freeze();
  if (has_kv_ && !config_.uses_mla()) {
    key_.freeze();
    value_.freeze();
  }
  if (config_.uses_mla()) {
    mla_kv_down_.freeze();
    mla_k_up_.freeze();
    mla_v_up_.freeze();
    mla_q_rope_.freeze();
    mla_k_rope_.freeze();
    mla_kv_norm_ = Var::constant(mla_kv_norm_.value());
  }
  if (!has_kv_ && config_.shared_kv_rank > 0) {
    shared_key_a_ = Var::constant(shared_key_a_.value());
    shared_key_b_ = Var::constant(shared_key_b_.value());
    shared_value_a_ = Var::constant(shared_value_a_.value());
    shared_value_b_ = Var::constant(shared_value_b_.value());
  }
  output_.freeze();
}

void Attention::collect(const std::string& prefix,
                        std::vector<NamedParameter>* out) {
  if (config_.qk_norm) {
    NamedParameter query_norm;
    query_norm.name = prefix + ".query_norm";
    query_norm.value = &query_norm_;
    out->push_back(query_norm);
    if (has_kv_) {
      NamedParameter key_norm;
      key_norm.name = prefix + ".key_norm";
      key_norm.value = &key_norm_;
      out->push_back(key_norm);
    }
  }
  if (config_.value_residual && layer_ > 0) {
    NamedParameter mix;
    mix.name = prefix + ".value_mix";
    mix.value = &value_mix_;
    out->push_back(mix);
  }
  query_.collect(prefix + ".query", out);
  if (has_kv_ && !config_.uses_mla()) {
    key_.collect(prefix + ".key", out);
    value_.collect(prefix + ".value", out);
  }
  if (config_.uses_mla()) {
    mla_kv_down_.collect(prefix + ".mla_kv_down", out);
    NamedParameter latent_norm;
    latent_norm.name = prefix + ".mla_kv_norm";
    latent_norm.value = &mla_kv_norm_;
    out->push_back(latent_norm);
    mla_k_up_.collect(prefix + ".mla_k_up", out);
    mla_v_up_.collect(prefix + ".mla_v_up", out);
    mla_q_rope_.collect(prefix + ".mla_q_rope", out);
    mla_k_rope_.collect(prefix + ".mla_k_rope", out);
  }
  if (!has_kv_ && config_.shared_kv_rank > 0) {
    NamedParameter key_a;
    key_a.name = prefix + ".shared_key_a";
    key_a.value = &shared_key_a_;
    out->push_back(key_a);
    NamedParameter key_b;
    key_b.name = prefix + ".shared_key_b";
    key_b.value = &shared_key_b_;
    out->push_back(key_b);
    NamedParameter value_a;
    value_a.name = prefix + ".shared_value_a";
    value_a.value = &shared_value_a_;
    out->push_back(value_a);
    NamedParameter value_b;
    value_b.name = prefix + ".shared_value_b";
    value_b.value = &shared_value_b_;
    out->push_back(value_b);
  }
  output_.collect(prefix + ".output", out);
}

LinearAttention::LinearAttention(const ModelConfig& config, int64_t layer,
                                 Rng* rng)
    : config_(config), layer_(layer) {
  const int64_t d_model = config.d_model;
  const int64_t conv_dim = config.linear_conv_dim();
  const int64_t value_dim = config.linear_value_dim();
  const int64_t n_v = config.linear_num_value_heads;
  const int64_t vd = config.linear_value_head_dim;
  qkv_ = Linear(d_model, conv_dim, config.init_std, rng, false);
  z_ = Linear(d_model, value_dim, config.init_std, rng, false);
  alpha_ = Linear(d_model, n_v, config.init_std, rng, false);
  beta_ = Linear(d_model, n_v, config.init_std, rng, false);
  out_ = Linear(value_dim, d_model, residual_init_std(config), rng, false);
  conv_weight_ = Var::leaf(
      normal_tensor(Shape({conv_dim, config.linear_conv_kernel}),
                    config.init_std, rng),
      true, "conv1d.weight");
  dt_bias_ = Var::leaf(Tensor::full(Shape({n_v}), 1.0f), true, "dt_bias");
  Tensor a_values = Tensor::uninitialized(Shape({n_v}));
  for (int64_t i = 0; i < n_v; ++i) {
    a_values(i) = std::log(rng->uniform(0.01f, 16.0f));
  }
  a_log_ = Var::leaf(a_values, true, "a_log");
  norm_weight_ =
      Var::leaf(Tensor::full(Shape({vd}), 1.0f), true, "norm.weight");
}

Var LinearAttention::forward(const Var& input, KvCache* cache,
                             int64_t /*layer*/, ForwardStats* stats) const {
  LLM_CHECK_MSG(input.shape().rank() == 3,
                "linear attention ждёт (батч, позиция, канал), получено "
                    << input.shape());
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "состояние GDN-кэша несовместимо с построением ленты: "
                  "градиент через сохранённое состояние не идёт");
  }
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t d_model = config_.d_model;
  (void)d_model;
  const int64_t conv_kernel = config_.linear_conv_kernel;
  const int64_t hist = conv_kernel - 1;
  const int64_t conv_dim = config_.linear_conv_dim();
  const int64_t key_dim = config_.linear_key_dim();
  const int64_t value_dim = config_.linear_value_dim();
  const int64_t n_k = config_.linear_num_key_heads;
  const int64_t n_v = config_.linear_num_value_heads;
  const int64_t kd = config_.linear_key_head_dim;
  const int64_t vd = config_.linear_value_head_dim;

  const Var raw_qkv = qkv_.forward(input);
  const Var z = z_.forward(input);
  const Var alpha_pre = alpha_.forward(input);
  const Var beta_pre = beta_.forward(input);

  // Causal depthwise conv1d (kernel=4) + SiLU одним fused-узлом: раньше на
  // каждый токен строились slice/mul/add/silu/cat, теперь весь блок — один
  // узел ленты. initial_state — история из KvCache (при генерации) или нули.
  Tensor initial_conv;
  if (hist > 0) {
    initial_conv = cache != nullptr
                       ? cache->linear_conv_state(layer_)
                       : Tensor::zeros(Shape({batch, hist, conv_dim}));
  }
  const autograd::CausalConv1dSiluResult conv =
      autograd::causal_conv1d_silu(raw_qkv, conv_weight_, initial_conv);
  const Var& conv_out = conv.output;

  const Var q_pre = autograd::slice(conv_out, 2, 0, key_dim);
  const Var k_pre = autograd::slice(conv_out, 2, key_dim, key_dim);
  const Var v_pre = autograd::slice(conv_out, 2, 2 * key_dim, value_dim);

  const Var q_heads_raw = autograd::permute(
      autograd::reshape(q_pre, Shape({batch, seq, n_k, kd})), {0, 2, 1, 3});
  const Var k_heads_raw = autograd::permute(
      autograd::reshape(k_pre, Shape({batch, seq, n_k, kd})), {0, 2, 1, 3});
  const Var v_heads = autograd::permute(
      autograd::reshape(v_pre, Shape({batch, seq, n_v, vd})), {0, 2, 1, 3});

  const auto l2norm = [this](const Var& x) {
    const Var sq = autograd::mul(x, x);
    const Var sum = autograd::sum(sq, {-1}, true);
    return autograd::div(
        x, autograd::sqrt(autograd::add_scalar(sum, config_.norm_eps)));
  };
  const Var q_heads_l2 = l2norm(q_heads_raw);
  const Var k_heads_l2 = l2norm(k_heads_raw);
  const int64_t group = n_v / n_k;
  const auto expand_heads = [&](const Var& x) {
    if (group == 1) {
      return x;
    }
    const Var wide = autograd::reshape(
        x, Shape({batch, n_k, 1, seq, kd}));
    const Var repeated = autograd::expand(
        wide, Shape({batch, n_k, group, seq, kd}));
    return autograd::reshape(repeated, Shape({batch, n_v, seq, kd}));
  };
  const Var q_heads = expand_heads(q_heads_l2);
  const Var k_heads = expand_heads(k_heads_l2);

  const Var beta = autograd::permute(autograd::sigmoid(beta_pre), {0, 2, 1});
  const Var alpha = autograd::softplus(autograd::add(alpha_pre, dt_bias_));
  const Var g = autograd::permute(
      autograd::mul(alpha, autograd::neg(autograd::exp(a_log_))), {0, 2, 1});

  const Shape state_shape({batch, n_v, kd, vd});
  const Var initial_state =
      cache != nullptr
          ? Var::constant(cache->linear_recurrent_state(layer_))
          : Var::constant(Tensor::zeros(state_shape));
  const float gdn_scale = 1.0f / std::sqrt(static_cast<float>(kd));
  // Один fused-узел на всю последовательность: рекуррентный проход внутри
  // ops/gdn.cpp без тысяч мелких операций autograd на каждый токен.
  const autograd::GatedDeltaNetResult gdn = autograd::gated_delta_net(
      q_heads, k_heads, v_heads, beta, g, initial_state, gdn_scale);
  const Var& gdn_out = gdn.output;

  if (stats != nullptr) {
    stats->linear_state_rms.push_back(
        ops::root_mean_square(gdn.final_state));
    stats->linear_alpha_mean.push_back(ops::mean_value(alpha.value()));
    stats->linear_beta_mean.push_back(ops::mean_value(beta.value()));
    stats->linear_decay_mean.push_back(mean_exp_value(g.value()));
    stats->linear_output_gate_fraction.push_back(
        ops::positive_fraction(z.value()));
  }

  if (cache != nullptr) {
    cache->write_linear_state(layer_, conv.final_state, gdn.final_state);
  }

  const Var out_heads =
      autograd::reshape(gdn_out, Shape({batch, seq, n_v, vd}));
  const Var z_heads = autograd::reshape(z, Shape({batch, seq, n_v, vd}));
  const Var normed =
      autograd::rms_norm(out_heads, norm_weight_, config_.norm_eps);
  const Var gate_act =
      config_.linear_output_gate == OutputGateAct::kSigmoid
          ? autograd::sigmoid(z_heads)
          : autograd::silu(z_heads);
  const Var gated = autograd::mul(normed, gate_act);
  const Var flat = autograd::reshape(gated, Shape({batch, seq, value_dim}));
  return out_.forward(flat);
}

void LinearAttention::collect(const std::string& prefix,
                              std::vector<NamedParameter>* out) {
  qkv_.collect(prefix + ".qkv", out);
  z_.collect(prefix + ".z", out);
  alpha_.collect(prefix + ".alpha", out);
  beta_.collect(prefix + ".beta", out);
  out_.collect(prefix + ".out", out);
  NamedParameter conv;
  conv.name = prefix + ".conv1d.weight";
  conv.value = &conv_weight_;
  out->push_back(conv);
  NamedParameter dt;
  dt.name = prefix + ".dt_bias";
  dt.value = &dt_bias_;
  out->push_back(dt);
  NamedParameter a;
  a.name = prefix + ".a_log";
  a.value = &a_log_;
  out->push_back(a);
  NamedParameter norm;
  norm.name = prefix + ".norm.weight";
  norm.value = &norm_weight_;
  out->push_back(norm);
}

void LinearAttention::enable_lora(const LoraConfig& config, Rng* rng) {
  if (config.attention_query) {
    qkv_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_value) {
    z_.enable_lora(config.rank, config.alpha, rng);
  }
  if (config.attention_output) {
    out_.enable_lora(config.rank, config.alpha, rng);
  }
}

void LinearAttention::merge_lora() {
  qkv_.merge_lora();
  z_.merge_lora();
  out_.merge_lora();
}

void LinearAttention::freeze() {
  qkv_.freeze();
  z_.freeze();
  alpha_.freeze();
  beta_.freeze();
  out_.freeze();
  conv_weight_ = Var::constant(conv_weight_.value());
  dt_bias_ = Var::constant(dt_bias_.value());
  a_log_ = Var::constant(a_log_.value());
  norm_weight_ = Var::constant(norm_weight_.value());
}

Mlp::Mlp(const ModelConfig& config, Rng* rng) : Mlp(config, 0, rng) {}

Mlp::Mlp(const ModelConfig& config, int64_t layer, Rng* rng)
    : kind_(config.ffn) {
  const int64_t hidden = config.layer_ffn_hidden_at(layer);
  if (config.ffn_has_gate()) {
    gate_ = Linear(config.d_model, hidden, config.init_std, rng,
                   config.mlp_bias);
  }
  up_ = Linear(config.d_model, hidden, config.init_std, rng, config.mlp_bias);
  down_ = Linear(hidden, config.d_model, residual_init_std(config), rng,
                 config.mlp_bias);
}

Var Mlp::forward(const Var& input, ForwardStats* stats) const {
  if (kind_ == FfnKind::kSwiGlu || kind_ == FfnKind::kGeGlu) {
    // Вентиль решает, какие каналы пропустить дальше, и решение зависит от
    // входа. У обычного FFN такого выбора нет: активация применяется к
    // каждому каналу одинаково. У SwiGLU активация вентиля — SiLU, у GeGLU
    // (Gemma) — GELU в tanh-приближении.
    const Var raw_gate = gate_.forward(input);
    if (stats != nullptr) {
      // Доля каналов, которые вентиль пропускает дальше. Схлопывание к нулю
      // или к единице означало бы, что вентиль перестал выбирать и FFN
      // выродился в обычный.
      stats->gate_open_fraction.push_back(
          ops::positive_fraction(raw_gate.value()));
      stats->gate_saturated_fraction.push_back(
          ops::saturated_fraction(raw_gate.value(), 4.0f));
    }
    const Var gate = kind_ == FfnKind::kSwiGlu ? autograd::silu(raw_gate)
                                               : autograd::gelu(raw_gate);
    const Var up = up_.forward(input);
    return down_.forward(autograd::mul(gate, up));
  }
  return down_.forward(autograd::gelu(up_.forward(input)));
}

void Mlp::enable_lora(const LoraConfig& config, Rng* rng) {
  if (!config.ffn) {
    return;
  }
  if (kind_ != FfnKind::kGeluMlp) {
    gate_.enable_lora(config.rank, config.alpha, rng);
  }
  up_.enable_lora(config.rank, config.alpha, rng);
  down_.enable_lora(config.rank, config.alpha, rng);
}

void Mlp::merge_lora() {
  if (kind_ != FfnKind::kGeluMlp) {
    gate_.merge_lora();
  }
  up_.merge_lora();
  down_.merge_lora();
}

void Mlp::freeze() {
  if (kind_ != FfnKind::kGeluMlp) {
    gate_.freeze();
  }
  up_.freeze();
  down_.freeze();
}

void Mlp::collect(const std::string& prefix, std::vector<NamedParameter>* out) {
  if (kind_ != FfnKind::kGeluMlp) {
    gate_.collect(prefix + ".gate", out);
  }
  up_.collect(prefix + ".up", out);
  down_.collect(prefix + ".down", out);
}

MoEFeedForward::MoEFeedForward(const ModelConfig& config, int64_t layer,
                               Rng* rng)
    : config_(config), layer_(layer) {
  LLM_CHECK_MSG(config_.uses_moe(), "MoEFeedForward без n_routed_experts");
  router_ = Linear(config_.d_model, config_.n_routed_experts, config_.init_std,
                   rng, false);
  ModelConfig expert_config = config_;
  expert_config.ffn = FfnKind::kSwiGlu;
  expert_config.ffn_hidden = config_.moe_ffn_hidden;
  expert_config.layer_ffn_hidden.clear();
  expert_config.mlp_bias = false;
  experts_.reserve(static_cast<std::size_t>(config_.n_routed_experts));
  for (int64_t e = 0; e < config_.n_routed_experts; ++e) {
    experts_.push_back(Mlp(expert_config, rng));
  }
  if (config_.n_shared_experts > 0 || config_.shared_expert_hidden > 0) {
    ModelConfig shared_config = expert_config;
    shared_config.ffn_hidden =
        config_.shared_expert_hidden > 0
            ? config_.shared_expert_hidden
            : config_.moe_ffn_hidden * config_.n_shared_experts;
    shared_ = Mlp(shared_config, rng);
    has_shared_ = true;
    if (config_.moe_shared_sigmoid_gate) {
      shared_gate_ =
          Linear(config_.d_model, 1, config_.init_std, rng, false);
    }
  }
  if (config_.moe_balance_bias_gamma > 0.0f) {
    balance_bias_ = Var::leaf(
        Tensor::zeros(Shape({config_.n_routed_experts})), false,
        "moe_balance_bias");
  }
}

Var MoEFeedForward::forward(const Var& input, ForwardStats* stats,
                            std::vector<Var>* aux_losses,
                            std::vector<MoEAuxLayerStats>* aux_stats) const {
  LLM_CHECK_MSG(input.shape().rank() == 3,
                "MoE ждёт (batch, seq, d_model), получено " << input.shape());
  const int64_t batch = input.shape().dim(0);
  const int64_t seq = input.shape().dim(1);
  const int64_t d_model = config_.d_model;
  const int64_t tokens = batch * seq;
  const int64_t n_experts = config_.n_routed_experts;
  const int64_t top_k = config_.top_k_experts;
  const Var logits = router_.forward(input);
  const Var scores = config_.moe_sigmoid_score ? autograd::sigmoid(logits)
                                               : autograd::softmax(logits);
  const Tensor scores_dense = scores.value().contiguous();
  const bool use_balance_bias = config_.moe_balance_bias_gamma > 0.0f;
  Tensor bias_dense;
  const float* bias_data = nullptr;
  if (use_balance_bias) {
    LLM_CHECK_EQ(balance_bias_.value().numel(), n_experts);
    bias_dense = balance_bias_.value().contiguous();
    bias_data = bias_dense.data();
  }
  std::vector<float> mask_values(
      static_cast<std::size_t>(tokens * n_experts), 0.0f);
  std::vector<double> counts(static_cast<std::size_t>(n_experts), 0.0);
  std::vector<int64_t> chosen(static_cast<std::size_t>(n_experts), 0);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t e = 0; e < n_experts; ++e) {
      chosen[static_cast<std::size_t>(e)] = e;
    }
    const int64_t base = t * n_experts;
    const auto selection_value = [&](int64_t expert) -> float {
      // Aux-loss-free bias влияет только на выбор top-k, но не на гейт.
      return scores_dense.data()[base + expert] +
             (bias_data != nullptr ? bias_data[expert] : 0.0f);
    };
    for (int64_t k = 0; k < top_k; ++k) {
      int64_t best = k;
      for (int64_t j = k + 1; j < n_experts; ++j) {
        const int64_t ea = chosen[static_cast<std::size_t>(j)];
        const int64_t eb = chosen[static_cast<std::size_t>(best)];
        if (selection_value(ea) > selection_value(eb)) {
          best = j;
        }
      }
      const int64_t tmp = chosen[static_cast<std::size_t>(k)];
      chosen[static_cast<std::size_t>(k)] =
          chosen[static_cast<std::size_t>(best)];
      chosen[static_cast<std::size_t>(best)] = tmp;
      const int64_t e = chosen[static_cast<std::size_t>(k)];
      mask_values[static_cast<std::size_t>(t * n_experts + e)] = 1.0f;
      counts[static_cast<std::size_t>(e)] += 1.0;
    }
  }
  if (use_balance_bias) {
    pending_counts_ = counts;
    pending_tokens_ = tokens;
  }
  const Var mask = Var::constant(Tensor::from_values(
      Shape({batch, seq, n_experts}), mask_values));
  const Var masked = autograd::mul(scores, mask);
  // Softmax-роутер без norm_topk_prob (DeepSeek-V2, Qwen2/3-MoE в HF): веса
  // выбранных экспертов остаются сырыми вероятностями softmax, без деления на
  // их сумму. Sigmoid-скоринг (V3) без нормировки не имеет смысла — сумма
  // сырых sigmoid не ограничена — поэтому там делим всегда.
  const bool raw_softmax_gates =
      !config_.moe_norm_topk_prob && !config_.moe_sigmoid_score;
  Var gates = masked;
  if (!raw_softmax_gates) {
    const Var denom =
        config_.moe_norm_topk_prob
            ? autograd::sum(masked, {2}, true)
            : autograd::add_scalar(autograd::sum(masked, {2}, true), 1e-6f);
    gates = autograd::div(
        masked, autograd::expand(denom, Shape({batch, seq, n_experts})));
  }
  if (config_.moe_routed_scale != 1.0f) {
    gates = autograd::mul_scalar(gates, config_.moe_routed_scale);
  }
  Var output;
  bool first = true;
  for (int64_t e = 0; e < n_experts; ++e) {
    const Var gate_e = autograd::expand(
        autograd::slice(gates, 2, e, 1), Shape({batch, seq, d_model}));
    const Var expert_out =
        experts_[static_cast<std::size_t>(e)].forward(input, nullptr);
    const Var weighted = autograd::mul(expert_out, gate_e);
    if (first) {
      output = weighted;
      first = false;
    } else {
      output = autograd::add(output, weighted);
    }
  }
  if (has_shared_) {
    Var shared_out = shared_.forward(input, nullptr);
    if (config_.moe_shared_sigmoid_gate) {
      shared_out = autograd::mul(
          shared_out, autograd::sigmoid(shared_gate_.forward(input)));
    }
    output = autograd::add(output, shared_out);
  }
  if (stats != nullptr) {
    stats->gate_open_fraction.push_back(ops::positive_fraction(gates.value()));
    stats->gate_saturated_fraction.push_back(0.0f);
  }
  if (aux_losses != nullptr && config_.moe_aux_loss_coef > 0.0f) {
    const Var mean_probs = autograd::mean(scores, {0, 1}, false);
    if (config_.moe_aux_loss_global && aux_stats != nullptr) {
      // Qwen4/HF: копим hits и mean_probs по слоям, одна нормировка на
      // суммарные строки всех MoE-слоёв (считается в Model::forward).
      MoEAuxLayerStats layer_stats;
      layer_stats.n_experts = n_experts;
      layer_stats.tokens = tokens;
      layer_stats.hits = counts;
      layer_stats.mean_probs = mean_probs;
      aux_stats->push_back(layer_stats);
    } else {
      Tensor f = Tensor::zeros(Shape({n_experts}));
      for (int64_t e = 0; e < n_experts; ++e) {
        f(e) = static_cast<float>(counts[static_cast<std::size_t>(e)] /
                                  static_cast<double>(tokens));
      }
      const Var weighted_probs = autograd::mul(mean_probs, Var::constant(f));
      // DeepSeek-V2: L = coef * Σ_e f_e * P_e, где f_e = E/(K*T) * hits_e;
      // у нас f = hits/T, поэтому множитель E/K. mean даёт Σ/E, ещё один E
      // возвращает сумму.
      const Var aux = autograd::mul_scalar(
          autograd::mean(weighted_probs, {0}, false),
          config_.moe_aux_loss_coef * static_cast<float>(n_experts) *
              static_cast<float>(n_experts) / static_cast<float>(top_k));
      aux_losses->push_back(aux);
    }
  }
  return output;
}

void MoEFeedForward::update_balance_bias() {
  const float gamma = config_.moe_balance_bias_gamma;
  if (gamma <= 0.0f || pending_tokens_ <= 0) {
    return;
  }
  const int64_t n_experts = config_.n_routed_experts;
  const double average =
      static_cast<double>(pending_tokens_) / static_cast<double>(n_experts);
  Tensor& bias = balance_bias_.value();
  LLM_CHECK_EQ(bias.numel(), n_experts);
  float* values = bias.data();
  for (int64_t e = 0; e < n_experts; ++e) {
    const double count = pending_counts_[static_cast<std::size_t>(e)];
    if (count > average) {
      values[e] -= gamma;
    } else if (count < average) {
      values[e] += gamma;
    }
  }
  pending_tokens_ = 0;
  pending_counts_.clear();
}

void MoEFeedForward::collect(const std::string& prefix,
                             std::vector<NamedParameter>* out) {
  router_.collect(prefix + ".router", out);
  if (config_.moe_balance_bias_gamma > 0.0f) {
    NamedParameter balance_bias;
    balance_bias.name = prefix + ".balance_bias";
    balance_bias.value = &balance_bias_;
    out->push_back(balance_bias);
  }
  for (std::size_t e = 0; e < experts_.size(); ++e) {
    experts_[e].collect(prefix + ".experts." + std::to_string(e), out);
  }
  if (has_shared_) {
    shared_.collect(prefix + ".shared", out);
    if (config_.moe_shared_sigmoid_gate) {
      shared_gate_.collect(prefix + ".shared_gate", out);
    }
  }
}

void MoEFeedForward::enable_lora(const LoraConfig& config, Rng* rng) {
  if (!config.ffn) {
    return;
  }
  for (std::size_t e = 0; e < experts_.size(); ++e) {
    experts_[e].enable_lora(config, rng);
  }
  if (has_shared_) {
    shared_.enable_lora(config, rng);
  }
}

void MoEFeedForward::merge_lora() {
  for (std::size_t e = 0; e < experts_.size(); ++e) {
    experts_[e].merge_lora();
  }
  if (has_shared_) {
    shared_.merge_lora();
  }
}

void MoEFeedForward::freeze() {
  router_.freeze();
  for (std::size_t e = 0; e < experts_.size(); ++e) {
    experts_[e].freeze();
  }
  if (has_shared_) {
    shared_.freeze();
    if (config_.moe_shared_sigmoid_gate) {
      shared_gate_.freeze();
    }
  }
  if (config_.moe_balance_bias_gamma > 0.0f) {
    balance_bias_ = Var::constant(balance_bias_.value());
  }
}

Block::Block(const ModelConfig& config, Rng* rng)
    : Block(config, 0, rng) {}

Block::Block(const ModelConfig& config, int64_t layer, Rng* rng)
    : config_(config),
      layer_(layer) {
  if (config.uses_hc()) {
    // Qwen4 Gated Residual: pre-нормы подслоёв живут внутри HC-модулей.
    attn_hyper_connection_ = GatedResidual(config, true, rng);
    mlp_hyper_connection_ = GatedResidual(config, true, rng);
  } else {
    attention_norm_ = Norm(config, rng);
    mlp_norm_ = Norm(config, rng);
  }
  if (config.uses_moe()) {
    moe_ = MoEFeedForward(config, layer, rng);
  } else {
    mlp_ = Mlp(config, layer, rng);
  }
  if (config.layer_is_linear_attention(layer)) {
    linear_attention_ = LinearAttention(config, layer, rng);
  } else {
    attention_ = Attention(config, layer, rng);
  }
  if (config.uses_qwen4_ple()) {
    const int64_t ple_index = config.qwen4_ple_layer_index(layer);
    if (ple_index >= 0) {
      qwen4_ple_ = Qwen4Ple(config, layer, ple_index, rng);
    }
  }
  if (config.sandwich_norm) {
    post_attention_norm_ = Norm(config, rng);
    post_mlp_norm_ = Norm(config, rng);
  }
  if (config.ple_dim > 0) {
    ple_inp_gate_ =
        Linear(config.d_model, config.ple_dim, config.init_std, rng);
    ple_proj_ = Linear(config.ple_dim, config.d_model,
                       residual_init_std(config), rng);
    ple_post_norm_ = Norm(config, rng);
  }
  if (config.layer_output_scale) {
    layer_output_scale_ = Var::leaf(
        Tensor::full(Shape({1}), 1.0f), true, "layer_output_scale");
  }
}

Var Block::forward(const Var& input, int64_t position_offset, KvCache* cache,
                   int64_t layer, ForwardStats* stats,
                   std::vector<SharedKvState>* kv_states,
                   const Var* ple_input,
                   std::vector<Var>* moe_aux_losses,
                   std::vector<MoEAuxLayerStats>* moe_aux_stats,
                   const std::vector<int32_t>* token_ids) const {
  Var output;
  const bool is_linear_attention = config_.layer_is_linear_attention(layer);
  if (stats != nullptr) {
    // Массивы диагностики обязаны иметь по одной записи на слой. У слоёв
    // внимания нет GDN-статистики, у linear-слоёв — статистики внимания,
    // поэтому на неподходящих местах ставится NaN (для счётчиков адаптера —
    // ноль), чтобы номер элемента совпадал с номером слоя.
    if (is_linear_attention) {
      const float nan = quiet_nan();
      stats->attention_entropy.push_back(nan);
      stats->attention_entropy_head_min.push_back(nan);
      stats->attention_entropy_head_max.push_back(nan);
      stats->attention_entropy_head_median.push_back(nan);
      stats->attention_dead_head_fraction.push_back(nan);
      stats->attention_distance.push_back(nan);
      stats->attention_sink_mass.push_back(nan);
      stats->attention_prev_token_mass.push_back(nan);
      stats->shared_kv_delta_ratio.push_back(0.0f);
    } else {
      const float nan = quiet_nan();
      stats->linear_state_rms.push_back(nan);
      stats->linear_alpha_mean.push_back(nan);
      stats->linear_beta_mean.push_back(nan);
      stats->linear_decay_mean.push_back(nan);
      stats->linear_output_gate_fraction.push_back(nan);
    }
  }
  const auto run_attention = [&](const Var& value) -> Var {
    if (is_linear_attention) {
      return linear_attention_.forward(value, cache, layer, stats);
    }
    return attention_.forward(value, position_offset, cache, layer, stats,
                              kv_states);
  };
  const auto run_mlp = [&](const Var& value) -> Var {
    if (config_.uses_moe()) {
      return moe_.forward(value, stats, moe_aux_losses, moe_aux_stats);
    }
    return mlp_.forward(value, stats);
  };
  if (config_.uses_hc()) {
    // Qwen4 Gated Residual (HC): trunk (B,S,hc*d); каждый подслой читает
    // mixed_input из потоков, а его выход инжектируется во все потоки с
    // весами injection_weights (modeling L1572-1591).
    const auto inject = [&](const Var& residual, const Var& update,
                            const Var& weights) -> Var {
      const int64_t batch = residual.shape().dim(0);
      const int64_t seq = residual.shape().dim(1);
      const Var update4 = autograd::reshape(
          update, Shape({batch, seq, 1, config_.d_model}));
      const Var weights4 = autograd::reshape(
          weights, Shape({batch, seq, config_.hc_count, 1}));
      const Var product = autograd::mul(update4, weights4);
      const Var injection = autograd::reshape(
          product,
          Shape({batch, seq, config_.hc_count * config_.d_model}));
      return autograd::add(residual, injection);
    };
    // Qwen4 PLE: hidden_states += ple(hidden_states, ids) до attention-HC
    // (HF Qwen4MoeTextDecoderLayer.forward L1567-1572).
    Var trunk = input;
    if (config_.uses_qwen4_ple() &&
        config_.qwen4_ple_layer_index(layer) >= 0) {
      LLM_CHECK_MSG(token_ids != nullptr,
                    "Qwen4 PLE: не переданы token_ids");
      const int64_t batch = trunk.shape().dim(0);
      const int64_t seq = trunk.shape().dim(1);
      trunk = autograd::add(
          trunk, qwen4_ple_.forward(trunk, *token_ids, batch, seq, cache));
    }
    Var residual_attn;
    Var injection_attn;
    const Var mixed_attn = attn_hyper_connection_.forward_combine(
        trunk, &residual_attn, &injection_attn);
    const Var attended = run_attention(mixed_attn);
    const Var after_attention =
        inject(residual_attn, attended, injection_attn);
    Var residual_mlp;
    Var injection_mlp;
    const Var mixed_mlp = mlp_hyper_connection_.forward_combine(
        after_attention, &residual_mlp, &injection_mlp);
    const Var transformed = run_mlp(mixed_mlp);
    output = inject(residual_mlp, transformed, injection_mlp);
  } else if (config_.sandwich_norm) {
    // Gemma 2/3/4: вход внимания нормируется, затем нормируется его выход —
    // до прибавления к остатку; то же для FFN. Нормировка стоит на обоих
    // концах подслоя, а не только на входе.
    const Var attended = run_attention(attention_norm_.forward(input));
    const Var after_attention =
        autograd::add(input,
                      dropout(post_attention_norm_.forward(attended),
                              config_.dropout));
    const Var transformed = run_mlp(mlp_norm_.forward(after_attention));
    output = autograd::add(after_attention,
                           dropout(post_mlp_norm_.forward(transformed),
                                   config_.dropout));
  } else if (config_.post_norm) {
    // Нормируется уже сумма остатка и подслоя, то есть нормировка стоит на
    // пути остатка.
    const Var attended =
        dropout(run_attention(input), config_.dropout);
    const Var after_attention =
        attention_norm_.forward(autograd::add(input, attended));
    const Var transformed = dropout(run_mlp(after_attention), config_.dropout);
    output = mlp_norm_.forward(autograd::add(after_attention, transformed));
  } else {
    // Пре-нормировка: путь остатка от выхода к входу — чистое сложение.
    // Дропаут стоит на выходе подслоя, до сложения с остатком. Это
    // общепринятое место: путь остатка остаётся чистым, а зануляется только
    // поправка, которую подслой к нему добавляет.
    const Var attended =
        dropout(run_attention(attention_norm_.forward(input)),
                config_.dropout);
    const Var after_attention = autograd::add(input, attended);
    const Var transformed =
        dropout(run_mlp(mlp_norm_.forward(after_attention)), config_.dropout);
    output = autograd::add(after_attention, transformed);
  }

  if (config_.ple_dim > 0) {
    // Gemma 4: после FFN и остатка вентиль inp_gate смотрит на текущее
    // скрытое состояние, умножается на per-layer embedding этого слоя и
    // проецируется обратно в d_model; результат нормируется и прибавляется.
    LLM_CHECK_MSG(ple_input != nullptr,
                  "для PLE слоя " << layer << " не передан per-layer вход");
    const Var pe_in = output;
    const Var ple_gate = autograd::gelu(ple_inp_gate_.forward(output));
    const Var ple = autograd::mul(ple_gate, *ple_input);
    const Var ple_projected = ple_proj_.forward(ple);
    output = autograd::add(pe_in, ple_post_norm_.forward(ple_projected));
  }
  if (config_.layer_output_scale) {
    output = autograd::mul(output, layer_output_scale_);
  }

  if (stats != nullptr) {
    // Масштаб остаточного потока на выходе слоя. Рост в разы по глубине
    // означает, что поправка на инициализацию выходных проекций не
    // справляется.
    stats->residual_rms.push_back(ops::root_mean_square(output.value()));
    // Максимум модуля и эксцесс — выбросы и тяжёлые хвосты в остаточном
    // потоке; полезны для контроля устойчивости и квантизации.
    stats->residual_max_abs.push_back(ops::max_absolute(output.value()));
    stats->residual_kurtosis.push_back(ops::kurtosis(output.value()));
  }
  return output;
}

void Block::enable_lora(const LoraConfig& config, Rng* rng) {
  if (config_.layer_is_linear_attention(layer_)) {
    linear_attention_.enable_lora(config, rng);
  } else {
    attention_.enable_lora(config, rng);
  }
  if (config_.uses_moe()) {
    moe_.enable_lora(config, rng);
  } else {
    mlp_.enable_lora(config, rng);
  }
}

void Block::merge_lora() {
  if (config_.layer_is_linear_attention(layer_)) {
    linear_attention_.merge_lora();
  } else {
    attention_.merge_lora();
  }
  if (config_.uses_moe()) {
    moe_.merge_lora();
  } else {
    mlp_.merge_lora();
  }
}

void Block::freeze() {
  if (config_.uses_hc()) {
    attn_hyper_connection_.freeze();
    mlp_hyper_connection_.freeze();
  } else {
    attention_norm_.freeze();
    mlp_norm_.freeze();
  }
  if (config_.sandwich_norm) {
    post_attention_norm_.freeze();
    post_mlp_norm_.freeze();
  }
  if (config_.layer_is_linear_attention(layer_)) {
    linear_attention_.freeze();
  } else {
    attention_.freeze();
  }
  if (config_.uses_moe()) {
    moe_.freeze();
  } else {
    mlp_.freeze();
  }
  if (config_.ple_dim > 0) {
    ple_inp_gate_.freeze();
    ple_proj_.freeze();
    ple_post_norm_.freeze();
  }
  if (config_.uses_qwen4_ple() &&
      config_.qwen4_ple_layer_index(layer_) >= 0) {
    qwen4_ple_.freeze();
  }
  if (config_.layer_output_scale) {
    layer_output_scale_ = Var::constant(layer_output_scale_.value());
  }
}

void Block::update_moe_balance_bias() {
  if (config_.uses_moe()) {
    moe_.update_balance_bias();
  }
}

void Block::collect(const std::string& prefix,
                    std::vector<NamedParameter>* out) {
  if (config_.uses_hc()) {
    attn_hyper_connection_.collect(prefix + ".attn_hyper_connection", out);
  } else {
    attention_norm_.collect(prefix + ".attention_norm", out);
  }
  if (config_.sandwich_norm) {
    post_attention_norm_.collect(prefix + ".post_attention_norm", out);
  }
  if (config_.layer_is_linear_attention(layer_)) {
    linear_attention_.collect(prefix + ".linear_attention", out);
  } else {
    attention_.collect(prefix + ".attention", out);
  }
  if (config_.uses_hc()) {
    mlp_hyper_connection_.collect(prefix + ".mlp_hyper_connection", out);
  } else {
    mlp_norm_.collect(prefix + ".mlp_norm", out);
  }
  if (config_.sandwich_norm) {
    post_mlp_norm_.collect(prefix + ".post_mlp_norm", out);
  }
  if (config_.uses_moe()) {
    moe_.collect(prefix + ".moe", out);
  } else {
    mlp_.collect(prefix + ".mlp", out);
  }
  if (config_.ple_dim > 0) {
    ple_inp_gate_.collect(prefix + ".ple_inp_gate", out);
    ple_proj_.collect(prefix + ".ple_proj", out);
    ple_post_norm_.collect(prefix + ".ple_post_norm", out);
  }
  if (config_.uses_qwen4_ple() &&
      config_.qwen4_ple_layer_index(layer_) >= 0) {
    qwen4_ple_.collect(prefix + ".ple", out);
  }
  if (config_.layer_output_scale) {
    NamedParameter scale;
    scale.name = prefix + ".layer_output_scale.weight";
    scale.value = &layer_output_scale_;
    out->push_back(scale);
  }
}

Model::Model(const ModelConfig& config, uint64_t seed) : config_(config) {
  config_.validate();
  Rng rng(seed);

  if (config.embedding_rank > 0) {
    // Факторизованные tied-эмбеддинги: E_low(vocab×rank) и проекция
    // V(d×rank). Масштаб V = 1/sqrt(rank), чтобы E_low @ V^T имела
    // дисперсию обычной таблицы (init_std^2).
    token_embedding_ = Var::leaf(
        normal_tensor(Shape({config.vocab_size, config.embedding_rank}),
                      config.init_std, &rng),
        true, "token_embedding");
    const float proj_std =
        1.0f / std::sqrt(static_cast<float>(config.embedding_rank));
    embedding_proj_ = Var::leaf(
        normal_tensor(Shape({config.d_model, config.embedding_rank}),
                      proj_std, &rng),
        true, "token_embedding_proj");
  } else {
    token_embedding_ =
        Var::leaf(normal_tensor(Shape({config.vocab_size, config.d_model}),
                                config.init_std, &rng),
                  true, "token_embedding");
  }

  if (config.position == PositionKind::kLearned) {
    position_embedding_ =
        Var::leaf(normal_tensor(Shape({config.max_seq_len, config.d_model}),
                                config.init_std, &rng),
                  true, "position_embedding");
  }

  if (config.ple_dim > 0) {
    // Gemma 4: таблица per-layer embeddings на все слои сразу
    // (vocab, n_layers * ple_dim), проекция скрытого состояния в неё и общая
    // нормировка проекции (вес обычного RMSNorm, старт с единицы).
    const int64_t ple_width = config.n_layers * config.ple_dim;
    per_layer_embedding_ = Var::leaf(
        normal_tensor(Shape({config.vocab_size, ple_width}), config.init_std,
                      &rng),
        true, "per_layer_embedding");
    per_layer_model_proj_ =
        Linear(config.d_model, ple_width, config.init_std, &rng);
    per_layer_proj_norm_ = Var::leaf(
        Tensor::full(Shape({config.ple_dim}), 1.0f), true,
        "per_layer_proj_norm");
  }

  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    blocks_.push_back(Block(config, layer, &rng));
  }

  if (config.uses_hc()) {
    // Финальный hyper_connection_mixer (use_combine=false) заменяет
    // финальную RMSNorm (в HF Qwen4MoeTextModel финальной norm нет).
    hyper_connection_mixer_ = GatedResidual(config, false, &rng);
  } else {
    final_norm_ = Norm(config, &rng);
  }

  if (config.cross_memory_rank > 0) {
    cross_memory_write_ =
        Linear(config.d_model, config.cross_memory_rank, config.init_std,
               &rng, false);
    cross_memory_query_ =
        Linear(config.d_model, config.cross_memory_rank, config.init_std,
               &rng, false);
    cross_memory_out_ =
        Linear(config.cross_memory_rank, config.d_model,
               residual_init_std(config), &rng, false);
    cross_memory_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "cross_memory_gate");
  }

  if (config.event_memory_rank > 0) {
    event_memory_key_ =
        Linear(config.d_model, config.event_memory_rank, config.init_std,
               &rng, false);
    event_memory_value_ =
        Linear(config.d_model, config.event_memory_rank, config.init_std,
               &rng, false);
    event_memory_query_ =
        Linear(config.d_model, config.event_memory_rank, config.init_std,
               &rng, false);
    event_memory_out_ =
        Linear(config.event_memory_rank, config.d_model,
               residual_init_std(config), &rng, false);
    event_memory_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "event_memory_read_gate");
  }
  if (config.segment_rank > 0) {
    segment_fine_gate_ =
        Linear(config.d_model, 1, config.init_std, &rng, true);
    segment_coarse_gate_ =
        Linear(config.d_model, 1, config.init_std, &rng, true);
    segment_down_ =
        Linear(config.d_model, config.segment_rank, config.init_std, &rng,
               false);
    segment_up_ =
        Linear(config.segment_rank, config.d_model, residual_init_std(config),
               &rng, false);
    segment_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "segment_read_gate");
  }
  if (config.phasor_rank > 0) {
    phasor_q_ = Linear(config.d_model, 2 * config.phasor_rank,
                       config.init_std, &rng, false);
    phasor_k_ = Linear(config.d_model, 2 * config.phasor_rank,
                       config.init_std, &rng, false);
    phasor_v_ = Linear(config.d_model, 2 * config.phasor_rank,
                       config.init_std, &rng, false);
    phasor_out_ = Linear(2 * config.phasor_rank, config.d_model,
                         residual_init_std(config), &rng, false);
    phasor_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "phasor_read_gate");
  }
  if (config.hyper_rank > 0) {
    hyper_net_ = Linear(config.d_model, 2 * config.hyper_rank,
                        config.init_std, &rng, false);
    hyper_key_ = Linear(config.d_model, config.hyper_rank,
                        config.init_std, &rng, false);
    hyper_up_ = Linear(config.hyper_rank, config.d_model,
                       residual_init_std(config), &rng, false);
    hyper_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "hyper_read_gate");
  }
  if (config.branch_count > 0) {
    branch_proj_ = Linear(config.d_model,
                          config.branch_count * config.branch_rank,
                          config.init_std, &rng, false);
    branch_mix_ = Linear(config.branch_rank, config.branch_rank,
                         config.init_std, &rng, false);
    branch_arbiter_ =
        Linear(config.branch_rank, 1, config.init_std, &rng, true);
    branch_up_ = Linear(config.branch_rank, config.d_model,
                        residual_init_std(config), &rng, false);
    branch_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "branch_read_gate");
  }
  if (config.register_count > 0) {
    register_in_ = Linear(config.d_model, config.register_rank,
                          config.init_std, &rng, false);
    register_gate_ = Linear(config.d_model, config.register_count,
                            config.init_std, &rng, false);
    register_out_ = Linear(config.register_rank, config.d_model,
                           residual_init_std(config), &rng, false);
    register_read_gate_ =
        Var::leaf(Tensor::zeros(Shape({1})), true, "register_read_gate");
  }

  if (config.mtp_depth > 0) {
    mtp_h_norm_ = Var::leaf(
        Tensor::full(Shape({config.d_model}), 1.0f), true, "mtp_h_norm");
    mtp_e_norm_ = Var::leaf(
        Tensor::full(Shape({config.d_model}), 1.0f), true, "mtp_e_norm");
    mtp_proj_ = Linear(2 * config.d_model, config.d_model, config.init_std,
                       &rng, false);
  }

  if (!config.tie_embeddings) {
    lm_head_ = Linear(config.d_model, config.vocab_size, config.init_std, &rng);
  }
}

std::vector<float> Model::token_embedding_values() const {
  const Tensor dense = token_embedding_.value().contiguous();
  const float* data = dense.data();
  return std::vector<float>(data, data + dense.numel());
}

void Model::set_token_embedding_values(const std::vector<float>& values) {
  Tensor& table = token_embedding_.value();
  LLM_CHECK_MSG(table.defined(), "token_embedding не инициализирован");
  LLM_CHECK_MSG(static_cast<int64_t>(values.size()) == table.numel(),
                "размер таблицы token_embedding не совпадает: " << values.size()
                                                                 << " != "
                                                                 << table.numel());
  float* data = table.data();
  for (std::size_t i = 0; i < values.size(); ++i) {
    data[i] = values[i];
  }
}

std::vector<float> Model::lm_head_values() const {
  LLM_CHECK_MSG(!config_.tie_embeddings,
                "lm_head отсутствует при tie_embeddings=true");
  const std::vector<float> weight = lm_head_.weight_values();
  const int64_t vocab = config_.vocab_size;
  const int64_t d_model = config_.d_model;
  LLM_CHECK_EQ(static_cast<int64_t>(weight.size()), vocab * d_model);
  // Вес Linear(d_model, vocab) хранится как (d_model x vocab): столбец v —
  // это табличный вектор токена v. Возвращаем таблицу (vocab x d_model).
  std::vector<float> table(static_cast<std::size_t>(vocab * d_model));
  for (int64_t v = 0; v < vocab; ++v) {
    for (int64_t i = 0; i < d_model; ++i) {
      table[static_cast<std::size_t>(v * d_model + i)] =
          weight[static_cast<std::size_t>(i * vocab + v)];
    }
  }
  return table;
}

void Model::set_lm_head_values(const std::vector<float>& values) {
  LLM_CHECK_MSG(!config_.tie_embeddings,
                "lm_head отсутствует при tie_embeddings=true");
  const int64_t vocab = config_.vocab_size;
  const int64_t d_model = config_.d_model;
  LLM_CHECK_MSG(static_cast<int64_t>(values.size()) == vocab * d_model,
                "размер таблицы lm_head не совпадает: " << values.size()
                                                         << " != "
                                                         << vocab * d_model);
  std::vector<float> weight(static_cast<std::size_t>(vocab * d_model));
  for (int64_t v = 0; v < vocab; ++v) {
    for (int64_t i = 0; i < d_model; ++i) {
      weight[static_cast<std::size_t>(i * vocab + v)] =
          values[static_cast<std::size_t>(v * d_model + i)];
    }
  }
  lm_head_.set_weight_values(weight);
}

Var Model::token_embeddings(const std::vector<int32_t>& ids) const {
  const Var table = autograd::embedding(token_embedding_, ids);
  if (config_.embedding_rank > 0) {
    return autograd::matmul(table,
                            autograd::transpose(embedding_proj_, 0, 1));
  }
  return table;
}

Var Model::tied_output_logits(const Var& hidden) const {
  if (config_.embedding_rank > 0) {
    const Var low = autograd::matmul(hidden, embedding_proj_);
    return autograd::matmul(low, autograd::transpose(token_embedding_, 0, 1));
  }
  return autograd::matmul(hidden, autograd::transpose(token_embedding_, 0, 1));
}

Var Model::event_memory_forward(const Var& hidden, int64_t position_offset,
                                KvCache* cache) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t rank = config_.event_memory_rank;
  const int64_t d_model = config_.d_model;
  const Var keys = event_memory_key_.forward(hidden);
  const Var values = event_memory_value_.forward(hidden);
  const Var queries = event_memory_query_.forward(hidden);
  const float log_eps = std::log(1e-6f);

  // Гейт записи: surprise = RMS скрытого состояния (detach от графа).
  // Фиксированные scale=1, threshold=1 — упрощение прототипа.
  const Tensor hidden_dense = hidden.value().contiguous();
  Tensor gate_logs = Tensor::uninitialized(Shape({batch, seq}));
  float* gate_data = gate_logs.data();
  const float* hidden_data = hidden_dense.data();
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < seq; ++t) {
      const float* row = hidden_data + (b * seq + t) * d_model;
      double sum_sq = 0.0;
      for (int64_t i = 0; i < d_model; ++i) {
        sum_sq += static_cast<double>(row[i]) * row[i];
      }
      const float rms = static_cast<float>(
          std::sqrt(sum_sq / static_cast<double>(d_model)));
      const float gate = 1.0f / (1.0f + std::exp(-(rms - 1.0f)));
      gate_data[b * seq + t] = std::log(gate + 1e-6f);
    }
  }

  Var memory_out;
  const bool cache_step = (cache != nullptr && seq == 1);
  if (cache_step) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "event-memory KV-кэш несовместим с построением ленты");
    Tensor past_keys;
    Tensor past_values;
    Tensor past_gates;
    cache->event_memory_prefix(&past_keys, &past_values, &past_gates);
    const int64_t past = past_keys.shape().dim(1);
    const int64_t key_len = past + 1;
    Tensor shifted_keys = Tensor::zeros(Shape({batch, key_len, rank}));
    Tensor shifted_values = Tensor::zeros(Shape({batch, key_len, rank}));
    if (past > 0) {
      Tensor ks = shifted_keys.slice(1, 1, past);
      Tensor vs = shifted_values.slice(1, 1, past);
      ops::copy_into(past_keys.contiguous(), &ks);
      ops::copy_into(past_values.contiguous(), &vs);
    }
    Tensor bias = Tensor::uninitialized(Shape({batch, 1, key_len}));
    float* bp = bias.data();
    const Tensor past_gates_dense = past_gates.contiguous();
    for (int64_t b = 0; b < batch; ++b) {
      bp[b * key_len] = log_eps;
      for (int64_t j = 0; j < past; ++j) {
        bp[b * key_len + 1 + j] = past_gates_dense.data()[b * past + j];
      }
    }
    const Var keys_var = Var::constant(shifted_keys);
    const Var values_var = Var::constant(shifted_values);
    const Var scores = autograd::matmul(
        queries, autograd::transpose(keys_var, 1, 2));
    const Var scaled =
        autograd::mul_scalar(scores, 1.0f / std::sqrt(static_cast<float>(rank)));
    const Var biased = autograd::add(scaled, Var::constant(bias));
    const Var weights =
        autograd::masked_softmax(biased, 1.0f, position_offset, 0, 0.0f);
    const Var context = autograd::matmul(weights, values_var);
    memory_out = event_memory_out_.forward(context);
    Tensor vk;
    Tensor vv;
    Tensor vg;
    cache->append_event_memory(keys.value().contiguous(),
                               values.value().contiguous(), gate_logs, &vk,
                               &vv, &vg);
  } else {
    if (cache != nullptr) {
      LLM_CHECK_MSG(!autograd::grad_enabled(),
                    "event-memory KV-кэш несовместим с построением ленты");
      LLM_CHECK_MSG(cache->length() == 0,
                    "event-memory prefill требует length()==0");
    }
    const Var zero_kv = Var::constant(Tensor::zeros(Shape({batch, 1, rank})));
    Var shifted_keys;
    Var shifted_values;
    if (seq > 1) {
      std::vector<Var> kparts;
      kparts.push_back(zero_kv);
      kparts.push_back(autograd::slice(keys, 1, 0, seq - 1));
      shifted_keys = autograd::cat(kparts, 1);
      std::vector<Var> vparts;
      vparts.push_back(zero_kv);
      vparts.push_back(autograd::slice(values, 1, 0, seq - 1));
      shifted_values = autograd::cat(vparts, 1);
    } else {
      shifted_keys = zero_kv;
      shifted_values = zero_kv;
    }
    // Полная causal-маска: bias[b,q,k] = лог-гейт источника k-1
    // (k=0 — пустышка с нулевым value); masked_softmax маскирует k > q.
    Tensor bias = Tensor::uninitialized(Shape({batch, seq, seq}));
    float* bp = bias.data();
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t q = 0; q < seq; ++q) {
        for (int64_t k = 0; k < seq; ++k) {
          bp[(b * seq + q) * seq + k] =
              (k == 0) ? log_eps : gate_data[b * seq + (k - 1)];
        }
      }
    }
    const Var scores = autograd::matmul(
        queries, autograd::transpose(shifted_keys, 1, 2));
    const Var scaled =
        autograd::mul_scalar(scores, 1.0f / std::sqrt(static_cast<float>(rank)));
    const Var biased = autograd::add(scaled, Var::constant(bias));
    const Var weights =
        autograd::masked_softmax(biased, 1.0f, position_offset, 0, 0.0f);
    const Var context = autograd::matmul(weights, shifted_values);
    memory_out = event_memory_out_.forward(context);
    if (cache != nullptr) {
      Tensor vk;
      Tensor vv;
      Tensor vg;
      cache->append_event_memory(keys.value().contiguous(),
                                 values.value().contiguous(), gate_logs, &vk,
                                 &vv, &vg);
    }
  }
  const Var read_gate = autograd::sigmoid(event_memory_read_gate_);
  return autograd::add(hidden, autograd::mul(memory_out, read_gate));
}

Var Model::segment_forward(const Var& hidden, KvCache* cache) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t d_model = config_.d_model;
  const Var fine_gate =
      autograd::sigmoid(segment_fine_gate_.forward(hidden));
  const Var coarse_gate =
      autograd::sigmoid(segment_coarse_gate_.forward(hidden));
  Var fine_state =
      Var::constant(Tensor::zeros(Shape({batch, 1, d_model})));
  Var coarse_state =
      Var::constant(Tensor::zeros(Shape({batch, 1, d_model})));
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "segment KV-кэш несовместим с построением ленты");
    Tensor cached_fine;
    Tensor cached_coarse;
    cache->segment_states(&cached_fine, &cached_coarse);
    fine_state = Var::constant(cached_fine);
    coarse_state = Var::constant(cached_coarse);
  }
  std::vector<Var> outputs;
  outputs.reserve(static_cast<std::size_t>(seq));
  for (int64_t t = 0; t < seq; ++t) {
    const Var h_t = autograd::slice(hidden, 1, t, 1);
    const Var b1 = autograd::expand(autograd::slice(fine_gate, 1, t, 1),
                                    Shape({batch, 1, d_model}));
    const Var b2 = autograd::expand(autograd::slice(coarse_gate, 1, t, 1),
                                    Shape({batch, 1, d_model}));
    const Var keep1 = autograd::add_scalar(autograd::mul_scalar(b1, -1.0f), 1.0f);
    const Var keep2 = autograd::add_scalar(autograd::mul_scalar(b2, -1.0f), 1.0f);
    fine_state = autograd::add(autograd::mul(fine_state, keep1),
                               autograd::mul(h_t, b1));
    coarse_state = autograd::add(autograd::mul(coarse_state, keep2),
                                 autograd::mul(fine_state, b2));
    outputs.push_back(coarse_state);
  }
  const Var pooled =
      (seq == 1) ? outputs[0] : autograd::cat(outputs, 1);
  if (cache != nullptr) {
    const Tensor final_fine = fine_state.value().contiguous();
    const Tensor final_coarse = coarse_state.value().contiguous();
    cache->set_segment_states(final_fine, final_coarse);
  }
  const Var memory = segment_up_.forward(segment_down_.forward(pooled));
  const Var read_gate = autograd::sigmoid(segment_read_gate_);
  return autograd::add(hidden, autograd::mul(memory, read_gate));
}

Var Model::phasor_forward(const Var& hidden, int64_t position_offset,
                          KvCache* cache) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t rank = config_.phasor_rank;
  const Var q_all = phasor_q_.forward(hidden);
  const Var k_all = phasor_k_.forward(hidden);
  const Var v_all = phasor_v_.forward(hidden);
  const Shape viewed_shape({batch, seq, rank, 2});
  const Shape complex_shape({batch, seq, rank});
  const Var q_viewed = autograd::reshape(q_all, viewed_shape);
  const Var k_viewed = autograd::reshape(k_all, viewed_shape);
  const Var v_viewed = autograd::reshape(v_all, viewed_shape);
  const Var q_re = autograd::reshape(
      autograd::slice(q_viewed, 3, 0, 1), complex_shape);
  const Var q_im = autograd::reshape(
      autograd::slice(q_viewed, 3, 1, 1), complex_shape);
  const Var k_re = autograd::reshape(
      autograd::slice(k_viewed, 3, 0, 1), complex_shape);
  const Var k_im = autograd::reshape(
      autograd::slice(k_viewed, 3, 1, 1), complex_shape);
  const Var v_re = autograd::reshape(
      autograd::slice(v_viewed, 3, 0, 1), complex_shape);
  const Var v_im = autograd::reshape(
      autograd::slice(v_viewed, 3, 1, 1), complex_shape);

  Var k_re_use = k_re;
  Var k_im_use = k_im;
  Var v_re_use = v_re;
  Var v_im_use = v_im;
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "phasor KV-кэш несовместим с построением ленты");
    Tensor past_k_re;
    Tensor past_k_im;
    Tensor past_v_re;
    Tensor past_v_im;
    cache->phasor_prefix(&past_k_re, &past_k_im, &past_v_re, &past_v_im);
    const int64_t past = past_k_re.shape().dim(1);
    const int64_t key_len = past + seq;
    Tensor full_k_re = Tensor::zeros(Shape({batch, key_len, rank}));
    Tensor full_k_im = Tensor::zeros(Shape({batch, key_len, rank}));
    Tensor full_v_re = Tensor::zeros(Shape({batch, key_len, rank}));
    Tensor full_v_im = Tensor::zeros(Shape({batch, key_len, rank}));
    if (past > 0) {
      Tensor s1 = full_k_re.slice(1, 0, past);
      Tensor s2 = full_k_im.slice(1, 0, past);
      Tensor s3 = full_v_re.slice(1, 0, past);
      Tensor s4 = full_v_im.slice(1, 0, past);
      ops::copy_into(past_k_re.contiguous(), &s1);
      ops::copy_into(past_k_im.contiguous(), &s2);
      ops::copy_into(past_v_re.contiguous(), &s3);
      ops::copy_into(past_v_im.contiguous(), &s4);
    }
    const Tensor ck_re = k_re.value().contiguous();
    const Tensor ck_im = k_im.value().contiguous();
    const Tensor cv_re = v_re.value().contiguous();
    const Tensor cv_im = v_im.value().contiguous();
    Tensor c1 = full_k_re.slice(1, past, seq);
    Tensor c2 = full_k_im.slice(1, past, seq);
    Tensor c3 = full_v_re.slice(1, past, seq);
    Tensor c4 = full_v_im.slice(1, past, seq);
    ops::copy_into(ck_re, &c1);
    ops::copy_into(ck_im, &c2);
    ops::copy_into(cv_re, &c3);
    ops::copy_into(cv_im, &c4);
    k_re_use = Var::constant(full_k_re);
    k_im_use = Var::constant(full_k_im);
    v_re_use = Var::constant(full_v_re);
    v_im_use = Var::constant(full_v_im);
    Tensor vr1;
    Tensor vr2;
    Tensor vr3;
    Tensor vr4;
    cache->append_phasor(ck_re, ck_im, cv_re, cv_im, &vr1, &vr2, &vr3, &vr4);
  }

  const Var score_re = autograd::add(
      autograd::matmul(q_re, autograd::transpose(k_re_use, 1, 2)),
      autograd::matmul(q_im, autograd::transpose(k_im_use, 1, 2)));
  const Var score_im = autograd::sub(
      autograd::matmul(q_im, autograd::transpose(k_re_use, 1, 2)),
      autograd::matmul(q_re, autograd::transpose(k_im_use, 1, 2)));
  const Var sq_re = autograd::mul(score_re, score_re);
  const Var sq_im = autograd::mul(score_im, score_im);
  const Var abs_score = autograd::sqrt(
      autograd::add_scalar(autograd::add(sq_re, sq_im), 1e-6f));
  const Var weights = autograd::masked_softmax(
      abs_score, 1.0f / std::sqrt(static_cast<float>(rank)),
      position_offset, 0, 0.0f);
  const Var denom = autograd::add_scalar(abs_score, 1e-6f);
  const Var phasor_re = autograd::div(score_re, denom);
  const Var phasor_im = autograd::div(score_im, denom);
  const Var wr = autograd::mul(weights, phasor_re);
  const Var wi = autograd::mul(weights, phasor_im);
  const Var ctx_re = autograd::sub(
      autograd::matmul(wr, v_re_use), autograd::matmul(wi, v_im_use));
  const Var ctx_im = autograd::add(
      autograd::matmul(wr, v_im_use), autograd::matmul(wi, v_re_use));
  std::vector<Var> parts;
  parts.push_back(ctx_re);
  parts.push_back(ctx_im);
  const Var context = autograd::cat(parts, 2);
  const Var out = phasor_out_.forward(context);
  const Var gate = autograd::sigmoid(phasor_read_gate_);
  return autograd::add(hidden, autograd::mul(out, gate));
}

Var Model::hyper_forward(const Var& hidden, KvCache* cache) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t d_model = config_.d_model;
  const int64_t rank = config_.hyper_rank;
  Var summary = Var::constant(Tensor::zeros(Shape({batch, 1, d_model})));
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "hyper KV-кэш несовместим с построением ленты");
    Tensor cached;
    cache->hyper_summary(&cached);
    summary = Var::constant(cached);
  }
  std::vector<Var> summaries;
  summaries.reserve(static_cast<std::size_t>(seq));
  for (int64_t t = 0; t < seq; ++t) {
    const Var h_t = autograd::slice(hidden, 1, t, 1);
    summary = autograd::add(autograd::mul_scalar(summary, 0.5f),
                            autograd::mul_scalar(h_t, 0.5f));
    summaries.push_back(summary);
  }
  const Var summary_seq =
      (seq == 1) ? summaries[0] : autograd::cat(summaries, 1);
  if (cache != nullptr) {
    cache->set_hyper_summary(summary.value().contiguous());
  }
  const Var net = hyper_net_.forward(summary_seq);
  const Var viewed = autograd::reshape(net, Shape({batch, seq, rank, 2}));
  const Var u = autograd::reshape(
      autograd::slice(viewed, 3, 0, 1), Shape({batch, seq, rank}));
  const Var key = hyper_key_.forward(hidden);
  const Var dot = autograd::sum(autograd::mul(u, key), {2}, true);
  const Var delta_low = autograd::mul(
      u, autograd::expand(dot, Shape({batch, seq, rank})));
  const Var delta = hyper_up_.forward(delta_low);
  const Var gate = autograd::sigmoid(hyper_read_gate_);
  return autograd::add(hidden, autograd::mul(delta, gate));
}

Var Model::branch_forward(const Var& hidden) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t d_model = config_.d_model;
  const int64_t branches_count = config_.branch_count;
  const int64_t rank = config_.branch_rank;
  const Var projected = branch_proj_.forward(hidden);
  Var branches = autograd::reshape(
      projected, Shape({batch * seq, branches_count, rank}));
  const Var mixed = branch_mix_.forward(
      autograd::reshape(branches, Shape({batch * seq * branches_count, rank})));
  branches = autograd::reshape(
      mixed, Shape({batch * seq, branches_count, rank}));
  const Var scores =
      autograd::matmul(branches, autograd::transpose(branches, 1, 2));
  const Var scaled = autograd::mul_scalar(
      scores, 1.0f / std::sqrt(static_cast<float>(rank)));
  const Var weights = autograd::reshape(
      autograd::softmax(
          autograd::reshape(scaled,
                            Shape({batch * seq * branches_count,
                                   branches_count}))),
      Shape({batch * seq, branches_count, branches_count}));
  const Var context = autograd::matmul(weights, branches);
  const Var arbiter_logits = autograd::reshape(
      branch_arbiter_.forward(autograd::reshape(
          context, Shape({batch * seq * branches_count, rank}))),
      Shape({batch * seq, branches_count}));
  const Var arbiter_weights = autograd::reshape(
      autograd::softmax(arbiter_logits),
      Shape({batch * seq, branches_count, 1}));
  const Var weighted = autograd::mul(
      context,
      autograd::expand(arbiter_weights,
                       Shape({batch * seq, branches_count, rank})));
  const Var merged = autograd::reshape(
      autograd::sum(weighted, {1}, false), Shape({batch, seq, rank}));
  const Var delta = autograd::reshape(
      branch_up_.forward(
          autograd::reshape(merged, Shape({batch * seq, rank}))),
      Shape({batch, seq, d_model}));
  const Var gate = autograd::sigmoid(branch_read_gate_);
  return autograd::add(hidden, autograd::mul(delta, gate));
}

Var Model::register_forward(const Var& hidden, KvCache* cache) const {
  const int64_t batch = hidden.shape().dim(0);
  const int64_t seq = hidden.shape().dim(1);
  const int64_t slots_count = config_.register_count;
  const int64_t rank = config_.register_rank;
  std::vector<Var> slots;
  slots.reserve(static_cast<std::size_t>(slots_count));
  if (cache != nullptr) {
    LLM_CHECK_MSG(!autograd::grad_enabled(),
                  "register KV-кэш несовместим с построением ленты");
    Tensor cached;
    cache->register_state(&cached);
    for (int64_t k = 0; k < slots_count; ++k) {
      slots.push_back(Var::constant(cached.slice(1, k, 1)));
    }
  } else {
    for (int64_t k = 0; k < slots_count; ++k) {
      slots.push_back(
          Var::constant(Tensor::zeros(Shape({batch, 1, rank}))));
    }
  }
  std::vector<Var> outputs;
  outputs.reserve(static_cast<std::size_t>(seq));
  for (int64_t t = 0; t < seq; ++t) {
    const Var h_t = autograd::slice(hidden, 1, t, 1);
    const Var value = register_in_.forward(h_t);  // (b,1,r)
    const Var gate = autograd::softmax(register_gate_.forward(h_t)); // (b,1,R)
    Var read;
    bool first = true;
    for (int64_t k = 0; k < slots_count; ++k) {
      const Var wk = autograd::expand(autograd::slice(gate, 2, k, 1),
                                      Shape({batch, 1, rank}));
      const Var keep = autograd::add_scalar(autograd::mul_scalar(wk, -1.0f), 1.0f);
      slots[static_cast<std::size_t>(k)] = autograd::add(
          autograd::mul(slots[static_cast<std::size_t>(k)], keep),
          autograd::mul(value, wk));
      const Var contrib =
          autograd::mul(slots[static_cast<std::size_t>(k)], wk);
      if (first) {
        read = contrib;
        first = false;
      } else {
        read = autograd::add(read, contrib);
      }
    }
    outputs.push_back(register_out_.forward(read));
  }
  const Var pooled = (seq == 1) ? outputs[0] : autograd::cat(outputs, 1);
  if (cache != nullptr) {
    Tensor state = Tensor::zeros(Shape({batch, slots_count, rank}));
    for (int64_t k = 0; k < slots_count; ++k) {
      Tensor dst = state.slice(1, k, 1);
      ops::copy_into(slots[static_cast<std::size_t>(k)].value().contiguous(),
                     &dst);
    }
    cache->set_register_state(state);
  }
  const Var gate = autograd::sigmoid(register_read_gate_);
  return autograd::add(hidden, autograd::mul(pooled, gate));
}

Var Model::forward(const std::vector<int32_t>& ids, int64_t batch, int64_t seq,
                   int64_t position_offset, KvCache* cache,
                   ForwardStats* stats,
                   std::vector<Var>* moe_aux_losses) const {
  LLM_CHECK_MSG(static_cast<int64_t>(ids.size()) == batch * seq,
                "передано " << ids.size() << " токенов при батче " << batch
                            << " и длине " << seq);
  LLM_CHECK_MSG(position_offset + seq <= config_.max_seq_len,
                "позиции до " << position_offset + seq
                              << " выходят за контекст "
                              << config_.max_seq_len);

  // Эмбеддинги отдают (batch * seq, d_model) — форму с батчем восстанавливаем
  // сами, чтобы слой эмбеддингов не знал про батчи.
  Var hidden = autograd::reshape(token_embeddings(ids),
                                 Shape({batch, seq, config_.d_model}));
  if (config_.scale_embeddings) {
    // Gemma масштабирует эмбеддинги на sqrt(hidden_size) сразу после таблицы.
    hidden = autograd::mul_scalar(
        hidden, std::sqrt(static_cast<float>(config_.d_model)));
  }

  if (config_.position == PositionKind::kLearned) {
    // Обучаемая позиция прибавляется к эмбеддингу токена один раз, на входе.
    // В отличие от RoPE она одна на все слои и на весь вектор, а не действует
    // на запросы и ключи отдельно в каждом слое.
    std::vector<int32_t> positions;
    positions.reserve(static_cast<std::size_t>(seq));
    for (int64_t step = 0; step < seq; ++step) {
      positions.push_back(static_cast<int32_t>(position_offset + step));
    }
    const Var encoded =
        autograd::reshape(autograd::embedding(position_embedding_, positions),
                          Shape({1, seq, config_.d_model}));
    // Растяжение по батчу: позиция одна и та же для всех примеров.
    hidden = autograd::add(hidden, encoded);
  }

  // Gemma 4 PLE: на каждый слой заранее собирается вход
  //   norm(proj(x0), eps * d_model) * (1/sqrt(2)) + token_emb_ple * sqrt(ple_dim)/sqrt(2)
  // где x0 — масштабированный эмбеддинг токена. Нормировка проекции идёт с
  // eps * d_model: в llama.cpp масштаб 1/sqrt(d_model) вложен в eps.
  std::vector<Var> ple_inputs;
  if (config_.ple_dim > 0) {
    const int64_t n_layers = config_.n_layers;
    const int64_t ple_dim = config_.ple_dim;
    const int64_t ple_width = n_layers * ple_dim;
    const Var projected = per_layer_model_proj_.forward(hidden);
    Var token_ple = autograd::reshape(
        autograd::embedding(per_layer_embedding_, ids),
        Shape({batch, seq, ple_width}));
    const float token_scale =
        std::sqrt(static_cast<float>(ple_dim)) / std::sqrt(2.0f);
    token_ple = autograd::mul_scalar(token_ple, token_scale);
    const float input_scale = 1.0f / std::sqrt(2.0f);
    const Var proj_norm_weight =
        autograd::mul_scalar(per_layer_proj_norm_, input_scale);
    const float proj_eps =
        config_.norm_eps * static_cast<float>(config_.d_model);
    ple_inputs.reserve(static_cast<std::size_t>(n_layers));
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const Var proj_slice =
          autograd::slice(projected, 2, layer * ple_dim, ple_dim);
      const Var normed =
          autograd::rms_norm(proj_slice, proj_norm_weight, proj_eps);
      const Var token_slice =
          autograd::slice(token_ple, 2, layer * ple_dim, ple_dim);
      ple_inputs.push_back(autograd::add(normed, token_slice));
    }
  }

  // Состояния shared-KV: слой с собственным KV складывает сюда ключи и
  // значения, следующие за ним shared-слои читают их (при обучении — граф
  // целиком, при генерации — через KV-кэш).
  if (config_.uses_hc()) {
    // Qwen4: старт HC-транка — repeat эмбеддинга по hc_count потоков:
    // (B,S,d) -> (B,S,hc_count*d), поток s занимает срез [s*d,(s+1)*d).
    std::vector<Var> streams;
    streams.reserve(static_cast<std::size_t>(config_.hc_count));
    for (int64_t stream = 0; stream < config_.hc_count; ++stream) {
      streams.push_back(hidden);
    }
    hidden = autograd::cat(streams, 2);
  }
  std::vector<SharedKvState> kv_states(
      static_cast<std::size_t>(config_.n_layers));
  // Qwen4: статистика MoE-слоёв для глобальной нормировки aux-loss.
  std::vector<MoEAuxLayerStats> moe_aux_stats;
  Var cross_memory_bank;
  bool have_cross_memory_bank = false;
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    const int64_t layer_id = static_cast<int64_t>(layer);
    if (config_.cross_memory_rank > 0 && have_cross_memory_bank &&
        layer_id == config_.cross_memory_target_layer) {
      const Var queries = cross_memory_query_.forward(hidden);
      const Var bank_t = autograd::transpose(cross_memory_bank, 1, 2);
      const Var scores = autograd::matmul(queries, bank_t);
      const float scale =
          1.0f / std::sqrt(static_cast<float>(config_.cross_memory_rank));
      const Var weights =
          autograd::masked_softmax(scores, scale, position_offset, 0, 0.0f);
      const Var context = autograd::matmul(weights, cross_memory_bank);
      const Var memory = cross_memory_out_.forward(context);
      const Var gate = autograd::sigmoid(cross_memory_gate_);
      hidden = autograd::add(hidden, autograd::mul(memory, gate));
    }
    const Var* ple_input =
        config_.ple_dim > 0 ? &ple_inputs[layer] : nullptr;
    hidden = blocks_[layer].forward(hidden, position_offset, cache,
                                    layer_id, stats, &kv_states, ple_input,
                                    moe_aux_losses, &moe_aux_stats, &ids);
    if (config_.cross_memory_rank > 0 &&
        layer_id == config_.cross_memory_source_layer) {
      const Var bank = cross_memory_write_.forward(hidden);
      if (cache != nullptr) {
        LLM_CHECK_MSG(!autograd::grad_enabled(),
                      "cross-memory KV-кэш несовместим с построением ленты");
        const Tensor bank_dense = bank.value().contiguous();
        Tensor cached_bank;
        cache->append_cross_memory(bank_dense, &cached_bank);
        cross_memory_bank = Var::constant(cached_bank);
      } else {
        cross_memory_bank = bank;
      }
      have_cross_memory_bank = true;
    }
    if (config_.event_memory_rank > 0 &&
        layer_id == config_.event_memory_layer) {
      hidden = event_memory_forward(hidden, position_offset, cache);
    }
    if (config_.segment_rank > 0 && layer_id == config_.segment_layer) {
      hidden = segment_forward(hidden, cache);
    }
    if (config_.phasor_rank > 0 && layer_id == config_.phasor_layer) {
      hidden = phasor_forward(hidden, position_offset, cache);
    }
    if (config_.hyper_rank > 0 && layer_id == config_.hyper_layer) {
      hidden = hyper_forward(hidden, cache);
    }
    if (config_.branch_count > 0 && layer_id == config_.branch_layer) {
      hidden = branch_forward(hidden);
    }
    if (config_.register_count > 0 &&
        layer_id == config_.register_layer) {
      hidden = register_forward(hidden, cache);
    }
  }
  // Длина кэша сдвигается один раз, после всех слоёв: они дописывают один и
  // тот же блок позиций, и сдвиг внутри цикла сбил бы отсчёт для следующего
  // слоя.
  if (cache != nullptr) {
    cache->advance(seq);
  }
  if (config_.moe_aux_loss_global && moe_aux_losses != nullptr &&
      !moe_aux_stats.empty() && config_.moe_aux_loss_coef > 0.0f) {
    // Switch-aux-loss Qwen4/HF: одна нормировка по сумме строк всех MoE-слоёв.
    // f_e = Σ_l hits_el / total_rows, P_e = Σ_l (tokens_l / total_rows) *
    // mean_probs_el; loss = coef * E * Σ_e f_e * P_e.
    int64_t total_rows = 0;
    for (std::size_t i = 0; i < moe_aux_stats.size(); ++i) {
      total_rows += moe_aux_stats[i].tokens;
    }
    LLM_CHECK_GT(total_rows, static_cast<int64_t>(0));
    const int64_t n_experts = moe_aux_stats[0].n_experts;
    Tensor f = Tensor::zeros(Shape({n_experts}));
    for (std::size_t i = 0; i < moe_aux_stats.size(); ++i) {
      const MoEAuxLayerStats& layer_stats = moe_aux_stats[i];
      LLM_CHECK_EQ(layer_stats.n_experts, n_experts);
      for (int64_t e = 0; e < n_experts; ++e) {
        f(e) = f(e) + static_cast<float>(
                           layer_stats.hits[static_cast<std::size_t>(e)] /
                           static_cast<double>(total_rows));
      }
    }
    Var prob_sum;
    bool first = true;
    for (std::size_t i = 0; i < moe_aux_stats.size(); ++i) {
      const MoEAuxLayerStats& layer_stats = moe_aux_stats[i];
      const Var term = autograd::mul_scalar(
          layer_stats.mean_probs,
          static_cast<float>(layer_stats.tokens) /
              static_cast<float>(total_rows));
      if (first) {
        prob_sum = term;
        first = false;
      } else {
        prob_sum = autograd::add(prob_sum, term);
      }
    }
    const Var weighted = autograd::mul(prob_sum, Var::constant(f));
    // HF: aux = num_experts * sum_e f_e * P_e. mean(weighted) = sum/E,
    // поэтому множитель coef * E * E.
    const Var aux = autograd::mul_scalar(
        autograd::mean(weighted, {0}, false),
        config_.moe_aux_loss_coef * static_cast<float>(n_experts) *
            static_cast<float>(n_experts));
    moe_aux_losses->push_back(aux);
  }
  if (config_.uses_hc()) {
    hidden = hyper_connection_mixer_.forward_mixer(hidden);
  } else {
    hidden = final_norm_.forward(hidden);
  }

  Var logits;
  if (config_.tie_embeddings) {
    // Та же матрица, что и на входе, только транспонированная. Строка таблицы
    // задаёт и representation токена на входе, и направление, близость к
    // которому даёт высокий логит на выходе. При embedding_rank > 0 используется
    // факторизованная пара (token_embedding_, embedding_proj_).
    logits = tied_output_logits(hidden);
  } else {
    logits = lm_head_.forward(hidden);
  }
  if (config_.final_logit_softcapping > 0.0f) {
    // Gemma 2 ограничивает выходные логиты через tanh; это часть прямого
    // прохода модели, поэтому затрагивает и потери, и генерацию.
    logits =
        autograd::tanh_softcap(logits, config_.final_logit_softcapping);
  }
  // DeepSeek-V3 MTP: aux-голова предсказывает токен t+2 по hidden_t и
  // embedding(t+1). Считается только при обучении/потерях (когда передан
  // приёмник aux-losses), чтобы не тратить время на инференсе.
  if (config_.mtp_depth > 0 && moe_aux_losses != nullptr && seq >= 3) {
    std::vector<int32_t> next_ids(static_cast<std::size_t>(batch * seq), 0);
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t t = 0; t + 1 < seq; ++t) {
        next_ids[static_cast<std::size_t>(b * seq + t)] =
            ids[static_cast<std::size_t>(b * seq + t + 1)];
      }
    }
    const Var next_emb = autograd::reshape(
        token_embeddings(next_ids), Shape({batch, seq, config_.d_model}));
    const Var h_norm =
        autograd::rms_norm(hidden, mtp_h_norm_, config_.norm_eps);
    const Var e_norm =
        autograd::rms_norm(next_emb, mtp_e_norm_, config_.norm_eps);
    std::vector<Var> parts;
    parts.push_back(h_norm);
    parts.push_back(e_norm);
    const Var concat = autograd::cat(parts, 2);
    const Var projected = mtp_proj_.forward(concat);
    Var mtp_logits;
    if (config_.tie_embeddings) {
      mtp_logits = tied_output_logits(projected);
    } else {
      mtp_logits = lm_head_.forward(projected);
    }
    const int64_t mtp_count = seq - 2;
    const Var mtp_predictions = autograd::slice(mtp_logits, 1, 0, mtp_count);
    const Var mtp_flat = autograd::reshape(
        mtp_predictions,
        Shape({batch * mtp_count, config_.vocab_size}));
    std::vector<int32_t> mtp_targets;
    mtp_targets.reserve(static_cast<std::size_t>(batch * mtp_count));
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t t = 0; t < mtp_count; ++t) {
        mtp_targets.push_back(
            ids[static_cast<std::size_t>(b * seq + t + 2)]);
      }
    }
    const Var mtp_ce = autograd::cross_entropy(mtp_flat, mtp_targets);
    moe_aux_losses->push_back(
        autograd::mul_scalar(mtp_ce, config_.mtp_loss_weight));
  }
  return logits;
}

Var Model::forward_last(const std::vector<int32_t>& ids, int64_t batch,
                        int64_t seq, int64_t position_offset,
                        KvCache* cache) const {
  const Var logits = forward(ids, batch, seq, position_offset, cache);
  // Генерации нужна только последняя позиция. Остальные логиты посчитаны зря
  // лишь при обработке затравки; на шаге генерации позиция и так одна.
  const Var last = autograd::slice(logits, 1, seq - 1, 1);
  return autograd::reshape(last, Shape({batch, config_.vocab_size}));
}

Var Model::loss(const std::vector<int32_t>& ids, int64_t batch, int64_t seq,
                ForwardStats* stats) const {
  LLM_CHECK_MSG(seq >= 2,
                "для предсказания следующего токена нужно хотя бы два");

  std::vector<Var> moe_aux_losses;
  const Var logits = forward(ids, batch, seq, 0, nullptr, stats,
                             &moe_aux_losses);
  // Последняя позиция отбрасывается: следующего токена для неё в окне нет.
  const Var predictions = autograd::slice(logits, 1, 0, seq - 1);
  const Var flat = autograd::reshape(
      predictions, Shape({batch * (seq - 1), config_.vocab_size}));

  std::vector<int32_t> targets;
  targets.reserve(static_cast<std::size_t>(batch * (seq - 1)));
  for (int64_t item = 0; item < batch; ++item) {
    for (int64_t position = 1; position < seq; ++position) {
      targets.push_back(ids[static_cast<std::size_t>(item * seq + position)]);
    }
  }
  if (stats != nullptr) {
    const ops::PredictionStats prediction =
        ops::prediction_stats(flat.value(), targets);
    stats->top1_accuracy = prediction.top1_accuracy;
    stats->prediction_entropy = prediction.entropy;
    stats->log_z = prediction.log_z;

    // Разбивка потерь по четвертям окна. Строки идут в порядке
    // (элемент батча, позиция), поэтому позиция строки — это остаток от
    // деления на длину окна без последней позиции.
    const std::vector<float> rows = ops::per_row_loss(flat.value(), targets);
    const int64_t window = seq - 1;
    std::vector<double> sums(4, 0.0);
    std::vector<int64_t> counts(4, 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const int64_t position = static_cast<int64_t>(row) % window;
      int64_t quarter = position * 4 / window;
      quarter = quarter > 3 ? 3 : quarter;
      sums[static_cast<std::size_t>(quarter)] += rows[row];
      counts[static_cast<std::size_t>(quarter)] += 1;
    }
    stats->loss_by_quarter.clear();
    for (std::size_t i = 0; i < 4; ++i) {
      stats->loss_by_quarter.push_back(
          counts[i] == 0
              ? 0.0f
              : static_cast<float>(sums[i] / static_cast<double>(counts[i])));
    }
  }
  const Var cross_entropy = autograd::cross_entropy(flat, targets);
  if (stats != nullptr) {
    stats->cross_entropy = *cross_entropy.value().data();
  }
  Var total_loss = cross_entropy;
  for (std::size_t i = 0; i < moe_aux_losses.size(); ++i) {
    total_loss = autograd::add(total_loss, moe_aux_losses[i]);
  }
  if (config_.z_loss_coef > 0.0f) {
    // Оптимизируется сумма, а отчитываемся по чистой перекрёстной энтропии:
    // сравнивать прогоны надо по одной и той же величине.
    total_loss = autograd::add(
        total_loss,
        autograd::mul_scalar(autograd::z_loss(flat), config_.z_loss_coef));
  }
  return total_loss;
}

std::vector<NamedParameter> Model::parameters() {
  std::vector<NamedParameter> result;

  NamedParameter embedding;
  embedding.name = "token_embedding";
  embedding.value = &token_embedding_;
  result.push_back(embedding);

  if (config_.embedding_rank > 0) {
    NamedParameter embedding_proj;
    embedding_proj.name = "token_embedding_proj";
    embedding_proj.value = &embedding_proj_;
    result.push_back(embedding_proj);
  }

  if (config_.cross_memory_rank > 0) {
    cross_memory_write_.collect("cross_memory_write", &result);
    cross_memory_query_.collect("cross_memory_query", &result);
    cross_memory_out_.collect("cross_memory_out", &result);
    NamedParameter gate;
    gate.name = "cross_memory_gate";
    gate.value = &cross_memory_gate_;
    result.push_back(gate);
  }

  if (config_.event_memory_rank > 0) {
    event_memory_key_.collect("event_memory_key", &result);
    event_memory_value_.collect("event_memory_value", &result);
    event_memory_query_.collect("event_memory_query", &result);
    event_memory_out_.collect("event_memory_out", &result);
    NamedParameter gate;
    gate.name = "event_memory_read_gate";
    gate.value = &event_memory_read_gate_;
    result.push_back(gate);
  }

  if (config_.segment_rank > 0) {
    segment_fine_gate_.collect("segment_fine_gate", &result);
    segment_coarse_gate_.collect("segment_coarse_gate", &result);
    segment_down_.collect("segment_down", &result);
    segment_up_.collect("segment_up", &result);
    NamedParameter gate;
    gate.name = "segment_read_gate";
    gate.value = &segment_read_gate_;
    result.push_back(gate);
  }

  if (config_.phasor_rank > 0) {
    phasor_q_.collect("phasor_q", &result);
    phasor_k_.collect("phasor_k", &result);
    phasor_v_.collect("phasor_v", &result);
    phasor_out_.collect("phasor_out", &result);
    NamedParameter gate;
    gate.name = "phasor_read_gate";
    gate.value = &phasor_read_gate_;
    result.push_back(gate);
  }

  if (config_.hyper_rank > 0) {
    hyper_net_.collect("hyper_net", &result);
    hyper_key_.collect("hyper_key", &result);
    hyper_up_.collect("hyper_up", &result);
    NamedParameter gate;
    gate.name = "hyper_read_gate";
    gate.value = &hyper_read_gate_;
    result.push_back(gate);
  }

  if (config_.branch_count > 0) {
    branch_proj_.collect("branch_proj", &result);
    branch_mix_.collect("branch_mix", &result);
    branch_arbiter_.collect("branch_arbiter", &result);
    branch_up_.collect("branch_up", &result);
    NamedParameter gate;
    gate.name = "branch_read_gate";
    gate.value = &branch_read_gate_;
    result.push_back(gate);
  }

  if (config_.register_count > 0) {
    register_in_.collect("register_in", &result);
    register_gate_.collect("register_gate", &result);
    register_out_.collect("register_out", &result);
    NamedParameter gate;
    gate.name = "register_read_gate";
    gate.value = &register_read_gate_;
    result.push_back(gate);
  }

  if (config_.position == PositionKind::kLearned) {
    NamedParameter positions;
    positions.name = "position_embedding";
    positions.value = &position_embedding_;
    result.push_back(positions);
  }

  if (config_.ple_dim > 0) {
    NamedParameter ple_embedding;
    ple_embedding.name = "per_layer_embedding";
    ple_embedding.value = &per_layer_embedding_;
    result.push_back(ple_embedding);

    per_layer_model_proj_.collect("per_layer_model_proj", &result);

    NamedParameter ple_norm;
    ple_norm.name = "per_layer_proj_norm.weight";
    ple_norm.value = &per_layer_proj_norm_;
    result.push_back(ple_norm);
  }

  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    std::ostringstream prefix;
    prefix << "block." << layer;
    blocks_[layer].collect(prefix.str(), &result);
  }

  if (config_.mtp_depth > 0) {
    NamedParameter h_norm;
    h_norm.name = "mtp_h_norm.weight";
    h_norm.value = &mtp_h_norm_;
    result.push_back(h_norm);
    NamedParameter e_norm;
    e_norm.name = "mtp_e_norm.weight";
    e_norm.value = &mtp_e_norm_;
    result.push_back(e_norm);
    mtp_proj_.collect("mtp_proj", &result);
  }

  if (config_.uses_hc()) {
    hyper_connection_mixer_.collect("hyper_connection_mixer", &result);
  } else {
    final_norm_.collect("final_norm", &result);
  }

  if (!config_.tie_embeddings) {
    lm_head_.collect("lm_head", &result);
  }
  return result;
}

void Model::enable_lora(const LoraConfig& config) {
  Rng rng(config.seed);

  // Сначала замораживается всё, потом навешиваются адаптеры. Порядок важен:
  // иначе заморозка накрыла бы и только что созданные матрицы адаптера.
  token_embedding_ = Var::constant(token_embedding_.value());
  if (config_.embedding_rank > 0) {
    embedding_proj_ = Var::constant(embedding_proj_.value());
  }
  if (config_.position == PositionKind::kLearned) {
    position_embedding_ = Var::constant(position_embedding_.value());
  }
  if (config_.cross_memory_rank > 0) {
    cross_memory_write_.freeze();
    cross_memory_query_.freeze();
    cross_memory_out_.freeze();
    cross_memory_gate_ = Var::constant(cross_memory_gate_.value());
  }
  if (config_.event_memory_rank > 0) {
    event_memory_key_.freeze();
    event_memory_value_.freeze();
    event_memory_query_.freeze();
    event_memory_out_.freeze();
    event_memory_read_gate_ = Var::constant(event_memory_read_gate_.value());
  }
  if (config_.segment_rank > 0) {
    segment_fine_gate_.freeze();
    segment_coarse_gate_.freeze();
    segment_down_.freeze();
    segment_up_.freeze();
    segment_read_gate_ = Var::constant(segment_read_gate_.value());
  }
  if (config_.phasor_rank > 0) {
    phasor_q_.freeze();
    phasor_k_.freeze();
    phasor_v_.freeze();
    phasor_out_.freeze();
    phasor_read_gate_ = Var::constant(phasor_read_gate_.value());
  }
  if (config_.hyper_rank > 0) {
    hyper_net_.freeze();
    hyper_key_.freeze();
    hyper_up_.freeze();
    hyper_read_gate_ = Var::constant(hyper_read_gate_.value());
  }
  if (config_.branch_count > 0) {
    branch_proj_.freeze();
    branch_mix_.freeze();
    branch_arbiter_.freeze();
    branch_up_.freeze();
    branch_read_gate_ = Var::constant(branch_read_gate_.value());
  }
  if (config_.register_count > 0) {
    register_in_.freeze();
    register_gate_.freeze();
    register_out_.freeze();
    register_read_gate_ = Var::constant(register_read_gate_.value());
  }
  if (config_.ple_dim > 0) {
    per_layer_embedding_ = Var::constant(per_layer_embedding_.value());
    per_layer_model_proj_.freeze();
    per_layer_proj_norm_ = Var::constant(per_layer_proj_norm_.value());
  }
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].freeze();
  }
  if (config_.uses_hc()) {
    hyper_connection_mixer_.freeze();
  } else {
    final_norm_.freeze();
  }
  if (config_.mtp_depth > 0) {
    mtp_h_norm_ = Var::constant(mtp_h_norm_.value());
    mtp_e_norm_ = Var::constant(mtp_e_norm_.value());
    mtp_proj_.freeze();
  }
  if (!config_.tie_embeddings) {
    lm_head_.freeze();
  }

  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].enable_lora(config, &rng);
  }
}

void Model::merge_lora() {
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].merge_lora();
  }
}

void Model::update_moe_balance_bias() {
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    blocks_[layer].update_moe_balance_bias();
  }
}

std::vector<NamedParameter> Model::trainable_parameters() {
  std::vector<NamedParameter> all = parameters();
  std::vector<NamedParameter> trainable;
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].value->requires_grad()) {
      trainable.push_back(all[i]);
    }
  }
  return trainable;
}

int64_t Model::trainable_parameter_count() {
  int64_t total = 0;
  const std::vector<NamedParameter> all = trainable_parameters();
  for (std::size_t i = 0; i < all.size(); ++i) {
    total += all[i].value->numel();
  }
  return total;
}

int64_t Model::parameter_count() {
  int64_t total = 0;
  const std::vector<NamedParameter> all = parameters();
  for (std::size_t i = 0; i < all.size(); ++i) {
    total += all[i].value->numel();
  }
  return total;
}

}  // namespace nn
}  // namespace llm
