#include "nn/config.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <sstream>

#include "core/check.h"

namespace llm {
namespace nn {

namespace {

// Qwen4 PLE: константы n-граммного хэша (modeling_qwen4_moe.py L743-747).
const uint64_t kSplitmixGamma = 0x9E3779B97F4A7C15ULL;
const uint64_t kSplitmixM1 = 0xBF58476D1CE4E5B9ULL;
const uint64_t kSplitmixM2 = 0x94D049BB133111EBULL;
const int64_t kPrime1 = 10007;

uint64_t splitmix64(uint64_t value) {
  value += kSplitmixGamma;
  value = (value ^ (value >> 30)) * kSplitmixM1;
  value = (value ^ (value >> 27)) * kSplitmixM2;
  return value ^ (value >> 31);
}

bool is_prime64(int64_t value) {
  if (value < 2) {
    return false;
  }
  if (value % 2 == 0) {
    return value == 2;
  }
  for (int64_t divisor = 3; divisor <= value / divisor; divisor += 2) {
    if (value % divisor == 0) {
      return false;
    }
  }
  return true;
}

int64_t find_nth_prime_after(int64_t start, int64_t count) {
  int64_t prime = start;
  for (int64_t i = 0; i < count; ++i) {
    ++prime;
    while (!is_prime64(prime)) {
      ++prime;
    }
  }
  return prime;
}

}  // namespace

int64_t ModelConfig::qwen4_ple_layer_index(int64_t layer) const {
  for (std::size_t i = 0; i < ple_layer_ids.size(); ++i) {
    if (ple_layer_ids[i] - 1 == layer) {
      return static_cast<int64_t>(i);
    }
  }
  return -1;
}

void ModelConfig::ngram_head_layout(int64_t ple_layer_index,
                                    std::vector<int64_t>* sizes,
                                    std::vector<int64_t>* offsets) const {
  LLM_CHECK(sizes != nullptr && offsets != nullptr);
  sizes->clear();
  offsets->clear();
  const int64_t heads = ngram_heads();
  int64_t total = 0;
  for (int64_t head = 0; head < heads; ++head) {
    const int64_t global_head = ple_layer_index * heads + head;
    const int64_t size = find_nth_prime_after(ngram_vocab_size_base - 1,
                                              global_head + 1);
    sizes->push_back(size);
    offsets->push_back(total);
    total += size;
  }
}

int64_t ModelConfig::qwen4_ple_padded_vocab(int64_t ple_layer_index) const {
  std::vector<int64_t> sizes;
  std::vector<int64_t> offsets;
  ngram_head_layout(ple_layer_index, &sizes, &offsets);
  int64_t total = 0;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    total += sizes[i];
  }
  const int64_t divisor = ngram_vocab_divisor > 0 ? ngram_vocab_divisor : 1;
  return ((total + divisor - 1) / divisor) * divisor;
}

std::vector<uint64_t> ModelConfig::ngram_layer_multipliers(
    int64_t ple_layer_index) const {
  std::vector<uint64_t> multipliers;
  const int64_t max_long = 0x7fffffffffffffffLL;
  const int64_t vocab = vocab_size > 0 ? vocab_size : 1;
  const int64_t multiplier_max = max_long / vocab;
  const int64_t half_floor = multiplier_max / 2;
  const int64_t half_bound = half_floor > 1 ? half_floor : 1;
  const uint64_t base_seed =
      static_cast<uint64_t>(ple_seed) +
      static_cast<uint64_t>(kPrime1) *
          static_cast<uint64_t>(ple_layer_index);
  for (int64_t index = 0; index < ngram_size; ++index) {
    const uint64_t value =
        base_seed + kSplitmixGamma * static_cast<uint64_t>(index + 1);
    const uint64_t mixed = splitmix64(value);
    multipliers.push_back(
        2ULL * (mixed % static_cast<uint64_t>(half_bound)) + 1ULL);
  }
  return multipliers;
}

void ModelConfig::validate() const {
  LLM_CHECK_GT(vocab_size, static_cast<int64_t>(0));
  LLM_CHECK_GT(d_model, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_layers, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_heads, static_cast<int64_t>(0));
  LLM_CHECK_GT(n_kv_heads, static_cast<int64_t>(0));
  LLM_CHECK_GT(max_seq_len, static_cast<int64_t>(0));
  LLM_CHECK_GT(ffn_hidden, static_cast<int64_t>(0));
  LLM_CHECK_MSG(dropout >= 0.0f && dropout < 1.0f,
                "вероятность дропаута " << dropout
                                        << " должна быть в [0, 1); единица "
                                           "занулила бы оба подслоя целиком");
  LLM_CHECK_MSG(embedding_rank >= 0, "embedding_rank отрицателен");
  if (embedding_rank > 0) {
    LLM_CHECK_MSG(tie_embeddings,
                  "embedding_rank требует tie_embeddings=true");
    LLM_CHECK_MSG(embedding_rank <= d_model,
                  "embedding_rank=" << embedding_rank
                                    << " больше d_model=" << d_model);
  }
  LLM_CHECK_MSG(cross_memory_rank >= 0, "cross_memory_rank отрицателен");
  if (cross_memory_rank == 0) {
    LLM_CHECK_MSG(cross_memory_source_layer == -1 &&
                      cross_memory_target_layer == -1,
                  "cross_memory_* заданы без cross_memory_rank");
  } else {
    LLM_CHECK_MSG(cross_memory_rank <= d_model,
                  "cross_memory_rank=" << cross_memory_rank
                                       << " больше d_model=" << d_model);
    LLM_CHECK_MSG(cross_memory_source_layer >= 0 &&
                      cross_memory_source_layer < n_layers,
                  "cross_memory_source_layer вне диапазона слоёв");
    LLM_CHECK_MSG(cross_memory_target_layer > cross_memory_source_layer &&
                      cross_memory_target_layer < n_layers,
                  "cross_memory_target_layer должен быть > source и < n_layers");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "cross-memory пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(event_memory_rank >= 0, "event_memory_rank отрицателен");
  if (event_memory_rank == 0) {
    LLM_CHECK_MSG(event_memory_layer == -1,
                  "event_memory_layer задан без event_memory_rank");
  } else {
    LLM_CHECK_MSG(event_memory_rank <= d_model,
                  "event_memory_rank больше d_model");
    LLM_CHECK_MSG(event_memory_layer >= 0 && event_memory_layer < n_layers,
                  "event_memory_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "event-memory пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(segment_rank >= 0, "segment_rank отрицателен");
  if (segment_rank == 0) {
    LLM_CHECK_MSG(segment_layer == -1,
                  "segment_layer задан без segment_rank");
  } else {
    LLM_CHECK_MSG(segment_rank <= d_model, "segment_rank больше d_model");
    LLM_CHECK_MSG(segment_layer >= 0 && segment_layer < n_layers,
                  "segment_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "segmentation пока поддержана только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(phasor_rank >= 0, "phasor_rank отрицателен");
  if (phasor_rank == 0) {
    LLM_CHECK_MSG(phasor_layer == -1,
                  "phasor_layer задан без phasor_rank");
  } else {
    LLM_CHECK_MSG(phasor_rank <= d_model, "phasor_rank больше d_model");
    LLM_CHECK_MSG(phasor_layer >= 0 && phasor_layer < n_layers,
                  "phasor_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "phasor-attention пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(hyper_rank >= 0, "hyper_rank отрицателен");
  if (hyper_rank == 0) {
    LLM_CHECK_MSG(hyper_layer == -1,
                  "hyper_layer задан без hyper_rank");
  } else {
    LLM_CHECK_MSG(hyper_rank <= d_model, "hyper_rank больше d_model");
    LLM_CHECK_MSG(hyper_layer >= 0 && hyper_layer < n_layers,
                  "hyper_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "context-to-weights пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(branch_count >= 0 && branch_rank >= 0,
                "branch_count/branch_rank отрицательны");
  if (branch_count == 0) {
    LLM_CHECK_MSG(branch_rank == 0 && branch_layer == -1,
                  "branch_rank/branch_layer заданы без branch_count");
  } else {
    LLM_CHECK_MSG(branch_count >= 2, "branch_count должен быть >= 2");
    LLM_CHECK_MSG(branch_rank > 0 && branch_rank <= d_model,
                  "branch_rank вне (0, d_model]");
    LLM_CHECK_MSG(branch_layer >= 0 && branch_layer < n_layers,
                  "branch_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "latent branching пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }
  LLM_CHECK_MSG(register_count >= 0 && register_rank >= 0,
                "register_count/register_rank отрицательны");
  if (register_count == 0) {
    LLM_CHECK_MSG(register_rank == 0 && register_layer == -1,
                  "register_rank/register_layer заданы без register_count");
  } else {
    LLM_CHECK_MSG(register_count >= 2, "register_count должен быть >= 2");
    LLM_CHECK_MSG(register_rank > 0 && register_rank <= d_model,
                  "register_rank вне (0, d_model]");
    LLM_CHECK_MSG(register_layer >= 0 && register_layer < n_layers,
                  "register_layer вне диапазона слоёв");
    LLM_CHECK_MSG(!uses_mla() && !uses_moe() && !has_qwen35_features(),
                  "register file пока поддержан только для dense-моделей без MLA/MoE/Qwen3.5");
  }

  const bool explicit_head_dim =
      head_dim_override > 0 || !layer_head_dim.empty();
  LLM_CHECK_MSG(
      explicit_head_dim || d_model % n_heads == 0,
      "d_model " << d_model << " не делится на число голов " << n_heads);
  LLM_CHECK_MSG(n_heads % n_kv_heads == 0,
                "голов запросов " << n_heads
                                  << " должно быть кратно числу голов ключей "
                                  << n_kv_heads);
  LLM_CHECK_MSG(head_dim_override >= 0, "head_dim не может быть отрицательным");
  // RoPE поворачивает пары координат, поэтому размерность головы обязана быть
  // чётной.
  LLM_CHECK_MSG(head_dim() % 2 == 0,
                "размерность головы " << head_dim() << " должна быть чётной");
  if (!layer_head_dim.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_head_dim.size()) == n_layers,
                  "layer_head_dim: " << layer_head_dim.size()
                                     << " значений, а слоёв " << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const int64_t value =
          layer_head_dim[static_cast<std::size_t>(layer)];
      LLM_CHECK_MSG(value > 0 && value % 2 == 0,
                    "размерность головы слоя " << layer << " равна " << value
                                               << " (нужна положительная чётная)");
    }
  }
  if (!layer_ffn_hidden.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_ffn_hidden.size()) == n_layers,
                  "layer_ffn_hidden: " << layer_ffn_hidden.size()
                                       << " значений, а слоёв " << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      LLM_CHECK_MSG(layer_ffn_hidden[static_cast<std::size_t>(layer)] > 0,
                    "ширина FFN слоя " << layer << " должна быть положительной");
    }
  }
  if (!layer_sliding.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_sliding.size()) == n_layers,
                  "layer_sliding: " << layer_sliding.size() << " значений, а "
                                    << "слоёв " << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      LLM_CHECK_MSG(layer_sliding[static_cast<std::size_t>(layer)] <= 1,
                    "флаг скользящего окна слоя " << layer << " не 0/1");
    }
  }
  LLM_CHECK_MSG(sliding_window >= 0,
                "окно внимания не может быть отрицательным");
  LLM_CHECK_MSG(sliding_window_pattern >= 0,
                "период скользящего окна не может быть отрицательным");
  LLM_CHECK_MSG(sliding_window == 0 || sliding_window_pattern > 0 ||
                    !layer_sliding.empty(),
                "задано окно внимания без периода слоёв");
  LLM_CHECK_MSG(sliding_window_pattern == 0 || sliding_window > 0,
                "задан период слоёв без окна внимания");
  if (!layer_sliding.empty()) {
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      if (layer_is_sliding(layer)) {
        LLM_CHECK_MSG(sliding_window > 0,
                      "локальный слой " << layer << " без окна внимания");
      }
    }
  }
  LLM_CHECK_MSG(shared_kv_layers >= 0, "число shared KV слоёв отрицательно");
  LLM_CHECK_MSG(shared_kv_layers < n_layers,
                "shared_kv_layers=" << shared_kv_layers
                                    << " не меньше числа слоёв " << n_layers);
  if (shared_kv_layers > 0) {
    const int64_t from = n_layers - shared_kv_layers;
    LLM_CHECK_MSG(from >= 2,
                  "shared_kv_layers=" << shared_kv_layers
                                      << " оставляет меньше двух KV-слоёв");
    for (int64_t layer = from; layer < n_layers; ++layer) {
      const int64_t source = layer_kv_source(layer);
      LLM_CHECK_MSG(source >= 0 && source < layer,
                    "shared-KV слой " << layer << " ссылается на слой "
                                      << source);
      LLM_CHECK_MSG(layer_head_dim_at(source) == layer_head_dim_at(layer),
                    "у shared-KV слоя " << layer << " head_dim не совпал с "
                                        << "источником " << source);
      LLM_CHECK_MSG(layer_is_sliding(source) == layer_is_sliding(layer),
                    "у shared-KV слоя " << layer << " тип окна не совпал с "
                                        << "источником " << source);
    }
  }
  // Tessera: явная карта shared KV и low-rank поправки.
  if (!layer_rope_theta.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_rope_theta.size()) == n_layers,
                  "layer_rope_theta: " << layer_rope_theta.size()
                                       << " значений, а слоёв " << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const float value = layer_rope_theta[static_cast<std::size_t>(layer)];
      LLM_CHECK_MSG(value >= 0.0f && std::isfinite(value),
                    "частота RoPE слоя " << layer << " некорректна: " << value);
      if (value > 0.0f) {
        LLM_CHECK_MSG(position == PositionKind::kRope,
                      "layer_rope_theta задана, а позиция не RoPE");
      }
    }
  }
  LLM_CHECK_MSG(partial_rope_dim >= 0,
                "partial_rope_dim не может быть отрицательным");
  for (int64_t layer = 0; layer < n_layers; ++layer) {
    const int64_t layer_head = layer_head_dim_at(layer);
    LLM_CHECK_MSG(partial_rope_dim <= layer_head &&
                      partial_rope_dim % 2 == 0,
                  "partial_rope_dim=" << partial_rope_dim
                                      << " не подходит для head_dim слоя "
                                      << layer << "=" << layer_head);
  }
  if (!layer_partial_rope_dim.empty()) {
    LLM_CHECK_MSG(
        static_cast<int64_t>(layer_partial_rope_dim.size()) == n_layers,
        "layer_partial_rope_dim: " << layer_partial_rope_dim.size()
                                   << " значений, а слоёв " << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const int64_t value =
          layer_partial_rope_dim[static_cast<std::size_t>(layer)];
      LLM_CHECK_MSG(value >= 0 && value % 2 == 0 &&
                        value <= layer_head_dim_at(layer),
                    "layer_partial_rope_dim слоя "
                        << layer << "=" << value << " не подходит для head_dim="
                        << layer_head_dim_at(layer));
    }
  }
  if (!layer_kv_sources.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_kv_sources.size()) == n_layers,
                  "layer_kv_sources: " << layer_kv_sources.size()
                                       << " значений, а слоёв " << n_layers);
    LLM_CHECK_MSG(shared_kv_layers == 0,
                  "нельзя одновременно задавать shared_kv_layers и "
                  "layer_kv_sources");
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      const int64_t source =
          layer_kv_sources[static_cast<std::size_t>(layer)];
      LLM_CHECK_MSG(source >= -1,
                    "layer_kv_sources[" << layer << "]=" << source
                                        << " меньше -1");
      if (source >= 0) {
        LLM_CHECK_MSG(source < layer,
                      "shared-KV слой " << layer << " ссылается на слой "
                                        << source);
        LLM_CHECK_MSG(
            layer_has_kv(source),
            "shared-KV слой " << layer << " ссылается на shared-слой "
                              << source);
        LLM_CHECK_MSG(layer_head_dim_at(source) == layer_head_dim_at(layer),
                      "у shared-KV слоя " << layer << " head_dim не совпал с "
                                          << "источником " << source);
        LLM_CHECK_MSG(layer_is_sliding(source) == layer_is_sliding(layer),
                      "у shared-KV слоя " << layer << " тип окна не совпал с "
                                          << "источником " << source);
      }
    }
  }
  LLM_CHECK_MSG(shared_kv_rank >= 0, "shared_kv_rank отрицателен");
  if (shared_kv_rank > 0) {
    bool has_shared = false;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      if (!layer_has_kv(layer)) {
        has_shared = true;
      }
    }
    LLM_CHECK_MSG(has_shared,
                  "shared_kv_rank=" << shared_kv_rank
                                    << " задан, но shared-слоёв нет");
  }
  LLM_CHECK_MSG(ple_dim >= 0,
                "размерность per-layer embeddings отрицательна");
  if (!rope_freqs.empty()) {
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "rope_freqs заданы, а кодирование позиции не RoPE");
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      if (!layer_is_sliding(layer)) {
        LLM_CHECK_MSG(
            static_cast<int64_t>(rope_freqs.size()) ==
                layer_head_dim_at(layer) / 2,
            "rope_freqs: " << rope_freqs.size() << " пар, а у глобального "
                           << "слоя " << layer << " head_dim="
                           << layer_head_dim_at(layer));
      }
    }
  }
  LLM_CHECK_MSG(attn_logit_softcapping >= 0.0f,
                "мягкое ограничение логитов внимания отрицательно");
  LLM_CHECK_MSG(final_logit_softcapping >= 0.0f,
                "мягкое ограничение выходных логитов отрицательно");
  LLM_CHECK_MSG(rope_local_theta >= 0.0f, "частота RoPE отрицательна");
  LLM_CHECK_MSG(attn_scale_scalar >= 0.0f, "масштаб внимания отрицателен");
  if (rope_scaling != RopeScalingKind::kNone) {
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "rope_scaling задан, а кодирование позиции не RoPE");
    LLM_CHECK_MSG(rope_scaling_factor > 0.0f,
                  "rope_scaling.factor должен быть положительным");
    if (rope_scaling == RopeScalingKind::kYarn) {
      LLM_CHECK_MSG(rope_scaling_original_max > 0,
                    "rope_scaling yarn: original_max_position_embeddings <= 0");
      LLM_CHECK_MSG(rope_beta_fast > 0.0f && rope_beta_slow > 0.0f,
                    "rope_scaling yarn: beta_fast/beta_slow должны быть > 0");
      LLM_CHECK_MSG(rope_attention_factor > 0.0f,
                    "rope_scaling yarn: attention_factor <= 0");
    } else if (rope_scaling == RopeScalingKind::kLlama3) {
      LLM_CHECK_MSG(rope_scaling_original_max > 0,
                    "rope_scaling llama3: original_max_position_embeddings <= 0");
      LLM_CHECK_MSG(rope_low_freq_factor > 0.0f &&
                        rope_high_freq_factor > 0.0f,
                    "rope_scaling llama3: low/high_freq_factor должны быть > 0");
      LLM_CHECK_MSG(rope_high_freq_factor != rope_low_freq_factor,
                    "rope_scaling llama3: low_freq_factor == high_freq_factor");
    }
  }
  LLM_CHECK_MSG(!(post_norm && sandwich_norm),
                "пост-нормировка и сэндвич-нормировка несовместимы");

  // Qwen3.5: гибрид Gated DeltaNet + полного внимания.
  LLM_CHECK_MSG(full_attention_interval >= 0,
                "full_attention_interval не может быть отрицательным");
  if (!layer_linear_attention.empty()) {
    LLM_CHECK_MSG(static_cast<int64_t>(layer_linear_attention.size()) ==
                      n_layers,
                  "layer_linear_attention: "
                      << layer_linear_attention.size() << " значений, а слоёв "
                      << n_layers);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      LLM_CHECK_MSG(layer_linear_attention[static_cast<std::size_t>(layer)] <=
                        1,
                    "флаг linear_attention слоя " << layer << " не 0/1");
    }
  }
  if (value_residual) {
    LLM_CHECK_MSG(n_layers >= 2, "value_residual требует хотя бы два слоя");
    LLM_CHECK_MSG(!uses_mla() && !has_qwen35_features() &&
                      shared_kv_layers == 0 && layer_kv_sources.empty() &&
                      shared_kv_rank == 0,
                  "value_residual несовместим с MLA, Gated DeltaNet и "
                  "shared-KV");
    for (int64_t layer = 1; layer < n_layers; ++layer) {
      LLM_CHECK_MSG(layer_head_dim_at(layer) == layer_head_dim_at(0),
                    "value_residual требует одинаковый head_dim во всех "
                    "слоях");
    }
  }
  if (has_qwen35_features()) {
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "Qwen3.5 требует позиционное кодирование RoPE");
    LLM_CHECK_MSG(norm == NormKind::kRmsNorm ||
                      (has_qwen4_features() &&
                       norm == NormKind::kGemmaRmsNorm),
                  "Qwen3.5 требует обычный RMSNorm (Qwen4 — Gemma RMSNorm)");
    LLM_CHECK_MSG(ffn == FfnKind::kSwiGlu,
                  "Qwen3.5 требует SwiGLU");
    LLM_CHECK_MSG(!sandwich_norm && !post_norm,
                  "Qwen3.5 использует pre-norm без сэндвич-нормировки");
    LLM_CHECK_MSG(sliding_window == 0 && sliding_window_pattern == 0 &&
                      layer_sliding.empty(),
                  "у Qwen3.5 нет скользящего окна внимания");
    LLM_CHECK_MSG(rope_scaling == RopeScalingKind::kNone,
                  "Qwen3.5 не использует rope_scaling");
    LLM_CHECK_MSG(attn_logit_softcapping == 0.0f &&
                      final_logit_softcapping == 0.0f &&
                      rope_local_theta == 0.0f &&
                      attn_scale_scalar == 0.0f && !attention_bias &&
                      !mlp_bias && rope_freqs.empty() &&
                      !v_norm && !layer_output_scale && ple_dim == 0 &&
                      shared_kv_layers == 0 && head_dim_override >= 0 &&
                      !scale_embeddings && layer_rope_theta.empty() &&
                      layer_partial_rope_dim.empty() &&
                      layer_kv_sources.empty() && shared_kv_rank == 0,
                  "у Qwen3.5 нет дополнительных механизмов Gemma/Qwen2");
    LLM_CHECK_MSG(linear_conv_kernel > 0 && linear_key_head_dim > 0 &&
                      linear_value_head_dim > 0 && linear_num_key_heads > 0 &&
                      linear_num_value_heads > 0,
                  "Qwen3.5: неположительные параметры Gated DeltaNet");
    LLM_CHECK_MSG(linear_num_value_heads % linear_num_key_heads == 0,
                  "Qwen3.5: число value-голов должно делиться на число "
                  "key-голов");
    LLM_CHECK_MSG(qk_norm,
                  "Qwen3.5: полное внимание требует QK-норму");
    LLM_CHECK_MSG(partial_rope_dim >= 0 &&
                      partial_rope_dim <= head_dim() &&
                      partial_rope_dim % 2 == 0,
                  "Qwen3.5: partial_rope_dim=" << partial_rope_dim
                                               << " не подходит для head_dim="
                                               << head_dim());
    LLM_CHECK_MSG(!layer_linear_attention.empty() ||
                      full_attention_interval > 0,
                  "Qwen3.5: не заданы типы слоёв");
  }

  // DeepSeek MLA: латентный K/V + decoupled RoPE. Механизм пока реализован
  // для dense-слоёв внимания с обычным RMSNorm/SwiGLU и полным вниманием.
  LLM_CHECK_MSG(mla_kv_rank >= 0 && mla_rope_dim >= 0,
                "MLA: отрицательные размерности латента/RoPE");
  if (mla_kv_rank == 0) {
    LLM_CHECK_MSG(mla_rope_dim == 0,
                  "MLA: mla_rope_dim задан без mla_kv_rank");
  } else {
    LLM_CHECK_MSG(mla_rope_dim > 0 && mla_rope_dim % 2 == 0,
                  "MLA: mla_rope_dim=" << mla_rope_dim
                                       << " должна быть положительной чётной");
    LLM_CHECK_MSG(n_kv_heads == n_heads,
                  "MLA: n_kv_heads должен совпадать с n_heads ("
                      << n_kv_heads << " против " << n_heads << ")");
    LLM_CHECK_MSG(position == PositionKind::kRope,
                  "MLA требует позиционное кодирование RoPE");
    LLM_CHECK_MSG(norm == NormKind::kRmsNorm,
                  "MLA требует обычный RMSNorm");
    LLM_CHECK_MSG(ffn == FfnKind::kSwiGlu,
                  "MLA в этой реализации поддерживает только SwiGLU");
    LLM_CHECK_MSG(!sandwich_norm && !post_norm && !qk_norm && !v_norm &&
                      !attn_output_gate && !attention_bias && !mlp_bias &&
                      !scale_embeddings && !layer_output_scale,
                  "MLA не поддерживает Gemma-нормировки/softcap-флаги/"
                  "bias/output gate");
    LLM_CHECK_MSG(shared_kv_layers == 0 && layer_kv_sources.empty() &&
                      shared_kv_rank == 0,
                  "MLA несовместима с shared-KV");
    LLM_CHECK_MSG(rope_scaling == RopeScalingKind::kNone &&
                      partial_rope_dim == 0 && layer_partial_rope_dim.empty() &&
                      rope_freqs.empty() && layer_rope_theta.empty(),
                  "MLA не поддерживает rope_scaling/частичный RoPE");
    LLM_CHECK_MSG(sliding_window == 0 && sliding_window_pattern == 0 &&
                      layer_sliding.empty(),
                  "MLA: полное внимание без скользящего окна");
    LLM_CHECK_MSG(!has_qwen35_features() && !has_gemma4_features() &&
                      ple_dim == 0,
                  "MLA несовместима с Qwen3.5/Gemma4-механизмами");
    for (int64_t layer = 0; layer < n_layers; ++layer) {
      LLM_CHECK_MSG(mla_rope_dim <= layer_head_dim_at(layer),
                    "MLA: mla_rope_dim=" << mla_rope_dim
                                         << " больше head_dim слоя " << layer
                                         << "=" << layer_head_dim_at(layer));
    }
  }

  // DeepSeekMoE: fine-grained routed experts + shared experts.
  LLM_CHECK_MSG(n_routed_experts >= 0 && top_k_experts >= 0 &&
                    n_shared_experts >= 0 && moe_ffn_hidden >= 0,
                "MoE: отрицательные размерности экспертов");
  LLM_CHECK_MSG(moe_aux_loss_coef >= 0.0f &&
                    std::isfinite(moe_aux_loss_coef),
                "MoE: некорректный коэффициент aux-loss");
  LLM_CHECK_MSG(moe_routed_scale > 0.0f && std::isfinite(moe_routed_scale),
                "MoE: некорректный routed_scale");
  LLM_CHECK_MSG(moe_balance_bias_gamma >= 0.0f &&
                    std::isfinite(moe_balance_bias_gamma),
                "MoE: некорректная gamma балансировки bias");
  LLM_CHECK_MSG(shared_expert_hidden >= 0,
                "MoE: shared_expert_hidden отрицателен");
  if (!uses_moe()) {
    LLM_CHECK_MSG(top_k_experts == 0 && n_shared_experts == 0 &&
                      moe_ffn_hidden == 0 && !moe_sigmoid_score &&
                      moe_aux_loss_coef == 0.0f && moe_routed_scale == 1.0f &&
                      moe_balance_bias_gamma == 0.0f &&
                      !moe_shared_sigmoid_gate && !moe_norm_topk_prob &&
                      shared_expert_hidden == 0 && !moe_aux_loss_global,
                  "MoE: поля заданы без n_routed_experts");
  } else {
    if (moe_balance_bias_gamma > 0.0f) {
      LLM_CHECK_MSG(moe_sigmoid_score,
                    "MoE: aux-loss-free bias-балансировка требует "
                    "sigmoid-скоринга");
    }
    LLM_CHECK_MSG(top_k_experts > 0 && top_k_experts <= n_routed_experts,
                  "MoE: top_k_experts=" << top_k_experts
                                        << " вне [1, " << n_routed_experts
                                        << "]");
    LLM_CHECK_MSG(moe_ffn_hidden > 0,
                  "MoE: moe_ffn_hidden должен быть положительным");
    LLM_CHECK_MSG(layer_ffn_hidden.empty(),
                  "MoE: per-layer FFN ширина не поддержана");
    LLM_CHECK_MSG(ffn == FfnKind::kSwiGlu,
                  "MoE в этой реализации требует SwiGLU");
    LLM_CHECK_MSG((norm == NormKind::kRmsNorm ||
                   (has_qwen4_features() &&
                    norm == NormKind::kGemmaRmsNorm)) &&
                      position == PositionKind::kRope && !post_norm &&
                      !sandwich_norm && !mlp_bias && !scale_embeddings &&
                      !layer_output_scale && ple_dim == 0 &&
                      rope_freqs.empty() && !has_gemma4_features() &&
                      (!has_qwen35_features() || has_qwen4_features()),
                  "MoE несовместима с Gemma/Qwen3.5/пост-нормой/bias-флагами");
    if (moe_shared_sigmoid_gate) {
      LLM_CHECK_MSG(n_shared_experts > 0 || shared_expert_hidden > 0,
                    "MoE: sigmoid-гейт shared-эксперта требует shared-эксперта");
    }
  }

  // Qwen4 (этап 1, ядро): инварианты новых полей. Проверяются только когда
  // включён хотя бы один Qwen4-признак, поэтому старые пресеты не затронуты.
  LLM_CHECK_MSG(linear_output_gate == OutputGateAct::kSilu ||
                    linear_output_gate == OutputGateAct::kSigmoid,
                "GDN: неизвестная активация выходного гейта");
  LLM_CHECK_MSG(hc_count >= 0 && hc_lowrank >= 0,
                "HC: отрицательные hc_count/hc_lowrank");
  if (!uses_hc()) {
    LLM_CHECK_MSG(hc_lowrank == 0,
                  "HC: hc_lowrank задан без hc_count > 1");
  } else {
    LLM_CHECK_MSG(hc_lowrank > 0,
                  "HC: hc_lowrank должен быть > 0 при hc_count > 1");
    LLM_CHECK_MSG(!uses_mla(), "HC несовместим с MLA");
    LLM_CHECK_MSG(cross_memory_rank == 0 && event_memory_rank == 0 &&
                      segment_rank == 0 && phasor_rank == 0 &&
                      hyper_rank == 0 && branch_count == 0 &&
                      register_count == 0,
                  "HC несовместим с механизмами Tessera");
    LLM_CHECK_MSG(shared_kv_layers == 0 && layer_kv_sources.empty() &&
                      shared_kv_rank == 0 && layer_rope_theta.empty() &&
                      layer_partial_rope_dim.empty() &&
                      layer_head_dim.empty() && layer_ffn_hidden.empty() &&
                      rope_freqs.empty() && !has_gemma4_features(),
                  "HC несовместим с Gemma4/shared-KV/per-layer RoPE");
  }
  // Qwen4 PLE / n-gram (этап 3): поля проверяются при включённом механизме.
  LLM_CHECK_MSG(ple_embed_dim >= 0, "PLE: ple_embed_dim отрицателен");
  LLM_CHECK_MSG(ple_conv_kernel_size > 0,
                "PLE: ple_conv_kernel_size должен быть > 0");
  LLM_CHECK_MSG(ngram_size >= 0 && heads_per_ngram >= 0,
                "PLE: отрицательные ngram_size/heads_per_ngram");
  LLM_CHECK_MSG(ngram_vocab_size_base >= 2,
                "PLE: ngram_vocab_size_base должен быть >= 2");
  LLM_CHECK_MSG(ngram_vocab_divisor > 0,
                "PLE: ngram_vocab_divisor должен быть > 0");
  if (uses_qwen4_ple()) {
    LLM_CHECK_MSG(uses_hc(), "Qwen4 PLE требует hc_count > 1 (HC-транк)");
    LLM_CHECK_MSG(ngram_size >= 2, "Qwen4 PLE: ngram_size должен быть >= 2");
    LLM_CHECK_MSG(heads_per_ngram > 0,
                  "Qwen4 PLE: heads_per_ngram должен быть > 0");
    LLM_CHECK_MSG(qwen4_ple_embed_dim() > 0 &&
                      qwen4_ple_embed_dim() % ngram_heads() == 0,
                  "Qwen4 PLE: ple_embed_dim=" << qwen4_ple_embed_dim()
                                              << " не делится на ngram_heads="
                                              << ngram_heads());
    LLM_CHECK_MSG(ple_eos_token_id == -1 ||
                      (ple_eos_token_id >= 0 && ple_eos_token_id < vocab_size),
                  "Qwen4 PLE: ple_eos_token_id=" << ple_eos_token_id
                                                 << " вне [-1, " << vocab_size
                                                 << ")");
    int64_t previous_layer = 0;
    for (std::size_t i = 0; i < ple_layer_ids.size(); ++i) {
      const int64_t layer_id = ple_layer_ids[i];
      LLM_CHECK_MSG(layer_id > previous_layer && layer_id <= n_layers,
                    "Qwen4 PLE: ple_layer_ids должны быть строго возрастающими "
                    "1-based id в [1, "
                        << n_layers << "], получено " << layer_id);
      previous_layer = layer_id;
      LLM_CHECK_MSG(has_qwen35_features() &&
                        layer_is_linear_attention(layer_id - 1),
                    "Qwen4 PLE: слой " << layer_id
                                       << " должен быть linear_attention");
      LLM_CHECK_MSG(qwen4_ple_padded_vocab(static_cast<int64_t>(i)) <=
                        2147483647LL,
                    "Qwen4 PLE: слишком большая n-граммная таблица");
    }
  }
  if (has_qwen4_features()) {
    LLM_CHECK_MSG(ffn == FfnKind::kSwiGlu && position == PositionKind::kRope,
                  "Qwen4 требует SwiGLU и RoPE");
    LLM_CHECK_MSG(norm == NormKind::kGemmaRmsNorm,
                  "Qwen4 требует RMSNorm с весом (1+w) (kGemmaRmsNorm)");
    LLM_CHECK_MSG(!post_norm && !sandwich_norm && !attention_bias &&
                      !mlp_bias && !scale_embeddings && !v_norm &&
                      !layer_output_scale && ple_dim == 0 &&
                      rope_scaling == RopeScalingKind::kNone &&
                      sliding_window == 0 && layer_sliding.empty() &&
                      attn_logit_softcapping == 0.0f &&
                      final_logit_softcapping == 0.0f,
                  "Qwen4 несовместим с дополнительными механизмами Gemma/Qwen2");
    LLM_CHECK_MSG(mtp_depth == 0,
                  "Qwen4-механизмы (этап 1) несовместимы с MTP");
    if (uses_moe()) {
      LLM_CHECK_MSG(!moe_sigmoid_score,
                    "Qwen4 MoE требует softmax-скоринг");
      LLM_CHECK_MSG(moe_balance_bias_gamma == 0.0f,
                    "Qwen4 MoE не использует balance bias");
      LLM_CHECK_MSG(moe_routed_scale == 1.0f,
                    "Qwen4 MoE требует moe_routed_scale == 1");
      LLM_CHECK_MSG(moe_norm_topk_prob,
                    "Qwen4 MoE требует moe_norm_topk_prob=true");
      LLM_CHECK_MSG(moe_shared_sigmoid_gate,
                    "Qwen4 MoE требует moe_shared_sigmoid_gate=true");
      LLM_CHECK_MSG(shared_expert_hidden == 0 ||
                        shared_expert_hidden ==
                            moe_ffn_hidden * n_shared_experts,
                    "Qwen4 MoE: shared_expert_hidden должен быть 0 или "
                    "moe_ffn_hidden * n_shared_experts");
    }
    if (has_qwen35_features()) {
      LLM_CHECK_MSG(qk_norm && attn_output_gate,
                    "Qwen4 требует QK-норму и выходной гейт внимания");
      LLM_CHECK_MSG(head_dim_override > 0 && partial_rope_dim > 0 &&
                        partial_rope_dim % 2 == 0 &&
                        partial_rope_dim <= head_dim(),
                    "Qwen4 требует head_dim_override и partial_rope_dim");
      LLM_CHECK_MSG(linear_key_head_dim == linear_value_head_dim,
                    "Qwen4 GDN требует linear_key_head_dim == "
                    "linear_value_head_dim");
      LLM_CHECK_MSG(linear_output_gate == OutputGateAct::kSigmoid,
                    "Qwen4 GDN требует sigmoid-активацию выходного гейта");
    }
  }

  // DeepSeek-V3 MTP: одна дополнительная голова (t+2) с положительным весом.
  LLM_CHECK_MSG(mtp_depth >= 0 && std::isfinite(mtp_loss_weight) &&
                    mtp_loss_weight >= 0.0f,
                "MTP: некорректные глубина/вес");
  if (mtp_depth == 0) {
    LLM_CHECK_MSG(mtp_loss_weight == 0.0f,
                  "MTP: mtp_loss_weight задан без mtp_depth");
  } else {
    LLM_CHECK_MSG(mtp_depth == 1,
                  "MTP: пока поддержана только глубина 1, задано "
                      << mtp_depth);
    LLM_CHECK_MSG(mtp_loss_weight > 0.0f, "MTP: вес должен быть положительным");
    LLM_CHECK_MSG(position == PositionKind::kRope && !post_norm &&
                      !has_qwen35_features(),
                  "MTP требует RoPE и обычный pre-norm трансформер");
  }
}

int64_t ModelConfig::ffn_hidden_matching(FfnKind other) const {
  // Хотим, чтобы d * target * h_new совпало с d * current * h_current: иначе
  // сравнивались бы не устройства FFN, а размеры моделей.
  //
  // Округления здесь нет намеренно. Выравнивание ширины ничего не даёт — наш
  // GEMM одинаково работает с любыми размерами, — а вот округление до
  // кратного 32 легко съедает всю точность подгонки: 36 превратилось бы в 64,
  // то есть модель выросла бы в полтора раза, и сравнение перестало бы быть
  // сравнением устройств.
  const int64_t current = ffn_matrix_count();
  const int64_t target = other == FfnKind::kGeluMlp ? 2 : 3;
  // Деление с округлением к ближайшему: точное совпадение получается, когда
  // ширина делится нацело, что верно для всех пресетов проекта.
  return (ffn_hidden * current + target / 2) / target;
}

int64_t ModelConfig::parameter_count() const {
  int64_t total = 0;
  if (embedding_rank > 0) {
    // Факторизованные tied-эмбеддинги: E_low(vocab×rank) + проекция (d×rank).
    total += vocab_size * embedding_rank + d_model * embedding_rank;
  } else {
    total = vocab_size * d_model;  // таблица эмбеддингов
    if (!tie_embeddings) {
      total += vocab_size * d_model;  // отдельная выходная проекция
    }
  }
  if (position == PositionKind::kLearned) {
    total += max_seq_len * d_model;  // таблица позиций
  }
  if (ple_dim > 0) {
    // Per-layer embeddings Gemma 4: таблица для всех слоёв сразу, проекция
    // скрытого состояния в неё и общая нормировка проекции.
    total += vocab_size * (n_layers * ple_dim);
    total += d_model * (n_layers * ple_dim);
    total += ple_dim;
  }

  const int64_t ffn_weights_per_matrix = d_model;
  for (int64_t layer = 0; layer < n_layers; ++layer) {
    const int64_t layer_head = layer_head_dim_at(layer);
    const int64_t layer_ffn = layer_ffn_hidden_at(layer);
    int64_t attention = 0;
    // В HC-режиме pre-attn/pre-mlp нормы входят в GatedResidual (hc_norm),
    // отдельных attention_norm/mlp_norm у слоя нет (HF DecoderLayer).
    int64_t norms = uses_hc() ? 0 : (sandwich_norm ? 4 : 2) * norm_parameter_count();
    if (has_qwen35_features() && layer_is_linear_attention(layer)) {
      const int64_t conv_dim = linear_conv_dim();
      const int64_t value_dim = linear_value_dim();
      attention += d_model * conv_dim;           // q/k/v проекция
      attention += d_model * value_dim;          // z (выходной гейт)
      attention += 2 * d_model * linear_num_value_heads;  // alpha и beta
      attention += value_dim * d_model;          // out_proj
      attention += conv_dim * linear_conv_kernel;  // conv1d
      attention += 2 * linear_num_value_heads;   // dt_bias и A_log
      attention += linear_value_head_dim;        // gated RMSNorm
    } else if (uses_mla()) {
      // DeepSeek MLA: Q content + Q rope, латент K/V (down + RMSNorm + два up),
      // общий K rope и выходная проекция. K/V по головам не хранятся.
      const int64_t kv_out = n_heads * layer_head;
      attention += d_model * (n_heads * layer_head);  // Q content (nope)
      attention += kv_out * d_model;                  // O
      attention += d_model * mla_kv_rank;             // KV down
      attention += mla_kv_rank;                       // latent RMSNorm
      attention += mla_kv_rank * kv_out * 2;          // K/V up
      attention += d_model * (n_heads * mla_rope_dim);  // Q rope (по головам)
      attention += d_model * mla_rope_dim;            // K rope (общий)
    } else {
      const int64_t q_out =
          n_heads * layer_head * (attn_output_gate ? 2 : 1);
      attention += d_model * q_out +             // Q (+ выходной гейт)
                   (n_heads * layer_head) * d_model;  // O
      if (layer_has_kv(layer)) {
        const int64_t kv = n_kv_heads * layer_head;
        attention += d_model * kv * 2;           // K и V
      }
      if (attention_bias) {
        attention += q_out;                      // смещение Q
        if (layer_has_kv(layer)) {
          attention += 2 * n_kv_heads * layer_head;  // смещения K и V
        }
      }
      if (value_residual && layer > 0) {
        attention += 2;                          // a_l и b_l смеси значений
      }
      if (qk_norm) {
        norms += layer_head;                     // query_norm
        if (layer_has_kv(layer)) {
          norms += layer_head;                   // key_norm
        }
      }
      if (!layer_has_kv(layer) && shared_kv_rank > 0) {
        // Две low-rank матрицы на K и две на V: (d x r) и (r x d).
        attention += 4 * layer_head * shared_kv_rank;
      }
    }
    if (layer_output_scale) {
      norms += 1;
    }
    int64_t ffn_weights = 0;
    int64_t ffn_bias = 0;
    if (uses_moe()) {
      const int64_t expert_weights =
          ffn_matrix_count() * ffn_weights_per_matrix * moe_ffn_hidden;
      ffn_weights += n_routed_experts * expert_weights;
      ffn_weights += ffn_weights_per_matrix * n_routed_experts;  // router
      if (n_shared_experts > 0 || shared_expert_hidden > 0) {
        const int64_t shared_width =
            shared_expert_hidden > 0
                ? shared_expert_hidden
                : moe_ffn_hidden * n_shared_experts;
        ffn_weights += ffn_matrix_count() * ffn_weights_per_matrix *
                       shared_width;
      }
      if (moe_shared_sigmoid_gate) {
        ffn_weights += ffn_weights_per_matrix;  // shared_expert_gate: d -> 1
      }
      if (moe_balance_bias_gamma > 0.0f) {
        ffn_bias += n_routed_experts;  // non-trainable balance bias
      }
    } else {
      ffn_weights = ffn_matrix_count() * ffn_weights_per_matrix * layer_ffn;
      if (mlp_bias) {
        if (ffn_has_gate()) {
          ffn_bias += layer_ffn;  // gate
        }
        ffn_bias += layer_ffn + d_model;  // up и down
      }
    }
    total += attention + ffn_weights + norms + ffn_bias;
    if (uses_hc()) {
      // Два GatedResidual на слой (attention и MLP):
      // hc_norm (hc*d) + down (hc*d x hc_lowrank) + up (hc_lowrank x hc*d)
      // + block_inject (hc*d x hc).
      const int64_t hc_dim = hc_count * d_model;
      total += 2 * (hc_dim + hc_dim * hc_lowrank + hc_lowrank * hc_dim +
                    hc_dim * hc_count);
    }
    if (ple_dim > 0) {
      total += d_model * ple_dim;                // inp_gate
      total += ple_dim * d_model;                // proj
      total += d_model;                          // post_norm
    }
    if (uses_qwen4_ple()) {
      const int64_t ple_index = qwen4_ple_layer_index(layer);
      if (ple_index >= 0) {
        const int64_t ple_dim_eff = qwen4_ple_embed_dim();
        const int64_t head_dim = ngram_head_dim();
        const int64_t padded = qwen4_ple_padded_vocab(ple_index);
        const int64_t hc_dim = hc_count * d_model;
        total += padded * head_dim;              // ngram_embedding.weight
        total += ple_dim_eff * hc_dim;           // key_proj.weight
        total += ple_dim_eff * d_model;          // value_proj.weight
        total += 3 * hc_dim;                     // norm_key/query/conv
        total += hc_dim * ple_conv_kernel_size;  // conv1d.weight
      }
    }
  }
  if (cross_memory_rank > 0) {
    total += 3 * d_model * cross_memory_rank;  // write, query, out
    total += 1;                                // gate scalar
  }
  if (event_memory_rank > 0) {
    total += 4 * d_model * event_memory_rank;  // key, value, query, out
    total += 1;                                // read gate scalar
  }
  if (segment_rank > 0) {
    total += 2 * (d_model + 1);          // fine/coarse boundary Linear(d→1)
    total += 2 * d_model * segment_rank; // down и up low-rank проекции
    total += 1;                          // read gate scalar
  }
  if (phasor_rank > 0) {
    total += 8 * d_model * phasor_rank;  // q/k/v (2r) + out (2r)
    total += 1;                          // read gate scalar
  }
  if (hyper_rank > 0) {
    total += 4 * d_model * hyper_rank;   // hypernet (2r), key (r), up (r)
    total += 1;                          // read gate scalar
  }
  if (branch_count > 0) {
    total += branch_count * d_model * branch_rank;  // проекция в ветви
    total += branch_rank * branch_rank;             // общий branch-mix
    total += branch_rank + 1;                       // арбитр (weight+bias)
    total += branch_rank * d_model;                 // up-проекция
    total += 1;                                     // read gate scalar
  }
  if (register_count > 0) {
    total += d_model * register_rank;  // запись в регистры
    total += d_model * register_count; // гейты выбора регистров
    total += register_rank * d_model;  // чтение из регистров
    total += 1;                        // read gate scalar
  }
  if (uses_hc()) {
    // Финальный hyper_connection_mixer без block_inject; финальной RMSNorm нет.
    const int64_t hc_dim = hc_count * d_model;
    total += hc_dim + hc_dim * hc_lowrank + hc_lowrank * hc_dim;
  } else {
    total += norm_parameter_count();  // финальная нормировка
  }
  if (mtp_depth > 0) {
    total += 2 * d_model;                    // mtp_h_norm, mtp_e_norm
    total += 2 * d_model * d_model;          // mtp_proj (2*d_model -> d_model)
  }
  return total;
}

std::string ModelConfig::to_string() const {
  std::ostringstream oss;
  oss << "vocab=" << vocab_size << " d_model=" << d_model
      << " layers=" << n_layers << " heads=" << n_heads << "/" << n_kv_heads
      << " head_dim=" << head_dim() << " ffn=" << ffn_hidden
      << " ctx=" << max_seq_len;
  oss << " norm=";
  if (norm == NormKind::kLayerNorm) {
    oss << "layer";
  } else if (norm == NormKind::kGemmaRmsNorm) {
    oss << "gemma_rms";
  } else {
    oss << "rms";
  }
  if (sandwich_norm) {
    oss << "/sandwich";
  } else {
    oss << (post_norm ? "/post" : "/pre");
  }
  oss << " pos=";
  if (position == PositionKind::kRope) {
    oss << "rope";
  } else if (position == PositionKind::kLearned) {
    oss << "learned";
  } else {
    oss << "none";
  }
  oss << " ffn_kind=";
  if (ffn == FfnKind::kGeluMlp) {
    oss << "gelu";
  } else if (ffn == FfnKind::kGeGlu) {
    oss << "geglu";
  } else {
    oss << "swiglu";
  }
  if (head_dim_override > 0) {
    oss << " head_dim_override=" << head_dim_override;
  }
  if (scale_embeddings) {
    oss << " emb_scale";
  }
  if (attn_logit_softcapping > 0.0f) {
    oss << " attn_softcap=" << attn_logit_softcapping;
  }
  if (final_logit_softcapping > 0.0f) {
    oss << " logit_softcap=" << final_logit_softcapping;
  }
  if (sliding_window > 0) {
    oss << " window=" << sliding_window << "/";
    if (!layer_sliding.empty() && sliding_window_pattern == 0) {
      oss << "array";
    } else {
      oss << sliding_window_pattern;
    }
  }
  if (rope_local_theta > 0.0f) {
    oss << " rope_local=" << rope_local_theta;
  }
  if (attn_scale_scalar > 0.0f) {
    oss << " attn_scalar=" << attn_scale_scalar;
  }
  if (!layer_head_dim.empty()) {
    oss << " per_layer_head_dim";
  }
  if (!layer_ffn_hidden.empty()) {
    oss << " per_layer_ffn";
  }
  if (shared_kv_layers > 0) {
    oss << " shared_kv=" << shared_kv_layers;
  }
  if (ple_dim > 0) {
    oss << " ple=" << ple_dim;
  }
  if (v_norm) {
    oss << " v_norm";
  }
  if (value_residual) {
    oss << " value_residual";
  }
  if (layer_output_scale) {
    oss << " layer_scale";
  }
  if (!rope_freqs.empty()) {
    oss << " rope_freqs=" << rope_freqs.size();
  }
  if (uses_mla()) {
    oss << " mla_rank=" << mla_kv_rank << " mla_rope=" << mla_rope_dim;
  }
  if (uses_moe()) {
    oss << " moe=" << n_routed_experts << "/top" << top_k_experts
        << "/shared" << n_shared_experts << "(h=" << moe_ffn_hidden << ")";
    if (moe_sigmoid_score) {
      oss << "/sigmoid";
    }
    if (moe_aux_loss_coef > 0.0f) {
      oss << "/aux" << moe_aux_loss_coef;
    }
    if (moe_routed_scale != 1.0f) {
      oss << "/scale" << moe_routed_scale;
    }
    if (moe_balance_bias_gamma > 0.0f) {
      oss << "/bias" << moe_balance_bias_gamma;
    }
    if (moe_shared_sigmoid_gate) {
      oss << "/shared_sigmoid_gate";
    }
    if (moe_norm_topk_prob) {
      oss << "/norm_topk";
    }
    if (shared_expert_hidden > 0) {
      oss << "/shared_h=" << shared_expert_hidden;
    }
    if (moe_aux_loss_global) {
      oss << "/aux_global";
    }
  }
  if (uses_hc()) {
    oss << " hc=" << hc_count << "/lr" << hc_lowrank;
  }
  if (uses_qwen4_ple()) {
    oss << " ple_ngram=" << ngram_size << "x" << heads_per_ngram
        << "/dim" << qwen4_ple_embed_dim() << "/base" << ngram_vocab_size_base
        << "/k" << ple_conv_kernel_size << "/eos" << ple_eos_token_id << "@";
    for (std::size_t i = 0; i < ple_layer_ids.size(); ++i) {
      if (i != 0) {
        oss << ",";
      }
      oss << ple_layer_ids[i];
    }
  }
  if (uses_mtp()) {
    oss << " mtp=" << mtp_depth << "/w" << mtp_loss_weight;
  }
  if (uses_cross_memory()) {
    oss << " xmem=" << cross_memory_rank << "@" << cross_memory_source_layer
        << "->" << cross_memory_target_layer;
  }
  if (uses_event_memory()) {
    oss << " emem=" << event_memory_rank << "@" << event_memory_layer;
  }
  if (uses_segmentation()) {
    oss << " seg=" << segment_rank << "@" << segment_layer;
  }
  if (uses_phasor_attention()) {
    oss << " phasor=" << phasor_rank << "@" << phasor_layer;
  }
  if (uses_context_hypernet()) {
    oss << " hyper=" << hyper_rank << "@" << hyper_layer;
  }
  if (uses_latent_branching()) {
    oss << " branch=" << branch_count << "x" << branch_rank << "@"
        << branch_layer;
  }
  if (uses_register_file()) {
    oss << " reg=" << register_count << "x" << register_rank << "@"
        << register_layer;
  }
  if (!layer_rope_theta.empty()) {
    oss << " layer_rope_theta";
  }
  if (!layer_partial_rope_dim.empty()) {
    oss << " layer_partial_rope";
  }
  if (!layer_kv_sources.empty()) {
    oss << " kv_map";
  }
  if (shared_kv_rank > 0) {
    oss << " shared_kv_rank=" << shared_kv_rank;
  }
  if (qk_norm) {
    oss << " qk_norm";
  }
  if (attention_bias) {
    oss << " attn_bias";
  }
  if (mlp_bias) {
    oss << " mlp_bias";
  }
  if (rope_scaling != RopeScalingKind::kNone) {
    oss << " rope_scaling=";
    if (rope_scaling == RopeScalingKind::kLinear) {
      oss << "linear";
    } else if (rope_scaling == RopeScalingKind::kYarn) {
      oss << "yarn";
    } else {
      oss << "llama3";
    }
    oss << ":" << rope_scaling_factor;
  }
  if (has_qwen35_features()) {
    oss << " qwen35 interval=" << full_attention_interval
        << " linear=(" << linear_num_key_heads << "x" << linear_key_head_dim
        << "," << linear_num_value_heads << "x" << linear_value_head_dim
        << ",k" << linear_conv_kernel << ")"
        << " partial_rope=" << partial_rope_dim;
    if (attn_output_gate) {
      oss << " attn_gate";
    }
    if (linear_output_gate == OutputGateAct::kSigmoid) {
      oss << " linear_gate=sigmoid";
    }
  }
  if (z_loss_coef > 0.0f) {
    oss << " z_loss=" << z_loss_coef;
  }
  if (dropout > 0.0f) {
    oss << " dropout=" << dropout;
  }
  oss << (tie_embeddings ? " tied" : " untied");
  if (embedding_rank > 0) {
    oss << " emb_rank=" << embedding_rank;
  }
  oss << " params=" << parameter_count();
  return oss.str();
}

ModelConfig ModelConfig::ablation() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 96;
  config.n_layers = 3;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 256;
  config.validate();
  return config;
}

ModelConfig ModelConfig::nano() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 352;
  config.validate();
  return config;
}

ModelConfig ModelConfig::bare() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 6;
  config.n_heads = 4;
  config.n_kv_heads = 4;
  config.max_seq_len = 64;
  config.ffn_hidden = 438;
  config.validate();
  return config;
}

ModelConfig ModelConfig::gemma4_par(int64_t width_scale, int64_t local_ffn) {
  LLM_CHECK_MSG(width_scale >= 1, "gemma4_par: width_scale должен быть >= 1");
  LLM_CHECK_MSG(local_ffn >= 1, "gemma4_par: local_ffn должен быть >= 1");
  ModelConfig config = gemma4();
  config.d_model = 128 * width_scale;
  config.head_dim_override = 64 * width_scale;
  // Локальные слои — голова 32, глобальные — 64 (умножаются на width_scale);
  // FFN глобальных вдвое шире.
  config.layer_head_dim.assign(10, 32 * width_scale);
  config.layer_ffn_hidden.assign(10, 0);
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const bool global = !config.layer_is_sliding(layer);
    config.layer_ffn_hidden[static_cast<std::size_t>(layer)] =
        global ? 2 * local_ffn : local_ffn;
    if (global) {
      config.layer_head_dim[static_cast<std::size_t>(layer)] = 64 * width_scale;
    }
  }
  config.ffn_hidden = local_ffn;
  // Частичный RoPE глобальных слоёв: первая четверть пар (длина головы / 2).
  config.rope_freqs.assign(static_cast<std::size_t>(32 * width_scale), 1.0e30f);
  for (int64_t i = 0; i < 8 * width_scale; ++i) {
    config.rope_freqs[static_cast<std::size_t>(i)] = 1.0f;
  }
  config.validate();
  return config;
}

ModelConfig ModelConfig::tiny() {
  ModelConfig config;
  config.vocab_size = 4096;
  config.d_model = 256;
  config.n_layers = 4;
  config.n_heads = 8;
  config.n_kv_heads = 2;
  config.max_seq_len = 128;
  config.ffn_hidden = 704;
  config.validate();
  return config;
}

ModelConfig ModelConfig::small() {
  ModelConfig config;
  config.vocab_size = 8192;
  config.d_model = 384;
  config.n_layers = 6;
  config.n_heads = 6;
  config.n_kv_heads = 2;
  config.max_seq_len = 256;
  config.ffn_hidden = 1024;
  config.validate();
  return config;
}

ModelConfig ModelConfig::gemma1() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 352;
  config.norm = NormKind::kGemmaRmsNorm;
  config.ffn = FfnKind::kGeGlu;
  config.scale_embeddings = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::gemma2() {
  ModelConfig config = gemma1();
  config.sandwich_norm = true;
  config.attn_logit_softcapping = 50.0f;
  config.final_logit_softcapping = 30.0f;
  config.sliding_window = 32;
  config.sliding_window_pattern = 2;
  // В Gemma 2 масштаб оценок задаётся query_pre_attn_scalar, а не
  // размерностью головы; для учебного пресета берём саму размерность.
  config.attn_scale_scalar = static_cast<float>(config.head_dim());
  config.validate();
  return config;
}

ModelConfig ModelConfig::gemma3() {
  ModelConfig config = gemma2();
  // Размерность головы отдельно от d_model / n_heads — как у настоящих
  // Gemma 3. Слоёв шесть, чтобы в пресет попал и глобальный слой (номер 5),
  // и пять локальных со скользящим окном.
  config.n_layers = 6;
  config.head_dim_override = 64;
  config.qk_norm = true;
  // В Gemma 3 мягких ограничений логитов нет — вместо них QK-норма.
  config.attn_logit_softcapping = 0.0f;
  config.final_logit_softcapping = 0.0f;
  config.rope_theta = 1000000.0f;
  config.rope_local_theta = 10000.0f;
  config.sliding_window_pattern = 6;
  config.attn_scale_scalar = static_cast<float>(config.head_dim());
  config.validate();
  return config;
}

ModelConfig ModelConfig::gemma4() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 64;
  // Слоёв десять, чтобы дважды уложился шаблон [локальный×4, глобальный] и
  // вторая половина слоёв переиспользовала KV первой (shared KV).
  config.n_layers = 10;
  config.n_heads = 4;
  config.n_kv_heads = 1;
  config.max_seq_len = 64;
  config.ffn_hidden = 128;
  // У Gemma 4 обычный RMSNorm с весом, без (1+w).
  config.norm = NormKind::kRmsNorm;
  config.ffn = FfnKind::kGeGlu;
  config.scale_embeddings = true;
  config.sandwich_norm = true;
  config.qk_norm = true;
  config.attn_logit_softcapping = 0.0f;
  config.final_logit_softcapping = 30.0f;
  config.sliding_window = 16;
  config.sliding_window_pattern = 5;
  config.rope_theta = 1000000.0f;
  config.rope_local_theta = 10000.0f;
  // Gemma 4: масштаб внимания 1.0.
  config.attn_scale_scalar = 1.0f;
  // Глобальные слои — 32, локальные — 16.
  config.head_dim_override = 32;
  config.v_norm = true;
  config.layer_output_scale = true;
  // 32, а не 16: при экспорте в q8_0/q4_0 входная размерность матриц PLE
  // обязана делиться на 32 (как и у всех квантуемых слоёв).
  config.ple_dim = 32;
  config.shared_kv_layers = 5;
  config.layer_head_dim.assign(10, 16);
  config.layer_ffn_hidden.assign(10, 128);
  config.layer_sliding.assign(10, 1);
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const bool global = ((layer + 1) % config.sliding_window_pattern) == 0;
    config.layer_sliding[static_cast<std::size_t>(layer)] = global ? 0 : 1;
    if (global) {
      config.layer_head_dim[static_cast<std::size_t>(layer)] = 32;
      config.layer_ffn_hidden[static_cast<std::size_t>(layer)] = 256;
    }
  }
  // Частичный RoPE: у глобальных слоёв поворачивается первая четверть пар.
  config.rope_freqs.assign(16, 1.0e30f);
  for (int i = 0; i < 4; ++i) {
    config.rope_freqs[static_cast<std::size_t>(i)] = 1.0f;
  }
  config.validate();
  return config;
}

ModelConfig ModelConfig::qwen3() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 64;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 128;
  config.rope_theta = 1000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = NormKind::kRmsNorm;
  config.position = PositionKind::kRope;
  config.ffn = FfnKind::kSwiGlu;
  config.post_norm = false;
  config.qk_norm = true;
  config.z_loss_coef = 0.0f;
  config.dropout = 0.0f;
  config.tie_embeddings = true;
  // Как у Qwen3: размерность головы не обязана совпадать с d_model / n_heads
  // (у Qwen3-0.6B d_model=1024, голов 16, а head_dim=128).
  config.head_dim_override = 32;
  config.validate();
  return config;
}

ModelConfig ModelConfig::qwen2() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 64;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 128;
  config.rope_theta = 1000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = NormKind::kRmsNorm;
  config.position = PositionKind::kRope;
  config.ffn = FfnKind::kSwiGlu;
  config.post_norm = false;
  config.qk_norm = false;
  config.attention_bias = true;
  config.z_loss_coef = 0.0f;
  config.dropout = 0.0f;
  config.tie_embeddings = true;
  // У Qwen2 нет QK-нормы и отдельного head_dim: он равен d_model / n_heads.
  config.validate();
  return config;
}

ModelConfig ModelConfig::qwen35() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 64;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 128;
  config.rope_theta = 10000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = NormKind::kRmsNorm;
  config.position = PositionKind::kRope;
  config.ffn = FfnKind::kSwiGlu;
  config.post_norm = false;
  config.qk_norm = true;
  config.attention_bias = false;
  config.z_loss_coef = 0.0f;
  config.dropout = 0.0f;
  config.tie_embeddings = true;
  config.head_dim_override = 32;
  // Как у Qwen3.5-0.8B: три linear_attention-слоя и каждый четвёртый —
  // полное внимание; partial RoPE — четверть размерности головы.
  config.full_attention_interval = 4;
  config.layer_linear_attention = {1, 1, 1, 0};
  config.linear_conv_kernel = 4;
  config.linear_key_head_dim = 16;
  config.linear_value_head_dim = 16;
  config.linear_num_key_heads = 2;
  config.linear_num_value_heads = 2;
  config.partial_rope_dim = 8;
  config.attn_output_gate = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::qwen4() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  // В MoE-режиме dense-FFN не используется (параметр нужен для формы).
  config.ffn_hidden = 128;
  config.rope_theta = 10000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = NormKind::kGemmaRmsNorm;
  config.position = PositionKind::kRope;
  config.ffn = FfnKind::kSwiGlu;
  config.post_norm = false;
  config.qk_norm = true;
  config.attention_bias = false;
  config.z_loss_coef = 0.0f;
  config.dropout = 0.0f;
  // Qwen4: separate lm_head (tie_word_embeddings=false).
  config.tie_embeddings = false;
  config.head_dim_override = 32;
  // Как у Qwen4: 3 linear_attention-слоя и каждый четвёртый — full attention;
  // partial RoPE — четверть размерности головы (8 из 32).
  config.full_attention_interval = 4;
  config.layer_linear_attention = {1, 1, 1, 0};
  config.linear_conv_kernel = 4;
  config.linear_key_head_dim = 16;
  config.linear_value_head_dim = 16;
  config.linear_num_key_heads = 4;
  config.linear_num_value_heads = 8;
  config.partial_rope_dim = 8;
  config.attn_output_gate = true;
  config.linear_output_gate = OutputGateAct::kSigmoid;
  // MoE: softmax top-2 из 4 routed, один shared-эксперт с sigmoid-гейтом,
  // aux-loss 0.001 (глобальный), norm_topk_prob, routed_scale=1, без bias.
  config.n_routed_experts = 4;
  config.top_k_experts = 2;
  config.n_shared_experts = 1;
  config.moe_ffn_hidden = 32;
  config.shared_expert_hidden = 32;
  config.moe_sigmoid_score = false;
  config.moe_aux_loss_coef = 0.001f;
  config.moe_routed_scale = 1.0f;
  config.moe_balance_bias_gamma = 0.0f;
  config.moe_shared_sigmoid_gate = true;
  config.moe_norm_topk_prob = true;
  config.moe_aux_loss_global = true;
  // Gated Residual / hyper-connections: hc=4, rank = d/8 = 16.
  config.hc_count = 4;
  config.hc_lowrank = 16;
  // PLE / hashed n-gram на слое 2 (1-based -> 0-based индекс 1, GDN).
  // Таблица: padded_vocab(62 464) * head_dim_per_ngram(8) = 499 712.
  config.ple_layer_ids = {2};
  config.ple_embed_dim = 128;
  config.ple_conv_kernel_size = 4;
  config.ngram_size = 3;
  config.heads_per_ngram = 8;
  config.ngram_vocab_size_base = 3804;
  config.ngram_vocab_divisor = 512;
  config.ple_seed = 1234;
  config.ple_eos_token_id = 257;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera() {
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 64;
  config.n_layers = 4;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 128;
  config.rope_theta = 1000000.0f;
  config.norm_eps = 1e-6f;
  config.norm = NormKind::kRmsNorm;
  config.position = PositionKind::kRope;
  config.ffn = FfnKind::kSwiGlu;
  config.post_norm = false;
  config.qk_norm = true;
  config.attention_bias = false;
  config.mlp_bias = false;
  config.head_dim_override = 32;
  // Эксперимент 01_vnorm_off (5 сидов) показал: v_norm=true отнимает ~0.093
  // ната у базовой Tessera. См. results/tessera_progress/01_vnorm_off/.
  config.v_norm = false;
  config.tie_embeddings = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_long() {
  ModelConfig config = tessera();
  // Шесть слоёв: пять локальных со скользящим окном и один глобальный.
  config.n_layers = 6;
  config.sliding_window = 16;
  config.layer_sliding = {1, 1, 1, 1, 1, 0};
  config.layer_rope_theta.assign(6, 10000.0f);
  config.layer_rope_theta[5] = 1000000.0f;
  // У глобального слоя частичный RoPE: первая четверть головы.
  config.layer_partial_rope_dim.assign(6, 0);
  config.layer_partial_rope_dim[5] = 8;
  config.layer_output_scale = true;
  // По итогам 08_long_sandwich сэндвич-нормы дают −0.0712 ната на long;
  // это текущий компактный champion (362 438 параметров).
  config.sandwich_norm = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_hybrid() {
  ModelConfig config = tessera();
  // В гибридном пресете полное внимание требует QK-норму и не использует
  // V-норму (условия существующего Qwen3.5-валидатора).
  config.v_norm = false;
  // (теперь это же значение унаследовано и от базовой tessera).
  config.full_attention_interval = 4;
  config.layer_linear_attention = {1, 1, 1, 0};
  config.linear_conv_kernel = 4;
  config.linear_key_head_dim = 16;
  config.linear_value_head_dim = 16;
  config.linear_num_key_heads = 2;
  config.linear_num_value_heads = 2;
  config.partial_rope_dim = 8;
  config.attn_output_gate = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_shared() {
  ModelConfig config = tessera();
  config.n_layers = 6;
  // Слои 0 и 1 хранят собственные K/V; 2–3 читают KV слоя 0, 4–5 — слоя 1.
  config.layer_kv_sources = {-1, -1, 0, 0, 1, 1};
  config.shared_kv_rank = 4;
  // 09_shared_sandwich: сэндвич-нормы дают −0.0280 ната на shared-ветке.
  config.sandwich_norm = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_wide() {
  // 11_wide_long_sandwich: wide-версия компактного champion (long + sandwich).
  ModelConfig config = tessera_long();
  config.d_model = 128;
  config.ffn_hidden = 352;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_wide_hd64() {
  // 12_wide_long_hd64: параметрический паритет с gemma3 (1 535 878 против
  // 1 535 872 параметров; разница +6 — layer_output_scale в 6 слоях).
  ModelConfig config = tessera_wide();
  config.head_dim_override = 64;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_8l_wide_hd64() {
  // 8 слоёв при том же бюджете ~1.536M: ffn_hidden=200, 7 локальных слоёв
  // окна 16 + 1 глобальный с partial RoPE 8 и theta=1e6 (как в wide_hd64).
  ModelConfig config = tessera_wide_hd64();
  config.n_layers = 8;
  config.layer_sliding = {1, 1, 1, 1, 1, 1, 1, 0};
  config.layer_rope_theta.assign(8, 10000.0f);
  config.layer_rope_theta[7] = 1000000.0f;
  config.layer_partial_rope_dim.assign(8, 0);
  config.layer_partial_rope_dim[7] = 8;
  config.ffn_hidden = 200;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_4l_wide_hd64() {
  // 4 слоя при том же бюджете ~1.536M: ffn_hidden=657, 3 локальных слоя
  // окна 16 + 1 глобальный с partial RoPE 8 и theta=1e6.
  ModelConfig config = tessera_wide_hd64();
  config.n_layers = 4;
  config.layer_sliding = {1, 1, 1, 0};
  config.layer_rope_theta.assign(4, 10000.0f);
  config.layer_rope_theta[3] = 1000000.0f;
  config.layer_partial_rope_dim.assign(4, 0);
  config.layer_partial_rope_dim[3] = 8;
  config.ffn_hidden = 657;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_wide_shared() {
  // Wide-версия shared-KV: собственные K/V у локальных слоёв 0 и 1 и
  // глобального слоя 5; слои 2–3 читают KV слоя 0, слой 4 — KV слоя 1
  // (shared-слой обязан совпадать по sliding-типу с источником).
  // Low-rank поправка rank=4; экономия на K/V уходит в FFN (ffn_hidden=393).
  ModelConfig config = tessera_wide_hd64();
  config.layer_kv_sources = {-1, -1, 0, 0, 1, -1};
  config.shared_kv_rank = 4;
  config.ffn_hidden = 393;
  config.validate();
  return config;
}

ModelConfig ModelConfig::tessera_wide_hybrid() {
  // Wide-версия гибрида Gated DeltaNet + полное внимание (3:1): 8 слоёв,
  // 6 GDN + 2 full attention (слои 3 и 7), d_model=128, head_dim=64.
  ModelConfig config = tessera_hybrid();
  config.d_model = 128;
  config.n_layers = 8;
  config.head_dim_override = 64;
  config.layer_linear_attention = {1, 1, 1, 0, 1, 1, 1, 0};
  config.ffn_hidden = 329;
  config.validate();
  return config;
}

ModelConfig ModelConfig::deepseek_mla() {
  // DeepSeek MLA без MoE: латент K/V ранга 16 + decoupled RoPE-часть 16;
  // nope-размерность головы 64, 4 головы. По бюджету ~1.536M — паритет с
  // gemma3/tessera_wide_hd64 (ffn_hidden=385 подобран под это).
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 6;
  config.n_heads = 4;
  config.n_kv_heads = 4;  // MLA восстанавливает K/V на все головы
  config.max_seq_len = 64;
  config.ffn_hidden = 385;
  config.norm = NormKind::kRmsNorm;
  config.ffn = FfnKind::kSwiGlu;
  config.position = PositionKind::kRope;
  config.rope_theta = 10000.0f;
  config.head_dim_override = 64;
  config.mla_kv_rank = 16;
  config.mla_rope_dim = 16;
  config.tie_embeddings = true;
  config.validate();
  return config;
}

ModelConfig ModelConfig::deepseek_v2() {
  // DeepSeek-V2-стиль: MLA + fine-grained MoE (8 routed top-2 + 2 shared),
  // softmax-скоринг и aux-loss балансировка. ~1.531M параметров total.
  ModelConfig config = deepseek_mla();
  config.n_routed_experts = 8;
  config.top_k_experts = 2;
  config.n_shared_experts = 2;
  config.moe_ffn_hidden = 38;
  config.ffn_hidden = 38;  // dense FFN не используется при MoE
  config.moe_sigmoid_score = false;
  config.moe_aux_loss_coef = 0.01f;
  config.moe_routed_scale = 1.0f;
  config.validate();
  return config;
}

ModelConfig ModelConfig::deepseek_v3() {
  // DeepSeek-V3-стиль: MLA + fine-grained MoE (8 routed top-2 + 1 shared),
  // sigmoid-скоринг и routed_scale=2.5. ~1.526M параметров total (MTP будет
  // добавлен отдельным этапом).
  ModelConfig config = deepseek_mla();
  config.n_routed_experts = 8;
  config.top_k_experts = 2;
  config.n_shared_experts = 1;
  config.moe_ffn_hidden = 41;
  config.ffn_hidden = 41;  // dense FFN не используется при MoE
  config.moe_sigmoid_score = true;
  config.moe_aux_loss_coef = 0.0f;
  config.moe_routed_scale = 2.5f;
  config.moe_balance_bias_gamma = 0.001f;
  config.mtp_depth = 1;
  config.mtp_loss_weight = 0.3f;
  config.validate();
  return config;
}

ModelConfig ModelConfig::mistral_dense() {
  // Mistral 7B-style dense: SwiGLU, RMSNorm, RoPE theta=10000, GQA 4/2,
  // без bias/QK-нормы, untied embeddings (lm_head). Бюджет ~1.536M:
  // ffn_hidden=296 даёт 1 535 616 параметров (паритет с gemma3 1 535 872).
  // Sliding-window 4096 у Mistral 7B на ctx=64 не срабатывает, поэтому
  // обучение идёт на полном внимании.
  ModelConfig config;
  config.vocab_size = 1024;
  config.d_model = 128;
  config.n_layers = 6;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 64;
  config.ffn_hidden = 296;
  config.norm = NormKind::kRmsNorm;
  config.ffn = FfnKind::kSwiGlu;
  config.position = PositionKind::kRope;
  config.rope_theta = 10000.0f;
  config.norm_eps = 1e-5f;
  config.head_dim_override = 64;
  config.attention_bias = false;
  config.mlp_bias = false;
  config.qk_norm = false;
  config.tie_embeddings = false;
  config.validate();
  return config;
}

ModelConfig ModelConfig::mistral_dense_tied() {
  // Tied-вариант Mistral dense: общая таблица входа/lm_head и
  // ffn_hidden=353 — ровно 1 535 872 параметра (паритет с gemma3).
  ModelConfig config = mistral_dense();
  config.tie_embeddings = true;
  config.ffn_hidden = 353;
  config.validate();
  return config;
}

std::vector<float> ModelConfig::rope_scaling_divisors() const {
  if (rope_scaling == RopeScalingKind::kNone) {
    return std::vector<float>();
  }
  const int64_t dim = head_dim();
  const int64_t pairs = dim / 2;
  std::vector<float> out(static_cast<std::size_t>(pairs), 1.0f);
  if (pairs <= 0) {
    return out;
  }
  const double kPi = 3.14159265358979323846;
  const double base = static_cast<double>(rope_theta);
  for (int64_t pair = 0; pair < pairs; ++pair) {
    const double base_freq =
        std::pow(base, -2.0 * static_cast<double>(pair) /
                           static_cast<double>(dim));
    double scaled = base_freq;
    if (rope_scaling == RopeScalingKind::kLinear) {
      scaled = base_freq / static_cast<double>(rope_scaling_factor);
    } else if (rope_scaling == RopeScalingKind::kLlama3) {
      const double wavelen = 2.0 * kPi / base_freq;
      const double old = static_cast<double>(rope_scaling_original_max);
      const double low_wavelen =
          old / static_cast<double>(rope_low_freq_factor);
      const double high_wavelen =
          old / static_cast<double>(rope_high_freq_factor);
      if (wavelen > low_wavelen) {
        scaled = base_freq / static_cast<double>(rope_scaling_factor);
      } else if (wavelen >= high_wavelen) {
        const double smooth =
            (old / wavelen - static_cast<double>(rope_low_freq_factor)) /
            (static_cast<double>(rope_high_freq_factor) -
             static_cast<double>(rope_low_freq_factor));
        scaled = (1.0 - smooth) *
                     base_freq / static_cast<double>(rope_scaling_factor) +
                 smooth * base_freq;
      }
    } else if (rope_scaling == RopeScalingKind::kYarn) {
      // Формула transformers: _compute_yarn_parameters (truncate=true).
      const double d = static_cast<double>(dim);
      const double max_pos = static_cast<double>(rope_scaling_original_max);
      const auto find_dim = [&](double rotations) {
        return d * std::log(max_pos / (rotations * 2.0 * kPi)) /
               (2.0 * std::log(base));
      };
      double low = std::floor(find_dim(static_cast<double>(rope_beta_fast)));
      double high = std::ceil(find_dim(static_cast<double>(rope_beta_slow)));
      if (low < 0.0) {
        low = 0.0;
      }
      if (high > d - 1.0) {
        high = d - 1.0;
      }
      double denominator = high - low;
      if (denominator == 0.0) {
        denominator += 0.001;
      }
      double ramp = (static_cast<double>(pair) - low) / denominator;
      if (ramp < 0.0) {
        ramp = 0.0;
      }
      if (ramp > 1.0) {
        ramp = 1.0;
      }
      const double interpolation =
          base_freq / static_cast<double>(rope_scaling_factor);
      scaled = interpolation * ramp + base_freq * (1.0 - ramp);
    }
    if (base_freq > 0.0 && scaled > 0.0) {
      out[static_cast<std::size_t>(pair)] =
          static_cast<float>(base_freq / scaled);
    }
  }
  return out;
}

bool operator==(const ModelConfig& lhs, const ModelConfig& rhs) {
  return lhs.vocab_size == rhs.vocab_size && lhs.d_model == rhs.d_model &&
         lhs.n_layers == rhs.n_layers && lhs.n_heads == rhs.n_heads &&
         lhs.n_kv_heads == rhs.n_kv_heads &&
         lhs.max_seq_len == rhs.max_seq_len &&
         lhs.ffn_hidden == rhs.ffn_hidden && lhs.rope_theta == rhs.rope_theta &&
         lhs.norm_eps == rhs.norm_eps && lhs.init_std == rhs.init_std &&
         lhs.tie_embeddings == rhs.tie_embeddings &&
          lhs.embedding_rank == rhs.embedding_rank && lhs.norm == rhs.norm &&
         lhs.position == rhs.position && lhs.ffn == rhs.ffn &&
         lhs.post_norm == rhs.post_norm && lhs.qk_norm == rhs.qk_norm &&
         lhs.attention_bias == rhs.attention_bias &&
         lhs.mlp_bias == rhs.mlp_bias &&
         lhs.z_loss_coef == rhs.z_loss_coef && lhs.dropout == rhs.dropout &&
         lhs.head_dim_override == rhs.head_dim_override &&
         lhs.scale_embeddings == rhs.scale_embeddings &&
         lhs.sandwich_norm == rhs.sandwich_norm &&
         lhs.attn_logit_softcapping == rhs.attn_logit_softcapping &&
         lhs.final_logit_softcapping == rhs.final_logit_softcapping &&
         lhs.sliding_window == rhs.sliding_window &&
         lhs.sliding_window_pattern == rhs.sliding_window_pattern &&
         lhs.rope_local_theta == rhs.rope_local_theta &&
         lhs.attn_scale_scalar == rhs.attn_scale_scalar &&
          lhs.layer_head_dim == rhs.layer_head_dim &&
          lhs.layer_ffn_hidden == rhs.layer_ffn_hidden &&
          lhs.layer_sliding == rhs.layer_sliding &&
          lhs.shared_kv_layers == rhs.shared_kv_layers &&
          lhs.ple_dim == rhs.ple_dim && lhs.v_norm == rhs.v_norm &&
          lhs.layer_output_scale == rhs.layer_output_scale &&
          lhs.rope_freqs == rhs.rope_freqs &&
          lhs.layer_rope_theta == rhs.layer_rope_theta &&
          lhs.layer_partial_rope_dim == rhs.layer_partial_rope_dim &&
          lhs.layer_kv_sources == rhs.layer_kv_sources &&
          lhs.shared_kv_rank == rhs.shared_kv_rank &&
          lhs.rope_scaling == rhs.rope_scaling &&
          lhs.rope_scaling_factor == rhs.rope_scaling_factor &&
          lhs.rope_scaling_original_max == rhs.rope_scaling_original_max &&
          lhs.rope_beta_fast == rhs.rope_beta_fast &&
          lhs.rope_beta_slow == rhs.rope_beta_slow &&
          lhs.rope_low_freq_factor == rhs.rope_low_freq_factor &&
          lhs.rope_high_freq_factor == rhs.rope_high_freq_factor &&
          lhs.rope_attention_factor == rhs.rope_attention_factor &&
          lhs.full_attention_interval == rhs.full_attention_interval &&
          lhs.layer_linear_attention == rhs.layer_linear_attention &&
          lhs.linear_conv_kernel == rhs.linear_conv_kernel &&
          lhs.linear_key_head_dim == rhs.linear_key_head_dim &&
          lhs.linear_value_head_dim == rhs.linear_value_head_dim &&
          lhs.linear_num_key_heads == rhs.linear_num_key_heads &&
          lhs.linear_num_value_heads == rhs.linear_num_value_heads &&
          lhs.partial_rope_dim == rhs.partial_rope_dim &&
          lhs.attn_output_gate == rhs.attn_output_gate &&
          lhs.value_residual == rhs.value_residual &&
          lhs.mla_kv_rank == rhs.mla_kv_rank &&
          lhs.mla_rope_dim == rhs.mla_rope_dim &&
          lhs.n_routed_experts == rhs.n_routed_experts &&
          lhs.top_k_experts == rhs.top_k_experts &&
          lhs.n_shared_experts == rhs.n_shared_experts &&
          lhs.moe_ffn_hidden == rhs.moe_ffn_hidden &&
          lhs.moe_sigmoid_score == rhs.moe_sigmoid_score &&
          lhs.moe_aux_loss_coef == rhs.moe_aux_loss_coef &&
          lhs.moe_routed_scale == rhs.moe_routed_scale &&
          lhs.moe_balance_bias_gamma == rhs.moe_balance_bias_gamma &&
          lhs.moe_shared_sigmoid_gate == rhs.moe_shared_sigmoid_gate &&
          lhs.moe_norm_topk_prob == rhs.moe_norm_topk_prob &&
          lhs.shared_expert_hidden == rhs.shared_expert_hidden &&
          lhs.moe_aux_loss_global == rhs.moe_aux_loss_global &&
          lhs.linear_output_gate == rhs.linear_output_gate &&
          lhs.hc_count == rhs.hc_count &&
          lhs.hc_lowrank == rhs.hc_lowrank &&
          lhs.ple_layer_ids == rhs.ple_layer_ids &&
          lhs.ple_embed_dim == rhs.ple_embed_dim &&
          lhs.ple_conv_kernel_size == rhs.ple_conv_kernel_size &&
          lhs.ngram_size == rhs.ngram_size &&
          lhs.heads_per_ngram == rhs.heads_per_ngram &&
          lhs.ngram_vocab_size_base == rhs.ngram_vocab_size_base &&
          lhs.ngram_vocab_divisor == rhs.ngram_vocab_divisor &&
          lhs.ple_seed == rhs.ple_seed &&
          lhs.ple_eos_token_id == rhs.ple_eos_token_id &&
          lhs.mtp_depth == rhs.mtp_depth &&
          lhs.mtp_loss_weight == rhs.mtp_loss_weight &&
          lhs.cross_memory_rank == rhs.cross_memory_rank &&
          lhs.cross_memory_source_layer == rhs.cross_memory_source_layer &&
          lhs.cross_memory_target_layer == rhs.cross_memory_target_layer &&
          lhs.event_memory_rank == rhs.event_memory_rank &&
          lhs.event_memory_layer == rhs.event_memory_layer &&
          lhs.segment_rank == rhs.segment_rank &&
          lhs.segment_layer == rhs.segment_layer &&
          lhs.phasor_rank == rhs.phasor_rank &&
          lhs.phasor_layer == rhs.phasor_layer &&
          lhs.hyper_rank == rhs.hyper_rank &&
          lhs.hyper_layer == rhs.hyper_layer &&
          lhs.branch_count == rhs.branch_count &&
          lhs.branch_rank == rhs.branch_rank &&
          lhs.branch_layer == rhs.branch_layer &&
          lhs.register_count == rhs.register_count &&
          lhs.register_rank == rhs.register_rank &&
          lhs.register_layer == rhs.register_layer;
}

bool operator!=(const ModelConfig& lhs, const ModelConfig& rhs) {
  return !(lhs == rhs);
}

namespace {

std::string trim_copy(const std::string& text) {
  std::size_t first = 0;
  while (first < text.size() &&
         std::isspace(static_cast<unsigned char>(text[first])) != 0) {
    ++first;
  }
  std::size_t last = text.size();
  while (last > first &&
         std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
    --last;
  }
  return text.substr(first, last - first);
}

std::string lower_copy(std::string text) {
  for (std::size_t i = 0; i < text.size(); ++i) {
    text[i] = static_cast<char>(
        std::tolower(static_cast<unsigned char>(text[i])));
  }
  return text;
}

bool parse_override_bool(const std::string& key, const std::string& text) {
  const std::string value = lower_copy(trim_copy(text));
  if (value == "true" || value == "1" || value == "yes" || value == "on") {
    return true;
  }
  if (value == "false" || value == "0" || value == "no" || value == "off") {
    return false;
  }
  LLM_CHECK_MSG(false, "ожидается true/false для " << key << ", получено '"
                                                   << text << "'");
  return false;
}

int64_t parse_override_int(const std::string& key, const std::string& text) {
  const std::string value = trim_copy(text);
  if (value.empty()) {
    LLM_CHECK_MSG(false, "пустое значение для " << key);
  }
  errno = 0;
  char* end = nullptr;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  LLM_CHECK_MSG(errno == 0 && end != value.c_str() && *end == '\0',
                "ожидается целое для " << key << ", получено '" << text << "'");
  return static_cast<int64_t>(parsed);
}

float parse_override_float(const std::string& key, const std::string& text) {
  const std::string value = trim_copy(text);
  if (value.empty()) {
    LLM_CHECK_MSG(false, "пустое значение для " << key);
  }
  errno = 0;
  char* end = nullptr;
  const double parsed = std::strtod(value.c_str(), &end);
  LLM_CHECK_MSG(errno == 0 && end != value.c_str() && *end == '\0' &&
                    std::isfinite(parsed),
                "ожидается число для " << key << ", получено '" << text << "'");
  return static_cast<float>(parsed);
}

// Производные эксперименты Tessera задаются через
//   <пресет>:key=value[,key=value...]
// — например, "tessera:v_norm=false". Полный набор переопределений
// ограничен скалярными полями ModelConfig; массивы (shared-карты, окна по
// слоям и т.п.) по-прежнему задаются только именованными пресетами.
// global_theta и global_rope_dim относятся только к глобальным слоям (без
// скользящего окна): у них своё основание RoPE и частичный RoPE, как у
// глобального слоя Gemma 3 и Qwen3-Next. Локальные слои сохраняют прежнее
// правило (rope_local_theta или rope_theta; полный RoPE).
void apply_global_layer_overrides(ModelConfig* config, bool has_theta,
                                  float theta, bool has_rope_dim,
                                  int64_t rope_dim) {
  if (!has_theta && !has_rope_dim) {
    return;
  }
  if (has_theta) {
    LLM_CHECK_MSG(theta > 0.0f, "global_theta должен быть положительным");
    config->layer_rope_theta.assign(
        static_cast<std::size_t>(config->n_layers), 0.0f);
  }
  if (has_rope_dim) {
    config->layer_partial_rope_dim.assign(
        static_cast<std::size_t>(config->n_layers), 0);
  }
  for (int64_t layer = 0; layer < config->n_layers; ++layer) {
    if (config->layer_is_sliding(layer)) {
      continue;
    }
    if (has_theta) {
      config->layer_rope_theta[static_cast<std::size_t>(layer)] = theta;
    }
    if (has_rope_dim) {
      config->layer_partial_rope_dim[static_cast<std::size_t>(layer)] =
          rope_dim;
    }
  }
}

void apply_config_override(ModelConfig* config, const std::string& key,
                           const std::string& value) {
  if (key == "v_norm") {
    config->v_norm = parse_override_bool(key, value);
  } else if (key == "qk_norm") {
    config->qk_norm = parse_override_bool(key, value);
  } else if (key == "sandwich_norm") {
    config->sandwich_norm = parse_override_bool(key, value);
  } else if (key == "post_norm") {
    config->post_norm = parse_override_bool(key, value);
  } else if (key == "tie_embeddings") {
    config->tie_embeddings = parse_override_bool(key, value);
  } else if (key == "attention_bias") {
    config->attention_bias = parse_override_bool(key, value);
  } else if (key == "mlp_bias") {
    config->mlp_bias = parse_override_bool(key, value);
  } else if (key == "scale_embeddings") {
    config->scale_embeddings = parse_override_bool(key, value);
  } else if (key == "layer_output_scale") {
    config->layer_output_scale = parse_override_bool(key, value);
  } else if (key == "value_residual") {
    config->value_residual = parse_override_bool(key, value);
  } else if (key == "attn_output_gate") {
    config->attn_output_gate = parse_override_bool(key, value);
  } else if (key == "rope_theta") {
    config->rope_theta = parse_override_float(key, value);
  } else if (key == "rope_local_theta") {
    config->rope_local_theta = parse_override_float(key, value);
  } else if (key == "norm_eps") {
    config->norm_eps = parse_override_float(key, value);
  } else if (key == "init_std") {
    config->init_std = parse_override_float(key, value);
  } else if (key == "dropout") {
    config->dropout = parse_override_float(key, value);
  } else if (key == "z_loss_coef") {
    config->z_loss_coef = parse_override_float(key, value);
  } else if (key == "attn_logit_softcapping") {
    config->attn_logit_softcapping = parse_override_float(key, value);
  } else if (key == "final_logit_softcapping") {
    config->final_logit_softcapping = parse_override_float(key, value);
  } else if (key == "attn_scale_scalar") {
    config->attn_scale_scalar = parse_override_float(key, value);
  } else if (key == "vocab_size") {
    config->vocab_size = parse_override_int(key, value);
  } else if (key == "d_model") {
    config->d_model = parse_override_int(key, value);
  } else if (key == "n_layers") {
    config->n_layers = parse_override_int(key, value);
  } else if (key == "n_heads") {
    config->n_heads = parse_override_int(key, value);
  } else if (key == "n_kv_heads") {
    config->n_kv_heads = parse_override_int(key, value);
  } else if (key == "max_seq_len") {
    config->max_seq_len = parse_override_int(key, value);
  } else if (key == "ffn_hidden") {
    config->ffn_hidden = parse_override_int(key, value);
  } else if (key == "head_dim_override") {
    config->head_dim_override = parse_override_int(key, value);
  } else if (key == "sliding_window") {
    config->sliding_window = parse_override_int(key, value);
  } else if (key == "sliding_window_pattern") {
    config->sliding_window_pattern = parse_override_int(key, value);
  } else if (key == "shared_kv_layers") {
    config->shared_kv_layers = parse_override_int(key, value);
  } else if (key == "ple_dim") {
    config->ple_dim = parse_override_int(key, value);
  } else if (key == "shared_kv_rank") {
    config->shared_kv_rank = parse_override_int(key, value);
  } else if (key == "embedding_rank") {
    config->embedding_rank = parse_override_int(key, value);
  } else if (key == "mla_kv_rank") {
    config->mla_kv_rank = parse_override_int(key, value);
  } else if (key == "mla_rope_dim") {
    config->mla_rope_dim = parse_override_int(key, value);
  } else if (key == "n_routed_experts") {
    config->n_routed_experts = parse_override_int(key, value);
  } else if (key == "top_k_experts") {
    config->top_k_experts = parse_override_int(key, value);
  } else if (key == "n_shared_experts") {
    config->n_shared_experts = parse_override_int(key, value);
  } else if (key == "moe_ffn_hidden") {
    config->moe_ffn_hidden = parse_override_int(key, value);
  } else if (key == "moe_sigmoid_score") {
    config->moe_sigmoid_score = parse_override_bool(key, value);
  } else if (key == "moe_aux_loss_coef") {
    config->moe_aux_loss_coef = parse_override_float(key, value);
  } else if (key == "moe_routed_scale") {
    config->moe_routed_scale = parse_override_float(key, value);
  } else if (key == "moe_balance_bias_gamma") {
    config->moe_balance_bias_gamma = parse_override_float(key, value);
  } else if (key == "moe_shared_sigmoid_gate" ||
             key == "moe_shared_gate") {
    config->moe_shared_sigmoid_gate = parse_override_bool(key, value);
  } else if (key == "moe_norm_topk_prob") {
    config->moe_norm_topk_prob = parse_override_bool(key, value);
  } else if (key == "shared_expert_hidden") {
    config->shared_expert_hidden = parse_override_int(key, value);
  } else if (key == "moe_aux_loss_global") {
    config->moe_aux_loss_global = parse_override_bool(key, value);
  } else if (key == "linear_output_gate") {
    const std::string v = lower_copy(trim_copy(value));
    if (v == "silu" || v == "swish") {
      config->linear_output_gate = OutputGateAct::kSilu;
    } else if (v == "sigmoid") {
      config->linear_output_gate = OutputGateAct::kSigmoid;
    } else {
      LLM_CHECK_MSG(false, "неизвестный linear_output_gate '" << value
                                                              << "'");
    }
  } else if (key == "hc_count") {
    config->hc_count = parse_override_int(key, value);
  } else if (key == "hc_lowrank") {
    config->hc_lowrank = parse_override_int(key, value);
  } else if (key == "ple_layer_ids") {
    // Список 1-based id слоёв через '+' (',' занят разделителем overrides):
    // например "ple_layer_ids=2" или "ple_layer_ids=1+2".
    std::vector<int64_t> ids;
    const std::string text = trim_copy(value);
    if (!text.empty()) {
      std::size_t start = 0;
      while (start <= text.size()) {
        std::size_t separator = text.find_first_of("+;|", start);
        if (separator == std::string::npos) {
          separator = text.size();
        }
        const std::string item =
            trim_copy(text.substr(start, separator - start));
        if (!item.empty()) {
          ids.push_back(parse_override_int(key, item));
        }
        start = separator + 1;
      }
    }
    config->ple_layer_ids = ids;
  } else if (key == "ple_embed_dim") {
    config->ple_embed_dim = parse_override_int(key, value);
  } else if (key == "ple_conv_kernel_size") {
    config->ple_conv_kernel_size = parse_override_int(key, value);
  } else if (key == "ngram_size") {
    config->ngram_size = parse_override_int(key, value);
  } else if (key == "heads_per_ngram") {
    config->heads_per_ngram = parse_override_int(key, value);
  } else if (key == "ngram_vocab_size_base") {
    config->ngram_vocab_size_base = parse_override_int(key, value);
  } else if (key == "ngram_vocab_divisor") {
    config->ngram_vocab_divisor = parse_override_int(key, value);
  } else if (key == "ple_seed") {
    config->ple_seed = parse_override_int(key, value);
  } else if (key == "ple_eos_token_id") {
    config->ple_eos_token_id = parse_override_int(key, value);
  } else if (key == "mtp_depth") {
    config->mtp_depth = parse_override_int(key, value);
  } else if (key == "mtp_loss_weight") {
    config->mtp_loss_weight = parse_override_float(key, value);
  } else if (key == "cross_memory_rank") {
    config->cross_memory_rank = parse_override_int(key, value);
  } else if (key == "cross_memory_source_layer") {
    config->cross_memory_source_layer = parse_override_int(key, value);
  } else if (key == "cross_memory_target_layer") {
    config->cross_memory_target_layer = parse_override_int(key, value);
  } else if (key == "event_memory_rank") {
    config->event_memory_rank = parse_override_int(key, value);
  } else if (key == "event_memory_layer") {
    config->event_memory_layer = parse_override_int(key, value);
  } else if (key == "segment_rank") {
    config->segment_rank = parse_override_int(key, value);
  } else if (key == "segment_layer") {
    config->segment_layer = parse_override_int(key, value);
  } else if (key == "phasor_rank") {
    config->phasor_rank = parse_override_int(key, value);
  } else if (key == "phasor_layer") {
    config->phasor_layer = parse_override_int(key, value);
  } else if (key == "hyper_rank") {
    config->hyper_rank = parse_override_int(key, value);
  } else if (key == "hyper_layer") {
    config->hyper_layer = parse_override_int(key, value);
  } else if (key == "branch_count") {
    config->branch_count = parse_override_int(key, value);
  } else if (key == "branch_rank") {
    config->branch_rank = parse_override_int(key, value);
  } else if (key == "branch_layer") {
    config->branch_layer = parse_override_int(key, value);
  } else if (key == "register_count") {
    config->register_count = parse_override_int(key, value);
  } else if (key == "register_rank") {
    config->register_rank = parse_override_int(key, value);
  } else if (key == "register_layer") {
    config->register_layer = parse_override_int(key, value);
  } else if (key == "partial_rope_dim") {
    config->partial_rope_dim = parse_override_int(key, value);
  } else if (key == "full_attention_interval") {
    config->full_attention_interval = parse_override_int(key, value);
  } else if (key == "linear_conv_kernel") {
    config->linear_conv_kernel = parse_override_int(key, value);
  } else if (key == "linear_key_head_dim") {
    config->linear_key_head_dim = parse_override_int(key, value);
  } else if (key == "linear_value_head_dim") {
    config->linear_value_head_dim = parse_override_int(key, value);
  } else if (key == "linear_num_key_heads") {
    config->linear_num_key_heads = parse_override_int(key, value);
  } else if (key == "linear_num_value_heads") {
    config->linear_num_value_heads = parse_override_int(key, value);
  } else if (key == "norm") {
    const std::string v = lower_copy(trim_copy(value));
    if (v == "rmsnorm" || v == "rms") {
      config->norm = NormKind::kRmsNorm;
    } else if (v == "layernorm" || v == "ln") {
      config->norm = NormKind::kLayerNorm;
    } else if (v == "gemma" || v == "gemma_rmsnorm") {
      config->norm = NormKind::kGemmaRmsNorm;
    } else {
      LLM_CHECK_MSG(false, "неизвестный norm '" << value << "'");
    }
  } else if (key == "position") {
    const std::string v = lower_copy(trim_copy(value));
    if (v == "rope") {
      config->position = PositionKind::kRope;
    } else if (v == "learned") {
      config->position = PositionKind::kLearned;
    } else if (v == "none") {
      config->position = PositionKind::kNone;
    } else {
      LLM_CHECK_MSG(false, "неизвестный position '" << value << "'");
    }
  } else if (key == "ffn") {
    const std::string v = lower_copy(trim_copy(value));
    if (v == "swiglu") {
      config->ffn = FfnKind::kSwiGlu;
    } else if (v == "geglu") {
      config->ffn = FfnKind::kGeGlu;
    } else if (v == "gelu" || v == "gelu_mlp") {
      config->ffn = FfnKind::kGeluMlp;
    } else {
      LLM_CHECK_MSG(false, "неизвестный ffn '" << value << "'");
    }
  } else {
    LLM_CHECK_MSG(false, "неизвестный параметр эксперимента '"
                             << key
                             << "' (доступны скалярные поля ModelConfig; "
                                "массивы задаются пресетом)");
  }
}

}  // namespace

ModelConfig ModelConfig::by_name(const std::string& name) {
  std::string base_name = name;
  std::string override_text;
  const std::size_t colon = name.find(':');
  if (colon != std::string::npos) {
    base_name = name.substr(0, colon);
    override_text = name.substr(colon + 1);
  }

  ModelConfig config;
  if (base_name == "ablation") {
    config = ablation();
  } else if (base_name == "nano") {
    config = nano();
  } else if (base_name == "bare") {
    config = bare();
  } else if (base_name == "gemma4_par") {
    config = gemma4_par();
  } else if (base_name == "gemma4_par2") {
    // Второй масштаб (~6 млн): ширина вдвое больше, local_ffn под бюджет bare2.
    config = gemma4_par(2, 367);
  } else if (base_name == "tiny") {
    config = tiny();
  } else if (base_name == "small") {
    config = small();
  } else if (base_name == "gemma1") {
    config = gemma1();
  } else if (base_name == "gemma2") {
    config = gemma2();
  } else if (base_name == "gemma3") {
    config = gemma3();
  } else if (base_name == "gemma4") {
    config = gemma4();
  } else if (base_name == "qwen3") {
    config = qwen3();
  } else if (base_name == "qwen2" || base_name == "qwen2.5") {
    config = qwen2();
  } else if (base_name == "qwen35" || base_name == "qwen3.5") {
    config = qwen35();
  } else if (base_name == "qwen4" || base_name == "qwen-4") {
    config = qwen4();
  } else if (base_name == "tessera" || base_name == "tessera_core" ||
             base_name == "tessera-core") {
    config = tessera();
  } else if (base_name == "tessera_long" || base_name == "tessera-long" ||
             base_name == "tessera_long_context") {
    config = tessera_long();
  } else if (base_name == "tessera_hybrid" || base_name == "tessera-hybrid") {
    config = tessera_hybrid();
  } else if (base_name == "tessera_shared" || base_name == "tessera-shared") {
    config = tessera_shared();
  } else if (base_name == "tessera_wide" || base_name == "tessera-wide") {
    config = tessera_wide();
  } else if (base_name == "tessera_wide_hd64" ||
             base_name == "tessera-wide-hd64") {
    config = tessera_wide_hd64();
  } else if (base_name == "tessera_8l_wide_hd64" ||
             base_name == "tessera-8l-wide-hd64") {
    config = tessera_8l_wide_hd64();
  } else if (base_name == "tessera_4l_wide_hd64" ||
             base_name == "tessera-4l-wide-hd64") {
    config = tessera_4l_wide_hd64();
  } else if (base_name == "tessera_wide_shared" ||
             base_name == "tessera-wide-shared") {
    config = tessera_wide_shared();
  } else if (base_name == "tessera_wide_hybrid" ||
             base_name == "tessera-wide-hybrid") {
    config = tessera_wide_hybrid();
  } else if (base_name == "deepseek_mla" ||
             base_name == "deepseek-mla") {
    config = deepseek_mla();
  } else if (base_name == "deepseek_v2" || base_name == "deepseek-v2") {
    config = deepseek_v2();
  } else if (base_name == "deepseek_v3" || base_name == "deepseek-v3") {
    config = deepseek_v3();
  } else if (base_name == "mistral_dense_tied" ||
             base_name == "mistral-dense-tied" ||
             base_name == "mistral_tied") {
    config = mistral_dense_tied();
  } else if (base_name == "mistral_dense" || base_name == "mistral-dense" ||
             base_name == "mistral") {
    config = mistral_dense();
  } else {
    LLM_CHECK_MSG(false, "неизвестный пресет '"
                             << base_name
                             << "', доступны: ablation, nano, bare, tiny, small, "
                                "gemma1, gemma2, gemma3, gemma4, qwen3, qwen2, "
                                "qwen35, qwen4, tessera, tessera_long, "
                                "tessera_hybrid, tessera_shared, tessera_wide, "
                                "tessera_wide_hd64, tessera_8l_wide_hd64, "
                                "tessera_4l_wide_hd64, tessera_wide_shared, "
                                "tessera_wide_hybrid, deepseek_mla, "
                                "deepseek_v2, deepseek_v3, mistral_dense, "
                                "mistral_dense_tied; можно добавлять "
                                "скалярные overrides через "
                                "пресет:key=value[,key=value...]");
  }

  float global_theta = 0.0f;
  bool has_global_theta = false;
  int64_t global_rope_dim = 0;
  bool has_global_rope_dim = false;
  if (!override_text.empty()) {
    std::size_t start = 0;
    while (start <= override_text.size()) {
      const std::size_t comma = override_text.find(',', start);
      const std::string token = trim_copy(override_text.substr(
          start, comma == std::string::npos ? std::string::npos
                                            : comma - start));
      if (!token.empty()) {
        const std::size_t equals = token.find('=');
        LLM_CHECK_MSG(equals != std::string::npos && equals > 0 &&
                          equals + 1 < token.size(),
                      "ожидается key=value в overrides, получено '" << token
                                                                   << "'");
        const std::string key = trim_copy(token.substr(0, equals));
        const std::string value = trim_copy(token.substr(equals + 1));
        // Эти ключи зависят от итогового числа слоёв и от того, какие слои
        // глобальные, поэтому применяются после всех остальных.
        if (key == "global_theta") {
          global_theta = parse_override_float(key, value);
          has_global_theta = true;
        } else if (key == "global_rope_dim") {
          global_rope_dim = static_cast<int64_t>(parse_override_float(key, value));
          has_global_rope_dim = true;
        } else {
          apply_config_override(&config, key, value);
        }
      }
      if (comma == std::string::npos) {
        break;
      }
      start = comma + 1;
    }
  }
  apply_global_layer_overrides(&config, has_global_theta, global_theta,
                               has_global_rope_dim, global_rope_dim);
  config.validate();
  return config;
}

}  // namespace nn
}  // namespace llm
