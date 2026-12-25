#include "nn/kv_cache.h"

#include <algorithm>

#include "core/check.h"
#include "ops/elementwise.h"

namespace llm {
namespace nn {

KvCache::KvCache(const ModelConfig& config, int64_t batch)
    : batch_(batch),
      capacity_(config.max_seq_len),
      kv_heads_(config.n_kv_heads),
      head_dim_(config.head_dim()),
      mla_kv_rank_(config.mla_kv_rank),
      mla_rope_dim_(config.mla_rope_dim),
      cross_memory_rank_(config.cross_memory_rank),
      event_memory_rank_(config.event_memory_rank),
      segment_rank_(config.segment_rank),
      phasor_rank_(config.phasor_rank),
      hyper_rank_(config.hyper_rank),
      register_count_(config.register_count),
      register_rank_(config.register_rank),
      length_(0) {
  LLM_CHECK_GT(batch, static_cast<int64_t>(0));
  if (cross_memory_rank_ > 0) {
    cross_memory_bank_ = Tensor::zeros(
        Shape({batch_, capacity_, cross_memory_rank_}));
  }
  if (event_memory_rank_ > 0) {
    event_memory_keys_ = Tensor::zeros(
        Shape({batch_, capacity_, event_memory_rank_}));
    event_memory_values_ = Tensor::zeros(
        Shape({batch_, capacity_, event_memory_rank_}));
    event_memory_gates_ = Tensor::zeros(Shape({batch_, capacity_}));
  }
  if (segment_rank_ > 0) {
    segment_fine_state_ = Tensor::zeros(Shape({batch_, 1, config.d_model}));
    segment_coarse_state_ = Tensor::zeros(Shape({batch_, 1, config.d_model}));
  }
  if (phasor_rank_ > 0) {
    const Shape shape({batch_, capacity_, phasor_rank_});
    phasor_k_re_ = Tensor::zeros(shape);
    phasor_k_im_ = Tensor::zeros(shape);
    phasor_v_re_ = Tensor::zeros(shape);
    phasor_v_im_ = Tensor::zeros(shape);
  }
  if (hyper_rank_ > 0) {
    hyper_summary_ = Tensor::zeros(Shape({batch_, 1, config.d_model}));
  }
  if (register_count_ > 0) {
    register_state_ = Tensor::zeros(
        Shape({batch_, register_count_, register_rank_}));
  }
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    const int64_t head_dim = config.layer_head_dim_at(layer);
    layer_head_dims_.push_back(head_dim);
    const bool linear = config.has_qwen35_features() &&
                        config.layer_is_linear_attention(layer);
    const bool mla = config.uses_mla() && !linear && config.layer_has_kv(layer);
    const bool own_kv = !linear && !mla && config.layer_has_kv(layer);
    has_own_kv_.push_back(own_kv ? 1 : 0);
    has_mla_.push_back(mla ? 1 : 0);
    int64_t layer_capacity = 0;
    if (own_kv) {
      layer_capacity = capacity_;
      if (config.layer_is_sliding(layer) && config.sliding_window > 0 &&
          config.sliding_window < layer_capacity) {
        layer_capacity = config.sliding_window;
      }
      const Shape shape({batch_, kv_heads_, layer_capacity, head_dim});
      keys_.push_back(Tensor::zeros(shape));
      values_.push_back(Tensor::zeros(shape));
    } else {
      // Shared-KV и linear_attention слои не держат собственных K/V.
      keys_.push_back(Tensor());
      values_.push_back(Tensor());
    }
    if (mla) {
      layer_capacity = capacity_;
      mla_latents_.push_back(Tensor::zeros(
          Shape({batch_, capacity_, mla_kv_rank_})));
      mla_ropes_.push_back(Tensor::zeros(
          Shape({batch_, capacity_, mla_rope_dim_})));
    } else {
      mla_latents_.push_back(Tensor());
      mla_ropes_.push_back(Tensor());
    }
    layer_capacities_.push_back(layer_capacity);
    layer_bases_.push_back(0);
    step_keys_.push_back(Tensor());
    step_values_.push_back(Tensor());
    step_mla_latents_.push_back(Tensor());
    step_mla_ropes_.push_back(Tensor());
    if (linear) {
      has_linear_state_.push_back(1);
      linear_conv_states_.push_back(Tensor::zeros(Shape(
          {batch_, config.linear_conv_kernel - 1, config.linear_conv_dim()})));
      linear_recurrent_states_.push_back(Tensor::zeros(
          Shape({batch_, config.linear_num_value_heads,
                 config.linear_key_head_dim, config.linear_value_head_dim})));
    } else {
      has_linear_state_.push_back(0);
      linear_conv_states_.push_back(Tensor());
      linear_recurrent_states_.push_back(Tensor());
    }
    if (config.uses_qwen4_ple() && config.qwen4_ple_layer_index(layer) >= 0) {
      const int64_t conv_len = config.qwen4_ple_conv_state_len();
      const int64_t hc_dim = config.hc_count * config.d_model;
      ple_conv_states_.push_back(
          Tensor::zeros(Shape({batch_, conv_len, hc_dim})));
      ple_context_len_ = config.ngram_size - 1;
      ple_eos_fill_ = static_cast<int32_t>(config.qwen4_ple_eos_fill());
      ple_token_states_.push_back(std::vector<int32_t>(
          static_cast<std::size_t>(batch_ * ple_context_len_), ple_eos_fill_));
    } else {
      ple_conv_states_.push_back(Tensor());
      ple_token_states_.push_back(std::vector<int32_t>());
    }
  }
}

void KvCache::reset() {
  length_ = 0;
  if (segment_rank_ > 0) {
    std::fill(segment_fine_state_.data(),
              segment_fine_state_.data() + segment_fine_state_.numel(), 0.0f);
    std::fill(segment_coarse_state_.data(),
              segment_coarse_state_.data() + segment_coarse_state_.numel(),
              0.0f);
  }
  if (hyper_rank_ > 0) {
    std::fill(hyper_summary_.data(),
              hyper_summary_.data() + hyper_summary_.numel(), 0.0f);
  }
  if (register_count_ > 0) {
    std::fill(register_state_.data(),
              register_state_.data() + register_state_.numel(), 0.0f);
  }
  for (std::size_t layer = 0; layer < layer_capacities_.size(); ++layer) {
    layer_bases_[layer] = 0;
    step_keys_[layer] = Tensor();
    step_values_[layer] = Tensor();
    step_mla_latents_[layer] = Tensor();
    step_mla_ropes_[layer] = Tensor();
    if (has_linear_state_[layer] != 0) {
      std::fill(linear_conv_states_[layer].data(),
                linear_conv_states_[layer].data() +
                    linear_conv_states_[layer].numel(),
                0.0f);
      std::fill(linear_recurrent_states_[layer].data(),
                linear_recurrent_states_[layer].data() +
                    linear_recurrent_states_[layer].numel(),
                0.0f);
    }
    if (ple_conv_states_[layer].defined()) {
      std::fill(ple_conv_states_[layer].data(),
                ple_conv_states_[layer].data() +
                    ple_conv_states_[layer].numel(),
                0.0f);
      std::fill(ple_token_states_[layer].begin(),
                ple_token_states_[layer].end(), ple_eos_fill_);
    }
  }
}

int64_t KvCache::kv_bytes() const {
  int64_t total = 0;
  if (cross_memory_rank_ > 0) {
    total += cross_memory_bank_.numel() * static_cast<int64_t>(sizeof(float));
  }
  if (event_memory_rank_ > 0) {
    total += (event_memory_keys_.numel() + event_memory_values_.numel() +
              event_memory_gates_.numel()) *
             static_cast<int64_t>(sizeof(float));
  }
  if (segment_rank_ > 0) {
    total += (segment_fine_state_.numel() + segment_coarse_state_.numel()) *
             static_cast<int64_t>(sizeof(float));
  }
  if (phasor_rank_ > 0) {
    total += (phasor_k_re_.numel() + phasor_k_im_.numel() +
              phasor_v_re_.numel() + phasor_v_im_.numel()) *
             static_cast<int64_t>(sizeof(float));
  }
  if (hyper_rank_ > 0) {
    total += hyper_summary_.numel() * static_cast<int64_t>(sizeof(float));
  }
  if (register_count_ > 0) {
    total += register_state_.numel() * static_cast<int64_t>(sizeof(float));
  }
  for (std::size_t layer = 0; layer < has_own_kv_.size(); ++layer) {
    if (has_mla_[layer] != 0) {
      total += (mla_latents_[layer].numel() + mla_ropes_[layer].numel()) *
               static_cast<int64_t>(sizeof(float));
      continue;
    }
    if (has_own_kv_[layer] == 0) {
      continue;
    }
    total += (keys_[layer].numel() + values_[layer].numel()) *
             static_cast<int64_t>(sizeof(float));
  }
  return total;
}

int64_t KvCache::key_offset(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(layer_bases_.size()));
  return layer_bases_[static_cast<std::size_t>(layer)];
}

bool KvCache::has_ple_state(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(ple_conv_states_.size()));
  return ple_conv_states_[static_cast<std::size_t>(layer)].defined();
}

const Tensor& KvCache::ple_conv_state(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(ple_conv_states_.size()));
  LLM_CHECK_MSG(ple_conv_states_[static_cast<std::size_t>(layer)].defined(),
                "PLE-состояние свёртки не создано для слоя " << layer);
  return ple_conv_states_[static_cast<std::size_t>(layer)];
}

void KvCache::write_ple_conv_state(int64_t layer, const Tensor& state) {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(ple_conv_states_.size()));
  Tensor& slot = ple_conv_states_[static_cast<std::size_t>(layer)];
  LLM_CHECK_MSG(slot.defined(),
                "PLE-состояние свёртки не создано для слоя " << layer);
  LLM_CHECK_EQ(state.shape(), slot.shape());
  const Tensor dense = state.contiguous();
  ops::copy_into(dense, &slot);
}

void KvCache::read_ple_token_state(int64_t layer,
                                   std::vector<int32_t>* state) const {
  LLM_CHECK(state != nullptr);
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(ple_token_states_.size()));
  LLM_CHECK_MSG(!ple_token_states_[static_cast<std::size_t>(layer)].empty(),
                "PLE-контекст не создан для слоя " << layer);
  *state = ple_token_states_[static_cast<std::size_t>(layer)];
}

void KvCache::write_ple_token_state(int64_t layer,
                                    const std::vector<int32_t>& state) {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(ple_token_states_.size()));
  std::vector<int32_t>& slot =
      ple_token_states_[static_cast<std::size_t>(layer)];
  LLM_CHECK_MSG(!slot.empty(), "PLE-контекст не создан для слоя " << layer);
  LLM_CHECK_EQ(state.size(), slot.size());
  slot = state;
}

const Tensor& KvCache::linear_conv_state(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(linear_conv_states_.size()));
  LLM_CHECK_MSG(has_linear_state_[static_cast<std::size_t>(layer)] != 0,
                "слой " << layer << " не является linear_attention");
  return linear_conv_states_[static_cast<std::size_t>(layer)];
}

const Tensor& KvCache::linear_recurrent_state(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(linear_recurrent_states_.size()));
  LLM_CHECK_MSG(has_linear_state_[static_cast<std::size_t>(layer)] != 0,
                "слой " << layer << " не является linear_attention");
  return linear_recurrent_states_[static_cast<std::size_t>(layer)];
}

void KvCache::write_linear_state(int64_t layer, const Tensor& conv_state,
                                 const Tensor& recurrent_state) {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(linear_conv_states_.size()));
  Tensor& conv_slot = linear_conv_states_[static_cast<std::size_t>(layer)];
  Tensor& recurrent_slot =
      linear_recurrent_states_[static_cast<std::size_t>(layer)];
  LLM_CHECK_MSG(has_linear_state_[static_cast<std::size_t>(layer)] != 0,
                "слой " << layer << " не является linear_attention");
  LLM_CHECK_EQ(conv_state.shape(), conv_slot.shape());
  LLM_CHECK_EQ(recurrent_state.shape(), recurrent_slot.shape());
  const Tensor conv_dense = conv_state.contiguous();
  const Tensor recurrent_dense = recurrent_state.contiguous();
  ops::copy_into(conv_dense, &conv_slot);
  ops::copy_into(recurrent_dense, &recurrent_slot);
}

void KvCache::append(int64_t layer, const Tensor& keys, const Tensor& values,
                     Tensor* keys_view, Tensor* values_view) {
  LLM_CHECK(keys_view != nullptr && values_view != nullptr);
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(keys_.size()));
  LLM_CHECK_MSG(has_own_kv_[static_cast<std::size_t>(layer)] != 0,
                "слой " << layer << " не имеет собственного KV-буфера");
  LLM_CHECK_MSG(keys.shape() == values.shape(),
                "ключи и значения разной формы: " << keys.shape() << " и "
                                                  << values.shape());
  LLM_CHECK_EQ(keys.shape().dim(0), batch_);
  LLM_CHECK_EQ(keys.shape().dim(1), kv_heads_);
  LLM_CHECK_EQ(keys.shape().dim(3),
               layer_head_dims_[static_cast<std::size_t>(layer)]);

  const int64_t incoming = keys.shape().dim(2);
  const int64_t total_abs = length_ + incoming;
  const int64_t layer_capacity =
      layer_capacities_[static_cast<std::size_t>(layer)];
  const std::size_t slot = static_cast<std::size_t>(layer);

  if (layer_capacity == capacity_) {
    // Глобальный слой: храним весь контекст.
    LLM_CHECK_MSG(
        total_abs <= capacity_,
        "кэш переполнен: " << total_abs << " позиций при ёмкости "
                           << capacity_);
    Tensor key_slot = keys_[slot].slice(2, length_, incoming);
    Tensor value_slot = values_[slot].slice(2, length_, incoming);
    ops::copy_into(keys, &key_slot);
    ops::copy_into(values, &value_slot);
    *keys_view = keys_[slot].slice(2, 0, total_abs);
    *values_view = values_[slot].slice(2, 0, total_abs);
    layer_bases_[slot] = 0;
    step_keys_[slot] = *keys_view;
    step_values_[slot] = *values_view;
    return;
  }

  // Локальный слой: постоянный буфер — кольцо на последние layer_capacity
  // позиций, но текущему блоку внимания нужен вид на старые kept_old +
  // incoming (prefill может быть длиннее окна).
  const int64_t kept_old = std::min(length_, layer_capacity);
  const int64_t combined = kept_old + incoming;
  if (combined <= layer_capacity) {
    Tensor key_slot = keys_[slot].slice(2, kept_old, incoming);
    Tensor value_slot = values_[slot].slice(2, kept_old, incoming);
    ops::copy_into(keys, &key_slot);
    ops::copy_into(values, &value_slot);
    *keys_view = keys_[slot].slice(2, 0, combined);
    *values_view = values_[slot].slice(2, 0, combined);
    layer_bases_[slot] = length_ - kept_old;
  } else {
    const int64_t head_dim = layer_head_dims_[slot];
    const Shape shape({batch_, kv_heads_, combined, head_dim});
    Tensor temp_keys = Tensor::zeros(shape);
    Tensor temp_values = Tensor::zeros(shape);
    if (kept_old > 0) {
      Tensor key_old = temp_keys.slice(2, 0, kept_old);
      Tensor value_old = temp_values.slice(2, 0, kept_old);
      ops::copy_into(keys_[slot].slice(2, 0, kept_old), &key_old);
      ops::copy_into(values_[slot].slice(2, 0, kept_old), &value_old);
    }
    Tensor key_new = temp_keys.slice(2, kept_old, incoming);
    Tensor value_new = temp_values.slice(2, kept_old, incoming);
    ops::copy_into(keys, &key_new);
    ops::copy_into(values, &value_new);
    *keys_view = temp_keys;
    *values_view = temp_values;
    layer_bases_[slot] = length_ - kept_old;

    // В постоянном кольце оставляем последние layer_capacity позиций.
    const int64_t tail_start = combined - layer_capacity;
    Tensor key_ring = keys_[slot];
    Tensor value_ring = values_[slot];
    ops::copy_into(temp_keys.slice(2, tail_start, layer_capacity), &key_ring);
    ops::copy_into(temp_values.slice(2, tail_start, layer_capacity),
                   &value_ring);
  }
  step_keys_[slot] = *keys_view;
  step_values_[slot] = *values_view;
}

void KvCache::read(int64_t layer, int64_t extra, Tensor* keys_view,
                   Tensor* values_view) {
  LLM_CHECK(keys_view != nullptr && values_view != nullptr);
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(keys_.size()));
  LLM_CHECK_MSG(has_own_kv_[static_cast<std::size_t>(layer)] != 0,
                "слой-источник " << layer << " не имеет собственного KV");
  LLM_CHECK_GE(extra, static_cast<int64_t>(0));
  const std::size_t slot = static_cast<std::size_t>(layer);
  if (step_keys_[slot].defined()) {
    // Источник уже дописал текущий блок в этом же проходе.
    *keys_view = step_keys_[slot];
    *values_view = step_values_[slot];
    return;
  }
  // Фолбэк для прямого чтения без предшествующего append в этом шаге
  // (используется только внешними тестами/утилитами).
  if (layer_capacities_[slot] == capacity_) {
    const int64_t total = length_ + extra;
    LLM_CHECK_MSG(total <= capacity_,
                  "кэш переполнен: " << total << " позиций при ёмкости "
                                     << capacity_);
    *keys_view = keys_[slot].slice(2, 0, total);
    *values_view = values_[slot].slice(2, 0, total);
  } else {
    LLM_CHECK_MSG(false,
                  "чтение локального слоя " << layer
                  << " требует append текущего блока");
  }
}

void KvCache::append_mla(int64_t layer, const Tensor& latent,
                         const Tensor& k_rope, Tensor* latent_view,
                         Tensor* rope_view) {
  LLM_CHECK(latent_view != nullptr && rope_view != nullptr);
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(mla_latents_.size()));
  LLM_CHECK_MSG(has_mla_[static_cast<std::size_t>(layer)] != 0,
                "слой " << layer << " не является MLA-слоем");
  LLM_CHECK_MSG(latent.rank() == 3 && k_rope.rank() == 3,
                "MLA-кэш ждёт латент и k_rope ранга 3, получено "
                    << latent.shape() << " и " << k_rope.shape());
  LLM_CHECK_EQ(latent.shape().dim(0), batch_);
  LLM_CHECK_EQ(k_rope.shape().dim(0), batch_);
  LLM_CHECK_EQ(latent.shape().dim(2), mla_kv_rank_);
  LLM_CHECK_EQ(k_rope.shape().dim(2), mla_rope_dim_);
  const int64_t incoming = latent.shape().dim(1);
  LLM_CHECK_EQ(k_rope.shape().dim(1), incoming);
  const int64_t total_abs = length_ + incoming;
  LLM_CHECK_MSG(total_abs <= capacity_,
                "MLA-кэш переполнен: " << total_abs << " позиций при ёмкости "
                                       << capacity_);
  const std::size_t slot = static_cast<std::size_t>(layer);
  Tensor latent_slot = mla_latents_[slot].slice(1, length_, incoming);
  Tensor rope_slot = mla_ropes_[slot].slice(1, length_, incoming);
  ops::copy_into(latent, &latent_slot);
  ops::copy_into(k_rope, &rope_slot);
  *latent_view = mla_latents_[slot].slice(1, 0, total_abs);
  *rope_view = mla_ropes_[slot].slice(1, 0, total_abs);
  layer_bases_[slot] = 0;
  step_mla_latents_[slot] = *latent_view;
  step_mla_ropes_[slot] = *rope_view;
}

void KvCache::append_cross_memory(const Tensor& bank, Tensor* bank_view) {
  LLM_CHECK(bank_view != nullptr);
  LLM_CHECK_MSG(cross_memory_rank_ > 0,
                "cross-memory кэш не включён (cross_memory_rank=0)");
  LLM_CHECK_MSG(bank.rank() == 3,
                "cross-memory банк должен быть ранга 3, получено "
                    << bank.shape());
  LLM_CHECK_EQ(bank.shape().dim(0), batch_);
  LLM_CHECK_EQ(bank.shape().dim(2), cross_memory_rank_);
  const int64_t incoming = bank.shape().dim(1);
  const int64_t total_abs = length_ + incoming;
  LLM_CHECK_MSG(total_abs <= capacity_,
                "cross-memory кэш переполнен: " << total_abs
                                                 << " позиций при ёмкости "
                                                 << capacity_);
  Tensor slot = cross_memory_bank_.slice(1, length_, incoming);
  ops::copy_into(bank, &slot);
  *bank_view = cross_memory_bank_.slice(1, 0, total_abs);
}

void KvCache::event_memory_prefix(Tensor* keys, Tensor* values,
                                  Tensor* gate_logs) const {
  LLM_CHECK(keys != nullptr && values != nullptr && gate_logs != nullptr);
  LLM_CHECK_MSG(event_memory_rank_ > 0,
                "event-memory кэш не включён (event_memory_rank=0)");
  *keys = event_memory_keys_.slice(1, 0, length_);
  *values = event_memory_values_.slice(1, 0, length_);
  *gate_logs = event_memory_gates_.slice(1, 0, length_);
}

void KvCache::append_event_memory(const Tensor& keys, const Tensor& values,
                                  const Tensor& gate_logs, Tensor* keys_view,
                                  Tensor* values_view, Tensor* gates_view) {
  LLM_CHECK(keys_view != nullptr && values_view != nullptr &&
            gates_view != nullptr);
  LLM_CHECK_MSG(event_memory_rank_ > 0,
                "event-memory кэш не включён (event_memory_rank=0)");
  LLM_CHECK_MSG(keys.rank() == 3 && values.rank() == 3 && gate_logs.rank() == 2,
                "event-memory: неверные ранги входов");
  LLM_CHECK_EQ(keys.shape().dim(0), batch_);
  LLM_CHECK_EQ(values.shape().dim(0), batch_);
  LLM_CHECK_EQ(gate_logs.shape().dim(0), batch_);
  LLM_CHECK_EQ(keys.shape().dim(2), event_memory_rank_);
  LLM_CHECK_EQ(values.shape().dim(2), event_memory_rank_);
  const int64_t incoming = keys.shape().dim(1);
  LLM_CHECK_EQ(values.shape().dim(1), incoming);
  LLM_CHECK_EQ(gate_logs.shape().dim(1), incoming);
  const int64_t total_abs = length_ + incoming;
  LLM_CHECK_MSG(total_abs <= capacity_,
                "event-memory кэш переполнен: " << total_abs
                                                << " позиций при ёмкости "
                                                << capacity_);
  Tensor key_slot = event_memory_keys_.slice(1, length_, incoming);
  Tensor value_slot = event_memory_values_.slice(1, length_, incoming);
  Tensor gate_slot = event_memory_gates_.slice(1, length_, incoming);
  ops::copy_into(keys, &key_slot);
  ops::copy_into(values, &value_slot);
  ops::copy_into(gate_logs, &gate_slot);
  *keys_view = event_memory_keys_.slice(1, 0, total_abs);
  *values_view = event_memory_values_.slice(1, 0, total_abs);
  *gates_view = event_memory_gates_.slice(1, 0, total_abs);
}

void KvCache::segment_states(Tensor* fine, Tensor* coarse) const {
  LLM_CHECK(fine != nullptr && coarse != nullptr);
  LLM_CHECK_MSG(segment_rank_ > 0,
                "segment-кэш не включён (segment_rank=0)");
  *fine = segment_fine_state_;
  *coarse = segment_coarse_state_;
}

void KvCache::set_segment_states(const Tensor& fine, const Tensor& coarse) {
  LLM_CHECK_MSG(segment_rank_ > 0,
                "segment-кэш не включён (segment_rank=0)");
  LLM_CHECK_EQ(fine.shape(), segment_fine_state_.shape());
  LLM_CHECK_EQ(coarse.shape(), segment_coarse_state_.shape());
  ops::copy_into(fine, &segment_fine_state_);
  ops::copy_into(coarse, &segment_coarse_state_);
}

void KvCache::phasor_prefix(Tensor* k_re, Tensor* k_im, Tensor* v_re,
                            Tensor* v_im) const {
  LLM_CHECK(k_re != nullptr && k_im != nullptr && v_re != nullptr &&
            v_im != nullptr);
  LLM_CHECK_MSG(phasor_rank_ > 0,
                "phasor-кэш не включён (phasor_rank=0)");
  *k_re = phasor_k_re_.slice(1, 0, length_);
  *k_im = phasor_k_im_.slice(1, 0, length_);
  *v_re = phasor_v_re_.slice(1, 0, length_);
  *v_im = phasor_v_im_.slice(1, 0, length_);
}

void KvCache::append_phasor(const Tensor& k_re, const Tensor& k_im,
                            const Tensor& v_re, const Tensor& v_im,
                            Tensor* k_re_view, Tensor* k_im_view,
                            Tensor* v_re_view, Tensor* v_im_view) {
  LLM_CHECK(k_re_view != nullptr && k_im_view != nullptr &&
            v_re_view != nullptr && v_im_view != nullptr);
  LLM_CHECK_MSG(phasor_rank_ > 0,
                "phasor-кэш не включён (phasor_rank=0)");
  LLM_CHECK_MSG(k_re.rank() == 3 && k_im.rank() == 3 && v_re.rank() == 3 &&
                    v_im.rank() == 3,
                "phasor: неверные ранги входов");
  const int64_t incoming = k_re.shape().dim(1);
  LLM_CHECK_EQ(k_im.shape().dim(1), incoming);
  LLM_CHECK_EQ(v_re.shape().dim(1), incoming);
  LLM_CHECK_EQ(v_im.shape().dim(1), incoming);
  LLM_CHECK_EQ(k_re.shape().dim(2), phasor_rank_);
  const int64_t total_abs = length_ + incoming;
  LLM_CHECK_MSG(total_abs <= capacity_,
                "phasor-кэш переполнен: " << total_abs << " позиций при ёмкости "
                                          << capacity_);
  Tensor s1 = phasor_k_re_.slice(1, length_, incoming);
  Tensor s2 = phasor_k_im_.slice(1, length_, incoming);
  Tensor s3 = phasor_v_re_.slice(1, length_, incoming);
  Tensor s4 = phasor_v_im_.slice(1, length_, incoming);
  ops::copy_into(k_re, &s1);
  ops::copy_into(k_im, &s2);
  ops::copy_into(v_re, &s3);
  ops::copy_into(v_im, &s4);
  *k_re_view = phasor_k_re_.slice(1, 0, total_abs);
  *k_im_view = phasor_k_im_.slice(1, 0, total_abs);
  *v_re_view = phasor_v_re_.slice(1, 0, total_abs);
  *v_im_view = phasor_v_im_.slice(1, 0, total_abs);
}

void KvCache::hyper_summary(Tensor* summary) const {
  LLM_CHECK(summary != nullptr);
  LLM_CHECK_MSG(hyper_rank_ > 0,
                "hyper-кэш не включён (hyper_rank=0)");
  *summary = hyper_summary_;
}

void KvCache::set_hyper_summary(const Tensor& summary) {
  LLM_CHECK_MSG(hyper_rank_ > 0,
                "hyper-кэш не включён (hyper_rank=0)");
  LLM_CHECK_EQ(summary.shape(), hyper_summary_.shape());
  ops::copy_into(summary, &hyper_summary_);
}

void KvCache::register_state(Tensor* state) const {
  LLM_CHECK(state != nullptr);
  LLM_CHECK_MSG(register_count_ > 0,
                "register-кэш не включён (register_count=0)");
  *state = register_state_;
}

void KvCache::set_register_state(const Tensor& state) {
  LLM_CHECK_MSG(register_count_ > 0,
                "register-кэш не включён (register_count=0)");
  LLM_CHECK_EQ(state.shape(), register_state_.shape());
  ops::copy_into(state, &register_state_);
}

void KvCache::advance(int64_t count) {
  LLM_CHECK_GE(count, static_cast<int64_t>(0));
  LLM_CHECK_LE(length_ + count, capacity_);
  length_ += count;
  for (std::size_t layer = 0; layer < step_keys_.size(); ++layer) {
    step_keys_[layer] = Tensor();
    step_values_[layer] = Tensor();
    step_mla_latents_[layer] = Tensor();
    step_mla_ropes_[layer] = Tensor();
  }
}

}  // namespace nn
}  // namespace llm
