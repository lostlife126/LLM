#include "nn/kv_cache.h"

#include <algorithm>

#include "core/check.h"
#include "ops/elementwise.h"

namespace llm {
namespace nn {

KvCache::KvCache(const ModelConfig& config, int64_t batch)
    : main_layers_(config.n_layers),
      module_lengths_(static_cast<std::size_t>(config.mtp_depth), 0),
      batch_(batch),
      capacity_(config.max_seq_len),
      index_dim_(config.dsa() ? config.dsa_head_dim : 0),
      length_(0) {
  LLM_CHECK_GT(batch, static_cast<int64_t>(0));
  // Формы ключей и значений у слоёв могут различаться (глобальные слои Gemma 4
  // шире по голове и имеют свои головы ключей), поэтому они считаются на слой
  // в цикле ниже; скаляры выше — для обычной модели и для MLA.
  // У RG-LRU состояние — вектор ширины рекуррентности, а не матрица на голову.
  const Shape recurrent_shape =
      config.linear_kind == LinearKind::kRgLru
          ? Shape({batch_, config.rg_lru_width()})
          : Shape({batch_, config.linear_v_heads(), config.linear_k_head_dim(),
                   config.linear_v_head_dim()});
  const Shape window_shape(
      {batch_, config.linear_conv_kernel - 1, config.linear_conv_dim()});

  // Сверх основных слоёв — по слоту на модуль MTP: блок модуля всегда обычного
  // внимания. Память под них занята даже без спекулятивной генерации; платить
  // за неё стоит только модели, у которой модули есть.
  for (int64_t layer = 0; layer < config.n_layers + config.mtp_depth; ++layer) {
    const LayerKind kind = layer < config.n_layers ? config.layer_kind(layer)
                                                   : LayerKind::kAttention;
    kinds_.push_back(kind);
    // Выделяется только то, что нужно слою этого вида. Пустые тензоры у
    // чужого слота — не экономия, а защита: обращение к нему отказывает по
    // проверке вида, а не по форме.
    if (kind == LayerKind::kLinearAttention) {
      keys_.push_back(Tensor());
      values_.push_back(Tensor());
      index_keys_.push_back(Tensor());
      LinearState state;
      state.recurrent = Tensor::zeros(recurrent_shape);
      state.window = Tensor::zeros(window_shape);
      linear_.push_back(state);
    } else {
      // Конфигурация слоя: размерность головы и число голов ключей — его.
      const ModelConfig lc =
          layer < config.n_layers ? config.for_layer(layer) : config;
      const int64_t heads = config.mla() ? 1 : lc.n_kv_heads;
      const int64_t key_dim = config.mla() ? config.mla_kv_rank : lc.head_dim();
      const int64_t value_dim =
          config.mla() ? config.mla_rope_dim : lc.head_dim();
      keys_.push_back(
          Tensor::zeros(Shape({batch_, heads, capacity_, key_dim})));
      values_.push_back(
          Tensor::zeros(Shape({batch_, heads, capacity_, value_dim})));
      index_keys_.push_back(
          index_dim_ > 0 ? Tensor::zeros(Shape({batch_, capacity_, index_dim_}))
                         : Tensor());
      linear_.push_back(LinearState());
    }
  }
}

const LinearState& KvCache::linear_state(int64_t layer) const {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(linear_.size()));
  LLM_CHECK_MSG(
      kinds_[static_cast<std::size_t>(layer)] == LayerKind::kLinearAttention,
      "слой " << layer
              << " не линейного внимания: у него в кэше растущие "
                 "ключи и значения, а не состояние");
  return linear_[static_cast<std::size_t>(layer)];
}

void KvCache::store_linear_state(int64_t layer, const LinearState& state) {
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(linear_.size()));
  LLM_CHECK_MSG(
      kinds_[static_cast<std::size_t>(layer)] == LayerKind::kLinearAttention,
      "слой " << layer << " не линейного внимания");
  LinearState& slot = linear_[static_cast<std::size_t>(layer)];
  LLM_CHECK_MSG(state.recurrent.shape() == slot.recurrent.shape(),
                "состояние формы " << state.recurrent.shape() << " вместо "
                                   << slot.recurrent.shape());
  LLM_CHECK_MSG(state.window.shape() == slot.window.shape(),
                "окно свёртки формы " << state.window.shape() << " вместо "
                                      << slot.window.shape());
  slot = state;
}

void KvCache::append(int64_t layer, const Tensor& keys, const Tensor& values,
                     Tensor* keys_view, Tensor* values_view) {
  LLM_CHECK(keys_view != nullptr && values_view != nullptr);
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(keys_.size()));
  // Этот сторож — про СООБЩЕНИЕ, а не про сам отказ, и это стоит сказать
  // прямо: у линейного слоя слот ключей пустой, и срез дальше упал бы и без
  // проверки, только непонятно. Порча это и показала — тест на отказ остался
  // зелёным при снятом стороже. А вот сторож на ЧТЕНИИ состояния ниже
  // предотвращает молчаливую ошибку: пустой слот прошёл бы как «состояния
  // нет», то есть как нули, и слой начинал бы с чистого листа.
  LLM_CHECK_MSG(
      kinds_[static_cast<std::size_t>(layer)] == LayerKind::kAttention,
      "слой " << layer
              << " линейного внимания: ключей и значений он не "
                 "дописывает, у него состояние");
  // Две половины делят всё, кроме последней оси: у MLA она разная.
  LLM_CHECK_MSG(
      keys.rank() == 4 && values.rank() == 4 && keys.dim(0) == values.dim(0) &&
          keys.dim(1) == values.dim(1) && keys.dim(2) == values.dim(2),
      "ключи и значения не согласованы по батчу, головам и длине: "
          << keys.shape() << " и " << values.shape());
  LLM_CHECK_EQ(keys.shape().dim(0), batch_);
  // Форма слота своя у каждого слоя: сверяемся с ней, а не с общими числами.
  const Tensor& key_slot_shape = keys_[static_cast<std::size_t>(layer)];
  const Tensor& value_slot_shape = values_[static_cast<std::size_t>(layer)];
  LLM_CHECK_EQ(keys.shape().dim(1), key_slot_shape.dim(1));
  LLM_CHECK_EQ(keys.shape().dim(3), key_slot_shape.dim(3));
  LLM_CHECK_EQ(values.shape().dim(3), value_slot_shape.dim(3));

  // Слот модуля пишется со своей длины, слот основного слоя — с общей.
  const bool module_slot = layer >= main_layers_;
  const int64_t base =
      module_slot
          ? module_lengths_[static_cast<std::size_t>(layer - main_layers_)]
          : length_;
  const int64_t incoming = keys.shape().dim(2);
  const int64_t total = base + incoming;
  LLM_CHECK_MSG(
      total <= capacity_,
      "кэш переполнен: " << total << " позиций при ёмкости " << capacity_);

  Tensor key_slot =
      keys_[static_cast<std::size_t>(layer)].slice(2, base, incoming);
  Tensor value_slot =
      values_[static_cast<std::size_t>(layer)].slice(2, base, incoming);
  ops::copy_into(keys, &key_slot);
  ops::copy_into(values, &value_slot);

  *keys_view = keys_[static_cast<std::size_t>(layer)].slice(2, 0, total);
  *values_view = values_[static_cast<std::size_t>(layer)].slice(2, 0, total);
}

void KvCache::append_index(int64_t layer, const Tensor& keys,
                           Tensor* keys_view) {
  LLM_CHECK(keys_view != nullptr);
  LLM_CHECK_MSG(index_dim_ > 0, "ключей индексатора нет: DSA выключено");
  LLM_CHECK_GE(layer, static_cast<int64_t>(0));
  LLM_CHECK_LT(layer, static_cast<int64_t>(index_keys_.size()));
  LLM_CHECK_MSG(index_keys_[static_cast<std::size_t>(layer)].defined(),
                "слой " << layer
                        << " не обычного внимания: ключей "
                           "индексатора у него нет");
  LLM_CHECK_MSG(
      keys.rank() == 3 && keys.dim(0) == batch_ && keys.dim(2) == index_dim_,
      "ключи индексатора формы " << keys.shape() << ", а ждали (" << batch_
                                 << ", seq, " << index_dim_ << ")");
  const bool module_slot = layer >= main_layers_;
  const int64_t base =
      module_slot
          ? module_lengths_[static_cast<std::size_t>(layer - main_layers_)]
          : length_;
  const int64_t incoming = keys.dim(1);
  const int64_t total = base + incoming;
  LLM_CHECK_MSG(total <= capacity_, "кэш переполнен: " << total
                                                       << " позиций при "
                                                          "ёмкости "
                                                       << capacity_);
  Tensor slot =
      index_keys_[static_cast<std::size_t>(layer)].slice(1, base, incoming);
  ops::copy_into(keys, &slot);
  *keys_view = index_keys_[static_cast<std::size_t>(layer)].slice(1, 0, total);
}

void KvCache::reset() {
  length_ = 0;
  std::fill(module_lengths_.begin(), module_lengths_.end(), 0);
  // Состояния обнуляются, и это не перестраховка. У ключей со значениями
  // обнулять нечего: читается только записанный префикс длиной length_, и
  // сброс длины сам отрезает прошлое. А состояние читается ЦЕЛИКОМ, и
  // оставленное от прошлого запроса подмешалось бы в новый — связно и неверно.
  for (std::size_t i = 0; i < linear_.size(); ++i) {
    if (kinds_[i] != LayerKind::kLinearAttention) {
      continue;
    }
    linear_[i].recurrent = Tensor::zeros(linear_[i].recurrent.shape());
    linear_[i].window = Tensor::zeros(linear_[i].window.shape());
  }
}

void KvCache::advance(int64_t count) {
  LLM_CHECK_GE(count, static_cast<int64_t>(0));
  LLM_CHECK_LE(length_ + count, capacity_);
  length_ += count;
}

void KvCache::truncate(int64_t length) {
  LLM_CHECK_MSG(length >= 0 && length <= length_,
                "откат кэша до " << length << " при длине " << length_
                                 << ": можно только назад");
  length_ = length;
}

int64_t KvCache::module_length(int64_t depth) const {
  LLM_CHECK_MSG(
      depth >= 1 && depth <= static_cast<int64_t>(module_lengths_.size()),
      "модуль MTP " << depth << " вне 1.." << module_lengths_.size());
  return module_lengths_[static_cast<std::size_t>(depth - 1)];
}

void KvCache::advance_module(int64_t depth, int64_t count) {
  const int64_t current = module_length(depth);
  LLM_CHECK_GE(count, static_cast<int64_t>(0));
  LLM_CHECK_LE(current + count, capacity_);
  module_lengths_[static_cast<std::size_t>(depth - 1)] = current + count;
}

void KvCache::truncate_module(int64_t depth, int64_t length) {
  const int64_t current = module_length(depth);
  LLM_CHECK_MSG(length >= 0 && length <= current,
                "откат кэша модуля до " << length << " при длине " << current);
  module_lengths_[static_cast<std::size_t>(depth - 1)] = length;
}

}  // namespace nn
}  // namespace llm
