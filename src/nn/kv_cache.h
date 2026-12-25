// Кэш ключей и значений.
//
// При генерации модель вызывается по одному токену за раз, и без кэша каждый
// вызов пересчитывал бы ключи и значения для всего уже написанного текста.
// Стоимость генерации n токенов была бы квадратичной по n, причём с большим
// множителем: это полный прямой проход модели на каждом шаге.
//
// Кэш хранит ключи и значения прошлых позиций, и новый шаг досчитывает только
// свою строку. Расплата — память: batch * kv_heads * ctx * head_dim float на
// каждый слой, вдвое (ключи и значения). Именно ради этого числа придумано
// GQA: голов ключей меньше, чем голов запросов, и кэш во столько же раз
// меньше.
//
// Запросы не кэшируются: запрос нужен только на своём шаге и больше никогда.
//
// Реализованы две экономии памяти:
//   - shared-KV и linear_attention-слои не резервируют собственные буферы
//     (shared читает буфер слоя-источника, linear хранит только своё
//     рекуррентное состояние);
//   - локальные (sliding-window) слои хранят кольцо из последних window
//     позиций, а не весь max_seq_len; при чтении/записи выдаётся окно с
//     поправкой key_offset, которую Attention передаёт в маску.

#ifndef LLM_NN_KV_CACHE_H_
#define LLM_NN_KV_CACHE_H_

#include <cstdint>
#include <vector>

#include "core/tensor.h"
#include "nn/config.h"

namespace llm {
namespace nn {

class KvCache {
 public:
  KvCache(const ModelConfig& config, int64_t batch);

  // Начать сначала, не освобождая память: буферы переиспользуются между
  // запросами. Рекуррентное состояние Gated DeltaNet тоже обнуляется.
  void reset();

  int64_t length() const { return length_; }
  int64_t capacity() const { return capacity_; }
  int64_t batch() const { return batch_; }

  // Фактический размер KV-буферов в байтах (только слои с собственными K/V;
  // shared- и linear_attention-слои ничего не занимают).
  int64_t kv_bytes() const;

  // Абсолютная позиция первого ключа в последнем выданном для слоя виде.
  // Для глобальных слоёв всегда 0; для кольцевых локальных слоёв растёт по
  // мере вытеснения старых позиций. Нужна Attention для корректной маски.
  int64_t key_offset(int64_t layer) const;

  // Дописывает ключи и значения нового блока позиций для указанного слоя и
  // возвращает вид на накопленный/видимый префикс, включая только что
  // дописанное.
  //
  // keys и values имеют форму (batch, kv_heads, seq, head_dim). Для
  // глобального слоя результат — (batch, kv_heads, length() + seq, head_dim);
  // для локального — окно не длиннее sliding_window (временный вид может быть
  // на seq длиннее окна, чтобы обслужить prefill; после шага в кольце
  // остаются последние window позиций).
  //
  // Длина кэша здесь НЕ меняется: все слои дописывают один и тот же блок
  // позиций, и сдвигать длину можно только после последнего из них — иначе
  // второй слой считал бы, что первый уже сдвинул позицию.
  void append(int64_t layer, const Tensor& keys, const Tensor& values,
              Tensor* keys_view, Tensor* values_view);

  // Читает накопленный префикс слоя-источника length() + extra без записи.
  // Нужен shared-KV слоям: они не пишут собственные ключи, а смотрят в кэш
  // слоя-источника, который уже дописал текущий блок позиций.
  void read(int64_t layer, int64_t extra, Tensor* keys_view,
            Tensor* values_view);

  // DeepSeek MLA: вместо полных K/V хранит латент (batch, seq, mla_kv_rank)
  // и общий decoupled RoPE-ключ (batch, seq, mla_rope_dim). Возвращает виды
  // на накопленный префикс, включая текущий блок.
  void append_mla(int64_t layer, const Tensor& latent, const Tensor& k_rope,
                  Tensor* latent_view, Tensor* rope_view);

  // Cross-layer memory bus: дописывает банк раннего слоя (batch, seq, rank)
  // и возвращает вид на накопленный префикс (batch, length()+seq, rank).
  void append_cross_memory(const Tensor& bank, Tensor* bank_view);

  // Event memory: префикс (keys, values, gate_logs) для прошлых позиций и
  // дописывание блока новых событий.
  void event_memory_prefix(Tensor* keys, Tensor* values,
                           Tensor* gate_logs) const;
  void append_event_memory(const Tensor& keys, const Tensor& values,
                           const Tensor& gate_logs, Tensor* keys_view,
                           Tensor* values_view, Tensor* gates_view);

  // Иерархическая сегментация: состояние fine/coarse (batch, 1, d_model).
  void segment_states(Tensor* fine, Tensor* coarse) const;
  void set_segment_states(const Tensor& fine, const Tensor& coarse);

  // Phasor attention: префикс комплексных K/V (re, im) и дописывание блока.
  void phasor_prefix(Tensor* k_re, Tensor* k_im, Tensor* v_re,
                     Tensor* v_im) const;
  void append_phasor(const Tensor& k_re, const Tensor& k_im,
                     const Tensor& v_re, const Tensor& v_im,
                     Tensor* k_re_view, Tensor* k_im_view,
                     Tensor* v_re_view, Tensor* v_im_view);

  // Context-to-weights: causal EMA-саммари (batch, 1, d_model).
  void hyper_summary(Tensor* summary) const;
  void set_hyper_summary(const Tensor& summary);

  // Register file: состояние (batch, register_count, register_rank).
  void register_state(Tensor* state) const;
  void set_register_state(const Tensor& state);

  // Сдвигает длину после того, как все слои дописали свой блок.
  void advance(int64_t count);

  // Состояние Gated DeltaNet для linear_attention-слоёв Qwen3.5: история
  // свёртки (batch, conv_kernel - 1, conv_dim) и рекуррентное состояние
  // (batch, num_value_heads, key_head_dim, value_head_dim).
  const Tensor& linear_conv_state(int64_t layer) const;
  const Tensor& linear_recurrent_state(int64_t layer) const;
  void write_linear_state(int64_t layer, const Tensor& conv_state,
                          const Tensor& recurrent_state);

  // Qwen4 PLE: история dilated depthwise conv
  // (batch, (ple_conv_kernel_size - 1) * ngram_size, hc_count * d_model) и
  // последние ngram_size - 1 id токенов (batch * context_len) для PLE-слоя.
  bool has_ple_state(int64_t layer) const;
  const Tensor& ple_conv_state(int64_t layer) const;
  void write_ple_conv_state(int64_t layer, const Tensor& state);
  void read_ple_token_state(int64_t layer, std::vector<int32_t>* state) const;
  void write_ple_token_state(int64_t layer,
                             const std::vector<int32_t>& state);

 private:
  std::vector<Tensor> keys_;
  std::vector<Tensor> values_;
  // MLA-слои: (batch, capacity, mla_kv_rank) и (batch, capacity, mla_rope_dim).
  std::vector<Tensor> mla_latents_;
  std::vector<Tensor> mla_ropes_;
  // Cross-layer memory bus: (batch, capacity, cross_memory_rank).
  Tensor cross_memory_bank_;
  // Event memory: (batch, capacity, event_memory_rank) и логиты гейтов
  // (batch, capacity).
  Tensor event_memory_keys_;
  Tensor event_memory_values_;
  Tensor event_memory_gates_;
  Tensor segment_fine_state_;
  Tensor segment_coarse_state_;
  Tensor phasor_k_re_;
  Tensor phasor_k_im_;
  Tensor phasor_v_re_;
  Tensor phasor_v_im_;
  Tensor hyper_summary_;
  Tensor register_state_;
  std::vector<Tensor> linear_conv_states_;
  std::vector<Tensor> linear_recurrent_states_;
  std::vector<uint8_t> has_linear_state_;
  // Qwen4 PLE: состояние свёртки и n-граммный контекст по слоям.
  std::vector<Tensor> ple_conv_states_;
  std::vector<std::vector<int32_t>> ple_token_states_;
  int64_t ple_context_len_ = 0;
  int32_t ple_eos_fill_ = 0;
  // Есть ли у слоя собственный KV-буфер (не shared, не linear_attention, не MLA).
  std::vector<uint8_t> has_own_kv_;
  std::vector<uint8_t> has_mla_;
  // Ёмкость буфера слоя: max_seq_len или min(max_seq_len, sliding_window).
  std::vector<int64_t> layer_capacities_;
  // Абсолютная позиция первого ключа в последнем выданном виде слоя.
  std::vector<int64_t> layer_bases_;
  // Временные виды текущего шага: нужны shared-слоям, читающим источник после
  // того, как источник уже дописал блок (у локального слоя вид может быть
  // шире постоянного кольца на длину prefill-блока).
  std::vector<Tensor> step_keys_;
  std::vector<Tensor> step_values_;
  std::vector<Tensor> step_mla_latents_;
  std::vector<Tensor> step_mla_ropes_;
  // Размерность головы своя у каждого слоя (Gemma 4: SWA/global).
  std::vector<int64_t> layer_head_dims_;
  int64_t batch_;
  int64_t capacity_;
  int64_t kv_heads_;
  int64_t head_dim_;
  int64_t mla_kv_rank_;
  int64_t mla_rope_dim_;
  int64_t cross_memory_rank_;
  int64_t event_memory_rank_;
  int64_t segment_rank_;
  int64_t phasor_rank_;
  int64_t hyper_rank_;
  int64_t register_count_;
  int64_t register_rank_;
  int64_t length_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_KV_CACHE_H_
