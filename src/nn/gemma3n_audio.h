// Звуковая башня Gemma 3n: энкодер в духе Universal Speech Model (конформер) и
// проектор в ширину языковой модели.
//
// Источники (все прочитаны): modeling_gemma3n.py (Gemma3nAudioEncoder,
// Gemma3nAudioSubSampleConvProjection, Gemma3nAudioSSCPConvBlock,
// Gemma3nAudioCumulativeGroupNorm, Gemma3nAudioConformerBlock,
// Gemma3nAudioConformerFeedForward, Gemma3nAudioConformerAttention,
// Gemma3nAudioAttention, Gemma3nAudioRelativePositionEmbedding,
// Gemma3nAudioConformerLightConv1d, Gemma3nMultimodalEmbedder),
// configuration_gemma3n.py.
//
// Устройство. Мел-кадры (T, 128) проходят две свёртки 3x3 шага 2 (время и
// частота; время дополняется только снизу, k - 1 нулями, частота по одному
// слева и справа), каждая — без свободного члена, с накопительной групповой
// нормировкой (статистики по всем (частота, канал) в шаге времени и по всем
// шагам до него включительно) и ReLU; потом линейная проекция (F * C) ->
// hidden. Блок конформера: полублок FFN (RMSNorm, 4x, SiLU, RMSNorm, вес 0.5
// к остатку), локальное внимание, лёгкая свёртка (GLU, depthwise причинная
// свёртка ядра 5), второй полублок FFN, ограничение значений, RMSNorm. На
// выходе берётся каждый conf_reduction_factor-й кадр.
//
// Внимание у них считается блоками по chunk_size запросов с контекстом
// chunk_size + left + right ключей, а видимое множество каждого запроса —
// [t - (left - 1), t + right]. Мы считаем сразу по запросам, а не по блокам:
// это то же множество ключей и те же оценки (см. вывод в .cpp), а блочная
// раскладка нужна им ради XLA.
//
// Проектор (Gemma3nMultimodalEmbedder): мягкие токены — RMSNorm с весом,
// проекция, RMSNorm без веса; жёсткие (id из словаря модальности) — сначала
// строка таблицы (vocab_size x hidden) и своя RMSNorm.

#ifndef LLM_NN_GEMMA3N_AUDIO_H_
#define LLM_NN_GEMMA3N_AUDIO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/tensor.h"
#include "nn/vision.h"

namespace llm {
namespace nn {

// Описание звуковой башни. Имена полей — те же, что у Gemma3nAudioConfig в
// transformers (conf_* — конформер, sscp_* — «sub-sample convolution
// projection», две свёртки в начале), значения по умолчанию — класса. Все они
// читаются из config.json как есть; единственное, чего в файле нет, —
// text_hidden: ширину языковой модели вызывающий берёт у текстовой части.
struct Gemma3nAudioConfig {
  // Словарь жёстких токенов модальности: vocab_size строк таблицы, номер
  // токена в тексте — vocab_offset + номер строки. Заглушки и специальные
  // токены звука лежат в конце словаря текста (262272 и выше).
  int64_t vocab_size = 128;
  int64_t vocab_offset = 262144 + 128;
  // Число мел-полос на кадр (ширина входа первой свёртки по частоте).
  int64_t input_feat_size = 128;
  // Ширина потока конформера и размер выхода башни до проектора.
  int64_t hidden_size = 1536;
  float rms_norm_eps = 1e-6f;
  // Значения перед нормировками и после проекций ограничиваются по модулю этим
  // числом. У выпущенных моделей оно 1e10, то есть практически ничего не
  // делает, но это часть вычисления, и при малом значении (в тестах) результат
  // меняется.
  float gradient_clipping = 1e10f;
  // Внимание локальное: запрос видит ключи в окне [t - (left - 1), t + right];
  // chunk_size — размер блока запросов у них (нам не нужен, но он входит в
  // размер контекста и потому проверяется при сверке с блочным эталоном).
  int64_t conf_attention_chunk_size = 12;
  int64_t conf_attention_context_left = 13;
  int64_t conf_attention_context_right = 0;
  // Мягкий предел оценок внимания: cap * tanh(x / cap).
  float conf_attention_logit_cap = 50.0f;
  int64_t conf_num_attention_heads = 8;
  int64_t conf_num_hidden_layers = 12;
  // Ядро depthwise-свёртки лёгкого блока (причинное: смотрит только назад).
  int64_t conf_conv_kernel_size = 5;
  // Из выхода берётся каждый reduction-й кадр. Арифметика настоящей модели:
  // 100 мел-кадров в секунду, две свёртки шага 2 по времени дают 25, ещё
  // деление на 4 — 6.25 кадра в секунду, то есть 30 секунд звука — 188
  // мягких токенов (audio_soft_tokens_per_image).
  int64_t conf_reduction_factor = 4;
  // Вес остатка у полублоков FFN: x + 0.5 * FFN(x), как у Macaron-конформера.
  float conf_residual_weight = 0.5f;
  // Каналы двух начальных свёрток и их eps нормировки.
  int64_t sscp_channels[2] = {128, 32};
  float sscp_group_norm_eps = 1e-3f;
  int64_t sscp_kernel[2][2] = {{3, 3}, {3, 3}};  // (время, частота)
  int64_t sscp_stride[2][2] = {{2, 2}, {2, 2}};
  // Ширина языковой модели: проектор переводит в неё.
  int64_t text_hidden = 2048;

  int64_t head_dim() const { return hidden_size / conf_num_attention_heads; }
  int64_t max_backward() const {
    return conf_attention_context_left > 1 ? conf_attention_context_left - 1
                                           : 0;
  }
  void validate() const;
};

// Звуковая башня Gemma 3n целиком: от мел-кадров до строк в ширине языковой
// модели. Три части, и все они здесь:
//   1. encode: свёртки с накопительной нормировкой -> линейная проекция ->
//      блоки конформера -> прореживание;
//   2. embed_soft: проектор мягких признаков (то, что идёт на места заглушек
//      звука в тексте);
//   3. embed_hard: проектор жёстких токенов (строка таблицы словаря звука —
//      так в тексте записаны специальные токены вроде eoa).
// Батча нет: звук обрабатывается по одному. Все веса — обучаемые листья
// автограда, поэтому через башню идёт градиент (проверено тестом), хотя
// обучать её никто не обещал. Раскладка весов — «вход, выход» (как у всех наших
// Linear), имена для файла отдают tower_parameters и embedder_parameters.
class Gemma3nAudioEncoder {
 public:
  Gemma3nAudioEncoder(const Gemma3nAudioConfig& config, uint64_t seed);
  const Gemma3nAudioConfig& config() const { return config_; }

  // mel — (кадры, input_feat_size); invalid[t] != 0 — кадр заполнитель (так
  // же, как ~mask у них: у них True означает «заполнитель»). Выход —
  // (кадров после свёрток и прореживания, hidden_size), строки заполнителей
  // обнулены; out_invalid получает маску выхода.
  autograd::Var encode(const Tensor& mel, const std::vector<char>& invalid,
                       std::vector<char>* out_invalid) const;

  // Мягкие токены -> ширина языковой модели.
  autograd::Var embed_soft(const autograd::Var& hidden) const;
  // Жёсткие токены: ids — номера внутри словаря модальности (id -
  // vocab_offset).
  autograd::Var embed_hard(const std::vector<int32_t>& ids) const;

  // Имена без приставок: audio_tower.* — tower_parameters, embed_audio.* —
  // embedder_parameters.
  std::vector<VisionParameter> tower_parameters();
  std::vector<VisionParameter> embedder_parameters();

 private:
  // Полублок FFN конформера: RMSNorm, расширение в 4 раза, SiLU, сужение,
  // RMSNorm, остаток с весом conf_residual_weight.
  struct FeedForward {
    autograd::Var pre_norm, w1, w2, post_norm;
  };
  // Один блок конформера в порядке прохода: FFN, внимание (q/k/v, масштаб по
  // измерениям, проекция относительной позиции, выход и две нормировки),
  // лёгкая свёртка (две RMSNorm, GLU-вход, depthwise-ядро, выход) и второй
  // FFN, затем RMSNorm блока.
  struct Block {
    FeedForward start, end;
    autograd::Var attn_pre_norm, q, k, v, per_dim_scale, pos_proj, post,
        attn_post_norm;
    autograd::Var conv_pre_norm, linear_start, depthwise, conv_norm, linear_end;
    autograd::Var norm;
  };

  autograd::Var attention(const Block& block, const autograd::Var& x,
                          const std::vector<char>& invalid) const;

  Gemma3nAudioConfig config_;
  autograd::Var conv_weight_[2];
  autograd::Var conv_norm_[2];
  autograd::Var input_proj_;
  std::vector<Block> blocks_;
  autograd::Var embedding_, hard_norm_, soft_norm_, projection_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_GEMMA3N_AUDIO_H_
