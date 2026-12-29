// Модель: Llama-style трансформер.
//
//   tok_emb -> L x [ x += attn(rms_norm(x)) ; x += ffn(rms_norm(x)) ]
//           -> rms_norm -> lm_head
//
// Все слои — обычные структуры, а не иерархия с виртуальными методами.
// Полиморфизм здесь ничего не даёт: набор слоёв фиксирован и известен на
// этапе компиляции, а виртуальные вызовы только спрятали бы поток данных.
//
// Параметры собираются с именами. Имя нужно и оптимизатору (чтобы различать
// веса и нормировки), и чекпоинтам, и отладке: увидеть, у какого именно
// параметра взорвался градиент, гораздо полезнее, чем увидеть его номер.

#ifndef LLM_NN_MODEL_H_
#define LLM_NN_MODEL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/random.h"
#include "nn/config.h"
#include "nn/diagnostics.h"
#include "nn/kv_cache.h"
#include "nn/lora.h"

namespace llm {
namespace nn {

struct NamedParameter {
  std::string name;
  autograd::Var* value;
};

// Ключи и значения, посчитанные в прямом проходе слоя с собственным KV.
// Нужны shared-KV слоям Gemma 4: они переиспользуют K/V слоя-источника (при
// обучении — из этого же прохода, при генерации — из KV-кэша).
struct SharedKvState {
  bool ready = false;
  autograd::Var keys;
  autograd::Var values;
};

// Нормировка, скрывающая выбор между RMSNorm и LayerNorm.
//
// Вынесена в отдельный класс именно ради сравнения: слоям всё равно, чем
// нормировать, а у LayerNorm есть свободный член, которого у RMSNorm нет, и
// без этой обёртки развилка расползлась бы по всем местам, где стоит
// нормировка.
class Norm {
 public:
  Norm() {}
  explicit Norm(const ModelConfig& config, Rng* rng);

  autograd::Var forward(const autograd::Var& input) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  // При дообучении адаптерами масштабы нормировок обычно тоже замораживают:
  // их мало, но менять их значит менять поведение модели глобально, а не
  // точечно.
  void freeze();

 private:
  NormKind kind_ = NormKind::kRmsNorm;
  float eps_ = 1e-5f;
  autograd::Var weight_;
  autograd::Var bias_;  // существует только у LayerNorm
};

// Линейный слой с необязательным свободным членом.
//
// Веса хранятся как (вход, выход), а не (выход, вход), как в PyTorch. Тогда
// прямой проход — это просто x * W (+ bias), без транспонирования на каждом
// вызове. Bias нужен Qwen2/Qwen2.5 (у q/k/v проекций); у остальных он не
// создаётся.
//
// Умеет нести низкоранговый адаптер (LoRA). Идея: вместо того чтобы двигать
// всю матрицу весов, к ней прибавляется произведение двух узких матриц
// A (вход x r) и B (r x выход). При r в несколько единиц обучаемых параметров
// становится в десятки раз меньше, а исходные веса не меняются вовсе — их
// можно держать в одном экземпляре и навешивать разные адаптеры под разные
// задачи.
class Linear {
 public:
  Linear() {}
  Linear(int64_t in_features, int64_t out_features, float init_std, Rng* rng,
         bool use_bias = false);

  autograd::Var forward(const autograd::Var& input) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  // Замораживает базовый вес: он остаётся значением, но перестаёт быть узлом
  // графа, и градиент до него не доходит.
  void freeze();

  // Навешивает адаптер ранга rank. Масштаб вклада — alpha / rank: так смена
  // ранга не требует заново подбирать скорость обучения.
  void enable_lora(int64_t rank, float alpha, Rng* rng);

  bool has_lora() const { return has_lora_; }

  // Вплавляет адаптер в базовый вес и убирает его. Нужно перед выкладыванием
  // модели: после слияния инференс идёт без всяких дополнительных умножений,
  // как будто адаптера и не было.
  void merge_lora();

  // 96_a1: чтение/замена значений веса (in_features x out_features,
  // row-major) без доступа к графу Var. Нужно внешней инициализации lm_head.
  std::vector<float> weight_values() const;
  void set_weight_values(const std::vector<float>& values);

 private:
  autograd::Var weight_;
  autograd::Var bias_;
  autograd::Var lora_a_;
  autograd::Var lora_b_;
  float lora_scale_ = 0.0f;
  bool has_lora_ = false;
  bool has_bias_ = false;
};

// Qwen4 Gated Residual / hyper-connection (modeling_qwen4_moe.py
// Qwen4MoeTextGatedResidual, L1511-1539).
//
// На вход получает trunk (batch, seq, hc_count * d_model), группированно
// нормирует каждый из hc_count потоков RMSNorm с весом (1 + w), затем
// low-rank mixer:
//   mix = sigmoid(up(silu(down(hn) / hc_count)))
//   mixed_input = mean_s(mix_s * hn_s)
// При use_combine=true дополнительно возвращает residual (входной trunk) и
// injection_weights = 2 * sigmoid(block_inject(hn) / hc_count).
class GatedResidual {
 public:
  GatedResidual() {}
  GatedResidual(const ModelConfig& config, bool use_combine, Rng* rng);

  // use_combine=true: mixed_input + residual + injection_weights.
  autograd::Var forward_combine(const autograd::Var& hyper_input,
                                autograd::Var* residual,
                                autograd::Var* injection_weights) const;
  // use_combine=false: только mixed_input (финальный mixer перед lm_head).
  autograd::Var forward_mixer(const autograd::Var& hyper_input) const;

  void collect(const std::string& prefix, std::vector<NamedParameter>* out);
  void freeze();

 private:
  autograd::Var normalize(const autograd::Var& hyper_input) const;
  autograd::Var mix_from_normalized(const autograd::Var& normalized) const;

  bool use_combine_ = true;
  int64_t hc_count_ = 0;
  int64_t d_model_ = 0;
  float eps_ = 1e-6f;
  autograd::Var norm_weight_;
  Linear input_mix_weight_down_;
  Linear input_mix_weight_up_;
  Linear block_inject_weight_;
};

// Qwen4 PLE / hashed n-gram embedding (modeling_qwen4_moe.py
// Qwen4MoeTextNGramEmbedding L789-901, Qwen4MoeTextPLELayer L905-985).
//
// Для слоёв из ple_layer_ids (1-based): n-граммный эмбеддинг (биграммы и
// триграммы, детерминированные простые размеры голов и splitmix64-множители,
// сброс контекста на EOS), проекции key/value, grouped RMSNorm (1+w),
// гейт sign(g)*sqrt(max(|g|,1e-6)), sigmoid(gate)*value, dilated depthwise
// conv (dilation = ngram_size) + SiLU и residual. Выход (B,S,hc*d).
class Qwen4Ple {
 public:
  Qwen4Ple() {}
  Qwen4Ple(const ModelConfig& config, int64_t layer, int64_t ple_layer_index,
           Rng* rng);

  autograd::Var forward(const autograd::Var& hidden_states,
                        const std::vector<int32_t>& ids, int64_t batch,
                        int64_t seq, KvCache* cache) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);
  void freeze();

 private:
  int64_t layer_ = 0;
  int64_t ple_layer_index_ = 0;
  int64_t ngram_size_ = 0;
  int64_t context_len_ = 0;
  int64_t heads_per_ngram_ = 0;
  int64_t ngram_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t embed_dim_ = 0;
  int64_t hidden_size_ = 0;
  int64_t hc_count_ = 0;
  int64_t hc_dim_ = 0;
  int64_t conv_kernel_ = 0;
  int64_t conv_dilation_ = 0;
  int64_t conv_state_len_ = 0;
  int64_t eos_token_id_ = 0;
  int32_t eos_fill_ = 0;
  float eps_ = 1e-6f;
  std::vector<int64_t> head_vocab_sizes_;
  std::vector<int64_t> head_offsets_;
  std::vector<uint64_t> layer_multipliers_;
  autograd::Var ngram_embedding_;
  Linear key_proj_;
  Linear value_proj_;
  autograd::Var norm_key_;
  autograd::Var norm_query_;
  autograd::Var norm_conv_;
  autograd::Var conv_weight_;
};

// Размножение голов ключей и значений для GQA.
//
// Вынесено из класса и открыто ради тестов: раскладка голов — это то место,
// где легко ошибиться незаметно. Обе возможные раскладки дают работающую
// модель, обученную с нуля, но соответствие между головами запросов и ключей
// у них разное.
//
// input: (batch, kv_heads, seq, head_dim) -> (batch, kv_heads * repeats, seq,
// head_dim), где голова запроса h пользуется головой ключей h / repeats.
autograd::Var repeat_kv(const autograd::Var& input, int64_t batch,
                        int64_t kv_heads, int64_t repeats, int64_t seq,
                        int64_t head_dim);

class Attention {
 public:
  Attention() {}
  Attention(const ModelConfig& config, Rng* rng);
  Attention(const ModelConfig& config, int64_t layer, Rng* rng);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

  // position_offset — абсолютная позиция первого запроса. При обучении нуль,
  // при генерации с KV-кэшем равен длине уже накопленного контекста.
  //
  // cache задаётся только при генерации: тогда input содержит лишь новые
  // позиции, а ключи и значения всех прошлых берутся из кэша. Градиент через
  // кэш не идёт, поэтому этот путь допустим только с выключенной лентой.
  //
  // kv_states — состояния по слоям для shared-KV Gemma 4: слой с собственным
  // KV сохраняет туда ключи/значения, shared-слой читает источник.
  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        KvCache* cache = nullptr, int64_t layer = 0,
                        ForwardStats* stats = nullptr,
                        std::vector<SharedKvState>* kv_states = nullptr,
                        bool bidirectional = false) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

 private:
  autograd::Var split_heads(const autograd::Var& input, int64_t batch,
                            int64_t seq, int64_t heads, int64_t head_dim) const;
  // DeepSeek MLA: K/V восстанавливаются из латента, q/k rope — decoupled.
  autograd::Var forward_mla(const autograd::Var& input, int64_t position_offset,
                            KvCache* cache, int64_t layer,
                            ForwardStats* stats,
                            std::vector<SharedKvState>* kv_states,
                            bool bidirectional = false) const;

  ModelConfig config_;
  int64_t layer_ = 0;
  bool has_kv_ = true;
  Linear query_;
  Linear key_;
  Linear value_;
  Linear output_;
  // Параметры MLA (существуют только при config_.uses_mla()).
  Linear mla_kv_down_;
  Linear mla_k_up_;
  Linear mla_v_up_;
  Linear mla_q_rope_;
  Linear mla_k_rope_;
  autograd::Var mla_kv_norm_;
  // Масштабы нормировки запросов и ключей; существуют только при qk_norm.
  autograd::Var query_norm_;
  autograd::Var key_norm_;
  // Единичный вес для RMSNorm без веса на значениях (Gemma 4).
  autograd::Var value_norm_;
  // Делители частот RoPE от rope_scaling; пусто — обычный RoPE.
  std::vector<float> rope_divisors_;
  // Множители для частичного RoPE: первые partial_dim/2 пар вращаются с
  // частотой, посчитанной по partial_dim, остальные помечены > 1e10 и
  // остаются без поворота.
  std::vector<float> partial_rope_factors_;
  // Low-rank поправки к заимствованным K/V у shared-KV слоёв Tessera.
  // Существуют только при !has_kv_ && config.shared_kv_rank > 0.
  autograd::Var shared_key_a_;
  autograd::Var shared_key_b_;
  autograd::Var shared_value_a_;
  autograd::Var shared_value_b_;
};

// Gated DeltaNet — linear_attention-слой Qwen3.5.
//
// Вход проходит через depthwise causal conv1d (kernel=4) с SiLU, q/k
// нормируются по L2, затем рекуррентное состояние на голову обновляется по
// gated delta rule; выход нормируется gated RMSNorm (умножением на silu(z)) и
// проецируется обратно в d_model.
class LinearAttention {
 public:
  LinearAttention() {}
  LinearAttention(const ModelConfig& config, int64_t layer, Rng* rng);

  autograd::Var forward(const autograd::Var& input, KvCache* cache = nullptr,
                        int64_t layer = 0, ForwardStats* stats = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

 private:
  ModelConfig config_;
  int64_t layer_ = 0;
  Linear qkv_;
  Linear z_;
  Linear alpha_;
  Linear beta_;
  Linear out_;
  // Вес depthwise conv1d: (conv_dim, conv_kernel); раскладка совпадает с
  // HF Conv1d.weight и GGUF ssm_conv1d.weight без перестановки элементов.
  autograd::Var conv_weight_;
  autograd::Var dt_bias_;
  autograd::Var a_log_;
  autograd::Var norm_weight_;
};

// FFN: либо SwiGLU, либо обычный двухматричный слой с GELU.
//
// У SwiGLU три матрицы: вентиль silu(gate(x)) умножается на up(x)
// поэлементно, то есть сеть сама решает, какие каналы пропустить дальше, а
// какие подавить, и решение зависит от входа. У варианта с GELU две матрицы и
// никакого вентиля — так было в исходном трансформере.
//
// Чтобы сравнение было о устройстве, а не о размере, ширину второго варианта
// берут в полтора раза больше: тогда числа параметров совпадают.
class Mlp {
 public:
  Mlp() {}
  Mlp(const ModelConfig& config, Rng* rng);
  Mlp(const ModelConfig& config, int64_t layer, Rng* rng);

  autograd::Var forward(const autograd::Var& input,
                        ForwardStats* stats = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();

 private:
  FfnKind kind_ = FfnKind::kSwiGlu;
  Linear gate_;  // существует у SwiGLU и GeGLU
  Linear up_;
  Linear down_;
};

// DeepSeekMoE: fine-grained routed experts + shared experts.
//
// router (d_model -> n_routed_experts) выбирает top_k экспертов на токен;
// веса выбранных нормируются (softmax или sigmoid-скоринг), вклад суммируется;
// shared-эксперты добавляются всегда (эквивалентно одному Mlp шириной
// moe_ffn_hidden * n_shared_experts). Для V2 при aux_losses != nullptr
// добавляется aux-loss балансировки нагрузки.
// Накопленная статистика одного MoE-слоя для глобального Switch-aux-loss
// (Qwen4: одна нормировка по всем слоям сразу). hits — число попаданий
// эксперта в top-k за слой, mean_probs — средние вероятности роутера (узел
// ленты для обратного прохода).
struct MoEAuxLayerStats {
  int64_t n_experts = 0;
  int64_t tokens = 0;
  std::vector<double> hits;
  autograd::Var mean_probs;
};

class MoEFeedForward {
 public:
  MoEFeedForward() {}
  MoEFeedForward(const ModelConfig& config, int64_t layer, Rng* rng);

  autograd::Var forward(const autograd::Var& input,
                        ForwardStats* stats = nullptr,
                        std::vector<autograd::Var>* aux_losses = nullptr,
                        std::vector<MoEAuxLayerStats>* aux_stats = nullptr) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);
  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();
  // Aux-loss-free балансировка DeepSeek-V3: сдвигает balance_bias_ по
  // загрузке экспертов на последнем обучающем forward (вызывается после
  // optimizer.step()).
  void update_balance_bias();

 private:
  ModelConfig config_;
  int64_t layer_ = 0;
  Linear router_;
  std::vector<Mlp> experts_;
  Mlp shared_;
  bool has_shared_ = false;
  // Скалярный sigmoid-гейт shared-эксперта (Qwen4, moe_shared_sigmoid_gate).
  Linear shared_gate_;
  // Балансировочный bias выбора экспертов (non-trainable, создаётся при
  // moe_balance_bias_gamma > 0): прибавляется к sigmoid-скорингу только при
  // выборе top-k, в гейт не входит.
  autograd::Var balance_bias_;
  mutable std::vector<double> pending_counts_;
  mutable int64_t pending_tokens_ = 0;
};

// Блок трансформера.
//
// Пре-нормировка: нормируется вход подслоя, а к результату прибавляется
// НЕнормированный остаток. Пост-нормировка: нормируется уже сумма.
//
// Порядок существен. При пост-нормировке нормировка стоит на пути остатка, и
// градиент на каждом слое проходит через неё. При пре-нормировке путь остатка
// от выхода до входа — чистое сложение, и градиент доходит до первого слоя без
// искажений. Насколько это важно на четырёх слоях — вопрос к замеру, а не к
// рассуждению.
class Block {
 public:
  Block() {}
  Block(const ModelConfig& config, Rng* rng);
  Block(const ModelConfig& config, int64_t layer, Rng* rng);

  autograd::Var forward(const autograd::Var& input, int64_t position_offset,
                        KvCache* cache = nullptr, int64_t layer = 0,
                        ForwardStats* stats = nullptr,
                        std::vector<SharedKvState>* kv_states = nullptr,
                        const autograd::Var* ple_input = nullptr,
                        std::vector<autograd::Var>* moe_aux_losses = nullptr,
                        std::vector<MoEAuxLayerStats>* moe_aux_stats = nullptr,
                         const std::vector<int32_t>* token_ids = nullptr,
                         bool bidirectional = false) const;
  void collect(const std::string& prefix, std::vector<NamedParameter>* out);

  void enable_lora(const LoraConfig& config, Rng* rng);
  void merge_lora();
  void freeze();
  void update_moe_balance_bias();

 private:
  ModelConfig config_;
  int64_t layer_ = 0;
  Norm attention_norm_;
  Norm mlp_norm_;
  // Qwen4 HC: существуют только при hc_count > 1; заменяют attention_norm_ и
  // mlp_norm_ (в HC-режиме отдельные pre-нормы слоя не создаются).
  GatedResidual attn_hyper_connection_;
  GatedResidual mlp_hyper_connection_;
  // Существуют только при сэндвич-нормировке Gemma 2/3/4: нормировка выхода
  // внимания до прибавления к остатку и нормировка выхода FFN.
  Norm post_attention_norm_;
  Norm post_mlp_norm_;
  Attention attention_;
  LinearAttention linear_attention_;
  Mlp mlp_;
  MoEFeedForward moe_;
  // Per-layer embeddings Gemma 4: вентиль, проекция обратно в d_model и
  // пост-нормировка. Существуют только при ple_dim > 0.
  Linear ple_inp_gate_;
  Linear ple_proj_;
  Norm ple_post_norm_;
  // Qwen4 PLE / n-gram: существует только на слоях из ple_layer_ids.
  Qwen4Ple qwen4_ple_;
  // Обучаемый скаляр layer_output_scale (Gemma 4).
  autograd::Var layer_output_scale_;
};

class Model {
 public:
  Model(const ModelConfig& config, uint64_t seed);

  const ModelConfig& config() const { return config_; }

  // ids — batch * seq идентификаторов в порядке (батч, позиция).
  // Возвращает логиты формы (batch, seq, vocab).
  autograd::Var forward(const std::vector<int32_t>& ids, int64_t batch,
                        int64_t seq, int64_t position_offset = 0,
                        KvCache* cache = nullptr,
                        ForwardStats* stats = nullptr,
                        std::vector<autograd::Var>* moe_aux_losses = nullptr,
                        autograd::Var* hidden_out = nullptr,
                        bool bidirectional = false) const;

  // Логиты только последней позиции — то, что нужно генерации. Форма
  // (batch, vocab).
  autograd::Var forward_last(const std::vector<int32_t>& ids, int64_t batch,
                             int64_t seq, int64_t position_offset = 0,
                             KvCache* cache = nullptr) const;

  // Потери на предсказании следующего токена: каждая позиция предсказывает
  // следующую, последняя отбрасывается — ей нечего предсказывать.
  autograd::Var loss(const std::vector<int32_t>& ids, int64_t batch,
                     int64_t seq, ForwardStats* stats = nullptr,
                     autograd::Var* hidden_out = nullptr,
                     bool bidirectional = false) const;

  // Все параметры: и обучаемые, и замороженные. Чекпоинту нужны все.
  std::vector<NamedParameter> parameters();
  int64_t parameter_count();

  // Только те, до которых доходит градиент. Оптимизатор берёт их: заводить
  // моменты Адама на замороженный вес — чистая трата памяти.
  std::vector<NamedParameter> trainable_parameters();
  int64_t trainable_parameter_count();

  // Переводит модель в режим дообучения адаптерами: базовые веса
  // замораживаются, на выбранные проекции навешиваются адаптеры.
  void enable_lora(const LoraConfig& config);

  // Вплавляет все адаптеры в базовые веса.
  void merge_lora();

  // Обновляет aux-loss-free balance bias всех MoE-слоёв по статистике
  // последнего forward (шаг обучения).
  void update_moe_balance_bias();

  // 70_spectral_ppmi_init: чтение/замена значений tied token_embedding_
  // (vocab x d_model; внешняя инициализация загружается после конструктора).
  std::vector<float> token_embedding_values() const;
  void set_token_embedding_values(const std::vector<float>& values);

  // 96_a1: доступ к выходной матрице untied-модели (lm_head_) в той же
  // ориентации, что и token_embedding_: vocab x d_model row-major. Внутри
  // Linear(d_model, vocab) вес хранится транспонированным (d_model x vocab),
  // преобразование делает сам Model.
  std::vector<float> lm_head_values() const;
  void set_lm_head_values(const std::vector<float>& values);

 private:
  // Входные эмбеддинги и tied-логиты: при embedding_rank > 0 используют
  // факторизацию token_embedding_ (vocab×rank) @ embedding_proj_ (rank×d).
  autograd::Var token_embeddings(const std::vector<int32_t>& ids) const;
  autograd::Var tied_output_logits(const autograd::Var& hidden) const;
  autograd::Var event_memory_forward(const autograd::Var& hidden,
                                     int64_t position_offset,
                                     KvCache* cache) const;
  autograd::Var segment_forward(const autograd::Var& hidden,
                                KvCache* cache) const;
  autograd::Var phasor_forward(const autograd::Var& hidden,
                               int64_t position_offset,
                               KvCache* cache) const;
  autograd::Var hyper_forward(const autograd::Var& hidden,
                              KvCache* cache) const;
  autograd::Var branch_forward(const autograd::Var& hidden) const;
  autograd::Var register_forward(const autograd::Var& hidden,
                                 KvCache* cache) const;

  ModelConfig config_;
  autograd::Var token_embedding_;
  autograd::Var embedding_proj_;  // только при embedding_rank > 0
  autograd::Var position_embedding_;  // только при обучаемых позициях
  // Gemma 4 PLE: таблица (vocab, n_layers * ple_dim), проекция скрытого
  // состояния в неё и общая нормировка проекции.
  autograd::Var per_layer_embedding_;
  Linear per_layer_model_proj_;
  autograd::Var per_layer_proj_norm_;
  std::vector<Block> blocks_;
  Norm final_norm_;
  // Qwen4 HC: финальный mixer вместо final_norm_ (существует при hc_count > 1).
  GatedResidual hyper_connection_mixer_;
  Linear lm_head_;  // не используется при связанных эмбеддингах
  // Cross-layer memory bus (существует при config_.cross_memory_rank > 0).
  Linear cross_memory_write_;
  Linear cross_memory_query_;
  Linear cross_memory_out_;
  autograd::Var cross_memory_gate_;
  // Surprise-gated event memory (event_memory_rank > 0).
  Linear event_memory_key_;
  Linear event_memory_value_;
  Linear event_memory_query_;
  Linear event_memory_out_;
  autograd::Var event_memory_read_gate_;
  // Динамическая иерархическая сегментация (segment_rank > 0).
  Linear segment_fine_gate_;
  Linear segment_coarse_gate_;
  Linear segment_down_;
  Linear segment_up_;
  autograd::Var segment_read_gate_;
  // Phasor/interference attention (phasor_rank > 0).
  Linear phasor_q_;
  Linear phasor_k_;
  Linear phasor_v_;
  Linear phasor_out_;
  autograd::Var phasor_read_gate_;
  // Context-to-weights hypernet (hyper_rank > 0).
  Linear hyper_net_;
  Linear hyper_key_;
  Linear hyper_up_;
  autograd::Var hyper_read_gate_;
  // Latent what-if branching (branch_count > 0).
  Linear branch_proj_;
  Linear branch_mix_;
  Linear branch_arbiter_;
  Linear branch_up_;
  autograd::Var branch_read_gate_;
  // Differentiable register file (register_count > 0).
  Linear register_in_;
  Linear register_gate_;
  Linear register_out_;
  autograd::Var register_read_gate_;
  // DeepSeek-V3 MTP (существует при config_.mtp_depth > 0).
  autograd::Var mtp_h_norm_;
  autograd::Var mtp_e_norm_;
  Linear mtp_proj_;
};

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_MODEL_H_
