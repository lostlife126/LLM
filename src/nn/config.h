// Конфигурация модели.
//
// Все архитектурные решения собраны в одном месте намеренно: в M7 предстоит
// сравнивать варианты между собой, и переключаться они должны здесь, а не
// правкой кода слоёв.

#ifndef LLM_NN_CONFIG_H_
#define LLM_NN_CONFIG_H_

#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace nn {

// Вид нормировки. RMSNorm делит на корень из среднего квадрата, LayerNorm
// дополнительно вычитает среднее и добавляет свободный член. kGemmaRmsNorm —
// RMSNorm семейства Gemma: вес умножается на (1 + w), а не на w, и потому
// обучаемый вектор стартует с нуля, а не с единицы.
enum class NormKind { kRmsNorm, kLayerNorm, kGemmaRmsNorm };

// Как в модель попадает информация о позиции.
//   kRope    — поворот пар координат запроса и ключа, без обучаемых весов;
//   kLearned — обучаемая таблица позиций, прибавляется к эмбеддингам токенов;
//   kNone    — никак. Не бессмыслица: каузальная маска сама по себе задаёт
//              порядок, и интересно, насколько этого хватает.
enum class PositionKind { kRope, kLearned, kNone };

// Активация выходного гейта Gated DeltaNet:
//   kSilu    — Qwen3.5 (историческое поведение, по умолчанию);
//   kSigmoid — Qwen4 (output_gate_type="sigmoid").
enum class OutputGateAct : uint8_t { kSilu = 0, kSigmoid = 1 };

// Устройство FFN. У SwiGLU три матрицы и вентиль (silu), у kGeGlu тоже три
// матрицы и вентиль, но активация — GELU в tanh-приближении (GeGLU из Gemma),
// у kGeluMlp — две матрицы и обычная активация, как в исходном трансформере.
enum class FfnKind { kSwiGlu, kGeluMlp, kGeGlu };

struct ModelConfig {
  int64_t vocab_size = 1024;
  int64_t d_model = 128;
  int64_t n_layers = 4;
  int64_t n_heads = 4;

  // Голов ключей и значений меньше, чем голов запросов (GQA). Каждая голова
  // ключей обслуживает несколько голов запросов, поэтому KV-кэш при генерации
  // получается во столько же раз меньше. При n_kv_heads == n_heads это
  // обычное многоголовое внимание, при n_kv_heads == 1 — MQA.
  int64_t n_kv_heads = 2;

  int64_t max_seq_len = 64;

  // Ширина скрытого слоя FFN. У SwiGLU три матрицы вместо двух, поэтому при
  // равном числе параметров ширину берут около 8/3 от d_model, а не 4, как у
  // обычного FFN с двумя матрицами. Округляется вверх до кратного 32.
  int64_t ffn_hidden = 352;

  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  float init_std = 0.02f;

  // Архитектурные развилки. Значения по умолчанию — то, как устроена Llama;
  // остальные существуют, чтобы их можно было измерить, а не пересказать.
  NormKind norm = NormKind::kRmsNorm;
  PositionKind position = PositionKind::kRope;
  FfnKind ffn = FfnKind::kSwiGlu;

  // Пост-нормировка: нормируется сумма остатка и подслоя, а не вход подслоя.
  // Так было в исходном трансформере.
  bool post_norm = false;

  // Нормировка запросов и ключей перед их скалярным произведением.
  //
  // Оценки внимания — это произведение двух векторов, длина которых ничем не
  // ограничена. По ходу обучения они растут, softmax насыщается, градиент
  // через него исчезает, и слой перестаёт учиться. Деление на масштаб
  // ограничивает длину и снимает эту проблему в корне: скалярное произведение
  // двух нормированных векторов не может выйти за пределы размерности головы.
  //
  // Приём дешёвый — два вектора весов на слой — и в современных моделях
  // считается обязательным.
  bool qk_norm = false;

  // Свободные члены у проекций запросов, ключей и значений (Qwen2/Qwen2.5).
  // У Llama, Gemma и Qwen3 их нет; хранятся отдельными векторами bias у
  // query/key/value.
  bool attention_bias = false;

  // Свободные члены у матриц FFN (mlp_bias в config.json): gate/up/down.
  bool mlp_bias = false;

  // Коэффициент вспомогательных потерь, удерживающих логиты от дрейфа.
  //
  // Softmax не меняется при добавлении константы ко всем логитам, поэтому
  // ничто не мешает им уехать далеко от нуля целой группой: на потери это не
  // влияет, а точность float падает и экспонента подходит к переполнению.
  // Штраф на квадрат логарифма суммы экспонент возвращает их к нулю, почти не
  // меняя сами предсказания. Ноль выключает.
  float z_loss_coef = 0.0f;

  // Вероятность дропаута на путях остатка: выход внимания и выход FFN
  // зануляются поканально перед тем, как прибавиться к остатку.
  //
  // Ноль выключает, и это значение по умолчанию — ровно как в Llama. Приём
  // стоит отдельного слова: в больших моделях от него отказались, и не потому,
  // что он плох, а потому, что бороться стало не с чем. Переобучение возникает,
  // когда параметров много, а данных мало; у frontier-моделей наоборот, и
  // каждый пример виден один раз. У нас соотношение обратное, и это видно по
  // числам — потому развилка и заведена.
  //
  // Дропаута на весах внимания здесь нет намеренно: он лечит другое и добавил
  // бы вторую ручку, из-за которой замер отвечал бы сразу на два вопроса.
  float dropout = 0.0f;

  // Матрица эмбеддингов служит и выходной проекцией. Экономит vocab * d_model
  // параметров — для маленькой модели это заметная доля.
  bool tie_embeddings = true;

  // Низкоранговые tied-эмбеддинги: 0 — обычная таблица vocab×d_model;
  // >0 — факторизация E_low(vocab×rank) @ V(rank×d_model), вход и выход
  // используют одну и ту же пару матриц. Требует tie_embeddings=true.
  int64_t embedding_rank = 0;

  // --- Семейство Gemma (1, 2, 3) ---
  //
  // Размерность головы у Gemma задаётся отдельно и не обязана совпадать с
  // d_model / n_heads (например, у gemma-3-270m hidden_size=640, голов 4, а
  // head_dim=256). Ноль означает прежнее поведение — вывод делением.
  int64_t head_dim_override = 0;

  // Gemma умножает эмбеддинги токенов на sqrt(hidden_size) до первого слоя.
  bool scale_embeddings = false;

  // Сэндвич-нормировка Gemma 2/3: после внимания и после FFN стоит ещё по
  // одной нормировке — выход подслоя нормируется до прибавления к остатку, а
  // перед FFN стоит отдельная нормировка (итого четыре на слой).
  bool sandwich_norm = false;

  // Мягкие ограничения логитов через tanh: оценок внимания (Gemma 2: 50) и
  // выходных логитов (Gemma 2: 30). Ноль выключает.
  float attn_logit_softcapping = 0.0f;
  float final_logit_softcapping = 0.0f;

  // Скользящее окно внимания для части слоёв (Gemma 2/3). Размер окна в
  // токенах; pattern задаёт, какие слои локальные: слой i локальный, если
  // (i + 1) % pattern != 0 (Gemma 2: pattern=2, Gemma 3: pattern=6).
  int64_t sliding_window = 0;
  int64_t sliding_window_pattern = 0;

  // Частота RoPE для локальных слоёв Gemma 3 (глобальные используют
  // rope_theta). Ноль — все слои на одной частоте.
  float rope_local_theta = 0.0f;

  // Масштаб оценок внимания: 1 / sqrt(attn_scale_scalar). У Gemma 2/3 это
  // query_pre_attn_scalar. Ноль — прежнее 1 / sqrt(head_dim).
  float attn_scale_scalar = 0.0f;

  // --- Gemma 4 ---
  //
  // Размерность головы может отличаться от слоя к слою (у Gemma 4 E2B: 256 у
  // слоёв со скользящим окном и 512 у глобальных). Пустой массив означает
  // head_dim() для всех слоёв.
  std::vector<int64_t> layer_head_dim;
  // Ширина FFN по слоям (у Gemma 4: 6144 у локальных, 12288 у глобальных).
  // Пустой массив означает ffn_hidden для всех слоёв.
  std::vector<int64_t> layer_ffn_hidden;
  // Флаги скользящего окна по слоям (1 — локальный слой, 0 — глобальный).
  // Пустой массив означает периодическое правило layer_is_sliding().
  std::vector<uint8_t> layer_sliding;
  // Число последних слоёв, переиспользующих KV более ранних слоёв (Gemma 4:
  // 20). Источник — последний из слоёв до from = n_layers - shared_kv_layers
  // того же типа (локальный/глобальный), как kv_sharing_modes в HF Gemma4
  // (в E2B это слои 13 и 14, где слой from-1 глобальный).
  int64_t shared_kv_layers = 0;
  // Размерность per-layer embeddings (PLE, Gemma 4: 256). Ноль выключает.
  int64_t ple_dim = 0;
  // RMSNorm без веса на значениях внимания (Gemma 4).
  bool v_norm = false;
  // Обучаемый скаляр layer_output_scale на слой (Gemma 4).
  bool layer_output_scale = false;
  // Множители частот частичного RoPE глобальных слоёв (rope_freqs.weight).
  // Пустой вектор — обычный RoPE. Фактор > 1e10 оставляет пару без поворота,
  // иначе частота делится на фактор.
  std::vector<float> rope_freqs;

  // --- Tessera: собственные обобщения механизмов Gemma/Qwen ---
  //
  // Частота RoPE по слоям. Пустой массив или 0 — прежнее правило
  // (rope_local_theta для локальных слоёв, rope_theta для остальных).
  std::vector<float> layer_rope_theta;
  // Частичный RoPE по слоям: сколько первых каналов головы вращается.
  // Пустой массив — используется partial_rope_dim для всех слоёв; значение
  // 0 в непустом массиве означает полный RoPE для этого слоя.
  std::vector<int64_t> layer_partial_rope_dim;
  // Явная карта shared KV: -1 — у слоя свои K/V, >= 0 — индекс более раннего
  // слоя-источника. Пустой массив — старая схема shared_kv_layers.
  std::vector<int64_t> layer_kv_sources;
  // Ранг обучаемой low-rank поправки к заимствованным K/V (0 — выключена).
  // Поправка применяется к K/V shared-слоя: x += (x*A*B) / rank.
  int64_t shared_kv_rank = 0;

  // --- DeepSeek MLA (Multi-head Latent Attention) ---
  //
  // K/V не хранятся по головам: скрытое состояние сжимается в общий латент
  // (mla_kv_rank), из которого затем восстанавливаются K и V; позиционная
  // часть вынесена в отдельную decoupled-RoPE ветку (mla_rope_dim).
  // В MLA layer_head_dim задаёт nope-размерность головы (K content и V),
  // q/k rope-часть имеет размерность mla_rope_dim; n_kv_heads == n_heads.
  // 0 — MLA выключена.
  int64_t mla_kv_rank = 0;
  int64_t mla_rope_dim = 0;
  bool uses_mla() const { return mla_kv_rank > 0; }

  // --- DeepSeekMoE ---
  //
  // n_routed_experts = 0 — обычный dense FFN. При > 0 FFN заменяется на:
  //   router_ (d_model -> n_routed_experts), top_k_experts выбранных
  //   fine-grained экспертов (ширина moe_ffn_hidden, SwiGLU) и
  //   n_shared_experts всегда активных shared-экспертов той же ширины.
  int64_t n_routed_experts = 0;
  int64_t top_k_experts = 0;
  int64_t n_shared_experts = 0;
  int64_t moe_ffn_hidden = 0;
  // V2-стиль: softmax по всем экспертам + aux-loss; V3-стиль: sigmoid +
  // top-k нормализация + routed_scale и aux-loss-free bias-балансировка.
  bool moe_sigmoid_score = false;
  float moe_aux_loss_coef = 0.0f;
  float moe_routed_scale = 1.0f;
  // Скорость обновления балансировочного bias (aux-loss-free, DeepSeek-V3):
  // 0 — выключено; при >0 к sigmoid-скорингу при выборе top-k прибавляется
  // bias эксперта (на гейт он не влияет), а после каждого шага bias
  // перегруженных экспертов уменьшается на gamma, недогруженных — растёт.
  float moe_balance_bias_gamma = 0.0f;
  bool uses_moe() const { return n_routed_experts > 0; }

  // --- Qwen4: расширения MoE (по умолчанию выключены) ---
  // Скалярный sigmoid-гейт shared-эксперта:
  //   shared(x) * sigmoid(shared_gate(x)), а не shared(x) с весом 1.
  bool moe_shared_sigmoid_gate = false;
  // Нормировать top-k веса к сумме 1 без epsilon (Qwen4: norm_topk_prob=true).
  // При false у softmax-роутера (V2, Qwen2/3-MoE) веса остаются сырыми
  // вероятностями без нормировки; у sigmoid-роутера (V3) нормировка
  // выполняется всегда (сумма с epsilon 1e-6), иначе веса не ограничены.
  bool moe_norm_topk_prob = false;
  // Ширина shared-эксперта; 0 — историческое moe_ffn_hidden * n_shared_experts.
  int64_t shared_expert_hidden = 0;
  // Глобальная нормировка Switch-aux-loss по всем MoE-слоям сразу (как в HF
  // Qwen4), а не среднее per-layer потерь. При false — прежняя формула.
  bool moe_aux_loss_global = false;

  // --- Qwen4: Hyper-connections / Gated Residual (по умолчанию выключены) ---
  // Число потоков residual-trunk: hc_count <= 1 — обычный путь (прежние
  // пресеты бит-в-бит); hc_count > 1 — trunk ширины hc_count * d_model с
  // grouped RMSNorm (1+w), low-rank mixer и inject-гейтом на каждый подслой
  // (modeling_qwen4_moe.py Qwen4MoeTextGatedResidual, L1511-1539).
  int64_t hc_count = 0;
  // Ранг low-rank mixer (input_mix_weight_down/up); обязателен > 0 при
  // hc_count > 1 (у HF Qwen4: hc_count=4, hc_lowrank=256 = d/8).
  int64_t hc_lowrank = 0;
  bool uses_hc() const { return hc_count > 1; }

  // --- Qwen4: PLE / hashed n-gram embeddings (по умолчанию выключены) ---
  // ple_layer_ids — 1-based id слоёв (HF Qwen4MoeTextConfig.ple_layer_ids),
  // строго возрастающие; HF допускает PLE только на linear_attention-слоях.
  // Пустой список выключает механизм (старые пресеты не затронуты).
  // PLE-слой HF Qwen4MoeTextPLELayer работает с HC-транком (B,S,hc*d),
  // поэтому требует uses_hc().
  std::vector<int64_t> ple_layer_ids;
  // Ширина n-граммного эмбеддинга; 0 означает d_model (как HF None ->
  // hidden_size).
  int64_t ple_embed_dim = 0;
  int64_t ple_conv_kernel_size = 4;
  int64_t ngram_size = 3;
  int64_t heads_per_ngram = 8;
  int64_t ngram_vocab_size_base = 20000000;
  int64_t ngram_vocab_divisor = 128;
  int64_t ple_seed = 1234;
  // Токен сброса n-граммного контекста (HF eos_token_id). Для нашей
  // 1024-лексики Bpe::kEos = 257; -1 отключает сброс внутри последовательности
  // (контекст сбрасывается только на начале сегмента; заполнитель = 0).
  int64_t ple_eos_token_id = 257;
  bool uses_qwen4_ple() const { return !ple_layer_ids.empty(); }
  int64_t qwen4_ple_embed_dim() const {
    return ple_embed_dim > 0 ? ple_embed_dim : d_model;
  }
  int64_t ngram_heads() const {
    return (ngram_size - 1) * heads_per_ngram;
  }
  int64_t ngram_head_dim() const {
    const int64_t heads = ngram_heads();
    return heads > 0 ? qwen4_ple_embed_dim() / heads : 0;
  }
  int64_t qwen4_ple_conv_state_len() const {
    return (ple_conv_kernel_size - 1) * ngram_size;
  }
  int64_t qwen4_ple_eos_fill() const {
    return ple_eos_token_id >= 0 ? ple_eos_token_id : 0;
  }
  // 0-based индекс слоя -> ple_layer_index (позиция в ple_layer_ids) или -1.
  int64_t qwen4_ple_layer_index(int64_t layer) const;
  // Размеры и накопительные офсеты голов n-грамм для данного ple_layer_index.
  void ngram_head_layout(int64_t ple_layer_index,
                         std::vector<int64_t>* sizes,
                         std::vector<int64_t>* offsets) const;
  // padded_vocab_size = ceil(total / divisor) * divisor.
  int64_t qwen4_ple_padded_vocab(int64_t ple_layer_index) const;
  // Множители хэша n-грамм (splitmix64, нечётные 64-битные).
  std::vector<uint64_t> ngram_layer_multipliers(
      int64_t ple_layer_index) const;

  // DeepSeek-V3 MTP (Multi-Token Prediction): одна дополнительная aux-голова,
  // предсказывающая токен t+2 по hidden_t и embedding(t+1). 0 — выключено.
  int64_t mtp_depth = 0;
  float mtp_loss_weight = 0.0f;
  bool uses_mtp() const { return mtp_depth > 0; }

  // Cross-layer memory bus: ранний слой source пишет сжатый банк rank r,
  // поздний слой target читает его causal cross-attention с residual-гейтом.
  // 0 — выключено (source/target = -1).
  int64_t cross_memory_rank = 0;
  int64_t cross_memory_source_layer = -1;
  int64_t cross_memory_target_layer = -1;
  bool uses_cross_memory() const { return cross_memory_rank > 0; }

  // Упрощённый surprise-gated event memory: на слое event_memory_layer
  // hidden-состояния образуют банк событий (K/V rank r); запись каждого
  // токена взвешивается гейтом surprise (detach от RMS скрытого состояния),
  // чтение — causal cross-attention по прошлым событиям (строго t' < t) с
  // content-addressed весами. 0 — выключено (layer = -1).
  int64_t event_memory_rank = 0;
  int64_t event_memory_layer = -1;
  bool uses_event_memory() const { return event_memory_rank > 0; }

  // Упрощённая динамическая иерархическая сегментация: два causal
  // soft-EMA уровня (fine/coarse) с обучаемыми boundary-гейтами от hidden,
  // low-rank проекция обратно в residual. 0 — выключено (layer = -1).
  int64_t segment_rank = 0;
  int64_t segment_layer = -1;
  bool uses_segmentation() const { return segment_rank > 0; }

  // Фазовое/интерференционное внимание (упрощённый phasor-attention):
  // Q/K/V раскладываются на комплексные (re, im) пары; веса внимания
  // строятся по модулю комплексного скалярного произведения, а значения
  // агрегируются с фазой (комплексным умножением) и softmax-весами.
  // 0 — выключено (layer = -1).
  int64_t phasor_rank = 0;
  int64_t phasor_layer = -1;
  bool uses_phasor_attention() const { return phasor_rank > 0; }

  // Упрощённая гиперсеть «контекст → low-rank веса»: causal EMA-саммари
  // контекста генерирует u_t (rank r), key-проекция hidden даёт v_t (r);
  // динамическая rank-1 поправка delta_t = u_t * (u_t · v_t) проецируется
  // обратно в residual. 0 — выключено (layer = -1).
  int64_t hyper_rank = 0;
  int64_t hyper_layer = -1;
  bool uses_context_hypernet() const { return hyper_rank > 0; }

  // Ветвящееся латентное планирование (упрощённый прототип): на слое
  // branch_layer hidden проецируется в branch_count латентных ветвей rank r;
  // общий branch-mix блок, cross-branch softmax-смешивание и обучаемый
  // арбитр по ветвям; результат проецируется обратно в residual.
  int64_t branch_count = 0;
  int64_t branch_rank = 0;
  int64_t branch_layer = -1;
  bool uses_latent_branching() const { return branch_count > 0; }

  // Упрощённая дифференцируемая регистровая машина: R регистров ранга r,
  // content-based soft-запись (гейты по softmax) и чтение, состояние
  // переносится по последовательности. 0 — выключено (layer = -1).
  int64_t register_count = 0;
  int64_t register_rank = 0;
  int64_t register_layer = -1;
  bool uses_register_file() const { return register_count > 0; }

  // Любой из исследовательских модулей Tessera (cross/event-memory,
  // сегментация, phasor, hypernet, ветвление, регистры). Ни HF, ни GGUF их не
  // знают: экспорт обязан отказывать, а не писать модель без этих слоёв.
  bool uses_experimental_modules() const {
    return uses_cross_memory() || uses_event_memory() || uses_segmentation() ||
           uses_phasor_attention() || uses_context_hypernet() ||
           uses_latent_branching() || uses_register_file();
  }

  // Масштабирование позиций (rope_scaling в config.json): linear, yarn или
  // правило Llama 3. Диапазоны частот считаются по head_dim и rope_theta.
  enum class RopeScalingKind : uint8_t {
    kNone = 0,
    kLinear = 1,
    kYarn = 2,
    kLlama3 = 3,
  };
  RopeScalingKind rope_scaling = RopeScalingKind::kNone;
  float rope_scaling_factor = 0.0f;
  int64_t rope_scaling_original_max = 0;
  // YaRN: границы интерполяции (по умолчанию 32 и 1).
  float rope_beta_fast = 0.0f;
  float rope_beta_slow = 0.0f;
  // Llama 3: пороги длин волн (по умолчанию 1 и 4).
  float rope_low_freq_factor = 0.0f;
  float rope_high_freq_factor = 0.0f;
  // Множитель cos/sin (YaRN), 1 — без масштаба.
  float rope_attention_factor = 1.0f;

  // --- Qwen3.5: гибрид Gated DeltaNet и полного внимания ---
  //
  // Слой i — linear_attention (Gated DeltaNet), если флаг layer_linear_attention
  // равен 1, а при пустом массиве — если (i + 1) % full_attention_interval != 0.
  // У полного внимания Qwen3.5 q_proj выдаёт вдвое больше каналов (query и
  // выходной sigmoid-гейт), а RoPE частичный: первые partial_rope_dim каналов.
  int64_t full_attention_interval = 0;
  std::vector<uint8_t> layer_linear_attention;
  int64_t linear_conv_kernel = 0;
  int64_t linear_key_head_dim = 0;
  int64_t linear_value_head_dim = 0;
  int64_t linear_num_key_heads = 0;
  int64_t linear_num_value_heads = 0;
  int64_t partial_rope_dim = 0;
  bool attn_output_gate = false;
  // Value-residual (ResFormer, Zhou et al. 2024): значения первого слоя
  // подмешиваются в значения всех следующих: v_l = a_l * v_l + b_l * v_0, где
  // a_l и b_l — два обучаемых скаляра на слой (старт 0.5 и 0.5), v_0 —
  // значения слоя 0 для тех же токенов. Первые значения несут «сырой» смысл
  // токена и не теряются по мере углубления; параметров почти нет (2 на слой).
  // Работает со стандартным вниманием и KV-кэшем: в кэш попадают уже
  // смешанные значения. Несовместимо с MLA, shared-KV и Gated DeltaNet.
  bool value_residual = false;
  // Активация выходного гейта GDN: у Qwen3.5 silu (по умолчанию),
  // у Qwen4 — sigmoid (output_gate_type="sigmoid").
  OutputGateAct linear_output_gate = OutputGateAct::kSilu;

  bool layer_is_linear_attention(int64_t layer) const {
    if (!layer_linear_attention.empty()) {
      return layer >= 0 &&
             layer < static_cast<int64_t>(layer_linear_attention.size()) &&
             layer_linear_attention[static_cast<std::size_t>(layer)] != 0;
    }
    return full_attention_interval > 0 &&
           ((layer + 1) % full_attention_interval) != 0;
  }

  int64_t linear_key_dim() const {
    return linear_num_key_heads * linear_key_head_dim;
  }
  int64_t linear_value_dim() const {
    return linear_num_value_heads * linear_value_head_dim;
  }
  int64_t linear_conv_dim() const {
    return 2 * linear_key_dim() + linear_value_dim();
  }
  // Признак раскладки Qwen3.5: гибрид с Gated DeltaNet. Выходной гейт
  // внимания (attn_output_gate) и скалярный частичный RoPE (partial_rope_dim)
  // сюда не входят: они работают в обычном слое внимания сами по себе, и их
  // можно включать на любом трансформере (так их скринит Aurelia). Но у
  // конфигурации с ними без Gated DeltaNet нет представления в HF/GGUF —
  // экспорт такой конфигурации отказывает (см. uses_unexportable_attention()).
  bool has_qwen35_features() const {
    return full_attention_interval > 0 || !layer_linear_attention.empty() ||
           linear_conv_kernel > 0 || linear_key_head_dim > 0 ||
           linear_value_head_dim > 0 || linear_num_key_heads > 0 ||
           linear_num_value_heads > 0;
  }
  // Value-residual, а также выходной гейт или скалярный частичный RoPE без
  // раскладки Qwen3.5: модель работает, но в HF/GGUF не записывается (формата
  // для value-residual нет, остальное ждёт раскладки Qwen3.5).
  bool uses_unexportable_attention() const {
    return value_residual ||
           (!has_qwen35_features() && (attn_output_gate || partial_rope_dim > 0));
  }
  // Признаки ядра Qwen4 (этап 1: RMSNorm (1+w) задаётся через norm,
  // новые флаги MoE и активация гейта GDN). По умолчанию все false, поэтому
  // существующие пресеты не попадают в Qwen4-ветки validate().
  bool has_qwen4_features() const {
    return moe_shared_sigmoid_gate || moe_norm_topk_prob ||
           linear_output_gate == OutputGateAct::kSigmoid || uses_hc() ||
           uses_qwen4_ple();
  }

  int64_t head_dim() const {
    return head_dim_override > 0 ? head_dim_override : d_model / n_heads;
  }
  int64_t kv_dim() const { return n_kv_heads * head_dim(); }

  int64_t layer_head_dim_at(int64_t layer) const {
    if (layer >= 0 &&
        layer < static_cast<int64_t>(layer_head_dim.size())) {
      return layer_head_dim[static_cast<std::size_t>(layer)];
    }
    return head_dim();
  }
  int64_t layer_kv_dim_at(int64_t layer) const {
    return n_kv_heads * layer_head_dim_at(layer);
  }
  int64_t layer_ffn_hidden_at(int64_t layer) const {
    if (layer >= 0 &&
        layer < static_cast<int64_t>(layer_ffn_hidden.size())) {
      return layer_ffn_hidden[static_cast<std::size_t>(layer)];
    }
    return ffn_hidden;
  }

  // Локальный ли слой (скользящее окно внимания).
  bool layer_is_sliding(int64_t layer) const {
    if (!layer_sliding.empty()) {
      return layer >= 0 &&
             layer < static_cast<int64_t>(layer_sliding.size()) &&
             layer_sliding[static_cast<std::size_t>(layer)] != 0;
    }
    return sliding_window > 0 && sliding_window_pattern > 0 &&
           ((layer + 1) % sliding_window_pattern) != 0;
  }

  // Есть ли у слоя собственные ключи и значения (а не общие с более ранним).
  bool layer_has_kv(int64_t layer) const {
    if (!layer_kv_sources.empty()) {
      if (layer >= 0 &&
          layer < static_cast<int64_t>(layer_kv_sources.size())) {
        return layer_kv_sources[static_cast<std::size_t>(layer)] < 0;
      }
      return true;
    }
    return shared_kv_layers <= 0 || layer < n_layers - shared_kv_layers;
  }

  // Откуда shared-слой берёт KV. Для обычного слоя возвращает его же номер.
  int64_t layer_kv_source(int64_t layer) const {
    if (!layer_kv_sources.empty()) {
      if (layer >= 0 &&
          layer < static_cast<int64_t>(layer_kv_sources.size())) {
        const int64_t source =
            layer_kv_sources[static_cast<std::size_t>(layer)];
        return source < 0 ? layer : source;
      }
      return layer;
    }
    if (layer_has_kv(layer)) {
      return layer;
    }
    // Раньше источником считался from-2 для локальных и from-1 для глобальных
    // слоёв: это верно лишь когда последний KV-слой глобальный. Ищем по типу.
    const int64_t from = n_layers - shared_kv_layers;
    for (int64_t candidate = from - 1; candidate >= 0; --candidate) {
      if (layer_is_sliding(candidate) == layer_is_sliding(layer)) {
        return candidate;
      }
    }
    return -1;
  }

  // Частота RoPE для слоя: таблица по слоям, затем локальная частота для
  // скользящих слоёв, затем общая rope_theta.
  float rope_theta_at(int64_t layer) const {
    if (layer >= 0 &&
        layer < static_cast<int64_t>(layer_rope_theta.size())) {
      const float value =
          layer_rope_theta[static_cast<std::size_t>(layer)];
      if (value > 0.0f) {
        return value;
      }
    }
    if (rope_local_theta > 0.0f && layer_is_sliding(layer)) {
      return rope_local_theta;
    }
    return rope_theta;
  }

  // Размерность частично поворачиваемой части головы для слоя.
  int64_t partial_rope_dim_at(int64_t layer) const {
    if (layer >= 0 &&
        layer < static_cast<int64_t>(layer_partial_rope_dim.size())) {
      return layer_partial_rope_dim[static_cast<std::size_t>(layer)];
    }
    return partial_rope_dim;
  }

  // Слой с отдельным локальным основанием RoPE (скользящие слои Gemma 3 и 4):
  // масштабирование частот (rope_scaling) у него не действует.
  bool layer_has_local_rope(int64_t layer) const {
    return rope_local_theta > 0.0f && layer_is_sliding(layer);
  }

  // Применять ли к слою множители частичного RoPE (только глобальные слои).
  bool layer_uses_rope_freqs(int64_t layer) const {
    return !rope_freqs.empty() && !layer_is_sliding(layer);
  }

  bool uses_rope_scaling() const {
    return rope_scaling != RopeScalingKind::kNone;
  }

  // Делители частот RoPE по парам координат (factor > 1e10 — без поворота).
  // Для rope_scaling == kNone вектор пуст.
  std::vector<float> rope_scaling_divisors() const;

  // Включены ли какие-либо механизмы Gemma 4 (нужно для выбора архитектуры
  // при экспорте и для проверок импорта). layer_sliding сюда не входит: окно
  // бывает и у Qwen2.
  bool has_gemma4_features() const {
    return !layer_head_dim.empty() || !layer_ffn_hidden.empty() ||
           shared_kv_layers > 0 || ple_dim > 0 ||
           v_norm || layer_output_scale || !rope_freqs.empty();
  }

  // Во сколько раз голов запросов больше, чем голов ключей.
  int64_t heads_per_kv() const { return n_heads / n_kv_heads; }

  // Веса нормировок запросов и ключей: по одному вектору длины head_dim на
  // каждую, если QK-норма включена.
  int64_t qk_norm_parameter_count() const {
    return qk_norm ? 2 * head_dim() : 0;
  }

  // Сколько весов у одной нормировки: у LayerNorm вдвое больше из-за
  // свободного члена.
  int64_t norm_parameter_count() const {
    return norm == NormKind::kLayerNorm ? 2 * d_model : d_model;
  }

  // Сколько матриц у FFN.
  int64_t ffn_matrix_count() const { return ffn == FfnKind::kGeluMlp ? 2 : 3; }

  // Есть ли у FFN вентиль (gate-матрица): у SwiGLU и GeGLU — есть.
  bool ffn_has_gate() const { return ffn != FfnKind::kGeluMlp; }

  // Ширина FFN, при которой другой его вид даёт столько же параметров.
  // Нужна для честного сравнения: иначе сравнивались бы не устройства FFN, а
  // размеры моделей.
  int64_t ffn_hidden_matching(FfnKind other) const;

  int64_t parameter_count() const;

  // Проверяет согласованность: делимость размерностей, положительность.
  void validate() const;

  std::string to_string() const;

  // Пресет для абляций: вдвое меньше nano, чтобы прогон занимал минуты и
  // каждый вариант можно было повторить с разными зёрнами. Без повторов
  // таблица абляций бессмысленна — непонятно, что считать различием, а что
  // разбросом.
  static ModelConfig ablation();

  static ModelConfig nano();

  // «Голый» трансформер Aurelia — точка отсчёта, от которой считается вклад
  // каждого механизма: pre-norm RMSNorm, RoPE, SwiGLU, полноценное MHA (голов
  // ключей столько же, сколько голов запроса), связанные эмбеддинги, без
  // QK-нормы, окон и прочих добавок. Размеры подобраны под бюджет gemma3
  // (1 535 104 против 1 535 872 параметров).
  static ModelConfig bare();

  // Gemma 4 на бюджете bare/gemma3 (~1.54 млн параметров): те же механизмы, что
  // у gemma4() (шаблон [4 локальных, 1 глобальный] ×2, общие K/V во второй
  // половине слоёв, PLE, v_norm, softcap логитов, GeGLU, масштаб внимания 1),
  // но d_model=128, голова 32 у локальных слоёв и 64 у глобальных (как
  // отношение 256:512 у настоящей Gemma 4), FFN глобальных слоёв вдвое шире.
  // Нужен для честного сравнения с Aurelia при равном бюджете.
  //
  // width_scale > 1 — тот же набор механизмов на более широкой модели (второй
  // масштаб протокола, ~6 млн параметров): d_model, головы и число пар
  // частичного RoPE растут пропорционально, число слоёв и отношение голов
  // прежние. local_ffn — ширина FFN локальных слоёв (глобальные вдвое шире):
  // подбирается под бюджет bare того же масштаба.
  static ModelConfig gemma4_par(int64_t width_scale = 1,
                                int64_t local_ffn = 109);

  static ModelConfig tiny();
  static ModelConfig small();

  // Пресеты архитектур Gemma для обучения с нуля: небольшие размеры, но все
  // отличительные черты семейства включены (нормировка (1+w), GeGLU, масштаб
  // эмбеддингов; у Gemma 2 — сэндвич-нормировка и softcap; у Gemma 3 — ещё
  // QK-норма, чередование локальных/глобальных слоёв и две частоты RoPE).
  static ModelConfig gemma1();
  static ModelConfig gemma2();
  static ModelConfig gemma3();
  // Gemma 4: нормы без (1+w), per-layer head_dim и FFN, PLE, shared KV,
  // V-норма без веса, layer_output_scale, частичный RoPE и softcap 30.
  static ModelConfig gemma4();
  // Qwen3 dense: обычный RMSNorm, SwiGLU, RoPE, GQA, QK-норма по head_dim;
  // размерность головы задаётся отдельно (head_dim_override).
  static ModelConfig qwen3();
  // Qwen2 / Qwen2.5 dense: RMSNorm, SwiGLU, RoPE, GQA и bias у q/k/v.
  static ModelConfig qwen2();
  // Qwen3.5 text: гибрид Gated DeltaNet (linear_attention) и полного
  // внимания с выходным гейтом и частичным RoPE; нормы хранятся в GGUF-
  // представлении (1 + w), как после импорта из GGUF/HF.
  static ModelConfig qwen35();
  // Qwen4 text (чистый пресет, ~1.536M): GDN 3:1 + full attention с partial
  // RoPE, RMSNorm (1+w), MoE с softmax top-2/4 + shared-expert sigmoid gate,
  // Hyper-connections (Gated Residual, hc=4/lr16) и hashed n-gram PLE на
  // слое 2 (1-based). Untied embeddings, 1 535 648 параметров.
  static ModelConfig qwen4();

  // Tessera: собственная архитектура проекта.
  //   tessera        — простая dense-база: pre-norm RMSNorm, SwiGLU, RoPE 1e6,
  //                    GQA, QK-норма, явный head_dim, tied embeddings;
  //                    V-норма отключена по итогам 01_vnorm_off (как у qwen3);
  //   tessera_long   — та же база + per-layer local/global окна, частоты RoPE
  //                    по слоям, частичный RoPE у глобального слоя и
  //                    layer_output_scale;
  //   tessera_hybrid — гибрид Gated DeltaNet + полного внимания (3:1),
  //                    partial RoPE и output gate;
  //   tessera_shared — dense-база + явная карта shared KV и low-rank поправки
  //                    к заимствованным K/V + sandwich_norm.
  //   tessera_wide   — wide-версия tessera_long (d_model=128, ffn_hidden=352,
  //                    1 240 582 параметра; 11_wide_long_sandwich).
  //   tessera_wide_hd64 — tessera_wide с head_dim=64 (1 535 878 параметров,
  //                    паритет с gemma3; 12_wide_long_hd64).
  static ModelConfig tessera();
  static ModelConfig tessera_long();
  static ModelConfig tessera_hybrid();
  static ModelConfig tessera_shared();
  static ModelConfig tessera_wide();
  static ModelConfig tessera_wide_hd64();
  // Структурные варианты в том же бюджете ~1.54M:
  // 8/4 слоёв с перебалансированным FFN, wide shared-KV и wide GDN-гибрид.
  static ModelConfig tessera_8l_wide_hd64();
  static ModelConfig tessera_4l_wide_hd64();
  static ModelConfig tessera_wide_shared();
  static ModelConfig tessera_wide_hybrid();

  // DeepSeek MLA: dense-версия Multi-head Latent Attention (без MoE),
  // ~1.536M параметров — параметрический паритет с gemma3/wide_hd64.
  static ModelConfig deepseek_mla();
  // DeepSeek-V2-стиль: MLA + DeepSeekMoE (top-2 из 8 routed + 2 shared,
  // softmax-скоринг, aux-loss), ~1.53M параметров total.
  static ModelConfig deepseek_v2();
  // DeepSeek-V3-стиль: MLA + DeepSeekMoE (top-2 из 8 routed + 1 shared,
  // sigmoid-скоринг, routed scale) + MTP (aux-голова на t+2).
  static ModelConfig deepseek_v3();

  // Mistral 7B-style dense: SwiGLU, RMSNorm, RoPE, GQA (4/2), без bias и
  // QK-нормы, untied embeddings; ~1.536M параметров (ffn_hidden=296).
  static ModelConfig mistral_dense();
  // То же с tied embeddings и ffn_hidden=353 — ровно 1 535 872 параметра
  // (паритет с gemma3): ablating untied lm_head.
  static ModelConfig mistral_dense_tied();

  // Пресет по имени; падает на неизвестном.
  static ModelConfig by_name(const std::string& name);
};

// Полное сравнение, по всем полям. Нужно чекпоинтам: to_string() показывает
// только форму модели, а веса несовместимы и при расхождении в theta для RoPE
// или в epsilon нормировки — форма при этом совпадает, и подмена прошла бы
// незамеченной.
bool operator==(const ModelConfig& lhs, const ModelConfig& rhs);
bool operator!=(const ModelConfig& lhs, const ModelConfig& rhs);

}  // namespace nn
}  // namespace llm

#endif  // LLM_NN_CONFIG_H_
