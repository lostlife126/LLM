// Чтение DeepSeek-V2/V3: config.json и веса.
//
// Главная проверка здесь — сквозная. Веса генерируются СРАЗУ в раскладке
// transformers (матрицы «выход × вход», имена из modeling_deepseek_v3.py), а
// эталонный проход написан в тесте прямо по формулам их кода, на таких же
// матрицах, обычными циклами. Наша модель читает тот же файл и обязана дать те
// же логиты. Перепутанное имя, пропущенное или лишнее транспонирование,
// неверная раскладка раскрытия ключей и значений, групповой выбор экспертов,
// сдвиг роутера, YaRN и масштаб внимания — всё это меняет логиты, а выглядит
// как обычная модель, поэтому сверка идёт по числам, а не по тому, что файл
// прочитался.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "nn/model.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;

namespace {

struct Spec {
  bool v3 = true;
  int64_t vocab = 20;
  int64_t d = 16;
  int64_t layers = 3;
  int64_t heads = 2;
  int64_t kv_rank = 8;
  int64_t q_rank = 6;  // 0 — запрос без сжатия
  int64_t nope = 4;
  int64_t rope = 4;
  int64_t value = 4;
  int64_t ffn = 12;
  int64_t experts = 8;
  int64_t per_token = 3;
  int64_t moe_hidden = 6;
  int64_t shared = 1;
  int64_t first_dense = 1;
  int64_t groups = 4;      // только V3
  int64_t top_groups = 2;  // только V3
  double scale = 2.5;
  bool normalize = true;  // только V3
  bool use_bias = true;  // только V3: ненулевой сдвиг в файле
  bool limited = false;  // только V2: group_limited_greedy
  // Разреженное внимание DSA (V3.2): нуль — выключено.
  int64_t dsa_topk = 0;
  int64_t index_heads = 3;
  int64_t index_dim = 8;
  // Только для сторожей: оценка группы суммой двух лучших, как у V3, а не
  // максимумом — чтобы видеть, что различие между ними заметно на этих данных.
  bool sum_scores = false;
  bool yarn = false;
  double factor = 4.0;
  int64_t original = 8;
  double mscale = 0.8;
  double mscale_all = 0.6;
  double theta = 10000.0;
  // Веса в FP8 с блочными масштабами: размер блока по строкам и столбцам.
  // Нули — файл не квантован.
  int64_t block_rows = 0;
  int64_t block_cols = 0;
  // Модули MTP: сколько объявлено в config.json и сколько лежит в файле весов.
  int64_t mtp_file = 1;
  int64_t mtp_weights = 0;
  bool mtp_head_differs = false;
  // Связанные эмбеддинги: отдельной головы нет, её роль играет таблица.
  bool tied = false;
};

std::string number(double value) {
  std::ostringstream out;
  out.precision(17);
  out << value;
  return out.str();
}

std::string config_json(const Spec& s) {
  std::ostringstream out;
  out << "{\n";
  out << "  \"architectures\": [\""
      << (s.v3 ? "DeepseekV3ForCausalLM" : "DeepseekV2ForCausalLM") << "\"],\n";
  out << "  \"model_type\": \""
      << (s.dsa_topk > 0 ? "deepseek_v32"
                         : (s.v3 ? "deepseek_v3" : "deepseek_v2"))
      << "\",\n";
  out << "  \"vocab_size\": " << s.vocab << ",\n";
  out << "  \"hidden_size\": " << s.d << ",\n";
  out << "  \"intermediate_size\": " << s.ffn << ",\n";
  out << "  \"moe_intermediate_size\": " << s.moe_hidden << ",\n";
  out << "  \"num_hidden_layers\": " << s.layers << ",\n";
  out << "  \"num_attention_heads\": " << s.heads << ",\n";
  out << "  \"num_key_value_heads\": " << s.heads << ",\n";
  out << "  \"n_shared_experts\": " << s.shared << ",\n";
  out << "  \"n_routed_experts\": " << s.experts << ",\n";
  out << "  \"routed_scaling_factor\": " << number(s.scale) << ",\n";
  out << "  \"kv_lora_rank\": " << s.kv_rank << ",\n";
  out << "  \"q_lora_rank\": "
      << (s.q_rank > 0 ? std::to_string(s.q_rank) : std::string("null"))
      << ",\n";
  out << "  \"qk_rope_head_dim\": " << s.rope << ",\n";
  out << "  \"v_head_dim\": " << s.value << ",\n";
  out << "  \"qk_nope_head_dim\": " << s.nope << ",\n";
  out << "  \"num_experts_per_tok\": " << s.per_token << ",\n";
  out << "  \"first_k_dense_replace\": " << s.first_dense << ",\n";
  out << "  \"hidden_act\": \"silu\",\n";
  out << "  \"max_position_embeddings\": 32,\n";
  out << "  \"rms_norm_eps\": 1e-06,\n";
  out << "  \"tie_word_embeddings\": " << (s.tied ? "true" : "false") << ",\n";
  out << "  \"attention_bias\": false,\n";
  out << "  \"moe_layer_freq\": 1,\n";
  if (s.v3) {
    out << "  \"n_group\": " << s.groups << ",\n";
    out << "  \"topk_group\": " << s.top_groups << ",\n";
    out << "  \"norm_topk_prob\": " << (s.normalize ? "true" : "false")
        << ",\n";
    if (s.dsa_topk > 0) {
      out << "  \"index_n_heads\": " << s.index_heads << ",\n";
      out << "  \"index_head_dim\": " << s.index_dim << ",\n";
      out << "  \"index_topk\": " << s.dsa_topk << ",\n";
    } else {
      out << "  \"rope_interleave\": true,\n";
    }
    out << "  \"topk_method\": \"noaux_tc\",\n";
    out << "  \"scoring_func\": \"sigmoid\",\n";
    out << "  \"num_nextn_predict_layers\": " << s.mtp_file << ",\n";
  } else if (s.limited) {
    out << "  \"n_group\": " << s.groups << ",\n";
    out << "  \"topk_group\": " << s.top_groups << ",\n";
    out << "  \"topk_method\": \"group_limited_greedy\",\n";
    out << "  \"scoring_func\": \"softmax\",\n";
  } else {
    out << "  \"topk_method\": \"greedy\",\n";
    out << "  \"scoring_func\": \"softmax\",\n";
  }
  if (s.yarn) {
    out << "  \"rope_scaling\": {\"type\": \"yarn\", \"factor\": "
        << number(s.factor)
        << ", \"original_max_position_embeddings\": " << s.original
        << ", \"beta_fast\": 32, \"beta_slow\": 1, \"mscale\": "
        << number(s.mscale) << ", \"mscale_all_dim\": " << number(s.mscale_all)
        << "},\n";
  }
  if (s.block_rows > 0) {
    out << "  \"quantization_config\": {\"activation_scheme\": \"dynamic\", "
           "\"fmt\": \"e4m3\", \"quant_method\": \"fp8\", "
           "\"weight_block_size\": ["
        << s.block_rows << ", " << s.block_cols << "]},\n";
  }
  out << "  \"rope_theta\": " << number(s.theta) << ",\n";
  out << "  \"bos_token_id\": 0,\n";
  out << "  \"eos_token_id\": 1\n";
  out << "}\n";
  return out.str();
}

// Веса в раскладке transformers: имя -> (форма, значения).
struct Raw {
  std::vector<int64_t> shape;
  std::vector<double> values;
};

class Weights {
 public:
  explicit Weights(uint32_t seed) : state_(seed) {}

  double uniform() {
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<double>(state_ >> 8) / 16777216.0 - 0.5;  // (-0.5, 0.5)
  }

  void matrix(const std::string& name, int64_t out, int64_t in,
              double gain = 1.0) {
    Raw raw;
    raw.shape = {out, in};
    const double scale = gain * 2.0 * 1.2 / std::sqrt(static_cast<double>(in));
    for (int64_t i = 0; i < out * in; ++i) {
      raw.values.push_back(uniform() * scale);
    }
    all_[name] = raw;
  }
  void vector_of(const std::string& name, int64_t n, double center,
                 double spread) {
    Raw raw;
    raw.shape = {n};
    for (int64_t i = 0; i < n; ++i) {
      raw.values.push_back(center + uniform() * spread);
    }
    all_[name] = raw;
  }
  const Raw& get(const std::string& name) const {
    const std::map<std::string, Raw>::const_iterator it = all_.find(name);
    LLM_CHECK_MSG(it != all_.end(), "нет весов " << name);
    return it->second;
  }
  const std::map<std::string, Raw>& all() const { return all_; }
  void replace(const std::string& name, const Raw& raw) { all_[name] = raw; }

 private:
  uint32_t state_;
  std::map<std::string, Raw> all_;
};

bool is_moe_layer(const Spec& s, int64_t layer) {
  return layer >= s.first_dense;
}

// Веса одного слоя в раскладке transformers; номер слоя определяет, плотный он
// или разреженный. Те же тензоры лежат у блока модуля MTP.
void add_layer(Weights& w, const Spec& s, int64_t l) {
  const int64_t qk = s.nope + s.rope;
  const std::string p = "model.layers." + std::to_string(l) + ".";
  w.vector_of(p + "input_layernorm.weight", s.d, 1.0, 0.4);
  w.vector_of(p + "post_attention_layernorm.weight", s.d, 1.0, 0.4);
  if (s.q_rank > 0) {
    w.matrix(p + "self_attn.q_a_proj.weight", s.q_rank, s.d);
    w.vector_of(p + "self_attn.q_a_layernorm.weight", s.q_rank, 1.0, 0.4);
    w.matrix(p + "self_attn.q_b_proj.weight", s.heads * qk, s.q_rank);
  } else {
    w.matrix(p + "self_attn.q_proj.weight", s.heads * qk, s.d);
  }
  w.matrix(p + "self_attn.kv_a_proj_with_mqa.weight", s.kv_rank + s.rope, s.d);
  w.vector_of(p + "self_attn.kv_a_layernorm.weight", s.kv_rank, 1.0, 0.4);
  w.matrix(p + "self_attn.kv_b_proj.weight", s.heads * (s.nope + s.value),
           s.kv_rank);
  w.matrix(p + "self_attn.o_proj.weight", s.d, s.heads * s.value);
  if (s.dsa_topk > 0) {
    // Индексатор: имена и формы — DeepseekV32Indexer.
    w.matrix(p + "self_attn.indexer.wq_b.weight", s.index_heads * s.index_dim,
             s.q_rank);
    w.matrix(p + "self_attn.indexer.wk.weight", s.index_dim, s.d);
    w.vector_of(p + "self_attn.indexer.k_norm.weight", s.index_dim, 1.0, 0.4);
    w.vector_of(p + "self_attn.indexer.k_norm.bias", s.index_dim, 0.0, 0.6);
    w.matrix(p + "self_attn.indexer.weights_proj.weight", s.index_heads, s.d,
             3.0);
  }
  if (is_moe_layer(s, l)) {
    w.matrix(p + "mlp.gate.weight", s.experts, s.d, 4.0);
    if (s.v3) {
      w.vector_of(p + "mlp.gate.e_score_correction_bias", s.experts, 0.0,
                  s.use_bias ? 1.2 : 0.0);
    }
    for (int64_t e = 0; e < s.experts; ++e) {
      const std::string q = p + "mlp.experts." + std::to_string(e) + ".";
      w.matrix(q + "gate_proj.weight", s.moe_hidden, s.d);
      w.matrix(q + "up_proj.weight", s.moe_hidden, s.d);
      w.matrix(q + "down_proj.weight", s.d, s.moe_hidden);
    }
    if (s.shared > 0) {
      const std::string q = p + "mlp.shared_experts.";
      w.matrix(q + "gate_proj.weight", s.shared * s.moe_hidden, s.d);
      w.matrix(q + "up_proj.weight", s.shared * s.moe_hidden, s.d);
      w.matrix(q + "down_proj.weight", s.d, s.shared * s.moe_hidden);
    }
  } else {
    w.matrix(p + "mlp.gate_proj.weight", s.ffn, s.d);
    w.matrix(p + "mlp.up_proj.weight", s.ffn, s.d);
    w.matrix(p + "mlp.down_proj.weight", s.d, s.ffn);
  }
}

Weights make_weights(const Spec& s, uint32_t seed) {
  Weights w(seed);
  w.matrix("model.embed_tokens.weight", s.vocab, s.d, 4.0);
  for (int64_t l = 0; l < s.layers; ++l) {
    add_layer(w, s, l);
  }
  w.vector_of("model.norm.weight", s.d, 1.0, 0.4);
  if (!s.tied) {
    w.matrix("lm_head.weight", s.vocab, s.d, 2.0);
  }
  // Модули MTP — после всего остального, чтобы веса основной модели не
  // зависели от их числа.
  for (int64_t k = 1; k <= s.mtp_weights; ++k) {
    const int64_t l = s.layers + k - 1;
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_layer(w, s, l);
    w.vector_of(p + "enorm.weight", s.d, 1.0, 0.4);
    w.vector_of(p + "hnorm.weight", s.d, 1.0, 0.4);
    w.matrix(p + "eh_proj.weight", s.d, 2 * s.d);
    w.vector_of(p + "shared_head.norm.weight", s.d, 1.0, 0.4);
    // Копии таблицы и головы, как в файлах V3.
    w.replace(p + "embed_tokens.weight", w.get("model.embed_tokens.weight"));
    Raw head = w.get(s.tied ? "model.embed_tokens.weight" : "lm_head.weight");
    if (s.mtp_head_differs) {
      head.values[0] += 0.5;
    }
    w.replace(p + "shared_head.head.weight", head);
  }
  return w;
}

std::vector<NamedTensor> to_tensors(const Weights& w) {
  std::vector<NamedTensor> out;
  for (std::map<std::string, Raw>::const_iterator it = w.all().begin();
       it != w.all().end(); ++it) {
    NamedTensor named;
    named.name = it->first;
    std::vector<float> values(it->second.values.begin(),
                              it->second.values.end());
    named.value =
        llm::Tensor::from_values(llm::Shape(it->second.shape), values);
    out.push_back(named);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Эталон: прямой проход по формулам transformers, в double.

using Vec = std::vector<double>;

Vec matvec(const Raw& w, const Vec& x) {
  const int64_t out = w.shape[0];
  const int64_t in = w.shape[1];
  LLM_CHECK_EQ(static_cast<int64_t>(x.size()), in);
  Vec y(static_cast<std::size_t>(out), 0.0);
  for (int64_t o = 0; o < out; ++o) {
    double sum = 0.0;
    for (int64_t i = 0; i < in; ++i) {
      sum += w.values[static_cast<std::size_t>(o * in + i)] *
             x[static_cast<std::size_t>(i)];
    }
    y[static_cast<std::size_t>(o)] = sum;
  }
  return y;
}

Vec rms_norm(const Vec& x, const Raw& weight, double eps) {
  double sum = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    sum += x[i] * x[i];
  }
  const double inverse =
      1.0 / std::sqrt(sum / static_cast<double>(x.size()) + eps);
  Vec y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    y[i] = weight.values[i] * (x[i] * inverse);
  }
  return y;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

double yarn_mscale(double scale, double m) {
  return scale <= 1.0 ? 1.0 : 0.1 * m * std::log(scale) + 1.0;
}

// inv_freq и множитель на cos/sin — _compute_yarn_parameters,
// modeling_rope_utils.py, переписано по тексту.
void rope_tables(const Spec& s, Vec* inverse, double* attention_factor) {
  const int64_t dim = s.rope;
  Vec ext;
  Vec interp;
  for (int64_t i = 0; i < dim / 2; ++i) {
    const double pos = std::pow(s.theta, static_cast<double>(2 * i) / dim);
    ext.push_back(1.0 / pos);
    interp.push_back(1.0 / (s.factor * pos));
  }
  *attention_factor = 1.0;
  inverse->assign(ext.begin(), ext.end());
  if (!s.yarn) {
    return;
  }
  *attention_factor =
      yarn_mscale(s.factor, s.mscale) / yarn_mscale(s.factor, s.mscale_all);
  const auto correction_dim = [&](double rotations) {
    return dim *
           std::log(static_cast<double>(s.original) /
                    (rotations * 2.0 * M_PI)) /
           (2.0 * std::log(s.theta));
  };
  double low = std::floor(correction_dim(32.0));
  double high = std::ceil(correction_dim(1.0));
  low = std::max(low, 0.0);
  high = std::min(high, static_cast<double>(dim - 1));
  if (low == high) {
    high += 0.001;
  }
  for (int64_t i = 0; i < dim / 2; ++i) {
    const double ramp = std::min(
        1.0, std::max(0.0, (static_cast<double>(i) - low) / (high - low)));
    const double extrapolation = 1.0 - ramp;
    (*inverse)[static_cast<std::size_t>(i)] =
        interp[static_cast<std::size_t>(i)] * (1.0 - extrapolation) +
        ext[static_cast<std::size_t>(i)] * extrapolation;
  }
}

// apply_rotary_pos_emb_interleave: пары соседних каналов, но результат
// раскладывается половинками (modeling_deepseek_v3.py, одноимённая функция).
Vec rotate_interleaved(const Vec& r, int64_t position, const Vec& inverse,
                       double attention_factor) {
  const std::size_t half = r.size() / 2;
  Vec out(r.size());
  for (std::size_t i = 0; i < half; ++i) {
    const double angle = static_cast<double>(position) * inverse[i];
    const double c = std::cos(angle) * attention_factor;
    const double s = std::sin(angle) * attention_factor;
    out[i] = r[2 * i] * c - r[2 * i + 1] * s;
    out[half + i] = r[2 * i + 1] * c + r[2 * i] * s;
  }
  return out;
}

Vec mlp_forward(const Weights& w, const std::string& p, const Vec& x) {
  const Vec gate = matvec(w.get(p + "gate_proj.weight"), x);
  const Vec up = matvec(w.get(p + "up_proj.weight"), x);
  Vec hidden(gate.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    hidden[i] = silu(gate[i]) * up[i];
  }
  return matvec(w.get(p + "down_proj.weight"), hidden);
}

// Какие эксперты выбраны и с какими весами — DeepseekV3TopkRouter.forward и
// DeepseekV2TopkRouter.forward (ветка greedy).
void route(const Spec& s, const Weights& w, const std::string& p, const Vec& x,
           std::vector<int64_t>* picked, Vec* weights) {
  const Vec logits = matvec(w.get(p + "mlp.gate.weight"), x);
  const std::size_t n = logits.size();
  Vec scores(n);
  Vec choice(n);
  if (s.v3) {
    const Raw& bias = w.get(p + "mlp.gate.e_score_correction_bias");
    for (std::size_t e = 0; e < n; ++e) {
      scores[e] = 1.0 / (1.0 + std::exp(-logits[e]));
      choice[e] = scores[e] + bias.values[e];
    }
    const std::size_t per_group = n / static_cast<std::size_t>(s.groups);
    std::vector<std::pair<double, int64_t>> group_scores;
    for (int64_t g = 0; g < s.groups; ++g) {
      Vec inside(
          choice.begin() + static_cast<long>(g) * static_cast<long>(per_group),
          choice.begin() +
              static_cast<long>(g + 1) * static_cast<long>(per_group));
      std::sort(inside.begin(), inside.end(), std::greater<double>());
      group_scores.push_back(std::make_pair(inside[0] + inside[1], g));
    }
    std::sort(group_scores.begin(), group_scores.end(),
              std::greater<std::pair<double, int64_t>>());
    std::vector<bool> allowed(static_cast<std::size_t>(s.groups), false);
    for (int64_t k = 0; k < s.top_groups; ++k) {
      allowed[static_cast<std::size_t>(
          group_scores[static_cast<std::size_t>(k)].second)] = true;
    }
    for (std::size_t e = 0; e < n; ++e) {
      if (!allowed[e / per_group]) {
        choice[e] = -1e300;
      }
    }
  } else {
    double top = logits[0];
    for (std::size_t e = 1; e < n; ++e) {
      top = std::max(top, logits[e]);
    }
    double sum = 0.0;
    for (std::size_t e = 0; e < n; ++e) {
      scores[e] = std::exp(logits[e] - top);
      sum += scores[e];
    }
    for (std::size_t e = 0; e < n; ++e) {
      scores[e] /= sum;
      choice[e] = scores[e];
    }
    if (s.limited) {
      // group_limited_greedy, modeling_deepseek_v2.py:104-115: оценка группы —
      // наибольшая вероятность в ней; вне прошедших групп — нуль.
      const std::size_t per_group = n / static_cast<std::size_t>(s.groups);
      std::vector<std::pair<double, int64_t>> group_scores;
      for (int64_t g = 0; g < s.groups; ++g) {
        Vec inside(scores.begin() + static_cast<long>(g * per_group),
                   scores.begin() + static_cast<long>((g + 1) * per_group));
        std::sort(inside.begin(), inside.end(), std::greater<double>());
        group_scores.push_back(std::make_pair(
            s.sum_scores ? inside[0] + inside[1] : inside[0], g));
      }
      std::sort(group_scores.begin(), group_scores.end(),
                std::greater<std::pair<double, int64_t>>());
      std::vector<bool> allowed(static_cast<std::size_t>(s.groups), false);
      for (int64_t k = 0; k < s.top_groups; ++k) {
        allowed[static_cast<std::size_t>(
            group_scores[static_cast<std::size_t>(k)].second)] = true;
      }
      for (std::size_t e = 0; e < n; ++e) {
        if (!allowed[e / per_group]) {
          choice[e] = 0.0;
        }
      }
    }
  }
  std::vector<std::pair<double, int64_t>> order;
  for (std::size_t e = 0; e < n; ++e) {
    order.push_back(std::make_pair(choice[e], static_cast<int64_t>(e)));
  }
  std::sort(order.begin(), order.end(),
            std::greater<std::pair<double, int64_t>>());
  double total = 0.0;
  for (int64_t k = 0; k < s.per_token; ++k) {
    const int64_t e = order[static_cast<std::size_t>(k)].second;
    picked->push_back(e);
    weights->push_back(scores[static_cast<std::size_t>(e)]);
    total += scores[static_cast<std::size_t>(e)];
  }
  for (std::size_t k = 0; k < weights->size(); ++k) {
    if (s.v3 && s.normalize) {
      (*weights)[k] /= total + 1e-20;
    }
    (*weights)[k] *= s.scale;
  }
}

Vec moe_forward(const Spec& s, const Weights& w, const std::string& p,
                const Vec& x, std::vector<std::vector<int64_t>>* log) {
  std::vector<int64_t> picked;
  Vec weights;
  route(s, w, p, x, &picked, &weights);
  if (log != nullptr) {
    log->push_back(picked);
  }
  Vec out(x.size(), 0.0);
  for (std::size_t k = 0; k < picked.size(); ++k) {
    const Vec y =
        mlp_forward(w, p + "mlp.experts." + std::to_string(picked[k]) + ".", x);
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] += y[i] * weights[k];
    }
  }
  if (s.shared > 0) {
    const Vec y = mlp_forward(w, p + "mlp.shared_experts.", x);
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] += y[i];
    }
  }
  return out;
}

// Поворот «половинками» (rotate_half): пара (i, i + n/2), частота i. Так
// вращает индексатор DSA (apply_rotary_pos_emb в modeling_deepseek_v32.py).
Vec rotate_halves(const Vec& r, int64_t position, const Vec& inverse,
                  double attention_factor) {
  const std::size_t half = r.size() / 2;
  Vec out(r.size());
  for (std::size_t i = 0; i < half; ++i) {
    const double angle = static_cast<double>(position) * inverse[i];
    const double c = std::cos(angle) * attention_factor;
    const double s = std::sin(angle) * attention_factor;
    out[i] = r[i] * c - r[half + i] * s;
    out[half + i] = r[half + i] * c + r[i] * s;
  }
  return out;
}

Vec layer_norm_ref(const Vec& x, const Raw& weight, const Raw& bias,
                   double eps) {
  double mean = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    mean += x[i];
  }
  mean /= static_cast<double>(x.size());
  double variance = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    variance += (x[i] - mean) * (x[i] - mean);
  }
  variance /= static_cast<double>(x.size());
  Vec y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    y[i] = (x[i] - mean) / std::sqrt(variance + eps) * weight.values[i] +
           bias.values[i];
  }
  return y;
}

// Один слой по формулам transformers над xs (позиции по порядку). Тот же код
// проходит основные слои и блок модуля MTP.
void run_layer(const Spec& s, const Weights& w, int64_t l, std::vector<Vec>* xs,
               std::vector<std::vector<int64_t>>* log) {
  std::vector<Vec>& x = *xs;
  const int64_t T = static_cast<int64_t>(x.size());
  const int64_t qk = s.nope + s.rope;
  const double eps = 1e-6;
  Vec inverse;
  double attention_factor = 1.0;
  rope_tables(s, &inverse, &attention_factor);
  double scaling = std::pow(static_cast<double>(qk), -0.5);
  if (s.yarn && s.mscale_all != 0.0) {
    const double m = yarn_mscale(s.factor, s.mscale_all);
    scaling = scaling * m * m;
  }

  const std::string p = "model.layers." + std::to_string(l) + ".";
  // --- внимание ---
  std::vector<Vec> q(static_cast<std::size_t>(T));
  std::vector<Vec> latent(static_cast<std::size_t>(T));
  std::vector<Vec> k_rot(static_cast<std::size_t>(T));
  std::vector<Vec> inputs(static_cast<std::size_t>(T));  // для индексатора
  std::vector<Vec> residues(static_cast<std::size_t>(T));  // сжатый запрос
  for (int64_t t = 0; t < T; ++t) {
    const Vec h = rms_norm(x[static_cast<std::size_t>(t)],
                           w.get(p + "input_layernorm.weight"), eps);
    inputs[static_cast<std::size_t>(t)] = h;
    Vec query;
    if (s.q_rank > 0) {
      residues[static_cast<std::size_t>(t)] =
          rms_norm(matvec(w.get(p + "self_attn.q_a_proj.weight"), h),
                   w.get(p + "self_attn.q_a_layernorm.weight"), eps);
      query = matvec(w.get(p + "self_attn.q_b_proj.weight"),
                     residues[static_cast<std::size_t>(t)]);
    } else {
      query = matvec(w.get(p + "self_attn.q_proj.weight"), h);
    }
    const Vec compressed =
        matvec(w.get(p + "self_attn.kv_a_proj_with_mqa.weight"), h);
    Vec lat(compressed.begin(), compressed.begin() + s.kv_rank);
    Vec rot(compressed.begin() + s.kv_rank, compressed.end());
    latent[static_cast<std::size_t>(t)] =
        rms_norm(lat, w.get(p + "self_attn.kv_a_layernorm.weight"), eps);
    k_rot[static_cast<std::size_t>(t)] =
        rotate_interleaved(rot, t, inverse, attention_factor);
    // Запрос: по головам [nope, rot], повёрнутая часть — как у ключа.
    Vec rotated(query.size());
    for (int64_t head = 0; head < s.heads; ++head) {
      const std::size_t base = static_cast<std::size_t>(head * qk);
      for (int64_t i = 0; i < s.nope; ++i) {
        rotated[base + static_cast<std::size_t>(i)] =
            query[base + static_cast<std::size_t>(i)];
      }
      const Vec part(query.begin() + static_cast<long>(base) + s.nope,
                     query.begin() + static_cast<long>(base) + qk);
      const Vec turned = rotate_interleaved(part, t, inverse, attention_factor);
      for (int64_t i = 0; i < s.rope; ++i) {
        rotated[base + static_cast<std::size_t>(s.nope + i)] =
            turned[static_cast<std::size_t>(i)];
      }
    }
    q[static_cast<std::size_t>(t)] = rotated;
  }
  // Индексатор DSA (DeepseekV32Indexer.forward): оценка позиции u для
  // запроса t — сумма по головам w_h * ReLU(D^-0.5 q_h . k_u), поворот
  // «половинками» по первым qk_rope_head_dim каналам головы; выбираются
  // index_topk лучших среди u <= t.
  std::vector<std::vector<bool>> allowed(static_cast<std::size_t>(T));
  for (int64_t t = 0; t < T; ++t) {
    allowed[static_cast<std::size_t>(t)].assign(static_cast<std::size_t>(t + 1),
                                                true);
  }
  if (s.dsa_topk > 0) {
    const int64_t H = s.index_heads;
    const int64_t D = s.index_dim;
    std::vector<Vec> keys(static_cast<std::size_t>(T));
    std::vector<Vec> queries(static_cast<std::size_t>(T));
    std::vector<Vec> head_weights(static_cast<std::size_t>(T));
    for (int64_t t = 0; t < T; ++t) {
      const Vec& h = inputs[static_cast<std::size_t>(t)];
      Vec k =
          layer_norm_ref(matvec(w.get(p + "self_attn.indexer.wk.weight"), h),
                         w.get(p + "self_attn.indexer.k_norm.weight"),
                         w.get(p + "self_attn.indexer.k_norm.bias"), 1e-6);
      const Vec k_head(k.begin(), k.begin() + s.rope);
      const Vec k_turned = rotate_halves(k_head, t, inverse, attention_factor);
      std::copy(k_turned.begin(), k_turned.end(), k.begin());
      keys[static_cast<std::size_t>(t)] = k;

      Vec q = matvec(w.get(p + "self_attn.indexer.wq_b.weight"),
                     residues[static_cast<std::size_t>(t)]);
      for (int64_t head = 0; head < H; ++head) {
        const Vec part(q.begin() + head * D, q.begin() + head * D + s.rope);
        const Vec turned = rotate_halves(part, t, inverse, attention_factor);
        std::copy(turned.begin(), turned.end(), q.begin() + head * D);
      }
      queries[static_cast<std::size_t>(t)] = q;
      Vec weights =
          matvec(w.get(p + "self_attn.indexer.weights_proj.weight"), h);
      for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] *= std::pow(static_cast<double>(H), -0.5);
      }
      head_weights[static_cast<std::size_t>(t)] = weights;
    }
    for (int64_t t = 0; t < T; ++t) {
      std::vector<std::pair<double, int64_t>> ranked;
      for (int64_t u = 0; u <= t; ++u) {
        double total = 0.0;
        for (int64_t head = 0; head < H; ++head) {
          double dot = 0.0;
          for (int64_t i = 0; i < D; ++i) {
            dot +=
                queries[static_cast<std::size_t>(t)]
                       [static_cast<std::size_t>(head * D + i)] *
                keys[static_cast<std::size_t>(u)][static_cast<std::size_t>(i)];
          }
          total += head_weights[static_cast<std::size_t>(t)]
                               [static_cast<std::size_t>(head)] *
                   std::max(0.0, dot * std::pow(static_cast<double>(D), -0.5));
        }
        ranked.push_back(std::make_pair(-total, u));  // по убыванию оценки
      }
      std::sort(ranked.begin(), ranked.end());
      std::fill(allowed[static_cast<std::size_t>(t)].begin(),
                allowed[static_cast<std::size_t>(t)].end(), false);
      for (int64_t j = 0;
           j <
           std::min<int64_t>(s.dsa_topk, static_cast<int64_t>(ranked.size()));
           ++j) {
        allowed[static_cast<std::size_t>(t)][static_cast<std::size_t>(
            ranked[static_cast<std::size_t>(j)].second)] = true;
      }
    }
  }
  std::vector<Vec> expanded(static_cast<std::size_t>(T));
  for (int64_t t = 0; t < T; ++t) {
    expanded[static_cast<std::size_t>(t)] =
        matvec(w.get(p + "self_attn.kv_b_proj.weight"),
               latent[static_cast<std::size_t>(t)]);
  }
  for (int64_t t = 0; t < T; ++t) {
    Vec joined(static_cast<std::size_t>(s.heads * s.value), 0.0);
    for (int64_t head = 0; head < s.heads; ++head) {
      Vec score(static_cast<std::size_t>(t + 1));
      double top = -1e300;
      for (int64_t u = 0; u <= t; ++u) {
        const Vec& e = expanded[static_cast<std::size_t>(u)];
        double dot = 0.0;
        for (int64_t i = 0; i < s.nope; ++i) {
          dot += q[static_cast<std::size_t>(t)]
                  [static_cast<std::size_t>(head * qk + i)] *
                 e[static_cast<std::size_t>(head * (s.nope + s.value) + i)];
        }
        for (int64_t i = 0; i < s.rope; ++i) {
          dot +=
              q[static_cast<std::size_t>(t)]
               [static_cast<std::size_t>(head * qk + s.nope + i)] *
              k_rot[static_cast<std::size_t>(u)][static_cast<std::size_t>(i)];
        }
        score[static_cast<std::size_t>(u)] =
            allowed[static_cast<std::size_t>(t)][static_cast<std::size_t>(u)]
                ? dot * scaling
                : -1e300;
        top = std::max(top, score[static_cast<std::size_t>(u)]);
      }
      double sum = 0.0;
      for (int64_t u = 0; u <= t; ++u) {
        score[static_cast<std::size_t>(u)] =
            std::exp(score[static_cast<std::size_t>(u)] - top);
        sum += score[static_cast<std::size_t>(u)];
      }
      for (int64_t u = 0; u <= t; ++u) {
        const double probability = score[static_cast<std::size_t>(u)] / sum;
        const Vec& e = expanded[static_cast<std::size_t>(u)];
        for (int64_t i = 0; i < s.value; ++i) {
          joined[static_cast<std::size_t>(head * s.value + i)] +=
              probability * e[static_cast<std::size_t>(
                                head * (s.nope + s.value) + s.nope + i)];
        }
      }
    }
    const Vec attended = matvec(w.get(p + "self_attn.o_proj.weight"), joined);
    for (std::size_t i = 0; i < attended.size(); ++i) {
      x[static_cast<std::size_t>(t)][i] += attended[i];
    }
  }
  // --- FFN ---
  for (int64_t t = 0; t < T; ++t) {
    const Vec h = rms_norm(x[static_cast<std::size_t>(t)],
                           w.get(p + "post_attention_layernorm.weight"), eps);
    const Vec y = is_moe_layer(s, l) ? moe_forward(s, w, p, h, log)
                                     : mlp_forward(w, p + "mlp.", h);
    for (std::size_t i = 0; i < y.size(); ++i) {
      x[static_cast<std::size_t>(t)][i] += y[i];
    }
  }
}

// Логиты всех позиций, (T, vocab). log получает выбор экспертов по токенам и
// слоям — по нему видно, что групповой выбор и сдвиг что-то меняют.
std::vector<Vec> reference_logits(const Spec& s, const Weights& w,
                                  const std::vector<int32_t>& ids,
                                  std::vector<std::vector<int64_t>>* log,
                                  std::vector<Vec>* hidden = nullptr) {
  const int64_t T = static_cast<int64_t>(ids.size());
  const double eps = 1e-6;
  std::vector<Vec> x;
  const Raw& embed = w.get("model.embed_tokens.weight");
  for (int64_t t = 0; t < T; ++t) {
    Vec row(static_cast<std::size_t>(s.d));
    for (int64_t i = 0; i < s.d; ++i) {
      row[static_cast<std::size_t>(i)] = embed.values[static_cast<std::size_t>(
          ids[static_cast<std::size_t>(t)] * s.d + i)];
    }
    x.push_back(row);
  }

  for (int64_t l = 0; l < s.layers; ++l) {
    run_layer(s, w, l, &x, log);
  }
  std::vector<Vec> logits;
  for (int64_t t = 0; t < T; ++t) {
    const Vec normed = rms_norm(x[static_cast<std::size_t>(t)],
                                w.get("model.norm.weight"), eps);
    if (hidden != nullptr) {
      hidden->push_back(normed);
    }
    logits.push_back(
        matvec(w.get(s.tied ? "model.embed_tokens.weight" : "lm_head.weight"),
               normed));
  }
  return logits;
}

// Модуль MTP номер depth над скрытыми состояниями previous (после нормировки,
// по позициям): в позиции t токен ids[t + depth], как в обучении (model.cpp,
// цикл потери). Возвращает состояния модуля после его нормировки; логиты —
// общей головой.
std::vector<Vec> reference_mtp(const Spec& s, const Weights& w,
                               const std::vector<int32_t>& ids, int64_t depth,
                               const std::vector<Vec>& previous,
                               std::vector<Vec>* logits) {
  const double eps = 1e-6;
  const int64_t length = static_cast<int64_t>(previous.size()) - 1;
  const int64_t l = s.layers + depth - 1;
  const std::string p = "model.layers." + std::to_string(l) + ".";
  const Raw& embed = w.get("model.embed_tokens.weight");
  const Raw& joined = w.get(p + "eh_proj.weight");
  std::vector<Vec> x;
  for (int64_t t = 0; t < length; ++t) {
    Vec token(static_cast<std::size_t>(s.d));
    for (int64_t i = 0; i < s.d; ++i) {
      token[static_cast<std::size_t>(i)] =
          embed.values[static_cast<std::size_t>(
              ids[static_cast<std::size_t>(t + depth)] * s.d + i)];
    }
    Vec both = rms_norm(token, w.get(p + "enorm.weight"), eps);
    const Vec state = rms_norm(previous[static_cast<std::size_t>(t)],
                               w.get(p + "hnorm.weight"), eps);
    both.insert(both.end(), state.begin(), state.end());
    x.push_back(matvec(joined, both));
  }
  run_layer(s, w, l, &x, nullptr);
  std::vector<Vec> out;
  for (int64_t t = 0; t < length; ++t) {
    out.push_back(rms_norm(x[static_cast<std::size_t>(t)],
                           w.get(p + "shared_head.norm.weight"), eps));
    if (logits != nullptr) {
      logits->push_back(
          matvec(w.get(s.tied ? "model.embed_tokens.weight" : "lm_head.weight"),
                 out.back()));
    }
  }
  return out;
}

const std::vector<int32_t> kIds = {3, 17, 5, 5, 11, 2, 19, 8};

// Наибольшая относительная ошибка логитов нашей модели против эталона:
// |a - b| / (наибольший |эталон| по всем логитам).
double compare_with_reference(const Spec& s, uint32_t seed, double* spread,
                              std::vector<std::string>* unused) {
  const Weights w = make_weights(s, seed);
  const std::string path = "/tmp/llm_deepseek_import.safetensors";
  llm::serialize::write_safetensors(path, to_tensors(w));
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "проба", 16);
  llm::nn::Model model(read.model, 1);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &model);
  if (unused != nullptr) {
    *unused = report.unused;
  }
  const llm::Tensor ours =
      model.forward(kIds, 1, static_cast<int64_t>(kIds.size()))
          .value()
          .contiguous();
  const std::vector<Vec> theirs = reference_logits(s, w, kIds, nullptr);
  double largest = 0.0;
  double worst = 0.0;
  double low = 1e300;
  double high = -1e300;
  for (std::size_t t = 0; t < theirs.size(); ++t) {
    for (std::size_t v = 0; v < theirs[t].size(); ++v) {
      largest = std::max(largest, std::fabs(theirs[t][v]));
      low = std::min(low, theirs[t][v]);
      high = std::max(high, theirs[t][v]);
    }
  }
  for (std::size_t t = 0; t < theirs.size(); ++t) {
    for (std::size_t v = 0; v < theirs[t].size(); ++v) {
      const double mine = ours.data()[t * theirs[t].size() + v];
      worst = std::max(worst, std::fabs(mine - theirs[t][v]) / largest);
    }
  }
  if (spread != nullptr) {
    *spread = high - low;
  }
  std::remove(path.c_str());
  return worst;
}

}  // namespace

namespace {

// Допуск взят измерением: на всех вариантах ниже ошибка 1.4e-7..6.7e-7
// (печатается при прогоне; наибольшая — модуль MTP с индексатором на глубине
// два), допуск — в четыре раза выше наибольшей.
const double kTolerance = 2.7e-6;

struct Variant {
  const char* name;
  Spec spec;
};

std::vector<Variant> variants() {
  std::vector<Variant> out;
  Spec base;
  out.push_back({"V3 с сжатием запроса, группами и сдвигом", base});
  Spec direct = base;
  direct.q_rank = 0;
  out.push_back({"V3 без сжатия запроса", direct});
  Spec stretched = base;
  stretched.yarn = true;
  out.push_back({"V3 с YaRN (mscale и mscale_all_dim)", stretched});
  Spec flat = base;
  flat.groups = 1;
  flat.top_groups = 1;
  flat.normalize = false;
  flat.shared = 2;
  out.push_back({"V3 без групп и нормировки, два общих эксперта", flat});
  Spec v2;
  v2.v3 = false;
  v2.q_rank = 0;
  v2.scale = 1.0;
  v2.shared = 2;
  v2.first_dense = 0;
  out.push_back({"V2 greedy, как у V2-Lite", v2});
  Spec v2_scaled = v2;
  v2_scaled.scale = 2.0;
  v2_scaled.q_rank = 6;
  v2_scaled.yarn = true;
  out.push_back(
      {"V2 greedy с множителем 2, сжатием запроса и YaRN", v2_scaled});
  Spec v2_limited = v2_scaled;
  v2_limited.limited = true;
  v2_limited.groups = 4;
  v2_limited.top_groups = 2;
  out.push_back({"V2 group_limited_greedy, четыре группы", v2_limited});
  Spec v2_single_groups = v2_limited;
  v2_single_groups.groups = 8;
  v2_single_groups.top_groups = 4;
  out.push_back(
      {"V2 group_limited_greedy, группы по одному эксперту", v2_single_groups});
  // V3.2: индексатор DSA. Три позиции из восьми — разреженность видна с
  // четвёртой позиции; вторая — с поворотом YaRN; третья — позиций больше, чем
  // токенов (индексатор есть, а отбрасывать нечего).
  Spec sparse = base;
  sparse.dsa_topk = 3;
  out.push_back({"V3.2, индексатор DSA, три позиции из восьми", sparse});
  Spec sparse_yarn = sparse;
  sparse_yarn.yarn = true;
  sparse_yarn.dsa_topk = 2;
  sparse_yarn.index_dim = 4;  // голова индексатора ровно по части с позицией
  out.push_back(
      {"V3.2, DSA с YaRN, две позиции, голова индексатора 4", sparse_yarn});
  Spec generous = base;
  generous.dsa_topk = 64;
  out.push_back({"V3.2, индексатор при topk больше длины", generous});
  // Данные, на которых максимум и сумма двух лучших выбирают РАЗНЫЕ группы
  // (проверяется в GroupLimitedRoutingOfV2IsVisibleAndMapped): модель с суммой
  // вместо максимума здесь разошлась бы с эталоном.
  Spec v2_wide = v2_limited;
  v2_wide.experts = 32;
  v2_wide.top_groups = 1;
  out.push_back({"V2 group_limited_greedy, 32 эксперта, одна группа", v2_wide});
  return out;
}

}  // namespace

LLM_TEST(DeepSeekImport, LogitsMatchReferenceFormulasOnEveryVariant) {
  const std::vector<Variant> all = variants();
  for (std::size_t i = 0; i < all.size(); ++i) {
    double spread = 0.0;
    std::vector<std::string> unused;
    const double error = compare_with_reference(
        all[i].spec, 11 + static_cast<uint32_t>(i), &spread, &unused);
    std::fprintf(stderr, "  %-50s ошибка %.2e, размах %.2f\n", all[i].name,
                 error, spread);
    LLM_CHECK_MSG(unused.empty(), all[i].name);
    LLM_CHECK_MSG(spread > 0.5, all[i].name << ": логиты почти одинаковы");
    LLM_CHECK_MSG(error < kTolerance, all[i].name << ": ошибка " << error);
  }
}

LLM_TEST(DeepSeekImport, ReferenceIsSensitiveToEveryMechanismItChecks) {
  // Сторожа непустоты: если выключить механизм в эталоне, результат обязан
  // измениться заметно больше допуска. Иначе сверка выше не отличала бы
  // «механизм прочитан верно» от «механизм не влияет на этих данных».
  const Spec base;
  const Weights w = make_weights(base, 11);
  const std::vector<Vec> reference = reference_logits(base, w, kIds, nullptr);
  const auto distance = [&](const Spec& other, const Weights& weights) {
    const std::vector<Vec> changed =
        reference_logits(other, weights, kIds, nullptr);
    double largest = 0.0;
    double diff = 0.0;
    for (std::size_t t = 0; t < reference.size(); ++t) {
      for (std::size_t v = 0; v < reference[t].size(); ++v) {
        largest = std::max(largest, std::fabs(reference[t][v]));
        diff = std::max(diff, std::fabs(reference[t][v] - changed[t][v]));
      }
    }
    return diff / largest;
  };

  Spec no_groups = base;
  no_groups.groups = 1;
  no_groups.top_groups = 1;
  LLM_CHECK(distance(no_groups, w) > 100 * kTolerance);

  Spec no_normalize = base;
  no_normalize.normalize = false;
  LLM_CHECK(distance(no_normalize, w) > 100 * kTolerance);

  Spec other_scale = base;
  other_scale.scale = 1.0;
  LLM_CHECK(distance(other_scale, w) > 100 * kTolerance);

  Spec stretched = base;
  stretched.yarn = true;
  LLM_CHECK(distance(stretched, w) > 100 * kTolerance);
  // Каждая из двух частей YaRN по отдельности тоже видна: масштаб внимания
  // (mscale_all_dim) и множитель на повёрнутые каналы (отношение mscale).
  Spec only_ratio = stretched;
  only_ratio.mscale_all = 0.0;
  LLM_CHECK(distance(only_ratio, w) > 100 * kTolerance);
  Spec same_scales = stretched;
  same_scales.mscale = same_scales.mscale_all;
  LLM_CHECK(distance(same_scales, w) > 100 * kTolerance);

  // Сдвиг роутера: без него выбор экспертов другой.
  Spec no_bias = base;
  no_bias.use_bias = false;
  const Weights unbiased = make_weights(no_bias, 11);
  std::vector<std::vector<int64_t>> with_bias;
  std::vector<std::vector<int64_t>> without_bias;
  reference_logits(base, w, kIds, &with_bias);
  reference_logits(no_bias, unbiased, kIds, &without_bias);
  int different = 0;
  for (std::size_t i = 0; i < with_bias.size(); ++i) {
    std::vector<int64_t> a = with_bias[i];
    std::vector<int64_t> b = without_bias[i];
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    different += a != b ? 1 : 0;
  }
  LLM_CHECK_MSG(different > 0, "сдвиг ни разу не изменил выбор");

  // Групповой выбор: у части токенов лучшие эксперты по оценке не входят в
  // выбранные группы.
  std::vector<std::vector<int64_t>> grouped;
  std::vector<std::vector<int64_t>> ungrouped;
  reference_logits(base, w, kIds, &grouped);
  reference_logits(no_groups, w, kIds, &ungrouped);
  int moved = 0;
  for (std::size_t i = 0; i < grouped.size(); ++i) {
    std::vector<int64_t> a = grouped[i];
    std::vector<int64_t> b = ungrouped[i];
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    moved += a != b ? 1 : 0;
  }
  LLM_CHECK_MSG(moved > 0, "группы ни разу не изменили выбор");
}

LLM_TEST(DeepSeekImport, IndexerSelectionIsVisibleInTheReference) {
  // Сторож: разреженность что-то меняет, а лишний запас позиций — нет.
  Spec s;
  s.dsa_topk = 3;
  const Weights w = make_weights(s, 71);
  const std::vector<Vec> sparse = reference_logits(s, w, kIds, nullptr);
  Spec roomy = s;
  roomy.dsa_topk = 64;
  const std::vector<Vec> wide = reference_logits(roomy, w, kIds, nullptr);
  double largest = 0.0;
  double difference = 0.0;
  for (std::size_t t = 0; t < sparse.size(); ++t) {
    for (std::size_t v = 0; v < sparse[t].size(); ++v) {
      largest = std::max(largest, std::fabs(wide[t][v]));
      difference = std::max(difference, std::fabs(sparse[t][v] - wide[t][v]));
    }
  }
  LLM_CHECK_MSG(
      difference / largest > 100 * kTolerance,
      "разреженное внимание ничего не изменило: " << difference / largest);
  // Первые три позиции видят всё и так: у них логиты совпадают.
  for (std::size_t t = 0; t < 3; ++t) {
    for (std::size_t v = 0; v < sparse[t].size(); ++v) {
      LLM_CHECK(std::fabs(sparse[t][v] - wide[t][v]) < 1e-9 * largest);
    }
  }
}

LLM_TEST(DeepSeekImport, GroupLimitedRoutingOfV2IsVisibleAndMapped) {
  Spec s;
  s.v3 = false;
  s.q_rank = 0;
  s.scale = 1.0;
  s.limited = true;
  s.groups = 4;
  s.top_groups = 1;  // одна группа: тогда выбор целиком зависит от её оценки
  // Больше экспертов в группе: у групп из двух максимум и сумма двух лучших
  // различаются редко.
  s.experts = 32;
  const llm::nn::ModelConfig m =
      llm::serialize::parse_hf_config(config_json(s), "v2", 16).model;
  LLM_CHECK(!m.moe_sigmoid_router && m.moe_groups == 4 &&
            m.moe_top_groups == 1 && m.moe_group_score_max &&
            !m.moe_normalize_weights);
  // Сторож: у greedy групп нет.
  Spec greedy = s;
  greedy.limited = false;
  const llm::nn::ModelConfig g =
      llm::serialize::parse_hf_config(config_json(greedy), "v2", 16).model;
  LLM_CHECK(g.moe_groups == 0 && g.moe_top_groups == 0 &&
            !g.moe_group_score_max);

  // Групповой выбор меняет выбранных экспертов; и именно по максимуму, а не по
  // сумме двух лучших, — на этих данных они расходятся.
  const Weights w = make_weights(s, 61);
  const auto picks = [&](const Spec& spec) {
    std::vector<std::vector<int64_t>> log;
    reference_logits(spec, w, kIds, &log);
    for (std::size_t i = 0; i < log.size(); ++i) {
      std::sort(log[i].begin(), log[i].end());
    }
    return log;
  };
  const std::vector<std::vector<int64_t>> limited = picks(s);
  const std::vector<std::vector<int64_t>> free_choice = picks(greedy);
  Spec by_sum = s;
  by_sum.sum_scores = true;
  const std::vector<std::vector<int64_t>> summed = picks(by_sum);
  int against_greedy = 0;
  int against_sum = 0;
  for (std::size_t i = 0; i < limited.size(); ++i) {
    against_greedy += limited[i] != free_choice[i] ? 1 : 0;
    against_sum += limited[i] != summed[i] ? 1 : 0;
  }
  LLM_CHECK_MSG(against_greedy > 0, "группы ни разу не изменили выбор");
  LLM_CHECK_MSG(against_sum > 0, "максимум ни разу не разошёлся с суммой");
}

LLM_TEST(DeepSeekImport, V32ConfigMapsIndexerFieldsAndDefaults) {
  Spec s;
  s.dsa_topk = 3;
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "v32", 16);
  const llm::nn::ModelConfig& m = read.model;
  LLM_CHECK(m.dsa_topk == 3 && m.dsa_heads == 3 && m.dsa_head_dim == 8);
  LLM_CHECK(m.mla_q_rank == 6 && m.moe_sigmoid_router && m.dsa());
  LLM_CHECK(read.architecture == "DeepseekV3ForCausalLM" ||
            read.architecture == "DeepseekV32ForCausalLM");
  // Умолчания их класса (configuration_deepseek_v32.py): 64 головы, голова 128,
  // 2048 позиций. Поля опущены целиком; голова индексатора 128 шире части с
  // позицией, поэтому конфигурация допустима.
  const std::string text =
      "{\"model_type\": \"deepseek_v32\", \"vocab_size\": 64, "
      "\"hidden_size\": 32, \"intermediate_size\": 48, "
      "\"num_hidden_layers\": 4, \"num_attention_heads\": 2, "
      "\"n_routed_experts\": 16, \"moe_intermediate_size\": 8, "
      "\"kv_lora_rank\": 8, \"qk_nope_head_dim\": 4, "
      "\"qk_rope_head_dim\": 4, \"v_head_dim\": 4}";
  const llm::nn::ModelConfig d =
      llm::serialize::parse_hf_config(text, "умолчания", 16).model;
  LLM_CHECK(d.dsa_topk == 2048 && d.dsa_heads == 64 && d.dsa_head_dim == 128);
  LLM_CHECK(d.mla_q_rank == 1536 && d.moe_first_dense == 3);
  // Число модулей MTP у V3.2 по умолчанию нулевое: в их классе такого поля нет.
  LLM_CHECK(llm::serialize::parse_hf_config(text, "умолчания", 16)
                .mtp_modules_in_file == 0);
}

LLM_TEST(DeepSeekImport, ConfigFieldsMapToOursByHand) {
  // Ожидаемые значения выписаны вручную по config_json() выше, а не получены
  // той же функцией, которой проверяются.
  const HfConfig v3 =
      llm::serialize::parse_hf_config(config_json(Spec()), "v3", 16);
  const llm::nn::ModelConfig& m = v3.model;
  LLM_CHECK(m.mla_kv_rank == 8 && m.mla_q_rank == 6 && m.mla_nope_dim == 4 &&
            m.mla_rope_dim == 4 && m.mla_value_dim == 4);
  LLM_CHECK(m.n_heads == 2 && m.n_kv_heads == 2 && m.d_model == 16 &&
            m.n_layers == 3 && m.ffn_hidden == 12 && m.vocab_size == 20);
  LLM_CHECK(m.moe_experts == 8 && m.moe_experts_per_token == 3 &&
            m.moe_hidden == 6 && m.moe_shared_hidden == 6 &&
            m.moe_first_dense == 1 && m.moe_period == 1);
  LLM_CHECK(m.moe_sigmoid_router && m.moe_groups == 4 &&
            m.moe_top_groups == 2 && m.moe_normalize_weights &&
            !m.moe_shared_gate && m.moe_routed_scale == 2.5f);
  LLM_CHECK(m.rope_theta == 10000.0f && m.mla_score_multiplier == 1.0f &&
            m.rope_attention_factor == 0.0f);
  LLM_CHECK(!v3.tie_embeddings && v3.bos_token_id == 0 && v3.eos_token_id == 1);
  LLM_CHECK(v3.architecture == "DeepseekV3ForCausalLM");

  // YaRN: factor 4, mscale 0.8, mscale_all_dim 0.6. ln 4 = 1.3862944;
  //   m(0.8) = 1 + 0.1 * 0.8 * ln 4 = 1.1109035
  //   m(0.6) = 1 + 0.1 * 0.6 * ln 4 = 1.0831777
  // множитель на повёрнутые каналы — их отношение 1.0255968, масштаб оценок
  // умножается на m(0.6) в квадрате, 1.1732738.
  Spec stretched;
  stretched.yarn = true;
  const llm::nn::ModelConfig y =
      llm::serialize::parse_hf_config(config_json(stretched), "y", 16).model;
  LLM_CHECK(y.rope_scaling == llm::ops::RopeScaling::kYarn);
  LLM_CHECK(y.rope_scaling_factor == 4.0f && y.rope_original_max_position == 8);
  LLM_CHECK(std::fabs(y.rope_attention_factor - 1.0255968) < 1e-6);
  LLM_CHECK(std::fabs(y.mla_score_multiplier - 1.1732738) < 1e-6);
  LLM_CHECK(y.rope_beta_fast == 32.0f && y.rope_beta_slow == 1.0f);

  Spec direct;
  direct.v3 = false;
  direct.q_rank = 0;
  direct.scale = 1.0;
  direct.first_dense = 0;
  const llm::nn::ModelConfig v2 =
      llm::serialize::parse_hf_config(config_json(direct), "v2", 16).model;
  LLM_CHECK(v2.mla_q_rank == 0 && !v2.moe_sigmoid_router &&
            v2.moe_groups == 0 && !v2.moe_normalize_weights &&
            v2.moe_routed_scale == 1.0f && v2.moe_first_dense == 0 &&
            !v2.moe_shared_gate);
}

namespace {

std::string replaced(const std::string& text, const std::string& from,
                     const std::string& to) {
  const std::size_t at = text.find(from);
  LLM_CHECK_MSG(at != std::string::npos, "в образце нет: " << from);
  std::string out = text;
  out.replace(at, from.size(), to);
  return out;
}

}  // namespace

LLM_TEST(DeepSeekImport, OmittedFieldsTakeTheirClassDefaults) {
  // Значения по умолчанию их классов (configuration_deepseek_v3.py): группы
  // 8 из 8 и 4 лучших, нормировка весов включена, сжатие запроса 1536,
  // множитель 2.5. Поля опущены целиком, а не заданы.
  const std::string text =
      "{\"model_type\": \"deepseek_v3\", \"vocab_size\": 64, "
      "\"hidden_size\": 32, \"intermediate_size\": 48, "
      "\"num_hidden_layers\": 4, \"num_attention_heads\": 2, "
      "\"n_routed_experts\": 16, \"moe_intermediate_size\": 8, "
      "\"kv_lora_rank\": 8, \"qk_nope_head_dim\": 4, "
      "\"qk_rope_head_dim\": 4, \"v_head_dim\": 4, "
      "\"first_k_dense_replace\": 1}";
  const llm::nn::ModelConfig m =
      llm::serialize::parse_hf_config(text, "умолчания", 16).model;
  LLM_CHECK(m.moe_normalize_weights);
  LLM_CHECK(m.moe_groups == 8 && m.moe_top_groups == 4);
  LLM_CHECK(m.mla_q_rank == 1536);
  LLM_CHECK(m.moe_routed_scale == 2.5f);
  LLM_CHECK(m.moe_experts_per_token == 8 && m.moe_shared_hidden == 8);
  // Явный null у q_lora_rank — «без сжатия», а не умолчание.
  const llm::nn::ModelConfig direct =
      llm::serialize::parse_hf_config(
          replaced(text, "\"kv_lora_rank\"",
                   "\"q_lora_rank\": null, \"kv_lora_rank\""),
          "без сжатия", 16)
          .model;
  LLM_CHECK(direct.mla_q_rank == 0);
}

LLM_TEST(DeepSeekImport, RatioOfMscalesNeedsBothOfThem) {
  // Отношение mscale / mscale_all_dim применяется, только когда заданы оба
  // (modeling_rope_utils.py:437-447). Один mscale — множитель по умолчанию
  // из factor, то есть нуль в нашем поле.
  Spec stretched;
  stretched.yarn = true;
  const std::string both = config_json(stretched);
  const llm::nn::ModelConfig only_mscale =
      llm::serialize::parse_hf_config(
          replaced(both, "\"mscale_all_dim\": 0.59999999999999998",
                   "\"mscale_all_dim\": 0"),
          "один", 16)
          .model;
  LLM_CHECK(only_mscale.rope_attention_factor == 0.0f);
  LLM_CHECK(only_mscale.mla_score_multiplier == 1.0f);
}

LLM_TEST(DeepSeekImport, ConfigRefusesWhatItCannotRepresent) {
  const std::string v3 = config_json(Spec());
  Spec v2_spec;
  v2_spec.v3 = false;
  const std::string v2 = config_json(v2_spec);
  Spec dsa_spec;
  dsa_spec.dsa_topk = 3;
  const std::string dsa = config_json(dsa_spec);
  Spec limited_spec = v2_spec;
  limited_spec.limited = true;
  limited_spec.groups = 4;
  limited_spec.top_groups = 2;
  const std::string limited = config_json(limited_spec);
  const struct {
    const char* what;
    std::string text;
  } cases[] = {
      {"rope_interleave=false",
       replaced(v3, "\"rope_interleave\": true", "\"rope_interleave\": false")},
      {"topk_method другой у V3", replaced(v3, "\"topk_method\": \"noaux_tc\"",
                                           "\"topk_method\": \"greedy\"")},
      {"group_limited_greedy без групп",
       replaced(v2, "\"topk_method\": \"greedy\"",
                "\"topk_method\": \"group_limited_greedy\"")},
      {"неизвестный способ V2", replaced(v2, "\"topk_method\": \"greedy\"",
                                         "\"topk_method\": \"noaux_tc\"")},
      {"групп больше, чем выбирается",
       replaced(limited, "\"topk_group\": 2", "\"topk_group\": 5")},
      {"выбираемых групп нуль",
       replaced(limited, "\"topk_group\": 2", "\"topk_group\": 0")},
      {"одна группа и две выбираемые",
       replaced(replaced(limited, "\"n_group\": 4", "\"n_group\": 1"),
                "\"topk_group\": 2", "\"topk_group\": 2")},
      {"scoring_func другой у V3", replaced(v3, "\"scoring_func\": \"sigmoid\"",
                                            "\"scoring_func\": \"softmax\"")},
      {"FP8",
       replaced(v3, "\"vocab_size\"",
                "\"quantization_config\": {\"quant_method\": \"fp8\"},\n  "
                "\"vocab_size\"")},
      {"V3 с полями V3.2 без rope_interleave",
       replaced(v3, "\"deepseek_v3\"", "\"deepseek_v32\"")},
      {"V3.2 со сжатием запроса null",
       replaced(dsa, "\"q_lora_rank\": 6", "\"q_lora_rank\": null")},
      {"V3.2 с index_topk=0",
       replaced(dsa, "\"index_topk\": 3", "\"index_topk\": 0")},
      {"V3.2 с головой индексатора уже части с позицией",
       replaced(dsa, "\"index_head_dim\": 8", "\"index_head_dim\": 2")},
      {"V3.2 с rope_interleave", replaced(dsa, "\"index_topk\": 3",
                                          "\"rope_interleave\": true,\n  "
                                          "\"index_topk\": 3")},
      {"V3.2 с чужим типом слоя",
       replaced(dsa, "\"vocab_size\"",
                "\"layer_types\": [\"indexed_attention\", \"full_attention\", "
                "\"indexed_attention\"],\n  \"vocab_size\"")},
      {"V3.2 со списком mlp_layer_types не по схеме",
       replaced(dsa, "\"vocab_size\"",
                "\"mlp_layer_types\": [\"sparse\", \"dense\", \"sparse\"],\n  "
                "\"vocab_size\"")},
      {"меньше голов ключей", replaced(v3, "\"num_key_value_heads\": 2",
                                       "\"num_key_value_heads\": 1")},
      {"другой eps", replaced(v3, "1e-06", "1e-05")},
      {"свободные члены внимания",
       replaced(v3, "\"attention_bias\": false", "\"attention_bias\": true")},
      {"неизвестное поле",
       replaced(v3, "\"vocab_size\"", "\"mystery\": 1,\n  \"vocab_size\"")},
      {"moe_layer_freq=2",
       replaced(v3, "\"moe_layer_freq\": 1", "\"moe_layer_freq\": 2")},
      {"нет разреженных слоёв", replaced(v3, "\"first_k_dense_replace\": 1",
                                         "\"first_k_dense_replace\": 3")},
      {"линейное растяжение",
       replaced(v3, "\"rope_theta\"",
                "\"rope_scaling\": {\"type\": \"linear\", \"factor\": 2.0},\n  "
                "\"rope_theta\"")},
      {"числа растяжения без приёма",
       replaced(v3, "\"rope_theta\"",
                "\"rope_scaling\": {\"factor\": 2.0},\n  \"rope_theta\"")},
      {"group_limited без num_experts_per_tok",
       replaced(v2, "\"num_experts_per_tok\": 3,\n", "")},
  };
  for (std::size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    bool refused = false;
    try {
      llm::serialize::parse_hf_config(cases[i].text, "проба", 16);
    } catch (const std::exception&) {
      refused = true;
    }
    LLM_CHECK_MSG(refused, "не отказано: " << cases[i].what);
  }
  // Сторожа: те же файлы без правок читаются.
  llm::serialize::parse_hf_config(v3, "v3", 16);
  llm::serialize::parse_hf_config(v2, "v2", 16);
  llm::serialize::parse_hf_config(limited, "limited", 16);
  llm::serialize::parse_hf_config(dsa, "dsa", 16);
}

LLM_TEST(DeepSeekImport, ExtraLayerOfTheFileIsReportedNotSilentlyTaken) {
  // У настоящих файлов V3 слой MTP лежит после основных (номер 61) и этим
  // импортом не читается. Он обязан попасть в отчёт, а не пропасть молча.
  const Spec s;
  Weights w = make_weights(s, 5);
  std::vector<NamedTensor> tensors = to_tensors(w);
  NamedTensor extra;
  extra.name = "model.layers.3.eh_proj.weight";
  extra.value = llm::Tensor::zeros(llm::Shape({2, 2}));
  tensors.push_back(extra);
  const std::string path = "/tmp/llm_deepseek_extra.safetensors";
  llm::serialize::write_safetensors(path, tensors);
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "x", 16);
  llm::nn::Model model(read.model, 1);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &model);
  LLM_CHECK(report.unused.size() == 1 &&
            report.unused[0] == "model.layers.3.eh_proj.weight");
  std::remove(path.c_str());
}

LLM_TEST(DeepSeekImport, ImportRefusesModelOfAnotherShape) {
  const Spec s;
  const Weights w = make_weights(s, 5);
  const std::string path = "/tmp/llm_deepseek_shape.safetensors";
  llm::serialize::write_safetensors(path, to_tensors(w));
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "x", 16);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  // Каждая развилка, от которой зависит чтение, сверяется отдельно.
  const int kCases = 5;
  for (int c = 0; c < kCases; ++c) {
    llm::nn::ModelConfig other = read.model;
    if (c == 0) {
      other.moe_routed_scale = 1.0f;
    } else if (c == 1) {
      other.mla_score_multiplier = 1.1f;
    } else if (c == 2) {
      other.moe_normalize_weights = false;
    } else if (c == 3) {
      other.moe_groups = 2;
      other.moe_top_groups = 1;
    } else {
      other.moe_first_dense = 2;
    }
    llm::nn::Model wrong(other, 1);
    LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(file, read, &wrong));
  }
  llm::nn::Model right(read.model, 1);
  llm::serialize::import_hf_weights(file, read, &right);
  std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// FP8 с блочными масштабами.

namespace {

// Независимое от core/fp8.h разбор E4M3 (знак, 4 бита порядка со смещением 7,
// 3 бита мантиссы, субнормальные при нулевом порядке; код 0x7F/0xFF — NaN).
double decode_e4m3(int code) {
  const int sign = (code >> 7) & 1;
  const int exponent = (code >> 3) & 15;
  const int mantissa = code & 7;
  double value;
  if (exponent == 0) {
    value = std::ldexp(static_cast<double>(mantissa), -9);  // m/8 * 2^-6
  } else {
    value = std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
  }
  return sign != 0 ? -value : value;
}

int encode_e4m3(double value) {
  int best = 0;
  double best_distance = 1e300;
  for (int code = 0; code < 256; ++code) {
    if ((code & 0x7F) == 0x7F) {
      continue;  // NaN
    }
    const double distance = std::fabs(decode_e4m3(code) - value);
    if (distance < best_distance) {
      best_distance = distance;
      best = code;
    }
  }
  return best;
}

struct RawEntry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<unsigned char> bytes;
};

void write_raw(const std::string& path, const std::vector<RawEntry>& entries) {
  std::string header = "{";
  uint64_t offset = 0;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    header += std::string(i ? "," : "") + "\"" + entries[i].name +
              "\":{\"dtype\":\"" + entries[i].dtype + "\",\"shape\":[";
    for (std::size_t a = 0; a < entries[i].shape.size(); ++a) {
      header += std::string(a ? "," : "") + std::to_string(entries[i].shape[a]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + entries[i].bytes.size()) + "]}";
    offset += entries[i].bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) {
    header.push_back(' ');
  }
  std::ofstream out(path.c_str(), std::ios::binary);
  uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) {
    out.put(static_cast<char>((length >> (8 * i)) & 0xFF));
  }
  out << header;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    out.write(reinterpret_cast<const char*>(entries[i].bytes.data()),
              static_cast<std::streamsize>(entries[i].bytes.size()));
  }
}

RawEntry f32_entry(const std::string& name, const Raw& raw) {
  RawEntry e;
  e.name = name;
  e.dtype = "F32";
  e.shape = raw.shape;
  for (std::size_t i = 0; i < raw.values.size(); ++i) {
    const float value = static_cast<float>(raw.values[i]);
    unsigned char bytes[4];
    std::memcpy(bytes, &value, 4);
    e.bytes.insert(e.bytes.end(), bytes, bytes + 4);
  }
  return e;
}

bool is_linear_of_layer(const std::string& name) {
  const std::string tail = "_proj.weight";
  return name.find("model.layers.") == 0 && name.size() > tail.size() &&
         name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
}

// Квантует матрицы слоёв блоками и возвращает те же веса, какими их увидит
// эталон: значение кода, умноженное на масштаб блока.
Weights quantize_weights(const Spec& s, const Weights& source,
                         std::vector<RawEntry>* entries) {
  Weights seen = source;
  (void)s;
  for (std::map<std::string, Raw>::const_iterator it = source.all().begin();
       it != source.all().end(); ++it) {
    if (!is_linear_of_layer(it->first)) {
      entries->push_back(f32_entry(it->first, it->second));
      continue;
    }
    const int64_t rows = it->second.shape[0];
    const int64_t columns = it->second.shape[1];
    const int64_t grid_rows = (rows + s.block_rows - 1) / s.block_rows;
    const int64_t grid_columns = (columns + s.block_cols - 1) / s.block_cols;
    Raw scales;
    scales.shape = {grid_rows, grid_columns};
    RawEntry codes;
    codes.name = it->first;
    codes.dtype = "F8_E4M3";
    codes.shape = it->second.shape;
    codes.bytes.assign(static_cast<std::size_t>(rows * columns), 0);
    Raw dequantized = it->second;
    for (int64_t gr = 0; gr < grid_rows; ++gr) {
      for (int64_t gc = 0; gc < grid_columns; ++gc) {
        double amax = 0.0;
        for (int64_t r = gr * s.block_rows;
             r < std::min(rows, (gr + 1) * s.block_rows); ++r) {
          for (int64_t c = gc * s.block_cols;
               c < std::min(columns, (gc + 1) * s.block_cols); ++c) {
            amax = std::max(
                amax, std::fabs(it->second.values[static_cast<std::size_t>(
                          r * columns + c)]));
          }
        }
        // Масштаб — float, как в файле: эталон обязан видеть то же число.
        const float scale = static_cast<float>(amax / 448.0 + 1e-30);
        scales.values.push_back(scale);
        for (int64_t r = gr * s.block_rows;
             r < std::min(rows, (gr + 1) * s.block_rows); ++r) {
          for (int64_t c = gc * s.block_cols;
               c < std::min(columns, (gc + 1) * s.block_cols); ++c) {
            const std::size_t at = static_cast<std::size_t>(r * columns + c);
            const int code = encode_e4m3(it->second.values[at] / scale);
            codes.bytes[at] = static_cast<unsigned char>(code);
            dequantized.values[at] =
                decode_e4m3(code) * static_cast<double>(scale);
          }
        }
      }
    }
    entries->push_back(codes);
    entries->push_back(f32_entry(it->first + "_scale_inv", scales));
    // Подменяем в копии: Weights не даёт записи, поэтому через get/all нельзя —
    // воспользуемся отдельной картой.
    seen.replace(it->first, dequantized);
  }
  return seen;
}

}  // namespace

LLM_TEST(DeepSeekImport, ReadsFp8ValuesAsTheFormatDefines) {
  // Значения выписаны вручную по определению E4M3: знак, 4 бита порядка со
  // смещением 7, 3 бита мантиссы.
  //   0x38 = 0 0111 000 -> 1.0        0x40 = 0 1000 000 -> 2.0
  //   0x3C = 0 0111 100 -> 1.5        0x30 = 0 0110 000 -> 0.5
  //   0x7E = 0 1111 110 -> 1.75 * 2^8 = 448 (наибольшее конечное)
  //   0x01 = 0 0000 001 -> 2^-9       0x08 = 0 0001 000 -> 2^-6
  //   0xB8 = -1.0                     0x80 = -0
  //   0x7F — NaN (бесконечности у формата нет)
  RawEntry e;
  e.name = "x";
  e.dtype = "F8_E4M3";
  e.shape = {2, 6};
  e.bytes = {0x38, 0x40, 0x3C, 0x30, 0x7E, 0x01,
             0x08, 0xB8, 0x80, 0x00, 0x7F, 0xFE};
  const std::string path = "/tmp/llm_fp8_values.safetensors";
  write_raw(path, {e});
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  LLM_CHECK(file.dtype("x") == llm::serialize::SafeDtype::kF8E4M3);
  const llm::Tensor v = file.read("x");
  const double expect[] = {1.0,      2.0,  1.5,  0.5, 448.0,       0.001953125,
                           0.015625, -1.0, -0.0, 0.0, 0.0 /*NaN*/, -448.0};
  for (int i = 0; i < 12; ++i) {
    if (i == 10) {
      LLM_CHECK(std::isnan(v.data()[i]));
    } else {
      LLM_CHECK_MSG(v.data()[i] == expect[i],
                    "значение " << i << ": " << v.data()[i]);
    }
  }
  // Минус ноль остаётся минус нулём.
  LLM_CHECK(std::signbit(v.data()[8]));
  // Чтение строкой даёт те же значения.
  const llm::Tensor row = file.read_rows("x", 1, 1);
  LLM_CHECK(row.data()[1] == -1.0f && row.data()[5] == -448.0f);
  std::remove(path.c_str());
}

LLM_TEST(DeepSeekImport, Fp8WeightsWithBlockScalesMatchDequantizedReference) {
  // Блок несквадратный (4 строки, 8 столбцов) и не делит матрицы: у q_a_proj
  // 6 строк, у down_proj эксперта 6 столбцов, то есть крайние блоки неполные, и
  // перепутанные оси блока дали бы другие числа.
  const uint32_t seeds[] = {21, 22};
  for (int variant = 0; variant < 2; ++variant) {
    Spec s;
    s.block_rows = 4;
    s.block_cols = 8;
    if (variant == 1) {
      s.v3 = false;
      s.q_rank = 0;
      s.scale = 1.0;
      s.shared = 2;
      s.first_dense = 0;
    }
    const Weights w = make_weights(s, seeds[variant]);
    std::vector<RawEntry> entries;
    const Weights seen = quantize_weights(s, w, &entries);
    const std::string path = "/tmp/llm_deepseek_fp8.safetensors";
    write_raw(path, entries);

    const HfConfig read =
        llm::serialize::parse_hf_config(config_json(s), "fp8", 16);
    LLM_CHECK(read.fp8_block_rows == 4 && read.fp8_block_cols == 8);
    llm::nn::Model model(read.model, 1);
    const llm::serialize::SafeTensors file =
        llm::serialize::SafeTensors::load(path);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(file, read, &model);
    LLM_CHECK_MSG(report.unused.empty(),
                  "не прочитано " << report.unused.size()
                                  << ", первый: " << report.unused[0]);

    const llm::Tensor ours =
        model.forward(kIds, 1, static_cast<int64_t>(kIds.size()))
            .value()
            .contiguous();
    const std::vector<Vec> dequantized =
        reference_logits(s, seen, kIds, nullptr);
    const std::vector<Vec> original = reference_logits(s, w, kIds, nullptr);
    double largest = 0.0;
    double error = 0.0;
    double quantization = 0.0;
    for (std::size_t t = 0; t < dequantized.size(); ++t) {
      for (std::size_t v = 0; v < dequantized[t].size(); ++v) {
        largest = std::max(largest, std::fabs(dequantized[t][v]));
      }
    }
    for (std::size_t t = 0; t < dequantized.size(); ++t) {
      for (std::size_t v = 0; v < dequantized[t].size(); ++v) {
        error = std::max(error,
                         std::fabs(ours.data()[t * dequantized[t].size() + v] -
                                   dequantized[t][v]) /
                             largest);
        quantization =
            std::max(quantization,
                     std::fabs(original[t][v] - dequantized[t][v]) / largest);
      }
    }
    std::fprintf(stderr,
                 "  FP8, вариант %d: ошибка против развёрнутого эталона %.2e, "
                 "сдвиг от квантования %.2e\n",
                 variant, error, quantization);
    LLM_CHECK_MSG(error < kTolerance, "ошибка " << error);
    // Сторож: квантование заметно меняет логиты, то есть сверка выше не
    // совпала бы случайно с чтением не квантованных весов.
    LLM_CHECK_MSG(quantization > 50 * kTolerance,
                  "квантование почти ничего не изменило: " << quantization);
    std::remove(path.c_str());
  }
}

LLM_TEST(DeepSeekImport, Fp8ConfigIsReadAndWhatIsUnknownIsRefused) {
  Spec s;
  s.block_rows = 128;
  s.block_cols = 128;
  const std::string base = config_json(s);
  const HfConfig read = llm::serialize::parse_hf_config(base, "fp8", 16);
  LLM_CHECK(read.fp8_block_rows == 128 && read.fp8_block_cols == 128);
  // Сторож: без поля файл читается как не квантованный.
  const HfConfig plain =
      llm::serialize::parse_hf_config(config_json(Spec()), "p", 16);
  LLM_CHECK(plain.fp8_block_rows == 0 && plain.fp8_block_cols == 0);

  const struct {
    const char* what;
    std::string text;
  } cases[] = {
      {"fmt=e5m2", replaced(base, "\"e4m3\"", "\"e5m2\"")},
      {"другой метод", replaced(base, "\"fp8\"", "\"gptq\"")},
      {"статические активации", replaced(base, "\"dynamic\"", "\"static\"")},
      {"масштаб на строку", replaced(base, "[128, 128]", "[128]")},
      {"нулевой блок", replaced(base, "[128, 128]", "[0, 128]")},
      {"неизвестное поле", replaced(base, "\"fmt\"", "\"extra\": 1, \"fmt\"")},
      {"без блока", replaced(base, ", \"weight_block_size\": [128, 128]", "")},
  };
  for (std::size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    bool refused = false;
    try {
      llm::serialize::parse_hf_config(cases[i].text, "fp8", 16);
    } catch (const std::exception&) {
      refused = true;
    }
    LLM_CHECK_MSG(refused, "не отказано: " << cases[i].what);
  }
}

LLM_TEST(DeepSeekImport, Fp8ImportRefusesMissingOrMisshapenScales) {
  Spec s;
  s.block_rows = 4;
  s.block_cols = 8;
  const Weights w = make_weights(s, 5);
  std::vector<RawEntry> entries;
  quantize_weights(s, w, &entries);
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "fp8", 16);
  const std::string path = "/tmp/llm_deepseek_fp8_bad.safetensors";

  const auto imports = [&](const std::vector<RawEntry>& tensors,
                           const HfConfig& config) {
    write_raw(path, tensors);
    llm::nn::Model model(config.model, 1);
    const llm::serialize::SafeTensors file =
        llm::serialize::SafeTensors::load(path);
    llm::serialize::import_hf_weights(file, config, &model);
  };

  // Без правок читается.
  imports(entries, read);

  // Масштабы одной матрицы пропали.
  std::vector<RawEntry> missing;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].name != "model.layers.0.self_attn.o_proj.weight_scale_inv") {
      missing.push_back(entries[i]);
    }
  }
  LLM_CHECK(missing.size() + 1 == entries.size());
  LLM_EXPECT_THROWS(imports(missing, read));

  // Масштабов на один столбец блоков меньше.
  std::vector<RawEntry> narrow = entries;
  for (std::size_t i = 0; i < narrow.size(); ++i) {
    if (narrow[i].name == "model.layers.0.self_attn.o_proj.weight_scale_inv") {
      narrow[i].shape[1] -= 1;
      narrow[i].bytes.resize(narrow[i].bytes.size() -
                             static_cast<std::size_t>(narrow[i].shape[0]) * 4);
    }
  }
  LLM_EXPECT_THROWS(imports(narrow, read));

  // Файл в FP8, а в описании блока нет.
  HfConfig unaware = read;
  unaware.fp8_block_rows = 0;
  unaware.fp8_block_cols = 0;
  LLM_EXPECT_THROWS(imports(entries, unaware));
  std::remove(path.c_str());
}

LLM_TEST(DeepSeekImport, Fp8GoesIntoInt8OnlyModelThroughScales) {
  // У модели без float-весов квантованные слоты читаются порциями строк, а
  // порции масштабов не знают: FP8 обязан идти целым тензором. Если бы он шёл
  // порциями, в int8 попали бы коды без масштабов — логиты разошлись бы
  // многократно, а ни падения, ни предупреждения не было бы.
  Spec s;
  s.block_rows = 4;
  s.block_cols = 8;
  const Weights w = make_weights(s, 31);
  std::vector<RawEntry> entries;
  quantize_weights(s, w, &entries);
  const std::string path = "/tmp/llm_deepseek_fp8_int8.safetensors";
  write_raw(path, entries);
  const HfConfig read =
      llm::serialize::parse_hf_config(config_json(s), "fp8", 16);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model floating(read.model, 1);
  llm::serialize::import_hf_weights(file, read, &floating);
  llm::nn::Model narrow(read.model, 1, llm::nn::WeightStorage::kInt8Only);
  llm::serialize::import_hf_weights(file, read, &narrow);
  const int64_t n = static_cast<int64_t>(kIds.size());
  const llm::Tensor a = floating.forward(kIds, 1, n).value().contiguous();
  llm::autograd::NoGradGuard no_grad;
  const llm::Tensor b = narrow.forward(kIds, 1, n).value().contiguous();
  double largest = 0.0;
  double worst = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    largest = std::max(largest, static_cast<double>(std::fabs(a.data()[i])));
  }
  for (int64_t i = 0; i < a.numel(); ++i) {
    worst = std::max(worst, std::fabs(a.data()[i] - b.data()[i]) / largest);
  }
  std::fprintf(stderr, "  int8-only против float, оба из FP8: %.3e\n", worst);
  LLM_CHECK_MSG(worst < 6e-2, "разошлись на " << worst);
  std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Модули MTP из файла.

namespace {

struct MtpRun {
  double worst_hidden = 0.0;
  double worst_logits = 0.0;
  double spread = 0.0;
  std::vector<std::string> unused;
};

// Читает файл с модулями, считает модули нашей моделью и эталоном и возвращает
// наибольшие относительные расхождения по скрытым состояниям и логитам.
MtpRun run_mtp(const Spec& s, int64_t depth, uint32_t seed) {
  const Weights w = make_weights(s, seed);
  const std::string path = "/tmp/llm_deepseek_mtp.safetensors";
  llm::serialize::write_safetensors(path, to_tensors(w));
  HfConfig read = llm::serialize::parse_hf_config(config_json(s), "mtp", 16);
  llm::serialize::request_mtp(&read, depth, 0.3f);
  llm::nn::Model model(read.model, 1);
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(file, read, &model);

  MtpRun run;
  run.unused = report.unused;
  const int64_t T = static_cast<int64_t>(kIds.size());
  std::vector<Vec> previous;
  reference_logits(s, w, kIds, nullptr, &previous);
  llm::autograd::Var ours = model.hidden_states(kIds, 1, T);
  for (int64_t k = 1; k <= depth; ++k) {
    const int64_t length = T - k;
    const llm::autograd::Var cut = llm::autograd::slice(ours, 1, 0, length);
    const std::vector<int32_t> shifted(kIds.begin() + k,
                                       kIds.begin() + k + length);
    ours = model.mtp_hidden(k, cut, shifted, 1, length);
    const llm::Tensor logits = model.output_logits(ours).value().contiguous();
    const llm::Tensor states = ours.value().contiguous();

    std::vector<Vec> theirs_logits;
    previous = reference_mtp(s, w, kIds, k, previous, &theirs_logits);

    double largest_state = 0.0;
    double largest_logit = 0.0;
    double low = 1e300;
    double high = -1e300;
    for (int64_t t = 0; t < length; ++t) {
      for (std::size_t i = 0; i < previous[static_cast<std::size_t>(t)].size();
           ++i) {
        largest_state = std::max(
            largest_state, std::fabs(previous[static_cast<std::size_t>(t)][i]));
      }
      for (std::size_t v = 0;
           v < theirs_logits[static_cast<std::size_t>(t)].size(); ++v) {
        const double value = theirs_logits[static_cast<std::size_t>(t)][v];
        largest_logit = std::max(largest_logit, std::fabs(value));
        low = std::min(low, value);
        high = std::max(high, value);
      }
    }
    for (int64_t t = 0; t < length; ++t) {
      for (int64_t i = 0; i < s.d; ++i) {
        run.worst_hidden = std::max(
            run.worst_hidden, std::fabs(states.data()[t * s.d + i] -
                                        previous[static_cast<std::size_t>(t)]
                                                [static_cast<std::size_t>(i)]) /
                                  largest_state);
      }
      for (int64_t v = 0; v < s.vocab; ++v) {
        run.worst_logits =
            std::max(run.worst_logits,
                     std::fabs(logits.data()[t * s.vocab + v] -
                               theirs_logits[static_cast<std::size_t>(t)]
                                            [static_cast<std::size_t>(v)]) /
                         largest_logit);
      }
    }
    run.spread = std::max(run.spread, high - low);
  }
  std::remove(path.c_str());
  return run;
}

}  // namespace

LLM_TEST(DeepSeekImport, MtpModulesFromFileMatchReference) {
  Spec s;
  s.mtp_file = 2;
  s.mtp_weights = 2;
  for (int64_t depth = 1; depth <= 2; ++depth) {
    const MtpRun run = run_mtp(s, depth, 41);
    std::fprintf(
        stderr,
        "  MTP, глубина %lld: состояния %.2e, логиты %.2e, размах %.2f\n",
        static_cast<long long>(depth), run.worst_hidden, run.worst_logits,
        run.spread);
    // Не запрошенные модули лежат в файле и остаются непрочитанными — и только
    // они; запрошенные читаются целиком, вместе с копиями таблицы и головы.
    for (std::size_t i = 0; i < run.unused.size(); ++i) {
      LLM_CHECK_MSG(depth < 2 && run.unused[i].find("model.layers.4.") == 0,
                    "не прочитано лишнее: " << run.unused[i]);
    }
    LLM_CHECK_MSG((depth == 2) == run.unused.empty(),
                  "ожидали непрочитанный второй модуль только при глубине 1");
    LLM_CHECK_MSG(run.spread > 0.5, "логиты модуля почти одинаковы");
    LLM_CHECK_MSG(run.worst_hidden < kTolerance, run.worst_hidden);
    LLM_CHECK_MSG(run.worst_logits < kTolerance, run.worst_logits);
  }
  // Вариант без сжатия запроса и V2-подобное разреженное: тот же код блока.
  Spec direct = s;
  direct.q_rank = 0;
  direct.yarn = true;
  // Блок модуля несёт индексатор DSA так же, как основные слои.
  Spec indexed = s;
  indexed.dsa_topk = 3;
  const MtpRun sparse_block = run_mtp(indexed, 2, 44);
  std::fprintf(stderr, "  MTP с индексатором DSA: %.2e / %.2e\n",
               sparse_block.worst_hidden, sparse_block.worst_logits);
  LLM_CHECK(sparse_block.worst_hidden < kTolerance &&
            sparse_block.worst_logits < kTolerance);
  const MtpRun other = run_mtp(direct, 2, 42);
  // Связанные эмбеддинги: копия головы у модуля равна таблице.
  Spec tied = s;
  tied.tied = true;
  const MtpRun shared = run_mtp(tied, 1, 43);
  LLM_CHECK_MSG(
      shared.worst_logits < kTolerance && shared.worst_hidden < kTolerance,
      "связанные эмбеддинги: " << shared.worst_logits);
  std::fprintf(stderr, "  MTP без сжатия запроса, YaRN: %.2e / %.2e\n",
               other.worst_hidden, other.worst_logits);
  LLM_CHECK(other.worst_hidden < kTolerance && other.worst_logits < kTolerance);
}

LLM_TEST(DeepSeekImport, MtpRequestAndFileMismatchesAreRefused) {
  Spec s;
  s.mtp_file = 1;
  s.mtp_weights = 1;
  const std::string text = config_json(s);
  HfConfig read = llm::serialize::parse_hf_config(text, "mtp", 16);
  LLM_CHECK(read.mtp_modules_in_file == 1 && read.model.mtp_depth == 0);

  HfConfig too_deep = read;
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&too_deep, 2, 0.3f));
  HfConfig none = read;
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&none, 0, 0.3f));
  HfConfig no_weight = read;
  LLM_EXPECT_THROWS(llm::serialize::request_mtp(&no_weight, 1, 0.0f));
  HfConfig on = read;
  llm::serialize::request_mtp(&on, 1, 0.3f);
  LLM_CHECK(on.model.mtp_depth == 1 && on.model.mtp_loss_coef == 0.3f);

  // Два имени одного поля разошлись.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      replaced(text, "\"num_nextn_predict_layers\": 1",
               "\"num_nextn_predict_layers\": 1, \"num_mtp_layers\": 2"),
      "x", 16));
  // Умолчание класса V3 — один модуль; у V2 модулей нет.
  const HfConfig omitted = llm::serialize::parse_hf_config(
      replaced(text, "  \"num_nextn_predict_layers\": 1,\n", ""), "x", 16);
  LLM_CHECK(omitted.mtp_modules_in_file == 1);
  Spec v2;
  v2.v3 = false;
  LLM_CHECK(llm::serialize::parse_hf_config(config_json(v2), "v2", 16)
                .mtp_modules_in_file == 0);

  const Weights w = make_weights(s, 5);
  const std::string path = "/tmp/llm_deepseek_mtp_bad.safetensors";
  llm::serialize::write_safetensors(path, to_tensors(w));
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);

  // Модель с модулем, описание без него — расхождение развилок.
  llm::nn::Model with_module(on.model, 1);
  LLM_EXPECT_THROWS(
      llm::serialize::import_hf_weights(file, read, &with_module));
  llm::nn::Model matching(on.model, 1);
  llm::serialize::import_hf_weights(file, on, &matching);

  // В файле модулей нет, а модуль запрошен.
  Spec bare = s;
  bare.mtp_weights = 0;
  const Weights without = make_weights(bare, 5);
  llm::serialize::write_safetensors(path, to_tensors(without));
  const llm::serialize::SafeTensors lean =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model orphan(on.model, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(lean, on, &orphan));

  // Своя голова модуля расходится с основной — отказ, а не молчаливая подмена.
  Spec other_head = s;
  other_head.mtp_head_differs = true;
  llm::serialize::write_safetensors(path,
                                    to_tensors(make_weights(other_head, 5)));
  const llm::serialize::SafeTensors odd =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model headed(on.model, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(odd, on, &headed));

  // То же с таблицей эмбеддингов модуля.
  std::vector<NamedTensor> tensors = to_tensors(w);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i].name == "model.layers.3.embed_tokens.weight") {
      tensors[i].value.data()[1] += 0.25f;
    }
  }
  llm::serialize::write_safetensors(path, tensors);
  const llm::serialize::SafeTensors table =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model tabled(on.model, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(table, on, &tabled));

  // Склейка не той формы: (d, d) вместо (d, 2d).
  std::vector<NamedTensor> narrow = to_tensors(w);
  for (std::size_t i = 0; i < narrow.size(); ++i) {
    if (narrow[i].name == "model.layers.3.eh_proj.weight") {
      narrow[i].value = llm::Tensor::zeros(llm::Shape({s.d, s.d}));
    }
  }
  llm::serialize::write_safetensors(path, narrow);
  const llm::serialize::SafeTensors thin =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model slim(on.model, 1);
  LLM_EXPECT_THROWS(llm::serialize::import_hf_weights(thin, on, &slim));
  std::remove(path.c_str());
}
