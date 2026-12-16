// Gemma 4 (текстовая часть, плотные варианты): глобальные слои с другой
// головой, ключ = значение, «пропорциональный» поворот, вход по слою внутри
// слоя, множитель выхода слоя, общий KV и вдвое более широкий FFN.
//
// Описание и имена тензоров выписаны здесь по configuration_gemma4.py и
// modeling_gemma4.py, а не берутся из кода импорта. Эталон — вся модель в
// double, написанная прямо по forward их классов, над тензорами в ИХ раскладке
// (матрицы «выход, вход», пары поворота — i и i + D/2).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "autograd/node.h"
#include "autograd/ops.h"
#include "core/int8.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "serialize/checkpoint.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::ModelConfig;
using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

// Малая модель: шесть слоёв, полное внимание у каждого третьего (2 и 5), окно
// в три позиции. Два последних слоя берут чужой KV: слой 4 (окно) — у слоя 3,
// слой 5 (полный) — у слоя 2. У них же FFN вдвое шире. Глобальная голова 16
// против 8, у глобальных слоёв ключ = значение, и поворачиваются лишь две пары
// из восьми (доля 0.25).
const int kLayers = 6;
const int kD = 16;
const int kHeads = 4;
const int kHeadDim = 8;
const int kGlobalHead = 16;
const int kSlidingKv = 2;  // голов ключей у слоёв с окном; у глобальных одна
const int kVocab = 16;
const int kPerLayer = 4;
const int kWindow = 3;
const int kShared = 2;
const int kWidth = 12;
const int kExperts = 4;  // разреженный вариант
const int kTopK = 2;
const int kMoeWidth = 6;
const int kAngles = 2;  // int(0.25 * 16 // 2)

bool is_full(int layer) { return (layer + 1) % 3 == 0; }
int width_of(int layer) {
  return layer >= kLayers - kShared ? 2 * kWidth : kWidth;
}

std::string join_fields(const std::map<std::string, std::string>& fields) {
  std::string out = "{";
  bool first = true;
  for (const auto& entry : fields) {
    out += (first ? "" : ",") + std::string("\"") + entry.first +
           "\":" + entry.second;
    first = false;
  }
  return out + "}";
}

std::map<std::string, std::string> text_fields() {
  return {{"model_type", "\"gemma4_text\""},
          {"vocab_size", std::to_string(kVocab)},
          {"hidden_size", std::to_string(kD)},
          {"intermediate_size", std::to_string(kWidth)},
          {"num_hidden_layers", std::to_string(kLayers)},
          {"num_attention_heads", std::to_string(kHeads)},
          {"num_key_value_heads", std::to_string(kSlidingKv)},
          {"head_dim", std::to_string(kHeadDim)},
          {"global_head_dim", std::to_string(kGlobalHead)},
          {"num_global_key_value_heads", "1"},
          {"attention_k_eq_v", "true"},
          {"hidden_activation", "\"gelu_pytorch_tanh\""},
          {"rms_norm_eps", "1e-06"},
          {"sliding_window", std::to_string(kWindow)},
          {"layer_types",
           "[\"sliding_attention\",\"sliding_attention\",\"full_attention\","
           "\"sliding_attention\",\"sliding_attention\",\"full_attention\"]"},
          {"final_logit_softcapping", "30.0"},
          {"vocab_size_per_layer_input", std::to_string(kVocab)},
          {"hidden_size_per_layer_input", std::to_string(kPerLayer)},
          {"num_kv_shared_layers", std::to_string(kShared)},
          {"use_double_wide_mlp", "true"},
          {"rope_parameters",
           "{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":"
           "10000.0},\"full_attention\":{\"rope_type\":\"proportional\","
           "\"partial_rotary_factor\":0.25,\"rope_theta\":1000000.0}}"},
          {"tie_word_embeddings", "true"}};
}

std::string text_config(
    const std::map<std::string, std::string>& overrides = {}) {
  std::map<std::string, std::string> fields = text_fields();
  for (const auto& entry : overrides) fields[entry.first] = entry.second;
  return join_fields(fields);
}

// Файл Gemma4ForConditionalGeneration: текст под text_config, рядом башни.
std::string wrapper_config(
    const std::map<std::string, std::string>& overrides = {}) {
  return "{\"architectures\":[\"Gemma4ForConditionalGeneration\"],"
         "\"model_type\":\"gemma4\",\"text_config\":" +
         text_config(overrides) +
         ",\"vision_config\":{\"model_type\":\"gemma4_vision\"},"
         "\"audio_config\":{\"model_type\":\"gemma4_audio\"},"
         "\"image_token_id\":258880,\"audio_token_id\":258881}";
}

// Тензоры в раскладке их классов. ple — есть ли входы по слоям.
std::vector<NamedTensor> gemma4_file(const std::string& prefix, bool ple,
                                     bool moe = false) {
  std::uint64_t seed = 12000;
  std::vector<NamedTensor> out;
  const auto add = [&](const std::string& name, const llm::Shape& shape,
                       float low, float high) {
    NamedTensor tensor;
    tensor.name = prefix + name;
    tensor.value = random_tensor(shape, ++seed, low, high);
    out.push_back(tensor);
  };
  const auto weight = [&](const std::string& name, const llm::Shape& shape) {
    add(name, shape, -0.45f, 0.45f);
  };
  const auto norm = [&](const std::string& name, int64_t n) {
    add(name, llm::Shape({n}), 0.6f, 1.4f);  // вес — множитель
  };
  const int L = kLayers;
  weight("model.embed_tokens.weight", llm::Shape({kVocab, kD}));
  if (ple) {
    weight("model.embed_tokens_per_layer.weight",
           llm::Shape({kVocab, L * kPerLayer}));
    weight("model.per_layer_model_projection.weight",
           llm::Shape({L * kPerLayer, kD}));
    norm("model.per_layer_projection_norm.weight", kPerLayer);
  }
  norm("model.norm.weight", kD);
  for (int layer = 0; layer < L; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    const int head = is_full(layer) ? kGlobalHead : kHeadDim;
    const bool shared = layer >= L - kShared;
    weight(p + "self_attn.q_proj.weight", llm::Shape({kHeads * head, kD}));
    weight(p + "self_attn.o_proj.weight", llm::Shape({kD, kHeads * head}));
    norm(p + "self_attn.q_norm.weight", head);
    // У слоёв с общим KV ключей, значений и нормировки ключа в классе нет
    // вовсе; у глобальных слоёв нет и v_proj (ключ = значение).
    if (!shared) {
      const int kv = is_full(layer) ? 1 : kSlidingKv;
      weight(p + "self_attn.k_proj.weight", llm::Shape({kv * head, kD}));
      norm(p + "self_attn.k_norm.weight", head);
      if (!is_full(layer)) {
        weight(p + "self_attn.v_proj.weight", llm::Shape({kv * head, kD}));
      }
    }
    weight(p + "mlp.gate_proj.weight", llm::Shape({width_of(layer), kD}));
    weight(p + "mlp.up_proj.weight", llm::Shape({width_of(layer), kD}));
    weight(p + "mlp.down_proj.weight", llm::Shape({kD, width_of(layer)}));
    norm(p + "input_layernorm.weight", kD);
    norm(p + "post_attention_layernorm.weight", kD);
    norm(p + "pre_feedforward_layernorm.weight", kD);
    norm(p + "post_feedforward_layernorm.weight", kD);
    add(p + "layer_scalar", llm::Shape({1}), 0.5f, 1.5f);
    if (moe) {
      // Роутер покрупнее, чтобы выбор экспертов не был почти случайным.
      add(p + "router.proj.weight", llm::Shape({kExperts, kD}), -3.0f, 3.0f);
      add(p + "router.scale", llm::Shape({kD}), 0.6f, 1.4f);
      add(p + "router.per_expert_scale", llm::Shape({kExperts}), 0.5f, 1.5f);
      weight(p + "experts.gate_up_proj",
             llm::Shape({kExperts, 2 * kMoeWidth, kD}));
      weight(p + "experts.down_proj", llm::Shape({kExperts, kD, kMoeWidth}));
      norm(p + "post_feedforward_layernorm_1.weight", kD);
      norm(p + "pre_feedforward_layernorm_2.weight", kD);
      norm(p + "post_feedforward_layernorm_2.weight", kD);
    }
    if (ple) {
      weight(p + "per_layer_input_gate.weight", llm::Shape({kPerLayer, kD}));
      weight(p + "per_layer_projection.weight", llm::Shape({kD, kPerLayer}));
      norm(p + "post_per_layer_input_norm.weight", kD);
    }
  }
  return out;
}

Tensor file_tensor(const std::vector<NamedTensor>& file,
                   const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i) {
    if (file[i].name == name) return file[i].value;
  }
  LLM_CHECK_MSG(false, "в файле нет " << name);
  return file[0].value;
}

bool file_has(const std::vector<NamedTensor>& file, const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i) {
    if (file[i].name == name) return true;
  }
  return false;
}

typedef std::vector<double> Row;

double gelu_tanh(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

// y = W x для матрицы (выход, вход) из файла.
Row apply(const Tensor& w, const Row& x) {
  Row out(static_cast<std::size_t>(w.dim(0)), 0.0);
  for (int64_t i = 0; i < w.dim(0); ++i)
    for (int64_t j = 0; j < w.dim(1); ++j) out[i] += w(i, j) * x[j];
  return out;
}

// Gemma4RMSNorm: x * (mean(x^2) + eps)^-0.5, затем вес (если он есть).
Row rms(const Row& x, const Tensor* w) {
  double mean = 0.0;
  for (double v : x) mean += v * v;
  mean /= static_cast<double>(x.size());
  const double scale = std::pow(mean + 1e-6, -0.5);
  Row out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] =
        x[i] * scale * (w != nullptr ? (*w)(static_cast<int64_t>(i)) : 1.0);
  return out;
}

Row add(const Row& a, const Row& b) {
  Row out(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
  return out;
}

// Каждое из устройств можно выключить в эталоне: так проверяется, что тест его
// видит (страж от пустоты).
struct ReferenceOptions {
  bool share_kv = true;  // слои за границей берут чужой KV
  bool raw_key_as_value = true;  // значение — выход k_proj ДО нормировки
  bool proportional = true;  // повёрнуты лишь первые kAngles пар
  bool scalar = true;  // множитель выхода слоя
  bool ple = true;  // вход по слою (если он есть в файле)
  bool expert_scale = true;  // масштаб эксперта на выбранные веса
  bool router_scale = true;  // вектор на нормированном входе роутера
  bool router_sees_residual =
      true;  // роутер читает остаток, а не вход экспертов
  // Режим «all»: полные слои видят весь вход, слои с окном — позиции на
  // расстоянии не больше radius в обе стороны. radius < 0 — причинное внимание.
  int radius = -1;
};

// Логиты всей модели в double. Не использует ничего из кода модели.
std::vector<Row> reference_model(const std::vector<NamedTensor>& file,
                                 const std::vector<int32_t>& ids,
                                 const ReferenceOptions& options) {
  const int64_t seq = static_cast<int64_t>(ids.size());
  const Tensor embed = file_tensor(file, "model.embed_tokens.weight");
  const bool ple =
      options.ple && file_has(file, "model.embed_tokens_per_layer.weight");
  const auto name = [](int layer, const char* tail) {
    return "model.layers." + std::to_string(layer) + "." + tail;
  };

  // Эмбеддинги: умножение на корень из ширины.
  std::vector<Row> hidden(seq, Row(kD));
  for (int64_t t = 0; t < seq; ++t)
    for (int k = 0; k < kD; ++k)
      hidden[t][k] = embed(ids[t], k) * std::sqrt(static_cast<double>(kD));

  // Входы по слоям: (проекция эмбеддинга * d^-0.5, по слоям, с нормировкой +
  // строка таблицы * sqrt(ширины)) * 2^-0.5.
  std::vector<std::vector<Row>> per_layer(seq, std::vector<Row>(kLayers));
  if (ple) {
    const Tensor table =
        file_tensor(file, "model.embed_tokens_per_layer.weight");
    const Tensor projection_norm =
        file_tensor(file, "model.per_layer_projection_norm.weight");
    for (int64_t t = 0; t < seq; ++t) {
      Row projected =
          apply(file_tensor(file, "model.per_layer_model_projection.weight"),
                hidden[t]);
      for (double& v : projected) v *= std::pow(static_cast<double>(kD), -0.5);
      for (int layer = 0; layer < kLayers; ++layer) {
        Row piece(projected.begin() + layer * kPerLayer,
                  projected.begin() + (layer + 1) * kPerLayer);
        piece = rms(piece, &projection_norm);
        Row mixed(kPerLayer);
        for (int k = 0; k < kPerLayer; ++k) {
          const double token = table(ids[t], layer * kPerLayer + k) *
                               std::sqrt(static_cast<double>(kPerLayer));
          mixed[k] = (piece[k] + token) * std::pow(2.0, -0.5);
        }
        per_layer[t][layer] = mixed;
      }
    }
  }

  const int first_shared = kLayers - kShared;
  std::vector<Row> stored_k[kLayers];
  std::vector<Row> stored_v[kLayers];

  for (int layer = 0; layer < kLayers; ++layer) {
    const bool full = is_full(layer);
    const int head = full ? kGlobalHead : kHeadDim;
    const int kv_heads = full ? 1 : kSlidingKv;
    const bool shared = options.share_kv && layer >= first_shared;
    const double theta = full ? 1000000.0 : 10000.0;

    const Tensor input_norm =
        file_tensor(file, name(layer, "input_layernorm.weight"));
    const Tensor q_norm =
        file_tensor(file, name(layer, "self_attn.q_norm.weight"));
    // Пары поворота — (i, i + head / 2); у «пропорционального» поворота
    // частоты после первых kAngles нулевые, то есть эти пары не вращаются.
    const auto rotate = [&](Row* vector, int64_t position) {
      const int half = head / 2;
      for (int i = 0; i < half; ++i) {
        const bool rotated = !full || !options.proportional || i < kAngles;
        const double frequency =
            rotated ? std::pow(theta, -2.0 * i / head) : 0.0;
        const double angle = position * frequency;
        const double a = (*vector)[i];
        const double b = (*vector)[i + half];
        (*vector)[i] = a * std::cos(angle) - b * std::sin(angle);
        (*vector)[i + half] = b * std::cos(angle) + a * std::sin(angle);
      }
    };

    std::vector<Row> normed(seq);
    for (int64_t t = 0; t < seq; ++t) {
      normed[t] = rms(hidden[t], &input_norm);
    }
    std::vector<Row>* keys = &stored_k[layer];
    std::vector<Row>* values = &stored_v[layer];
    if (!shared) {
      const Tensor k_norm =
          file_tensor(file, name(layer, "self_attn.k_norm.weight"));
      keys->assign(seq, Row());
      values->assign(seq, Row());
      for (int64_t t = 0; t < seq; ++t) {
        const Row raw =
            apply(file_tensor(file, name(layer, "self_attn.k_proj.weight")),
                  normed[t]);
        Row value_source = raw;
        if (!full) {
          value_source =
              apply(file_tensor(file, name(layer, "self_attn.v_proj.weight")),
                    normed[t]);
        }
        // Нормировки — по головам: строка из kv голов режется на куски.
        for (int h = 0; h < kv_heads; ++h) {
          const Row piece(raw.begin() + h * head, raw.begin() + (h + 1) * head);
          const Row value_piece(value_source.begin() + h * head,
                                value_source.begin() + (h + 1) * head);
          Row k = rms(piece, &k_norm);
          rotate(&k, t);
          keys->at(t).insert(keys->at(t).end(), k.begin(), k.end());
          const Row v =
              rms(!full || options.raw_key_as_value ? value_piece
                                                    : rms(piece, &k_norm),
                  nullptr);  // v_norm без веса
          values->at(t).insert(values->at(t).end(), v.begin(), v.end());
        }
      }
    } else {
      // Слой берёт KV последнего слоя того же вида до границы.
      int source = first_shared - 1;
      while (is_full(source) != full) --source;
      keys = &stored_k[source];
      values = &stored_v[source];
    }

    std::vector<Row> attended(seq);
    for (int64_t t = 0; t < seq; ++t) {
      Row context(kHeads * head, 0.0);
      const Row all_queries = apply(
          file_tensor(file, name(layer, "self_attn.q_proj.weight")), normed[t]);
      for (int h = 0; h < kHeads; ++h) {
        Row query = rms(Row(all_queries.begin() + h * head,
                            all_queries.begin() + (h + 1) * head),
                        &q_norm);
        rotate(&query, t);
        const int kv = h / (kHeads / kv_heads);  // голова ключей группы
        std::vector<double> score;
        std::vector<int64_t> where;
        for (int64_t s = 0; s < seq; ++s) {
          if (options.radius < 0) {
            if (s > t) break;
            if (!full && s <= t - kWindow) continue;
          } else if (!full && std::llabs(s - t) > options.radius) {
            continue;
          }
          double dot = 0.0;
          for (int i = 0; i < head; ++i)
            dot += query[i] * (*keys)[s][kv * head + i];
          score.push_back(dot);  // масштаб — единица
          where.push_back(s);
        }
        double top = score[0];
        for (double v : score) top = std::max(top, v);
        double sum = 0.0;
        for (double& v : score) sum += (v = std::exp(v - top));
        for (std::size_t n = 0; n < where.size(); ++n)
          for (int i = 0; i < head; ++i)
            context[h * head + i] +=
                score[n] / sum * (*values)[where[n]][kv * head + i];
      }
      attended[t] = apply(
          file_tensor(file, name(layer, "self_attn.o_proj.weight")), context);
    }

    for (int64_t t = 0; t < seq; ++t) {
      const Tensor post_attention =
          file_tensor(file, name(layer, "post_attention_layernorm.weight"));
      Row mid = add(hidden[t], rms(attended[t], &post_attention));
      const Tensor pre_ff =
          file_tensor(file, name(layer, "pre_feedforward_layernorm.weight"));
      const Row ff_in = rms(mid, &pre_ff);
      const Row gate =
          apply(file_tensor(file, name(layer, "mlp.gate_proj.weight")), ff_in);
      const Row up =
          apply(file_tensor(file, name(layer, "mlp.up_proj.weight")), ff_in);
      Row inner(gate.size());
      for (std::size_t i = 0; i < gate.size(); ++i)
        inner[i] = gelu_tanh(gate[i]) * up[i];
      const Tensor post_ff =
          file_tensor(file, name(layer, "post_feedforward_layernorm.weight"));
      Row ff =
          apply(file_tensor(file, name(layer, "mlp.down_proj.weight")), inner);
      if (file_has(file, name(layer, "router.proj.weight"))) {
        // Gemma4TextDecoderLayer с enable_moe_block: плотная ветка и ветка
        // экспертов от одного остатка, у каждой свои нормировки.
        const Tensor post_1 = file_tensor(
            file, name(layer, "post_feedforward_layernorm_1.weight"));
        ff = rms(ff, &post_1);
        const Tensor pre_2 = file_tensor(
            file, name(layer, "pre_feedforward_layernorm_2.weight"));
        const Row expert_in = rms(mid, &pre_2);
        // Роутер: нормировка без веса, вектор scale, d^-0.5.
        Row routed =
            rms(options.router_sees_residual ? mid : expert_in, nullptr);
        const Tensor scale = file_tensor(file, name(layer, "router.scale"));
        for (int k = 0; k < kD; ++k)
          routed[k] *= (options.router_scale ? scale(k) : 1.0) *
                       std::pow(static_cast<double>(kD), -0.5);
        Row logits =
            apply(file_tensor(file, name(layer, "router.proj.weight")), routed);
        double top = logits[0];
        for (double v : logits) top = std::max(top, v);
        double total = 0.0;
        Row probability(kExperts);
        for (int e = 0; e < kExperts; ++e)
          total += (probability[e] = std::exp(logits[e] - top));
        for (double& v : probability) v /= total;
        std::vector<int> order(kExperts);
        for (int e = 0; e < kExperts; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          return probability[a] > probability[b];
        });
        double chosen_sum = 0.0;
        for (int k = 0; k < kTopK; ++k) chosen_sum += probability[order[k]];
        const Tensor per_expert =
            file_tensor(file, name(layer, "router.per_expert_scale"));
        const Tensor fused =
            file_tensor(file, name(layer, "experts.gate_up_proj"));
        const Tensor down = file_tensor(file, name(layer, "experts.down_proj"));
        Row mixed(kD, 0.0);
        for (int k = 0; k < kTopK; ++k) {
          const int e = order[k];
          const double weight = probability[e] / chosen_sum *
                                (options.expert_scale ? per_expert(e) : 1.0);
          Row hidden_e(kMoeWidth);
          for (int i = 0; i < kMoeWidth; ++i) {
            double g = 0.0, u = 0.0;
            for (int j = 0; j < kD; ++j) {
              g += fused(e, i, j) * expert_in[j];
              u += fused(e, kMoeWidth + i, j) * expert_in[j];
            }
            hidden_e[i] = gelu_tanh(g) * u;
          }
          for (int j = 0; j < kD; ++j) {
            double v = 0.0;
            for (int i = 0; i < kMoeWidth; ++i)
              v += down(e, j, i) * hidden_e[i];
            mixed[j] += weight * v;
          }
        }
        const Tensor post_2 = file_tensor(
            file, name(layer, "post_feedforward_layernorm_2.weight"));
        ff = add(ff, rms(mixed, &post_2));
      }
      Row out = add(mid, rms(ff, &post_ff));
      if (ple) {
        Row gated = apply(
            file_tensor(file, name(layer, "per_layer_input_gate.weight")), out);
        for (int k = 0; k < kPerLayer; ++k)
          gated[k] = gelu_tanh(gated[k]) * per_layer[t][layer][k];
        const Tensor post_pl =
            file_tensor(file, name(layer, "post_per_layer_input_norm.weight"));
        out =
            add(out,
                rms(apply(file_tensor(
                              file, name(layer, "per_layer_projection.weight")),
                          gated),
                    &post_pl));
      }
      if (options.scalar) {
        const double scalar = file_tensor(file, name(layer, "layer_scalar"))(0);
        for (double& v : out) v *= scalar;
      }
      hidden[t] = out;
    }
  }

  std::vector<Row> logits(seq, Row(kVocab));
  const Tensor final_norm = file_tensor(file, "model.norm.weight");
  for (int64_t t = 0; t < seq; ++t) {
    const Row h = rms(hidden[t], &final_norm);
    for (int v = 0; v < kVocab; ++v) {
      double sum = 0.0;
      for (int k = 0; k < kD; ++k) sum += h[k] * embed(v, k);
      logits[t][v] = 30.0 * std::tanh(sum / 30.0);
    }
  }
  return logits;
}

double largest_gap(const std::vector<Row>& a, const std::vector<Row>& b) {
  double largest = 0.0;
  for (std::size_t t = 0; t < a.size(); ++t)
    for (std::size_t v = 0; v < a[t].size(); ++v)
      largest = std::max(largest, std::fabs(a[t][v] - b[t][v]));
  return largest;
}

// Файл с текстом под model.language_model. и чужими башнями рядом.
std::vector<NamedTensor> wrapped(const std::vector<NamedTensor>& plain) {
  std::vector<NamedTensor> file;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    NamedTensor item = plain[i];
    item.name = "model.language_model." + item.name.substr(6);
    file.push_back(item);
  }
  for (const char* extra :
       {"model.vision_tower.encoder.weight", "model.audio_tower.layer.weight",
        "model.embed_vision.embedding_projection.weight"}) {
    NamedTensor item;
    item.name = extra;
    item.value = Tensor::zeros(llm::Shape({2, 2}));
    file.push_back(item);
  }
  return file;
}

}  // namespace

// ---------------------------------------------------------------------------

LLM_TEST(Gemma4, ConfigIsReadWithClassDefaultsAndRefusals) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;
  LLM_CHECK(config.ple_residual);
  LLM_CHECK(config.layer_scalar);
  LLM_CHECK(config.attention_k_eq_v);
  LLM_CHECK(config.value_norm && config.sandwich_norm && config.qk_norm);
  LLM_CHECK_EQ(config.global_head_dim, static_cast<int64_t>(kGlobalHead));
  LLM_CHECK_EQ(config.global_kv_heads, static_cast<int64_t>(1));
  LLM_CHECK_EQ(config.kv_shared_layers, static_cast<int64_t>(kShared));
  LLM_CHECK_EQ(config.sliding_window_period, static_cast<int64_t>(3));
  LLM_CHECK_EQ(config.per_layer_dim, static_cast<int64_t>(kPerLayer));
  LLM_CHECK_EQ(config.per_layer_vocab, static_cast<int64_t>(kVocab));
  LLM_CHECK(config.rope_global_fraction == 0.25f);
  LLM_CHECK(config.rope_theta == 1000000.0f);
  LLM_CHECK(config.rope_local_theta == 10000.0f);
  LLM_CHECK(config.query_pre_attn_scalar == 1.0f);
  LLM_CHECK(config.final_logit_softcap == 30.0f);
  // Ширина FFN вдвое больше только у слоёв с общим KV.
  LLM_CHECK_EQ(config.ffn_hidden_layers.size(),
               static_cast<std::size_t>(kLayers));
  for (int layer = 0; layer < kLayers; ++layer) {
    LLM_CHECK_EQ(config.ffn_hidden_layers[layer],
                 static_cast<int64_t>(width_of(layer)));
  }
  // Многомодальный файл читается по text_config.
  const HfConfig wrapper =
      llm::serialize::parse_hf_config(wrapper_config(), "g4", 64);
  LLM_CHECK(wrapper.model == config);
  LLM_CHECK(wrapper.vision_wrapper);

  // Умолчания класса: без rope_parameters — окно 1e4, полные «пропорциональные»
  // с долей 0.25 и основанием 1e6; без layer_types период шесть; без
  // use_double_wide_mlp ширина одна; без final_logit_softcapping предела нет;
  // num_global_key_value_heads без attention_k_eq_v не читается.
  const ModelConfig defaults =
      llm::serialize::parse_hf_config(
          text_config({{"rope_parameters", "null"},
                       {"layer_types", "null"},
                       {"num_hidden_layers", "6"},
                       {"use_double_wide_mlp", "false"},
                       {"final_logit_softcapping", "null"},
                       {"attention_k_eq_v", "false"}}),
          "g4", 64)
          .model;
  LLM_CHECK_EQ(defaults.sliding_window_period, static_cast<int64_t>(6));
  LLM_CHECK(defaults.rope_global_fraction == 0.25f);
  LLM_CHECK(defaults.rope_theta == 1000000.0f);
  LLM_CHECK(defaults.rope_local_theta == 10000.0f);
  LLM_CHECK(defaults.ffn_hidden_layers.empty());
  LLM_CHECK(defaults.final_logit_softcap == 0.0f);
  LLM_CHECK(!defaults.attention_k_eq_v);
  LLM_CHECK_EQ(defaults.global_kv_heads, static_cast<int64_t>(0));

  // Явное enable_moe_block=false — обычный плотный файл, а не отказ.
  LLM_CHECK(llm::serialize::parse_hf_config(
                text_config({{"enable_moe_block", "false"}}), "g4", 64)
                .model == config);
  // Связь эмбеддингов: по умолчанию связаны; внешнее поле многомодального
  // файла действует, пока текст своего не задал.
  LLM_CHECK(llm::serialize::parse_hf_config(
                text_config({{"tie_word_embeddings", "null"}}), "g4", 64)
                .model.tie_embeddings);
  LLM_CHECK(!llm::serialize::parse_hf_config(
                 text_config({{"tie_word_embeddings", "false"}}), "g4", 64)
                 .model.tie_embeddings);
  {
    std::string text = wrapper_config({{"tie_word_embeddings", "null"}});
    text.insert(text.size() - 1, ",\"tie_word_embeddings\":false");
    LLM_CHECK(
        !llm::serialize::parse_hf_config(text, "g4", 64).model.tie_embeddings);
  }
  // Полные слои с rope_type=default — обычный поворот без доли.
  const ModelConfig plain_rope =
      llm::serialize::parse_hf_config(
          text_config({{"rope_parameters",
                        "{\"full_attention\":{\"rope_type\":\"default\"}}"}}),
          "g4", 64)
          .model;
  LLM_CHECK(plain_rope.rope_global_fraction == 0.0f);

  // Нулевой hidden_size_per_layer_input отключает вход по слою целиком.
  const ModelConfig no_ple =
      llm::serialize::parse_hf_config(
          text_config({{"hidden_size_per_layer_input", "0"}}), "g4", 64)
          .model;
  LLM_CHECK(!no_ple.ple_residual);
  LLM_CHECK(no_ple.layer_scalar);
  LLM_CHECK_EQ(no_ple.per_layer_dim, static_cast<int64_t>(0));
  LLM_CHECK_EQ(no_ple.per_layer_vocab, static_cast<int64_t>(0));

  // Отказы: всё, что мы не читаем, называется, а не пропускается.
  const auto refuses = [](const std::map<std::string, std::string>& change) {
    LLM_EXPECT_THROWS(
        llm::serialize::parse_hf_config(text_config(change), "g4", 64));
  };
  refuses({{"enable_moe_block", "true"}});
  refuses({{"use_bidirectional_attention", "\"both\""}});
  refuses({{"pad_token_id", "3"}});
  refuses({{"attention_bias", "true"}});
  refuses({{"attention_dropout", "0.1"}});
  refuses({{"hidden_activation", "\"relu\""}});
  refuses({{"top_k_experts", "2"}});
  refuses({{"mystery_field", "1"}});
  refuses({{"model_type", "\"gemma3n_text\""}});
  refuses({{"num_kv_shared_layers", "6"}});
  refuses({{"sliding_window", "0"}});
  // layer_types: не по схеме «полный — последний в группе», последний не
  // полный, неверная длина.
  refuses(
      {{"layer_types",
        "[\"full_attention\",\"sliding_attention\",\"full_attention\","
        "\"sliding_attention\",\"sliding_attention\",\"full_attention\"]"}});
  refuses(
      {{"layer_types",
        "[\"sliding_attention\",\"sliding_attention\",\"full_attention\","
        "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"]"}});
  refuses({{"layer_types", "[\"full_attention\"]"}});
  // Семь слоёв, последний с окном: схеме период 3 такой список подходит, а
  // класс принудительно сделал бы последний слой полным.
  refuses({{"num_hidden_layers", "7"},
           {"layer_types",
            "[\"sliding_attention\",\"sliding_attention\",\"full_attention\","
            "\"sliding_attention\",\"sliding_attention\",\"full_attention\","
            "\"sliding_attention\"]"},
           {"num_kv_shared_layers", "0"},
           {"use_double_wide_mlp", "false"}});
  // Без layer_types число слоёв должно делиться на шесть: принудительно
  // полный последний слой в нашу схему иначе не укладывается.
  refuses({{"layer_types", "null"}, {"num_hidden_layers", "7"}});
  // Растяжение позиций и лишние поля поворота.
  refuses({{"rope_parameters",
            "{\"full_attention\":{\"rope_type\":\"linear\",\"factor\":2.0}}"}});
  refuses({{"rope_parameters",
            "{\"sliding_attention\":{\"partial_rotary_factor\":0.5}}"}});
  refuses({{"rope_parameters", "{\"cross_attention\":{}}"}});
  // Лишнее рядом с text_config.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma4\",\"text_config\":" + text_config() +
          ",\"mystery\":1}",
      "g4", 64));
  LLM_EXPECT_THROWS(
      llm::serialize::parse_hf_config("{\"model_type\":\"gemma4\"}", "g4", 64));
}

LLM_TEST(Gemma4, FileGivesTheSameLogitsAsTheIndependentReference) {
  const HfConfig config =
      llm::serialize::parse_hf_config(wrapper_config(), "g4", 64);
  const std::vector<NamedTensor> plain = gemma4_file("", true);
  const std::vector<NamedTensor> file = wrapped(plain);
  const std::string path = "/tmp/llm_gemma4.safetensors";
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);

  llm::nn::Model model(config.model, 5);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  // В файле лежит ровно то, что есть в модели: слои с общим KV ключей и
  // значений не несут, и читать нечего лишнего.
  for (std::size_t i = 0; i < report.unused.size(); ++i) {
    LLM_CHECK_MSG(report.unused[i].find("vision") != std::string::npos ||
                      report.unused[i].find("audio") != std::string::npos,
                  "не прочитано лишнее: " << report.unused[i]);
  }

  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const Var logits = model.forward(ids, 1, 10);
  const std::vector<Row> expected =
      reference_model(plain, ids, ReferenceOptions());
  double worst = 0.0;
  double signal = 0.0;
  for (int t = 0; t < 10; ++t) {
    for (int v = 0; v < kVocab; ++v) {
      worst =
          std::max(worst, std::fabs(logits.value()(0, t, v) - expected[t][v]));
      signal = std::max(signal, std::fabs(expected[t][v]));
    }
  }
  std::printf("  Gemma 4 против эталона: расхождение %.3g при размахе %.3g\n",
              worst, signal);
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_MSG(worst < 2e-5, "расхождение с эталоном " << worst);

  // Стражи от пустоты: каждое устройство, выключенное в эталоне, заметно
  // меняет его ответ, а значит, сравнение выше его различает.
  const auto gap = [&](const ReferenceOptions& options) {
    return largest_gap(reference_model(plain, ids, options), expected);
  };
  ReferenceOptions normed_value;
  normed_value.raw_key_as_value = false;
  ReferenceOptions full_rotation;
  full_rotation.proportional = false;
  ReferenceOptions no_scalar;
  no_scalar.scalar = false;
  ReferenceOptions no_ple;
  no_ple.ple = false;
  const struct {
    const char* what;
    ReferenceOptions options;
  } variants[4] = {{"значение до нормировки ключа", normed_value},
                   {"частичный поворот", full_rotation},
                   {"множитель слоя", no_scalar},
                   {"вход по слою", no_ple}};
  for (int i = 0; i < 4; ++i) {
    const double distance = gap(variants[i].options);
    std::printf("  чувствительность, %s: %.3g\n", variants[i].what, distance);
    LLM_CHECK_MSG(distance > 20.0 * worst && distance > 1e-3,
                  variants[i].what << " не видно в эталоне: " << distance);
  }

  std::remove(path.c_str());
}

LLM_TEST(Gemma4, FileWithoutPerLayerInputsMatchesReference) {
  // Старший вариант: hidden_size_per_layer_input = 0, входов по слоям нет, но
  // множитель слоя и остальное остаются. Файл без «простого» префикса.
  const HfConfig config = llm::serialize::parse_hf_config(
      text_config({{"hidden_size_per_layer_input", "0"}}), "g4", 64);
  const std::vector<NamedTensor> plain = gemma4_file("", false);
  const std::string path = "/tmp/llm_gemma4_ple.safetensors";
  llm::serialize::write_safetensors(path, plain);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  LLM_CHECK_EQ(report.unused.size(), static_cast<std::size_t>(0));
  LLM_CHECK_EQ(model.parameter_count(), config.model.parameter_count());

  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const Var logits = model.forward(ids, 1, 10);
  const std::vector<Row> expected =
      reference_model(plain, ids, ReferenceOptions());
  double worst = 0.0;
  for (int t = 0; t < 10; ++t)
    for (int v = 0; v < kVocab; ++v)
      worst =
          std::max(worst, std::fabs(logits.value()(0, t, v) - expected[t][v]));
  std::printf("  Gemma 4 без входов по слоям: расхождение %.3g\n", worst);
  LLM_CHECK_MSG(worst < 2e-5, "расхождение с эталоном " << worst);
  std::remove(path.c_str());
}

LLM_TEST(Gemma4, SharedLayersReadTheirSourceNotTheirOwnKeys) {
  // Слой с общим KV берёт ключи и значения источника. Если подменить в файле
  // ключи слоя-источника, ответ меняется; если у слоя-приёмника в файле лежат
  // свои (лишние) k_proj, они не читаются и ответ прежний.
  const HfConfig config =
      llm::serialize::parse_hf_config(wrapper_config(), "g4", 64);
  const std::vector<NamedTensor> plain = gemma4_file("", true);
  std::vector<NamedTensor> with_extra = plain;
  NamedTensor extra;
  extra.name = "model.layers.4.self_attn.k_proj.weight";
  extra.value =
      random_tensor(llm::Shape({kSlidingKv * kHeadDim, kD}), 777, -1.0f, 1.0f);
  with_extra.push_back(extra);
  extra.name = "model.layers.4.self_attn.v_proj.weight";
  with_extra.push_back(extra);
  extra.name = "model.layers.4.self_attn.k_norm.weight";
  extra.value = random_tensor(llm::Shape({kHeadDim}), 778, 0.5f, 1.5f);
  with_extra.push_back(extra);
  const std::string path = "/tmp/llm_gemma4_extra.safetensors";
  llm::serialize::write_safetensors(path, wrapped(with_extra));
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  int unused_keys = 0;
  for (std::size_t i = 0; i < report.unused.size(); ++i) {
    if (report.unused[i].find("layers.4.self_attn.") != std::string::npos)
      ++unused_keys;
  }
  LLM_CHECK_EQ(unused_keys, 3);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const std::vector<Row> expected =
      reference_model(plain, ids, ReferenceOptions());
  const Var logits = model.forward(ids, 1, 10);
  double worst = 0.0;
  for (int t = 0; t < 10; ++t)
    for (int v = 0; v < kVocab; ++v)
      worst =
          std::max(worst, std::fabs(logits.value()(0, t, v) - expected[t][v]));
  LLM_CHECK_MSG(worst < 2e-5,
                "лишние ключи слоя-приёмника попали в модель: " << worst);

  // Эталон без общего KV считал бы у слоёв-приёмников свои ключи — их в файле
  // нет; сравниваем с файлом, где они есть: тогда эталон без общего KV
  // обязан отличаться от эталона с общим.
  std::vector<NamedTensor> own = with_extra;
  NamedTensor full_keys;
  full_keys.name = "model.layers.5.self_attn.k_proj.weight";
  full_keys.value =
      random_tensor(llm::Shape({kGlobalHead, kD}), 779, -0.45f, 0.45f);
  own.push_back(full_keys);
  full_keys.name = "model.layers.5.self_attn.k_norm.weight";
  full_keys.value = random_tensor(llm::Shape({kGlobalHead}), 780, 0.6f, 1.4f);
  own.push_back(full_keys);
  ReferenceOptions no_sharing;
  no_sharing.share_kv = false;
  const double distance =
      largest_gap(reference_model(own, ids, no_sharing), expected);
  std::printf("  чувствительность, общий KV: %.3g\n", distance);
  LLM_CHECK_MSG(distance > 1e-3, "общий KV не виден в эталоне: " << distance);
  std::remove(path.c_str());
}

LLM_TEST(Gemma4, CacheMatchesFullRecomputeBitExactly) {
  const HfConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64);
  llm::nn::Model model(config.model, 77);
  // Веса покрупнее начальных: иначе логиты почти нулевые, и сравнение слабое.
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  std::uint64_t seed = 400;
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_scale =
        params[i].name.find("norm") != std::string::npos ||
        params[i].name.find("layer_scalar") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_scale ? 0.6f : -0.4f, is_scale ? 1.4f : 0.4f);
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
  llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(config.model, 1);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  int64_t compared = 0;
  double signal = 0.0;
  for (int64_t t = 0; t < static_cast<int64_t>(ids.size()); ++t) {
    const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(t)]);
    const Var cached = model.forward_last(one, 1, 1, t, &cache);
    const std::vector<int32_t> prefix(ids.begin(),
                                      ids.begin() + static_cast<long>(t) + 1);
    const Var full = model.forward_last(prefix, 1, t + 1, 0, nullptr);
    for (int64_t token = 0; token < config.model.vocab_size; ++token) {
      LLM_CHECK_MSG(cached.value()(0, token) == full.value()(0, token),
                    "кэш разошёлся с пересчётом на шаге " << t);
      signal = std::max(signal,
                        static_cast<double>(std::fabs(full.value()(0, token))));
      ++compared;
    }
  }
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_EQ(compared,
               static_cast<int64_t>(ids.size()) * config.model.vocab_size);
}

// per_layer_config (HeterogeneousConfigMixin): список заменяет global_head_dim
// и num_global_key_value_heads; читаются только head_dim и num_key_value_heads,
// одинаковые у слоёв одного вида.
LLM_TEST(Gemma4, PerLayerConfigReplacesTheGlobalFields) {
  const ModelConfig reference =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;
  const auto parse = [](const std::string& per_layer,
                        const std::string& global = "999") {
    return llm::serialize::parse_hf_config(
               text_config({{"per_layer_config", per_layer},
                            {"global_head_dim", global}}),
               "g4", 64)
        .model;
  };
  // То же, что даёт умолчание класса: полным слоям голова 16 и один ключ.
  // Ключи с нулевым заполнением ("02"), как их пишет to_dict; global_head_dim
  // = 999 (нечётное) показывает, что при списке он не читается.
  const ModelConfig same = parse(
      "{\"02\":{\"head_dim\":16,\"num_key_value_heads\":1},"
      "\"05\":{\"head_dim\":16,\"num_key_value_heads\":1}}");
  LLM_CHECK(same == reference);
  // Пустой список: у всех слоёв значения класса, у полных тоже.
  const ModelConfig empty = parse("{}");
  LLM_CHECK_EQ(empty.global_head_dim, static_cast<int64_t>(0));
  LLM_CHECK_EQ(empty.global_kv_heads, static_cast<int64_t>(0));
  LLM_CHECK_EQ(empty.for_layer(2).attention_head_dim,
               static_cast<int64_t>(kHeadDim));
  LLM_CHECK_EQ(empty.for_layer(2).n_kv_heads, static_cast<int64_t>(kSlidingKv));
  LLM_CHECK_EQ(empty.attention_head_dim, static_cast<int64_t>(kHeadDim));
  // Переопределён лишь один из параметров: второй — общий.
  const ModelConfig heads_only =
      parse("{\"2\":{\"head_dim\":32},\"5\":{\"head_dim\":32}}");
  LLM_CHECK_EQ(heads_only.global_head_dim, static_cast<int64_t>(32));
  LLM_CHECK_EQ(heads_only.global_kv_heads, static_cast<int64_t>(0));
  LLM_CHECK_EQ(heads_only.for_layer(2).n_kv_heads,
               static_cast<int64_t>(kSlidingKv));
  // Слои с окном тоже переопределяются, если одинаково: они меняют базу.
  const ModelConfig sliding = parse(
      "{\"0\":{\"head_dim\":4,\"num_key_value_heads\":4},"
      "\"1\":{\"head_dim\":4,\"num_key_value_heads\":4},"
      "\"3\":{\"head_dim\":4,\"num_key_value_heads\":4},"
      "\"4\":{\"head_dim\":4,\"num_key_value_heads\":4}}");
  LLM_CHECK_EQ(sliding.attention_head_dim, static_cast<int64_t>(4));
  LLM_CHECK_EQ(sliding.n_kv_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(sliding.global_head_dim, static_cast<int64_t>(kHeadDim));
  LLM_CHECK_EQ(sliding.global_kv_heads, static_cast<int64_t>(kSlidingKv));
  LLM_CHECK_EQ(sliding.for_layer(0).attention_head_dim,
               static_cast<int64_t>(4));
  LLM_CHECK_EQ(sliding.for_layer(2).attention_head_dim,
               static_cast<int64_t>(kHeadDim));
  // skip: [] допустим.
  parse(
      "{\"2\":{\"head_dim\":16,\"skip\":[]},"
      "\"5\":{\"head_dim\":16}}");

  // Отказы: у слоёв одного вида разные переопределения; иные поля; номер слоя
  // вне границ и не число; не объект; непустой skip.
  const auto refuses = [&](const std::string& per_layer) {
    LLM_EXPECT_THROWS(parse(per_layer));
  };
  refuses("{\"2\":{\"head_dim\":16}}");  // слой 5 того же вида — без
  refuses("{\"0\":{\"head_dim\":4}}");  // слои с окном: один из четырёх
  refuses("{\"2\":{\"intermediate_size\":4},\"5\":{}}");
  refuses(
      "{\"2\":{\"num_key_value_heads\":1},"
      "\"5\":{\"num_key_value_heads\":2}}");  // голова та же, ключи нет
  refuses("{\"2\":{\"intermediate_size\":[]},\"5\":{}}");
  refuses("{\"6\":{\"head_dim\":4}}");
  refuses("{\"x\":{\"head_dim\":4}}");
  refuses("{\"-1\":{\"head_dim\":4}}");
  refuses("{\"\":{\"head_dim\":4}}");
  refuses("{\"2\":4}");
  refuses("[]");
  refuses("{\"2\":{\"skip\":[\"mlp\"]},\"5\":{\"skip\":[\"mlp\"]}}");
  // Нечётная голова, получившаяся из списка, отвергается проверкой модели.
  LLM_EXPECT_THROWS(parse("{\"2\":{\"head_dim\":15},\"5\":{\"head_dim\":15}}"));
}

// use_bidirectional_attention = "all" (Gemma4TextConfig.__post_init__,
// masking_utils.py): весь вход двунаправленный, окно — радиус
// sliding_window // 2 + 1 в обе стороны. Эталон тот же, что у причинного
// случая, с другой видимостью.
LLM_TEST(Gemma4, BidirectionalAllMatchesTheReferenceWithRecomputedWindow) {
  const std::vector<NamedTensor> plain = gemma4_file("", true);
  const std::string path = "/tmp/llm_gemma4_all.safetensors";
  llm::serialize::write_safetensors(path, wrapped(plain));
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const auto build = [&](const std::string& window) {
    const HfConfig config = llm::serialize::parse_hf_config(
        wrapper_config({{"use_bidirectional_attention", "\"all\""},
                        {"sliding_window", window}}),
        "g4", 64);
    auto model = std::make_unique<llm::nn::Model>(config.model, 5);
    llm::serialize::import_hf_weights(loaded, config, model.get());
    return model;
  };
  const auto gap_to = [&](const llm::nn::Model& model,
                          const std::vector<Row>& expected) {
    const Var logits = model.forward(ids, 1, 10);
    double worst = 0.0;
    for (int t = 0; t < 10; ++t)
      for (int v = 0; v < kVocab; ++v)
        worst = std::max(worst,
                         std::fabs(logits.value()(0, t, v) - expected[t][v]));
    return worst;
  };
  const auto expected = [&](int radius) {
    ReferenceOptions options;
    options.radius = radius;
    return reference_model(plain, ids, options);
  };
  // sliding_window 4 и 5 дают радиус 3, 6 и 7 — радиус 4.
  const auto four = build("4");
  const auto six = build("6");
  LLM_CHECK_EQ(four->config().sliding_window, static_cast<int64_t>(4));
  LLM_CHECK_EQ(six->config().sliding_window, static_cast<int64_t>(5));
  LLM_CHECK(four->config().bidirectional_attention);
  LLM_CHECK(!four->config().vision_blocks_windowed);
  const double d4 = gap_to(*four, expected(3));
  const double d6 = gap_to(*six, expected(4));
  std::printf("  Gemma 4 all: расхождение с эталоном %.3g (r=3), %.3g (r=4)\n",
              d4, d6);
  LLM_CHECK_MSG(d4 < 2e-5, "радиус 3: " << d4);
  LLM_CHECK_MSG(d6 < 2e-5, "радиус 4: " << d6);
  // Стражи от пустоты: соседний радиус и причинный режим эталон различает.
  LLM_CHECK(largest_gap(expected(3), expected(4)) > 1e-3);
  LLM_CHECK(largest_gap(expected(4), expected(-1)) > 1e-3);
  LLM_CHECK(gap_to(*four, expected(4)) > 1e-4);
  LLM_CHECK(gap_to(*six, expected(3)) > 1e-4);
  // Окно, больше входа, ничем не отличается от «видит всех».
  const auto wide = build("100");
  LLM_CHECK(gap_to(*wide, expected(50)) < 2e-5);
  // Генерация с кэшем в этом режиме не имеет смысла.
  llm::nn::KvCache cache(four->config(), 1);
  LLM_EXPECT_THROWS(four->forward(ids, 1, 10, 0, &cache));
  // "all" вместе с "vision" не бывает.
  llm::nn::ModelConfig both = four->config();
  both.vision_blocks_windowed = true;
  LLM_EXPECT_THROWS(both.validate());
}

// Таблица входов по слоям в режиме kInt8WithTable: float-таблицы нет, строки
// восстанавливаются из квантованного хранилища. Самый тяжёлый вес семейства
// (словарь на n_layers * per_layer_dim) уменьшается вчетверо.
LLM_TEST(Gemma4, PerLayerTableCanBeQuantizedWithTheTokenTable) {
  const HfConfig config =
      llm::serialize::parse_hf_config(wrapper_config(), "g4", 64);
  std::vector<NamedTensor> plain = gemma4_file("", true);
  // Строки таблицы разного размаха: тогда подмена масштаба строки чужим
  // заметна, а не теряется среди одинаковых строк.
  for (NamedTensor& t : plain) {
    if (t.name != "model.embed_tokens_per_layer.weight") continue;
    const int64_t width = t.value.dim(1);
    for (int64_t r = 0; r < t.value.dim(0); ++r)
      for (int64_t c = 0; c < width; ++c)
        t.value.data()[r * width + c] *= 0.1f + 0.5f * static_cast<float>(r);
  }
  const std::string path = "/tmp/llm_gemma4_q.safetensors";
  llm::serialize::write_safetensors(path, wrapped(plain));
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  const auto load = [&](llm::nn::WeightStorage storage) {
    auto model = std::make_unique<llm::nn::Model>(config.model, 5, storage);
    llm::serialize::import_hf_weights(loaded, config, model.get());
    model->finish_loading();
    return model;
  };
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const auto logits_of = [&](llm::nn::Model* model) {
    llm::autograd::NoGradGuard no_grad;
    const Var out = model->forward(ids, 1, 10);
    std::vector<float> v(static_cast<std::size_t>(out.value().numel()));
    for (int64_t i = 0; i < out.value().numel(); ++i)
      v[static_cast<std::size_t>(i)] = out.value().data()[i];
    return v;
  };
  const auto gap = [](const std::vector<float>& a,
                      const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
      worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    return worst;
  };

  auto only = load(llm::nn::WeightStorage::kInt8Only);
  auto tabled = load(llm::nn::WeightStorage::kInt8WithTable);
  LLM_CHECK(tabled->table_quantized());
  const std::vector<float> a = logits_of(only.get());
  const std::vector<float> b = logits_of(tabled.get());
  double signal = 0.0;
  for (float v : a)
    signal = std::max(signal, static_cast<double>(std::fabs(v)));
  const double quant_gap = gap(a, b);
  std::printf("  Gemma 4, таблицы в int8: расхождение %.3g при размахе %.3g\n",
              quant_gap, signal);
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_MSG(quant_gap < 0.1 * signal,
                "квантованные таблицы сдвинули логиты на " << quant_gap);

  // Слот на месте, квантованный и в нужной раскладке: строка — столбец
  // хранилища (глубина n_layers * per_layer_dim, ширина — словарь).
  int64_t found = 0;
  for (const llm::nn::NamedParameter& slot : tabled->weight_slots()) {
    if (slot.name != "per_layer_table") continue;
    ++found;
    LLM_CHECK(slot.quantized != nullptr && slot.rows);
    LLM_CHECK_EQ(slot.depth, static_cast<int64_t>(kLayers * kPerLayer));
    LLM_CHECK_EQ(slot.width, static_cast<int64_t>(kVocab));
    LLM_CHECK_EQ(slot.quantized->values.size(),
                 static_cast<std::size_t>(kVocab * kLayers * kPerLayer));
  }
  LLM_CHECK_EQ(found, static_cast<int64_t>(1));

  // Память: float-таблиц нет, а квантованные заняли по байту на значение и
  // по масштабу на блок строки.
  const llm::nn::Model::WeightBytes fb = only->weight_bytes();
  const llm::nn::Model::WeightBytes qb = tabled->weight_bytes();
  const int64_t floats = static_cast<int64_t>(kVocab) * kLayers * kPerLayer +
                         static_cast<int64_t>(kVocab) * kD;
  LLM_CHECK_EQ(fb.float_bytes - qb.float_bytes, 4 * floats);
  // Квантованная таблица эмбеддингов есть у обеих моделей (у kInt8Only — как
  // выходная проекция при связанных эмбеддингах), поэтому разница в
  // квантованных байтах — одна таблица входов по слоям.
  const int64_t blocks_ple = llm::quant_blocks(kLayers * kPerLayer);
  const int64_t table_bytes = kVocab * (kLayers * kPerLayer + 4 * blocks_ple);
  LLM_CHECK_EQ(qb.quantized_bytes - fb.quantized_bytes, table_bytes);

  // Страж от пустоты: если обнулить масштабы таблицы входов по слоям, логиты
  // уходят заметно дальше, чем от самого квантования, — значит, сравнение выше
  // эту таблицу действительно читает.
  for (const llm::nn::NamedParameter& slot : tabled->weight_slots()) {
    if (slot.name != "per_layer_table") continue;
    std::fill(slot.quantized->scales.begin(), slot.quantized->scales.end(),
              0.0f);
  }
  const double zeroed = gap(a, logits_of(tabled.get()));
  LLM_CHECK_MSG(
      zeroed > 5.0 * quant_gap && zeroed > 0.05 * signal,
      "обнулённая таблица не заметна: " << zeroed << " против " << quant_gap);

  // Квантованный чекпоинт: слот переживает запись и чтение.
  auto fresh = load(llm::nn::WeightStorage::kInt8WithTable);
  const std::string file = "/tmp/llm_gemma4_q.llmq";
  llm::serialize::save_quantized_checkpoint(file, fresh.get(), 3);
  llm::nn::Model loaded_back(config.model, 0,
                             llm::nn::WeightStorage::kInt8WithTable);
  LLM_CHECK_EQ(llm::serialize::load_checkpoint(file, &loaded_back),
               static_cast<int64_t>(3));
  const std::vector<float> c = logits_of(fresh.get());
  const std::vector<float> d = logits_of(&loaded_back);
  LLM_CHECK_MSG(gap(c, d) == 0.0, "чекпоинт изменил логиты: " << gap(c, d));
  std::remove(file.c_str());
  std::remove(path.c_str());
}

LLM_TEST(Gemma4, ParameterCountMatchesConfig) {
  const HfConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64);
  llm::nn::Model model(config.model, 78);
  LLM_CHECK_EQ(model.parameter_count(), config.model.parameter_count());

  // Каждая из добавок входит в счёт.
  const int64_t base = config.model.parameter_count();
  ModelConfig other = config.model;
  other.attention_k_eq_v = false;
  LLM_CHECK(other.parameter_count() > base);
  other = config.model;
  other.global_head_dim = 8;
  LLM_CHECK(other.parameter_count() < base);
  other = config.model;
  other.kv_shared_layers = 0;
  LLM_CHECK(other.parameter_count() > base);
  other = config.model;
  other.layer_scalar = false;
  LLM_CHECK_EQ(other.parameter_count(), base - kLayers);
  const int64_t per_layer_input_parameters =
      config.model.per_layer_vocab * kLayers * kPerLayer +
      kD * kLayers * kPerLayer + kPerLayer +
      kLayers * (2 * kD * kPerLayer + kD);
  other = config.model;
  other.ple_residual = false;
  other.per_layer_dim = 0;
  other.per_layer_vocab = 0;
  LLM_CHECK_EQ(other.parameter_count(), base - per_layer_input_parameters);
}

LLM_TEST(Gemma4, GradientsMatchNumerical) {
  const HfConfig config =
      llm::serialize::parse_hf_config(wrapper_config(), "g4", 64);
  const std::vector<NamedTensor> plain = gemma4_file("", true);
  const std::string path = "/tmp/llm_gemma4_grad.safetensors";
  llm::serialize::write_safetensors(path, wrapped(plain));
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  llm::serialize::import_hf_weights(loaded, config, &model);

  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15};
  const Tensor weights =
      random_tensor(llm::Shape({1, 6, kVocab}), 4243, -1.0f, 1.0f);
  const auto loss = [&]() {
    return llm::autograd::sum_all(
        llm::autograd::mul(model.forward(ids, 1, 6), Var::constant(weights)));
  };
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  double overall = 0.0;
  int checked = 0;
  bool saw_scalar = false;
  bool saw_gate = false;
  bool saw_key_of_global = false;
  for (std::size_t p = 0; p < params.size(); ++p) {
    for (std::size_t q = 0; q < params.size(); ++q)
      params[q].value->zero_grad();
    loss().backward();
    Tensor& value = params[p].value->value();
    const Tensor analytic = params[p].value->grad().clone();
    double scale = 0.0;
    for (int64_t i = 0; i < analytic.numel(); ++i)
      scale =
          std::max(scale, static_cast<double>(std::fabs(analytic.data()[i])));
    // Параметры, до которых градиент не доходит (строки таблицы, чьих токенов
    // нет во входе), нулевые целиком.
    if (scale < 1e-6) continue;
    const int64_t stride = std::max<int64_t>(1, value.numel() / 5);
    double worst = 0.0;
    double noise_ratio = 0.0;
    for (int64_t i = 0; i < value.numel(); i += stride) {
      const float keep = value.data()[i];
      double up;
      double down;
      {
        llm::autograd::NoGradGuard no_grad;
        value.data()[i] = keep + 3e-3f;
        up = loss().value().data()[0];
        value.data()[i] = keep - 3e-3f;
        down = loss().value().data()[0];
      }
      value.data()[i] = keep;
      // Шум самого метода: каждое из двух значений потери округлено до float,
      // и их разность делится на 2h.
      const double noise = 1.2e-7 * (std::fabs(up) + std::fabs(down)) / 6e-3;
      const double error = std::fabs((up - down) / 6e-3 - analytic.data()[i]);
      worst = std::max(worst, error / (scale + 1e-6));
      noise_ratio = std::max(noise_ratio, error / (noise + 6e-3 * scale));
    }
    overall = std::max(overall, noise_ratio);
    LLM_CHECK_MSG(noise_ratio < 12.0,
                  "градиент параметра "
                      << params[p].name << ": ошибка в " << noise_ratio
                      << " шумов метода (относительная " << worst << ")");
    ++checked;
    const std::string& n = params[p].name;
    saw_scalar = saw_scalar || n == "block.1.layer_scalar";
    saw_gate = saw_gate || n == "block.3.per_layer_input_gate.weight";
    // Ключ глобального слоя получает градиент и как ключ, и как значение.
    saw_key_of_global =
        saw_key_of_global || n == "block.2.attention.key.weight";
  }
  std::printf(
      "  Gemma 4, градиенты: наибольшая ошибка %.3g шумов метода на %d "
      "параметрах\n",
      overall, checked);
  LLM_CHECK_MSG(checked > 40, "проверено слишком мало параметров: " << checked);
  LLM_CHECK_MSG(saw_scalar && saw_gate && saw_key_of_global,
                "не проверен один из новых параметров");
  std::remove(path.c_str());
}

LLM_TEST(Gemma4, ConfigIsValidatedComparedAndSerialized) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;

  ModelConfig bad = config;
  bad.per_layer_dim = 0;  // вход по слою без размерности
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ple_residual = false;  // размерности входа по слою остались заданными
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.altup_inputs = 4;  // AltUp несовместим
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.value_norm = false;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.kv_shared_layers = kLayers;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.global_head_dim = -1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.rope_global_fraction = 1.5f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.global_head_dim = 15;  // нечётная голова: пары поворота не сходятся
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.global_kv_heads = 3;  // голов запросов на группу не делится
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.sliding_window = 0;  // глобальные поля без окна не имеют смысла
  bad.sliding_window_period = 0;
  LLM_EXPECT_THROWS(bad.validate());
  ModelConfig plain;
  plain.layer_scalar = true;
  LLM_EXPECT_THROWS(plain.validate());
  plain = ModelConfig();
  plain.global_head_dim = 16;
  LLM_EXPECT_THROWS(plain.validate());

  // Каждое поле участвует в сравнении.
  ModelConfig other = config;
  other.ple_residual = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.layer_scalar = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.attention_k_eq_v = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.global_head_dim = 32;
  LLM_CHECK(!(other == config));
  other = config;
  other.global_kv_heads = 2;
  LLM_CHECK(!(other == config));
  other = config;
  other.rope_global_fraction = 0.5f;
  LLM_CHECK(!(other == config));
  // Блоки изображения только на слоях с окном: поле сравнивается и живёт в
  // чекпоинте.
  {
    ModelConfig vision = config;
    vision.vision_blocks_windowed = true;
    LLM_CHECK(!(vision == config));
    llm::nn::Model v_model(vision, 84);
    const std::string v_path = "/tmp/llm_gemma4_vision_flag.llmw";
    llm::serialize::save_checkpoint(v_path, &v_model, 1);
    LLM_CHECK(llm::serialize::read_config(v_path) == vision);
    std::remove(v_path.c_str());
    // Без окна у остальных слоёв поле бессмысленно; остальные признаки
    // глобальных слоёв при этом нулевые, чтобы сработала именно эта проверка.
    ModelConfig no_window = vision;
    no_window.sliding_window = 0;
    no_window.sliding_window_period = 0;
    no_window.global_head_dim = 0;
    no_window.global_kv_heads = 0;
    no_window.attention_k_eq_v = false;
    no_window.rope_global_fraction = 0.0f;
    no_window.rope_local_theta = 0.0f;
    no_window.kv_shared_layers = 0;
    no_window.ffn_hidden_layers.clear();
    LLM_EXPECT_THROWS(no_window.validate());
    no_window.vision_blocks_windowed = false;
    no_window.validate();  // та же конфигурация без поля допустима
  }
  LLM_CHECK(config ==
            llm::serialize::parse_hf_config(text_config(), "g4", 64).model);

  const std::string text = config.to_string();
  for (const char* part :
       {"ple=", "layer_scalar", "global=", "k=v", "rope_global="}) {
    LLM_CHECK_MSG(text.find(part) != std::string::npos,
                  "в описании " << text << " нет «" << part << "»");
  }

  // Чекпоинт переносит поля и веса.
  llm::nn::Model model(config, 79);
  const std::string path = "/tmp/llm_gemma4.llmw";
  llm::serialize::save_checkpoint(path, &model, 3);
  LLM_CHECK(llm::serialize::read_config(path) == config);
  llm::nn::Model loaded(config, 80);
  llm::serialize::load_checkpoint(path, &loaded);
  std::remove(path.c_str());
  llm::autograd::NoGradGuard no_grad;
  const std::vector<int32_t> ids = {1, 2, 3, 4, 13};
  const Var a = model.forward(ids, 1, 5);
  const Var b = loaded.forward(ids, 1, 5);
  for (int64_t i = 0; i < a.value().numel(); ++i) {
    LLM_CHECK_MSG(a.value().data()[i] == b.value().data()[i],
                  "после загрузки логиты расходятся");
  }
}

LLM_TEST(Gemma4, LoraTrainsOnlyAdaptersAndKeepsTheOutput) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;
  llm::nn::Model model(config, 81);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15};
  const Var before = model.forward(ids, 1, 6);
  llm::nn::LoraConfig lora;
  lora.rank = 2;
  model.enable_lora(lora);
  // Включение адаптеров (B = 0) не меняет выход.
  const Var after = model.forward(ids, 1, 6);
  for (int64_t i = 0; i < before.value().numel(); ++i) {
    LLM_CHECK_MSG(before.value().data()[i] == after.value().data()[i],
                  "включение LoRA изменило выход");
  }
  // Обучаемы только адаптеры: ни таблица и проекция входов по слоям, ни
  // хвост слоя, ни множитель слоя в них не попадают.
  const std::vector<llm::nn::NamedParameter> trainable =
      model.trainable_parameters();
  LLM_CHECK_MSG(!trainable.empty(), "после включения LoRA нечего обучать");
  for (std::size_t i = 0; i < trainable.size(); ++i) {
    const std::string& name = trainable[i].name;
    LLM_CHECK_MSG(name.find("lora_") != std::string::npos,
                  "обучаемым остался не адаптер: " << name);
  }
}

// ---------------------------------------------------------------------------
// Разреженный вариант (enable_moe_block).

namespace {

std::string moe_config(const std::map<std::string, std::string>& more = {}) {
  std::map<std::string, std::string> fields = {
      {"enable_moe_block", "true"},
      {"num_experts", std::to_string(kExperts)},
      {"top_k_experts", std::to_string(kTopK)},
      {"moe_intermediate_size", std::to_string(kMoeWidth)}};
  for (const auto& entry : more) fields[entry.first] = entry.second;
  return text_config(fields);
}

}  // namespace

LLM_TEST(Gemma4Moe, ConfigIsReadAndRefused) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(moe_config(), "g4", 64).model;
  LLM_CHECK(config.moe_gemma4);
  LLM_CHECK_EQ(config.moe_experts, static_cast<int64_t>(kExperts));
  LLM_CHECK_EQ(config.moe_experts_per_token, static_cast<int64_t>(kTopK));
  LLM_CHECK_EQ(config.moe_hidden, static_cast<int64_t>(kMoeWidth));
  LLM_CHECK_EQ(config.moe_period, static_cast<int64_t>(1));
  LLM_CHECK(config.moe_normalize_weights);
  LLM_CHECK(!config.moe_sigmoid_router);
  for (int layer = 0; layer < kLayers; ++layer)
    LLM_CHECK(config.layer_is_sparse(layer));
  LLM_CHECK(config.to_string().find("moe_gemma4") != std::string::npos);

  // Без полей экспертов или с лишними — отказ.
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      text_config({{"enable_moe_block", "true"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      moe_config({{"top_k_experts", "null"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      text_config({{"num_experts", "4"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      moe_config({{"moe_intermediate_size", "null"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      text_config({{"moe_intermediate_size", "6"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      text_config({{"top_k_experts", "2"}}), "g4", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      moe_config({{"top_k_experts", "5"}}), "g4", 64));

  // Каждое поле участвует в сравнении и проверке.
  ModelConfig other = config;
  other.moe_gemma4 = false;
  LLM_CHECK(!(other == config));
  ModelConfig bad = config;
  bad.moe_gemma4 = false;  // эксперты остались, а слоя Gemma 4 с ними нет
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_normalize_weights = false;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_sigmoid_router = true;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_shared_hidden = 4;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_period = 2;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_routed_scale = 2.0f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_groups = 2;
  bad.moe_top_groups = 1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_first_dense = 1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.moe_experts = 0;  // без экспертов нет и moe_gemma4
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.layer_scalar = false;  // вне слоя Gemma 4
  bad.ple_residual = false;
  bad.per_layer_dim = 0;
  bad.per_layer_vocab = 0;
  LLM_EXPECT_THROWS(bad.validate());
  ModelConfig plain;
  plain.moe_gemma4 = true;
  LLM_EXPECT_THROWS(plain.validate());
}

LLM_TEST(Gemma4Moe, FileGivesTheSameLogitsAsTheIndependentReference) {
  const HfConfig config =
      llm::serialize::parse_hf_config(moe_config(), "g4", 64);
  const std::vector<NamedTensor> plain = gemma4_file("", true, true);
  const std::string path = "/tmp/llm_gemma4_moe.safetensors";
  llm::serialize::write_safetensors(path, plain);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  LLM_CHECK_EQ(report.unused.size(), static_cast<std::size_t>(0));
  LLM_CHECK_EQ(model.parameter_count(), config.model.parameter_count());

  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const Var logits = model.forward(ids, 1, 10);
  const std::vector<Row> expected =
      reference_model(plain, ids, ReferenceOptions());
  double worst = 0.0;
  double signal = 0.0;
  for (int t = 0; t < 10; ++t) {
    for (int v = 0; v < kVocab; ++v) {
      worst =
          std::max(worst, std::fabs(logits.value()(0, t, v) - expected[t][v]));
      signal = std::max(signal, std::fabs(expected[t][v]));
    }
  }
  std::printf(
      "  Gemma 4 с экспертами против эталона: расхождение %.3g при "
      "размахе %.3g\n",
      worst, signal);
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_MSG(worst < 2e-5, "расхождение с эталоном " << worst);

  // Стражи от пустоты.
  ReferenceOptions no_expert_scale;
  no_expert_scale.expert_scale = false;
  ReferenceOptions no_router_scale;
  no_router_scale.router_scale = false;
  ReferenceOptions router_on_input;
  router_on_input.router_sees_residual = false;
  const struct {
    const char* what;
    ReferenceOptions options;
  } variants[3] = {{"масштаб эксперта", no_expert_scale},
                   {"вектор роутера", no_router_scale},
                   {"роутер видит остаток", router_on_input}};
  for (int i = 0; i < 3; ++i) {
    const double distance =
        largest_gap(reference_model(plain, ids, variants[i].options), expected);
    std::printf("  чувствительность, %s: %.3g\n", variants[i].what, distance);
    LLM_CHECK_MSG(distance > 20.0 * worst && distance > 1e-3,
                  variants[i].what << " не видно в эталоне: " << distance);
  }
  std::remove(path.c_str());
}

LLM_TEST(Gemma4Moe, CacheGradientsAndCheckpointWork) {
  const HfConfig config =
      llm::serialize::parse_hf_config(moe_config(), "g4", 64);
  llm::nn::Model model(config.model, 77);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  std::uint64_t seed = 500;
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_scale =
        params[i].name.find("norm") != std::string::npos ||
        params[i].name.find("layer_scalar") != std::string::npos ||
        params[i].name.find("_scale") != std::string::npos;
    const bool is_router = params[i].name.find("router.") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_scale ? 0.6f : (is_router ? -2.0f : -0.4f),
        is_scale ? 1.4f : (is_router ? 2.0f : 0.4f));
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  {
    llm::autograd::NoGradGuard no_grad;
    llm::nn::KvCache cache(config.model, 1);
    for (int64_t t = 0; t < static_cast<int64_t>(ids.size()); ++t) {
      const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(t)]);
      const Var cached = model.forward_last(one, 1, 1, t, &cache);
      const std::vector<int32_t> prefix(ids.begin(),
                                        ids.begin() + static_cast<long>(t) + 1);
      const Var full = model.forward_last(prefix, 1, t + 1, 0, nullptr);
      for (int64_t token = 0; token < config.model.vocab_size; ++token) {
        LLM_CHECK_MSG(cached.value()(0, token) == full.value()(0, token),
                      "кэш разошёлся с пересчётом на шаге " << t);
      }
    }
  }

  // Градиент по новым параметрам: вектор роутера, масштаб экспертов и
  // добавочные нормировки получают ненулевой градиент и сходятся с конечной
  // разностью.
  const std::vector<int32_t> short_ids = {3, 7, 1, 13, 5, 15};
  const Tensor weights =
      random_tensor(llm::Shape({1, 6, kVocab}), 4244, -1.0f, 1.0f);
  const auto loss = [&]() {
    return llm::autograd::sum_all(llm::autograd::mul(
        model.forward(short_ids, 1, 6), Var::constant(weights)));
  };
  int checked = 0;
  for (std::size_t p = 0; p < params.size(); ++p) {
    const std::string& n = params[p].name;
    const bool wanted = n == "block.1.moe.router_scale" ||
                        n == "block.1.moe.expert_scale" ||
                        n == "block.1.moe_pre_norm.weight" ||
                        n == "block.1.moe_post_norm.weight" ||
                        n == "block.1.mlp_post_norm_1.weight" ||
                        n == "block.1.moe.router.weight";
    if (!wanted) continue;
    for (std::size_t q = 0; q < params.size(); ++q)
      params[q].value->zero_grad();
    loss().backward();
    Tensor& value = params[p].value->value();
    const Tensor analytic = params[p].value->grad().clone();
    double scale = 0.0;
    for (int64_t i = 0; i < analytic.numel(); ++i)
      scale =
          std::max(scale, static_cast<double>(std::fabs(analytic.data()[i])));
    LLM_CHECK_MSG(scale > 1e-6, "нулевой градиент у " << n);
    double worst = 0.0;
    for (int64_t i = 0; i < value.numel(); ++i) {
      const float keep = value.data()[i];
      double up;
      double down;
      {
        llm::autograd::NoGradGuard no_grad;
        value.data()[i] = keep + 2e-3f;
        up = loss().value().data()[0];
        value.data()[i] = keep - 2e-3f;
        down = loss().value().data()[0];
      }
      value.data()[i] = keep;
      worst =
          std::max(worst, std::fabs((up - down) / 4e-3 - analytic.data()[i]));
    }
    std::printf("  градиент %s: ошибка %.3g при размахе %.3g\n", n.c_str(),
                worst, scale);
    LLM_CHECK_MSG(worst < 0.05 * scale + 2e-3,
                  "градиент " << n << ": " << worst);
    ++checked;
  }
  LLM_CHECK_EQ(checked, 6);

  // Чекпоинт переносит поля и веса.
  const std::string path = "/tmp/llm_gemma4_moe.llmw";
  llm::serialize::save_checkpoint(path, &model, 3);
  LLM_CHECK(llm::serialize::read_config(path) == config.model);
  llm::nn::Model loaded(config.model, 80);
  llm::serialize::load_checkpoint(path, &loaded);
  std::remove(path.c_str());
  llm::autograd::NoGradGuard no_grad;
  const Var a = model.forward(short_ids, 1, 6);
  const Var b = loaded.forward(short_ids, 1, 6);
  for (int64_t i = 0; i < a.value().numel(); ++i) {
    LLM_CHECK_MSG(a.value().data()[i] == b.value().data()[i],
                  "после загрузки логиты расходятся");
  }
}

LLM_TEST(Gemma4Moe, TraceFreezeAndPackingSeeBothBranches) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(moe_config(), "g4", 64).model;
  llm::nn::Model model(config, 82);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15};

  // След роутера: по записи на слой, назначений ровно top_k на токен.
  {
    llm::nn::RouterTrace trace;
    model.forward(ids, 1, 6, 0, nullptr, nullptr, &trace);
    LLM_CHECK_EQ(trace.size(), static_cast<std::size_t>(kLayers));
    for (std::size_t i = 0; i < trace.size(); ++i) {
      double total = 0.0;
      for (int e = 0; e < kExperts; ++e)
        total += trace[i].assignments.data()[e];
      LLM_CHECK_EQ(total, static_cast<double>(6 * kTopK));
    }
  }

  // Упаковка берёт и плотную ветку: размер копий растёт с её шириной.
  const auto packed_bytes = [&](int64_t dense_width, bool four_bit) {
    ModelConfig other = config;
    other.ffn_hidden = dense_width;
    other.ffn_hidden_layers.clear();
    llm::nn::Model m(other, 83);
    return four_bit ? m.pack_int4() : m.pack_int8();
  };
  LLM_CHECK(packed_bytes(48, false) > packed_bytes(32, false));
  LLM_CHECK(packed_bytes(48, true) > packed_bytes(32, true));

  // Адаптеры у разреженного слоя Gemma 4 — внимание и плотная ветка; эксперты,
  // роутер, добавочные нормировки и вектор роутера остаются замороженными.
  llm::nn::LoraConfig lora;
  lora.rank = 2;
  lora.ffn = true;
  const std::vector<int32_t> lora_ids = {3, 7, 1, 13, 5, 15};
  const Var before = model.forward(lora_ids, 1, 6);
  model.enable_lora(lora);
  const Var after = model.forward(lora_ids, 1, 6);
  for (int64_t i = 0; i < before.value().numel(); ++i)
    LLM_CHECK(before.value().data()[i] == after.value().data()[i]);
  int64_t dense_branch = 0;
  const std::vector<llm::nn::NamedParameter> trainable =
      model.trainable_parameters();
  LLM_CHECK(!trainable.empty());
  for (const llm::nn::NamedParameter& p : trainable) {
    LLM_CHECK_MSG(p.name.find("lora_") != std::string::npos,
                  "обучаемым остался не адаптер: " << p.name);
    if (p.name.find(".mlp.") != std::string::npos &&
        p.name.find("moe") == std::string::npos)
      ++dense_branch;
  }
  // Плотная ветка: gate, up, down, по два адаптера, на каждый из шести слоёв.
  LLM_CHECK_EQ(dense_branch, static_cast<int64_t>(kLayers * 3 * 2));

  // Вплавление: ненулевые B меняют выход, вплавление его сохраняет и
  // растворяет адаптеры, в том числе плотной ветки.
  uint32_t state = 777u;
  for (const llm::nn::NamedParameter& p : trainable) {
    if (p.name.find("lora_b") == std::string::npos) continue;
    float* data = p.value->value().data();
    for (int64_t i = 0; i < p.value->value().numel(); ++i) {
      state = state * 1664525u + 1013904223u;
      data[i] = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.2f;
    }
  }
  const Var adapted = model.forward(lora_ids, 1, 6);
  double moved = 0.0;
  for (int64_t i = 0; i < before.value().numel(); ++i)
    moved = std::max(moved,
                     static_cast<double>(std::fabs(adapted.value().data()[i] -
                                                   before.value().data()[i])));
  LLM_CHECK_MSG(moved > 1e-3, "адаптеры не влияют на выход: " << moved);
  model.merge_lora();
  const Var merged = model.forward(lora_ids, 1, 6);
  double worst = 0.0;
  for (int64_t i = 0; i < adapted.value().numel(); ++i)
    worst = std::max(worst,
                     static_cast<double>(std::fabs(adapted.value().data()[i] -
                                                   merged.value().data()[i])));
  LLM_CHECK_MSG(worst < 1e-5, "вплавление изменило выход: " << worst);
  for (const llm::nn::NamedParameter& p : model.trainable_parameters())
    LLM_CHECK_MSG(p.name.find("lora_") == std::string::npos,
                  "после вплавления остался адаптер " << p.name);
}

// ---------------------------------------------------------------------------
// Подстановка признаков башни и блоки изображения.

namespace {

// Веса покрупнее начальных: иначе логиты почти нулевые.
void randomize(llm::nn::Model* model, std::uint64_t seed) {
  std::vector<llm::nn::NamedParameter> params = model->parameters();
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_scale =
        params[i].name.find("norm") != std::string::npos ||
        params[i].name.find("layer_scalar") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_scale ? 0.6f : -0.4f, is_scale ? 1.4f : 0.4f);
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
}

}  // namespace

LLM_TEST(Gemma4Images, PlaceholderRowTakesThePadRowOfThePerLayerTable) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;
  llm::nn::Model model(config, 77);
  randomize(&model, 600);
  const llm::autograd::NoGradGuard no_grad;
  // Заглушка — токен 14, а не 0. Если признак на её месте равен эмбеддингу
  // токена 0, выход обязан совпасть с выходом на токене 0 ПОБИТОВО: проекция
  // входа по слою берёт подставленные строки, а строка таблицы по слоям на
  // месте заглушки — строка pad (нулевая), а не строка токена 14.
  const std::vector<int32_t> with_token = {3, 0, 5, 0, 7, 2};
  std::vector<int32_t> with_placeholder = with_token;
  with_placeholder[1] = 14;
  with_placeholder[3] = 14;
  const Tensor rows = model.embed(with_token, 1, 6).value().contiguous();
  Tensor two = Tensor::zeros(llm::Shape({2, kD}));
  for (int64_t c = 0; c < kD; ++c) {
    two.data()[c] = rows.data()[1 * kD + c];
    two.data()[kD + c] = rows.data()[3 * kD + c];
  }
  llm::nn::ImageFeatures same;
  same.positions = {1, 3};
  same.features = Var::constant(two);
  const Tensor want = model.forward(with_token, 1, 6).value().contiguous();
  const Tensor got = model.forward_with_images(with_placeholder, 1, 6, same)
                         .value()
                         .contiguous();
  for (int64_t i = 0; i < want.numel(); ++i)
    LLM_CHECK_MSG(want.data()[i] == got.data()[i], "логит " << i);
  // Страж: без подмены строки таблицы (токен 14 как есть) выход другой.
  const Tensor raw = model.forward(with_placeholder, 1, 6).value().contiguous();
  double gap = 0.0;
  for (int64_t i = 0; i < want.numel(); ++i)
    gap = std::max(
        gap, static_cast<double>(std::fabs(want.data()[i] - raw.data()[i])));
  LLM_CHECK_MSG(gap > 1e-3, "строка таблицы заглушки не видна: " << gap);

  // Другие признаки меняют выход после подмены, но не раньше.
  llm::nn::ImageFeatures other = same;
  other.features =
      Var::constant(random_tensor(llm::Shape({2, kD}), 91, -1.0f, 1.0f));
  const Tensor changed =
      model.forward_with_images(with_placeholder, 1, 6, other)
          .value()
          .contiguous();
  float before = 0.0f, after = 0.0f;
  for (int64_t k = 0; k < kVocab; ++k) {
    before = std::max(before, std::fabs(changed.data()[k] - want.data()[k]));
    after = std::max(after, std::fabs(changed.data()[5 * kVocab + k] -
                                      want.data()[5 * kVocab + k]));
  }
  LLM_CHECK_EQ(before, 0.0f);
  LLM_CHECK_GT(after, 1e-4f);

  // Блоки изображения без use_bidirectional_attention = "vision" не включаются.
  llm::nn::ImageFeatures blocks = same;
  blocks.bidirectional_blocks = true;
  LLM_EXPECT_THROWS(model.forward_with_images(with_placeholder, 1, 6, blocks));
}

LLM_TEST(Gemma4Images, VisionBlocksAreBidirectionalOnWindowedLayersOnly) {
  const ModelConfig mixed =
      llm::serialize::parse_hf_config(
          text_config({{"use_bidirectional_attention", "\"vision\""}}), "g4",
          64)
          .model;
  LLM_CHECK(mixed.vision_blocks_windowed);
  llm::nn::Model model(mixed, 77);
  randomize(&model, 700);
  const llm::autograd::NoGradGuard no_grad;
  const std::vector<int32_t> ids = {3, 14, 14, 14, 5, 2};
  const Tensor features = random_tensor(llm::Shape({3, kD}), 92, -1.0f, 1.0f);
  llm::nn::ImageFeatures plain;
  plain.positions = {1, 2, 3};
  plain.features = Var::constant(features);
  llm::nn::ImageFeatures blocks = plain;
  blocks.bidirectional_blocks = true;
  const Tensor causal =
      model.forward_with_images(ids, 1, 6, plain).value().contiguous();
  const Tensor block =
      model.forward_with_images(ids, 1, 6, blocks).value().contiguous();
  // Позиция 0 стоит до блока — не меняется; внутри блока и после — меняется
  // (слои с окном видят блок целиком).
  float first = 0.0f, inside = 0.0f;
  for (int64_t k = 0; k < kVocab; ++k) {
    first = std::max(first, std::fabs(causal.data()[k] - block.data()[k]));
    inside = std::max(inside, std::fabs(causal.data()[kVocab + k] -
                                        block.data()[kVocab + k]));
  }
  LLM_CHECK_EQ(first, 0.0f);
  LLM_CHECK_GT(inside, 1e-4f);

  // Слои без окна остаются причинными: если у слоёв с окном выход внимания
  // обнулить (их блоки уже ничего не вносят), блоки изображения обязаны
  // не менять выход вовсе, побитово.
  {
    std::vector<llm::nn::NamedParameter> params = model.parameters();
    int zeroed = 0;
    for (std::size_t i = 0; i < params.size(); ++i) {
      for (int layer = 0; layer < kLayers; ++layer) {
        if (is_full(layer)) continue;
        if (params[i].name ==
            "block." + std::to_string(layer) + ".attention.output.weight") {
          Tensor& value = params[i].value->value();
          for (int64_t k = 0; k < value.numel(); ++k) value.data()[k] = 0.0f;
          ++zeroed;
        }
      }
    }
    LLM_CHECK_EQ(zeroed, 4);  // слои 0, 1, 3, 4
    const Tensor still_causal =
        model.forward_with_images(ids, 1, 6, plain).value().contiguous();
    const Tensor still_block =
        model.forward_with_images(ids, 1, 6, blocks).value().contiguous();
    double signal = 0.0;
    for (int64_t i = 0; i < still_causal.numel(); ++i) {
      LLM_CHECK_MSG(still_causal.data()[i] == still_block.data()[i],
                    "слой без окна увидел блок, логит " << i);
      signal = std::max(signal,
                        static_cast<double>(std::fabs(still_causal.data()[i])));
    }
    LLM_CHECK_MSG(signal > 1e-3, "логиты нулевые: проверка пуста");
  }

  // Блоки считаются целиком с нуля: со смещением и кэшем отказ.
  llm::nn::KvCache cache(mixed, 1);
  LLM_EXPECT_THROWS(model.forward_with_images(ids, 1, 6, blocks, 1, &cache));
}

// ---------------------------------------------------------------------------
// Запись в раскладке Gemma 4 (gemma4_text): обратное чтению.

namespace {

// Читает файл, пишет модель обратно и сверяет с исходным файлом: те же имена,
// те же формы, те же биты — то есть каждая перестановка (пары и половинки,
// o_proj при k = v, слитые эксперты) обращена точно.
void check_write_reproduces_file(const std::string& config_text,
                                 const std::vector<NamedTensor>& plain,
                                 const char* label) {
  const HfConfig config =
      llm::serialize::parse_hf_config(config_text, "g4", 64);
  const std::string path = "/tmp/llm_gemma4_write_src.safetensors";
  llm::serialize::write_safetensors(path, plain);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  llm::serialize::import_hf_weights(loaded, config, &model);

  const std::vector<NamedTensor> written =
      llm::serialize::export_hf_weights(&model);
  std::map<std::string, const NamedTensor*> by_name;
  for (const NamedTensor& t : plain) by_name[t.name] = &t;
  LLM_CHECK_MSG(written.size() == plain.size(),
                label << ": записано " << written.size()
                      << " тензоров, в файле " << plain.size());
  for (const NamedTensor& t : written) {
    const auto found = by_name.find(t.name);
    LLM_CHECK_MSG(found != by_name.end(),
                  label << ": записан лишний тензор " << t.name);
    const Tensor& want = found->second->value;
    LLM_CHECK_MSG(t.value.shape() == want.shape(),
                  label << ": форма " << t.name << " " << t.value.shape()
                        << " против " << want.shape());
    const Tensor got = t.value.contiguous();
    const Tensor ref = want.contiguous();
    for (int64_t i = 0; i < got.numel(); ++i)
      LLM_CHECK_MSG(got.data()[i] == ref.data()[i],
                    label << ": " << t.name << " расходится в позиции " << i);
  }
  std::remove(path.c_str());

  // Описание модели читается обратно в ту же конфигурацию.
  const std::string text = llm::serialize::hf_config_json(config.model);
  const HfConfig again = llm::serialize::parse_hf_config(text, "g4-write", 64);
  LLM_CHECK_MSG(again.model == config.model,
                label << ": config.json читается в другую конфигурацию");
}

}  // namespace

LLM_TEST(Gemma4, WriterReproducesTheFileItWasReadFrom) {
  check_write_reproduces_file(text_config(), gemma4_file("", true), "плотная");
  check_write_reproduces_file(
      text_config({{"hidden_size_per_layer_input", "0"}}),
      gemma4_file("", false), "без входов по слоям");
}

LLM_TEST(Gemma4Moe, WriterReproducesTheFileItWasReadFrom) {
  check_write_reproduces_file(moe_config(), gemma4_file("", true, true),
                              "с экспертами");
}

LLM_TEST(Gemma4, WrittenModelGivesTheSameLogitsAfterReading) {
  // Круг: случайная модель -> файл и config.json -> модель; логиты те же до
  // последнего бита. Охватывает и двунаправленный режим, и блоки изображения,
  // и разные формы окна.
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  const std::map<std::string, std::string> variants[] = {
      {},
      {{"use_bidirectional_attention", "\"all\""}, {"sliding_window", "6"}},
      {{"use_bidirectional_attention", "\"vision\""}},
      {{"attention_k_eq_v", "false"}, {"num_global_key_value_heads", "1"}},
  };
  for (const auto& change : variants) {
    const HfConfig config =
        llm::serialize::parse_hf_config(text_config(change), "g4", 64);
    llm::nn::Model source(config.model, 91);
    // Нулевые начальные значения слоя и таблицы заменяются случайными, иначе
    // круг проверял бы нули.
    uint32_t state = 4242u;
    for (const llm::nn::NamedParameter& p : source.parameters()) {
      float* data = p.value->value().data();
      for (int64_t i = 0; i < p.value->value().numel(); ++i) {
        state = state * 1664525u + 1013904223u;
        data[i] += (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.1f;
      }
    }
    const std::string path = "/tmp/llm_gemma4_circle.safetensors";
    llm::serialize::write_safetensors(
        path, llm::serialize::export_hf_weights(&source));
    const HfConfig read = llm::serialize::parse_hf_config(
        llm::serialize::hf_config_json(config.model), "g4-circle", 64);
    LLM_CHECK(read.model == config.model);
    const llm::serialize::SafeTensors loaded =
        llm::serialize::SafeTensors::load(path);
    llm::nn::Model back(read.model, 1);
    const llm::serialize::HfImportReport report =
        llm::serialize::import_hf_weights(loaded, read, &back);
    LLM_CHECK_EQ(report.unused.size(), static_cast<std::size_t>(0));
    const Var a = source.forward(ids, 1, 10);
    const Var b = back.forward(ids, 1, 10);
    double signal = 0.0;
    for (int64_t i = 0; i < a.value().numel(); ++i) {
      LLM_CHECK_MSG(a.value().data()[i] == b.value().data()[i],
                    "логиты разошлись после круга в позиции " << i);
      signal =
          std::max(signal, static_cast<double>(std::fabs(a.value().data()[i])));
    }
    LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
    std::remove(path.c_str());
  }
}

LLM_TEST(Gemma4, WriterRefusesWhatClassCannotDescribe) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g4", 64).model;
  // Ширина FFN слоя вне схемы use_double_wide_mlp.
  ModelConfig odd = config;
  odd.ffn_hidden_layers.assign(static_cast<std::size_t>(kLayers), kWidth + 1);
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(odd));
  // Двунаправленное окно, меньшее двух: sliding_window файла был бы нулём.
  ModelConfig narrow = config;
  narrow.bidirectional_attention = true;
  narrow.sliding_window = 2;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(narrow));
  // «all» и «vision» вместе.
  ModelConfig both = config;
  both.bidirectional_attention = true;
  both.vision_blocks_windowed = true;
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(both));
}
