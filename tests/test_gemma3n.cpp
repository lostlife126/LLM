// Gemma 3n (текстовая часть): AltUp, LAuReL, входы по слоям, общий KV,
// разреженность активации, нормировка значений.
//
// Описание и имена тензоров выписаны здесь по configuration_gemma3n.py и
// modeling_gemma3n.py, а не берутся из кода импорта. Эталон — вся модель в
// double, написанная прямо по forward их классов, над тензорами в ИХ раскладке
// (матрицы «выход, вход»).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "autograd/nn.h"
#include "autograd/node.h"
#include "autograd/ops.h"
#include "gradcheck.h"
#include "nn/gemma3n_inputs.h"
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

// Малая модель: десять слоёв, полное внимание каждый пятый (4 и 9), окно в три
// позиции; последние пять слоёв берут чужой KV: слои 5-8 — у слоя 3 (окно),
// слой 9 — у слоя 4 (полное). Ширины FFN разные, разреженность у первых трёх
// слоёв.
const int kLayers = 10;
const int kD = 16;
const int kHeads = 2;
const int kHeadDim = 8;
const int kVocab = 16;
const int kVocabPerLayer = 12;  // меньше словаря: токены 12..15 берут строку 0
const int kPerLayer = 4;
const int kAltup = 4;
const int kLaurel = 3;
const int kWindow = 3;
const int kShared = 5;
const int kWidths[kLayers] = {12, 14, 16, 12, 14, 16, 12, 14, 16, 12};
const double kSparsity[kLayers] = {0.95, 0.95, 0.5, 0, 0, 0, 0, 0, 0, 0};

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
  std::string widths = "[";
  std::string sparsity = "[";
  for (int i = 0; i < kLayers; ++i) {
    widths += (i ? "," : "") + std::to_string(kWidths[i]);
    sparsity += (i ? "," : "") + std::to_string(kSparsity[i]);
  }
  widths += "]";
  sparsity += "]";
  return {{"model_type", "\"gemma3n_text\""},
          {"vocab_size", std::to_string(kVocab)},
          {"hidden_size", std::to_string(kD)},
          {"intermediate_size", widths},
          {"num_hidden_layers", std::to_string(kLayers)},
          {"num_attention_heads", std::to_string(kHeads)},
          {"num_key_value_heads", "1"},
          {"head_dim", std::to_string(kHeadDim)},
          {"hidden_activation", "\"gelu_pytorch_tanh\""},
          {"rms_norm_eps", "1e-06"},
          {"sliding_window", std::to_string(kWindow)},
          {"final_logit_softcapping", "30.0"},
          {"vocab_size_per_layer_input", std::to_string(kVocabPerLayer)},
          {"hidden_size_per_layer_input", std::to_string(kPerLayer)},
          {"altup_active_idx", "0"},
          {"altup_coef_clip", "120.0"},
          {"altup_correct_scale", "true"},
          {"altup_num_inputs", std::to_string(kAltup)},
          {"num_kv_shared_layers", std::to_string(kShared)},
          {"laurel_rank", std::to_string(kLaurel)},
          {"activation_sparsity_pattern", sparsity},
          {"rope_parameters",
           "{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":"
           "10000.0},\"full_attention\":{\"rope_type\":\"default\","
           "\"rope_theta\":1000000.0}}"},
          {"tie_word_embeddings", "true"}};
}

std::string text_config(
    const std::map<std::string, std::string>& overrides = {}) {
  std::map<std::string, std::string> fields = text_fields();
  for (const auto& entry : overrides) fields[entry.first] = entry.second;
  return join_fields(fields);
}

// Файл Gemma3nForConditionalGeneration: текст под text_config, веса под
// model.language_model.
std::string wrapper_config(
    const std::map<std::string, std::string>& overrides = {}) {
  return "{\"architectures\":[\"Gemma3nForConditionalGeneration\"],"
         "\"model_type\":\"gemma3n\",\"text_config\":" +
         text_config(overrides) +
         ",\"vision_config\":{\"model_type\":\"gemma3n_vision\"},"
         "\"audio_config\":{\"model_type\":\"gemma3n_audio\"},"
         "\"image_token_id\":262145,\"audio_token_id\":262273}";
}

// Тензоры в раскладке их классов.
std::vector<NamedTensor> gemma3n_file(const std::string& prefix) {
  std::uint64_t seed = 9000;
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
  weight("model.embed_tokens_per_layer.weight",
         llm::Shape({kVocabPerLayer, L * kPerLayer}));
  weight("model.per_layer_model_projection.weight",
         llm::Shape({L * kPerLayer, kD}));
  norm("model.per_layer_projection_norm.weight", kPerLayer);
  for (int i = 0; i + 1 < kAltup; ++i) {
    weight("model.altup_projections." + std::to_string(i) + ".weight",
           llm::Shape({kD, kD}));
    weight("model.altup_unembed_projections." + std::to_string(i) + ".weight",
           llm::Shape({kD, kD}));
  }
  norm("model.norm.weight", kD);
  for (int layer = 0; layer < L; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    weight(p + "self_attn.q_proj.weight", llm::Shape({kHeads * kHeadDim, kD}));
    // Ключи и значения лежат в файле у ВСЕХ слоёв, и у слоёв с общим KV тоже
    // (их класс отбрасывает их при загрузке).
    weight(p + "self_attn.k_proj.weight", llm::Shape({kHeadDim, kD}));
    weight(p + "self_attn.v_proj.weight", llm::Shape({kHeadDim, kD}));
    weight(p + "self_attn.o_proj.weight", llm::Shape({kD, kHeads * kHeadDim}));
    norm(p + "self_attn.q_norm.weight", kHeadDim);
    norm(p + "self_attn.k_norm.weight", kHeadDim);
    weight(p + "mlp.gate_proj.weight", llm::Shape({kWidths[layer], kD}));
    weight(p + "mlp.up_proj.weight", llm::Shape({kWidths[layer], kD}));
    weight(p + "mlp.down_proj.weight", llm::Shape({kD, kWidths[layer]}));
    norm(p + "input_layernorm.weight", kD);
    norm(p + "post_attention_layernorm.weight", kD);
    norm(p + "pre_feedforward_layernorm.weight", kD);
    norm(p + "post_feedforward_layernorm.weight", kD);
    add(p + "altup.correct_output_scale", llm::Shape({kD}), -0.8f, 0.8f);
    weight(p + "altup.correction_coefs.weight", llm::Shape({kAltup, kAltup}));
    weight(p + "altup.prediction_coefs.weight",
           llm::Shape({kAltup * kAltup, kAltup}));
    weight(p + "altup.modality_router.weight", llm::Shape({kAltup, kD}));
    norm(p + "altup.router_norm.weight", kD);
    weight(p + "laurel.linear_left.weight", llm::Shape({kLaurel, kD}));
    weight(p + "laurel.linear_right.weight", llm::Shape({kD, kLaurel}));
    norm(p + "laurel.post_laurel_norm.weight", kD);
    weight(p + "per_layer_input_gate.weight", llm::Shape({kPerLayer, kD}));
    weight(p + "per_layer_projection.weight", llm::Shape({kD, kPerLayer}));
    norm(p + "post_per_layer_input_norm.weight", kD);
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

// Gemma3nRMSNorm: x * (mean(x^2) + eps)^-0.5, затем вес (если есть).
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

struct ReferenceOptions {
  bool share_kv = true;  // слои за границей берут чужой KV
  bool sparse = true;  // разреженность активации
  bool clamp = true;  // нижняя граница величины проекции потока
};

// Логиты всей модели в double. Не использует ничего из кода модели.
std::vector<Row> reference_model(const std::vector<NamedTensor>& file,
                                 const std::vector<int32_t>& ids,
                                 const ReferenceOptions& options) {
  const int64_t seq = static_cast<int64_t>(ids.size());
  const Tensor embed = file_tensor(file, "model.embed_tokens.weight");
  const Tensor table = file_tensor(file, "model.embed_tokens_per_layer.weight");
  const auto name = [](int layer, const char* tail) {
    return "model.layers." + std::to_string(layer) + "." + tail;
  };

  // Эмбеддинги: умножение на корень из ширины (float32 — точно).
  std::vector<Row> embeds(seq, Row(kD));
  for (int64_t t = 0; t < seq; ++t)
    for (int k = 0; k < kD; ++k)
      embeds[t][k] = embed(ids[t], k) * std::sqrt(static_cast<double>(kD));

  // Входы по слоям.
  std::vector<std::vector<Row>> per_layer(seq, std::vector<Row>(kLayers));
  const Tensor projection_norm =
      file_tensor(file, "model.per_layer_projection_norm.weight");
  for (int64_t t = 0; t < seq; ++t) {
    const int row = ids[t] >= 0 && ids[t] < kVocabPerLayer ? ids[t] : 0;
    Row projected =
        apply(file_tensor(file, "model.per_layer_model_projection.weight"),
              embeds[t]);
    for (double& v : projected) v *= std::pow(static_cast<double>(kD), -0.5);
    for (int layer = 0; layer < kLayers; ++layer) {
      Row piece(projected.begin() + layer * kPerLayer,
                projected.begin() + (layer + 1) * kPerLayer);
      piece = rms(piece, &projection_norm);
      Row mixed(kPerLayer);
      for (int k = 0; k < kPerLayer; ++k) {
        const double token =
            table(row, layer * kPerLayer + k) * std::sqrt(double(kPerLayer));
        mixed[k] = (piece[k] + token) * std::pow(2.0, -0.5);
      }
      per_layer[t][layer] = mixed;
    }
  }

  // Потоки AltUp: нулевой — эмбеддинг, остальные — проекции с той же
  // среднеквадратичной величиной.
  const auto magnitude = [](const Row& x) {
    double mean = 0.0;
    for (double v : x) mean += v * v;
    return std::sqrt(mean / static_cast<double>(x.size()));
  };
  std::vector<std::vector<Row>> streams(kAltup, std::vector<Row>(seq));
  for (int64_t t = 0; t < seq; ++t) {
    streams[0][t] = embeds[t];
    const double target = magnitude(embeds[t]);
    for (int i = 1; i < kAltup; ++i) {
      Row p = apply(file_tensor(file, "model.altup_projections." +
                                          std::to_string(i - 1) + ".weight"),
                    embeds[t]);
      double mean = 0.0;
      for (double v : p) mean += v * v;
      mean /= static_cast<double>(p.size());
      const double actual =
          std::sqrt(options.clamp ? std::max(mean, 1e-5) : mean);
      for (double& v : p) v = v * target / actual;
      streams[i][t] = p;
    }
  }

  // Источники общего KV: последний слой каждого вида до границы.
  const int first_shared = kLayers - kShared;
  std::vector<Row> stored_k[kLayers];
  std::vector<Row> stored_v[kLayers];

  for (int layer = 0; layer < kLayers; ++layer) {
    const bool full = (layer + 1) % 5 == 0;
    const bool shared = options.share_kv && layer >= first_shared;
    const double theta = full ? 1000000.0 : 10000.0;

    // AltUp predict.
    const Tensor router_weight =
        file_tensor(file, name(layer, "altup.router_norm.weight"));
    const auto modalities = [&](const Row& x) {
      Row routed = rms(x, &router_weight);
      for (double& v : routed) v *= 1.0 / kD;
      Row out =
          apply(file_tensor(file, name(layer, "altup.modality_router.weight")),
                routed);
      for (double& v : out) v = std::tanh(v);
      return out;
    };
    std::vector<std::vector<Row>> predictions(kAltup, std::vector<Row>(seq));
    for (int64_t t = 0; t < seq; ++t) {
      const Row modal = modalities(streams[0][t]);
      const Row flat =
          apply(file_tensor(file, name(layer, "altup.prediction_coefs.weight")),
                modal);
      for (int p = 0; p < kAltup; ++p) {
        Row sum(kD, 0.0);
        for (int q = 0; q < kAltup; ++q)
          for (int k = 0; k < kD; ++k)
            sum[k] += streams[q][t][k] * flat[p * kAltup + q];
        predictions[p][t] = add(sum, streams[p][t]);
      }
    }

    // Внимание.
    const Tensor input_norm =
        file_tensor(file, name(layer, "input_layernorm.weight"));
    std::vector<Row> normed(seq), laurel(seq);
    for (int64_t t = 0; t < seq; ++t) {
      normed[t] = rms(predictions[0][t], &input_norm);
      const Row left =
          apply(file_tensor(file, name(layer, "laurel.linear_left.weight")),
                normed[t]);
      const Tensor lnorm =
          file_tensor(file, name(layer, "laurel.post_laurel_norm.weight"));
      laurel[t] = add(
          normed[t],
          rms(apply(
                  file_tensor(file, name(layer, "laurel.linear_right.weight")),
                  left),
              &lnorm));
    }
    const Tensor q_norm =
        file_tensor(file, name(layer, "self_attn.q_norm.weight"));
    const Tensor k_norm =
        file_tensor(file, name(layer, "self_attn.k_norm.weight"));
    const auto rotate = [&](Row* head, int64_t position) {
      const int half = kHeadDim / 2;
      for (int i = 0; i < half; ++i) {
        const double frequency = std::pow(theta, -2.0 * i / kHeadDim);
        const double angle = position * frequency;
        const double a = (*head)[i];
        const double b = (*head)[i + half];
        (*head)[i] = a * std::cos(angle) - b * std::sin(angle);
        (*head)[i + half] = b * std::cos(angle) + a * std::sin(angle);
      }
    };
    std::vector<Row>* keys = &stored_k[layer];
    std::vector<Row>* values = &stored_v[layer];
    if (!shared) {
      keys->assign(seq, Row());
      values->assign(seq, Row());
      for (int64_t t = 0; t < seq; ++t) {
        Row k =
            rms(apply(file_tensor(file, name(layer, "self_attn.k_proj.weight")),
                      normed[t]),
                &k_norm);
        rotate(&k, t);
        (*keys)[t] = k;
        (*values)[t] =
            rms(apply(file_tensor(file, name(layer, "self_attn.v_proj.weight")),
                      normed[t]),
                nullptr);
      }
    } else {
      // Слой берёт KV последнего слоя того же вида до границы.
      int source = first_shared - 1;
      while (((source + 1) % 5 == 0) != full) --source;
      keys = &stored_k[source];
      values = &stored_v[source];
    }
    std::vector<Row> attended(seq);
    for (int64_t t = 0; t < seq; ++t) {
      Row context(kHeads * kHeadDim, 0.0);
      const Row all_queries = apply(
          file_tensor(file, name(layer, "self_attn.q_proj.weight")), normed[t]);
      for (int h = 0; h < kHeads; ++h) {
        Row query = rms(Row(all_queries.begin() + h * kHeadDim,
                            all_queries.begin() + (h + 1) * kHeadDim),
                        &q_norm);
        rotate(&query, t);
        std::vector<double> score;
        std::vector<int64_t> where;
        for (int64_t s = 0; s <= t; ++s) {
          if (!full && s <= t - kWindow) continue;
          double dot = 0.0;
          for (int i = 0; i < kHeadDim; ++i) dot += query[i] * (*keys)[s][i];
          score.push_back(dot);  // масштаб — единица
          where.push_back(s);
        }
        double top = score[0];
        for (double v : score) top = std::max(top, v);
        double sum = 0.0;
        for (double& v : score) sum += (v = std::exp(v - top));
        for (std::size_t n = 0; n < where.size(); ++n)
          for (int i = 0; i < kHeadDim; ++i)
            context[h * kHeadDim + i] +=
                score[n] / sum * (*values)[where[n]][i];
      }
      attended[t] = apply(
          file_tensor(file, name(layer, "self_attn.o_proj.weight")), context);
    }

    // Остальная часть слоя.
    std::vector<std::vector<Row>> corrected(kAltup, std::vector<Row>(seq));
    for (int64_t t = 0; t < seq; ++t) {
      const Tensor post_attention =
          file_tensor(file, name(layer, "post_attention_layernorm.weight"));
      Row gated = add(predictions[0][t], rms(attended[t], &post_attention));
      Row attention_laurel = add(gated, laurel[t]);
      for (double& v : attention_laurel) v /= std::sqrt(2.0);

      const Tensor pre_ff =
          file_tensor(file, name(layer, "pre_feedforward_layernorm.weight"));
      const Row ff_in = rms(attention_laurel, &pre_ff);
      Row gate =
          apply(file_tensor(file, name(layer, "mlp.gate_proj.weight")), ff_in);
      const double sparsity = options.sparse ? kSparsity[layer] : 0.0;
      if (sparsity > 0.0) {
        // Гауссов порог: среднее + std * квантиль (константы выписаны: 0.95 ->
        // 1.6448536269514722, 0.5 -> 0).
        const double multiplier = sparsity == 0.95 ? 1.6448536269514722 : 0.0;
        double mean = 0.0;
        for (double v : gate) mean += v;
        mean /= static_cast<double>(gate.size());
        double var = 0.0;
        for (double v : gate) var += (v - mean) * (v - mean);
        var /= static_cast<double>(gate.size());
        const double cutoff = mean + std::sqrt(var) * multiplier;
        for (double& v : gate) v = std::max(v - cutoff, 0.0);
      }
      const Row up =
          apply(file_tensor(file, name(layer, "mlp.up_proj.weight")), ff_in);
      Row inner(gate.size());
      for (std::size_t i = 0; i < gate.size(); ++i)
        inner[i] = gelu_tanh(gate[i]) * up[i];
      const Tensor post_ff =
          file_tensor(file, name(layer, "post_feedforward_layernorm.weight"));
      const Row ff = rms(
          apply(file_tensor(file, name(layer, "mlp.down_proj.weight")), inner),
          &post_ff);
      const Row out = add(attention_laurel, ff);

      // AltUp correct.
      const Row modal = modalities(out);
      const Row coefficients =
          apply(file_tensor(file, name(layer, "altup.correction_coefs.weight")),
                modal);
      Row innovation(kD);
      for (int k = 0; k < kD; ++k)
        innovation[k] = out[k] - predictions[0][t][k];
      for (int p = 0; p < kAltup; ++p) {
        Row c(kD);
        for (int k = 0; k < kD; ++k)
          c[k] = innovation[k] * (coefficients[p] + 1.0) + predictions[p][t][k];
        corrected[p][t] = c;
      }
      Row first = corrected[0][t];
      const Tensor scale =
          file_tensor(file, name(layer, "altup.correct_output_scale"));
      for (int k = 0; k < kD; ++k) first[k] *= scale(k);
      Row gate_in = apply(
          file_tensor(file, name(layer, "per_layer_input_gate.weight")), first);
      for (int k = 0; k < kPerLayer; ++k)
        gate_in[k] = gelu_tanh(gate_in[k]) * per_layer[t][layer][k];
      const Tensor post_pl =
          file_tensor(file, name(layer, "post_per_layer_input_norm.weight"));
      const Row extra = rms(
          apply(file_tensor(file, name(layer, "per_layer_projection.weight")),
                gate_in),
          &post_pl);
      for (int p = 1; p < kAltup; ++p)
        corrected[p][t] = add(corrected[p][t], extra);
    }
    streams = corrected;
  }

  std::vector<Row> logits(seq, Row(kVocab));
  const Tensor final_norm = file_tensor(file, "model.norm.weight");
  for (int64_t t = 0; t < seq; ++t) {
    const double target = magnitude(streams[0][t]);
    Row total = streams[0][t];
    for (int i = 1; i < kAltup; ++i) {
      Row p = apply(file_tensor(file, "model.altup_unembed_projections." +
                                          std::to_string(i - 1) + ".weight"),
                    streams[i][t]);
      double mean = 0.0;
      for (double v : p) mean += v * v;
      mean /= static_cast<double>(p.size());
      const double actual =
          std::sqrt(options.clamp ? std::max(mean, 1e-5) : mean);
      for (double& v : p) v = v * target / actual;
      total = add(total, p);
    }
    for (double& v : total) v /= static_cast<double>(kAltup);
    const Row h = rms(total, &final_norm);
    for (int v = 0; v < kVocab; ++v) {
      double sum = 0.0;
      for (int k = 0; k < kD; ++k) sum += h[k] * embed(v, k);
      logits[t][v] = 30.0 * std::tanh(sum / 30.0);
    }
  }
  return logits;
}

}  // namespace

// ---------------------------------------------------------------------------

LLM_TEST(Gemma3n, ReluAndClampMinHaveTorchDerivatives) {
  const Tensor x =
      Tensor::from_values(llm::Shape({5}), {-2.0f, -0.0f, 0.0f, 1e-5f, 3.0f});
  const Var relu_in = Var::leaf(x.clone(), true, "x");
  const Var relu_out = llm::autograd::relu(relu_in);
  llm::autograd::sum_all(relu_out).backward();
  const float expected_relu[5] = {0, 0, 0, 1e-5f, 3};
  const float expected_grad[5] = {0, 0, 0, 1, 1};  // в нуле производная нуль
  for (int i = 0; i < 5; ++i) {
    LLM_CHECK(relu_out.value()(i) == expected_relu[i]);
    LLM_CHECK(relu_in.grad()(i) == expected_grad[i]);
  }
  // clamp_min: граница включена, как у torch.clamp(min=...).
  const Tensor y =
      Tensor::from_values(llm::Shape({4}), {-1.0f, 1e-5f, 2e-5f, 5.0f});
  const Var clamp_in = Var::leaf(y.clone(), true, "y");
  const Var clamp_out = llm::autograd::clamp_min(clamp_in, 1e-5f);
  llm::autograd::sum_all(clamp_out).backward();
  const float expected_clamp[4] = {1e-5f, 1e-5f, 2e-5f, 5.0f};
  const float expected_clamp_grad[4] = {0, 1, 1, 1};
  for (int i = 0; i < 4; ++i) {
    LLM_CHECK(clamp_out.value()(i) == expected_clamp[i]);
    LLM_CHECK(clamp_in.grad()(i) == expected_clamp_grad[i]);
  }
}

LLM_TEST(Gemma3n, ConfigIsReadWithClassDefaultsAndRefusals) {
  const HfConfig wrapped =
      llm::serialize::parse_hf_config(wrapper_config(), "g3n", 64);
  LLM_CHECK(wrapped.vision_wrapper);
  const ModelConfig& m = wrapped.model;
  LLM_CHECK_EQ(m.n_layers, static_cast<int64_t>(kLayers));
  LLM_CHECK_EQ(m.d_model, static_cast<int64_t>(kD));
  LLM_CHECK_EQ(m.head_dim(), static_cast<int64_t>(kHeadDim));
  LLM_CHECK_EQ(m.altup_inputs, static_cast<int64_t>(kAltup));
  LLM_CHECK_EQ(m.laurel_rank, static_cast<int64_t>(kLaurel));
  LLM_CHECK_EQ(m.per_layer_dim, static_cast<int64_t>(kPerLayer));
  LLM_CHECK_EQ(m.per_layer_vocab, static_cast<int64_t>(kVocabPerLayer));
  LLM_CHECK_EQ(m.kv_shared_layers, static_cast<int64_t>(kShared));
  LLM_CHECK_EQ(m.sliding_window, static_cast<int64_t>(kWindow));
  LLM_CHECK_EQ(m.sliding_window_period, static_cast<int64_t>(5));
  LLM_CHECK(m.rope_theta == 1000000.0f && m.rope_local_theta == 10000.0f);
  LLM_CHECK(m.final_logit_softcap == 30.0f && m.query_pre_attn_scalar == 1.0f);
  LLM_CHECK(m.altup_correct_scale && m.value_norm && m.qk_norm &&
            m.sandwich_norm && !m.zero_centered_norm && m.scale_embeddings &&
            m.tie_embeddings);
  LLM_CHECK_EQ(m.ffn_hidden_layers.size(), static_cast<std::size_t>(kLayers));
  LLM_CHECK_EQ(m.layer_ffn_hidden(2), static_cast<int64_t>(16));
  LLM_CHECK(m.layer_activation_sparsity(0) == 0.95f);
  LLM_CHECK(m.layer_activation_sparsity(3) == 0.0f);
  // Слои с окном и без; общий KV и его источники.
  LLM_CHECK(m.layer_window(3) == kWindow && m.layer_window(4) == 0);
  LLM_CHECK(!m.layer_shares_kv(4) && m.layer_shares_kv(5));
  LLM_CHECK_EQ(m.kv_source_layer(5), static_cast<int64_t>(3));
  LLM_CHECK_EQ(m.kv_source_layer(8), static_cast<int64_t>(3));
  LLM_CHECK_EQ(m.kv_source_layer(9), static_cast<int64_t>(4));

  // Тот же текст без обёртки читается так же.
  const HfConfig plain =
      llm::serialize::parse_hf_config(text_config(), "g3n_text", 64);
  LLM_CHECK(!plain.vision_wrapper);
  LLM_CHECK(plain.model == wrapped.model);

  // Умолчания класса (35 слоёв, пять потоков... нет, четыре) без полей.
  const HfConfig bare = llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma3n_text\"}", "bare", 64);
  LLM_CHECK_EQ(bare.model.n_layers, static_cast<int64_t>(35));
  LLM_CHECK_EQ(bare.model.vocab_size, static_cast<int64_t>(262400));
  LLM_CHECK_EQ(bare.model.altup_inputs, static_cast<int64_t>(4));
  LLM_CHECK_EQ(bare.model.kv_shared_layers, static_cast<int64_t>(15));
  LLM_CHECK_EQ(bare.model.ffn_hidden, static_cast<int64_t>(16384));
  LLM_CHECK(bare.model.ffn_hidden_layers.empty());
  // Умолчание разреженности: первые десять слоёв 0.95.
  LLM_CHECK(bare.model.layer_activation_sparsity(9) == 0.95f &&
            bare.model.layer_activation_sparsity(10) == 0.0f);
  LLM_CHECK_EQ(bare.model.head_dim(), static_cast<int64_t>(256));

  // Равномерный список ширин записывается числом; нулевая разреженность —
  // пустым списком.
  const HfConfig uniform = llm::serialize::parse_hf_config(
      text_config({{"intermediate_size", "[12,12,12,12,12,12,12,12,12,12]"},
                   {"activation_sparsity_pattern", "0.0"}}),
      "uniform", 64);
  LLM_CHECK(uniform.model.ffn_hidden_layers.empty());
  LLM_CHECK_EQ(uniform.model.ffn_hidden, static_cast<int64_t>(12));
  LLM_CHECK(uniform.model.activation_sparsity.empty());

  // Отказы.
  const auto refused = [](const std::string& key, const std::string& value) {
    LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
        text_config({{key, value}}), "bad", 64));
  };
  refused("mystery_field", "1");
  refused("hidden_activation", "\"relu\"");
  refused("attention_bias", "true");
  refused("altup_active_idx", "1");
  refused("rope_scaling", "{\"rope_type\":\"linear\",\"factor\":2.0}");
  refused("rope_parameters",
          "{\"full_attention\":{\"rope_type\":\"linear\",\"factor\":2.0}}");
  refused("layer_types",
          "[\"full_attention\",\"sliding_attention\",\"sliding_attention\","
          "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\","
          "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\","
          "\"sliding_attention\"]");
  refused("intermediate_size", "[12,12]");
  refused("activation_sparsity_pattern", "[0.5,0.5]");
  refused("num_kv_shared_layers", "10");  // слоёв нет: все общие
  refused("laurel_rank", "0");
  refused("attention_dropout", "0.1");
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma3n\"}", "no text", 64));
  LLM_EXPECT_THROWS(llm::serialize::parse_hf_config(
      "{\"model_type\":\"gemma3n\",\"text_config\":" + text_config() +
          ",\"surprise\":1}",
      "sibling", 64));
}

LLM_TEST(Gemma3n, FileGivesTheSameLogitsAsTheIndependentReference) {
  const HfConfig config =
      llm::serialize::parse_hf_config(wrapper_config(), "g3n", 64);
  const std::vector<NamedTensor> plain = gemma3n_file("");

  // Файл Gemma3nForConditionalGeneration: текст под model.language_model.,
  // рядом башни и эмбеддеры мультимодальных токенов.
  std::vector<NamedTensor> file;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    NamedTensor item = plain[i];
    item.name = "model.language_model." + item.name.substr(6);
    file.push_back(item);
  }
  for (const char* extra :
       {"model.vision_tower.conv.weight", "model.audio_tower.layer.weight",
        "model.embed_vision.embedding.weight",
        "model.embed_audio.embedding.weight"}) {
    NamedTensor item;
    item.name = extra;
    item.value = Tensor::zeros(llm::Shape({2, 2}));
    file.push_back(item);
  }
  const std::string path = "/tmp/llm_gemma3n.safetensors";
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);

  llm::nn::Model model(config.model, 5);
  const llm::serialize::HfImportReport report =
      llm::serialize::import_hf_weights(loaded, config, &model);
  // Не прочитано: ключи, значения и нормировка ключа у пяти слоёв с общим KV.
  LLM_CHECK_EQ(report.unused.size(), static_cast<std::size_t>(kShared * 3));
  for (std::size_t i = 0; i < report.unused.size(); ++i) {
    const std::string& name = report.unused[i];
    LLM_CHECK_MSG(name.find("k_proj") != std::string::npos ||
                      name.find("v_proj") != std::string::npos ||
                      name.find("k_norm") != std::string::npos,
                  "не прочитано лишнее: " << name);
  }
  LLM_CHECK_EQ(report.vision_skipped, static_cast<int64_t>(4));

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
  std::printf("  Gemma 3n против эталона: расхождение %.3g при размахе %.3g\n",
              worst, signal);
  LLM_CHECK_MSG(signal > 0.05, "логиты слишком малы для проверки");
  LLM_CHECK_MSG(worst < 2e-5, "расхождение с эталоном " << worst);

  // Стражи от пустоты: без общего KV, без разреженности, с изменённым
  // порогом эталон заметно другой — проверка различает эти устройства.
  const auto gap = [&](const ReferenceOptions& options) {
    const std::vector<Row> other = reference_model(plain, ids, options);
    double largest = 0.0;
    for (int t = 0; t < 10; ++t)
      for (int v = 0; v < kVocab; ++v)
        largest = std::max(largest, std::fabs(other[t][v] - expected[t][v]));
    return largest;
  };
  ReferenceOptions no_sharing;
  no_sharing.share_kv = false;
  ReferenceOptions no_sparsity;
  no_sparsity.sparse = false;
  const double sharing_gap = gap(no_sharing);
  const double sparsity_gap = gap(no_sparsity);
  std::printf("  чувствительность: общий KV %.3g, разреженность %.3g\n",
              sharing_gap, sparsity_gap);
  LLM_CHECK_MSG(sharing_gap > 20.0 * worst && sharing_gap > 1e-3,
                "общий KV не виден в эталоне: " << sharing_gap);
  LLM_CHECK_MSG(sparsity_gap > 20.0 * worst && sparsity_gap > 1e-3,
                "разреженность не видна в эталоне: " << sparsity_gap);

  // Проекции потоков с очень малой величиной: среднее квадратов ниже 1e-5, и
  // нижняя граница действует (без неё деление на малое число даёт другое).
  {
    std::vector<NamedTensor> tiny = plain;
    std::vector<NamedTensor> tiny_file = file;
    for (std::size_t i = 0; i < tiny.size(); ++i) {
      if (tiny[i].name == "model.altup_projections.0.weight" ||
          tiny[i].name == "model.altup_unembed_projections.1.weight") {
        for (int64_t k = 0; k < tiny[i].value.numel(); ++k) {
          tiny[i].value.data()[k] *= 1e-4f;
          tiny_file[i].value.data()[k] *= 1e-4f;
        }
      }
    }
    const std::string tiny_path = "/tmp/llm_gemma3n_tiny.safetensors";
    llm::serialize::write_safetensors(tiny_path, tiny_file);
    const llm::serialize::SafeTensors tiny_loaded =
        llm::serialize::SafeTensors::load(tiny_path);
    llm::nn::Model tiny_model(config.model, 5);
    llm::serialize::import_hf_weights(tiny_loaded, config, &tiny_model);
    const Var tiny_logits = tiny_model.forward(ids, 1, 10);
    const std::vector<Row> tiny_expected =
        reference_model(tiny, ids, ReferenceOptions());
    ReferenceOptions no_clamp;
    no_clamp.clamp = false;
    const std::vector<Row> tiny_unclamped =
        reference_model(tiny, ids, no_clamp);
    double tiny_worst = 0.0;
    double tiny_gap = 0.0;
    for (int t = 0; t < 10; ++t) {
      for (int v = 0; v < kVocab; ++v) {
        tiny_worst = std::max(
            tiny_worst,
            std::fabs(tiny_logits.value()(0, t, v) - tiny_expected[t][v]));
        tiny_gap = std::max(
            tiny_gap, std::fabs(tiny_unclamped[t][v] - tiny_expected[t][v]));
      }
    }
    std::printf(
        "  малые проекции потоков: расхождение %.3g, граница меняет %.3g\n",
        tiny_worst, tiny_gap);
    LLM_CHECK_MSG(tiny_worst < 8e-5, "малые проекции: " << tiny_worst);
    LLM_CHECK_MSG(tiny_gap > 20.0 * tiny_worst && tiny_gap > 1e-3,
                  "нижняя граница величины не видна: " << tiny_gap);
    std::remove(tiny_path.c_str());
  }

  // Запись в эту раскладку отказывает.
  LLM_EXPECT_THROWS(llm::serialize::export_hf_weights(&model));
  LLM_EXPECT_THROWS(llm::serialize::hf_config_json(config.model));
  std::remove(path.c_str());
}

LLM_TEST(Gemma3n, CacheMatchesFullRecomputeBitExactly) {
  const HfConfig config =
      llm::serialize::parse_hf_config(text_config(), "g3n", 64);
  llm::nn::Model model(config.model, 77);
  // Веса покрупнее начальных: иначе логиты почти нулевые, и сравнение слабое.
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  std::uint64_t seed = 400;
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_norm = params[i].name.find("norm") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_norm ? 0.6f : -0.4f, is_norm ? 1.4f : 0.4f);
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
  llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(config.model, 1);
  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15, 2, 14, 0, 6};
  int64_t compared = 0;
  for (int64_t t = 0; t < static_cast<int64_t>(ids.size()); ++t) {
    const std::vector<int32_t> one(1, ids[static_cast<std::size_t>(t)]);
    const Var cached = model.forward_last(one, 1, 1, t, &cache);
    const std::vector<int32_t> prefix(ids.begin(),
                                      ids.begin() + static_cast<long>(t) + 1);
    const Var full = model.forward_last(prefix, 1, t + 1, 0, nullptr);
    for (int64_t token = 0; token < config.model.vocab_size; ++token) {
      LLM_CHECK_MSG(cached.value()(0, token) == full.value()(0, token),
                    "кэш разошёлся с пересчётом на шаге " << t);
      ++compared;
    }
  }
  LLM_CHECK_EQ(compared,
               static_cast<int64_t>(ids.size()) * config.model.vocab_size);
}

LLM_TEST(Gemma3n, ParameterCountMatchesConfig) {
  const HfConfig config =
      llm::serialize::parse_hf_config(text_config(), "g3n", 64);
  llm::nn::Model model(config.model, 78);
  LLM_CHECK_EQ(model.parameter_count(), config.model.parameter_count());

  // Каждая из добавок входит в счёт.
  ModelConfig other = config.model;
  other.kv_shared_layers = 0;
  other.validate();
  llm::nn::Model unshared(other, 78);
  LLM_CHECK_EQ(unshared.parameter_count(), other.parameter_count());
  LLM_CHECK(other.parameter_count() > config.model.parameter_count());
  other = config.model;
  other.ffn_hidden_layers.clear();
  other.ffn_hidden = 20;
  other.validate();
  llm::nn::Model uniform(other, 78);
  LLM_CHECK_EQ(uniform.parameter_count(), other.parameter_count());
}

LLM_TEST(Gemma3n, GradientsMatchNumerical) {
  // Без разреженности: порог relu — излом, и конечная разность через него
  // даёт ошибку, не связанную с обратным проходом (на слоях с разреженностью
  // она достигала десятков процентов). Сама разреженность проверяется ниже
  // отдельным тестом.
  const HfConfig config = llm::serialize::parse_hf_config(
      wrapper_config({{"activation_sparsity_pattern", "0.0"}}), "g3n", 64);
  const std::vector<NamedTensor> plain = gemma3n_file("");
  std::vector<NamedTensor> file;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    NamedTensor item = plain[i];
    item.name = "model.language_model." + item.name.substr(6);
    file.push_back(item);
  }
  const std::string path = "/tmp/llm_gemma3n_grad.safetensors";
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::nn::Model model(config.model, 5);
  llm::serialize::import_hf_weights(loaded, config, &model);

  const std::vector<int32_t> ids = {3, 7, 1, 13, 5, 15};
  const Tensor weights =
      random_tensor(llm::Shape({1, 6, kVocab}), 4242, -1.0f, 1.0f);
  const auto loss = [&]() {
    return llm::autograd::sum_all(
        llm::autograd::mul(model.forward(ids, 1, 6), Var::constant(weights)));
  };
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  double overall = 0.0;
  int checked = 0;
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
    // нет во входе, и ключи слоёв без общего KV, и т. п.), нулевые целиком.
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
      // Шум самого метода: каждое из двух значений потери округлено до float
      // (относительная ошибка 6e-8), и их разность делится на 2h. У параметров
      // с малым градиентом именно он, а не обратный проход, определяет ошибку.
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
  }
  std::printf(
      "  Gemma 3n, градиенты: наибольшая ошибка %.3g шумов метода на %d "
      "параметрах\n",
      overall, checked);
  LLM_CHECK_MSG(checked > 40, "проверено слишком мало параметров: " << checked);
  std::remove(path.c_str());
}

LLM_TEST(Gemma3n, SparseFeedForwardMatchesReferenceAndGradient) {
  // Один FFN с разреженностью 0.95: обнуляется всё ниже среднее + 1.645 * std.
  // Эталон в double, с квантилем, выписанным здесь (1.6448536269514722).
  ModelConfig config;
  config.d_model = 6;
  config.ffn = llm::nn::FfnKind::kGeGlu;
  config.ffn_hidden = 24;
  llm::Rng rng(11);
  llm::nn::Mlp dense(config, &rng, 0, llm::nn::WeightStorage::kFloat, 0.0f);
  llm::Rng rng2(11);
  llm::nn::Mlp sparse(config, &rng2, 0, llm::nn::WeightStorage::kFloat, 0.95f);
  // Те же веса (одинаковое зерно), разные пороги.
  std::vector<llm::nn::NamedParameter> dense_params;
  dense.collect("m", &dense_params);
  std::vector<llm::nn::NamedParameter> sparse_params;
  sparse.collect("m", &sparse_params);
  std::uint64_t seed = 31;
  for (std::size_t i = 0; i < dense_params.size(); ++i) {
    const Tensor fresh = random_tensor(dense_params[i].value->value().shape(),
                                       ++seed, -1.0f, 1.0f);
    for (int64_t k = 0; k < fresh.numel(); ++k) {
      dense_params[i].value->value().data()[k] = fresh.data()[k];
      sparse_params[i].value->value().data()[k] = fresh.data()[k];
    }
  }
  const Tensor input = random_tensor(llm::Shape({1, 3, 6}), 77, -1.0f, 1.0f);
  const Var out = sparse.forward(Var::constant(input));
  const Var full = dense.forward(Var::constant(input));

  const Tensor gate = sparse_params[0].value->value();
  const Tensor up = sparse_params[1].value->value();
  const Tensor down = sparse_params[2].value->value();
  LLM_CHECK(sparse_params[0].name == "m.gate.weight");
  double worst = 0.0;
  double difference = 0.0;
  int kept = 0;
  for (int t = 0; t < 3; ++t) {
    Row g(24, 0.0), u(24, 0.0);
    for (int j = 0; j < 24; ++j)
      for (int k = 0; k < 6; ++k) {
        g[j] += input(0, t, k) * gate(k, j);
        u[j] += input(0, t, k) * up(k, j);
      }
    double mean = 0.0;
    for (double v : g) mean += v;
    mean /= 24.0;
    double var = 0.0;
    for (double v : g) var += (v - mean) * (v - mean);
    const double cutoff = mean + std::sqrt(var / 24.0) * 1.6448536269514722;
    Row inner(24);
    for (int j = 0; j < 24; ++j) {
      const double gated = std::max(g[j] - cutoff, 0.0);
      if (gated > 0.0) ++kept;
      inner[j] = gelu_tanh(gated) * u[j];
    }
    for (int k = 0; k < 6; ++k) {
      double sum = 0.0;
      for (int j = 0; j < 24; ++j) sum += inner[j] * down(j, k);
      worst = std::max(worst, std::fabs(sum - out.value()(0, t, k)));
      difference = std::max(
          difference, std::fabs(static_cast<double>(full.value()(0, t, k)) -
                                out.value()(0, t, k)));
    }
  }
  std::printf("  разреженный FFN против эталона: %.3g, оставлено %d из 72\n",
              worst, kept);
  LLM_CHECK_MSG(worst < 2e-7, "расхождение с эталоном " << worst);
  // Страж от пустоты: порог действительно оставляет немногое и меняет выход.
  LLM_CHECK_MSG(kept > 0 && kept < 20, "осталось " << kept << " из 72");
  LLM_CHECK_MSG(difference > 50.0 * worst && difference > 1e-3,
                "порог не меняет выход: " << difference);

  // Градиент по входу и по весам вентиля: центральная разность с малым шагом,
  // чтобы реже попадать на излом.
  const auto fn = [&](const std::vector<Var>& v) {
    return llm::testing::weighted_sum(sparse.forward(v[0]), 5);
  };
  const llm::testing::GradCheckResult check =
      llm::testing::gradcheck(fn, {input}, 1e-3f, 4e-4);
  std::printf("  разреженный FFN, градиент по входу: %.3g\n", check.max_error);
  LLM_CHECK_MSG(check.ok, check.detail);
}

LLM_TEST(Gemma3n, ConfigIsValidatedComparedAndSerialized) {
  const ModelConfig config =
      llm::serialize::parse_hf_config(text_config(), "g3n", 64).model;

  ModelConfig bad = config;
  bad.laurel_rank = 0;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.altup_inputs = 1;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.kv_shared_layers = kLayers;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.value_norm = false;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.activation_sparsity[0] = 1.0f;
  LLM_EXPECT_THROWS(bad.validate());
  bad = config;
  bad.ffn_hidden_layers[3] = 0;
  LLM_EXPECT_THROWS(bad.validate());
  // Без AltUp поля Gemma 3n бессмысленны.
  bad = config;
  bad.altup_inputs = 0;
  LLM_EXPECT_THROWS(bad.validate());
  ModelConfig plain;
  plain.kv_shared_layers = 1;
  LLM_EXPECT_THROWS(plain.validate());
  plain = ModelConfig();
  plain.per_layer_dim = 4;
  LLM_EXPECT_THROWS(plain.validate());

  // Каждое поле участвует в сравнении.
  ModelConfig other = config;
  other.altup_correct_scale = false;
  LLM_CHECK(!(other == config));
  other = config;
  other.laurel_rank = 4;
  LLM_CHECK(!(other == config));
  other = config;
  other.per_layer_dim = 8;
  LLM_CHECK(!(other == config));
  other = config;
  other.per_layer_vocab = 13;
  LLM_CHECK(!(other == config));
  other = config;
  other.kv_shared_layers = 4;
  LLM_CHECK(!(other == config));
  other = config;
  other.activation_sparsity[4] = 0.5f;
  LLM_CHECK(!(other == config));
  other = config;
  other.ffn_hidden_layers[4] = 20;
  LLM_CHECK(!(other == config));
  other = config;
  other.altup_inputs = 3;
  LLM_CHECK(!(other == config));
  LLM_CHECK(config ==
            llm::serialize::parse_hf_config(text_config(), "g3n", 64).model);

  const std::string text = config.to_string();
  for (const char* part :
       {"altup=4", "laurel=3", "per_layer=4x12", "kv_shared=5"}) {
    LLM_CHECK_MSG(text.find(part) != std::string::npos,
                  "в описании " << text << " нет «" << part << "»");
  }

  // Чекпоинт переносит поля и веса.
  llm::nn::Model model(config, 79);
  const std::string path = "/tmp/llm_gemma3n.llmw";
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

LLM_TEST(Gemma3n, TowerRowsReplaceEmbeddingsBeforePerLayerInputs) {
  const HfConfig config =
      llm::serialize::parse_hf_config(text_config(), "g3n", 64);
  llm::nn::Model model(config.model, 77);
  std::vector<llm::nn::NamedParameter> params = model.parameters();
  std::uint64_t seed = 500;
  for (std::size_t i = 0; i < params.size(); ++i) {
    Tensor& value = params[i].value->value();
    const bool is_norm = params[i].name.find("norm") != std::string::npos;
    const Tensor fresh = random_tensor(
        value.shape(), ++seed, is_norm ? 0.6f : -0.4f, is_norm ? 1.4f : 0.4f);
    for (int64_t k = 0; k < value.numel(); ++k)
      value.data()[k] = fresh.data()[k];
  }
  const llm::autograd::NoGradGuard no_grad;
  // Заглушка — токен 14 (вне словаря входов по слоям из 12 — строка нуль, как у
  // токена 0). Если признак на её месте равен эмбеддингу токена 0, выход
  // обязан совпасть с выходом на токене 0 побитово: подстановка идёт до
  // входов по слоям и потоков AltUp, и строка нуль у обоих одна.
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

  // Другие признаки — другой выход, причём не только в самих позициях, а и
  // дальше (причинность вперёд), но не раньше первой подмены.
  llm::nn::ImageFeatures other = same;
  other.features =
      Var::constant(random_tensor(llm::Shape({2, kD}), 91, -1.0f, 1.0f));
  const Tensor changed =
      model.forward_with_images(with_placeholder, 1, 6, other)
          .value()
          .contiguous();
  const int64_t vocab = config.model.vocab_size;
  float before = 0.0f, after = 0.0f;
  for (int64_t k = 0; k < vocab; ++k) {
    before = std::max(before, std::fabs(changed.data()[k] - want.data()[k]));
    after = std::max(after, std::fabs(changed.data()[5 * vocab + k] -
                                      want.data()[5 * vocab + k]));
  }
  LLM_CHECK_EQ(before, 0.0f);  // позиция 0 стоит раньше подмены
  LLM_CHECK_GT(after, 1e-4f);

  // Отказы: блоки и префикс Gemma 3 здесь не применяются, форма, повтор.
  llm::nn::ImageFeatures bad = same;
  bad.bidirectional_blocks = true;
  LLM_EXPECT_THROWS(model.forward_with_images(with_placeholder, 1, 6, bad));
  bad = same;
  bad.positions = {1, 1};
  LLM_EXPECT_THROWS(model.forward_with_images(with_placeholder, 1, 6, bad));
  bad = same;
  bad.positions = {1, 9};
  LLM_EXPECT_THROWS(model.forward_with_images(with_placeholder, 1, 6, bad));
  bad = same;
  bad.features = Var::constant(Tensor::zeros(llm::Shape({3, kD})));
  LLM_EXPECT_THROWS(model.forward_with_images(with_placeholder, 1, 6, bad));
}

LLM_TEST(Gemma3n, MultimodalInputAssemblyFollowsTheirOrder) {
  // Малые словари: зрение с 20 (5 токенов), звук с 25 (5 токенов), текст до 30;
  // заглушки — 21 (изображение) и 26 (звук); eoi — 20 (в словаре зрения),
  // eoa — 25 (в словаре звука).
  llm::nn::Gemma3nTokens tokens;
  tokens.image = 21;
  tokens.audio = 26;
  tokens.text_vocab = 30;
  tokens.audio_soft_tokens = 6;
  tokens.vision_offset = 20;
  tokens.audio_offset = 25;

  llm::nn::MobileNetV5Config vc;
  vc.image_size = 16;
  vc.stem_channels = 8;
  for (int i = 0; i < 4; ++i)
    vc.stages.push_back(
        llm::nn::MobileNetV5Config::parse_block("er_r1_k3_s2_e2_c8"));
  vc.msfa_channels = 16;
  vc.msfa_resolution = 1;
  vc.text_hidden = kD;
  vc.vocab_size = 5;
  vc.vocab_offset = 20;
  llm::nn::MobileNetV5Encoder vision(vc, 3);
  llm::nn::Gemma3nAudioConfig ac;
  ac.vocab_size = 5;
  ac.vocab_offset = 25;
  ac.hidden_size = 16;
  ac.conf_num_attention_heads = 2;
  ac.conf_num_hidden_layers = 1;
  ac.input_feat_size = 8;
  ac.sscp_channels[0] = 4;
  ac.sscp_channels[1] = 3;
  ac.text_hidden = kD;
  llm::nn::Gemma3nAudioEncoder audio(ac, 4);
  const llm::autograd::NoGradGuard no_grad;

  // Два места изображения, 3 места звука-признаков... звука 6 мест (лимит).
  const std::vector<int32_t> ids = {1,  20, 21, 21, 2,  25, 26,
                                    26, 26, 26, 26, 26, 3};
  const Tensor image_rows = random_tensor(llm::Shape({2, kD}), 41, -1.0f, 1.0f);
  const Tensor audio_rows = random_tensor(llm::Shape({4, kD}), 42, -1.0f, 1.0f);
  const Var image_features = Var::constant(image_rows);
  const Var audio_features = Var::constant(audio_rows);
  const std::vector<char> invalid = {0, 0, 1, 0};
  llm::nn::Gemma3nMedia media;
  media.vision = &vision;
  media.image_features = &image_features;
  media.audio = &audio;
  media.audio_features = &audio_features;
  media.audio_invalid = &invalid;
  const llm::nn::ImageFeatures out =
      llm::nn::gemma3n_multimodal_features(ids, tokens, media, kD);

  // Что положено по их порядку, собрано здесь вручную по позициям.
  const Tensor eoi = vision.embed_hard({0}).value().contiguous();
  const Tensor eoa = audio.embed_hard({0}).value().contiguous();
  // Заполнитель — жёсткий токен text_vocab - 1 = 29 -> 4 в словаре звука.
  const Tensor pad = audio.embed_hard({4}).value().contiguous();
  const Tensor features = out.features.value().contiguous();
  LLM_CHECK_EQ(features.dim(0), static_cast<int64_t>(out.positions.size()));
  std::map<int32_t, std::vector<float>> got;
  for (std::size_t r = 0; r < out.positions.size(); ++r) {
    LLM_CHECK(got.find(out.positions[r]) == got.end());
    got[out.positions[r]] = std::vector<float>(features.data() + r * kD,
                                               features.data() + (r + 1) * kD);
  }
  // Каждая подставленная позиция — это токен-заглушка или токен словаря
  // модальности, и только они.
  std::size_t expected = 0;
  for (std::size_t i = 0; i < ids.size(); ++i)
    if (ids[i] >= 20) ++expected;
  LLM_CHECK_EQ(got.size(), expected);
  const auto row_of = [&](const Tensor& t, int64_t r) {
    return std::vector<float>(t.data() + r * kD, t.data() + (r + 1) * kD);
  };
  LLM_CHECK(got[1] == row_of(eoi, 0));  // eoi: жёсткий путь зрения
  LLM_CHECK(got[2] == row_of(image_rows, 0));  // первое место изображения
  LLM_CHECK(got[3] == row_of(image_rows, 1));
  LLM_CHECK(got[5] == row_of(eoa, 0));  // eoa: жёсткий путь звука
  LLM_CHECK(got[6] == row_of(audio_rows, 0));
  LLM_CHECK(got[7] == row_of(audio_rows, 1));
  LLM_CHECK(got[8] == row_of(pad, 0));  // кадр-заполнитель
  LLM_CHECK(got[9] == row_of(audio_rows, 3));
  LLM_CHECK(got[10] == row_of(pad, 0));  // дополнение до лимита
  LLM_CHECK(got[11] == row_of(pad, 0));
  LLM_CHECK(got.find(0) == got.end() && got.find(4) == got.end() &&
            got.find(12) == got.end());

  // Отказы: число мест и признаков, токены без проектора, лишние признаки.
  llm::nn::Gemma3nMedia none;
  LLM_EXPECT_THROWS(
      llm::nn::gemma3n_multimodal_features(ids, tokens, none, kD));
  llm::nn::Gemma3nMedia text_only;
  const std::vector<int32_t> plain = {1, 2, 3};
  LLM_CHECK_EQ(
      llm::nn::gemma3n_multimodal_features(plain, tokens, text_only, kD)
          .positions.size(),
      static_cast<std::size_t>(0));
  LLM_EXPECT_THROWS(
      llm::nn::gemma3n_multimodal_features(plain, tokens, media, kD));
  llm::nn::Gemma3nMedia short_audio = media;
  const Var one_row =
      Var::constant(random_tensor(llm::Shape({3, kD}), 43, -1.0f, 1.0f));
  const std::vector<char> one_invalid = {0, 0, 0};
  short_audio.audio_features = &one_row;
  short_audio.audio_invalid = &one_invalid;
  // 3 кадра + 3 строки дополнения = 6 мест: подходит.
  LLM_CHECK_EQ(
      llm::nn::gemma3n_multimodal_features(ids, tokens, short_audio, kD)
          .positions.size(),
      expected);
  // 5 кадров + одна строка дополнения: граница «лимит минус один».
  llm::nn::Gemma3nMedia five = media;
  const Var five_rows =
      Var::constant(random_tensor(llm::Shape({5, kD}), 44, -1.0f, 1.0f));
  const std::vector<char> five_invalid = {0, 0, 0, 0, 0};
  five.audio_features = &five_rows;
  five.audio_invalid = &five_invalid;
  const llm::nn::ImageFeatures five_out =
      llm::nn::gemma3n_multimodal_features(ids, tokens, five, kD);
  LLM_CHECK_EQ(five_out.positions.size(), expected);
  {
    const Tensor f = five_out.features.value().contiguous();
    std::map<int32_t, int64_t> at;
    for (std::size_t r = 0; r < five_out.positions.size(); ++r)
      at[five_out.positions[r]] = static_cast<int64_t>(r);
    for (int64_t c = 0; c < kD; ++c)
      LLM_CHECK(f.data()[at[11] * kD + c] == pad.data()[c]);
    for (int64_t c = 0; c < kD; ++c)
      LLM_CHECK(f.data()[at[10] * kD + c] ==
                five_rows.value().contiguous().data()[4 * kD + c]);
  }
  llm::nn::Gemma3nTokens fewer = tokens;
  fewer.audio_soft_tokens = 5;  // мест 6, признаков 5
  LLM_EXPECT_THROWS(
      llm::nn::gemma3n_multimodal_features(ids, fewer, media, kD));
  llm::nn::Gemma3nMedia no_vision = media;
  no_vision.vision = nullptr;
  LLM_EXPECT_THROWS(
      llm::nn::gemma3n_multimodal_features(ids, tokens, no_vision, kD));
}
