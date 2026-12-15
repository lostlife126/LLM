#include "nn/embedding.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "autograd/node.h"
#include "core/check.h"
#include "ops/fast_exp.h"
#include "serialize/json.h"
#include "serialize/safetensors.h"

namespace llm {
namespace nn {

namespace {

std::string read_text(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  LLM_CHECK_MSG(file.good(), "не удалось открыть " << path);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

std::string last_part(const std::string& dotted) {
  const std::size_t dot = dotted.rfind('.');
  return dot == std::string::npos ? dotted : dotted.substr(dot + 1);
}

EmbeddingStep read_pooling(const std::string& directory) {
  const serialize::JsonDocument doc =
      serialize::JsonDocument::parse(read_text(directory + "/config.json"));
  const serialize::JsonValue root = doc.root();
  const auto flag = [&](const char* name) {
    const serialize::JsonValue v = root.find(name);
    return v.defined() && v.boolean();
  };
  int modes = 0;
  EmbeddingStep step;
  step.kind = EmbeddingStep::kPooling;
  if (flag("pooling_mode_mean_tokens")) {
    ++modes;
    step.pooling = PoolingMode::kMean;
  }
  if (flag("pooling_mode_mean_sqrt_len_tokens")) {
    ++modes;
    step.pooling = PoolingMode::kMeanSqrtLen;
  }
  if (flag("pooling_mode_cls_token")) {
    ++modes;
    step.pooling = PoolingMode::kCls;
  }
  if (flag("pooling_mode_max_tokens")) {
    ++modes;
    step.pooling = PoolingMode::kMax;
  }
  LLM_CHECK_MSG(!flag("pooling_mode_weightedmean_tokens") &&
                    !flag("pooling_mode_lasttoken"),
                directory << ": режимы weightedmean и lasttoken не "
                             "реализованы");
  LLM_CHECK_MSG(modes == 1, directory << ": включено режимов пулинга " << modes
                                      << ", а мы читаем ровно один (как "
                                         "склеиваются несколько, не читали)");
  return step;
}

EmbeddingStep read_dense(const std::string& directory) {
  const serialize::JsonDocument doc =
      serialize::JsonDocument::parse(read_text(directory + "/config.json"));
  const serialize::JsonValue root = doc.root();
  const std::string activation =
      last_part(root.field("activation_function").text());
  LLM_CHECK_MSG(activation == "Identity" || activation == "Tanh",
                directory << ": активация " << activation
                          << " не поддержана (только Identity и Tanh)");
  const int64_t in = root.field("in_features").integer();
  const int64_t out = root.field("out_features").integer();
  const bool bias = root.field("bias").boolean();
  const serialize::SafeTensors file =
      serialize::SafeTensors::load(directory + "/model.safetensors");
  LLM_CHECK_MSG(file.has("linear.weight"),
                directory << ": нет тензора linear.weight");
  const Tensor w = file.read("linear.weight").contiguous();
  LLM_CHECK_MSG(w.rank() == 2 && w.dim(0) == out && w.dim(1) == in,
                directory << ": linear.weight " << w.shape() << ", ждали ("
                          << out << ", " << in << ")");
  EmbeddingStep step;
  step.kind = EmbeddingStep::kDense;
  step.tanh_activation = activation == "Tanh";
  step.weight = Tensor::uninitialized(Shape({in, out}));
  for (int64_t o = 0; o < out; ++o)
    for (int64_t i = 0; i < in; ++i)
      step.weight.data()[i * out + o] = w.data()[o * in + i];
  if (bias) {
    LLM_CHECK_MSG(file.has("linear.bias"), directory << ": нет linear.bias");
    step.bias = file.read("linear.bias").contiguous();
    LLM_CHECK_MSG(step.bias.numel() == out, directory << ": linear.bias");
  }
  return step;
}

}  // namespace

EmbeddingPipeline::EmbeddingPipeline(const std::vector<EmbeddingStep>& steps)
    : steps_(steps) {
  LLM_CHECK_MSG(!steps_.empty() && steps_[0].kind == EmbeddingStep::kPooling,
                "после энкодера должен идти пулинг");
  for (std::size_t i = 1; i < steps_.size(); ++i) {
    LLM_CHECK_MSG(steps_[i].kind != EmbeddingStep::kPooling,
                  "пулинг может быть только один и первым");
  }
}

EmbeddingPipeline EmbeddingPipeline::read(const std::string& directory) {
  const serialize::JsonDocument doc =
      serialize::JsonDocument::parse(read_text(directory + "/modules.json"));
  const serialize::JsonValue modules = doc.root();
  LLM_CHECK_MSG(modules.is_array() && modules.size() >= 2,
                directory << "/modules.json: ждали список модулей");
  std::vector<EmbeddingStep> steps;
  for (std::size_t i = 0; i < modules.size(); ++i) {
    const serialize::JsonValue module = modules.at(i);
    const std::string type = last_part(module.field("type").text());
    const std::string path = module.field("path").text();
    if (i == 0) {
      LLM_CHECK_MSG(type == "Transformer" && path.empty(),
                    directory << ": первым модулем ждали Transformer");
      continue;
    }
    const std::string sub = directory + "/" + path;
    if (type == "Pooling") {
      steps.push_back(read_pooling(sub));
    } else if (type == "Dense") {
      steps.push_back(read_dense(sub));
    } else if (type == "Normalize") {
      EmbeddingStep step;
      step.kind = EmbeddingStep::kNormalize;
      steps.push_back(step);
    } else {
      LLM_CHECK_MSG(false, directory << ": модуль " << type << " не поддержан");
    }
  }
  return EmbeddingPipeline(steps);
}

std::vector<float> EmbeddingPipeline::apply(const Tensor& hidden) const {
  LLM_CHECK_MSG(hidden.rank() == 2, "скрытые состояния "
                                        << hidden.shape()
                                        << ": ждали (длина, ширина)");
  const Tensor dense = hidden.contiguous();
  const int64_t length = dense.dim(0);
  const int64_t width = dense.dim(1);
  std::vector<float> vector;
  for (std::size_t s = 0; s < steps_.size(); ++s) {
    const EmbeddingStep& step = steps_[s];
    if (step.kind == EmbeddingStep::kPooling) {
      vector.assign(static_cast<std::size_t>(width), 0.0f);
      for (int64_t k = 0; k < width; ++k) {
        float acc = step.pooling == PoolingMode::kMax ? -1e9f : 0.0f;
        if (step.pooling == PoolingMode::kCls) {
          acc = dense.data()[k];
        } else {
          for (int64_t t = 0; t < length; ++t) {
            const float v = dense.data()[t * width + k];
            acc =
                step.pooling == PoolingMode::kMax ? std::max(acc, v) : acc + v;
          }
        }
        if (step.pooling == PoolingMode::kMean) {
          acc /= std::max(static_cast<float>(length), 1e-9f);
        } else if (step.pooling == PoolingMode::kMeanSqrtLen) {
          acc /= std::sqrt(std::max(static_cast<float>(length), 1e-9f));
        }
        vector[static_cast<std::size_t>(k)] = acc;
      }
    } else if (step.kind == EmbeddingStep::kDense) {
      const int64_t in = step.weight.dim(0);
      const int64_t out = step.weight.dim(1);
      LLM_CHECK_MSG(
          static_cast<int64_t>(vector.size()) == in,
          "плотный слой ждёт " << in << " входов, а их " << vector.size());
      std::vector<float> next(static_cast<std::size_t>(out), 0.0f);
      for (int64_t o = 0; o < out; ++o) {
        float acc = step.bias.defined() ? step.bias.data()[o] : 0.0f;
        for (int64_t i = 0; i < in; ++i)
          acc += vector[static_cast<std::size_t>(i)] *
                 step.weight.data()[i * out + o];
        next[static_cast<std::size_t>(o)] = acc;
      }
      if (step.tanh_activation) {
        ops::tanh_array(next.data(), next.data(), out);
      }
      vector = next;
    } else {
      // F.normalize: x / max(||x||, 1e-12).
      float sum = 0.0f;
      for (float v : vector) sum += v * v;
      const float norm = std::max(std::sqrt(sum), 1e-12f);
      for (float& v : vector) v /= norm;
    }
  }
  return vector;
}

std::vector<float> EmbeddingPipeline::embed(
    const Model& encoder, const std::vector<int32_t>& ids) const {
  LLM_CHECK_MSG(encoder.config().bidirectional_attention,
                "энкодер эмбеддингов обязан быть двунаправленным "
                "(use_bidirectional_attention)");
  const int64_t length = static_cast<int64_t>(ids.size());
  LLM_CHECK_MSG(length >= 1, "пустая последовательность");
  const autograd::NoGradGuard no_grad;
  const Tensor hidden =
      encoder.hidden_states(ids, 1, length).value().contiguous();
  return apply(hidden.reshape(Shape({length, encoder.config().d_model})));
}

}  // namespace nn
}  // namespace llm
