#include "nn/siglip.h"

#include <cmath>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"

namespace llm {
namespace nn {

namespace {

using autograd::Var;

Var make_weight(const Shape& shape, Rng* rng, const char* name) {
  Tensor t = Tensor::uninitialized(shape);
  for (int64_t i = 0; i < t.numel(); ++i) {
    t.data()[i] = rng->normal(0.0f, 0.02f);
  }
  return Var::leaf(t, true, name);
}
Var make_zeros(int64_t n, const char* name) {
  return Var::leaf(Tensor::zeros(Shape({n})), true, name);
}
Var make_ones(int64_t n, const char* name) {
  Tensor t = Tensor::zeros(Shape({n}));
  for (int64_t i = 0; i < n; ++i) t.data()[i] = 1.0f;
  return Var::leaf(t, true, name);
}
Var affine(const Var& x, const Var& w, const Var& b) {
  return autograd::add(autograd::matmul(x, w), b);
}

}  // namespace

int64_t SiglipConfig::tokens_per_side() const {
  return static_cast<int64_t>(
      std::llround(std::sqrt(static_cast<double>(mm_tokens_per_image))));
}

void SiglipConfig::validate() const {
  LLM_CHECK_MSG(hidden_size >= 1 && intermediate_size >= 1 && num_layers >= 1 &&
                    num_heads >= 1 && channels >= 1 && image_size >= 1 &&
                    patch_size >= 1 && text_hidden >= 1 &&
                    mm_tokens_per_image >= 1,
                "размеры башни SigLIP должны быть положительными");
  LLM_CHECK_MSG(hidden_size % num_heads == 0,
                "hidden_size " << hidden_size << " не делится на число голов "
                               << num_heads);
  LLM_CHECK_MSG(image_size % patch_size == 0,
                "image_size " << image_size << " не делится на patch_size "
                              << patch_size);
  LLM_CHECK_MSG(!linear_projector || mm_tokens_per_image == patches(),
                "у линейного проектора токенов столько же, сколько патчей ("
                    << patches() << "), а не " << mm_tokens_per_image);
  const int64_t side = tokens_per_side();
  LLM_CHECK_MSG(side * side == mm_tokens_per_image,
                "mm_tokens_per_image " << mm_tokens_per_image << " не квадрат");
  LLM_CHECK_MSG(side <= grid() && grid() % side == 0,
                "сетка патчей " << grid() << " не делится на сторону " << side
                                << " токенов: окно усреднения должно "
                                   "быть целым");
  LLM_CHECK_MSG(image_mean.size() == static_cast<std::size_t>(channels) &&
                    image_std.size() == static_cast<std::size_t>(channels),
                "image_mean и image_std — по числу каналов");
  for (std::size_t i = 0; i < image_std.size(); ++i) {
    LLM_CHECK_MSG(image_std[i] > 0.0f, "image_std должен быть положительным");
  }
  LLM_CHECK_MSG(layer_norm_eps > 0.0, "layer_norm_eps " << layer_norm_eps);
}

SiglipEncoder::SiglipEncoder(const SiglipConfig& config, uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t e = config_.hidden_size;
  patch_weight_ = make_weight(Shape({config_.patch_dim(), e}), &rng, "patch");
  patch_bias_ = make_zeros(e, "patch.bias");
  position_ = make_weight(Shape({config_.patches(), e}), &rng, "position");
  for (int64_t i = 0; i < config_.num_layers; ++i) {
    SiglipLayer l;
    l.norm1_weight = make_ones(e, "norm1.weight");
    l.norm1_bias = make_zeros(e, "norm1.bias");
    l.q_weight = make_weight(Shape({e, e}), &rng, "q.weight");
    l.q_bias = make_zeros(e, "q.bias");
    l.k_weight = make_weight(Shape({e, e}), &rng, "k.weight");
    l.k_bias = make_zeros(e, "k.bias");
    l.v_weight = make_weight(Shape({e, e}), &rng, "v.weight");
    l.v_bias = make_zeros(e, "v.bias");
    l.out_weight = make_weight(Shape({e, e}), &rng, "out.weight");
    l.out_bias = make_zeros(e, "out.bias");
    l.norm2_weight = make_ones(e, "norm2.weight");
    l.norm2_bias = make_zeros(e, "norm2.bias");
    l.fc1_weight =
        make_weight(Shape({e, config_.intermediate_size}), &rng, "fc1.weight");
    l.fc1_bias = make_zeros(config_.intermediate_size, "fc1.bias");
    l.fc2_weight =
        make_weight(Shape({config_.intermediate_size, e}), &rng, "fc2.weight");
    l.fc2_bias = make_zeros(e, "fc2.bias");
    layers_.push_back(l);
  }
  post_weight_ = make_ones(e, "post.weight");
  post_bias_ = make_zeros(e, "post.bias");
  // Проектор: у transformers проекция стартует нулями (torch.zeros), вес
  // нормировки — нулями ((1 + 0)). Нулевая проекция делает башню на старте
  // «слепой»; для проверок веса всё равно задаются, а случайная инициализация
  // не вредит.
  projection_ =
      make_weight(Shape({e, config_.text_hidden}), &rng, "projection");
  soft_norm_ = make_zeros(e, "soft_norm");
  if (config_.linear_projector) {
    projection_bias_ = make_zeros(config_.text_hidden, "projection_bias");
  }
}

std::vector<VisionParameter> SiglipEncoder::tower_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value,
                       bool transpose = false, bool flatten = false) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    p.flatten = flatten;
    out.push_back(p);
  };
  // Conv2d (E, C, P, P): сводится в (E, C*P*P) и транспонируется, как Conv3d
  // у Qwen.
  add("embeddings.patch_embedding.weight", &patch_weight_, true, true);
  add("embeddings.patch_embedding.bias", &patch_bias_);
  add("embeddings.position_embedding.weight", &position_);
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const std::string p = "encoder.layers." + std::to_string(i) + ".";
    SiglipLayer& l = layers_[i];
    add(p + "layer_norm1.weight", &l.norm1_weight);
    add(p + "layer_norm1.bias", &l.norm1_bias);
    add(p + "self_attn.q_proj.weight", &l.q_weight, true);
    add(p + "self_attn.q_proj.bias", &l.q_bias);
    add(p + "self_attn.k_proj.weight", &l.k_weight, true);
    add(p + "self_attn.k_proj.bias", &l.k_bias);
    add(p + "self_attn.v_proj.weight", &l.v_weight, true);
    add(p + "self_attn.v_proj.bias", &l.v_bias);
    add(p + "self_attn.out_proj.weight", &l.out_weight, true);
    add(p + "self_attn.out_proj.bias", &l.out_bias);
    add(p + "layer_norm2.weight", &l.norm2_weight);
    add(p + "layer_norm2.bias", &l.norm2_bias);
    add(p + "mlp.fc1.weight", &l.fc1_weight, true);
    add(p + "mlp.fc1.bias", &l.fc1_bias);
    add(p + "mlp.fc2.weight", &l.fc2_weight, true);
    add(p + "mlp.fc2.bias", &l.fc2_bias);
  }
  add("post_layernorm.weight", &post_weight_);
  add("post_layernorm.bias", &post_bias_);
  return out;
}

std::vector<VisionParameter> SiglipEncoder::projector_parameters() {
  std::vector<VisionParameter> out;
  if (config_.linear_projector) {
    VisionParameter weight;
    weight.name = "linear.weight";
    weight.value = &projection_;
    weight.transpose = true;  // в файле (выход, вход), как у nn.Linear
    out.push_back(weight);
    VisionParameter bias;
    bias.name = "linear.bias";
    bias.value = &projection_bias_;
    out.push_back(bias);
    return out;
  }
  VisionParameter projection;
  projection.name = "mm_input_projection_weight";
  projection.value = &projection_;  // уже (hidden башни, hidden текста)
  out.push_back(projection);
  VisionParameter norm;
  norm.name = "mm_soft_emb_norm.weight";
  norm.value = &soft_norm_;
  out.push_back(norm);
  return out;
}

Var SiglipEncoder::encode(const Tensor& patches, int64_t images) const {
  const int64_t n = config_.patches();
  const int64_t e = config_.hidden_size;
  const int64_t heads = config_.num_heads;
  const int64_t d = e / heads;
  LLM_CHECK_MSG(images >= 1 && patches.rank() == 2 &&
                    patches.dim(0) == images * n &&
                    patches.dim(1) == config_.patch_dim(),
                "патчи " << patches.shape() << ", ждали (" << images * n << ", "
                         << config_.patch_dim() << ")");
  Var x = affine(Var::constant(patches), patch_weight_, patch_bias_);
  // Позиция патча — его номер в картинке; у каждой картинки те же строки.
  std::vector<int32_t> ids(static_cast<std::size_t>(images * n));
  for (int64_t i = 0; i < images * n; ++i) {
    ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(i % n);
  }
  x = autograd::add(x, autograd::embedding(position_, ids));

  const float eps = static_cast<float>(config_.layer_norm_eps);
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  for (std::size_t li = 0; li < layers_.size(); ++li) {
    const SiglipLayer& l = layers_[li];
    const Var h = autograd::layer_norm(x, l.norm1_weight, l.norm1_bias, eps);
    const auto heads_of = [&](const Var& w, const Var& b) {
      return autograd::reshape(affine(h, w, b), Shape({images * n, heads, d}));
    };
    const Var q = heads_of(l.q_weight, l.q_bias);
    const Var k = heads_of(l.k_weight, l.k_bias);
    const Var v = heads_of(l.v_weight, l.v_bias);
    std::vector<Var> outputs;
    for (int64_t image = 0; image < images; ++image) {
      // Картинки внимания друг друга не видят: у transformers это отдельные
      // элементы батча.
      const auto head_major = [&](const Var& t) {
        return autograd::permute(autograd::slice(t, 0, image * n, n),
                                 {1, 0, 2});
      };
      const Var scores = autograd::mul_scalar(
          autograd::matmul(head_major(q),
                           autograd::transpose(head_major(k), 1, 2)),
          scale);
      const Var mixed =
          autograd::matmul(autograd::softmax(scores), head_major(v));
      outputs.push_back(autograd::reshape(autograd::permute(mixed, {1, 0, 2}),
                                          Shape({n, e})));
    }
    const Var attended =
        outputs.size() == 1 ? outputs[0] : autograd::cat(outputs, 0);
    x = autograd::add(x, affine(attended, l.out_weight, l.out_bias));
    const Var m = autograd::layer_norm(x, l.norm2_weight, l.norm2_bias, eps);
    const Var hidden = affine(m, l.fc1_weight, l.fc1_bias);
    Var activated;
    switch (config_.activation) {
      case VisionActivation::kQuickGelu:
        activated = autograd::mul(
            hidden, autograd::sigmoid(autograd::mul_scalar(hidden, 1.702f)));
        break;
      case VisionActivation::kGelu:
        activated = autograd::gelu_exact(hidden);
        break;
      case VisionActivation::kGeluTanh:
        activated = autograd::gelu(hidden);
        break;
      case VisionActivation::kSilu:
        activated = autograd::silu(hidden);
        break;
    }
    x = autograd::add(x, affine(activated, l.fc2_weight, l.fc2_bias));
  }
  return autograd::layer_norm(x, post_weight_, post_bias_, eps);
}

Var SiglipEncoder::project(const Var& hidden, int64_t images) const {
  if (config_.linear_projector) {
    LLM_CHECK_MSG(hidden.shape().rank() == 2 &&
                      hidden.shape().dim(0) == images * config_.patches() &&
                      hidden.shape().dim(1) == config_.hidden_size,
                  "выход башни " << hidden.shape() << ", ждали ("
                                 << images * config_.patches() << ", "
                                 << config_.hidden_size << ")");
    return affine(hidden, projection_, projection_bias_);
  }
  const int64_t g = config_.grid();
  const int64_t side = config_.tokens_per_side();
  const int64_t k = config_.pool_kernel();
  const int64_t e = config_.hidden_size;
  LLM_CHECK_MSG(hidden.shape().rank() == 2 &&
                    hidden.shape().dim(0) == images * g * g &&
                    hidden.shape().dim(1) == e,
                "выход башни " << hidden.shape() << ", ждали ("
                               << images * g * g << ", " << e << ")");
  // AvgPool2d(k, k) по сетке g x g: сумма окна, делённая на k * k. Строка
  // патча (r, c) картинки i лежит на i * g * g + r * g + c.
  const Var grid =
      autograd::reshape(hidden, Shape({images, side, k, side, k, e}));
  const Var pooled = autograd::mul_scalar(
      autograd::sum(grid, {2, 4}, false),
      1.0f / static_cast<float>(k * k));  // (images, side, side, e)
  const Var flat = autograd::reshape(pooled, Shape({images * side * side, e}));
  // Gemma3RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + вес); eps башни.
  const Var normed = autograd::rms_norm(
      flat, soft_norm_, static_cast<float>(config_.layer_norm_eps), true);
  return autograd::matmul(normed, projection_);
}

Tensor siglip_patchify(const Tensor& pixels, const SiglipConfig& config) {
  config.validate();
  LLM_CHECK_MSG(pixels.rank() == 3 && pixels.dim(0) == config.channels &&
                    pixels.dim(1) == config.image_size &&
                    pixels.dim(2) == config.image_size,
                "изображение " << pixels.shape() << ": ждали ("
                               << config.channels << ", " << config.image_size
                               << ", " << config.image_size
                               << "), уже нужного размера");
  const int64_t g = config.grid();
  const int64_t p = config.patch_size;
  const Tensor dense = pixels.contiguous();
  Tensor out = Tensor::uninitialized(Shape({g * g, config.patch_dim()}));
  int64_t row = 0;
  for (int64_t gy = 0; gy < g; ++gy) {
    for (int64_t gx = 0; gx < g; ++gx) {
      float* dst = out.data() + row * config.patch_dim();
      for (int64_t c = 0; c < config.channels; ++c) {
        for (int64_t py = 0; py < p; ++py) {
          for (int64_t px = 0; px < p; ++px) {
            const float value =
                dense.data()[(c * config.image_size + gy * p + py) *
                                 config.image_size +
                             gx * p + px] *
                (1.0f / 255.0f);
            *dst++ = (value - config.image_mean[static_cast<std::size_t>(c)]) /
                     config.image_std[static_cast<std::size_t>(c)];
          }
        }
      }
      ++row;
    }
  }
  return out;
}

std::vector<int32_t> placeholder_positions(const std::vector<int32_t>& ids,
                                           int64_t token_id) {
  std::vector<int32_t> out;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == token_id) {
      out.push_back(static_cast<int32_t>(i));
    }
  }
  return out;
}

}  // namespace nn
}  // namespace llm
