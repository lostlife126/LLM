// Зрительная башня Gemma 4. Эталон написан на double и циклах по тексту
// modeling_gemma4.py над тензорами в ИХ раскладке (матрицы «выход, вход»,
// поворот rotate_half по половинам головы), проносит заполнители насквозь
// (их строки идут по всем блокам, маскируются только как ключи и обнуляются в
// пулере) — поэтому совпадение с ним проверяет и сами блоки, и перевод весов,
// и то, что мы заполнители не считаем.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "autograd/ops.h"
#include "gradcheck.h"
#include "nn/gemma4_vision.h"
#include "serialize/hf_import.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::Tensor;
using llm::autograd::Var;
using llm::nn::Gemma4VisionConfig;
using llm::nn::Gemma4VisionEncoder;
using llm::serialize::NamedTensor;
using llm::testing::random_tensor;

typedef std::vector<double> Row;

// Плоский доступ к элементу (у Tensor его нет): тензоры здесь плотные.
double at(const Tensor& t, int64_t i) { return t.data()[i]; }

Gemma4VisionConfig small_config() {
  Gemma4VisionConfig c;
  c.hidden_size = 16;
  c.intermediate_size = 24;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 8;
  c.patch_size = 2;
  c.pooling_kernel_size = 2;
  c.position_embedding_size = 12;
  c.use_clipped_linears = true;
  c.standardize = true;
  c.text_hidden = 10;
  return c;
}

const int kHidden = 16;

// Файл башни в их раскладке. Границы ограничения — скаляры (нуль осей): так
// лежат буферы. clip — задать конечные границы (иначе -inf / +inf).
std::vector<NamedTensor> tower_file(const Gemma4VisionConfig& c, bool clip) {
  std::uint64_t seed = 31000;
  std::vector<NamedTensor> out;
  const auto add = [&](const std::string& name, const llm::Shape& shape,
                       float low, float high) {
    NamedTensor t;
    t.name = name;
    t.value = random_tensor(shape, ++seed, low, high);
    out.push_back(t);
  };
  const auto scalar = [&](const std::string& name, float value) {
    NamedTensor t;
    t.name = name;
    t.value = Tensor::full(llm::Shape(), value);
    out.push_back(t);
  };
  const std::string v = "model.vision_tower.";
  const int64_t e = c.hidden_size;
  const int64_t hd = c.head_dim;
  add(v + "patch_embedder.input_proj.weight", llm::Shape({e, c.patch_dim()}),
      -0.6f, 0.6f);
  add(v + "patch_embedder.position_embedding_table",
      llm::Shape({2, c.position_embedding_size, e}), -0.5f, 0.5f);
  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = v + "encoder.layers." + std::to_string(l) + ".";
    const auto linear = [&](const std::string& name, int64_t out_dim,
                            int64_t in_dim) {
      add(p + name + ".linear.weight", llm::Shape({out_dim, in_dim}), -0.5f,
          0.5f);
      if (c.use_clipped_linears) {
        const float inf = std::numeric_limits<float>::infinity();
        scalar(p + name + ".input_min", clip ? -2.5f : -inf);
        scalar(p + name + ".input_max", clip ? 2.5f : inf);
        scalar(p + name + ".output_min", clip ? -1.5f : -inf);
        scalar(p + name + ".output_max", clip ? 1.5f : inf);
      }
    };
    linear("self_attn.q_proj", c.num_attention_heads * hd, e);
    linear("self_attn.k_proj", c.num_key_value_heads * hd, e);
    linear("self_attn.v_proj", c.num_key_value_heads * hd, e);
    linear("self_attn.o_proj", e, c.num_attention_heads * hd);
    add(p + "self_attn.q_norm.weight", llm::Shape({hd}), 0.6f, 1.4f);
    add(p + "self_attn.k_norm.weight", llm::Shape({hd}), 0.6f, 1.4f);
    linear("mlp.gate_proj", c.intermediate_size, e);
    linear("mlp.up_proj", c.intermediate_size, e);
    linear("mlp.down_proj", e, c.intermediate_size);
    for (const char* n :
         {"input_layernorm", "post_attention_layernorm",
          "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
      add(p + n + ".weight", llm::Shape({e}), 0.6f, 1.4f);
    }
  }
  if (c.standardize) {
    add(v + "std_bias", llm::Shape({e}), -0.5f, 0.5f);
    add(v + "std_scale", llm::Shape({e}), 0.5f, 1.5f);
  }
  add("model.embed_vision.embedding_projection.weight",
      llm::Shape({c.text_hidden, e}), -0.5f, 0.5f);
  return out;
}

Tensor get(const std::vector<NamedTensor>& file, const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name == name) return file[i].value;
  LLM_CHECK_MSG(false, "в файле нет " << name);
  return file[0].value;
}

bool has(const std::vector<NamedTensor>& file, const std::string& name) {
  for (std::size_t i = 0; i < file.size(); ++i)
    if (file[i].name == name) return true;
  return false;
}

Row mat(const Tensor& w, const Row& x) {
  Row out(static_cast<std::size_t>(w.dim(0)), 0.0);
  for (int64_t i = 0; i < w.dim(0); ++i)
    for (int64_t j = 0; j < w.dim(1); ++j)
      out[i] += at(w, i * w.dim(1) + j) * x[j];
  return out;
}

// Gemma4ClippableLinear.
Row clipped(const std::vector<NamedTensor>& file, const std::string& base,
            const Row& x, bool use) {
  Row in = x;
  const bool has_bounds = has(file, base + ".input_min");
  if (use && has_bounds) {
    const double lo = at(get(file, base + ".input_min"), 0);
    const double hi = at(get(file, base + ".input_max"), 0);
    for (double& v : in) v = std::min(std::max(v, lo), hi);
  }
  Row out = mat(get(file, base + ".linear.weight"), in);
  if (use && has_bounds) {
    const double lo = at(get(file, base + ".output_min"), 0);
    const double hi = at(get(file, base + ".output_max"), 0);
    for (double& v : out) v = std::min(std::max(v, lo), hi);
  }
  return out;
}

Row rms(const Row& x, const Tensor* w) {
  double mean = 0.0;
  for (double v : x) mean += v * v;
  mean /= static_cast<double>(x.size());
  const double scale = std::pow(mean + 1e-6, -0.5);
  Row out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] =
        x[i] * scale * (w != nullptr ? at(*w, static_cast<int64_t>(i)) : 1.0);
  return out;
}

double gelu_tanh(double x) {
  return 0.5 * x *
         (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

struct Options {
  bool clip = true;
  bool rope = true;
  bool standardize = true;
  bool value_norm = true;
};

// Башня целиком, как она выписана у них: все N строк (с заполнителями) идут
// через блоки, заполнители — только как замаскированные ключи.
std::vector<Row> reference(const Gemma4VisionConfig& c,
                           const std::vector<NamedTensor>& file,
                           const Tensor& patches,
                           const std::vector<int32_t>& positions,
                           std::vector<int64_t>* cells, const Options& opt) {
  const int64_t total = patches.dim(0);
  const int64_t hd = c.head_dim;
  const int64_t heads = c.num_attention_heads;
  const int64_t kv = c.num_key_value_heads;
  const int64_t k = c.pooling_kernel_size;
  const std::string v = "model.vision_tower.";
  std::vector<char> padding(static_cast<std::size_t>(total), 0);
  for (int64_t i = 0; i < total; ++i)
    padding[i] = positions[2 * i] == -1 && positions[2 * i + 1] == -1;

  // Патч-эмбеддер.
  const Tensor table = get(file, v + "patch_embedder.position_embedding_table");
  std::vector<Row> x(total);
  for (int64_t i = 0; i < total; ++i) {
    Row pixels(c.patch_dim());
    for (int64_t j = 0; j < c.patch_dim(); ++j)
      pixels[j] = 2.0 * (at(patches, i * c.patch_dim() + j) - 0.5);
    x[i] = mat(get(file, v + "patch_embedder.input_proj.weight"), pixels);
    if (!padding[i]) {
      const int64_t px = std::max<int64_t>(positions[2 * i], 0);
      const int64_t py = std::max<int64_t>(positions[2 * i + 1], 0);
      for (int64_t j = 0; j < c.hidden_size; ++j)
        x[i][j] +=
            at(table,
               (0 * c.position_embedding_size + px) * c.hidden_size + j) +
            at(table, (1 * c.position_embedding_size + py) * c.hidden_size + j);
    }
  }

  // Поворот: cos/sin, склеенные [h, h, w, w], потом
  // apply_multidimensional_rope: голова режется на две половины, у каждой свой
  // rotate_half.
  const int64_t spatial = hd / 2;
  const auto rope = [&](const Row& head, int64_t row) {
    if (!opt.rope) return head;
    Row out(head.size());
    for (int part = 0; part < 2; ++part) {
      const double position = static_cast<double>(positions[2 * row + part]);
      for (int64_t j = 0; j < spatial / 2; ++j) {
        const double freq =
            1.0 / std::pow(static_cast<double>(c.rope_theta),
                           static_cast<double>(2 * j) / spatial);
        const double cs = std::cos(position * freq);
        const double sn = std::sin(position * freq);
        const double a = head[part * spatial + j];
        const double b = head[part * spatial + spatial / 2 + j];
        out[part * spatial + j] = a * cs - b * sn;
        out[part * spatial + spatial / 2 + j] = b * cs + a * sn;
      }
    }
    return out;
  };

  for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = v + "encoder.layers." + std::to_string(l) + ".";
    const Tensor in_norm = get(file, p + "input_layernorm.weight");
    const Tensor q_norm = get(file, p + "self_attn.q_norm.weight");
    const Tensor k_norm = get(file, p + "self_attn.k_norm.weight");
    std::vector<std::vector<Row>> q(total), kk(total), vv(total);
    for (int64_t i = 0; i < total; ++i) {
      const Row h = rms(x[i], &in_norm);
      const Row qa = clipped(file, p + "self_attn.q_proj", h, opt.clip);
      const Row ka = clipped(file, p + "self_attn.k_proj", h, opt.clip);
      const Row va = clipped(file, p + "self_attn.v_proj", h, opt.clip);
      for (int64_t g = 0; g < heads; ++g)
        q[i].push_back(rope(
            rms(Row(qa.begin() + g * hd, qa.begin() + (g + 1) * hd), &q_norm),
            i));
      for (int64_t g = 0; g < kv; ++g) {
        kk[i].push_back(rope(
            rms(Row(ka.begin() + g * hd, ka.begin() + (g + 1) * hd), &k_norm),
            i));
        const Row value(va.begin() + g * hd, va.begin() + (g + 1) * hd);
        vv[i].push_back(opt.value_norm ? rms(value, nullptr) : value);
      }
    }
    const Tensor post_attn = get(file, p + "post_attention_layernorm.weight");
    const Tensor pre_ff = get(file, p + "pre_feedforward_layernorm.weight");
    const Tensor post_ff = get(file, p + "post_feedforward_layernorm.weight");
    std::vector<Row> next(total);
    for (int64_t i = 0; i < total; ++i) {
      Row context(heads * hd, 0.0);
      for (int64_t g = 0; g < heads; ++g) {
        const int64_t group = g / (heads / kv);  // repeat_kv
        std::vector<double> score;
        std::vector<int64_t> where;
        for (int64_t s = 0; s < total; ++s) {
          if (padding[s]) continue;  // ключи-заполнители замаскированы
          double dot = 0.0;
          for (int64_t d = 0; d < hd; ++d) dot += q[i][g][d] * kk[s][group][d];
          score.push_back(dot);
          where.push_back(s);
        }
        double top = score[0];
        for (double sc : score) top = std::max(top, sc);
        double sum = 0.0;
        for (double& sc : score) sum += (sc = std::exp(sc - top));
        for (std::size_t n = 0; n < where.size(); ++n)
          for (int64_t d = 0; d < hd; ++d)
            context[g * hd + d] += score[n] / sum * vv[where[n]][group][d];
      }
      const Row attended = rms(
          clipped(file, p + "self_attn.o_proj", context, opt.clip), &post_attn);
      Row mid(c.hidden_size);
      for (int64_t j = 0; j < c.hidden_size; ++j)
        mid[j] = x[i][j] + attended[j];
      const Row m = rms(mid, &pre_ff);
      const Row gate = clipped(file, p + "mlp.gate_proj", m, opt.clip);
      const Row up = clipped(file, p + "mlp.up_proj", m, opt.clip);
      Row inner(gate.size());
      for (std::size_t j = 0; j < gate.size(); ++j)
        inner[j] = gelu_tanh(gate[j]) * up[j];
      const Row ff =
          rms(clipped(file, p + "mlp.down_proj", inner, opt.clip), &post_ff);
      next[i].resize(c.hidden_size);
      for (int64_t j = 0; j < c.hidden_size; ++j) next[i][j] = mid[j] + ff[j];
    }
    x = next;
  }

  // Пулер.
  for (int64_t i = 0; i < total; ++i)
    if (padding[i]) std::fill(x[i].begin(), x[i].end(), 0.0);
  std::vector<Row> out;
  std::vector<int64_t> kept;
  if (k == 1) {
    for (int64_t i = 0; i < total; ++i) {
      if (padding[i]) continue;
      out.push_back(x[i]);
      kept.push_back(i);
    }
  } else {
    const int64_t length = total / (k * k);
    int64_t max_x = 0;
    for (int64_t i = 0; i < total; ++i)
      max_x = std::max<int64_t>(max_x, std::max<int64_t>(positions[2 * i], 0));
    max_x += 1;
    std::vector<Row> pooled(length, Row(c.hidden_size, 0.0));
    std::vector<char> any(length, 0);
    for (int64_t i = 0; i < total; ++i) {
      const int64_t px = std::max<int64_t>(positions[2 * i], 0);
      const int64_t py = std::max<int64_t>(positions[2 * i + 1], 0);
      const int64_t cell = px / k + (max_x / k) * (py / k);
      any[cell] = 1;  // вес ненулевой и у заполнителей (с нулевым вкладом)
      for (int64_t j = 0; j < c.hidden_size; ++j)
        pooled[cell][j] += x[i][j] / static_cast<double>(k * k);
    }
    for (int64_t cell = 0; cell < length; ++cell) {
      if (!any[cell]) continue;
      out.push_back(pooled[cell]);
      kept.push_back(cell);
    }
  }
  for (Row& r : out) {
    for (double& value : r)
      value *= std::sqrt(static_cast<double>(c.hidden_size));
    if (c.standardize && opt.standardize) {
      const Tensor bias = get(file, v + "std_bias");
      const Tensor scale = get(file, v + "std_scale");
      for (int64_t j = 0; j < c.hidden_size; ++j)
        r[j] = (r[j] - at(bias, j)) * at(scale, j);
    }
  }
  if (cells != nullptr) *cells = kept;
  return out;
}

// Картинка из gx x gy патчей (порядок — по строкам), плюс pad заполнителей в
// конце: у них случайные пиксели и позиция (-1, -1).
void make_input(const Gemma4VisionConfig& c, int gx, int gy, int pad,
                std::uint64_t seed, Tensor* patches,
                std::vector<int32_t>* positions) {
  const int total = gx * gy + pad;
  *patches =
      random_tensor(llm::Shape({total, c.patch_dim()}), seed, 0.0f, 1.0f);
  positions->clear();
  for (int y = 0; y < gy; ++y)
    for (int x = 0; x < gx; ++x) {
      positions->push_back(x);
      positions->push_back(y);
    }
  for (int i = 0; i < pad; ++i) {
    positions->push_back(-1);
    positions->push_back(-1);
  }
}

void load(const std::vector<NamedTensor>& file, Gemma4VisionEncoder* encoder,
          const std::string& path) {
  llm::serialize::write_safetensors(path, file);
  const llm::serialize::SafeTensors loaded =
      llm::serialize::SafeTensors::load(path);
  llm::serialize::import_gemma4_vision_weights(loaded, encoder);
}

double largest_gap(const Tensor& got, const std::vector<Row>& want,
                   double* signal) {
  double worst = 0.0;
  *signal = 0.0;
  for (std::size_t r = 0; r < want.size(); ++r)
    for (std::size_t j = 0; j < want[r].size(); ++j) {
      worst = std::max(
          worst,
          std::fabs(at(got, static_cast<int64_t>(r * want[r].size() + j)) -
                    want[r][j]));
      *signal = std::max(*signal, std::fabs(want[r][j]));
    }
  return worst;
}

double reference_gap(const std::vector<Row>& a, const std::vector<Row>& b) {
  double worst = 0.0;
  for (std::size_t r = 0; r < std::min(a.size(), b.size()); ++r)
    for (std::size_t j = 0; j < a[r].size(); ++j)
      worst = std::max(worst, std::fabs(a[r][j] - b[r][j]));
  return worst;
}

}  // namespace

LLM_TEST(Gemma4Vision, MatchesIndependentReferenceWithPaddingAndClipping) {
  const Gemma4VisionConfig c = small_config();
  const std::vector<NamedTensor> file = tower_file(c, true);
  Gemma4VisionEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4v.safetensors");

  // 6 x 4 патчей и 8 заполнителей: 32 строки, 8 ячеек, настоящих 6.
  Tensor patches;
  std::vector<int32_t> positions;
  make_input(c, 6, 4, 8, 77, &patches, &positions);
  std::vector<int64_t> cells;
  const Var out = encoder.encode(patches, positions, &cells);
  std::vector<int64_t> want_cells;
  const std::vector<Row> want =
      reference(c, file, patches, positions, &want_cells, Options());
  LLM_CHECK_EQ(want.size(), static_cast<std::size_t>(6));
  LLM_CHECK(cells == want_cells);
  LLM_CHECK_EQ(out.shape(), llm::Shape({6, c.hidden_size}));
  double signal = 0.0;
  const double worst = largest_gap(out.value(), want, &signal);
  std::printf(
      "  башня Gemma 4 против эталона: расхождение %.3g при размахе %.3g\n",
      worst, signal);
  LLM_CHECK_MSG(signal > 0.5, "выход слишком мал для проверки");
  LLM_CHECK_MSG(worst < 5e-4 * signal, "расхождение с эталоном " << worst);

  // Стражи от пустоты: каждое устройство, выключенное в эталоне, заметно
  // меняет ответ.
  const struct {
    const char* what;
    Options options;
  } variants[4] = {{"границы ограничения", {false, true, true, true}},
                   {"поворот", {true, false, true, true}},
                   {"стандартизация", {true, true, false, true}},
                   {"нормировка значения", {true, true, true, false}}};
  for (int i = 0; i < 4; ++i) {
    const double gap = reference_gap(
        reference(c, file, patches, positions, nullptr, variants[i].options),
        want);
    std::printf("  чувствительность, %s: %.3g\n", variants[i].what, gap);
    LLM_CHECK_MSG(gap > 20.0 * worst && gap > 1e-2 * signal,
                  variants[i].what << " не видно в эталоне: " << gap);
  }
  std::remove("/tmp/llm_g4v.safetensors");
}

LLM_TEST(Gemma4Vision, PaddingPatchesDoNotChangeTheRealOnes) {
  const Gemma4VisionConfig c = small_config();
  const std::vector<NamedTensor> file = tower_file(c, true);
  Gemma4VisionEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4v_pad.safetensors");
  Tensor bare;
  std::vector<int32_t> bare_positions;
  make_input(c, 6, 4, 0, 78, &bare, &bare_positions);
  const Var plain = encoder.encode(bare, bare_positions);
  // Те же настоящие патчи, но с заполнителями разного содержимого.
  for (int pad : {4, 8, 12}) {
    Tensor padded;
    std::vector<int32_t> positions;
    make_input(c, 6, 4, pad, 78, &padded, &positions);
    // Настоящие строки те же, что в bare: перезапишем их.
    for (int64_t i = 0; i < bare.numel(); ++i)
      padded.data()[i] = bare.data()[i];
    const Var out = encoder.encode(padded, positions);
    LLM_CHECK_EQ(out.shape(), plain.shape());
    for (int64_t i = 0; i < out.value().numel(); ++i)
      LLM_CHECK_MSG(at(out.value(), i) == at(plain.value(), i),
                    "заполнители повлияли на настоящие патчи, pad = " << pad);
  }
  std::remove("/tmp/llm_g4v_pad.safetensors");
}

LLM_TEST(Gemma4Vision, NoPoolingKeepsPatchOrder) {
  Gemma4VisionConfig c = small_config();
  c.pooling_kernel_size = 1;
  c.use_clipped_linears = false;
  c.standardize = false;
  const std::vector<NamedTensor> file = tower_file(c, false);
  Gemma4VisionEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4v_k1.safetensors");
  Tensor patches;
  std::vector<int32_t> positions;
  make_input(c, 3, 2, 2, 79, &patches, &positions);
  std::vector<int64_t> cells;
  const Var out = encoder.encode(patches, positions, &cells);
  std::vector<int64_t> want_cells;
  const std::vector<Row> want =
      reference(c, file, patches, positions, &want_cells, Options());
  LLM_CHECK_EQ(want.size(), static_cast<std::size_t>(6));
  LLM_CHECK(cells == want_cells);
  double signal = 0.0;
  const double worst = largest_gap(out.value(), want, &signal);
  LLM_CHECK_MSG(worst < 5e-4 * signal, "расхождение с эталоном " << worst);
  std::remove("/tmp/llm_g4v_k1.safetensors");
}

LLM_TEST(Gemma4Vision, ProjectorMatchesRmsNormWithoutWeightThenMatrix) {
  const Gemma4VisionConfig c = small_config();
  const std::vector<NamedTensor> file = tower_file(c, false);
  Gemma4VisionEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4v_emb.safetensors");
  const Tensor soft = random_tensor(llm::Shape({3, kHidden}), 90, -2.0f, 2.0f);
  const Var out = encoder.embed(Var::constant(soft));
  const Tensor weight =
      get(file, "model.embed_vision.embedding_projection.weight");
  double worst = 0.0;
  double signal = 0.0;
  for (int r = 0; r < 3; ++r) {
    Row row(kHidden);
    for (int j = 0; j < kHidden; ++j) row[j] = at(soft, r * kHidden + j);
    const Row expected = mat(weight, rms(row, nullptr));
    for (int j = 0; j < c.text_hidden; ++j) {
      worst = std::max(worst, std::fabs(at(out.value(), r * c.text_hidden + j) -
                                        expected[j]));
      signal = std::max(signal, std::fabs(expected[j]));
    }
  }
  LLM_CHECK_MSG(signal > 0.1, "выход слишком мал");
  LLM_CHECK_MSG(worst < 1e-5, "проектор разошёлся с эталоном: " << worst);
  std::remove("/tmp/llm_g4v_emb.safetensors");
}

LLM_TEST(Gemma4Vision, RefusesBadInputAndFiles) {
  const Gemma4VisionConfig c = small_config();
  Gemma4VisionEncoder encoder(c, 5);
  Tensor patches;
  std::vector<int32_t> positions;
  make_input(c, 4, 4, 0, 80, &patches, &positions);
  LLM_EXPECT_THROWS(encoder.encode(
      Tensor::zeros(llm::Shape({16, c.patch_dim() + 1})), positions));
  std::vector<int32_t> short_positions(positions.begin(), positions.end() - 2);
  LLM_EXPECT_THROWS(encoder.encode(patches, short_positions));
  // Число патчей не делится на k^2.
  Tensor odd;
  std::vector<int32_t> odd_positions;
  make_input(c, 3, 3, 0, 81, &odd, &odd_positions);
  LLM_EXPECT_THROWS(encoder.encode(odd, odd_positions));
  // Позиция вне таблицы и позиция «наполовину заполнитель».
  std::vector<int32_t> bad = positions;
  bad[0] = c.position_embedding_size;
  LLM_EXPECT_THROWS(encoder.encode(patches, bad));
  bad = positions;
  bad[1] = -1;
  LLM_EXPECT_THROWS(encoder.encode(patches, bad));
  // Нет ни одного настоящего патча.
  std::vector<int32_t> all_padding(positions.size(), -1);
  LLM_EXPECT_THROWS(encoder.encode(patches, all_padding));

  // Описание.
  Gemma4VisionConfig bad_config = c;
  bad_config.head_dim = 6;
  LLM_EXPECT_THROWS(bad_config.validate());
  bad_config = c;
  bad_config.num_key_value_heads = 3;
  LLM_EXPECT_THROWS(bad_config.validate());

  // Файл: не хватает тензора, не та форма.
  std::vector<NamedTensor> file = tower_file(c, true);
  std::vector<NamedTensor> without = file;
  without.erase(without.begin() + 3);
  llm::serialize::write_safetensors("/tmp/llm_g4v_bad.safetensors", without);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma4_vision_weights(
      llm::serialize::SafeTensors::load("/tmp/llm_g4v_bad.safetensors"),
      &encoder));
  std::vector<NamedTensor> reshaped = file;
  reshaped[0].value = random_tensor(llm::Shape({c.hidden_size, 3}), 1);
  llm::serialize::write_safetensors("/tmp/llm_g4v_bad.safetensors", reshaped);
  LLM_EXPECT_THROWS(llm::serialize::import_gemma4_vision_weights(
      llm::serialize::SafeTensors::load("/tmp/llm_g4v_bad.safetensors"),
      &encoder));
  // Число прочитанных тензоров — все тензоры файла.
  llm::serialize::write_safetensors("/tmp/llm_g4v_bad.safetensors", file);
  LLM_CHECK_EQ(
      llm::serialize::import_gemma4_vision_weights(
          llm::serialize::SafeTensors::load("/tmp/llm_g4v_bad.safetensors"),
          &encoder),
      static_cast<int64_t>(file.size()));
  std::remove("/tmp/llm_g4v_bad.safetensors");
}

LLM_TEST(Gemma4Vision, GradientsReachTheTowerWeights) {
  Gemma4VisionConfig c = small_config();
  c.use_clipped_linears = false;
  const std::vector<NamedTensor> file = tower_file(c, false);
  Gemma4VisionEncoder encoder(c, 5);
  load(file, &encoder, "/tmp/llm_g4v_grad.safetensors");
  Tensor patches;
  std::vector<int32_t> positions;
  make_input(c, 4, 2, 0, 82, &patches, &positions);
  const Tensor weights = random_tensor(llm::Shape({2, kHidden}), 83);
  const auto loss = [&]() {
    return llm::autograd::sum_all(llm::autograd::mul(
        encoder.encode(patches, positions), Var::constant(weights)));
  };
  std::vector<llm::nn::VisionParameter> params = encoder.tower_parameters();
  int checked = 0;
  for (std::size_t p = 0; p < params.size(); ++p) {
    const std::string& name = params[p].name;
    const bool wanted =
        name == "patch_embedder.input_proj.weight" ||
        name == "patch_embedder.position_embedding_table" ||
        name == "encoder.layers.0.self_attn.k_proj.linear.weight" ||
        name == "encoder.layers.1.self_attn.q_norm.weight" ||
        name == "encoder.layers.1.mlp.down_proj.linear.weight" ||
        name == "encoder.layers.0.post_feedforward_layernorm.weight";
    if (!wanted) continue;
    params[p].value->zero_grad();
    for (std::size_t q = 0; q < params.size(); ++q)
      if (q != p) params[q].value->zero_grad();
    loss().backward();
    Tensor& value = params[p].value->value();
    const Tensor analytic = params[p].value->grad().clone();
    double scale = 0.0;
    for (int64_t i = 0; i < analytic.numel(); ++i)
      scale =
          std::max(scale, static_cast<double>(std::fabs(analytic.data()[i])));
    LLM_CHECK_MSG(scale > 1e-6, "нулевой градиент у " << name);
    double worst = 0.0;
    const int64_t stride = std::max<int64_t>(1, value.numel() / 12);
    for (int64_t i = 0; i < value.numel(); i += stride) {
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
    LLM_CHECK_MSG(
        worst < 0.03 * scale + 1e-3,
        "градиент " << name << ": ошибка " << worst << " при " << scale);
    ++checked;
  }
  LLM_CHECK_EQ(checked, 6);
  std::remove("/tmp/llm_g4v_grad.safetensors");
}

LLM_TEST(Gemma4Vision, ConfigIsReadFromTheWrapperWithClassDefaults) {
  const auto parse = [](const std::string& vision, const std::string& tail) {
    return llm::serialize::parse_hf_config(
        "{\"model_type\":\"gemma4\",\"text_config\":{\"model_type\":\"gemma4_"
        "text\",\"hidden_size\":1536,\"num_hidden_layers\":30,\"head_dim\":"
        "256,\"global_head_dim\":512,\"num_attention_heads\":8}" +
            (vision.empty() ? "" : ",\"vision_config\":" + vision) + tail + "}",
        "g4v", 64);
  };
  // Без vision_config башни нет.
  LLM_CHECK(!parse("", "").has_gemma4_vision);
  // Пустой vision_config — умолчания класса, ширина текста — у text_config.
  const llm::serialize::HfConfig plain = parse("{}", "");
  LLM_CHECK(plain.has_gemma4_vision);
  const Gemma4VisionConfig& d = plain.gemma4_vision;
  LLM_CHECK_EQ(d.hidden_size, static_cast<int64_t>(768));
  LLM_CHECK_EQ(d.intermediate_size, static_cast<int64_t>(3072));
  LLM_CHECK_EQ(d.num_hidden_layers, static_cast<int64_t>(16));
  LLM_CHECK_EQ(d.num_attention_heads, static_cast<int64_t>(12));
  LLM_CHECK_EQ(d.num_key_value_heads, static_cast<int64_t>(12));
  LLM_CHECK_EQ(d.head_dim, static_cast<int64_t>(64));
  LLM_CHECK_EQ(d.pooling_kernel_size, static_cast<int64_t>(3));
  LLM_CHECK_EQ(d.patch_size, static_cast<int64_t>(16));
  LLM_CHECK_EQ(d.position_embedding_size, static_cast<int64_t>(10240));
  LLM_CHECK(!d.use_clipped_linears && !d.standardize);
  LLM_CHECK(d.rope_theta == 100.0f);
  LLM_CHECK(d.rms_norm_eps == 1e-6f);
  LLM_CHECK_EQ(d.text_hidden, static_cast<int64_t>(1536));

  // Заданные поля и служебные токены.
  const llm::serialize::HfConfig set = parse(
      "{\"model_type\":\"gemma4_vision\",\"hidden_size\":1152,"
      "\"num_hidden_layers\":27,\"num_key_value_heads\":4,\"head_dim\":72,"
      "\"num_attention_heads\":16,\"pooling_kernel_size\":2,"
      "\"patch_size\":14,\"intermediate_size\":2048,\"position_embedding_"
      "size\":2048,\"use_clipped_linears\":true,\"standardize\":true,"
      "\"rms_norm_eps\":1e-5,\"rope_parameters\":{\"rope_type\":\"axial\","
      "\"rope_theta\":50.0}}",
      ",\"image_token_id\":258880,\"boi_token_id\":255999,"
      "\"eoi_token_id\":258882");
  const Gemma4VisionConfig& s = set.gemma4_vision;
  LLM_CHECK_EQ(s.hidden_size, static_cast<int64_t>(1152));
  LLM_CHECK_EQ(s.num_hidden_layers, static_cast<int64_t>(27));
  LLM_CHECK_EQ(s.num_key_value_heads, static_cast<int64_t>(4));
  LLM_CHECK_EQ(s.head_dim, static_cast<int64_t>(72));
  LLM_CHECK_EQ(s.num_attention_heads, static_cast<int64_t>(16));
  LLM_CHECK_EQ(s.pooling_kernel_size, static_cast<int64_t>(2));
  LLM_CHECK_EQ(s.patch_size, static_cast<int64_t>(14));
  LLM_CHECK_EQ(s.intermediate_size, static_cast<int64_t>(2048));
  LLM_CHECK_EQ(s.position_embedding_size, static_cast<int64_t>(2048));
  LLM_CHECK(s.use_clipped_linears && s.standardize);
  LLM_CHECK(s.rms_norm_eps == 1e-5f);
  LLM_CHECK(s.rope_theta == 50.0f);
  LLM_CHECK_EQ(set.image_token_id, static_cast<int64_t>(258880));
  LLM_CHECK_EQ(set.vision_start_token_id, static_cast<int64_t>(255999));
  LLM_CHECK_EQ(set.vision_end_token_id, static_cast<int64_t>(258882));

  // Отказы: то, чего мы не читаем, называется.
  LLM_EXPECT_THROWS(parse("{\"mystery\":1}", ""));
  LLM_EXPECT_THROWS(parse("{\"hidden_activation\":\"relu\"}", ""));
  LLM_EXPECT_THROWS(parse("{\"attention_bias\":true}", ""));
  LLM_EXPECT_THROWS(parse("{\"attention_dropout\":0.1}", ""));
  LLM_EXPECT_THROWS(
      parse("{\"rope_parameters\":{\"rope_type\":\"default\"}}", ""));
  LLM_EXPECT_THROWS(
      parse("{\"rope_parameters\":{\"rope_theta\":1.0,\"factor\":2}}", ""));
  LLM_EXPECT_THROWS(parse("{\"head_dim\":6}", ""));
  LLM_EXPECT_THROWS(parse("[]", ""));
}

LLM_TEST(Gemma4Vision, PatchOrderAndEmptyFirstCellFollowTheirPooler) {
  // Без свёртки (k = 1) порядок строк — порядок входа, а не сетки: патчи
  // поданы в обратном порядке.
  {
    Gemma4VisionConfig c = small_config();
    c.pooling_kernel_size = 1;
    c.use_clipped_linears = false;
    c.standardize = false;
    const std::vector<NamedTensor> file = tower_file(c, false);
    Gemma4VisionEncoder encoder(c, 5);
    load(file, &encoder, "/tmp/llm_g4v_order.safetensors");
    Tensor patches;
    std::vector<int32_t> positions;
    make_input(c, 3, 2, 0, 95, &patches, &positions);
    // Разворот порядка патчей.
    Tensor reversed = Tensor::uninitialized(patches.shape());
    std::vector<int32_t> reversed_positions(positions.size());
    for (int64_t i = 0; i < 6; ++i) {
      for (int64_t j = 0; j < c.patch_dim(); ++j)
        reversed.data()[(5 - i) * c.patch_dim() + j] =
            patches.data()[i * c.patch_dim() + j];
      reversed_positions[2 * (5 - i)] = positions[2 * i];
      reversed_positions[2 * (5 - i) + 1] = positions[2 * i + 1];
    }
    std::vector<int64_t> cells;
    const Var out = encoder.encode(reversed, reversed_positions, &cells);
    std::vector<int64_t> want_cells;
    const std::vector<Row> want = reference(
        c, file, reversed, reversed_positions, &want_cells, Options());
    LLM_CHECK(cells == want_cells);
    LLM_CHECK_EQ(cells[0], static_cast<int64_t>(0));
    LLM_CHECK_EQ(cells[5], static_cast<int64_t>(5));
    double signal = 0.0;
    LLM_CHECK_MSG(largest_gap(out.value(), want, &signal) < 5e-4 * signal,
                  "порядок строк без свёртки не тот");
    std::remove("/tmp/llm_g4v_order.safetensors");
  }
  // Первая ячейка пуста, а заполнители есть: у них заполнители попадают в
  // ячейку 0 и делают её «заполненной» (с нулевым средним), поэтому строка
  // ячейки 0 остаётся в выходе (после стандартизации — ненулевая).
  {
    const Gemma4VisionConfig c = small_config();
    const std::vector<NamedTensor> file = tower_file(c, true);
    Gemma4VisionEncoder encoder(c, 5);
    load(file, &encoder, "/tmp/llm_g4v_cell0.safetensors");
    Tensor patches;
    std::vector<int32_t> positions;
    make_input(c, 4, 4, 12, 96, &patches, &positions);
    for (int64_t i = 0; i < 16; ++i) positions[2 * i] += 2;  // x = 2..5
    std::vector<int64_t> cells;
    const Var out = encoder.encode(patches, positions, &cells);
    std::vector<int64_t> want_cells;
    const std::vector<Row> want =
        reference(c, file, patches, positions, &want_cells, Options());
    LLM_CHECK(cells == want_cells);
    LLM_CHECK_EQ(cells[0], static_cast<int64_t>(0));
    LLM_CHECK_EQ(want.size(), static_cast<std::size_t>(5));
    double signal = 0.0;
    LLM_CHECK_MSG(largest_gap(out.value(), want, &signal) < 5e-4 * signal,
                  "пустая первая ячейка разошлась с эталоном");
    std::remove("/tmp/llm_g4v_cell0.safetensors");
  }
}

LLM_TEST(Gemma4Vision, PoolerRefusesWhatDoesNotFitItsCells) {
  const Gemma4VisionConfig c = small_config();
  Gemma4VisionEncoder encoder(c, 5);
  // Число патчей не делится на k^2 — отказ именно по этой причине: все девять
  // патчей лежат в ячейке 0 (длина пулера 2), поэтому проверка ячеек молчит.
  {
    Tensor patches = random_tensor(llm::Shape({9, c.patch_dim()}), 97, 0, 1);
    std::vector<int32_t> positions(18, 0);
    LLM_EXPECT_THROWS(encoder.encode(patches, positions));
  }
  // Позиция у края таблицы: x = размер таблицы попал бы в строки таблицы y
  // (таблицы по x и по y лежат подряд), а y — за таблицу. Без свёртки (k = 1)
  // ячейки это не поймают.
  {
    Gemma4VisionConfig one = c;
    one.pooling_kernel_size = 1;
    Gemma4VisionEncoder flat(one, 5);
    Tensor patches = random_tensor(llm::Shape({4, c.patch_dim()}), 99, 0, 1);
    const int32_t edge = static_cast<int32_t>(c.position_embedding_size);
    LLM_EXPECT_THROWS(flat.encode(patches, {0, 0, edge, 0, 1, 0, 1, 1}));
    LLM_EXPECT_THROWS(flat.encode(patches, {0, 0, 1, edge, 1, 0, 1, 1}));
    // Крайняя допустимая позиция принимается.
    flat.encode(patches, {0, 0, edge - 1, 0, 1, 0, 1, edge - 1});
  }
  // Число патчей делится, но патч уходит за последнюю ячейку: четыре патча,
  // ячейка одна, а патч лежит на x = 10.
  {
    Tensor patches = random_tensor(llm::Shape({4, c.patch_dim()}), 98, 0, 1);
    std::vector<int32_t> positions = {0, 0, 1, 0, 10, 0, 1, 1};
    LLM_EXPECT_THROWS(encoder.encode(patches, positions));
  }
}
