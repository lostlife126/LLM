// Зрительная башня Gemma 3n: MobileNetV5 (см. nn/mobilenet_v5.h за описанием
// устройства и источниками).
//
// Порядок в файле: помощники свёрток («same»-дополнение, выборка окрестностей,
// плотная и depthwise-свёртка, RMSNorm по каналам), разбор строк блоков и
// сборка конфигурации mobilenetv5_300m_enc, конструктор (заводит веса по
// плану каналов), run_block (один блок любого из трёх видов), encode (стебель,
// стеки, MSFA), проектор и перечень параметров под именами timm.
//
// Представление изображения везде одно: «строки» (h * w, c) — позиция строкой,
// канал столбцом, позиции идут строка за строкой. Так свёртки сводятся к
// матричным умножениям, а нормировка по каналам — к обычной RMSNorm по
// последней оси; размеры (h, w) носятся рядом отдельными числами.
#include "nn/mobilenet_v5.h"

#include <algorithm>
#include <cmath>

#include "autograd/nn.h"
#include "autograd/ops.h"
#include "core/check.h"
#include "core/random.h"

namespace llm {
namespace nn {

namespace {

using autograd::Var;

Var make_weight(const Shape& shape, Rng* rng, const char* name) {
  Tensor t = Tensor::uninitialized(shape);
  for (int64_t i = 0; i < t.numel(); ++i) {
    t.data()[i] = rng->normal(0.0f, 0.05f);
  }
  return Var::leaf(t, true, name);
}

Var make_filled(int64_t n, float value, const char* name) {
  return Var::leaf(Tensor::full(Shape({n}), value), true, name);
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Дополнение «same» по TensorFlow, которое timm включает строкой padding=
// 'same' (layers/padding.py: get_same_padding, pad_same). Выход всегда
// ceil(n / s) — независимо от ядра; полное дополнение на оси —
// max((выход - 1) * s + k - n, 0), и слева идёт его половина с округлением
// вниз, справа остальное. Отличие от «одинаково с обеих сторон» видно ровно
// там, где полное дополнение нечётно: при шаге 2, ядре 3 и чётном входе оно
// равно 1, и вся единица уходит вправо. Из-за этого нельзя заменить эту
// функцию дополнением (k - 1) / 2 с обеих сторон.

// «same» TensorFlow: выход ceil(n / s), дополнение до k (n % s не важно):
// total = max((ceil(n / s) - 1) * s + k - n, 0), слева total / 2.
struct SamePad {
  int64_t out;
  int64_t before;
};
SamePad same_pad(int64_t n, int64_t k, int64_t s) {
  const int64_t out = ceil_div(n, s);
  const int64_t total = std::max<int64_t>((out - 1) * s + k - n, 0);
  return {out, total / 2};
}

// Номера строк входа для одного отвода ядра (ky, kx), по одной на позицию
// выхода. Всё, что вылезает за край, указывает на добавочную строку из нулей
// с номером h * w (её дописывает with_zero_row): так «нулевое дополнение»
// превращается в обычную выборку строк, и отдельной маски не нужно.
std::vector<int32_t> tap_indices(int64_t h, int64_t w, int64_t ky, int64_t kx,
                                 int64_t stride, const SamePad& py,
                                 const SamePad& px) {
  std::vector<int32_t> indices;
  indices.reserve(static_cast<std::size_t>(py.out * px.out));
  for (int64_t oy = 0; oy < py.out; ++oy)
    for (int64_t ox = 0; ox < px.out; ++ox) {
      const int64_t iy = oy * stride - py.before + ky;
      const int64_t ix = ox * stride - px.before + kx;
      indices.push_back(static_cast<int32_t>(
          (iy >= 0 && iy < h && ix >= 0 && ix < w) ? iy * w + ix : h * w));
    }
  return indices;
}

Var with_zero_row(const Var& x) {
  return autograd::cat(
      {x, Var::constant(Tensor::zeros(Shape({1, x.shape().dim(1)})))}, 0);
}

// Плотная свёртка kxk, «same»: строки (h * w, cin), веса (k * k * cin, cout).
Var conv_dense(const Var& x, int64_t h, int64_t w, const Var& weight, int64_t k,
               int64_t stride, int64_t* oh, int64_t* ow) {
  const int64_t c = x.shape().dim(1);
  LLM_CHECK_MSG(weight.shape().dim(0) == k * k * c,
                "ядро " << weight.shape() << " не подходит к " << c
                        << " каналам и окну " << k);
  const SamePad py = same_pad(h, k, stride);
  const SamePad px = same_pad(w, k, stride);
  *oh = py.out;
  *ow = px.out;
  if (k == 1 && stride == 1) return autograd::matmul(x, weight);
  const Var padded = with_zero_row(x);
  std::vector<int32_t> all;
  all.reserve(static_cast<std::size_t>(py.out * px.out * k * k));
  std::vector<std::vector<int32_t>> taps;
  for (int64_t ky = 0; ky < k; ++ky)
    for (int64_t kx = 0; kx < k; ++kx)
      taps.push_back(tap_indices(h, w, ky, kx, stride, py, px));
  for (int64_t o = 0; o < py.out * px.out; ++o)
    for (std::size_t t = 0; t < taps.size(); ++t)
      all.push_back(taps[t][static_cast<std::size_t>(o)]);
  const Var gathered = autograd::reshape(autograd::take_rows(padded, all),
                                         Shape({py.out * px.out, k * k * c}));
  return autograd::matmul(gathered, weight);
}

// Depthwise kxk, «same»: веса (k * k, c); сумма по отводам.
Var conv_depthwise(const Var& x, int64_t h, int64_t w, const Var& weight,
                   int64_t k, int64_t stride, int64_t* oh, int64_t* ow) {
  const int64_t c = x.shape().dim(1);
  LLM_CHECK_MSG(weight.shape().dim(0) == k * k && weight.shape().dim(1) == c,
                "ядро " << weight.shape() << " не подходит к " << c
                        << " каналам и окну " << k);
  const SamePad py = same_pad(h, k, stride);
  const SamePad px = same_pad(w, k, stride);
  *oh = py.out;
  *ow = px.out;
  const Var padded = with_zero_row(x);
  Var sum;
  int64_t tap = 0;
  for (int64_t ky = 0; ky < k; ++ky)
    for (int64_t kx = 0; kx < k; ++kx, ++tap) {
      const Var rows = autograd::take_rows(
          padded, tap_indices(h, w, ky, kx, stride, py, px));
      const Var term = autograd::mul(rows, autograd::slice(weight, 0, tap, 1));
      sum = tap == 0 ? term : autograd::add(sum, term);
    }
  return sum;
}

// RmsNorm2d из timm: нормировка по каналам в каждой позиции (в нашем
// представлении — по последней оси) и умножение на вес. Вес здесь — обычный
// множитель, а не (1 + вес), как у текстовых слоёв Gemma; eps 1e-6.
Var rms2d(const Var& x, const Var& weight, float eps) {
  return autograd::rms_norm(x, weight, eps, false);
}

}  // namespace

int64_t mobilenet_round_channels(double value) {
  const double divisor = 8.0;
  int64_t rounded =
      static_cast<int64_t>(std::floor((value + divisor / 2.0) / divisor)) * 8;
  rounded = std::max<int64_t>(rounded, 8);
  if (static_cast<double>(rounded) < 0.9 * value) rounded += 8;
  return rounded;
}

std::vector<MobileNetV5Block> MobileNetV5Config::parse_block(
    const std::string& text) {
  std::vector<std::string> parts;
  std::string current;
  for (char ch : text) {
    if (ch == '_') {
      parts.push_back(current);
      current.clear();
    } else {
      current += ch;
    }
  }
  parts.push_back(current);
  LLM_CHECK_MSG(!parts.empty(), "пустое описание блока");
  const std::string type = parts[0];
  int64_t repeat = 1;
  int64_t a = -1, k = -1, s = 1, c = 0, h = 0, v = 1, d = 0, p = -1;
  double e = 1.0;
  for (std::size_t i = 1; i < parts.size(); ++i) {
    const std::string& part = parts[i];
    LLM_CHECK_MSG(part.size() >= 2,
                  "параметр \"" << part << "\" блока " << text);
    const char key = part[0];
    const std::string value = part.substr(1);
    for (char ch : value)
      LLM_CHECK_MSG((ch >= '0' && ch <= '9') || ch == '.',
                    "параметр \"" << part << "\" блока " << text);
    const double number = std::stod(value);
    switch (key) {
      case 'r':
        repeat = static_cast<int64_t>(number);
        break;
      case 'a':
        a = static_cast<int64_t>(number);
        break;
      case 'k':
        k = static_cast<int64_t>(number);
        break;
      case 's':
        s = static_cast<int64_t>(number);
        break;
      case 'e':
        e = number;
        break;
      case 'c':
        c = static_cast<int64_t>(number);
        break;
      case 'h':
        h = static_cast<int64_t>(number);
        break;
      case 'v':
        v = static_cast<int64_t>(number);
        break;
      case 'd':
        d = static_cast<int64_t>(number);
        break;
      case 'p':
        p = static_cast<int64_t>(number);
        break;
      default:
        LLM_CHECK_MSG(false, "параметр \"" << part << "\" блока " << text
                                           << " мы не разбираем");
    }
  }
  LLM_CHECK_MSG(repeat >= 1 && c >= 1 && (s == 1 || s == 2) && k >= 0,
                "блок " << text << ": r, c, s или k не из допустимого");
  MobileNetV5Block b;
  b.out_channels = c;
  b.stride = s;
  b.exp_ratio = static_cast<float>(e);
  if (type == "er") {
    b.kind = MobileNetV5Block::kEdgeResidual;
    b.exp_kernel = k;
    LLM_CHECK_MSG(p < 0 || p == 1, "er: ядро проекции " << p << " не читаем");
  } else if (type == "uir") {
    b.kind = MobileNetV5Block::kInvertedResidual;
    b.start_kernel = a < 0 ? 0 : a;
    b.mid_kernel = k;
    b.end_kernel = p < 0 ? 0 : p;
  } else if (type == "mqa") {
    b.kind = MobileNetV5Block::kAttention;
    b.mid_kernel = k;
    b.heads = h;
    b.key_dim = d;
    b.kv_stride = v;
    LLM_CHECK_MSG(h >= 1 && d >= 1, "mqa: головы и размерность обязательны");
  } else {
    LLM_CHECK_MSG(false, "тип блока \"" << type << "\" мы не читаем");
  }
  return std::vector<MobileNetV5Block>(static_cast<std::size_t>(repeat), b);
}

MobileNetV5Config MobileNetV5Config::gemma3n_300m() {
  MobileNetV5Config c;
  const auto add = [&](std::vector<MobileNetV5Block>* stage,
                       const std::string& text, int times) {
    for (int i = 0; i < times; ++i) {
      const std::vector<MobileNetV5Block> one = parse_block(text);
      stage->insert(stage->end(), one.begin(), one.end());
    }
  };
  std::vector<MobileNetV5Block> s0, s1, s2, s3;
  add(&s0, "er_r1_k3_s2_e4_c128", 1);
  add(&s0, "er_r1_k3_s1_e4_c128", 2);
  add(&s1, "uir_r1_a3_k5_s2_e6_c256", 1);
  add(&s1, "uir_r1_a5_k0_s1_e4_c256", 1);
  add(&s1, "uir_r1_a3_k0_s1_e4_c256", 1);
  add(&s1, "uir_r1_a5_k0_s1_e4_c256", 1);
  add(&s1, "uir_r1_a3_k0_s1_e4_c256", 1);
  add(&s2, "uir_r1_a5_k5_s2_e6_c640", 1);
  add(&s2, "uir_r1_a5_k0_s1_e4_c640", 7);
  add(&s2, "uir_r1_a0_k0_s1_e1_c640", 1);
  for (int i = 0; i < 14; ++i) {
    add(&s2, "mqa_r1_k3_h12_v2_s1_d64_c640", 1);
    add(&s2, "uir_r1_a0_k0_s1_e2_c640", 1);
  }
  add(&s3, "uir_r1_a5_k5_s2_e6_c1280", 1);
  for (int i = 0; i < 19; ++i) {
    add(&s3, "mqa_r1_k3_h16_s1_d96_c1280", 1);
    add(&s3, "uir_r1_a0_k0_s1_e2_c1280", 1);
  }
  c.stages = {s0, s1, s2, s3};
  return c;
}

void MobileNetV5Config::validate() const {
  LLM_CHECK_MSG(image_size >= 1 && in_channels >= 1 && stem_channels >= 1 &&
                    !stages.empty() && msfa_channels >= 1 &&
                    msfa_resolution >= 1 && text_hidden >= 1 && vocab_size >= 1,
                "размеры башни MobileNetV5 должны быть положительными");
  LLM_CHECK_MSG(msfa_stages.size() == 2 && msfa_stages[0] < msfa_stages[1] &&
                    msfa_stages[0] >= 0 &&
                    msfa_stages[1] < static_cast<int>(stages.size()),
                "в MSFA идут выходы двух стеков по возрастанию номера");
  for (const std::vector<MobileNetV5Block>& stage : stages) {
    LLM_CHECK_MSG(!stage.empty(), "пустой стек блоков");
    for (const MobileNetV5Block& b : stage) {
      LLM_CHECK_MSG(b.out_channels >= 1 && (b.stride == 1 || b.stride == 2),
                    "блок: каналы " << b.out_channels << ", шаг " << b.stride);
      if (b.kind == MobileNetV5Block::kAttention) {
        LLM_CHECK_MSG(b.heads >= 1 && b.key_dim >= 1 &&
                          (b.kv_stride == 1 || b.kv_stride == 2) &&
                          b.stride == 1,
                      "mqa: шаг запросов у нас не читается, kv_stride 1 или 2");
      }
    }
  }
}

MobileNetV5Encoder::MobileNetV5Encoder(const MobileNetV5Config& config,
                                       uint64_t seed)
    : config_(config) {
  config_.validate();
  Rng rng(seed);
  const int64_t stem =
      mobilenet_round_channels(static_cast<double>(config_.stem_channels));
  stem_.kernel = 3;
  stem_.weight =
      make_weight(Shape({9 * config_.in_channels, stem}), &rng, "stem");
  stem_.bias = Var::leaf(Tensor::zeros(Shape({stem})), true, "stem_bias");
  stem_.norm = make_filled(stem, 1.0f, "stem_norm");

  const auto conv_norm = [&](int64_t cin, int64_t cout, int64_t k,
                             bool depthwise) {
    ConvNorm cn;
    cn.kernel = k;
    cn.depthwise = depthwise;
    cn.weight = depthwise
                    ? make_weight(Shape({k * k, cin}), &rng, "dw")
                    : make_weight(Shape({k * k * cin, cout}), &rng, "conv");
    cn.norm = make_filled(cout, 1.0f, "norm");
    return cn;
  };
  int64_t in = stem;
  for (const std::vector<MobileNetV5Block>& stage : config_.stages) {
    std::vector<Block> blocks;
    for (std::size_t bi = 0; bi < stage.size(); ++bi) {
      Block b;
      b.spec = stage[bi];
      // Только первый блок стека может иметь шаг 2.
      if (bi > 0) b.spec.stride = 1;
      b.in_channels = in;
      const int64_t out =
          mobilenet_round_channels(static_cast<double>(b.spec.out_channels));
      b.spec.out_channels = out;
      const MobileNetV5Block& s = b.spec;
      const auto mid_of = [&](int64_t channels) {
        return mobilenet_round_channels(static_cast<double>(channels) *
                                        static_cast<double>(s.exp_ratio));
      };
      if (s.kind == MobileNetV5Block::kEdgeResidual) {
        const int64_t mid = mid_of(in);
        b.exp = conv_norm(in, mid, s.exp_kernel, false);
        b.pwl = conv_norm(mid, out, 1, false);
      } else if (s.kind == MobileNetV5Block::kInvertedResidual) {
        const int64_t mid = mid_of(in);
        if (s.start_kernel > 0)
          b.dw_start = conv_norm(in, in, s.start_kernel, true);
        b.pw_exp = conv_norm(in, mid, 1, false);
        if (s.mid_kernel > 0)
          b.dw_mid = conv_norm(mid, mid, s.mid_kernel, true);
        b.pw_proj = conv_norm(mid, out, 1, false);
        if (s.end_kernel > 0)
          b.dw_end = conv_norm(out, out, s.end_kernel, true);
        if (config_.layer_scale_init != 0.0f)
          b.gamma = make_filled(out, config_.layer_scale_init, "gamma");
      } else {
        b.attn_norm = make_filled(in, 1.0f, "attn_norm");
        b.query = make_weight(Shape({in, s.heads * s.key_dim}), &rng, "query");
        if (s.kv_stride > 1) {
          b.key_down = make_weight(Shape({s.mid_kernel * s.mid_kernel, in}),
                                   &rng, "key_down");
          b.key_down_norm = make_filled(in, 1.0f, "key_down_norm");
          b.value_down = make_weight(Shape({s.mid_kernel * s.mid_kernel, in}),
                                     &rng, "value_down");
          b.value_down_norm = make_filled(in, 1.0f, "value_down_norm");
        }
        b.key = make_weight(Shape({in, s.key_dim}), &rng, "key");
        b.value = make_weight(Shape({in, s.key_dim}), &rng, "value");
        b.output =
            make_weight(Shape({s.heads * s.key_dim, out}), &rng, "output");
        if (config_.layer_scale_init != 0.0f)
          b.gamma = make_filled(out, config_.layer_scale_init, "gamma");
      }
      in = out;
      blocks.push_back(b);
    }
    stages_.push_back(blocks);
  }

  // MSFA: каналы входа — сумма каналов выходов двух выбранных стеков.
  int64_t msfa_in = 0;
  for (int index : config_.msfa_stages)
    msfa_in +=
        stages_[static_cast<std::size_t>(index)].back().spec.out_channels;
  const int64_t mid =
      mobilenet_round_channels(static_cast<double>(msfa_in) *
                               static_cast<double>(config_.msfa_expansion));
  msfa_exp_ = conv_norm(msfa_in, mid, 1, false);
  msfa_proj_ = conv_norm(mid, config_.msfa_channels, 1, false);
  msfa_norm_ = make_filled(config_.msfa_channels, 1.0f, "msfa_norm");

  embedding_ = make_weight(Shape({config_.vocab_size, config_.msfa_channels}),
                           &rng, "embedding");
  hard_norm_ = make_filled(config_.msfa_channels, 1.0f, "hard_norm");
  soft_norm_ = make_filled(config_.msfa_channels, 1.0f, "soft_norm");
  projection_ = make_weight(Shape({config_.msfa_channels, config_.text_hidden}),
                            &rng, "projection");
}

Var MobileNetV5Encoder::run_block(const Block& b, const Var& x, int64_t* h,
                                  int64_t* w) const {
  const MobileNetV5Block& s = b.spec;
  const float eps = config_.norm_eps;
  // Остаток есть, только если форма сохраняется: те же каналы и шаг 1. Блоки
  // со сменой каналов или шагом 2 идут без остатка (has_skip у timm).
  const bool skip = b.in_channels == s.out_channels && s.stride == 1;
  int64_t oh = *h, ow = *w;
  Var y = x;
  if (s.kind == MobileNetV5Block::kEdgeResidual) {
    y = conv_dense(y, *h, *w, b.exp.weight, s.exp_kernel, s.stride, &oh, &ow);
    y = autograd::gelu(rms2d(y, b.exp.norm, eps));
    int64_t ph = 0, pw = 0;
    y = conv_dense(y, oh, ow, b.pwl.weight, 1, 1, &ph, &pw);
    y = rms2d(y, b.pwl.norm, eps);
  } else if (s.kind == MobileNetV5Block::kInvertedResidual) {
    int64_t ch = *h, cw = *w;
    if (s.start_kernel > 0) {
      const int64_t stride = s.mid_kernel > 0 ? 1 : s.stride;
      y = conv_depthwise(y, ch, cw, b.dw_start.weight, s.start_kernel, stride,
                         &oh, &ow);
      ch = oh;
      cw = ow;
      y = rms2d(y, b.dw_start.norm, eps);
    }
    y = conv_dense(y, ch, cw, b.pw_exp.weight, 1, 1, &oh, &ow);
    y = autograd::gelu(rms2d(y, b.pw_exp.norm, eps));
    if (s.mid_kernel > 0) {
      y = conv_depthwise(y, ch, cw, b.dw_mid.weight, s.mid_kernel, s.stride,
                         &oh, &ow);
      ch = oh;
      cw = ow;
      y = autograd::gelu(rms2d(y, b.dw_mid.norm, eps));
    }
    y = conv_dense(y, ch, cw, b.pw_proj.weight, 1, 1, &oh, &ow);
    y = rms2d(y, b.pw_proj.norm, eps);
    if (s.end_kernel > 0) {
      const int64_t stride =
          (s.start_kernel == 0 && s.mid_kernel == 0) ? s.stride : 1;
      y = conv_depthwise(y, ch, cw, b.dw_end.weight, s.end_kernel, stride, &oh,
                         &ow);
      y = rms2d(y, b.dw_end.norm, eps);
    }
    if (b.gamma.value().defined()) y = autograd::mul(y, b.gamma);
  } else {
    // MobileAttention + MultiQueryAttention2d. Внимание «с одной головой
    // ключей»
    // (multi-query): запросов heads штук, а ключ и значение общие на все
    // головы, как у MQA в языковых моделях. Позиции — все позиции карты
    // признаков (n = h * w); ключи и значения при kv_stride 2 берутся с карты,
    // сжатой depthwise-свёрткой шага 2, чтобы матрица оценок не росла квадратом
    // от всей карты. Позиционного кодирования у блока нет: позицию несут
    // свёртки.
    const Var normed = rms2d(x, b.attn_norm, eps);
    const int64_t n = (*h) * (*w);
    Var q = autograd::reshape(autograd::matmul(normed, b.query),
                              Shape({n, s.heads, s.key_dim}));
    q = autograd::permute(q, {1, 0, 2});  // (heads, n, key_dim)
    Var k_in = normed;
    Var v_in = normed;
    int64_t kh = *h, kw = *w;
    if (s.kv_stride > 1) {
      int64_t a = 0, c = 0;
      k_in = rms2d(conv_depthwise(normed, *h, *w, b.key_down, s.mid_kernel,
                                  s.kv_stride, &a, &c),
                   b.key_down_norm, eps);
      v_in = rms2d(conv_depthwise(normed, *h, *w, b.value_down, s.mid_kernel,
                                  s.kv_stride, &a, &c),
                   b.value_down_norm, eps);
      kh = a;
      kw = c;
    }
    (void)kh;
    (void)kw;
    const Var k = autograd::matmul(k_in, b.key);    // (m, key_dim)
    const Var v = autograd::matmul(v_in, b.value);  // (m, key_dim)
    const float scale =
        static_cast<float>(std::pow(static_cast<double>(s.key_dim), -0.5));
    const Var scores = autograd::mul_scalar(
        autograd::matmul(q, autograd::transpose(k, 0, 1)), scale);
    const Var o =
        autograd::matmul(autograd::softmax(scores), v);  // (heads, n, key_dim)
    const Var merged = autograd::reshape(autograd::permute(o, {1, 0, 2}),
                                         Shape({n, s.heads * s.key_dim}));
    y = autograd::matmul(merged, b.output);
    if (b.gamma.value().defined()) y = autograd::mul(y, b.gamma);
  }
  if (skip) y = autograd::add(y, x);
  *h = oh;
  *w = ow;
  return y;
}

Var MobileNetV5Encoder::encode(const Tensor& pixels) const {
  const int64_t size = config_.image_size;
  LLM_CHECK_MSG(pixels.rank() == 3 && pixels.dim(0) == config_.in_channels &&
                    pixels.dim(1) == size && pixels.dim(2) == size,
                "пиксели " << pixels.shape() << ", ждали ("
                           << config_.in_channels << ", " << size << ", "
                           << size << ")");
  // (c, h, w) -> строки (h * w, c).
  const Tensor dense = pixels.contiguous();
  Tensor rows = Tensor::zeros(Shape({size * size, config_.in_channels}));
  for (int64_t c = 0; c < config_.in_channels; ++c)
    for (int64_t i = 0; i < size * size; ++i)
      rows.data()[i * config_.in_channels + c] =
          dense.data()[c * size * size + i];
  int64_t h = size, w = size, oh = 0, ow = 0;
  Var x = conv_dense(Var::constant(rows), h, w, stem_.weight, 3, 2, &oh, &ow);
  x = autograd::add(x, stem_.bias);
  x = autograd::gelu(rms2d(x, stem_.norm, config_.norm_eps));
  h = oh;
  w = ow;

  struct Tap {
    Var rows;
    int64_t h, w;
  };
  std::vector<Tap> taps;
  for (std::size_t si = 0; si < stages_.size(); ++si) {
    for (const Block& b : stages_[si]) x = run_block(b, x, &h, &w);
    for (int index : config_.msfa_stages)
      if (static_cast<std::size_t>(index) == si) taps.push_back({x, h, w});
  }
  LLM_CHECK(taps.size() == 2);

  // MSFA (MobileNetV5MultiScaleFusionAdapter): сливает признаки двух
  // масштабов. Меньшее по разрешению растягивается до большего ближайшим
  // соседом, src = floor(dst * in / out) (F.interpolate mode='nearest'); оба
  // склеиваются по каналам; дальше один блок «расширить в 2 раза и сжать до
  // 2048 каналов» и, если разрешение выше нужного, усреднение окнами до
  // msfa_resolution.
  const int64_t high_h = taps[0].h, high_w = taps[0].w;
  std::vector<Var> parts;
  for (const Tap& t : taps) {
    if (t.h == high_h && t.w == high_w) {
      parts.push_back(t.rows);
      continue;
    }
    LLM_CHECK_MSG(t.h <= high_h && t.w <= high_w,
                  "выход второго стека больше первого");
    std::vector<int32_t> idx;
    for (int64_t y = 0; y < high_h; ++y)
      for (int64_t xx = 0; xx < high_w; ++xx)
        idx.push_back(static_cast<int32_t>((y * t.h / high_h) * t.w +
                                           (xx * t.w / high_w)));
    parts.push_back(autograd::take_rows(t.rows, idx));
  }
  Var fused = autograd::cat(parts, 1);
  int64_t a = 0, b = 0;
  fused = autograd::gelu(
      rms2d(conv_dense(fused, high_h, high_w, msfa_exp_.weight, 1, 1, &a, &b),
            msfa_exp_.norm, config_.norm_eps));
  fused =
      rms2d(conv_dense(fused, high_h, high_w, msfa_proj_.weight, 1, 1, &a, &b),
            msfa_proj_.norm, config_.norm_eps);

  const int64_t res = config_.msfa_resolution;
  if (high_h != res || high_w != res) {
    LLM_CHECK_MSG(high_h % res == 0 && high_w % res == 0,
                  "разрешение " << high_h << "x" << high_w
                                << " не делится на msfa_resolution " << res
                                << ": билинейное сжатие мы не читаем");
    const int64_t sh = high_h / res, sw = high_w / res;
    Var sum;
    const Var padded = fused;
    for (int64_t ky = 0; ky < sh; ++ky)
      for (int64_t kx = 0; kx < sw; ++kx) {
        std::vector<int32_t> idx;
        for (int64_t y = 0; y < res; ++y)
          for (int64_t xx = 0; xx < res; ++xx)
            idx.push_back(
                static_cast<int32_t>((y * sh + ky) * high_w + (xx * sw + kx)));
        const Var term = autograd::take_rows(padded, idx);
        sum = (ky == 0 && kx == 0) ? term : autograd::add(sum, term);
      }
    fused = autograd::mul_scalar(sum, 1.0f / static_cast<float>(sh * sw));
  }
  return rms2d(fused, msfa_norm_, config_.norm_eps);
}

Var MobileNetV5Encoder::embed_soft(const Var& hidden) const {
  const float root =
      static_cast<float>(std::sqrt(static_cast<double>(config_.msfa_channels)));
  const Var scaled = autograd::mul_scalar(hidden, root);
  const Var normed = rms2d(scaled, soft_norm_, config_.embedder_eps);
  const Var projected = autograd::matmul(normed, projection_);
  return autograd::rms_norm(
      projected,
      Var::constant(Tensor::full(Shape({config_.text_hidden}), 1.0f)),
      config_.embedder_eps, false);
}

Var MobileNetV5Encoder::embed_hard(const std::vector<int32_t>& ids) const {
  const Var rows = autograd::embedding(embedding_, ids);
  const Var normed = rms2d(rows, hard_norm_, config_.embedder_eps);
  const Var projected = autograd::matmul(normed, projection_);
  return autograd::rms_norm(
      projected,
      Var::constant(Tensor::full(Shape({config_.text_hidden}), 1.0f)),
      config_.embedder_eps, false);
}

std::vector<VisionParameter> MobileNetV5Encoder::tower_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool conv_taps,
                       bool depthwise = false) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.conv_taps = conv_taps;
    p.depthwise_taps = depthwise;
    out.push_back(p);
  };
  add("conv_stem.conv.weight", &stem_.weight, true);
  add("conv_stem.conv.bias", &stem_.bias, false);
  add("conv_stem.bn.weight", &stem_.norm, false);
  const auto conv = [&](const std::string& prefix, ConvNorm* c) {
    add(prefix + ".conv.weight", &c->weight, !c->depthwise, c->depthwise);
    add(prefix + ".bn.weight", &c->norm, false);
  };
  for (std::size_t si = 0; si < stages_.size(); ++si)
    for (std::size_t bi = 0; bi < stages_[si].size(); ++bi) {
      Block& b = stages_[si][bi];
      const std::string p =
          "blocks." + std::to_string(si) + "." + std::to_string(bi) + ".";
      const MobileNetV5Block& s = b.spec;
      if (s.kind == MobileNetV5Block::kEdgeResidual) {
        add(p + "conv_exp.weight", &b.exp.weight, true);
        add(p + "bn1.weight", &b.exp.norm, false);
        add(p + "conv_pwl.weight", &b.pwl.weight, true);
        add(p + "bn2.weight", &b.pwl.norm, false);
      } else if (s.kind == MobileNetV5Block::kInvertedResidual) {
        if (s.start_kernel > 0) conv(p + "dw_start", &b.dw_start);
        conv(p + "pw_exp", &b.pw_exp);
        if (s.mid_kernel > 0) conv(p + "dw_mid", &b.dw_mid);
        conv(p + "pw_proj", &b.pw_proj);
        if (s.end_kernel > 0) conv(p + "dw_end", &b.dw_end);
        if (b.gamma.value().defined())
          add(p + "layer_scale.gamma", &b.gamma, false);
      } else {
        add(p + "norm.weight", &b.attn_norm, false);
        add(p + "attn.query.proj.weight", &b.query, true);
        if (s.kv_stride > 1) {
          add(p + "attn.key.down_conv.weight", &b.key_down, false, true);
          add(p + "attn.key.norm.weight", &b.key_down_norm, false);
        }
        add(p + "attn.key.proj.weight", &b.key, true);
        if (s.kv_stride > 1) {
          add(p + "attn.value.down_conv.weight", &b.value_down, false, true);
          add(p + "attn.value.norm.weight", &b.value_down_norm, false);
        }
        add(p + "attn.value.proj.weight", &b.value, true);
        add(p + "attn.output.proj.weight", &b.output, true);
        if (b.gamma.value().defined())
          add(p + "layer_scale.gamma", &b.gamma, false);
      }
    }
  conv("msfa.ffn.pw_exp", &msfa_exp_);
  conv("msfa.ffn.pw_proj", &msfa_proj_);
  add("msfa.norm.weight", &msfa_norm_, false);
  return out;
}

std::vector<VisionParameter> MobileNetV5Encoder::embedder_parameters() {
  std::vector<VisionParameter> out;
  const auto add = [&](const std::string& name, Var* value, bool transpose) {
    VisionParameter p;
    p.name = name;
    p.value = value;
    p.transpose = transpose;
    out.push_back(p);
  };
  add("embedding.weight", &embedding_, false);
  add("hard_embedding_norm.weight", &hard_norm_, false);
  add("soft_embedding_norm.weight", &soft_norm_, false);
  add("embedding_projection.weight", &projection_, true);
  return out;
}

int64_t MobileNetV5Encoder::tower_parameter_count() {
  int64_t total = 0;
  for (const VisionParameter& p : tower_parameters())
    total += p.value->value().numel();
  return total;
}

}  // namespace nn
}  // namespace llm
