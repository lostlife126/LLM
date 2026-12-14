// GPTQ и AWQ: упакованные веса разворачиваются в обычную матрицу.
//
// Упаковщики здесь написаны по тексту `pack` у AutoGPTQ
// (qlinear_cuda_old.py) и `from_linear` у AutoAWQ (awq/modules/linear/gemm.py),
// а ожидаемые числа берутся из исходных целых, которые упаковщик получил, —
// то есть проверяется, что чтение обратно упаковке, а не что оно похоже на
// свой же код.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "core/random.h"
#include "gradcheck.h"
#include "nn/model.h"
#include "serialize/hf_config.h"
#include "serialize/hf_import.h"
#include "serialize/quant_formats.h"
#include "serialize/safetensors.h"
#include "testing.h"

namespace {

using llm::serialize::HfConfig;
using llm::serialize::NamedTensor;
using llm::serialize::QuantInfo;
using llm::serialize::QuantMethod;
using llm::testing::random_tensor;

// Целые веса (in, out) в диапазоне 0..maxq и нули (groups, out), масштабы.
struct Grid {
  int64_t in = 0;
  int64_t out = 0;
  int64_t groups = 0;
  std::vector<int32_t> q;      // in * out
  std::vector<int32_t> zeros;  // groups * out
  llm::Tensor scales;          // (groups, out)
  std::vector<int32_t> g_idx;  // in
};

Grid make_grid(int64_t in, int64_t out, int64_t group_size, int64_t bits,
               std::uint64_t seed, bool permuted, int32_t min_zero) {
  Grid g;
  g.in = in;
  g.out = out;
  const int64_t size = group_size > 0 ? group_size : in;
  g.groups = in / size;
  const int32_t maxq = (1 << bits) - 1;
  llm::Rng rng(seed);
  g.q.resize(static_cast<std::size_t>(in * out));
  for (std::size_t i = 0; i < g.q.size(); ++i) {
    g.q[i] = static_cast<int32_t>(rng.index(maxq + 1));
  }
  g.zeros.resize(static_cast<std::size_t>(g.groups * out));
  for (std::size_t i = 0; i < g.zeros.size(); ++i) {
    g.zeros[i] =
        min_zero + static_cast<int32_t>(rng.index(maxq + 1 - min_zero));
  }
  g.scales = random_tensor(llm::Shape({g.groups, out}), seed + 1, 0.05f, 0.5f);
  for (int64_t i = 0; i < in; ++i) {
    g.g_idx.push_back(static_cast<int32_t>(i / size));
  }
  if (permuted) {
    // Порядок активаций (desc_act): группа входа не подряд.
    for (int64_t i = in - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(rng.index(i + 1));
      std::swap(g.g_idx[static_cast<std::size_t>(i)],
                g.g_idx[static_cast<std::size_t>(j)]);
    }
  }
  return g;
}

// Ожидаемая матрица (out, in) из исходных целых.
llm::Tensor expected_matrix(const Grid& g) {
  llm::Tensor w = llm::Tensor::zeros(llm::Shape({g.out, g.in}));
  for (int64_t i = 0; i < g.in; ++i) {
    const int64_t group = g.g_idx[static_cast<std::size_t>(i)];
    for (int64_t o = 0; o < g.out; ++o) {
      w(o, i) = g.scales(group, o) *
                static_cast<float>(
                    g.q[static_cast<std::size_t>(i * g.out + o)] -
                    g.zeros[static_cast<std::size_t>(group * g.out + o)]);
    }
  }
  return w;
}

// GPTQ pack(): qweight[row] |= intweight[j] << (bits * (j - i)) для j в
// i..i+pack-1; нули — то же по столбцам, после zeros -= 1 в старом формате.
void pack_gptq(const Grid& g, int64_t bits, bool minus_one,
               std::vector<int32_t>* qweight, std::vector<int32_t>* qzeros) {
  const int64_t pack = 32 / bits;
  qweight->assign(static_cast<std::size_t>(g.in / pack * g.out), 0);
  for (int64_t row = 0; row < g.in / pack; ++row) {
    for (int64_t o = 0; o < g.out; ++o) {
      uint32_t word = 0;
      for (int64_t k = 0; k < pack; ++k) {
        word |= static_cast<uint32_t>(
                    g.q[static_cast<std::size_t>((row * pack + k) * g.out + o)])
                << (bits * k);
      }
      (*qweight)[static_cast<std::size_t>(row * g.out + o)] =
          static_cast<int32_t>(word);
    }
  }
  qzeros->assign(static_cast<std::size_t>(g.groups * (g.out / pack)), 0);
  for (int64_t group = 0; group < g.groups; ++group) {
    for (int64_t col = 0; col < g.out / pack; ++col) {
      uint32_t word = 0;
      for (int64_t k = 0; k < pack; ++k) {
        int32_t z =
            g.zeros[static_cast<std::size_t>(group * g.out + col * pack + k)];
        if (minus_one) {
          z -= 1;
        }
        word |= static_cast<uint32_t>(z) << (bits * k);
      }
      (*qzeros)[static_cast<std::size_t>(group * (g.out / pack) + col)] =
          static_cast<int32_t>(word);
    }
  }
}

// AWQ from_linear: qweight[:, col] |= intweight[:, col * 8 + order[i]] <<
// (4 * i), порядок [0, 2, 4, 6, 1, 3, 5, 7]; нули так же.
void pack_awq(const Grid& g, std::vector<int32_t>* qweight,
              std::vector<int32_t>* qzeros) {
  const int order[8] = {0, 2, 4, 6, 1, 3, 5, 7};
  const int64_t columns = g.out / 8;
  qweight->assign(static_cast<std::size_t>(g.in * columns), 0);
  for (int64_t i = 0; i < g.in; ++i) {
    for (int64_t col = 0; col < columns; ++col) {
      uint32_t word = 0;
      for (int k = 0; k < 8; ++k) {
        word |=
            static_cast<uint32_t>(
                g.q[static_cast<std::size_t>(i * g.out + col * 8 + order[k])])
            << (4 * k);
      }
      (*qweight)[static_cast<std::size_t>(i * columns + col)] =
          static_cast<int32_t>(word);
    }
  }
  qzeros->assign(static_cast<std::size_t>(g.groups * columns), 0);
  for (int64_t group = 0; group < g.groups; ++group) {
    for (int64_t col = 0; col < columns; ++col) {
      uint32_t word = 0;
      for (int k = 0; k < 8; ++k) {
        word |= static_cast<uint32_t>(g.zeros[static_cast<std::size_t>(
                    group * g.out + col * 8 + order[k])])
                << (4 * k);
      }
      (*qzeros)[static_cast<std::size_t>(group * columns + col)] =
          static_cast<int32_t>(word);
    }
  }
}

void expect_equal(const llm::Tensor& got, const llm::Tensor& want,
                  const char* what) {
  LLM_CHECK_MSG(got.shape() == want.shape(),
                what << ": формы " << got.shape() << " и " << want.shape());
  const llm::Tensor a = got.contiguous();
  const llm::Tensor b = want.contiguous();
  for (int64_t i = 0; i < a.numel(); ++i) {
    LLM_CHECK_MSG(a.data()[i] == b.data()[i], what << ", элемент " << i);
  }
}

}  // namespace

LLM_TEST(QuantFormats, GptqIsTheInverseOfAutoGptqPack) {
  for (int64_t bits : {2, 4, 8}) {
    for (int minus_one = 0; minus_one < 2; ++minus_one) {
      const int64_t in = 32;
      const int64_t out = 16;
      // У старого формата нуль не меньше единицы: pack() вычитает единицу из
      // беззнакового и нулевой нуль переполнил бы соседние поля.
      const Grid g = make_grid(in, out, 16, bits, 400 + bits, false,
                               minus_one == 1 ? 1 : 0);
      std::vector<int32_t> qweight;
      std::vector<int32_t> qzeros;
      pack_gptq(g, bits, minus_one == 1, &qweight, &qzeros);
      const llm::Tensor got = llm::serialize::dequantize_gptq(
          qweight, in * bits / 32, out, qzeros, g.groups, g.scales, {}, bits,
          16, minus_one == 1);
      expect_equal(got, expected_matrix(g), "GPTQ");
    }
  }
}

LLM_TEST(QuantFormats, GptqUsesGroupIndexOfEachInput) {
  const Grid g = make_grid(32, 16, 8, 4, 411, true, 1);
  std::vector<int32_t> qweight;
  std::vector<int32_t> qzeros;
  pack_gptq(g, 4, true, &qweight, &qzeros);
  const llm::Tensor got = llm::serialize::dequantize_gptq(
      qweight, 4, 16, qzeros, g.groups, g.scales, g.g_idx, 4, 8, true);
  expect_equal(got, expected_matrix(g), "GPTQ с g_idx");
  // Порядок групп не подряд: без g_idx получилось бы другое.
  const llm::Tensor sequential = llm::serialize::dequantize_gptq(
      qweight, 4, 16, qzeros, g.groups, g.scales, {}, 4, 8, true);
  bool differs = false;
  for (int64_t i = 0; i < got.numel(); ++i) {
    differs = differs ||
              got.contiguous().data()[i] != sequential.contiguous().data()[i];
  }
  LLM_CHECK(differs);
}

LLM_TEST(QuantFormats, GptqStoredZeroAtLimitWrapsToZero) {
  // В старом формате хранится нуль - 1; значение maxq при разворачивании
  // даёт maxq + 1, обрезаемое до нуля (обрезка после прибавления существенна,
  // qlinear_cuda_old.py:301-304).
  std::vector<int32_t> qweight(1 * 8, 0);  // in = 8, out = 8, все q = 0
  std::vector<int32_t> qzeros(1, static_cast<int32_t>(0xFFFFFFFFu));
  const llm::Tensor scales = llm::Tensor::full(llm::Shape({1, 8}), 2.0f);
  const llm::Tensor w = llm::serialize::dequantize_gptq(
      qweight, 1, 8, qzeros, 1, scales, {}, 4, 8, true);
  for (int64_t i = 0; i < w.numel(); ++i) {
    LLM_CHECK_MSG(
        w.contiguous().data()[i] == 0.0f,
        "q=0, нуль 0: ждали 0, получили " << w.contiguous().data()[i]);
  }
  const llm::Tensor no_offset = llm::serialize::dequantize_gptq(
      qweight, 1, 8, qzeros, 1, scales, {}, 4, 8, false);
  for (int64_t i = 0; i < no_offset.numel(); ++i) {
    LLM_CHECK(no_offset.contiguous().data()[i] == -30.0f);  // 2 * (0 - 15)
  }
}

LLM_TEST(QuantFormats, AwqIsTheInverseOfAutoAwqPack) {
  const Grid g = make_grid(32, 16, 16, 4, 421, false, 0);
  std::vector<int32_t> qweight;
  std::vector<int32_t> qzeros;
  pack_awq(g, &qweight, &qzeros);
  const llm::Tensor got =
      llm::serialize::dequantize_awq(qweight, 32, 16, qzeros, g.scales, 16);
  expect_equal(got, expected_matrix(g), "AWQ");
  // Порядок нибблов существен: без него получилась бы другая матрица.
  LLM_EXPECT_THROWS(
      llm::serialize::dequantize_awq(qweight, 32, 12, qzeros, g.scales, 16));
}

LLM_TEST(QuantFormats, SafeTensorsReadsIntegersAndRefusesThemAsFloat) {
  const std::string path = "/tmp/llm_quant_i32.safetensors";
  NamedTensor ints;
  ints.name = "packed";
  ints.integer_shape = {2, 3};
  ints.integers = {1,   -1, 0x7FFFFFFF, static_cast<int32_t>(0x80000000u),
                   255, 0};
  NamedTensor floats;
  floats.name = "plain";
  floats.value = random_tensor(llm::Shape({2}), 5);
  llm::serialize::write_safetensors(path, {ints, floats});
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  LLM_CHECK(file.dtype("packed") == llm::serialize::SafeDtype::kI32);
  const std::vector<int32_t> back = file.read_int32("packed");
  LLM_CHECK((back == ints.integers));
  LLM_EXPECT_THROWS(file.read("packed"));
  LLM_EXPECT_THROWS(file.read_int32("plain"));
  std::remove(path.c_str());
}

namespace {

// Llama-подобная конфигурация малых размеров с описанием квантования.
std::string quant_llama(const std::string& quantization) {
  return std::string(
             "{\"model_type\":\"llama\",\"vocab_size\":16,\"hidden_size\":32,"
             "\"intermediate_size\":64,\"num_hidden_layers\":2,"
             "\"num_attention_heads\":4,\"num_key_value_heads\":2,"
             "\"rms_norm_eps\":1e-05,\"rope_theta\":10000.0,"
             "\"tie_word_embeddings\":false,\"max_position_embeddings\":64") +
         (quantization.empty() ? ""
                               : ",\"quantization_config\":" + quantization) +
         "}";
}

bool ends_with(const std::string& text, const char* suffix) {
  const std::string s(suffix);
  return text.size() >= s.size() &&
         text.compare(text.size() - s.size(), s.size(), s) == 0;
}

bool is_projection(const std::string& name) {
  return name.find(".layers.") != std::string::npos &&
         ends_with(name, "_proj.weight");
}

// Округление до сетки группы: значения из float-весов в целые, нули и масштабы
// по минимуму и максимуму столбца группы (как у любого асимметричного
// квантователя); возвращает то, во что файл разворачивается обратно.
Grid quantize_matrix(const llm::Tensor& weight_out_in, int64_t group_size,
                     int64_t bits, int32_t min_zero, bool shuffle = false) {
  const llm::Tensor w = weight_out_in.contiguous();
  Grid g;
  g.out = w.dim(0);
  g.in = w.dim(1);
  g.groups = g.in / group_size;
  const int32_t maxq = (1 << bits) - 1;
  g.q.assign(static_cast<std::size_t>(g.in * g.out), 0);
  g.zeros.assign(static_cast<std::size_t>(g.groups * g.out), 0);
  g.scales = llm::Tensor::zeros(llm::Shape({g.groups, g.out}));
  // Группа каждого входа: подряд, а при shuffle — вперемешку (desc_act).
  for (int64_t i = 0; i < g.in; ++i) {
    g.g_idx.push_back(static_cast<int32_t>(i / group_size));
  }
  if (shuffle) {
    llm::Rng rng(77);
    for (int64_t i = g.in - 1; i > 0; --i) {
      std::swap(g.g_idx[static_cast<std::size_t>(i)],
                g.g_idx[static_cast<std::size_t>(rng.index(i + 1))]);
    }
  }
  for (int64_t group = 0; group < g.groups; ++group) {
    for (int64_t o = 0; o < g.out; ++o) {
      float lo = 0.0f;
      float hi = 0.0f;
      for (int64_t i = 0; i < g.in; ++i) {
        if (g.g_idx[static_cast<std::size_t>(i)] != group) {
          continue;
        }
        lo = std::min(lo, w(o, i));
        hi = std::max(hi, w(o, i));
      }
      const float scale = std::max((hi - lo) / static_cast<float>(maxq), 1e-6f);
      const int32_t zero = std::min<int32_t>(
          maxq, std::max<int32_t>(
                    min_zero, static_cast<int32_t>(std::lround(-lo / scale))));
      g.scales(group, o) = scale;
      g.zeros[static_cast<std::size_t>(group * g.out + o)] = zero;
      for (int64_t i = 0; i < g.in; ++i) {
        if (g.g_idx[static_cast<std::size_t>(i)] != group) {
          continue;
        }
        const int32_t q = std::min<int32_t>(
            maxq,
            std::max<int32_t>(
                0, static_cast<int32_t>(std::lround(w(o, i) / scale)) + zero));
        g.q[static_cast<std::size_t>(i * g.out + o)] = q;
      }
    }
  }
  return g;
}

}  // namespace

LLM_TEST(QuantFormats, QuantizedFileImportsLikeItsDequantizedFloatTwin) {
  // Файл с упакованными матрицами проекций и тот же файл с уже развёрнутыми
  // float-матрицами обязаны давать одну и ту же модель: импорт видит разницу
  // только в способе разворачивания.
  for (int method = 0; method < 2; ++method) {
    const bool awq = method == 1;
    const std::string quant =
        awq ? "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":16,"
              "\"zero_point\":true,\"version\":\"gemm\"}"
            : "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":16,"
              "\"desc_act\":false,\"sym\":false}";
    const HfConfig config =
        llm::serialize::parse_hf_config(quant_llama(quant), "q", 64);
    LLM_CHECK(config.quant.method ==
              (awq ? QuantMethod::kAwq : QuantMethod::kGptq));
    LLM_CHECK_EQ(config.quant.group_size, static_cast<int64_t>(16));

    llm::nn::Model source(config.model, 9494);
    std::vector<llm::nn::NamedParameter> parameters = source.parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      llm::Tensor& t = parameters[i].value->value();
      const llm::Tensor values = random_tensor(t.shape(), 100 + i);
      if (parameters[i].name.find("norm") == std::string::npos) {
        for (int64_t k = 0; k < t.numel(); ++k) {
          t.data()[k] = values.data()[k] * 0.8f;
        }
      }
    }
    const std::vector<NamedTensor> plain =
        llm::serialize::export_hf_weights(&source);
    std::vector<NamedTensor> packed;
    std::vector<NamedTensor> twin;
    int64_t quantized = 0;
    for (std::size_t i = 0; i < plain.size(); ++i) {
      if (!is_projection(plain[i].name)) {
        packed.push_back(plain[i]);
        twin.push_back(plain[i]);
        continue;
      }
      const std::string base =
          plain[i].name.substr(0, plain[i].name.size() - 7);
      const Grid g = quantize_matrix(plain[i].value, 16, 4, awq ? 0 : 1, !awq);
      std::vector<int32_t> qweight;
      std::vector<int32_t> qzeros;
      if (awq) {
        pack_awq(g, &qweight, &qzeros);
      } else {
        pack_gptq(g, 4, true, &qweight, &qzeros);
      }
      NamedTensor w;
      w.name = base + ".qweight";
      w.integer_shape = {awq ? g.in : g.in / 8, awq ? g.out / 8 : g.out};
      w.integers = qweight;
      NamedTensor z;
      z.name = base + ".qzeros";
      z.integer_shape = {g.groups, g.out / 8};
      z.integers = qzeros;
      NamedTensor s;
      s.name = base + ".scales";
      s.value = g.scales;
      packed.push_back(w);
      packed.push_back(z);
      packed.push_back(s);
      if (!awq) {
        NamedTensor idx;
        idx.name = base + ".g_idx";
        idx.integer_shape = {g.in};
        idx.integers = g.g_idx;
        packed.push_back(idx);
      }
      NamedTensor dense;
      dense.name = plain[i].name;
      dense.value = expected_matrix(g);
      twin.push_back(dense);
      ++quantized;
    }
    LLM_CHECK_EQ(quantized, static_cast<int64_t>(14));

    const std::string path_a = "/tmp/llm_quant_packed.safetensors";
    const std::string path_b = "/tmp/llm_quant_twin.safetensors";
    llm::serialize::write_safetensors(path_a, packed);
    llm::serialize::write_safetensors(path_b, twin);
    const llm::serialize::SafeTensors file_a =
        llm::serialize::SafeTensors::load(path_a);
    const llm::serialize::SafeTensors file_b =
        llm::serialize::SafeTensors::load(path_b);

    llm::nn::Model from_packed(config.model, 1);
    llm::nn::Model from_twin(config.model, 2);
    const llm::serialize::HfImportReport report_a =
        llm::serialize::import_hf_weights(file_a, config, &from_packed);
    HfConfig dense_config = config;
    dense_config.quant = QuantInfo();
    const llm::serialize::HfImportReport report_b =
        llm::serialize::import_hf_weights(file_b, dense_config, &from_twin);
    LLM_CHECK_MSG(
        report_a.unused.empty(),
        "не прочитано: " << (report_a.unused.empty() ? std::string()
                                                     : report_a.unused[0]));
    LLM_CHECK(report_b.unused.empty());
    LLM_CHECK_EQ(report_a.values_copied, report_b.values_copied);

    const std::vector<int32_t> ids = {1, 5, 9, 3, 7, 2, 4, 8};
    const llm::Tensor a = from_packed.forward(ids, 1, 8).value().contiguous();
    const llm::Tensor b = from_twin.forward(ids, 1, 8).value().contiguous();
    const llm::Tensor c = source.forward(ids, 1, 8).value().contiguous();
    bool near_source = false;
    double gap = 0.0;
    for (int64_t i = 0; i < a.numel(); ++i) {
      LLM_CHECK_MSG(a.data()[i] == b.data()[i], (awq ? "AWQ" : "GPTQ")
                                                    << ", логит " << i);
      gap = std::max(gap,
                     static_cast<double>(std::fabs(a.data()[i] - c.data()[i])));
    }
    // Само квантование в четыре бита заметно меняет логиты: сравнение с
    // исходной моделью — только чтобы убедиться, что матрицы не нулевые.
    near_source = gap > 1e-4;
    LLM_CHECK_MSG(near_source, "логиты не отличаются от исходных вовсе");
    std::remove(path_a.c_str());
    std::remove(path_b.c_str());
  }
}

LLM_TEST(QuantFormats, ConfigIsReadWithRefusals) {
  const auto parse = [](const std::string& q) {
    return llm::serialize::parse_hf_config(quant_llama(q), "q", 64);
  };
  const HfConfig v1 = parse(
      "{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":128,"
      "\"desc_act\":true,\"sym\":true,\"true_sequential\":true,"
      "\"damp_percent\":0.01,\"lm_head\":false}");
  LLM_CHECK(v1.quant.zero_minus_one);
  LLM_CHECK_EQ(v1.quant.bits, static_cast<int64_t>(4));
  const HfConfig v2 = parse(
      "{\"quant_method\":\"gptq\",\"bits\":8,\"group_size\":-1,"
      "\"checkpoint_format\":\"gptq_v2\"}");
  LLM_CHECK(!v2.quant.zero_minus_one);
  LLM_CHECK_EQ(v2.quant.group_size, static_cast<int64_t>(-1));
  const HfConfig awq = parse(
      "{\"quant_method\":\"awq\",\"bits\":4,\"group_size\":64,"
      "\"zero_point\":true,\"version\":\"gemm\"}");
  LLM_CHECK(!awq.quant.zero_minus_one);

  LLM_EXPECT_THROWS(parse("{\"quant_method\":\"gptq\",\"bits\":3}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"checkpoint_format\":"
            "\"marlin\"}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"dynamic\":{\"x\":{}}}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"mystery\":1}"));
  LLM_EXPECT_THROWS(parse("{\"quant_method\":\"awq\",\"bits\":8}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"awq\",\"bits\":4,\"version\":\"gemv\"}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"awq\",\"bits\":4,\"zero_point\":false}"));
  LLM_EXPECT_THROWS(parse("{\"quant_method\":\"bitsandbytes\"}"));
}

LLM_TEST(QuantFormats, DirectCallsRefuseWhatTheyCannotRead) {
  const std::vector<int32_t> none;
  const llm::Tensor scales = llm::Tensor::full(llm::Shape({1, 8}), 1.0f);
  // Три бита упакованы через три слова, и такого разбора нет. Размеры подобраны
  // так, чтобы без этого отказа остальные проверки прошли: десять значений в
  // слове, десять выходов, одна группа.
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gptq(
      std::vector<int32_t>(10, 0), 1, 10, std::vector<int32_t>(1, 0), 1,
      llm::Tensor::full(llm::Shape({1, 10}), 1.0f), none, 3, 10, true));
  // g_idx неверной длины.
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gptq(
      std::vector<int32_t>(8, 0), 1, 8, std::vector<int32_t>(1, 0), 1, scales,
      std::vector<int32_t>(7, 0), 4, 8, true));
  // Номер группы вне диапазона.
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gptq(
      std::vector<int32_t>(8, 0), 1, 8, std::vector<int32_t>(1, 0), 1, scales,
      std::vector<int32_t>(8, 3), 4, 8, true));
  // Масштабы не той формы.
  LLM_EXPECT_THROWS(llm::serialize::dequantize_gptq(
      std::vector<int32_t>(8, 0), 1, 8, std::vector<int32_t>(1, 0), 2, scales,
      none, 4, 8, true));
}

LLM_TEST(QuantFormats, ViewHidesPackedTensorsAndServesRowsAndRefusesMisuse) {
  const Grid g = make_grid(16, 8, 8, 4, 431, false, 1);
  std::vector<int32_t> qweight;
  std::vector<int32_t> qzeros;
  pack_gptq(g, 4, true, &qweight, &qzeros);
  NamedTensor w;
  w.name = "m.qweight";
  w.integer_shape = {2, 8};
  w.integers = qweight;
  NamedTensor z;
  z.name = "m.qzeros";
  z.integer_shape = {g.groups, 1};
  z.integers = qzeros;
  NamedTensor s;
  s.name = "m.scales";
  s.value = g.scales;
  NamedTensor extra;
  extra.name = "m.bias";
  extra.value = random_tensor(llm::Shape({8}), 6);
  const std::string path = "/tmp/llm_quant_view.safetensors";
  llm::serialize::write_safetensors(path, {w, z, s, extra});
  const llm::serialize::SafeTensors file =
      llm::serialize::SafeTensors::load(path);
  QuantInfo info;
  info.method = QuantMethod::kGptq;
  info.bits = 4;
  info.group_size = 8;
  const llm::serialize::SafeTensors view =
      llm::serialize::quantized_view(file, info);
  LLM_CHECK(view.has("m.weight") && view.has("m.bias"));
  LLM_CHECK(!view.has("m.qweight") && !view.has("m.qzeros") &&
            !view.has("m.scales"));
  const llm::Tensor want = expected_matrix(g);
  expect_equal(view.read("m.weight"), want, "view");
  // Порционное чтение вычисляемой матрицы: строки (выходы) 2..4.
  const llm::Tensor rows = view.read_rows("m.weight", 2, 3);
  expect_equal(rows, want.slice(0, 2, 3).contiguous(), "строки");
  LLM_EXPECT_THROWS(view.read_rows("m.weight", 6, 3));
  // Без упакованных тензоров смотреть не на что.
  LLM_EXPECT_THROWS(llm::serialize::quantized_view(
      llm::serialize::SafeTensors::load(path).with_replaced(
          {"m.qweight", "m.qzeros", "m.scales"}, {}),
      info));
  // Метод не тот.
  QuantInfo none;
  LLM_EXPECT_THROWS(llm::serialize::quantized_view(file, none));
  // Вычисляемые тензоры переживают переименование (так читается модель с
  // изображениями, где текст лежит под приставкой).
  const llm::serialize::SafeTensors renamed =
      view.with_names([](const std::string& name) { return "pre." + name; });
  expect_equal(renamed.read("pre.m.weight"), want, "после переименования");
  // Восемь бит и нули без смещения (gptq_v2): размеры упаковки следуют из бит.
  {
    const Grid g8 = make_grid(16, 8, 8, 8, 441, false, 0);
    std::vector<int32_t> w8;
    std::vector<int32_t> z8;
    pack_gptq(g8, 8, false, &w8, &z8);
    NamedTensor a;
    a.name = "n.qweight";
    a.integer_shape = {4, 8};
    a.integers = w8;
    NamedTensor b;
    b.name = "n.qzeros";
    b.integer_shape = {g8.groups, 2};
    b.integers = z8;
    NamedTensor c;
    c.name = "n.scales";
    c.value = g8.scales;
    const std::string path8 = "/tmp/llm_quant_view8.safetensors";
    llm::serialize::write_safetensors(path8, {a, b, c});
    QuantInfo info8;
    info8.method = QuantMethod::kGptq;
    info8.bits = 8;
    info8.group_size = 8;
    info8.zero_minus_one = false;
    const llm::serialize::SafeTensors view8 = llm::serialize::quantized_view(
        llm::serialize::SafeTensors::load(path8), info8);
    expect_equal(view8.read("n.weight"), expected_matrix(g8), "8 бит, v2");
    std::remove(path8.c_str());
  }
  // Переименование и замена: скрывать нечего, имя занято.
  LLM_EXPECT_THROWS(file.with_replaced({"нет"}, {}));
  {
    llm::serialize::SafeTensors::Synthetic clash;
    clash.name = "m.bias";
    clash.shape = {1};
    clash.make = []() { return llm::Tensor::zeros(llm::Shape({1})); };
    LLM_EXPECT_THROWS(file.with_replaced({}, {clash}));
  }
  std::remove(path.c_str());
}

LLM_TEST(QuantFormats, MoreConfigRefusalsAndDefaults) {
  const auto parse = [](const std::string& q) {
    return llm::serialize::parse_hf_config(quant_llama(q), "q", 64);
  };
  // Умолчания: группа 128, формат gptq (нуль смещён), у AWQ четыре бита.
  const HfConfig plain = parse("{\"quant_method\":\"gptq\",\"bits\":4}");
  LLM_CHECK_EQ(plain.quant.group_size, static_cast<int64_t>(128));
  LLM_CHECK(plain.quant.zero_minus_one);
  const HfConfig awq = parse("{\"quant_method\":\"awq\"}");
  LLM_CHECK_EQ(awq.quant.bits, static_cast<int64_t>(4));
  LLM_CHECK_EQ(awq.quant.group_size, static_cast<int64_t>(128));
  // format и checkpoint_format: оба допустимы, расхождение — отказ.
  LLM_CHECK(!parse("{\"quant_method\":\"gptq\",\"bits\":4,\"format\":"
                   "\"gptq_v2\"}")
                 .quant.zero_minus_one);
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"format\":\"gptq_v2\","
            "\"checkpoint_format\":\"gptq\"}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"pack_dtype\":\"int64\"}"));
  LLM_EXPECT_THROWS(parse(
      "{\"quant_method\":\"gptq\",\"bits\":4,\"is_marlin_format\":true}"));
  LLM_EXPECT_THROWS(parse("{\"quant_method\":\"gptq\"}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"gptq\",\"bits\":4,\"group_size\":0}"));
  LLM_EXPECT_THROWS(parse("{\"quant_method\":\"awq\",\"do_fuse\":true}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"awq\",\"exllama_config\":{\"version\":1}}"));
  LLM_EXPECT_THROWS(
      parse("{\"quant_method\":\"awq\",\"backend\":\"llm-awq\"}"));
  LLM_CHECK(parse("{\"quant_method\":\"awq\",\"backend\":\"autoawq\"}")
                .quant.method == QuantMethod::kAwq);
}
