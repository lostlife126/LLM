#include "serialize/quant_formats.h"

#include <memory>

#include "core/check.h"

namespace llm {
namespace serialize {

namespace {

const int kAwqOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};

uint32_t as_unsigned(int32_t value) { return static_cast<uint32_t>(value); }

bool ends_with(const std::string& text, const std::string& suffix) {
  return text.size() >= suffix.size() &&
         text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

Tensor dequantize_gptq(const std::vector<int32_t>& qweight, int64_t weight_rows,
                       int64_t out_features, const std::vector<int32_t>& qzeros,
                       int64_t groups, const Tensor& scales,
                       const std::vector<int32_t>& g_idx, int64_t bits,
                       int64_t group_size, bool zero_minus_one) {
  LLM_CHECK_MSG(bits == 2 || bits == 4 || bits == 8,
                "GPTQ: " << bits
                         << " бит. Читаются 2, 4 и 8; у трёх бит упаковка по "
                            "тридцать два значения через три слова, и её "
                            "разбор мы не писали");
  const int64_t pack = 32 / bits;
  const int64_t in_features = weight_rows * pack;
  const uint32_t maxq = (1u << bits) - 1u;
  LLM_CHECK_MSG(
      static_cast<int64_t>(qweight.size()) == weight_rows * out_features,
      "GPTQ: qweight не соответствует форме");
  LLM_CHECK_MSG(out_features % pack == 0,
                "GPTQ: выходов " << out_features << " не кратно " << pack);
  LLM_CHECK_MSG(
      static_cast<int64_t>(qzeros.size()) == groups * (out_features / pack),
      "GPTQ: qzeros не соответствует форме");
  LLM_CHECK_MSG(scales.rank() == 2 && scales.dim(0) == groups &&
                    scales.dim(1) == out_features,
                "GPTQ: scales формы " << scales.shape() << ", а ждали ("
                                      << groups << ", " << out_features << ")");
  const int64_t size = group_size > 0 ? group_size : in_features;
  LLM_CHECK_MSG(
      g_idx.empty() || static_cast<int64_t>(g_idx.size()) == in_features,
      "GPTQ: g_idx длины " << g_idx.size() << ", а входов " << in_features);
  Tensor out = Tensor::uninitialized(Shape({out_features, in_features}));
  const Tensor scale = scales.contiguous();
  for (int64_t i = 0; i < in_features; ++i) {
    int64_t group =
        g_idx.empty() ? i / size : g_idx[static_cast<std::size_t>(i)];
    LLM_CHECK_MSG(group >= 0 && group < groups, "GPTQ: группа "
                                                    << group << " у входа " << i
                                                    << " вне 0.." << groups);
    const int64_t row = i / pack;
    const int64_t shift = bits * (i % pack);
    for (int64_t o = 0; o < out_features; ++o) {
      const uint32_t q =
          (as_unsigned(
               qweight[static_cast<std::size_t>(row * out_features + o)]) >>
           shift) &
          maxq;
      uint32_t zero = (as_unsigned(qzeros[static_cast<std::size_t>(
                           group * (out_features / pack) + o / pack)]) >>
                       (bits * (o % pack))) &
                      maxq;
      if (zero_minus_one) {
        // Нули хранятся уменьшенными на единицу; обрезка по maxq — часть
        // правила (в источнике она стоит ПОСЛЕ прибавления и названа
        // существенной).
        zero = (zero + 1u) & maxq;
      }
      out(o, i) =
          scale(group, o) * (static_cast<float>(q) - static_cast<float>(zero));
    }
  }
  return out;
}

Tensor dequantize_awq(const std::vector<int32_t>& qweight, int64_t in_features,
                      int64_t out_features, const std::vector<int32_t>& qzeros,
                      const Tensor& scales, int64_t group_size) {
  LLM_CHECK_MSG(out_features % 8 == 0,
                "AWQ: выходов " << out_features << " не кратно восьми");
  const int64_t size = group_size > 0 ? group_size : in_features;
  LLM_CHECK_MSG(in_features % size == 0,
                "AWQ: входов " << in_features << " не кратно группе " << size);
  const int64_t groups = in_features / size;
  LLM_CHECK_MSG(
      static_cast<int64_t>(qweight.size()) == in_features * (out_features / 8),
      "AWQ: qweight не соответствует форме");
  LLM_CHECK_MSG(
      static_cast<int64_t>(qzeros.size()) == groups * (out_features / 8),
      "AWQ: qzeros не соответствует форме");
  LLM_CHECK_MSG(scales.rank() == 2 && scales.dim(0) == groups &&
                    scales.dim(1) == out_features,
                "AWQ: scales формы " << scales.shape() << ", а ждали ("
                                     << groups << ", " << out_features << ")");
  const int64_t columns = out_features / 8;
  Tensor out = Tensor::uninitialized(Shape({out_features, in_features}));
  const Tensor scale = scales.contiguous();
  for (int64_t i = 0; i < in_features; ++i) {
    const int64_t group = i / size;
    for (int64_t col = 0; col < columns; ++col) {
      const uint32_t word =
          as_unsigned(qweight[static_cast<std::size_t>(i * columns + col)]);
      const uint32_t zero_word =
          as_unsigned(qzeros[static_cast<std::size_t>(group * columns + col)]);
      for (int k = 0; k < 8; ++k) {
        const int64_t o = col * 8 + kAwqOrder[k];
        const uint32_t q = (word >> (4 * k)) & 15u;
        const uint32_t zero = (zero_word >> (4 * k)) & 15u;
        out(o, i) = scale(group, o) *
                    (static_cast<float>(q) - static_cast<float>(zero));
      }
    }
  }
  return out;
}

SafeTensors quantized_view(const SafeTensors& file, const QuantInfo& info) {
  LLM_CHECK_MSG(
      info.method == QuantMethod::kGptq || info.method == QuantMethod::kAwq,
      "quantized_view: метод не GPTQ и не AWQ");
  const bool awq = info.method == QuantMethod::kAwq;
  // Набор, на который ссылаются вычисляемые тензоры: копия метаданных, данные
  // остаются в файлах.
  const std::shared_ptr<SafeTensors> base = std::make_shared<SafeTensors>(file);
  std::vector<std::string> hidden;
  std::vector<SafeTensors::Synthetic> added;
  const std::vector<std::string> names = file.names();
  for (std::size_t n = 0; n < names.size(); ++n) {
    if (!ends_with(names[n], ".qweight")) {
      continue;
    }
    const std::string prefix = names[n].substr(0, names[n].size() - 8);
    const std::string qw = prefix + ".qweight";
    const std::string qz = prefix + ".qzeros";
    const std::string sc = prefix + ".scales";
    const std::string gi = prefix + ".g_idx";
    LLM_CHECK_MSG(file.has(qz) && file.has(sc),
                  prefix << ": у qweight нет qzeros или scales");
    const SafeTensorEntry* wq = nullptr;
    const SafeTensorEntry* sq = nullptr;
    for (std::size_t i = 0; i < file.entries().size(); ++i) {
      if (file.entries()[i].name == qw) {
        wq = &file.entries()[i];
      } else if (file.entries()[i].name == sc) {
        sq = &file.entries()[i];
      }
    }
    LLM_CHECK_MSG(wq != nullptr && sq != nullptr && wq->shape.size() == 2 &&
                      sq->shape.size() == 2 && wq->dtype == SafeDtype::kI32,
                  prefix << ": qweight должен быть матрицей I32, scales — "
                            "матрицей");
    const int64_t bits = info.bits;
    int64_t in_features;
    int64_t out_features;
    if (awq) {
      LLM_CHECK_MSG(bits == 4, prefix << ": AWQ читается только в 4 бита");
      in_features = wq->shape[0];
      out_features = wq->shape[1] * 8;
    } else {
      LLM_CHECK_MSG(bits == 2 || bits == 4 || bits == 8,
                    prefix << ": GPTQ в " << bits << " бит не читается");
      in_features = wq->shape[0] * (32 / bits);
      out_features = wq->shape[1];
    }
    hidden.push_back(qw);
    hidden.push_back(qz);
    hidden.push_back(sc);
    const bool has_g = !awq && file.has(gi);
    if (has_g) {
      hidden.push_back(gi);
    }
    SafeTensors::Synthetic made;
    made.name = prefix + ".weight";
    made.shape = {out_features, in_features};
    const int64_t group_size = info.group_size;
    const bool minus_one = info.zero_minus_one;
    const int64_t groups = sq->shape[0];
    const int64_t weight_rows = wq->shape[0];
    made.make = [=]() -> Tensor {
      const std::vector<int32_t> packed = base->read_int32(qw);
      const std::vector<int32_t> zeros = base->read_int32(qz);
      const Tensor scale = base->read(sc);
      if (awq) {
        return dequantize_awq(packed, in_features, out_features, zeros, scale,
                              group_size);
      }
      std::vector<int32_t> index;
      if (has_g) {
        index = base->read_int32(gi);
      }
      const Tensor result =
          dequantize_gptq(packed, weight_rows, out_features, zeros, groups,
                          scale, index, bits, group_size, minus_one);
      // Форма, объявленная читателю заранее, и форма настоящей матрицы обязаны
      // совпасть: иначе размеры, по которым выбирались строки, не те.
      LLM_CHECK_MSG(
          result.dim(0) == out_features && result.dim(1) == in_features,
          prefix << ".weight: объявлена форма (" << out_features << ", "
                 << in_features << "), получилась " << result.shape());
      return result;
    };
    added.push_back(made);
  }
  LLM_CHECK_MSG(!added.empty(),
                "в файле нет ни одной упакованной матрицы (*.qweight), хотя "
                "quantization_config говорит о "
                    << (awq ? "AWQ" : "GPTQ"));
  return file.with_replaced(hidden, added);
}

}  // namespace serialize
}  // namespace llm
