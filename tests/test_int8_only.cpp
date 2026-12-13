// Модель, у которой float-весов нет вовсе (WeightStorage::kInt8Only).
//
// Режим заведён ради вместимости: квантованная копия РЯДОМ с float-весом
// (pack_int8) памяти не экономит, и модель, не помещающаяся в float, не
// поместилась бы и так. Здесь проверяется то, что делает режим настоящим:
//
//   - матрицы не существуют во float ни в какой момент, кроме той одной,
//     которая прямо сейчас читается из файла;
//   - загруженная таким образом модель считает ТО ЖЕ САМОЕ, что обычная модель
//     с квантованной копией, — до бита, потому что квантуют их одной функцией;
//   - всё, что требует float-веса, ОТКАЗЫВАЕТ с понятным сообщением, а не
//     падает на пустом тензоре.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "autograd/node.h"
#include "core/check.h"
#include "core/int8.h"
#include "core/random.h"
#include "gradcheck.h"
#include "nn/kv_cache.h"
#include "nn/model.h"
#include "ops/matmul.h"
#include "serialize/checkpoint.h"
#include "testing.h"

namespace {

using llm::autograd::Var;
using llm::nn::Linear;
using llm::nn::Model;
using llm::nn::ModelConfig;
using llm::nn::WeightStorage;
using llm::testing::random_tensor;

int64_t matrix_bytes(int64_t depth, int64_t width) {
  return width * depth + width * llm::quant_blocks(depth) * 4;
}

// Какие матрицы квантуются и сколько они занимают: тот же список, что у
// pack_int8 (роутер, вентиль общего эксперта, beta и decay остаются float).
// Нарочно выписан здесь заново, а не взят из кода модели: проверка, читающая
// список у проверяемого, проверяла бы его с самим собой.
void quantised_matrices(const ModelConfig& config, int64_t* bytes,
                        int64_t* numel) {
  const int64_t d = config.d_model;
  int64_t total_bytes = 0;
  int64_t total_numel = 0;
  const auto add = [&](int64_t depth, int64_t width) {
    total_bytes += matrix_bytes(depth, width);
    total_numel += depth * width;
  };
  // Выходная проекция — матрица (d_model, словарь) и при связанных
  // эмбеддингах (квантованная копия таблицы), и при отдельной голове.
  add(d, config.vocab_size);
  for (int64_t layer = 0; layer < config.n_layers; ++layer) {
    if (config.layer_kind(layer) == llm::nn::LayerKind::kAttention) {
      add(d, config.query_width());
      add(d, config.kv_dim());
      add(d, config.kv_dim());
      add(config.attention_dim(), d);
    } else {
      add(d, config.linear_conv_dim());
      add(d, config.linear_v_dim());
      add(config.linear_v_dim(), d);
    }
    if (config.layer_is_sparse(layer)) {
      for (int64_t e = 0; e < config.moe_experts; ++e) {
        add(d, config.moe_hidden);
        add(d, config.moe_hidden);
        add(config.moe_hidden, d);
      }
      if (config.moe_shared_hidden != 0) {
        add(d, config.moe_shared_hidden);
        add(d, config.moe_shared_hidden);
        add(config.moe_shared_hidden, d);
      }
    } else {
      add(d, config.ffn_hidden);
      add(d, config.ffn_hidden);
      add(config.ffn_hidden, d);
    }
  }
  *bytes = total_bytes;
  *numel = total_numel;
}

ModelConfig dense_config() {
  ModelConfig config;
  config.vocab_size = 96;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.max_seq_len = 40;
  config.ffn_hidden = 128;
  config.validate();
  return config;
}

double spread_of(const llm::Tensor& tensor) {
  float low = tensor.data()[0];
  float high = tensor.data()[0];
  for (int64_t i = 0; i < tensor.numel(); ++i) {
    low = tensor.data()[i] < low ? tensor.data()[i] : low;
    high = tensor.data()[i] > high ? tensor.data()[i] : high;
  }
  return static_cast<double>(high) - static_cast<double>(low);
}

double worst_difference(const llm::Tensor& a, const llm::Tensor& b) {
  double worst = 0.0;
  for (int64_t i = 0; i < a.numel(); ++i) {
    const double d = std::fabs(static_cast<double>(a.data()[i]) -
                               static_cast<double>(b.data()[i]));
    worst = worst > d ? worst : d;
  }
  return worst;
}

bool bitwise_equal(const llm::Tensor& a, const llm::Tensor& b) {
  if (a.numel() != b.numel()) {
    return false;
  }
  for (int64_t i = 0; i < a.numel(); ++i) {
    if (a.data()[i] != b.data()[i]) {
      return false;
    }
  }
  return true;
}

// Матрица, восстановленная из квантованного хранилища: то, что видит float-GEMM
// после восстановления.
llm::Tensor restored(const llm::Int8Weights& packed) {
  llm::Tensor out =
      llm::Tensor::zeros(llm::Shape({packed.depth, packed.width}));
  const int64_t blocks = llm::quant_blocks(packed.depth);
  std::vector<float> column(static_cast<std::size_t>(packed.depth));
  for (int64_t j = 0; j < packed.width; ++j) {
    llm::dequantize_row_int8(packed.values.data() + j * packed.depth,
                             packed.scales.data() + j * blocks, packed.depth,
                             column.data());
    for (int64_t i = 0; i < packed.depth; ++i) {
      out(i, j) = column[static_cast<std::size_t>(i)];
    }
  }
  return out;
}

// Логиты декодирования по одному токену через кэш.
std::vector<float> decode(const Model& model, const ModelConfig& config,
                          int steps) {
  const llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache(config, 1);
  std::vector<float> all;
  for (int step = 0; step < steps; ++step) {
    const std::vector<int32_t> id(
        1, static_cast<int32_t>((step * 7 + 3) % config.vocab_size));
    const llm::Tensor logits =
        model.forward_last(id, 1, 1, cache.length(), &cache).value();
    all.insert(all.end(), logits.data(), logits.data() + logits.numel());
  }
  return all;
}

// Записывает чекпоинт случайной модели и возвращает путь.
std::string write_checkpoint(const ModelConfig& config, const char* name) {
  const std::string path = std::string("/tmp/llm_int8_only_") + name + ".llmw";
  Model source(config, 5150);
  // Свободные члены у свежей модели нулевые, и потерять их было бы невидимо.
  // Заполняются значениями, заметными на фоне логитов.
  std::vector<llm::nn::NamedParameter> parameters = source.parameters();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (parameters[i].name.find(".bias") != std::string::npos) {
      llm::Tensor& value = parameters[i].value->value();
      for (int64_t k = 0; k < value.numel(); ++k) {
        value.data()[k] = 0.5f + 0.01f * static_cast<float>(k % 7);
      }
    }
  }
  llm::serialize::save_checkpoint(path, &source, 7);
  return path;
}

}  // namespace

LLM_TEST(Int8Only, DequantisedMatmulEqualsMatmulOnRestoredWeightsBitForBit) {
  // Восстановление идёт кусками по столбцам, а float-GEMM по построению не
  // зависит от того, как разрезана ось столбцов. Проверяется ЭТО, а не
  // «близко»: иначе разрез куска тихо менял бы ответы.
  //
  // Глубина подобрана так, чтобы кусков вышло несколько: кусок — это
  // (1 << 20) / k столбцов, при k = 1500 это 699, а столбцов 1400, то есть
  // три куска, последний из двух столбцов. На одном куске проверка не видела
  // бы ошибок на стыках.
  const int64_t k = 1500;
  const int64_t n = 1400;
  LLM_CHECK_MSG((1 << 20) / k < n, "кусок не короче матрицы — стыков нет");
  const llm::Tensor weight = random_tensor(llm::Shape({k, n}), 9301);
  const llm::Int8Weights packed = llm::quantize_weights_int8(weight);
  const llm::Tensor full = restored(packed);

  // Сторож: квантование действительно что-то изменило.
  LLM_CHECK_MSG(!bitwise_equal(weight, full),
                "восстановленная матрица совпала с исходной — сверять нечего");

  const llm::Tensor flat = random_tensor(llm::Shape({5, k}), 9302);
  const llm::Tensor deep = random_tensor(llm::Shape({2, 3, k}), 9303);
  const llm::Tensor one = random_tensor(llm::Shape({1, k}), 9304);
  const llm::Tensor* inputs[] = {&flat, &deep, &one};
  for (int i = 0; i < 3; ++i) {
    const llm::Tensor expected = llm::ops::matmul(*inputs[i], full);
    const llm::Tensor actual =
        llm::ops::matmul_dequantized(*inputs[i], packed.matrix());
    LLM_CHECK_MSG(bitwise_equal(expected, actual),
                  "вход " << i << ": результат расходится с умножением на "
                          << "восстановленную матрицу");
    LLM_CHECK_MSG(spread_of(actual) > 1.0, "результат вырожден");
  }
}

LLM_TEST(Int8Only, LinearMatchesTheFloatLayerWithAPackedCopyBitForBit) {
  // Слой без float-веса, загруженный через слот, обязан считать ровно то же,
  // что обычный слой с квантованной копией: квантуются они одной функцией.
  llm::Rng rng(9305);
  Linear plain(70, 9, 0.5f, &rng);
  Linear packed = plain;
  packed.pack_int8();

  // Слой без float-веса: заводится пустым, вес кладётся через слот.
  Linear only(70, 9, 0.5f, &rng, false, WeightStorage::kInt8Only);
  LLM_CHECK(only.quantized_only());
  std::vector<llm::nn::NamedParameter> source_slots;
  plain.collect("lin", &source_slots);
  std::vector<llm::nn::NamedParameter> slots;
  only.collect("lin", &slots);
  LLM_CHECK_EQ(slots.size(), static_cast<std::size_t>(1));
  LLM_CHECK_MSG(slots[0].quantized != nullptr && slots[0].value == nullptr,
                "слот слоя без float-веса должен быть квантованным");
  llm::nn::assign_weight(slots[0], source_slots[0].value->value(), "lin");

  const llm::autograd::NoGradGuard no_grad;
  // Порог записан ЧИСЛОМ, как и у kInt8MaxRows: тест, читающий константу,
  // двигался бы вместе с ней и проверял код сам с собой. 16 — результат
  // замера (см. kInt8OnlyMaxRows).
  const int64_t measured_threshold = 16;
  LLM_CHECK_EQ(llm::nn::kInt8OnlyMaxRows, measured_threshold);

  const llm::Int8Weights reference =
      llm::quantize_weights_int8(source_slots[0].value->value());
  const llm::Tensor full = restored(reference);

  for (int64_t rows : {1, 2, 3, 16, 17, 40}) {
    const llm::Tensor input = random_tensor(llm::Shape({rows, 70}),
                                            9306 + static_cast<uint64_t>(rows));
    const llm::Tensor actual = only.forward(Var::constant(input)).value();
    if (rows <= measured_threshold) {
      // Целочисленный проход: тот же, что у обычного слоя с копией, но у
      // обычного слоя он включается только при rows <= 2 — потому сверка
      // идёт напрямую с matmul_int8 на тех же квантованных весах.
      const llm::Tensor expected =
          llm::ops::matmul_int8(input, reference.matrix());
      LLM_CHECK_MSG(bitwise_equal(expected, actual),
                    "при " << rows << " строках результат расходится с "
                           << "целочисленным проходом");
      if (rows <= llm::nn::kInt8MaxRows) {
        LLM_CHECK_MSG(
            bitwise_equal(packed.forward(Var::constant(input)).value(), actual),
            "при " << rows << " строках слой без float-веса разошёлся с "
                   << "обычным слоем с квантованной копией");
      }
    } else {
      // Больше порога: восстановление и float-GEMM.
      const llm::Tensor expected = llm::ops::matmul(input, full);
      LLM_CHECK_MSG(bitwise_equal(expected, actual),
                    "при " << rows << " строках результат расходится с "
                           << "умножением на восстановленную матрицу");
      // Сторож: на этом числе строк целочисленный проход дал бы ДРУГОЕ — иначе
      // порог не проверен, а просто совпали два пути.
      LLM_CHECK_MSG(
          !bitwise_equal(llm::ops::matmul_int8(input, reference.matrix()),
                         actual),
          "при " << rows << " строках оба пути дали одно и то же");
    }
  }
}

LLM_TEST(Int8Only, RefusesWhatNeedsFloatWeights) {
  // Всё, что требует float-вес, обязано отказывать с сообщением, а не падать на
  // пустом тензоре или молча давать неверный результат.
  llm::Rng rng(9307);
  Linear only(70, 9, 0.5f, &rng, false, WeightStorage::kInt8Only);
  const llm::Tensor input = random_tensor(llm::Shape({1, 70}), 9308);

  // Веса ещё не загружены.
  {
    const llm::autograd::NoGradGuard no_grad;
    LLM_EXPECT_THROWS(only.forward(Var::constant(input)));
  }

  std::vector<llm::nn::NamedParameter> slots;
  only.collect("lin", &slots);
  llm::nn::assign_weight(slots[0], random_tensor(llm::Shape({70, 9}), 9309),
                         "lin");

  // Градиент считать не к чему.
  LLM_CHECK(llm::autograd::grad_enabled());
  LLM_EXPECT_THROWS(only.forward(Var::constant(input)));
  // Адаптер и половинная копия вплавлять и делать не из чего.
  LLM_EXPECT_THROWS(only.enable_lora(4, 8.0f, &rng));
  LLM_EXPECT_THROWS(only.pack_half());
  // А вот сброс копии не должен уничтожать единственный вес.
  only.drop_int8();
  {
    const llm::autograd::NoGradGuard no_grad;
    LLM_CHECK_MSG(only.forward(Var::constant(input)).value().numel() == 9,
                  "после drop_int8 слой без float-веса потерял вес");
  }

  // Неверная форма при загрузке.
  LLM_EXPECT_THROWS(llm::nn::assign_weight(
      slots[0], random_tensor(llm::Shape({9, 70}), 1), "lin"));

  // Модель целиком.
  const ModelConfig config = dense_config();
  Model model(config, 1, WeightStorage::kInt8Only);
  LLM_CHECK(model.weights_quantized_only());
  LLM_EXPECT_THROWS(model.parameters());
  LLM_EXPECT_THROWS(model.trainable_parameters());
  LLM_EXPECT_THROWS(llm::serialize::save_checkpoint(
      "/tmp/llm_int8_only_refused.llmw", &model, 0));
  std::remove("/tmp/llm_int8_only_refused.llmw");
  // Слоты — единственный способ добраться до весов — при этом работают.
  LLM_CHECK(!model.weight_slots().empty());
}

LLM_TEST(Int8Only, CheckpointLoadsStraightIntoAQuantisedModel) {
  // Главная проверка шага: чекпоинт загружен в модель БЕЗ float-весов, и она
  // считает то же самое, что обычная модель с квантованной копией, — до бита.
  // Четыре конфигурации: связанные эмбеддинги (квантованная таблица), отдельная
  // голова, разреженная модель с общим экспертом (роутер остаётся float) и
  // гибридная с линейным вниманием (beta и decay остаются float).
  ModelConfig untied = dense_config();
  untied.tie_embeddings = false;
  untied.validate();
  ModelConfig shared = ModelConfig::moe_nano();
  shared.moe_shared_hidden = 64;
  shared.validate();
  ModelConfig hybrid = ModelConfig::qwen();
  // Свободные члены у q, k, v: float-вектор рядом с квантованной матрицей.
  // Без этой конфигурации порча «свободный член забыт» не видна — ни в одной
  // из остальных его нет.
  ModelConfig biased = dense_config();
  biased.qk_norm = true;
  biased.attention_qkv_bias = true;
  biased.validate();

  const ModelConfig configs[] = {dense_config(), untied, shared, hybrid,
                                 biased};
  const char* const names[] = {"плотная", "без связанных эмбеддингов",
                               "разреженная с общим экспертом", "гибридная",
                               "со свободными членами"};
  for (int c = 0; c < 5; ++c) {
    const std::string path = write_checkpoint(configs[c], "load");

    Model reference(configs[c], 0);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &reference),
                 static_cast<int64_t>(7));
    reference.pack_int8();

    Model only(configs[c], 0, WeightStorage::kInt8Only);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(path, &only),
                 static_cast<int64_t>(7));

    const std::vector<float> expected = decode(reference, configs[c], 8);
    const std::vector<float> actual = decode(only, configs[c], 8);
    LLM_CHECK(expected.size() == actual.size());
    bool anything_nonzero = false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      LLM_CHECK_MSG(expected[i] == actual[i],
                    names[c] << ", элемент " << i << ": "
                             << "логит модели без float-весов разошёлся с "
                             << "обычной моделью с квантованной копией");
      anything_nonzero = anything_nonzero || expected[i] != 0.0f;
    }
    LLM_CHECK_MSG(anything_nonzero, names[c] << ": логиты нулевые");
    std::remove(path.c_str());
  }
}

LLM_TEST(Int8Only, PromptPassIsCloseToFloat) {
  // Разбор затравки идёт по тому же квантованному хранилищу, но другим путём:
  // при строках больше порога — восстановление и float-GEMM, при меньших —
  // целочисленный проход. Оба обязаны лежать рядом с float-моделью. Порог
  // снят измерением на этой конфигурации; сторож — что отличие есть.
  const ModelConfig config = dense_config();
  const std::string path = write_checkpoint(config, "prompt");
  Model plain(config, 0);
  llm::serialize::load_checkpoint(path, &plain);
  Model only(config, 0, WeightStorage::kInt8Only);
  llm::serialize::load_checkpoint(path, &only);

  const llm::autograd::NoGradGuard no_grad;
  // 6 токенов — целочисленный проход (6 <= 16), 30 — восстановление.
  for (int64_t length : {6, 30}) {
    std::vector<int32_t> prompt;
    for (int64_t i = 0; i < length; ++i) {
      prompt.push_back(static_cast<int32_t>((i * 11 + 5) % config.vocab_size));
    }
    const llm::Tensor a = plain.forward_last(prompt, 1, length, 0).value();
    const llm::Tensor b = only.forward_last(prompt, 1, length, 0).value();
    LLM_CHECK_MSG(worst_difference(a, b) < 0.01 * spread_of(a),
                  "затравка из " << length << " токенов ушла от float");
    LLM_CHECK_MSG(!bitwise_equal(a, b),
                  "затравка из " << length << " токенов совпала с float до "
                                 << "бита — квантование не включилось");
  }
  std::remove(path.c_str());
}

LLM_TEST(Int8Only, WeightBytesAreTheFloatRestPlusTheQuantisedMatrices) {
  // Сколько занимает модель — то, ради чего режим заведён, и проверяется оно
  // ЧИСЛОМ, а не «меньше, чем было». float_bytes обязан быть ровно четырьмя
  // байтами на каждый параметр, который не квантуется (эмбеддинги, нормировки,
  // роутер, вентиль, beta и decay), а quantized_bytes — ровно квантованными
  // матрицами: ни одна матрица не существует в двух видах сразу.
  ModelConfig shared = ModelConfig::moe_nano();
  shared.moe_shared_hidden = 64;
  shared.validate();
  const ModelConfig configs[] = {dense_config(), shared, ModelConfig::qwen()};

  for (int c = 0; c < 3; ++c) {
    int64_t quantised_bytes = 0;
    int64_t quantised_numel = 0;
    quantised_matrices(configs[c], &quantised_bytes, &quantised_numel);

    Model plain(configs[c], 0);
    LLM_CHECK_EQ(plain.weight_bytes().float_bytes, plain.parameter_count() * 4);
    LLM_CHECK_EQ(plain.weight_bytes().quantized_bytes, static_cast<int64_t>(0));

    Model only(configs[c], 0, WeightStorage::kInt8Only);
    const std::string path = write_checkpoint(configs[c], "bytes");
    llm::serialize::load_checkpoint(path, &only);
    std::remove(path.c_str());

    // Параметров столько же: режим хранения их числа не меняет.
    LLM_CHECK_EQ(only.parameter_count(), plain.parameter_count());

    const Model::WeightBytes bytes = only.weight_bytes();
    // Что остаётся float. Выходная матрица (d_model, словарь) входит в
    // quantised_numel всегда, но по-разному связана с параметрами:
    //   - отдельная голова: это настоящий параметр модели, и он квантован, то
    //     есть из float-части вычитается целиком;
    //   - связанные эмбеддинги: это КОПИЯ таблицы, не параметр. Сама таблица
    //     остаётся float (она нужна как таблица строк на входе), поэтому из
    //     float-части вычитаются только матрицы слоёв.
    const int64_t output_numel = configs[c].vocab_size * configs[c].d_model;
    const int64_t quantised_parameters = configs[c].tie_embeddings
                                             ? quantised_numel - output_numel
                                             : quantised_numel;
    const int64_t expected_float =
        (only.parameter_count() - quantised_parameters) * 4;
    LLM_CHECK_MSG(bytes.float_bytes == expected_float,
                  "конфигурация " << c << ": float-частей " << bytes.float_bytes
                                  << " байт, ожидалось " << expected_float);
    LLM_CHECK_MSG(bytes.quantized_bytes == quantised_bytes,
                  "конфигурация " << c << ": квантованных "
                                  << bytes.quantized_bytes
                                  << " байт, ожидалось " << quantised_bytes);
    // Главное: вместе это МЕНЬШЕ float-модели. Без этого режим был бы
    // бессмыслен.
    LLM_CHECK_MSG(bytes.float_bytes + bytes.quantized_bytes <
                      plain.weight_bytes().float_bytes,
                  "конфигурация " << c << ": модель без float-весов не "
                                  << "меньше обычной");
    // prepare_inference не должен делать вторую float-копию таблицы.
    only.prepare_inference();
    LLM_CHECK_EQ(only.prepared_table_bytes(), static_cast<int64_t>(0));
    // А у обычной модели та же операция копию делает — иначе проверка выше
    // ничего бы не ловила.
    if (configs[c].tie_embeddings) {
      plain.prepare_inference();
      LLM_CHECK_MSG(plain.prepared_table_bytes() > 0,
                    "у обычной модели prepare_inference копии не сделал");
    }
  }
}

// --- Квантованный чекпоинт на диске ------------------------------------------

namespace {

std::vector<char> read_bytes(const std::string& path) {
  std::ifstream file(path.c_str(), std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
}

void write_bytes(const std::string& path, const std::vector<char>& bytes) {
  std::ofstream file(path.c_str(), std::ios::binary);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Позиция первого вхождения образца в байтах файла; минус единица, если нет.
long find_pattern(const std::vector<char>& bytes, const std::string& pattern) {
  for (std::size_t i = 0; i + pattern.size() <= bytes.size(); ++i) {
    if (std::equal(pattern.begin(), pattern.end(), bytes.begin() + i)) {
      return static_cast<long>(i);
    }
  }
  return -1;
}

}  // namespace

LLM_TEST(Int8Only, QuantisedCheckpointRoundTripsBitForBit) {
  // float-файл -> модель без float-весов -> квантованный файл -> такая же
  // модель. Хранилище обязано совпасть побайтово, а логиты — до бита; причём
  // исходная модель после записи ОБЯЗАНА остаться рабочей: обход слотов при
  // записи сбрасывает квантованную выходную проекцию, и без достройки модель,
  // которую только что сохранили, считала бы уже иначе.
  ModelConfig untied = dense_config();
  untied.tie_embeddings = false;
  untied.validate();
  ModelConfig shared = ModelConfig::moe_nano();
  shared.moe_shared_hidden = 64;
  shared.validate();
  ModelConfig biased = dense_config();
  biased.qk_norm = true;
  biased.attention_qkv_bias = true;
  biased.validate();

  const ModelConfig configs[] = {dense_config(), untied, shared,
                                 ModelConfig::qwen(), biased};
  const char* const names[] = {"плотная", "без связанных эмбеддингов",
                               "разреженная с общим экспертом", "гибридная",
                               "со свободными членами"};
  for (int c = 0; c < 5; ++c) {
    const std::string float_path = write_checkpoint(configs[c], "q_source");
    const std::string quantised_path = float_path + ".llmq";

    Model first(configs[c], 0, WeightStorage::kInt8Only);
    llm::serialize::load_checkpoint(float_path, &first);
    llm::serialize::save_quantized_checkpoint(quantised_path, &first, 7);

    Model second(configs[c], 0, WeightStorage::kInt8Only);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(quantised_path, &second),
                 static_cast<int64_t>(7));

    // Хранилище: каждый слот совпадает. Слоты берутся ПОСЛЕ записи: обход
    // сбрасывает копию выходной проекции, и finish_loading ниже её достраивает.
    std::vector<llm::nn::NamedParameter> a = first.weight_slots();
    std::vector<llm::nn::NamedParameter> b = second.weight_slots();
    LLM_CHECK(a.size() == b.size());
    int quantised_slots = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].quantized != nullptr) {
        ++quantised_slots;
        LLM_CHECK_MSG(a[i].quantized->values == b[i].quantized->values &&
                          a[i].quantized->scales == b[i].quantized->scales,
                      names[c] << ": матрица " << a[i].name
                               << " разошлась после записи и чтения");
      } else {
        LLM_CHECK_MSG(bitwise_equal(a[i].value->value(), b[i].value->value()),
                      names[c] << ": параметр " << a[i].name << " разошёлся");
      }
    }
    LLM_CHECK_MSG(quantised_slots > 0,
                  "квантованных слотов нет — сверять нечего");
    first.finish_loading();
    second.finish_loading();

    const std::vector<float> expected = decode(first, configs[c], 8);
    const std::vector<float> actual = decode(second, configs[c], 8);
    LLM_CHECK(expected.size() == actual.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      LLM_CHECK_MSG(expected[i] == actual[i],
                    names[c] << ", логит " << i << " разошёлся");
    }
    std::remove(float_path.c_str());
    std::remove(quantised_path.c_str());
  }
}

LLM_TEST(Int8Only, ModelStaysUsableAfterItWasSaved) {
  // Отдельно от круговой проверки, и не зря: там исходная модель после записи
  // сверяется со второй, а вторая могла бы ошибаться так же. Здесь модель до
  // записи и после обязана считать одно и то же до бита.
  const ModelConfig config = dense_config();
  const std::string float_path = write_checkpoint(config, "q_after");
  const std::string quantised_path = float_path + ".llmq";

  Model model(config, 0, WeightStorage::kInt8Only);
  llm::serialize::load_checkpoint(float_path, &model);
  const std::vector<float> before = decode(model, config, 6);
  llm::serialize::save_quantized_checkpoint(quantised_path, &model, 0);
  const std::vector<float> after = decode(model, config, 6);
  LLM_CHECK(before.size() == after.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    LLM_CHECK_MSG(before[i] == after[i],
                  "логит " << i << " изменился после сохранения модели");
  }
  std::remove(float_path.c_str());
  std::remove(quantised_path.c_str());
}

LLM_TEST(Int8Only, QuantisedCheckpointIsSmallAndKnownByItsMark) {
  const ModelConfig config = dense_config();
  const std::string float_path = write_checkpoint(config, "q_size");
  const std::string quantised_path = float_path + ".llmq";
  Model model(config, 0, WeightStorage::kInt8Only);
  llm::serialize::load_checkpoint(float_path, &model);
  llm::serialize::save_quantized_checkpoint(quantised_path, &model, 0);

  LLM_CHECK(!llm::serialize::checkpoint_is_quantized(float_path));
  LLM_CHECK(llm::serialize::checkpoint_is_quantized(quantised_path));
  // Конфигурация читается из квантованного файла так же, как из float.
  LLM_CHECK(llm::serialize::read_config(quantised_path) == config);

  const std::size_t float_size = read_bytes(float_path).size();
  const std::size_t quantised_size = read_bytes(quantised_path).size();
  // Порог по построению: матрицы дают в этой конфигурации около 3/4 всех
  // значений и сжимаются в 3.56 раза, а таблица эмбеддингов остаётся float.
  LLM_CHECK_MSG(quantised_size * 10 < float_size * 5,
                "квантованный файл " << quantised_size << " байт не меньше "
                                     << "половины float-файла " << float_size);
  // Сторож: файл не пустой и не усечён до заголовка.
  LLM_CHECK_MSG(quantised_size > float_size / 10,
                "квантованный файл подозрительно мал");

  // Обычную модель из него не заполнить, и записать квантованный файл из
  // обычной модели нельзя.
  Model plain(config, 0);
  // Отказ проверяется ПО ПРИЧИНЕ, а не по самому факту: без этого явная
  // проверка «квантованный файл — не в обычную модель» была бы избыточной
  // защитой в глубину — загрузка упала бы позже на несовпадении вида записи, —
  // и порча, убирающая её, проходила бы незамеченной. Так оно и вышло.
  bool refused_for_the_right_reason = false;
  try {
    llm::serialize::load_checkpoint(quantised_path, &plain);
  } catch (const llm::CheckFailure& error) {
    refused_for_the_right_reason =
        std::string(error.what())
            .find(
                "квантованный чекпоинт, а модель в "
                "памяти обычная") != std::string::npos;
  }
  LLM_CHECK_MSG(refused_for_the_right_reason,
                "загрузка в обычную модель отказала не по той причине");
  LLM_EXPECT_THROWS(llm::serialize::save_quantized_checkpoint(
      quantised_path + "2", &plain, 0));
  std::remove((quantised_path + "2").c_str());
  std::remove(float_path.c_str());
  std::remove(quantised_path.c_str());
}

LLM_TEST(Int8Only, QuantisedCheckpointRefusesWhatItCannotTrust) {
  const ModelConfig config = dense_config();
  const std::string float_path = write_checkpoint(config, "q_bad");
  const std::string good_path = float_path + ".llmq";
  Model source(config, 0, WeightStorage::kInt8Only);
  llm::serialize::load_checkpoint(float_path, &source);
  llm::serialize::save_quantized_checkpoint(good_path, &source, 7);
  const std::vector<char> good = read_bytes(good_path);
  const std::string bad_path = float_path + ".bad.llmq";
  const auto loads = [&](const std::vector<char>& bytes) {
    write_bytes(bad_path, bytes);
    Model target(config, 0, WeightStorage::kInt8Only);
    llm::serialize::load_checkpoint(bad_path, &target);
  };
  // Сторож: целый файл читается — иначе все отказы ниже могли бы быть
  // следствием одной поломки в самой проверке.
  loads(good);

  // Размер блока записан сразу за шагом (int64 7, затем int32 32). Файл,
  // записанный с другим блоком, прочитался бы по нашему и дал связные числа.
  std::string step_and_block(8, '\0');
  step_and_block[0] = 7;
  step_and_block += std::string("\x20\0\0\0", 4);
  const long block_at = find_pattern(good, step_and_block);
  LLM_CHECK_MSG(block_at >= 0, "блок квантования в файле не найден");
  std::vector<char> other_block = good;
  other_block[static_cast<std::size_t>(block_at) + 8] = 64;
  LLM_EXPECT_THROWS(loads(other_block));

  // Усечённый файл.
  std::vector<char> truncated(good.begin(), good.begin() + good.size() / 2);
  LLM_EXPECT_THROWS(loads(truncated));

  // Вид записи: после имени первой записи (token_embedding — float) стоит байт
  // вида. Перевёрнутый в «квантованный», он обязан отвергаться, а не читаться.
  const std::string name = "token_embedding";
  const long name_at = find_pattern(good, name);
  LLM_CHECK_MSG(name_at >= 0, "имя первой записи не найдено");
  std::vector<char> wrong_kind = good;
  wrong_kind[static_cast<std::size_t>(name_at) + name.size()] = 1;
  // Причина проверяется по тексту: перевёрнутый байт вида отвергся бы и позже,
  // на несовпадении размеров, — защита в глубину, из-за которой порча «вид не
  // сверяется со слотом» проходила незамеченной.
  std::string kind_message;
  try {
    loads(wrong_kind);
  } catch (const llm::CheckFailure& error) {
    kind_message = error.what();
  }
  LLM_CHECK_MSG(kind_message.find("запись, а слот") != std::string::npos,
                "неверный вид записи отвергнут не по той причине: '"
                    << kind_message << "'");

  // Метка файла: float-метка на квантованном содержимом — float-загрузчик
  // прочитал бы байты значений как числа.
  std::vector<char> relabelled = good;
  // Метка лежит как L L M Q; последний байт Q заменяется на W, то есть на
  // метку float-чекпоинта: заголовок остаётся допустимым, а содержимое — нет.
  relabelled[3] = 'W';
  LLM_EXPECT_THROWS(loads(relabelled));

  std::remove(bad_path.c_str());
  std::remove(good_path.c_str());
  std::remove(float_path.c_str());
}

// --- Квантованная таблица эмбеддингов ----------------------------------------

LLM_TEST(Int8Table, RowQuantiserEqualsTheQuantiserOfTheTransposedMatrix) {
  // На этом равенстве стоит повторное использование: строка таблицы (словарь,
  // d_model) — это столбец выходного веса (d_model, словарь), и одно
  // квантованное хранилище обязано служить обоим. Если построчное квантование
  // отличалось бы от квантования транспонированной матрицы хоть на бит,
  // выходная проекция через таблицу считала бы не то, что выходной вес.
  //
  // Глубина 45 — не кратна блоку: неполный последний блок у строки.
  for (int64_t depth : {45, 64}) {
    const llm::Tensor table = random_tensor(llm::Shape({37, depth}), 9401);
    const llm::Int8Weights by_rows = llm::quantize_rows_int8(table);
    const llm::Int8Weights by_transpose =
        llm::quantize_weights_int8(table.transpose(0, 1));
    LLM_CHECK_EQ(by_rows.depth, depth);
    LLM_CHECK_EQ(by_rows.width, static_cast<int64_t>(37));
    LLM_CHECK_MSG(by_rows.depth == by_transpose.depth &&
                      by_rows.width == by_transpose.width &&
                      by_rows.values == by_transpose.values &&
                      by_rows.scales == by_transpose.scales,
                  "глубина " << depth
                             << ": построчное квантование разошлось с "
                                "квантованием транспонированной матрицы");
    LLM_CHECK_MSG(!by_rows.values.empty() && by_rows.scales[0] != 0.0f,
                  "хранилище пустое — сверять нечего");
  }
}

LLM_TEST(Int8Table, EmbedRestoresEachRowFromItsOwnBlocks) {
  // Строки на входе восстанавливаются из квантованного хранилища. Ожидаемое
  // считается здесь НЕЗАВИСИМО: каждая строка float-таблицы квантуется и
  // восстанавливается функциями уровня строки, а не теми, что использует
  // модель для всей таблицы, — иначе проверка сверяла бы код с самим собой.
  ModelConfig config = dense_config();
  const std::string path = write_checkpoint(config, "table_embed");
  Model plain(config, 0);
  llm::serialize::load_checkpoint(path, &plain);
  Model tabled(config, 0, WeightStorage::kInt8WithTable);
  llm::serialize::load_checkpoint(path, &tabled);

  std::vector<llm::nn::NamedParameter> parameters = plain.parameters();
  const llm::Tensor table = parameters[0].value->value();
  LLM_CHECK(parameters[0].name == "token_embedding");

  const std::vector<int32_t> ids = {0, 5, 95, 17, 5, 63};
  const llm::autograd::NoGradGuard no_grad;
  const llm::Tensor restored_rows = tabled.embed(ids, 2, 3).value();
  const llm::Tensor float_rows = plain.embed(ids, 2, 3).value();
  LLM_CHECK(restored_rows.shape() == llm::Shape({2, 3, config.d_model}));

  const int64_t d = config.d_model;
  const int64_t blocks = llm::quant_blocks(d);
  bool anything_differs = false;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::vector<int8_t> values(static_cast<std::size_t>(d));
    std::vector<float> scales(static_cast<std::size_t>(blocks));
    std::vector<float> expected(static_cast<std::size_t>(d));
    llm::quantize_row_int8(table.data() + ids[i] * d, d, values.data(),
                           scales.data());
    llm::dequantize_row_int8(values.data(), scales.data(), d, expected.data());
    for (int64_t j = 0; j < d; ++j) {
      const float actual =
          restored_rows.data()[static_cast<int64_t>(i) * d + j];
      LLM_CHECK_MSG(actual == expected[static_cast<std::size_t>(j)],
                    "токен " << ids[i] << ", канал " << j
                             << ": строка восстановлена иначе, чем ожидалось");
      // Модель с float-таблицей отдаёт строку как есть.
      LLM_CHECK_MSG(float_rows.data()[static_cast<int64_t>(i) * d + j] ==
                        table.data()[ids[i] * d + j],
                    "float-таблица отдала строку не как есть");
      anything_differs =
          anything_differs || actual != table.data()[ids[i] * d + j];
    }
  }
  // Сторож: квантование действительно изменило значения.
  LLM_CHECK_MSG(anything_differs, "восстановленные строки совпали с float");

  // Токен вне словаря отвергается, а не читается мимо хранилища.
  LLM_EXPECT_THROWS(
      tabled.embed({static_cast<int32_t>(config.vocab_size)}, 1, 1));
  LLM_EXPECT_THROWS(tabled.embed({-1}, 1, 1));
  std::remove(path.c_str());
}

LLM_TEST(Int8Table, TiedProjectionReusesTheTableAndNoFloatTableRemains) {
  // Вместимость — то, ради чего режим: float-таблицы нет, и второй квантованной
  // копии для выходной проекции тоже нет. Проверяется по байтам, а не по
  // «меньше»:
  //   - квантованных байт столько же, сколько у kInt8Only (там копия таблицы,
  //     здесь сама таблица);
  //   - float-байт меньше ровно на четыре байта на значение таблицы.
  ModelConfig untied = dense_config();
  untied.tie_embeddings = false;
  untied.validate();
  const ModelConfig configs[] = {dense_config(), untied, ModelConfig::qwen()};
  for (int c = 0; c < 3; ++c) {
    const ModelConfig& config = configs[c];
    const std::string path = write_checkpoint(config, "table_bytes");
    Model only(config, 0, WeightStorage::kInt8Only);
    llm::serialize::load_checkpoint(path, &only);
    Model tabled(config, 0, WeightStorage::kInt8WithTable);
    llm::serialize::load_checkpoint(path, &tabled);

    const int64_t table_numel = config.vocab_size * config.d_model;
    const Model::WeightBytes a = only.weight_bytes();
    const Model::WeightBytes b = tabled.weight_bytes();
    LLM_CHECK_MSG(a.float_bytes - b.float_bytes == table_numel * 4,
                  "конфигурация " << c << ": float-часть уменьшилась на "
                                  << a.float_bytes - b.float_bytes
                                  << " байт, ожидалось " << table_numel * 4);
    const int64_t expected_quantised =
        config.tie_embeddings
            ? a.quantized_bytes
            : a.quantized_bytes +
                  matrix_bytes(config.d_model, config.vocab_size);
    LLM_CHECK_MSG(b.quantized_bytes == expected_quantised,
                  "конфигурация "
                      << c << ": квантованных " << b.quantized_bytes
                      << " байт, ожидалось " << expected_quantised
                      << (config.tie_embeddings ? " (таблица вместо копии)"
                                                : " (таблица сверх головы)"));
    // Число параметров режим не меняет.
    LLM_CHECK_EQ(tabled.parameter_count(), only.parameter_count());
    // prepare_inference копий таблицы не делает.
    tabled.prepare_inference();
    LLM_CHECK_EQ(tabled.prepared_table_bytes(), static_cast<int64_t>(0));
    std::remove(path.c_str());
  }
}

LLM_TEST(Int8Table, TiedProjectionUsesTheMeasuredThreshold) {
  // Порог записан ЧИСЛОМ: тот же 16, что у слоя без float-веса, и по той же
  // причине — float-таблицы нет, а альтернатива целочисленному проходу —
  // восстановление. Читать константу в тесте нельзя: он двигался бы вместе с
  // ней.
  const int64_t measured_threshold = 16;
  LLM_CHECK_EQ(llm::nn::kInt8OnlyMaxRows, measured_threshold);

  const ModelConfig config = dense_config();
  const std::string path = write_checkpoint(config, "table_threshold");
  Model tabled(config, 0, WeightStorage::kInt8WithTable);
  llm::serialize::load_checkpoint(path, &tabled);
  std::vector<llm::nn::NamedParameter> slots = tabled.weight_slots();
  LLM_CHECK(slots[0].name == "token_embedding" &&
            slots[0].quantized != nullptr);
  const llm::Int8Matrix matrix = slots[0].quantized->matrix();
  tabled.finish_loading();

  const llm::autograd::NoGradGuard no_grad;
  for (int64_t rows : {1, 2, 3, 16, 17, 40}) {
    const llm::Tensor hidden =
        random_tensor(llm::Shape({1, rows, config.d_model}),
                      9410 + static_cast<uint64_t>(rows));
    const llm::Tensor actual =
        tabled.project_logits(Var::constant(hidden)).value();
    const llm::Tensor by_integers = llm::ops::matmul_int8(hidden, matrix);
    const llm::Tensor by_restoring =
        llm::ops::matmul_dequantized(hidden, matrix);
    if (rows <= measured_threshold) {
      LLM_CHECK_MSG(bitwise_equal(actual, by_integers),
                    "при " << rows << " строках путь не целочисленный");
    } else {
      LLM_CHECK_MSG(bitwise_equal(actual, by_restoring),
                    "при " << rows << " строках путь не через восстановление");
    }
    // Сторож: два пути на этих данных действительно дают разное.
    LLM_CHECK_MSG(!bitwise_equal(by_integers, by_restoring),
                  "при " << rows << " строках оба пути дали одно и то же");
  }
  std::remove(path.c_str());
}

LLM_TEST(Int8Table, CheckpointRoundTripsAndKnowsItsTableMode) {
  ModelConfig untied = dense_config();
  untied.tie_embeddings = false;
  untied.validate();
  ModelConfig shared = ModelConfig::moe_nano();
  shared.moe_shared_hidden = 64;
  shared.validate();
  ModelConfig biased = dense_config();
  biased.qk_norm = true;
  biased.attention_qkv_bias = true;
  biased.validate();
  const ModelConfig configs[] = {dense_config(), untied, shared,
                                 ModelConfig::qwen(), biased};
  const char* const names[] = {"плотная", "без связанных эмбеддингов",
                               "разреженная с общим экспертом", "гибридная",
                               "со свободными членами"};
  for (int c = 0; c < 5; ++c) {
    const std::string float_path = write_checkpoint(configs[c], "table_rt");
    const std::string quantised_path = float_path + ".llmq";
    const std::string plain_quantised_path = float_path + ".plain.llmq";

    Model first(configs[c], 0, WeightStorage::kInt8WithTable);
    llm::serialize::load_checkpoint(float_path, &first);
    llm::serialize::save_quantized_checkpoint(quantised_path, &first, 7);
    // Модель, только что сохранённая, остаётся рабочей.
    Model second(configs[c], 0, WeightStorage::kInt8WithTable);
    LLM_CHECK_EQ(llm::serialize::load_checkpoint(quantised_path, &second),
                 static_cast<int64_t>(7));

    const std::vector<float> expected = decode(first, configs[c], 8);
    const std::vector<float> actual = decode(second, configs[c], 8);
    LLM_CHECK(expected.size() == actual.size());
    bool anything_nonzero = false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      LLM_CHECK_MSG(expected[i] == actual[i],
                    names[c] << ", логит " << i
                             << " разошёлся после записи на диск и чтения");
      anything_nonzero = anything_nonzero || expected[i] != 0.0f;
    }
    LLM_CHECK_MSG(anything_nonzero, names[c] << ": логиты нулевые");

    // Режим таблицы записан в файле и читается без модели.
    LLM_CHECK(llm::serialize::checkpoint_table_is_quantized(quantised_path));
    LLM_CHECK(!llm::serialize::checkpoint_table_is_quantized(float_path));
    Model only(configs[c], 0, WeightStorage::kInt8Only);
    llm::serialize::load_checkpoint(float_path, &only);
    llm::serialize::save_quantized_checkpoint(plain_quantised_path, &only, 7);
    LLM_CHECK(llm::serialize::checkpoint_is_quantized(plain_quantised_path));
    LLM_CHECK(
        !llm::serialize::checkpoint_table_is_quantized(plain_quantised_path));

    // Режимы не смешиваются: файл с квантованной таблицей не читается в модель,
    // держащую её float, и наоборот. Причина проверяется по тексту — иначе
    // отказ мог бы прийти от чего угодно.
    const auto refusal = [&](const std::string& path, WeightStorage storage) {
      Model target(configs[c], 0, storage);
      try {
        llm::serialize::load_checkpoint(path, &target);
      } catch (const llm::CheckFailure& error) {
        return std::string(error.what());
      }
      return std::string();
    };
    const std::string wrong_a =
        refusal(quantised_path, WeightStorage::kInt8Only);
    const std::string wrong_b =
        refusal(plain_quantised_path, WeightStorage::kInt8WithTable);
    LLM_CHECK_MSG(
        wrong_a.find("режим таблицы эмбеддингов не совпадает") !=
            std::string::npos,
        names[c] << ": файл с квантованной таблицей принят моделью с "
                 << "float-таблицей или отвергнут не по той причине: '"
                 << wrong_a << "'");
    LLM_CHECK_MSG(wrong_b.find("режим таблицы эмбеддингов не совпадает") !=
                      std::string::npos,
                  names[c] << ": файл с float-таблицей принят моделью с "
                           << "квантованной или отвергнут не по той причине: '"
                           << wrong_b << "'");
    std::remove(float_path.c_str());
    std::remove(quantised_path.c_str());
    std::remove(plain_quantised_path.c_str());
  }
}

LLM_TEST(Int8Table, DecodingStaysCloseToFloat) {
  // Порог снят измерением на восьми моделях со случайными весами: худшее
  // отклонение логита 0.54% размаха (без квантованной таблицы — 0.42%). Берётся
  // 1.2%. Модели со случайными весами показателем качества не служат — оно
  // измерено на обученных чекпоинтах (apps/quant_quality, README), — но на
  // коррелированность с float они проверяют.
  const ModelConfig config = dense_config();
  const std::string path = write_checkpoint(config, "table_close");
  Model plain(config, 0);
  llm::serialize::load_checkpoint(path, &plain);
  Model tabled(config, 0, WeightStorage::kInt8WithTable);
  llm::serialize::load_checkpoint(path, &tabled);

  const llm::autograd::NoGradGuard no_grad;
  llm::nn::KvCache cache_plain(config, 1);
  llm::nn::KvCache cache_tabled(config, 1);
  bool anything_differs = false;
  for (int step = 0; step < 12; ++step) {
    const std::vector<int32_t> id(
        1, static_cast<int32_t>((step * 7 + 3) % config.vocab_size));
    const llm::Tensor a =
        plain.forward_last(id, 1, 1, cache_plain.length(), &cache_plain)
            .value();
    const llm::Tensor b =
        tabled.forward_last(id, 1, 1, cache_tabled.length(), &cache_tabled)
            .value();
    LLM_CHECK_MSG(worst_difference(a, b) < 0.012 * spread_of(a),
                  "шаг " << step << ": логиты ушли от float");
    anything_differs = anything_differs || !bitwise_equal(a, b);
  }
  LLM_CHECK_MSG(anything_differs, "логиты совпали с float до бита");

  // Затравка длиннее порога идёт через восстановление таблицы, а не по float.
  std::vector<int32_t> prompt;
  for (int64_t i = 0; i < 30; ++i) {
    prompt.push_back(static_cast<int32_t>((i * 11 + 5) % config.vocab_size));
  }
  const llm::Tensor a = plain.forward_last(prompt, 1, 30, 0).value();
  const llm::Tensor b = tabled.forward_last(prompt, 1, 30, 0).value();
  LLM_CHECK_MSG(worst_difference(a, b) < 0.012 * spread_of(a),
                "затравка ушла от float");
  std::remove(path.c_str());
}

LLM_TEST(Int8Table, RefusesWhatNeedsAFloatTable) {
  const ModelConfig config = dense_config();
  Model tabled(config, 0, WeightStorage::kInt8WithTable);
  LLM_CHECK(tabled.table_quantized() && tabled.weights_quantized_only());
  // Не загружена.
  {
    const llm::autograd::NoGradGuard no_grad;
    LLM_EXPECT_THROWS(tabled.embed({1}, 1, 1));
  }
  const std::string path = write_checkpoint(config, "table_refuse");
  llm::serialize::load_checkpoint(path, &tabled);
  // Градиент до таблицы считать не к чему.
  LLM_CHECK(llm::autograd::grad_enabled());
  LLM_EXPECT_THROWS(tabled.embed({1}, 1, 1));
  LLM_EXPECT_THROWS(tabled.parameters());
  llm::nn::LoraConfig lora;
  LLM_EXPECT_THROWS(tabled.enable_lora(lora));
  std::remove(path.c_str());
}

namespace {

// Возвращает прежний бюджет порции при выходе из области видимости: тест,
// упавший посередине, иначе оставил бы крошечный бюджет всем следующим.
struct ChunkBudget {
  explicit ChunkBudget(int64_t values)
      : previous(llm::nn::set_weight_chunk_values(values)) {}
  ~ChunkBudget() { llm::nn::set_weight_chunk_values(previous); }
  int64_t previous;
};

}  // namespace

LLM_TEST(Int8Table, ChunkedQuantisationEqualsTheWholeMatrixBitForBit) {
  // Порции по любому числу строк обязаны дать то же хранилище, что и вся
  // матрица. Размеры порций подобраны так, чтобы последняя была неполной (5 и
  // 36 не делят 37) и чтобы были крайние случаи: по одной строке и всё сразу.
  // Глубина 45 — неполный последний блок.
  const llm::Tensor table = random_tensor(llm::Shape({37, 45}), 9411);
  const llm::Int8Weights whole = llm::quantize_rows_int8(table);
  for (int64_t step : {1, 5, 36, 37}) {
    llm::Int8Weights chunked = llm::allocate_int8_weights(45, 37);
    int64_t pieces = 0;
    for (int64_t first = 0; first < 37; first += step) {
      const int64_t count = std::min(step, 37 - first);
      llm::quantize_rows_into(table.slice(0, first, count), first, &chunked);
      ++pieces;
    }
    LLM_CHECK_MSG(
        chunked.values == whole.values && chunked.scales == whole.scales,
        "порции по " << step << " строк разошлись с целой матрицей");
    LLM_CHECK_MSG(step == 37 ? pieces == 1 : pieces > 1,
                  "разбиение не состоялось при шаге " << step);
  }
  LLM_CHECK_MSG(whole.scales[0] != 0.0f, "хранилище пустое — сверять нечего");

  // Порция, которой некуда лечь, и порция чужой длины отвергаются.
  llm::Int8Weights target = llm::allocate_int8_weights(45, 37);
  bool refused = false;
  try {
    llm::quantize_rows_into(table.slice(0, 0, 5), 33, &target);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("выходит за ширину") !=
              std::string::npos;
  }
  LLM_CHECK_MSG(refused, "порция за краем хранилища не отвергнута");
  refused = false;
  try {
    llm::quantize_rows_into(random_tensor(llm::Shape({2, 44}), 1), 0, &target);
  } catch (const std::exception& error) {
    refused =
        std::string(error.what()).find("нужна глубина") != std::string::npos;
  }
  LLM_CHECK_MSG(refused, "порция чужой длины не отвергнута");
}

LLM_TEST(Int8Table, FloatCheckpointStreamsTheTableInChunks) {
  // Таблица float-файла читается порциями, а не одним куском. Результат
  // обязан совпасть до байта с загрузкой одним куском: сравниваются файлы
  // квантованных чекпоинтов, записанные из обеих моделей.
  const ModelConfig config = dense_config();
  const std::string source = write_checkpoint(config, "stream_table");

  const auto load_and_save = [&](int64_t budget, const char* out) {
    const ChunkBudget guard(budget);
    Model model(config, 1, llm::nn::WeightStorage::kInt8WithTable);
    const int64_t before = llm::nn::weight_chunks_received("token_embedding");
    llm::serialize::load_checkpoint(source, &model);
    // Сколько порций приняла таблица — считается по тому же слоту и бюджету.
    // Без этого порча «таблица читается целиком» давала бы те же байты.
    const std::vector<llm::nn::NamedParameter> slots = model.weight_slots();
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].name == "token_embedding") {
        const int64_t step = llm::nn::weight_rows_per_chunk(slots[i]);
        const int64_t expected = (slots[i].width + step - 1) / step;
        LLM_CHECK_EQ(
            llm::nn::weight_chunks_received("token_embedding") - before,
            expected);
        LLM_CHECK_MSG(budget > 1000 ? expected == 1 : expected > 1,
                      "бюджет " << budget << ": порций " << expected);
      }
    }
    llm::serialize::save_quantized_checkpoint(out, &model, 7);
    return std::string(out);
  };
  const std::string whole =
      load_and_save(int64_t(1) << 30, "/tmp/llm_stream_whole.llmq");
  // 100 значений на порцию: меньше одной строки таблицы, то есть по строке.
  const std::string pieces = load_and_save(100, "/tmp/llm_stream_pieces.llmq");
  // 777 значений: несколько строк, но не все.
  const std::string few = load_and_save(777, "/tmp/llm_stream_few.llmq");

  const std::vector<char> a = read_bytes(whole);
  LLM_CHECK_MSG(a == read_bytes(pieces), "по строке: файлы разошлись");
  LLM_CHECK_MSG(a == read_bytes(few), "по несколько строк: файлы разошлись");

  // Сторож: бюджет и вправду дробит таблицу. Без него все три загрузки читали
  // бы таблицу одним куском, и сравнение ничего бы не значило.
  Model probe(config, 1, llm::nn::WeightStorage::kInt8WithTable);
  const std::vector<llm::nn::NamedParameter> slots = probe.weight_slots();
  bool found = false;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].name == "token_embedding") {
      found = true;
      const ChunkBudget guard(777);
      LLM_CHECK_MSG(llm::nn::weight_rows_per_chunk(slots[i]) < slots[i].width,
                    "бюджет не дробит таблицу");
      LLM_CHECK(llm::nn::weight_rows_per_chunk(slots[i]) >= 1);
    }
  }
  LLM_CHECK_MSG(found, "слот таблицы не найден");
  std::remove(whole.c_str());
  std::remove(pieces.c_str());
  std::remove(few.c_str());
  std::remove(source.c_str());
}
