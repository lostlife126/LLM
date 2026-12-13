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
#include <string>
#include <vector>

#include "autograd/node.h"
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
